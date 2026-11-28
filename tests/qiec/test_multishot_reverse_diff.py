"""Independent occurrence oracles for the checked binary reverse projection."""

from collections import Counter
from fractions import Fraction

import pytest
import torch

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    INT,
    REAL,
    Bind,
    Handle,
    KernelError,
    LiteralValue,
    Local,
    Perform,
    compile_multishot_reverse_diff,
    compile_reverse_diff,
    discharge_module,
    elaborate_reverse_diff,
    exact_gradient,
    exact_jvp,
    run_named,
    validate_module,
)
from quivers.qiec import evaluator as machine
from quivers.qiec import reverse_diff
from quivers.qiec.numbers import host_value
from quivers.qiec.types import product_type
from quivers.transpile._entry import _emit_target
from quivers.transpile.ir import IRProgram
from quivers.transpile.qiec_ir import project_for_target

_DECLARATIONS = """family ReverseReal : Type
    constructor Vertex : Real * Int -> ReverseReal

effect ReverseDiff
    seed : Int * Real -> ReverseReal
    add : Int * ReverseReal * ReverseReal -> ReverseReal
    mul : Int * ReverseReal * ReverseReal -> ReverseReal
    stop : ReverseReal -> ReverseReal

effect Choice
    fork : Unit -> Real

instance d : ReverseDiff
instance alias : ReverseDiff
instance choice : Choice

handler product_shots for Choice : ReverseReal -> ReverseReal [coverage=total, forwards=none, introduces=!{d}, implementation=authored]
    return z =>
        return z
    fork resumes omega =>
        let left <- resume(2.0)
        let right <- resume(3.0)
        let merged_vertex <- perform d.mul(4, left, right)
        perform d.stop(merged_vertex)
"""
_REVERSE = """handler reverse for ReverseDiff : ReverseReal -> {answer} [coverage=total, forwards=none, implementation=foreign]
    seed resumes 1
    add resumes 1
    mul resumes 1
    stop resumes 1
"""
_GRAPH = """define objective(x : Real) : {answer} !{{}} =
    handle d with reverse in
        let input_vertex <- perform d.seed(0, x)
        let square <- perform d.mul(1, input_vertex, input_vertex)
        handle choice with product_shots in
            let weight <- perform choice.fork()
            let scale_vertex <- perform d.seed(2, weight)
            let part <- perform d.mul(3, square, scale_vertex)
            return part
"""
_SCALAR = """effect Choice
    fork : Unit -> Real
instance choice : Choice
handler product_shots for Choice : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return z =>
        return z
    fork resumes omega =>
        let left <- resume(2.0)
        let right <- resume(3.0)
        return left * right

define objective(x : Real) : Real !{} =
    let square = x * x
    handle choice with product_shots in
        let weight <- perform choice.fork()
        return square * weight
"""
_SHAPE = "qiec-reverse-multishot-shape"
_LIMIT = "qiec-reverse-multishot-limit"


def _module(source):
    module = Compiler(parse(source), module_name="multishot-reverse").qiec_module
    assert module is not None
    return module


def _source(*, result=8, right=3):
    answer = "(" + " * ".join(["Real"] * result) + ")"
    return (
        _DECLARATIONS.replace("resume(3.0)", f"resume({right}.0)")
        + _REVERSE.format(answer=answer)
        + _GRAPH.format(answer=answer)
    )


def _owner(module, name="d"):
    instance = next(
        item.entry.instance for item in module.instances if item.name == name
    )
    handler = next(item for item in module.handlers if item.name == "reverse")
    (constructor,) = module.constructors
    return instance, handler, constructor


def _compile(module, *, name="d", lowering=compile_multishot_reverse_diff):
    instance, handler, constructor = _owner(module, name)
    return lowering(module, instance, handler.id, constructor.id)


def _emit(module):
    projected = project_for_target(module, discharge_module(module), "pyro")
    program = IRProgram(name=projected.module, inputs=(), body=(), module=projected)
    namespace = {}
    exec(_emit_target(program, "pyro"), namespace)
    return namespace["qiec_objective"]


def _value(module, point=2.0):
    result = run_named(module, "objective", (point,))
    return host_value(result.value), tuple(result.trace)


def _analytic(x, right):
    square = x * x
    a, b = 2 * square, right * square
    square_adjoint = 2 * b + right * a
    return (
        a * b,
        2 * x * square_adjoint,
        square_adjoint,
        b * square,
        b,
        a * square,
        a,
        1,
    )


@pytest.mark.parametrize("right", (2, 3))
def test_binary_reverse_uses_one_prefix_and_two_distinct_shots(right, monkeypatch):
    owner = _module(_source(right=right))
    compiled = _compile(owner)
    emitted = _emit(compiled)
    (named,) = compiled.computations
    assert not compiled.handlers
    assert len(named.body.value.bindings) == 16
    seen = Counter()
    implementations = machine.IMPLEMENTATIONS

    def count(operation):
        def evaluate(*args):
            seen[operation] += 1
            return implementations[operation](*args)

        return evaluate

    with monkeypatch.context() as m:
        arithmetic = {name: count(name) for name in ("add_real", "mul_real")}
        m.setattr(machine, "IMPLEMENTATIONS", {**implementations, **arithmetic})
        answer, trace = _value(compiled)
    assert answer == _analytic(2, right)
    assert not any(event.event == "operation.requested" for event in trace)
    assert seen == {"mul_real": 12, "add_real": 2}

    scalar = _module(_SCALAR.replace("resume(3.0)", f"resume({right}.0)"))
    discharged = discharge_module(scalar)
    assert discharged.obstacle("objective") is None
    for point in (Fraction(0), Fraction(2), Fraction(-2), Fraction(5, 4)):
        expected = _analytic(point, right)
        for reference in (scalar, discharged.module):
            vjp = exact_gradient(reference, "objective", (point,))
            jvp = exact_jvp(reference, "objective", (point,), (3,))
            assert (vjp.value, *vjp.gradient) == expected[:2]
            assert (jvp.value, jvp.tangent) == (expected[0], 3 * expected[1])
        assert _value(compiled, float(point))[0] == expected
        x = torch.tensor(float(point), dtype=torch.float64, requires_grad=True)
        actual = emitted(x)
        assert (
            tuple(
                float(value.detach()) if isinstance(value, torch.Tensor) else value
                for value in actual
            )
            == expected
        )
        square = x * x
        polynomial = (2 * square) * (right * square)
        (gradient,) = torch.autograd.grad(polynomial, x, create_graph=True)
        assert actual[1].item() == gradient.item() == expected[1]
        (independent_second,) = torch.autograd.grad(gradient, x)
        (emitted_second,) = torch.autograd.grad(actual[1], x)
        assert (
            emitted_second.item() == independent_second.item() == 24 * right * point**2
        )


def test_binary_addition_uses_unit_cotangent_for_each_shot():
    source = _source().replace("d.mul(4, left, right)", "d.add(4, left, right)")
    compiled = _compile(_module(source))
    expected = (20.0, 20.0, 5.0, 4.0, 1.0, 4.0, 1.0, 1.0)
    assert _value(compiled)[0] == expected
    assert _emit(compiled)(2.0) == expected


def test_lexical_slot_reuse_corrupts_the_actual_named_reverse_handler():
    source = _module(_source(result=6))
    instance, reverse, constructor = _owner(source)
    # Install the old linear clauses without the normal graph admission check.
    # The two resumed suffixes reuse their lexical slots in this version.
    registry = validate_module(source)
    operations = registry.effects[reverse.effect.id].operations
    builder = reverse_diff._ReverseHandler(source, reverse, constructor.id, 5)
    aliased = reverse.with_(
        implementation="authored",
        return_clause=builder.return_clause(),
        clauses=tuple(builder.clause(operation) for operation in operations),
    )
    mutated = source.with_(
        handlers=tuple(
            aliased if item.id == reverse.id else item for item in source.handlers
        )
    )
    bad, trace = _value(mutated)
    assert bad[:2] == (96.0, 400.0)
    requested = tuple(
        event.detail["address"]
        for event in trace
        if event.event == "operation.requested"
        and event.detail["instance"] == str(instance)
    )
    assert tuple(a[2] for a in requested) == ((), (), (0,), (0,), (1,), (1,), (), ())
    assert requested[2][0] == requested[4][0] and requested[2] != requested[4]
    assert requested[3][0] == requested[5][0] and requested[3] != requested[5]
    assert _value(_compile(_module(_source())))[0][:2] == (96.0, 192.0)


def test_source_refuses_wrong_nominal_instance_same_lexical_slot_and_omitted_shot():
    with pytest.raises(KernelError) as wrong_instance:
        _compile(_module(_source()), name="alias")
    assert wrong_instance.value.code == _SHAPE
    for wrong in (
        _source().replace("d.mul(3, square", "d.mul(2, square"),
        _source(right=2).replace("d.mul(4, left, right)", "d.mul(4, left, left)"),
        _source().replace("return part", "return scale_vertex"),
        _source(result=6),
    ):
        with pytest.raises(KernelError) as refused:
            _compile(_module(wrong))
        assert refused.value.code == _SHAPE
    for original in (compile_reverse_diff, elaborate_reverse_diff):
        with pytest.raises(KernelError, match="reverse sink selection"):
            _compile(_module(_source()), lowering=original)


@pytest.mark.parametrize("fault", ("shot address", "join operand"))
def test_discharge_must_preserve_equal_shot_dependencies(monkeypatch, fault):
    original = reverse_diff.discharge_computation

    def merge_address(scope, module):
        discharged = original(scope, module)

        def relabel(term):
            if not isinstance(term, Bind):
                return term
            request = term.first.request
            provenance = request.origin
            if fault == "shot address" and provenance.resumption_path == (1,):
                request = request.with_(origin=provenance.with_(resumption_path=(0,)))
            elif fault == "join operand" and not provenance.resumption_path:
                slot, left, _ = request.arguments
                request = request.with_(arguments=(slot, left, left))
            return term.with_(
                first=term.first.with_(request=request),
                then=relabel(term.then),
            )

        return discharged.with_(body=relabel(discharged.body))

    monkeypatch.setattr(reverse_diff, "discharge_computation", merge_address)
    with pytest.raises(
        KernelError, match="changed an operand or source occurrence"
    ) as caught:
        _compile(_module(_source(right=2)))
    assert caught.value.code == _SHAPE


def _wide_prefix(extra):
    module = _module(_source())
    (entry,) = module.computations
    outer = entry.body
    assert isinstance(outer, Handle)
    first = outer.computation
    assert isinstance(first, Bind) and isinstance(first.first, Perform)
    second = first.then
    assert isinstance(second, Bind) and isinstance(second.then, Handle)
    choice = second.then
    assert isinstance(choice.computation, Bind)
    fork = choice.computation
    scale = fork.then
    assert isinstance(scale, Bind) and isinstance(scale.then, Bind)
    part = scale.then

    def renumber(term, nth):
        request = term.first.request
        arguments = (LiteralValue(value=nth, type=INT), *request.arguments[1:])
        return term.with_(
            first=term.first.with_(request=request.with_(arguments=arguments))
        )

    suffix = renumber(scale, 2 + extra).with_(then=renumber(part, 3 + extra))
    prefix_tail = choice.with_(computation=fork.with_(then=suffix))
    first_request = first.first.request
    for index in reversed(range(extra)):
        source_origin = first_request.origin.origin
        distinct = source_origin.with_(
            structural_path=(*source_origin.structural_path, "extra", index)
        )
        current = first_request.with_(
            arguments=(
                LiteralValue(value=2 + index, type=INT),
                LiteralValue(value=0.0, type=REAL),
            ),
            origin=first_request.origin.with_(origin=distinct),
        )
        prefix_tail = Bind(
            first=Perform(request=current),
            binder=Local(name=f"unused{index}", type=first.binder.type),
            then=prefix_tail,
        )
    choice_handler = next(
        item for item in module.handlers if item.name == "product_shots"
    )
    (clause,) = choice_handler.clauses
    left = clause.body
    right = left.then
    updated = clause.with_(
        body=left.with_(then=right.with_(then=renumber(right.then, 4 + extra)))
    )
    result = product_type(*([REAL] * (8 + extra)))
    return module.with_(
        computations=(
            entry.with_(
                type=entry.type.with_(result=result),
                body=outer.with_(
                    computation=first.with_(then=second.with_(then=prefix_tail))
                ),
            ),
        ),
        handlers=tuple(
            choice_handler.with_(clauses=(updated,))
            if item.id == choice_handler.id
            else item.with_(output_type=result)
            for item in module.handlers
        ),
    )


def test_expanded_limit_is_checked_before_nested_discharge(monkeypatch):
    maximum = _compile(_wide_prefix(249))
    result, _ = _value(maximum)
    assert len(result) == 257
    assert result[:3] == (96.0, 192.0, 48.0)
    assert result[3:252] == (0.0,) * 249
    assert result[252:] == (48.0, 12.0, 32.0, 8.0, 1.0)

    def refuse_work(*_):
        pytest.fail("oversized graph began nested discharge")

    monkeypatch.setattr(reverse_diff, "discharge_computation", refuse_work)
    with pytest.raises(KernelError, match="exceeds 256 vertices") as caught:
        _compile(_wide_prefix(250))
    assert caught.value.code == _LIMIT
