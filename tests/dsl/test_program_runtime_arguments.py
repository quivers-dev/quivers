"""Program applications preserve stages, declared types, and lexical bindings."""

from __future__ import annotations

import math

import pytest
import torch

from quivers.dsl import parse
from quivers.dsl.parser import ParseError
from quivers.dsl.ast_nodes import (
    DrawArgName,
    DrawArgIndex,
    DrawArgNamed,
    DrawArgScalar,
    LetExprVar,
    ProgramDecl,
    QiecIndexLiteral,
    QiecTypeName,
    SampleStep,
)
from quivers.dsl.program_templates import (
    instantiate_program,
    static_program_parameters,
    template_bindings,
)
from quivers.dsl.qiec_lowering import QiecDiagnosticError, lower_qvr_to_qiec
from quivers.qiec import QiecModule, dumps, loads
from quivers.qiec.execution import ExecutionFailure
from quivers.qiec.program_runtime import program_entry, run_program
from quivers.modeling import Model
from quivers.qiec.numbers import host_value

HEAD = "object Row : FinSet 3\nobject Out : Real 1\n"
TENSOR_SUB = """program sub[A : FinSet](x : Real[Fin A], s : Real) : Row -> Out
    let z : A <- sample Normal(loc=x, scale=s)
    return z
"""


def _module(source: str):
    return lower_qvr_to_qiec(parse(source), file_path="arguments.qvr")


@pytest.mark.parametrize(
    ("returned", "pattern", "result"),
    [
        ("x", "y", 2.0),
        ("(x, x)", "y", (2.0, 2.0)),
        ("(x, x)", "(a, b)", (2.0, 2.0)),
        ("(x, z)", "y", (2.0, 3.0)),
        ("(z, z)", "(a, b)", (3.0, 3.0)),
    ],
)
def test_returned_input_and_duplicate_return_values(
    returned: str, pattern: str, result: object
) -> None:
    output = "(a, b)" if pattern == "(a, b)" else "y"
    # A pair is returned at a product codomain, one factor per component.
    codomain = "Out" if returned == "x" else "Out * Out"
    source = (
        HEAD
        + f"program sub(x : Real) : Row -> {codomain}\n    let z = x + 1.0\n    return {returned}\n"
        + f"program main : Row -> {codomain}\n    let {pattern} <- program sub(2.0)\n    return {output}\nexport main\n"
    )
    run = run_program(_module(source), "main", data={}, sites={})
    assert host_value(run.value) == result
    assert run.log_joint == 0.0


def test_typed_tensor_arguments_preserve_shape_and_density() -> None:
    source = (
        HEAD
        + TENSOR_SUB
        + """program main(x : Real[Fin Row]) : Row -> Out
    let y <- program sub[Row](x, 0.5)
    return y
export main
"""
    )
    module = _module(source)
    means = (1.0, 2.0, 3.0)
    values = (1.1, 2.2, 3.3)
    run = run_program(module, "main", data={"x": means}, sites={"y": values})
    expected = sum(
        -math.log(0.5 * math.sqrt(2.0 * math.pi)) - 0.5 * ((y - x) / 0.5) ** 2
        for x, y in zip(means, values, strict=True)
    )
    assert host_value(run.value) == values
    assert run.log_joint == pytest.approx(expected)
    assert [
        axis.size.value for axis in program_entry(module, "main").sites[0].batch
    ] == [3]


def test_free_actual_gets_the_formals_declared_tensor_type() -> None:
    source = (
        HEAD
        + TENSOR_SUB
        + """program main : Row -> Out
    let y <- program sub[Row](features, 0.5)
    return y
export main
"""
    )
    module = _module(source)
    entry = program_entry(module, "main")
    assert [(item.name, item.role) for item in entry.parameters] == [
        ("features", "data")
    ]
    run = run_program(
        module, "main", data={"features": (1.0, 2.0, 3.0)}, sites={"y": (1.0, 2.0, 3.0)}
    )
    assert host_value(run.value) == (1.0, 2.0, 3.0)


@pytest.mark.parametrize(
    ("header", "call", "fragment"),
    [
        ("x : Real", "sub[Row](x, 0.5)", "runtime parameter 'x'"),
        ("x : Int[Fin Row]", "sub[Row](x, 0.5)", "runtime parameter 'x'"),
        ("x : Real[Fin 2]", "sub[Row](x, 0.5)", "runtime parameter 'x'"),
        ("x : Real[Fin Row]", "sub(x, 0.5)", "static argument"),
        ("x : Real[Fin Row]", "sub[Row](x)", "runtime argument"),
        ("x : Real[Fin Row]", "sub[Row, Row](x, 0.5)", "static argument"),
        (
            "x : Real[Fin Row]",
            "sub[Row](Row, 0.5)",
            "static and cannot fill runtime",
        ),
    ],
)
def test_application_rejects_stage_arity_shape_and_element_mismatches(
    header: str, call: str, fragment: str
) -> None:
    source = (
        HEAD
        + TENSOR_SUB
        + f"program main({header}) : Row -> Out\n    let y <- program {call}\n    return y\nexport main\n"
    )
    with pytest.raises(QiecDiagnosticError, match=fragment):
        _module(source)


@pytest.mark.parametrize(
    "step", ["let y <- sample", "observe y <-", "marginalize y <-"]
)
def test_primitive_families_reject_static_arguments(step: str) -> None:
    body = f"    {step} Normal[Row](0.0, 1.0)\n"
    if step.startswith("marginalize"):
        body += "        observe z <- Normal(0.0, 1.0)\n"
    source = HEAD + "program main : Row -> Out\n" + body + "    return y\nexport main\n"
    with pytest.raises(QiecDiagnosticError, match="accepts no static arguments"):
        _module(source)


def test_typed_array_parameter_is_substituted_inside_draw_indexing() -> None:
    source = (
        HEAD
        + """program sub(x : Real[Fin Row]) : Row -> Out
    let i = 1
    let z <- sample Normal(loc=x[i], scale=1.0)
    return z
program main(data : Real[Fin Row]) : Row -> Out
    let y <- program sub(data)
    return y
export main
"""
    )
    run = run_program(
        _module(source), "main", data={"data": (1.0, 2.0, 3.0)}, sites={"y": 2.0}
    )
    assert run.log_joint == pytest.approx(-0.5 * math.log(2.0 * math.pi))


def test_nested_calls_forward_static_object_and_runtime_arguments() -> None:
    source = (
        HEAD
        + TENSOR_SUB
        + """program outer[B : FinSet](input : Real[Fin B]) : Row -> Out
    let z <- program sub[B](input, 0.5)
    return z
program main(data : Real[Fin Row]) : Row -> Out
    let y <- program outer[Row](data)
    return y
export main
"""
    )
    run = run_program(
        _module(source),
        "main",
        data={"data": (1.0, 2.0, 3.0)},
        sites={"y": (1.0, 2.0, 3.0)},
    )
    assert host_value(run.value) == (1.0, 2.0, 3.0)


def test_static_binders_keep_authored_interleaving() -> None:
    module = parse(
        HEAD
        + """program sub[A : FinSet, n : Nat, B : FinSet](x : Real) : Row -> Out
    return x
"""
    )
    template = next(item for item in module.statements if isinstance(item, ProgramDecl))
    assert [item.name for item in static_program_parameters(template)] == [
        "A",
        "n",
        "B",
    ]
    bindings = template_bindings(
        template,
        (DrawArgScalar(value=2.0),),
        {},
        static_arguments=(
            QiecTypeName(name="Row"),
            QiecIndexLiteral(value=3),
            QiecTypeName(name="Row"),
        ),
    )
    assert bindings.objects == {"A": "Row", "B": "Row"}
    assert set(bindings.statics) == {"n"}


def test_template_renaming_captures_the_runtime_actual_name() -> None:
    module = parse(
        HEAD
        + """program sub(x : Real[Fin Row]) : Row -> Out
    let data <- sample Normal(loc=x[idx], scale=1.0)
    return data
"""
    )
    template = next(item for item in module.statements if isinstance(item, ProgramDecl))
    bindings = template_bindings(
        template,
        (DrawArgName(text="input"),),
        {"input": LetExprVar(name="argument$input")},
    )
    steps = instantiate_program(template, ("output",), bindings)
    assert isinstance(steps[0], SampleStep)
    assert steps[0].args is not None
    argument = steps[0].args[0]
    assert isinstance(argument, DrawArgNamed)
    assert isinstance(argument.value, DrawArgIndex)
    assert argument.value.name == "argument$input"


def test_fractional_static_natural_is_refused_where_it_is_written() -> None:
    with pytest.raises(ParseError, match="line 5, col 22"):
        parse(
            HEAD
            + "program sub[n : Nat](x : Real) : Row -> Out\n    return x\n"
            + "define applied = sub[1.5](sigma)\n"
        )


COUNTS = HEAD + "object Count : Int\n"
"""A natural number is returned at an object of integers."""

NAT_SOURCE = (
    COUNTS
    + """program main(n : Nat) : Row -> Count
    return n
export main
"""
)


def test_nat_constraint_survives_canonical_serialization() -> None:
    module = _module(NAT_SOURCE)
    restored = loads(dumps(module))
    assert restored == module
    assert isinstance(restored, QiecModule)
    assert program_entry(restored, "main").parameters[0].constraint == "nonnegative"


@pytest.mark.parametrize("value", [-1, True, 1.5])
def test_runtime_nat_rejects_invalid_host_values(value: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        Model(NAT_SOURCE).bind({"n": value})
    with pytest.raises(
        (ExecutionFailure, TypeError, ValueError), match="nonnegative|integer|Int"
    ):
        run_program(_module(NAT_SOURCE), "main", data={"n": value}, sites={})


@pytest.mark.parametrize("value", [0, 2])
def test_runtime_nat_accepts_natural_host_values(value: int) -> None:
    bound = Model(NAT_SOURCE).bind({"n": value})
    assert bound.schema.entry.parameters[0].constraint == "nonnegative"
    assert (
        run_program(_module(NAT_SOURCE), "main", data={"n": value}, sites={}).value
        == value
    )


@pytest.mark.parametrize("actual", ["-1", "1.5"])
def test_runtime_nat_refuses_invalid_literal_actuals(actual: str) -> None:
    source = (
        COUNTS
        + f"""program sub(n : Nat) : Row -> Count
    return n
program main : Row -> Count
    let y <- program sub({actual})
    return y
export main
"""
    )
    with pytest.raises(QiecDiagnosticError):
        _module(source)


def test_runtime_nat_refuses_a_local_integer_without_a_nonnegative_proof() -> None:
    source = (
        COUNTS
        + """program sub(n : Nat) : Row -> Count
    return n
program main : Row -> Count
    let count <- sample Poisson(rate=1.0)
    let y <- program sub(count)
    return y
export main
"""
    )
    with pytest.raises(QiecDiagnosticError, match="no nonnegative proof"):
        _module(source)


def test_forwarded_nat_constraint_is_preserved() -> None:
    source = (
        COUNTS
        + """program sub(n : Nat) : Row -> Count
    return n
program outer(input : Nat) : Row -> Count
    let z <- program sub(input)
    return z
program main : Row -> Count
    let y <- program outer(count)
    return y
export main
"""
    )
    module = _module(source)
    assert program_entry(module, "main").parameters[0].constraint == "nonnegative"
    assert (
        host_value(run_program(module, "main", data={"count": 2}, sites={}).value) == 2
    )


def test_native_runtime_tensor_subprogram_matches_the_checked_reference() -> None:
    source = (
        HEAD
        + TENSOR_SUB
        + """program main(x : Real[Fin Row]) : Row -> Out
    let y <- program sub[Row](x, 0.5)
    return y
export main
"""
    )
    x = torch.tensor((1.0, 2.0, 3.0))
    y = torch.tensor((1.1, 2.2, 3.3))
    native = Model(source).bind({"x": x}).trace({"y": y})
    reference = run_program(
        _module(source),
        "main",
        data={"x": tuple(x.tolist())},
        sites={"y": tuple(y.tolist())},
    )
    torch.testing.assert_close(native.output, y)
    assert native.log_joint is not None
    assert float(native.log_joint.sum()) == pytest.approx(reference.log_joint)


def test_native_runtime_direct_return_of_tensor_input() -> None:
    source = (
        HEAD
        + """program identity(x : Real[Fin Row]) : Row -> Out
    return x
program main(features : Real[Fin Row]) : Row -> Out
    let y <- program identity(features)
    return y
export main
"""
    )
    value = torch.tensor((1.0, 2.0, 3.0))
    torch.testing.assert_close(
        Model(source).bind({"features": value}).trace().output, value
    )


def test_static_natural_extent_specializes_an_inlined_sample_plate() -> None:
    source = (
        HEAD
        + """program sub[n : Nat](x : Real[Fin n]) : Row -> Out
    let z : n <- sample Normal(loc=x, scale=1.0)
    return z
program main(features : Real[Fin Row]) : Row -> Out
    let y <- program sub[3](features)
    return y
export main
"""
    )
    module = _module(source)
    run = run_program(
        module, "main", data={"features": (1.0, 2.0, 3.0)}, sites={"y": (1.0, 2.0, 3.0)}
    )
    assert host_value(run.value) == (1.0, 2.0, 3.0)
    assert program_entry(module, "main").telescope == ()
    value = torch.tensor((1.0, 2.0, 3.0))
    torch.testing.assert_close(
        Model(source).bind({"features": value}).trace({"y": value}).output, value
    )


@pytest.mark.parametrize(
    ("subprogram", "application", "expected"),
    [
        (
            "program sub[A : Type](x : A) : Row -> Out\n    return x\n",
            "sub[Real](2.0)",
            2.0,
        ),
        (
            "object Flags : Bool\nprogram sub(flag : Bool) : Row -> Flags\n    return flag\n",
            "sub(true)",
            True,
        ),
        (
            "program sub[A : FinSet](x : Real[Fin A]) : Row -> Out\n    let doubled = x + x\n    return doubled\n",
            "sub[Row]([1.0, 2.0, 3.0])",
            (2.0, 4.0, 6.0),
        ),
    ],
)
def test_runtime_arguments_use_declared_value_types(
    subprogram: str, application: str, expected: object
) -> None:
    codomain = "Flags" if "Flags" in subprogram else "Out"
    source = (
        HEAD
        + subprogram
        + f"program main : Row -> {codomain}\n    let y <- program {application}\n    return y\nexport main\n"
    )
    assert (
        host_value(run_program(_module(source), "main", data={}, sites={}).value)
        == expected
    )


@pytest.mark.parametrize("kind", ["FinSet", "Nat"])
def test_natural_extent_can_fill_a_forwarded_static_parameter(kind: str) -> None:
    source = (
        HEAD
        + """program sub[A : FinSet](x : Real[Fin A]) : Row -> Out
    let z : A <- sample Normal(loc=x, scale=1.0)
    return z
program outer[n : Nat](x : Real[Fin n]) : Row -> Out
    let z <- program sub[n](x)
    return z
program main(features : Real[Fin Row]) : Row -> Out
    let y <- program outer[3](features)
    return y
export main
"""
    )
    source = source.replace("sub[A : FinSet]", f"sub[A : {kind}]")
    module = _module(source)
    assert host_value(
        run_program(
            module,
            "main",
            data={"features": (1.0, 2.0, 3.0)},
            sites={"y": (1.0, 2.0, 3.0)},
        ).value
    ) == (1.0, 2.0, 3.0)
    value = torch.tensor((1.0, 2.0, 3.0))
    torch.testing.assert_close(
        Model(source).bind({"features": value}).trace({"y": value}).output, value
    )


def _agrees(source: str, features: tuple[float, ...], expected: list[float]) -> None:
    """Check a program's value on the machine and the compiled runtime."""
    run = run_program(
        _module(source),
        "main",
        data={"features": features},
        sites={"y$z": features},
    )
    assert host_value(run.value) == pytest.approx(tuple(expected))
    value = torch.tensor(features)
    traced = Model(source).bind({"features": value}).trace({"y$z": value})
    assert isinstance(traced.output, torch.Tensor)
    torch.testing.assert_close(traced.output.reshape(-1), torch.tensor(expected))


@pytest.mark.parametrize("inner", ["FinSet", "Nat"])
@pytest.mark.parametrize("middle", ["FinSet", "Nat"])
@pytest.mark.parametrize("size", ["3", "1 + 2"])
def test_a_forwarded_size_is_an_object_to_a_draw_and_a_number_to_a_type(
    inner: str, middle: str, size: str
) -> None:
    # The innermost body reads its parameter as a plate, as the extent of a
    # type and as the axis of a comprehension.
    _agrees(
        HEAD
        + f"""define double[n : Nat](x : Real[Fin n]) : Real[Fin n] !{{}} =
    return for i : Fin n. 2.0 * x[i]
program sub[A : {inner}](x : Real[Fin A]) : Row -> Out
    let z : A <- sample Normal(loc=x, scale=1.0)
    let twice <- double[A](z)
    let shifted = for i : Fin A. twice[i] + 1.0
    return shifted
program middle[B : {middle}](x : Real[Fin B]) : Row -> Out
    let z <- program sub[B](x)
    return z
program outer[n : Nat](x : Real[Fin n]) : Row -> Out
    let z <- program middle[n](x)
    return z
program main(features : Real[Fin Row]) : Row -> Out
    let y <- program outer[{size}](features)
    return y
export main
""",
        (1.0, 2.0, 3.0),
        [3.0, 5.0, 7.0],
    )


def test_a_finite_type_stays_named_through_a_nested_draw() -> None:
    source = """object Pair : FinSet 2
object Out : Real 1
program sub[A : FinSet](k : Real) : Pair -> Out
    let z : A <- sample Normal(loc=k, scale=1.0)
    let shifted = z + 1.0
    return shifted
program middle[B : FinSet](k : Real) : Pair -> Out
    let z <- program sub[B](k)
    return z
program main(k : Real) : Pair -> Out
    let y <- program middle[Bool](k)
    return y
export main
"""
    run = run_program(
        _module(source), "main", data={"k": 0.5}, sites={"y$z": (1.0, 2.0)}
    )
    assert host_value(run.value) == pytest.approx((2.0, 3.0))
    assert run.log_joint == pytest.approx(
        -0.5 * (0.5**2 + 1.5**2) - math.log(2 * math.pi)
    )


def test_a_literal_size_is_not_an_object() -> None:
    source = (
        HEAD
        + """program sub[A : FinSet](x : Real[Fin A]) : Row -> Out
    let z : A <- sample Normal(loc=x, scale=1.0)
    return z
program main(features : Real[Fin Row]) : Row -> Out
    let y <- program sub[3](features)
    return y
export main
"""
    )
    with pytest.raises(QiecDiagnosticError, match="takes an object, named, not `3`"):
        _module(source)
