"""One ordered lexical premise introduces a value for the next premise."""

from fractions import Fraction as Q
from itertools import product

import pytest
import torch

from quivers.continuous.tensor_backend import TensorBackend
from quivers.dsl import Compiler, QiecDiagnosticError, parse
from quivers.dsl.emit import module_to_source
from quivers.qiec import (
    RANDOM_SAMPLE,
    Bind,
    Call,
    Case,
    Handle,
    HandlerId,
    RuleError,
    Var,
    dumps,
    loads,
    run_program,
    validate_module,
)
from quivers.transpile import UnsupportedConstruct, transpile

_MANUAL = """
object Token : FinSet 2
object Result : Real 1

deduction Scope : Token -> Token [semiring=LogProb, start=S]
    atoms span, Intro, S, Wrap, lex
    rule combine : span(I, K, Intro, lex), span(K, J, Wrap(S), lex) |- span(I, J, S, lex)
    lexicon
        "name" : Intro = lex
        "pronouns" : Wrap(S) = lex

effect Referent
    read : Unit -> Real
    write : Real -> Unit

instance cell : Referent
instance random : Random

handler thread for Referent : Real -> Real with (current : Real) [coverage=total, forwards=none, implementation=authored]
    return value =>
        return value
    read resumes 1 =>
        resume(current)
    write(value : Real) resumes 1 =>
        resume() with (value)

interpret meaning : Scope -> Real
    rule combine = ordinary
    axiom span = read_word

define ordinary(before : Real, result : Real) : Real !{} =
    return result

define read_word(token : String) : Real !{cell, random} =
    let current <- perform cell.read()
    if token == "name" then
        let introduced <- perform random.sample[Bool](site("intro"), Bernoulli(probs=current))
        if introduced then
            return 0.75
        else
            return 0.25
    else
        let first <- perform random.sample[Bool](site("first"), Bernoulli(probs=current))
        perform cell.write(current)
        let stored <- perform cell.read()
        let second <- perform random.sample[Bool](site("second"), Bernoulli(probs=stored))
        return real(first) * real(second)

define bind_right[a : Nat, k : Nat, b : Nat](written : Real, child : Scope__SpanProof(k, b, Wrap(S), lex)) : Real !{random} =
    handle cell with thread(written) in
        meaning[k, b, Wrap(S), lex](child)

define scope_proof[i : Nat, j : Nat, c : Scope__Term, f : Scope__Term](proof : Scope__SpanProof(i, j, c, f)) : Real !{cell, random} =
    case proof motive (start : Nat, end : Nat, cat : Scope__Term, form : Scope__Term) => Real
        Scope__rule_combine[a, k, b](left, right) =>
            let written <- meaning[a, k, Intro, lex](left)
            bind_right[a, k, b](written, right)
        Scope__axiom_span[a, b, cat, form](token) =>
            return 0.0

define select(rows : Scope__Proofs) : Real !{cell, random} =
    case rows motive => Real
        Scope__proof_end =>
            return 0.0
        Scope__proof_entry[i, j, category, form](proof, weight, tail) =>
            scope_proof[i, j, category, form](proof)

define run_rows(rows : Scope__Proofs, p : Real) : Real !{random} =
    handle cell with thread(p) in
        let result <- select(rows)
        let exterior <- perform cell.read()
        return result + exterior

program judge(p : Real) : Token -> Result
    let proofs = parse_proofs(Scope, sentence, 1)
    let returned <- run_rows(proofs, p)
    return returned

export judge
"""

_APPLICATION = "meaning[k, b, Wrap(S), lex](child)"
_LEFT = "let written <- meaning[a, k, Intro, lex](left)"
_MANUAL_ENTRY = "scope_proof[i, j, category, form](proof)"
_EAGER_ENTRY = "meaning[i, j, category, form](proof)"
_PREFOLD = (
    _MANUAL.replace(
        "interpret meaning : Scope -> Real",
        "interpret meaning [pre_fold=combine(Wrap, cell, thread)] : Scope -> Real",
    )
    .replace("rule combine = ordinary", "rule combine = bind_right")
    .replace(_MANUAL_ENTRY, _EAGER_ENTRY)
)


def _prepare(source):
    compiler = Compiler(parse(source))
    module = compiler.qiec_module
    assert module is not None
    restored = loads(dumps(module))
    assert restored == module
    return compiler, restored


def _measure(module, *, mode):
    p = torch.tensor(0.375, dtype=torch.float64, requires_grad=True)
    exact_p = Q(3, 8)
    rows = []
    total = Q()
    owner = next(item for item in module.effects if item.ref.name == "Referent")
    names = {str(operation.id): operation.name for operation in owner.operations}
    instance = next(
        item.entry.instance for item in module.instances if item.name == "cell"
    )
    duplicate = mode == "duplicate"
    eager = mode == "eager"
    escaped = mode == "escape"
    for outcomes in product((False, True), repeat=4 if duplicate else 3):
        intro, first, second = outcomes[-3:]
        sites = {"first": first, "second": second}
        if duplicate:
            sites.update({"intro@0": outcomes[0], "intro@1": intro})
        else:
            sites["intro"] = intro
        execution = run_program(
            module,
            "judge",
            data={"sentence": ("name", "pronouns"), "p": p},
            sites=sites,
            distributions=TensorBackend(),
        )
        referent = Q(3, 4) if intro else Q(1, 4)
        setting = exact_p if eager else referent
        external = referent if escaped else exact_p
        expectation = int(first and second) + external
        weight = exact_p if intro else 1 - exact_p
        weight *= setting if first else 1 - setting
        weight *= setting if second else 1 - setting
        if duplicate:
            weight *= exact_p if outcomes[0] else 1 - exact_p
        torch.testing.assert_close(execution.value, p.new_tensor(float(expectation)))
        torch.testing.assert_close(
            execution.log_joint.exp(), p.new_tensor(float(weight))
        )
        total += weight * expectation
        rows.append(execution.value * execution.log_joint.exp())

        requests = [
            event.detail
            for event in execution.result.trace
            if event.event == "operation.requested"
        ]
        state = [item for item in requests if item["operation"] in names]
        assert [names[item["operation"]] for item in state] == (
            ["read"] * (1 + duplicate) + ["read", "write", "read", "read"]
        )
        assert all(item["instance"] == str(instance) for item in state)
        after_left = (not eager,) * 3 + (escaped,)
        locations = (False,) * (1 + duplicate) + after_left
        for item, local in zip(state, locations, strict=True):
            _, frames, shots = item["address"]
            assert not shots
            assert (
                any(str(name).startswith("bind_right#") for _, name in frames) == local
            )
        draws = [item for item in requests if item["operation"] == str(RANDOM_SAMPLE)]
        word = [
            names[item["operation"]] if item["operation"] in names else "sample"
            for item in requests
            if item["operation"] in names or item["operation"] == str(RANDOM_SAMPLE)
        ]
        assert word == (
            ["read", "sample"] * (1 + duplicate)
            + ["read", "sample", "write", "read", "sample", "read"]
        )
        assert len(draws) == 3 + duplicate
        addresses = [item["address"] for item in (*state, *draws)]
        assert len(set(addresses)) == len(addresses)

    measured = torch.stack(rows).sum()
    (slope,) = torch.autograd.grad(measured, (p,))
    expected = (
        (Q(33, 64), Q(7, 4))
        if eager
        else (Q(11, 16), Q(1))
        if escaped
        else (Q(5, 8), Q(3, 2))
    )
    assert total == expected[0]
    torch.testing.assert_close(measured, p.new_tensor(float(expected[0])))
    torch.testing.assert_close(slope, p.new_tensor(float(expected[1])))


def test_authored_binary_prefold_executes_the_same_indexed_scope_as_the_manual_case():
    printed = module_to_source(parse(_PREFOLD))
    assert module_to_source(parse(printed)) == printed
    compiler, module = _prepare(printed)
    (binding,) = compiler._closed_interpretations
    companion = loads(dumps(binding))
    assert dumps(companion) == dumps(binding)
    companion.validate(module)
    names = {item.name: item for item in module.computations}
    instances = {item.name: item.entry.instance for item in module.instances}
    action = names["bind_right"]
    assert isinstance(action.body, Handle)
    assert action.body.arguments == (Var(local=action.parameters[0]),)
    assert {effect.instance for effect in action.type.effects.entries} == {
        instances["random"]
    }
    assert {effect.instance for effect in names["meaning"].type.effects.entries} == {
        instances["cell"],
        instances["random"],
    }
    interpretation = names["meaning"]
    assert isinstance(interpretation.body, Case)
    rule = next(
        item for item in module.constructors if item.name == "Scope__rule_combine"
    )
    clause = next(
        item for item in interpretation.body.branches if item.constructor == rule.id
    )
    assert isinstance(clause.body, Bind)
    left = clause.body.first
    right = clause.body.then
    assert isinstance(left, Call) and left.callee == interpretation.id
    assert isinstance(right, Call) and right.callee == action.id
    assert left.arguments == (Var(local=clause.fields[0]),)
    assert right.arguments == (
        Var(local=clause.body.binder),
        Var(local=clause.fields[1]),
    )
    point = {"sentence": ("name", "pronouns"), "p": 0.375}
    tape = {"intro": False, "first": True, "second": False}
    original, replayed = (
        run_program(owner, "judge", data=point, sites=tape)
        for owner in (compiler.qiec_module, module)
    )
    original_requests, replayed_requests = (
        tuple(
            (item.detail["operation"], item.detail["instance"], item.detail["address"])
            for item in execution.result.trace
            if item.event == "operation.requested"
        )
        for execution in (original, replayed)
    )
    assert original_requests and original_requests == replayed_requests
    torch.testing.assert_close(original.value, replayed.value)
    torch.testing.assert_close(original.log_joint, replayed.log_joint)
    for source in (_MANUAL, printed):
        _measure(_prepare(source)[1], mode="scoped")


def test_eager_duplicate_and_escaped_read_controls_have_distinct_addressed_runs():
    _measure(_prepare(_MANUAL.replace(_MANUAL_ENTRY, _EAGER_ENTRY))[1], mode="eager")
    repeated = _MANUAL.replace(
        _LEFT, f"{_LEFT.replace('written', 'discarded')}\n            {_LEFT}"
    )
    _measure(_prepare(repeated)[1], mode="duplicate")
    escaped = _MANUAL.replace(
        _APPLICATION,
        f"let result <- {_APPLICATION}\n"
        "        let exterior <- perform cell.read()\n        return result + exterior",
    ).replace(
        "let result <- select(rows)\n        let exterior <- perform cell.read()\n"
        "        return result + exterior",
        "select(rows)",
    )
    _measure(_prepare(escaped)[1], mode="escape")


@pytest.mark.parametrize(
    ("source", "code", "message"),
    (
        (
            _PREFOLD.replace(" [pre_fold=combine(Wrap, cell, thread)]", ""),
            "qiec-call",
            "does not match the closed interpretation",
        ),
        (
            _PREFOLD.replace("pre_fold=combine(Wrap,", "pre_fold=combine(S,"),
            "qiec-kind",
            "requires a unary lexical rule or a contiguous binary lexical rule",
        ),
        (
            _PREFOLD.replace("thread(written)", "thread(0.25)"),
            "qiec-interpretation",
            "initialize its handler with the folded left premise",
        ),
        (
            _PREFOLD.replace(
                _APPLICATION, f"let unused <- {_APPLICATION}\n        {_APPLICATION}"
            ),
            "qiec-interpretation",
            "interpret the unchanged child once",
        ),
        (
            _PREFOLD.replace(
                _APPLICATION,
                f"let answer <- {_APPLICATION}\n"
                "        let escaped <- perform cell.read()\n        return answer + escaped",
            ),
            "qiec-interpretation",
            "interpret the unchanged child once",
        ),
        (
            _PREFOLD.replace(
                "written : Real, child : Scope__SpanProof(k, b, Wrap(S), lex)",
                "child : Scope__SpanProof(k, b, Wrap(S), lex), written : Real",
            ),
            "qiec-call",
            "does not match the closed interpretation",
        ),
    ),
)
def test_binary_prefold_rejects_changed_shapes_and_scope(source, code, message):
    with pytest.raises(QiecDiagnosticError, match=message) as failure:
        _prepare(source)
    assert failure.value.code == code
    assert failure.value.line > 0


def test_binary_companion_rejects_a_different_handler_of_the_same_type():
    compiler, module = _prepare(_PREFOLD)
    (binding,) = compiler._closed_interpretations
    action = next(item for item in module.computations if item.name == "bind_right")
    assert isinstance(action.body, Handle)
    nominal = next(item for item in module.handlers if item.id == action.body.handler)
    other = nominal.with_(
        id=HandlerId.derive(module.module, "handler", "other_thread"),
        name="other_thread",
    )
    replaced = action.with_(body=action.body.with_(handler=other.id))
    forged = module.with_(
        handlers=(*module.handlers, other),
        computations=tuple(
            replaced if item.id == action.id else item for item in module.computations
        ),
    )
    validate_module(forged)
    with pytest.raises(RuleError, match="named handler and instance"):
        loads(dumps(binding)).validate(forged)


def test_binary_prefold_preserves_the_checked_native_deduction_target_boundary():
    with pytest.raises(UnsupportedConstruct, match="deduction-outcomes") as failure:
        transpile(parse(_PREFOLD), target="pyro")
    assert "qiec:capability:deduction-outcomes:judge" in failure.value.kinds


def test_three_argument_diamond_can_name_an_ordinary_lexical_rule():
    source = (
        _PREFOLD.replace("rule combine", "rule diamond")
        .replace("pre_fold=combine(", "pre_fold=diamond(")
        .replace("Scope__rule_combine", "Scope__rule_diamond")
    )
    compiler, module = _prepare(source)
    (binding,) = compiler._closed_interpretations
    expected = next(
        item.id for item in module.constructors if item.name == "Scope__rule_diamond"
    )
    assert binding.interpretation.rule == expected
    loads(dumps(binding)).validate(module)
    _measure(module, mode="scoped")


def test_five_argument_diamond_needs_the_actual_modal_schema_producer():
    source = _PREFOLD.replace(
        "pre_fold=combine(Wrap, cell, thread)",
        "pre_fold=diamond(S, S, cell, thread, false)",
    )
    with pytest.raises(
        QiecDiagnosticError, match="one actual modal schema parser"
    ) as failure:
        _prepare(source)
    assert failure.value.code == "qiec-interpretation"
    assert failure.value.line > 0
