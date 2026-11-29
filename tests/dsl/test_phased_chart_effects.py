"""Execute a finite state effect through original ground chart rules."""

from fractions import Fraction
from itertools import product

import pytest
import torch

from quivers.continuous.tensor_backend import TensorBackend
from quivers.dsl import Compiler, parse
from quivers.qiec import (
    RANDOM_SAMPLE,
    Perform,
    dumps,
    loads,
    run_named,
    run_program,
)
from quivers.qiec._proof_interpretation import PrefoldInterpretationDecl
from quivers.qiec.discharge import _subterms
from quivers.qiec.evaluator import RuntimeConstructor

_SOURCE = """\
object Token : {context_false, context_true, seed}
object Result : Real 1

deduction Phased : Token -> Token [semiring=LogProb, start=S]
    atoms span, Env, A, Eta, Closed, Joined, Dia, S, lex
    rule unit : span(I, J, A, lex) |- span(I, J, Eta, lex)
    rule close : span(I, J, Eta, lex) |- span(I, J, Closed, lex)
    rule join : span(I, J, Closed, lex) |- span(I, J, Joined, lex)
    rule counit : span(I, J, Joined, lex) |- span(I, J, Dia(S), lex)
    rule eject : span(I, K, Env, lex), span(K, J, Dia(S), lex) |- span(I, J, S, lex)
    lexicon
        "context_false" : Env = lex
        "context_true" : Env = lex
        "seed" : A = lex

effect Cell
    read : Unit -> Bool
    write : Bool -> Unit

effect Bias
    rate : Unit -> Real

instance cell : Cell
instance bias : Bias
instance random : Random

handler thread for Cell : __VALUE__ -> __VALUE__ with (current : __VALUE__) [coverage=total, forwards=none, implementation=authored]
    return value =>
        return value
    read resumes 1 =>
        resume(current[0])
    write(next : Bool) resumes 1 =>
        resume() with ((next, false, false, false, false, false, false))

handler measure for Bias : __VALUE__ -> __VALUE__ with (p : Real) [coverage=total, forwards=none, implementation=authored]
    return value =>
        return value
    rate resumes 1 =>
        resume(p)

interpret meaning [pre_fold=eject(Dia, cell, thread)] : Phased -> __VALUE__
    rule unit = eta
    rule close = close_rows
    rule join = join_rows
    rule counit = evaluate_rows
    rule eject = eject_context
    axiom span = lexical

define lexical(token : String) : __VALUE__ !{bias, random} =
    if token == "seed" then
        let p <- perform bias.rate()
        let a <- perform random.sample[Bool](site("lexical"), Bernoulli(probs=p))
        return (a, false, false, false, false, false, false)
    else
        let e = token == "context_true"
        return (e, false, false, false, false, false, false)

define eta(value : __VALUE__) : __VALUE__ !{} =
    let a = value[0]
    return (a, false, a, true, a, false, false)

define close_rows(unit_rows : __VALUE__) : __VALUE__ !{} =
    let x = unit_rows[2]
    let y = unit_rows[4]
    let opposite_x = not x
    let opposite_y = not y
    return (unit_rows[0], true, opposite_x, x, false, y, opposite_y)

define select_row(e : Bool, on_false : Bool, on_true : Bool) : Bool !{} =
    if e then
        return on_true
    else
        return on_false

define join_rows(outer : __VALUE__) : __VALUE__ !{} =
    let v0 <- select_row(outer[1], outer[2], outer[3])
    let v1 <- select_row(outer[4], outer[5], outer[6])
    return (outer[0], outer[1], v0, outer[4], v1, false, false)

define evaluate_rows(rows : __VALUE__) : __VALUE__ !{cell} =
    let e <- perform cell.read()
    let read <- select_row(e, rows[2], rows[4])
    let marker <- select_row(e, rows[1], rows[3])
    perform cell.write(marker)
    let updated <- perform cell.read()
    return (rows[0], read, updated, e, false, false, false)

define eject_context[i : Nat, k : Nat, j : Nat](ctx : __VALUE__, child : Phased__SpanProof(k, j, Dia(S), lex)) : __VALUE__ !{bias, random} =
    handle cell with thread(ctx) in
        meaning[k, j, Dia(S), lex](child)

define response(rows : Phased__Proofs) : __VALUE__ !{bias, cell, random} =
    case rows motive => __VALUE__
        Phased__proof_end =>
            return (false, false, false, false, false, false, false)
        Phased__proof_entry[i, j, cat, form](proof, weight, tail) =>
            let first <- meaning[i, j, cat, form](proof)
            let selected = first[1]
            if first[0] == selected then
                return (first[2] != first[3], false, false, false, false, false, false)
            else
                return (false, false, false, false, false, false, false)

define fit(rows : Phased__Proofs, p : Real) : __VALUE__ !{random} =
    handle bias with measure(p) in
        handle cell with thread((false, false, false, false, false, false, false)) in
            response(rows)

program judge(p : Real) : Token -> Result
    let rows = parse_proofs(Phased, sentence, 1)
    let returned <- fit(rows, p)
    let observed = returned[0]
    return observed

export judge

program attest : Token -> Result
    let rows = parse_proofs(Phased, sentence, 1)
    return rows
""".replace("__VALUE__", "(Bool * Bool * Bool * Bool * Bool * Bool * Bool)")

_RERUN = _SOURCE.replace(
    "            let selected = first[1]",
    "            let repeated <- meaning[i, j, cat, form](proof)\n"
    "            let selected = repeated[1]",
)
_STALE = _SOURCE.replace(
    "select_row(outer[1], outer[2], outer[3])",
    "select_row(false, outer[2], outer[3])",
).replace(
    "select_row(outer[4], outer[5], outer[6])",
    "select_row(true, outer[5], outer[6])",
)
_LOST_WRITE = _SOURCE.replace(
    "resume() with ((next, false, false, false, false, false, false))",
    "resume()",
)


def _compile(source):
    compiler = Compiler(parse(source), module_name="phased-chart")
    executable = compiler.qiec_module
    assert executable is not None
    module = loads(dumps(executable))
    (binding,) = compiler._closed_interpretations
    companion = loads(dumps(binding))
    companion.validate(module)
    return module, companion


@pytest.fixture(scope="module")
def checked():
    return _compile(_SOURCE)


def test_ordered_chart_actions_keep_the_actual_rule_owners(checked):
    module, binding = checked
    names = {item.id: item.name for item in module.computations}
    rules = binding.presentation.constructors_by_id
    assert isinstance(binding.interpretation, PrefoldInterpretationDecl)
    assert rules[binding.interpretation.rule].name == "Phased__rule_eject"
    assert {
        rules[rule].name: names[action]
        for rule, action in binding.interpretation.operations
    } == {
        "Phased__axiom_span": "lexical",
        "Phased__rule_unit": "eta",
        "Phased__rule_close": "close_rows",
        "Phased__rule_join": "join_rows",
        "Phased__rule_counit": "evaluate_rows",
        "Phased__rule_eject": "eject_context",
    }
    chart = run_program(
        module, "attest", data={"sentence": ("context_true", "seed")}, sites={}
    ).value
    assert isinstance(chart, RuntimeConstructor)
    root, raw_weight, tail = chart.fields
    assert raw_weight == 0
    assert isinstance(tail, RuntimeConstructor) and not tail.fields
    assert isinstance(root, RuntimeConstructor)
    assert rules[root.constructor].name == "Phased__rule_eject"
    left, right = root.fields
    assert isinstance(left, RuntimeConstructor)
    assert rules[left.constructor].name == "Phased__axiom_span"
    assert left.fields == ("context_true",)
    for phase in ("counit", "join", "close", "unit"):
        assert isinstance(right, RuntimeConstructor)
        assert rules[right.constructor].name == "Phased__rule_" + phase
        (right,) = right.fields
    assert isinstance(right, RuntimeConstructor)
    assert rules[right.constructor].name == "Phased__axiom_span"
    assert right.fields == ("seed",)


def test_unit_closure_and_join_on_the_checked_product(checked):
    module, _ = checked
    for value in (False, True):
        seed = (value, False, False, False, False, False, False)
        unit = run_named(module, "eta", (seed,), record_trace=False).value
        assert unit == (value, False, value, True, value, False, False)
        closed = run_named(module, "close_rows", (unit,), record_trace=False).value
        # The outer state switches. Each inner closure returns the lexical
        # value precisely when the supplied inner state equals that switch.
        assert closed == (value, True, not value, value, False, value, not value)

    # Enumerate both outer states and all four possible inner Boolean tables
    # for each row. The passive first coordinate is carried independently.
    basis = list(product((False, True), repeat=2))
    rows = tuple(product((False, True), basis))
    for carried, row_false, row_true in product((False, True), rows, rows):
        expected = [carried]
        flattened = [carried]
        for transported, inner in (row_false, row_true):
            flattened.extend((transported, *inner))
            expected.extend((transported, inner[transported]))
        value = run_named(
            module, "join_rows", (tuple(flattened),), record_trace=False
        ).value
        assert value == (*expected, False, False)


def _sites(module, name):
    computation = next(item for item in module.computations if item.name == name)
    return tuple(
        (str(term.request.operation), str(term.request.origin.static_site))
        for term in _subterms(computation.body)
        if isinstance(term, Perform)
    )


def _replay(module, tokens, probability, outcomes):
    sites = (
        {"lexical": outcomes[0]}
        if len(outcomes) == 1
        else {f"lexical@{i}": value for i, value in enumerate(outcomes)}
    )
    return run_program(
        module,
        "judge",
        data={"sentence": tokens, "p": probability},
        sites=sites,
        distributions=TensorBackend(),
    )


def _call_frames(names):
    return tuple(("call", name) for name in names)


@pytest.mark.parametrize("rerun", (False, True))
def test_copy_and_resampling_have_different_addressed_laws(checked, rerun):
    module = _compile(_RERUN)[0] if rerun else checked[0]
    p0 = Fraction(3, 8)
    p = torch.tensor(float(p0), dtype=torch.float64, requires_grad=True)
    (sample,) = (
        site for op, site in _sites(module, "lexical") if op == str(RANDOM_SAMPLE)
    )
    cell = next(item.entry.instance for item in module.instances if item.name == "cell")
    cell_sites = _sites(module, "evaluate_rows")
    assert len(cell_sites) == 3
    head = ("judge#1", "fit#3", "response#4")
    sample_names = (
        (
            "eject_context#8",
            "meaning#9",
            "meaning#10",
            "meaning#11",
            "meaning#12",
            "lexical#14",
        ),
    )
    reader_names = (("eject_context#8", "evaluate_rows#20"),)
    if rerun:
        sample_names += (
            (
                "eject_context#26",
                "meaning#27",
                "meaning#28",
                "meaning#29",
                "meaning#30",
                "lexical#32",
            ),
        )
        reader_names += (("eject_context#26", "evaluate_rows#38"),)

    for context in ("context_false", "context_true"):
        exact = Fraction()
        weighted = []
        for draws in product((False, True), repeat=2 if rerun else 1):
            result = _replay(module, (context, "seed"), p, draws)
            accepted = draws[0] == draws[-1]
            assert bool(result.value) == accepted
            weight = Fraction(1)
            for draw in draws:
                weight *= p0 if draw else 1 - p0
            exact += weight * accepted
            assert result.log_joint is not None
            torch.testing.assert_close(
                result.log_joint.exp(), p.new_tensor(float(weight))
            )
            assert isinstance(result.value, torch.Tensor)
            weighted.append(result.log_joint.exp() * result.value.to(p.dtype))
            requests = tuple(
                event.detail
                for event in result.result.trace
                if event.event == "operation.requested"
            )
            expected_requests = []
            for sample_path, state_path in zip(sample_names, reader_names, strict=True):
                expected_requests.append(
                    (
                        str(RANDOM_SAMPLE),
                        (sample, _call_frames((*head, *sample_path)), ()),
                    )
                )
                expected_requests.extend(
                    (op, (site, _call_frames((*head, *state_path)), ()))
                    for op, site in cell_sites
                )
            assert tuple(
                (item["operation"], item["address"])
                for item in requests
                if item["instance"] == str(cell)
                or item["operation"] == str(RANDOM_SAMPLE)
            ) == tuple(expected_requests)

        measured = torch.stack(weighted).sum()
        (derivative,) = torch.autograd.grad(measured, (p,))
        expected, slope = (Fraction(17, 32), Fraction(-1, 2)) if rerun else (1, 0)
        assert exact == expected
        torch.testing.assert_close(measured, p.new_tensor(float(expected)))
        torch.testing.assert_close(derivative, p.new_tensor(float(slope)))


@pytest.mark.parametrize("source", (_STALE, _LOST_WRITE), ids=("stale", "lost-write"))
def test_changed_state_semantics_does_not_pass_the_chart_observer(source):
    module, _ = _compile(source)
    probability = torch.tensor(0.375, dtype=torch.float64)
    for context, draw in product(("context_false", "context_true"), (False, True)):
        execution = _replay(module, (context, "seed"), probability, (draw,))
        assert not bool(execution.value)
