"""Authored finite equations retain their nominal subject and observation."""

from itertools import product

import pytest

from quivers.core.laws import Assumed, Tested as SampledLawEvidence
from quivers.dsl import Compiler, parse
from quivers.dsl.ast_nodes import QiecEffectLawDecl
from quivers.dsl.emit import module_to_source
from quivers.dsl.parser import ParseError
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import EffectLawEvidence, discharge_module, dumps, loads, run_named
from quivers.qiec.effect_law_schema import EffectLawObligation

_SOURCE = """
effect Cell
    read_cell : Unit -> Bool
    write_cell : Bool -> Unit

instance cell : Cell
instance other_cell : Cell

handler state for Cell : Bool -> (Bool * Bool) with (current : Bool) [coverage=total, forwards=none, implementation=authored]
    return answer =>
        return (answer, current)
    read_cell resumes 1 =>
        resume(current)
    write_cell(v : Bool) resumes 1 =>
        resume() with (v)

handler constant for Cell : Bool -> (Bool * Bool) with (current : Bool) [coverage=total, forwards=none, implementation=authored]
    return answer =>
        return (answer, current)
    read_cell resumes 1 =>
        resume(current)
    write_cell(v : Bool) resumes 1 =>
        resume()

define write_read(v : Bool, answers : Bool * Bool) : Bool !{cell} =
    perform cell.write_cell(v)
    let observed <- perform cell.read_cell()
    if observed then
        return answers[1]
    else
        return answers[0]

define write_immediate(v : Bool, answers : Bool * Bool) : Bool !{cell} =
    perform cell.write_cell(v)
    if v then
        return answers[1]
    else
        return answers[0]

define handled_left(v : Bool, answers : Bool * Bool, initial : Bool) : Bool * Bool !{} =
    handle cell with state(initial) in
        write_read(v, answers)

define handled_right(v : Bool, answers : Bool * Bool, initial : Bool) : Bool * Bool !{} =
    handle cell with state(initial) in
        write_immediate(v, answers)
"""
_DECLARATION = (
    "effect_law read_after_write [instance=cell, operations=[write_cell, read_cell], "
    "left=write_read, right=write_immediate, handlers=[state, constant]]\n"
)


# The law held to the handler that satisfies it, and to the one that refutes it.
_CHECKED = _DECLARATION.replace("handlers=[state, constant]", "handlers=[state]")
_REFUTED = _DECLARATION.replace("handlers=[state, constant]", "handlers=[constant]")


def _compiler(source: str = _SOURCE + _CHECKED) -> Compiler:
    return Compiler(
        parse(source), module_name="authored-effect-law", file_path="law.qvr"
    )


def _assumed(declaration: str) -> str:
    """The declaration with ``assumed`` added to its options.

    Parameters
    ----------
    declaration : str
        An ``effect_law`` line ending in its option block.

    Returns
    -------
    str
        The declaration marked as an axiom.
    """
    stripped = declaration.rstrip("\n")
    assert stripped.endswith("]")
    return stripped[:-1] + ", assumed]\n"


def _refuted_obligation(compiler: Compiler) -> EffectLawObligation:
    """The checked law's obligation, held instead to the ``constant`` handler.

    Parameters
    ----------
    compiler : Compiler
        A compiler of the source with the checked law.

    Returns
    -------
    EffectLawObligation
        The obligation a plan is asked for, which ``constant`` refutes.
    """
    module = compiler.qiec_module
    assert module is not None
    (stated,) = compiler.effect_plan("handled_left").laws
    constant = next(item.id for item in module.handlers if item.name == "constant")
    return stated.obligation.with_(handler=constant)


def test_authored_law_checks_the_real_implementation_and_keeps_the_source_observation():
    compiler = _compiler()
    plain = _compiler(_SOURCE)
    module = compiler.qiec_module
    assert module is not None
    assert plain.qiec_module is not None
    assert dumps(module) == dumps(plain.qiec_module)
    plan = compiler.effect_plan("handled_left")
    assert plan.discharge == discharge_module(module)

    names = {handler.id: handler.name for handler in module.handlers}
    reports = {names[item.obligation.handler]: item for item in plan.laws}
    assert {name: report.status for name, report in reports.items()} == {
        "state": "checked",
    }
    requested = _refuted_obligation(compiler)
    (refuted,) = (
        item
        for item in compiler.effect_plan("handled_left", obligations=(requested,)).laws
        if item.obligation == requested
    )
    assert refuted.status == "refuted"
    state = reports["state"].decision
    constant = refuted.decision
    assert state is not None and constant is not None
    assert state.result.checked == 16
    witness = constant.result.counterexample
    assert witness is not None
    operations = {op.name: str(op.id) for op in module.effects[0].operations}
    points = tuple(
        product((False, True), product((False, True), repeat=2), (False, True))
    )
    assert (witness.arguments, witness.left, witness.right) == next(
        ((v, table, initial), (table[initial], initial), (table[v], initial))
        for v, table, initial in points
        if table[initial] != table[v]
    )

    for v, table, initial in points:
        left = run_named(module, "handled_left", (v, table, initial))
        right = run_named(module, "handled_right", (v, table, initial))
        assert left.value == right.value == (table[v], v)
        left_operations, right_operations = (
            [
                event.detail["operation"]
                for event in run.trace
                if event.event == "operation.requested"
            ]
            for run in (left, right)
        )
        assert left_operations == [operations["write_cell"], operations["read_cell"]]
        assert right_operations == [operations["write_cell"]]

    declaration = parse(_SOURCE + _DECLARATION).statements[-1]
    assert isinstance(declaration, QiecEffectLawDecl)
    assert declaration.method == "finite"
    emitted = module_to_source(parse(_SOURCE + _DECLARATION))
    assert module_to_source(parse(emitted)) == emitted
    reparsed = parse(emitted).statements[-1]
    assert isinstance(reparsed, QiecEffectLawDecl)
    assert reparsed.handlers == declaration.handlers
    explicit = _DECLARATION.replace("]]", "], method=finite]")
    assert module_to_source(parse(_SOURCE + explicit)) == emitted
    assert loads(dumps(plan.bundle)) == plan.bundle
    assert plan.check_target("pyro").laws == plan.laws
    assert plan.target_evidence("pyro") == plain.effect_plan(
        "handled_left"
    ).target_evidence("pyro")


def test_a_listed_handler_that_refutes_the_law_is_refused_even_when_assumed():
    for declaration in (_REFUTED, _assumed(_REFUTED)):
        with pytest.raises(QiecDiagnosticError) as raised:
            _ = _compiler(_SOURCE + declaration).qiec_module
        assert raised.value.code == "qiec-effect-law"
        assert raised.value.line == _SOURCE.count("\n") + 1
        assert (
            "effect law `read_after_write` of instance `cell` is refuted by the "
            "listed handler `constant`" in raised.value.message
        )


def test_assumed_and_tested_claims_do_not_override_fresh_authored_law_results():
    compiler = _compiler()
    module = compiler.qiec_module
    assert module is not None
    requested = _refuted_obligation(compiler)
    plain = compiler.effect_plan("handled_left", obligations=(requested,))
    originals = {report.status: report.obligation for report in plain.laws}
    evidence = (
        EffectLawEvidence.for_module(
            module, originals["refuted"], Assumed(declared_by="test", reason="mutant")
        ),
        EffectLawEvidence.for_module(
            module,
            originals["checked"],
            SampledLawEvidence(check="one tuple", cases=1, domain="Boolean tuples"),
        ),
    )
    attached = compiler.effect_plan(
        "handled_left", law_evidence=evidence, obligations=(requested,)
    )
    bounded = compiler.effect_plan(
        "handled_left",
        law_evidence=evidence,
        obligations=(requested,),
        max_assignments=15,
    )
    assert {report.status for report in attached.laws} == {"checked", "refuted"}
    # The law the source states was decided when the module compiled; the
    # assignment bound leaves only the requested obligation unresolved.
    assert {report.obligation: report.status for report in bounded.laws} == {
        originals["checked"]: "checked",
        requested: "unresolved",
    }
    assert all(report.declared_evidence is not None for report in bounded.laws)
    assert attached.discharge == bounded.discharge == plain.discharge
    assert attached.target_evidence("pyro") == bounded.target_evidence("pyro")


@pytest.mark.parametrize(
    ("original", "changed", "reason"),
    [
        ("instance=cell", "instance=other_cell", "incompatible row"),
        ("[write_cell, read_cell]", "[write_cell]", "performed operations"),
        ("right=write_immediate", "right=handled_right", "positional parameter types"),
    ],
)
def test_a_law_the_nominal_check_cannot_decide_is_refused_unless_assumed(
    original, changed, reason
):
    declaration = _CHECKED.replace(original, changed)
    with pytest.raises(QiecDiagnosticError) as raised:
        _ = _compiler(_SOURCE + declaration).qiec_module
    assert raised.value.code == "qiec-effect-law"
    assert "cannot be decided for the listed handler `state`" in raised.value.message
    assert reason in raised.value.message
    assert "adding `assumed` to its options" in raised.value.message

    plan = _compiler(_SOURCE + _assumed(declaration)).effect_plan("handled_left")
    (report,) = plan.laws
    assert report.status == "unresolved"
    assert report.reason is not None
    assert report.reason.startswith("assumed by its declaration: ")
    assert reason in report.reason
    assert plan.discharge == discharge_module(plan.bundle.module)


@pytest.mark.parametrize(
    ("original", "changed", "reason"),
    [
        ("instance=cell", "instance=missing", "unknown instance"),
        ("right=write_immediate", "right=missing", "unknown right computation"),
        ("[write_cell, read_cell]", "[unknown]", "unknown operations"),
        ("[state, constant]", "[unknown]", "unknown handler"),
    ],
)
def test_unknown_law_names_fail_during_normal_qiec_lowering(original, changed, reason):
    compiler = _compiler(_SOURCE + _DECLARATION.replace(original, changed))
    with pytest.raises(QiecDiagnosticError, match=reason) as error:
        _ = compiler.qiec_module
    assert error.value.code == "qiec-effect-law"
    assert error.value.file == "law.qvr"
    assert error.value.line == _SOURCE.count("\n") + 1


def test_duplicate_nominal_law_name_fails_at_second_declaration():
    compiler = _compiler(_SOURCE + _CHECKED + _CHECKED)
    with pytest.raises(
        QiecDiagnosticError, match="already declared for effect"
    ) as error:
        _ = compiler.qiec_module
    assert error.value.line == _SOURCE.count("\n") + 2


@pytest.mark.parametrize(
    ("original", "changed", "reason"),
    [
        ("instance=cell", 'instance="cell"', "needs an identifier"),
        ("operations=[write_cell, read_cell]", "operations=[]", "nonempty distinct"),
        ("handlers=[state, constant]", "handlers=[state, state]", "nonempty distinct"),
        ("handlers=[state, constant]", "handlers=[state, 1]", "nonempty distinct"),
        (
            "left=write_read, ",
            "",
            "missing effect law options left",
        ),
        ("handlers=[state, constant]", "trust=assumed", "unexpected effect law option"),
        (
            "instance=cell",
            "instance=cell, guards=[safe]",
            "unexpected effect law option",
        ),
        (
            "instance=cell",
            "instance=cell, method=unknown",
            "must be finite, polynomial, or rational",
        ),
        ("instance=cell", "instance=cell, method=1", "needs an identifier"),
        (
            "instance=cell",
            "instance=cell, method=rational, method=polynomial",
            "duplicate effect law option",
        ),
        (
            "right=write_immediate",
            "unused=write_immediate",
            "unexpected effect law option",
        ),
        (", right=write_immediate", "", "missing effect law options"),
        (
            "instance=cell",
            "instance=cell, instance=cell",
            "duplicate effect law option",
        ),
    ],
)
def test_law_options_are_exactly_the_typed_declaration(original, changed, reason):
    with pytest.raises(ParseError, match=reason):
        parse(_DECLARATION.replace(original, changed))


def test_interchange_keeps_its_distinct_options() -> None:
    with pytest.raises(ParseError, match="takes only its interchange option"):
        parse("effect_law reorder [interchange=[one, two], method=rational]\n")
