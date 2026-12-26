"""Exhaust finite value observations of opposite authored handler stacks."""

from itertools import product
from pathlib import Path

import pytest

from quivers.dsl import Compiler, parse
from quivers.dsl import loads as load_source
from quivers.dsl._effect_law_declarations import _check_effect_interchanges
from quivers.dsl.ast_nodes import QiecEffectLawDecl, QiecHandlerInterchangeDecl
from quivers.dsl.emit import module_to_source
from quivers.dsl.parser import ParseError
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import FiniteHandlerInterchange, check_finite_handler_interchange
from quivers.qiec.execution import run_named
from quivers.qiec.laws import FiniteLawLimit, FiniteLawUnsupported
from quivers.qiec.module import QiecModule
from quivers.qiec.serialization import dumps, loads
from quivers.qiec.numbers import host_value


_DOC = Path(__file__).resolve().parents[2] / "docs/api/qiec/effects.md"


def _source() -> str:
    section = _DOC.read_text().split("## Finite handler interchange", 1)[1]
    return section.split("\n```qvr\n", 1)[1].split("\n```", 1)[0] + "\n"


def _module(source: str) -> QiecModule:
    module = load_source(source).qiec
    assert isinstance(module, QiecModule)
    return module


def _statement(module: QiecModule, left: str, right: str) -> FiniteHandlerInterchange:
    names = {entry.name: entry.id for entry in module.computations}
    return FiniteHandlerInterchange(left=names[left], right=names[right])


def test_independent_cells_agree_on_all_inputs_and_round_trip():
    module = _module(_source())
    law = _statement(module, "cells_lr", "cells_rl")
    decoded = loads(dumps(law))
    assert isinstance(decoded, FiniteHandlerInterchange) and decoded == law
    decoded_module = loads(dumps(module))
    assert isinstance(decoded_module, QiecModule)
    decision = check_finite_handler_interchange(decoded_module, decoded)
    assert decision.counterexample is None and decision.checked == 8
    for arguments in product((False, True), repeat=3):
        _, initial_right, written = arguments
        for name in ("cells_lr", "cells_rl"):
            value = host_value(run_named(decoded_module, name, arguments).value)
            assert value is (initial_right == written)
    with pytest.raises(FiniteLawLimit, match="8 assignments"):
        check_finite_handler_interchange(decoded_module, decoded, max_assignments=7)


def test_choice_and_state_have_a_separating_assignment():
    module = _module(_source())
    law = _statement(module, "state_first", "choice_first")
    decision = check_finite_handler_interchange(module, law)
    assert decision.counterexample is not None
    witness = decision.counterexample
    assert (witness.arguments, witness.left, witness.right) == ((False,), True, False)


@pytest.mark.parametrize(
    ("changed", "needle", "replacement", "diagnostic"),
    (
        (
            "cells_rl",
            "handle left_cell with state(a)",
            "handle left_cell with state(b)",
            "change a handler installation",
        ),
        ("cells_rl", "two_cells(new)", "two_cells(a)", "same named call"),
    ),
)
def test_equal_return_values_do_not_validate_a_different_statement(
    changed, needle, replacement, diagnostic
):
    prefix, suffix = _source().split(f"define {changed}", 1)
    mutant = _module(
        prefix + f"define {changed}" + suffix.replace(needle, replacement, 1)
    )
    with pytest.raises(FiniteLawUnsupported, match=diagnostic):
        check_finite_handler_interchange(
            mutant, _statement(mutant, "cells_lr", changed)
        )


def test_compiler_plan_keeps_each_interchange_status_and_refusal():
    compiler = Compiler(parse(_source()), module_name="finite-interchange")
    module = compiler.qiec_module
    assert isinstance(module, QiecModule)
    statements = (
        _statement(module, "cells_lr", "cells_rl"),
        _statement(module, "state_first", "choice_first"),
        _statement(module, "cells_lr", "state_first"),
    )
    working = compiler.effect_plan("cells_lr", interchanges=statements)
    assert tuple(report.status for report in working.interchanges) == (
        "checked",
        "refuted",
        "unresolved",
    )
    assert (
        working.interchanges[2].reason
        == "interchange sides need identical named inputs"
    )
    bounded = compiler.effect_plan(
        "cells_lr", interchanges=statements, max_assignments=7
    )
    assert tuple(report.status for report in bounded.interchanges) == (
        "unresolved",
        "refuted",
        "unresolved",
    )


_AUTHORED = """effect_law independent_cells [interchange=[cells_lr, cells_rl]]
"""
_REFUTED = """effect_law state_choice [interchange=[state_first, choice_first]]
"""
_LEGACY_LAW = """
define write_read(new : Bool) : Bool !{left_cell} =
    perform left_cell.put(new)
    perform left_cell.get()

define write_return(new : Bool) : Bool !{left_cell} =
    perform left_cell.put(new)
    return new

effect_law read_after_write [instance=left_cell, operations=[put, get], left=write_read, right=write_return, handlers=[state]]
"""


def test_source_declares_named_checks_alongside_legacy_and_host_observations():
    source = _source() + _LEGACY_LAW
    syntax = parse(source + _AUTHORED)
    first = syntax.statements[-1]
    assert isinstance(first, QiecHandlerInterchangeDecl)
    assert (first.name, first.left, first.right, first.assumed) == (
        "independent_cells",
        "cells_lr",
        "cells_rl",
        False,
    )
    assert isinstance(syntax.statements[-2], QiecEffectLawDecl)
    emitted = module_to_source(syntax)
    assert _AUTHORED.splitlines()[0] in emitted

    plain = Compiler(parse(source), module_name="authored-interchange")
    compiler = Compiler(parse(emitted), module_name="authored-interchange")
    reference = Compiler(syntax, module_name="authored-interchange")
    plain_plan = plain.effect_plan("cells_lr")
    module = reference.qiec_module
    assert module is not None
    host = _statement(module, "cells_rl", "cells_lr")
    contrary = _statement(module, "state_first", "choice_first")
    plan = reference.effect_plan("cells_lr", interchanges=(host, contrary))
    assert tuple((report.name, report.status) for report in plan.interchanges) == (
        ("independent_cells", "checked"),
        (None, "checked"),
        (None, "refuted"),
    )
    authored, requested, refuted = plan.interchanges
    assert requested.statement == host and refuted.statement == contrary
    positive = authored.decision
    assert positive is not None and positive.checked == 8
    negative = refuted.decision
    assert negative is not None and negative.counterexample is not None
    witness = negative.counterexample
    assert (witness.arguments, witness.left, witness.right) == ((False,), True, False)

    assert tuple(report.status for report in plan.laws) == ("checked",)
    assert plan.laws == plain_plan.laws
    assert plan.discharge == plain_plan.discharge
    assert plan.stages == plain_plan.stages
    assert dumps(plan.bundle.module) == dumps(plain_plan.bundle.module)
    assert loads(dumps(authored.statement)) == authored.statement
    emitted_module = compiler.qiec_module
    assert emitted_module is not None
    assert (
        compiler.effect_plan(
            "cells_lr",
            interchanges=(
                _statement(emitted_module, "cells_rl", "cells_lr"),
                _statement(emitted_module, "state_first", "choice_first"),
            ),
        ).interchanges
        == plan.interchanges
    )

    # The request's bounds apply to the interchanges it asks for; the
    # declared one reports the judgement compilation made of it.
    bounded = reference.effect_plan("cells_lr", interchanges=(host,), max_assignments=7)
    assert tuple((report.name, report.status) for report in bounded.interchanges) == (
        ("independent_cells", "checked"),
        (None, "unresolved"),
    )
    reason = bounded.interchanges[1].reason
    assert reason is not None and "8 assignments" in reason


@pytest.mark.parametrize("marker", ("", ", assumed"))
def test_a_refuted_interchange_is_refused_marked_or_not(marker):
    """The finite method refutes ``state_choice``; ``assumed`` never weakens
    a decided check."""
    declaration = _REFUTED.replace("]]", f"]{marker}]")
    compiler = Compiler(
        parse(_source() + _AUTHORED + declaration), module_name="refuted-interchange"
    )
    with pytest.raises(QiecDiagnosticError, match="is refuted") as error:
        _ = compiler.qiec_module
    assert error.value.code == "qiec-effect-interchange"
    assert "`state_choice` of `state_first` and `choice_first`" in str(error.value)
    assert error.value.line == len((_source() + _AUTHORED).splitlines()) + 1
    # Control: the module without the refuted claim compiles.
    assert Compiler(parse(_source() + _AUTHORED), module_name="refuted-interchange")


def test_a_marked_interchange_the_method_decides_is_still_checked():
    """``assumed`` on an interchange the method checks records nothing."""
    source = _source() + _AUTHORED.replace("]]", "], assumed]")
    compiler = Compiler(parse(source), module_name="checked-assumed-interchange")
    module = compiler.qiec_module
    assert module is not None
    assert _check_effect_interchanges(parse(source), module, "x.qvr") == ()
    (report,) = compiler.effect_plan("cells_lr").interchanges
    assert report.status == "checked" and report.reason is None


def _wrong_installation() -> str:
    """The example with ``cells_rl`` installing ``left_cell`` at ``b``."""
    prefix, suffix = _source().split("define cells_rl", 1)
    return (
        prefix
        + "define cells_rl"
        + suffix.replace(
            "handle left_cell with state(a)", "handle left_cell with state(b)", 1
        )
    )


def test_an_undecidable_interchange_is_refused_unless_assumed():
    """A pair outside the finite fragment is not a checked interchange."""
    compiler = Compiler(
        parse(_wrong_installation() + _AUTHORED), module_name="wrong-interchange-scope"
    )
    with pytest.raises(
        QiecDiagnosticError,
        match="cannot be decided by the finite method: interchange sides change "
        "a handler installation; an interchange the compiler cannot decide may "
        "be stated as an axiom by adding `assumed` to its options",
    ) as error:
        _ = compiler.qiec_module
    assert error.value.code == "qiec-effect-interchange"


def test_source_interchange_leaves_a_value_equal_wrong_installation_assumed():
    """Marked ``assumed``, the undecidable pair is recorded, not checked."""
    source = _wrong_installation() + _AUTHORED.replace("]]", "], assumed]")
    compiler = Compiler(parse(source), module_name="wrong-interchange-scope")
    module = compiler.qiec_module
    assert module is not None
    (record,) = _check_effect_interchanges(parse(source), module, "x.qvr")
    assert (record.name, record.left, record.right, record.reason) == (
        "independent_cells",
        "cells_lr",
        "cells_rl",
        "interchange sides change a handler installation",
    )
    assert (record.file, record.line) == (
        "x.qvr",
        len(_wrong_installation().splitlines()) + 1,
    )
    plan = compiler.effect_plan("cells_lr")
    (original,) = plan.interchanges
    assert original.name == "independent_cells" and original.status == "unresolved"
    assert original.reason == (
        "assumed by its declaration: interchange sides change a handler installation"
    )
    for arguments in product((False, True), repeat=3):
        left, right = (
            host_value(run_named(plan.bundle.module, name, arguments).value)
            for name in ("cells_lr", "cells_rl")
        )
        assert left == right == (arguments[1] == arguments[2])


@pytest.mark.parametrize(
    ("options", "message"),
    (
        ("interchange=cells_lr", "distinct identifier list"),
        ("interchange=[cells_lr]", "exactly two wrapper names"),
        ("interchange=[cells_lr, cells_rl, state_first]", "exactly two wrapper names"),
        ("interchange=[cells_lr, cells_lr]", "distinct identifier list"),
        ("interchange=[cells_lr, 1]", "distinct identifier list"),
        (
            "interchange=[cells_lr, cells_rl], instance=left_cell",
            "only its interchange option",
        ),
        (
            "interchange=[cells_lr, cells_rl], interchange=[choice_first, state_first]",
            "duplicate effect law option",
        ),
    ),
)
def test_source_interchange_rejects_malformed_options(options, message):
    with pytest.raises(ParseError, match=message):
        parse(_source() + f"effect_law malformed [{options}]\n")


@pytest.mark.parametrize(
    ("declaration", "message"),
    (
        ("effect_law wrong [interchange=[cells_lr, state]]", "unknown wrapper `state`"),
        (
            "effect_law wrong [interchange=[missing, cells_rl]]",
            "unknown wrapper `missing`",
        ),
        (
            "effect_law independent_cells [interchange=[state_first, choice_first]]",
            "is already declared",
        ),
    ),
)
def test_source_interchange_resolves_only_distinct_named_wrappers(declaration, message):
    compiler = Compiler(
        parse(_source() + _AUTHORED + declaration + "\n"),
        module_name="missing-interchange-scope",
    )
    with pytest.raises(QiecDiagnosticError, match=message) as error:
        _ = compiler.qiec_module
    assert error.value.code == "qiec-effect-interchange"
