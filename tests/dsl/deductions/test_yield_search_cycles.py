"""Lexical deductions whose unary rules chain through an auxiliary item.

A lexical deduction whose items are not all spans derives an item from its
head symbol and the positions of its yield, and matches the derived item
against a premise's pattern only afterwards. A unary rule keeps the yield,
so the search is bounded exactly when the heads of the unary rules form no
cycle. ``span(I, J, np) |- cat(I, J)`` beside ``cat(I, J) |- span(I, J, S)``
forms the cycle ``span``, ``cat``, ``span`` among heads even though no item
recurs, so the chart computes it. These tests count such a deduction's one
derivation with the auxiliary item holding no data, a string, a value of a
declared family and a term of a local syntax; and they pin which systems
the search takes by observing the reason the head reader gives.
"""

from __future__ import annotations

import pytest

from quivers.dsl.deduction_elaboration import _System
from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.dsl.qiec_lowering import _Elaborator
from quivers.testing.runner import check_module
from tests._qvr_outcomes import qvr_outcomes

HEADER = """import std.semiring

object Token : FinSet 1
object Score : Real 1
"""

PROGRAM = """
program derivations : Token -> Score
    let chart = parse(Bridged, sentence)
    score count = chart.goal_weight()
    return count

test "one word enters the chart through the auxiliary item" [numbers=float64] =
    expect derivations(sentence=["Kim"]) == 1 within 1e-9

test "a word of no category enters no chart" [numbers=float64] =
    expect derivations(sentence=["Lee"]) == 0 within 1e-9
"""


def _bridged(declarations: str, constructor: str, enter: str, finish: str) -> str:
    """A deduction deriving the goal from a lexical span through ``cat``.

    Parameters
    ----------
    declarations : str
        Module declarations the constructor's slot types need.
    constructor : str
        The type of the ``cat`` constructor.
    enter : str
        The ``cat`` item the lexical span derives.
    finish : str
        The ``cat`` item the goal span is derived from.

    Returns
    -------
    str
        The module's source, with its program and tests.
    """
    return (
        HEADER
        + declarations
        + f"""
deduction Bridged[W = std.semiring.Counting] : Token -> Token [start=S, depth=4]
    atoms S, np, vp, w
    constructor cat : {constructor}
    rule enter_np : span(I, J, np) |- {enter}
    rule finish : {finish} |- span(I, J, S)
    lexicon
        "Kim" : np = w
        "Lee" : vp = w
"""
        + PROGRAM
    )


WITHOUT_DATA = _bridged("", "Int, Int -> Item", "cat(I, J)", "cat(I, J)")

WITH_STRING = _bridged(
    "", "Int, Int, String -> Item", 'cat(I, J, "NP")', 'cat(I, J, "NP")'
)

WITH_FAMILY = _bridged(
    """
family Label : Type deriving (Eq, Show)
    constructor Nominal : Label
    constructor Verbal : Label
""",
    "Int, Int, Label -> Item",
    "cat(I, J, Nominal)",
    "cat(I, J, Nominal)",
)

WITH_SYNTAX = _bridged(
    """
syntax Labels
    sorts
        Label : object
    constructors
        Nominal : Label
        Verbal : Label
""",
    "Int, Int, Labels.Label -> Item",
    "cat(I, J, Nominal)",
    "cat(I, J, Nominal)",
)

ACYCLIC = (
    HEADER
    + """
deduction Bridged[W = std.semiring.Counting] : Token -> Token [start=S, depth=4]
    atoms S, np, vp, w
    constructor cat : Int, Int -> Item
    rule enter_np : span(I, J, np) |- cat(I, J)
    rule clause : cat(I, J), span(J, K, vp) |- span(I, K, S)
    lexicon
        "Kim" : np = w
        "runs" : vp = w

program derivations : Token -> Score
    let chart = parse(Bridged, sentence)
    score count = chart.goal_weight()
    return count

test "a subject and its verb derive the clause once" [numbers=float64] =
    expect derivations(sentence=["Kim", "runs"]) == 1 within 1e-9

test "a verb before its subject derives no clause" [numbers=float64] =
    expect derivations(sentence=["runs", "Kim"]) == 0 within 1e-9
"""
)


def _run(source: str) -> tuple[dict[str, str], list[str | None]]:
    """Each test's outcome and every reason the head reader gave.

    Parameters
    ----------
    source : str
        The module's source.

    Returns
    -------
    tuple[dict[str, str], list[str | None]]
        Each test's status by title, and each answer of the head reader,
        ``None`` where the search by yields applies.
    """
    reasons: list[str | None] = []
    original = _Elaborator._read_heads

    def observed(self: _Elaborator, system: _System) -> str | None:
        reason = original(self, system)
        reasons.append(reason)
        return reason

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_Elaborator, "_read_heads", observed)
        flat = interpret_source(source, loader=MappingLoader({}))
        expansion = expand_meta(flat.module, module_name="main", file_path="main.qvr")
        checked = check_module(expansion.module, "main.qvr")
        outcomes = qvr_outcomes(checked, expansion.module.tests)
    return outcomes, reasons


@pytest.mark.parametrize(
    "source",
    [WITHOUT_DATA, WITH_STRING, WITH_FAMILY, WITH_SYNTAX],
    ids=["no-data", "string", "family", "syntax"],
)
def test_a_chain_through_an_auxiliary_item_counts_its_one_derivation(
    source: str,
) -> None:
    """The goal has one derivation, through ``cat``, whatever ``cat`` holds,
    and the chart computes it, since the unary rules' heads form a cycle."""
    outcomes, reasons = _run(source)
    assert set(outcomes.values()) == {"passed"}, outcomes
    assert reasons and all(
        reason is not None and "unary rules whose heads form a cycle" in reason
        for reason in reasons
    ), reasons


def test_unary_rules_whose_heads_form_no_cycle_keep_the_search() -> None:
    """A unary rule into ``cat`` beside a binary rule out of it leaves the
    heads of the unary rules acyclic, so the search by yields derives the
    clause; a binary rule shrinks each premise's yield and joins no cycle."""
    outcomes, reasons = _run(ACYCLIC)
    assert set(outcomes.values()) == {"passed"}, outcomes
    assert reasons and all(reason is None for reason in reasons), reasons
