"""The engine reads ``span`` by position only when it has the chart item's slots.

A lexical deduction's chart item is ``span(i, j, category)``: the tokens
from ``i`` to ``j`` derive the category. A deduction may also declare an
atom spelled ``span`` that it never applies, or applies with other slots;
without a lexicon that atom is an ordinary symbol, and the deduction means
what it would mean under any other name. With a lexicon the chart owns
``span``, and a rule that gives it other slots is refused.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.testing.runner import run_module

_UNUSED = """\
import std.semiring

object Word : FinSet 32

deduction CCG[W = std.semiring.Boolean] : Word -> Word [start=S, depth=7]
    atoms ATOMS

define none() : CCG.WeightedItems !{} =
    CCG.goals(CCG.weighted_nil)

define given() : CCG.WeightedItems !{} =
    CCG.goals(CCG.weighted_cons(CCG.S, true, CCG.weighted_cons(CCG.NP, true, CCG.weighted_nil)))

test "no facts derive no goal" =
    expect none() == CCG.weighted_nil

test "a goal fact is its own goal" =
    expect given() == CCG.weighted_cons(CCG.S, true, CCG.weighted_nil)
"""

_OTHER_SLOTS = """\
import std.semiring

object Token : FinSet 2

deduction G[W = std.semiring.Boolean] : Token -> Token [start=S]
    atoms span, S, NP
    rule lift : span(NP) |- S

define goals() : G.WeightedItems !{} =
    G.goals(G.weighted_cons(G.span(G.NP), true, G.weighted_nil))

test "the rule derives the start symbol" =
    expect goals() == G.weighted_cons(G.S, true, G.weighted_nil)
"""

_CHART_OWNS_SPAN = """\
import std.semiring

object Token : FinSet 2

deduction G[W = std.semiring.Boolean] : Token -> Token [start=S]
    atoms span, S, NP, word
    rule lift : span(NP) |- S
    lexicon
        "word" : NP = word
"""


def _run(source: str, tmp_path: Path) -> list[tuple[str, str]]:
    """Run a module's tests.

    Parameters
    ----------
    source : str
        The module.
    tmp_path : Path
        Where to write it.

    Returns
    -------
    list[tuple[str, str]]
        Each test's name and status; an error loading the module fails.
    """
    path = tmp_path / "main.qvr"
    path.write_text(source, encoding="utf-8")
    report = run_module(path, None, roots=(tmp_path,))
    assert not report.error, report.error
    return [(result.name, result.status) for result in report.results]


@pytest.mark.parametrize(
    "atoms", ["S, NP, span", "S, NP"], ids=["span-declared", "span-not-declared"]
)
def test_a_deduction_without_rules_derives_only_its_facts(
    atoms: str, tmp_path: Path
) -> None:
    assert _run(_UNUSED.replace("ATOMS", atoms), tmp_path) == [
        ("no facts derive no goal", "passed"),
        ("a goal fact is its own goal", "passed"),
    ]


def test_a_span_with_other_slots_is_an_ordinary_symbol(tmp_path: Path) -> None:
    assert _run(_OTHER_SLOTS, tmp_path) == [
        ("the rule derives the start symbol", "passed")
    ]


def test_a_lexicon_owns_span(tmp_path: Path) -> None:
    path = tmp_path / "main.qvr"
    path.write_text(_CHART_OWNS_SPAN, encoding="utf-8")
    report = run_module(path, None, roots=(tmp_path,))
    assert "uses 'NP' at slot 0 of 'span', which holds a chart position" in (
        report.error or ""
    )
