"""The syntactic layer of std.grammar.ccg is the reduct of the semantic one.

``std.grammar.ccg.semantics`` repeats every combinator of
``std.grammar.ccg`` over items ``span(I, J, X, M)`` that carry a meaning,
which each rule builds from its premises' meanings alone. Forgetting the
meanings must then give the syntactic chart: an item ``span(I, J, X)`` is
derived exactly when some ``span(I, J, X, M)`` is (Boolean), and its number
of derivations is the sum over ``M`` of theirs (Counting). The law is
checked on the gallery's CCG sentences for application alone, for
composition of degree one, and for composition of every degree, and it
fails when a combinator is dropped from one layer only. The meanings
themselves are pinned: every item's meaning has the beta normal form the
combinator B^n gives it, recorded in ``golden/semantic_normal_forms.json``.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from functools import cache
import json
from pathlib import Path

import pytest

from quivers.dsl import loads
from quivers.stochastic.agenda import ChartView
from tests.stdlib._lambda import normal_form

NORMAL_FORMS = Path(__file__).resolve().parent / "golden" / "semantic_normal_forms.json"
"""Each sentence's items: start, end, category, the beta normal form of
the meaning, and the number of derivations of the items with that form."""

SENTENCES = tuple(
    json.loads(
        (
            Path(__file__).resolve().parents[1]
            / "dsl"
            / "deductions"
            / "golden"
            / "ccg_charts.json"
        ).read_text()
    )
)
"""The gallery CCG's showcase sentences, one per combinator."""

LEXICON = (
    ("the", "Fwd(NP, N)"),
    ("cat", "N"),
    ("dog", "N"),
    ("Mary", "NP"),
    ("Mary", "Fwd(S, Bwd(S, NP))"),
    ("saw", "Fwd(Bwd(S, NP), NP)"),
    ("sleeps", "Bwd(S, NP)"),
    ("purrs", "Bwd(S, NP)"),
    ("whom", "Fwd(Bwd(N, N), Fwd(S, NP))"),
    ("that", "Fwd(Bwd(N, N), Bwd(S, NP))"),
    ("probably", "Fwd(S, S)"),
    ("today", "Bwd(S, S)"),
    ("yesterday", "Bwd(Bwd(S, NP), Bwd(S, NP))"),
)
"""The gallery CCG's lexicon; each word's meaning is its own constant."""

COMBINATORS = {
    "application": "Application",
    "composition of degree one": "Composition[n <= 1]",
    "composition": "Composition",
}


def _atom(word: str) -> str:
    return word.lower()


def _source(semiring: str, syntactic: str, semantic: str) -> str:
    """Both layers over one lexicon, extending the given combinators."""
    atoms = ", ".join(sorted({_atom(word) for word, _ in LEXICON}))
    plain = "\n".join(
        f'        "{word}" : {category} = {_atom(word)}' for word, category in LEXICON
    )
    return f"""import std.grammar.ccg as C
import std.grammar.ccg.semantics as M
import std.semiring

object Term : FinSet 16

deduction signature English
    extends C.Categorial
    atoms NP, N

deduction signature Meanings
    extends M.Semantic
    atoms NP, N

deduction Syntactic[W = std.semiring.{semiring}] : Term -> Term [start=S, depth=6]
    extends English, C.{syntactic}
    atoms {atoms}
    lexicon
{plain}

deduction Semantic[W = std.semiring.{semiring}] : Term -> Term [start=S, depth=6]
    extends Meanings, M.{semantic}
    atoms {atoms}
    lexicon
{plain}
"""


@cache
def _deductions(
    semiring: str, syntactic: str, semantic: str
) -> dict[str, Callable[[list[str]], ChartView]]:
    """The two layers' deductions, compiled once per combination."""
    deductions = getattr(loads(_source(semiring, syntactic, semantic)), "deductions")
    assert isinstance(deductions, dict)
    return deductions


def _charts(
    semiring: str, syntactic: str, semantic: str, sentence: str
) -> tuple[dict[tuple[object, ...], float], dict[tuple[object, ...], float]]:
    """The syntactic chart, and the semantic chart with its meanings forgotten."""
    deductions = _deductions(semiring, syntactic, semantic)
    words = sentence.split(" ")
    syntax = {
        item: float(weight.detach())
        for item, weight in deductions["Syntactic"](words).chart.items()
    }
    forgotten: dict[tuple[object, ...], float] = defaultdict(float)
    for item, weight in deductions["Semantic"](words).chart.items():
        head, start, end, category, _ = item
        value = float(weight.detach())
        key = (head, start, end, category)
        forgotten[key] = (
            max(forgotten[key], value)
            if semiring == "Boolean"
            else forgotten[key] + value
        )
    return syntax, dict(forgotten)


@pytest.mark.parametrize("semiring", ["Boolean", "Counting"])
@pytest.mark.parametrize("combinators", list(COMBINATORS))
def test_forgetting_meanings_gives_the_syntactic_chart(
    semiring: str, combinators: str
) -> None:
    name = COMBINATORS[combinators]
    for sentence in SENTENCES:
        syntax, forgotten = _charts(semiring, name, name, sentence)
        assert forgotten == syntax, sentence


def test_the_law_fails_when_one_layer_drops_a_combinator() -> None:
    """Composition only in the syntactic layer changes some sentence's chart."""
    differs = []
    for sentence in SENTENCES:
        syntax, forgotten = _charts(
            "Counting", "Composition[n <= 1]", "Application", sentence
        )
        if syntax != forgotten:
            differs.append(sentence)
    assert differs


def test_composition_gives_each_item_the_meaning_of_its_combinator() -> None:
    """Every item, under every degree of composition, has the normal form
    B^n gives it, with the same number of derivations."""
    golden = json.loads(NORMAL_FORMS.read_text())
    deductions = _deductions("Counting", "Composition", "Composition")
    assert set(golden) == set(SENTENCES)
    for sentence in SENTENCES:
        table: dict[tuple[int, int, str, str], float] = defaultdict(float)
        for item, weight in deductions["Semantic"](sentence.split(" ")).chart.items():
            _, start, end, category, meaning = item
            assert isinstance(meaning, tuple)
            key = (int(start), int(end), repr(category), normal_form(meaning))
            table[key] += float(weight.detach())
        found = sorted([*key, count] for key, count in table.items())
        assert found == golden[sentence], sentence
