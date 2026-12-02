"""The standard library's CCG reproduces the Python deduction library's charts.

`quivers.stochastic.stdlib` ships `AB` (application) and `CCG` (application
and harmonic composition) as agenda systems over ``("span", i, j, cat)``
items. A grammar extending ``std.grammar.ccg``'s `Application`, and
`HarmonicComposition` restricted to degree one, must derive exactly the
same items with exactly the same weights on the library's test sentences,
on the compiled agenda and on the reference machine, under the log and the
counting semirings.
"""

from __future__ import annotations

from collections.abc import Sequence
import json
from pathlib import Path
from typing import TypeAlias

import pytest
import torch

from quivers.dsl import loads
from quivers.program import Program
from quivers.qiec.program_runtime import run_deduction
from quivers.stochastic.agenda import DeductionSystem
from quivers.stochastic.semiring import COUNTING
from quivers.stochastic.stdlib import AB, CCG

GOLDEN = (
    Path(__file__).resolve().parents[1]
    / "dsl"
    / "deductions"
    / "golden"
    / "ccg_charts.json"
)
"""The gallery CCG's charts on its showcase sentences, one per combinator."""

Category: TypeAlias = str | tuple[str, str, "Category", "Category"]
"""A category of the Python library: an atom, or ``("slash", dir, left, right)``."""


def _fwd(result: Category, argument: Category) -> Category:
    return ("slash", "/", result, argument)


def _bwd(result: Category, argument: Category) -> Category:
    return ("slash", "\\", argument, result)


TRANSITIVE = _fwd(_bwd("S", "NP"), "NP")

SENTENCES: dict[str, tuple[Category, ...]] = {
    "transitive clause": ("NP", TRANSITIVE, "NP"),
    "composable chain": (_fwd("S", "VP"), _fwd("VP", "NP"), "NP"),
    "no adjacent argument": (_fwd("S", "NP"), "PP", "NP"),
    "subject and verb phrase": ("NP", _bwd("S", "NP")),
    "backward chain": ("NP", _bwd("VP", "NP"), _bwd("S", "VP")),
}
"""The library's test sentences, and two more for backward combination."""


def _qvr(category: Category) -> str:
    """A library category in the standard library's spelling."""
    if isinstance(category, str):
        return category
    _, direction, left, right = category
    if direction == "/":
        return f"Fwd({_qvr(left)}, {_qvr(right)})"
    return f"Bwd({_qvr(right)}, {_qvr(left)})"


def _library_item(item: tuple[object, ...]) -> tuple[object, ...]:
    """A compiled chart item in the library's spelling."""

    def category(value: object) -> Category:
        assert isinstance(value, tuple)
        if value[0] == "atom":
            assert isinstance(value[1], str)
            return value[1]
        head, left, right = value
        if head == "Fwd":
            return _fwd(category(left), category(right))
        assert head == "Bwd"
        return _bwd(category(left), category(right))

    head, start, end, cat = item
    return (head, start, end, category(cat))


def _source(grammar: str, semiring: str, categories: Sequence[Category]) -> str:
    """A grammar over the standard library typing word ``wi`` by ``categories[i]``."""
    extensions = {
        "AB": "C.Application",
        "CCG": "C.Application, C.HarmonicComposition[n <= 1]",
    }[grammar]
    entries = "\n".join(
        f'        "w{index}" : {_qvr(category)} = w{index}'
        for index, category in enumerate(categories)
    )
    names = [f"w{index}" for index in range(len(categories))]
    return f"""import std.grammar.ccg as C
import std.semiring

object Word : FinSet 8

deduction signature Atoms
    extends C.Categorial
    atoms {", ".join(ATOMS)}

meta define parity_quote : Morph !{{}} =
    let categories <- C.atoms("Atoms", {_seq(ATOMS)})
    let words <- C.atoms("G", {_seq(names)})
    let clauses <- seq_append[MorphClause](categories, words)
    return Morph(clauses)

deduction G[W = std.semiring.{semiring}] : Word -> Word [start=S, depth=6] deriving (Quote[C.Category via parity_quote])
    extends Atoms, {extensions}
    atoms {", ".join(names)}
    lexicon
{entries}
"""


ATOMS = ("NP", "VP", "PP")
"""The atoms of the test sentences besides the library's S."""


def _seq(labels: Sequence[str]) -> str:
    """A meta ``Seq[String]`` of the labels."""
    out = "SeqNil"
    for label in reversed(labels):
        out = f'SeqCons("{label}", {out})'
    return out


def _library(grammar: str, counting: bool) -> DeductionSystem:
    system = {"AB": AB, "CCG": CCG}[grammar]
    if not counting:
        return system
    return type(system)(
        rules=system.rules,
        semiring=COUNTING,
        axiom_injector=system.axiom_injector,
        goal=system.goal,
        agenda_factory=system.agenda_factory,
    )


def _axioms(
    categories: Sequence[Category], counting: bool
) -> list[tuple[tuple[object, ...], torch.Tensor]]:
    one = torch.tensor(1.0 if counting else 0.0)
    return [(("span", i, i + 1, c), one) for i, c in enumerate(categories)]


CASES = [
    (grammar, semiring, name)
    for grammar in ("AB", "CCG")
    for semiring in ("LogProb", "Counting")
    for name in SENTENCES
]


@pytest.fixture(scope="module")
def programs() -> dict[tuple[str, str, str], Program]:
    return {
        case: loads(_source(case[0], case[1], SENTENCES[case[2]])) for case in CASES
    }


@pytest.mark.parametrize(("grammar", "semiring", "name"), CASES)
def test_the_compiled_chart_is_the_library_chart(
    programs: dict[tuple[str, str, str], Program],
    grammar: str,
    semiring: str,
    name: str,
) -> None:
    categories = SENTENCES[name]
    counting = semiring == "Counting"
    expected = _library(grammar, counting)(_axioms(categories, counting))
    deductions = getattr(programs[(grammar, semiring, name)], "deductions")
    view = deductions["G"]([f"w{i}" for i in range(len(categories))])
    actual = {
        _library_item(item): float(weight.detach())
        for item, weight in view.chart.items()
    }
    library = {item: float(weight.detach()) for item, weight in expected.chart.items()}
    assert actual == library
    assert float(view.goal_weight().detach()) == float(expected.goal_weight().detach())


@pytest.mark.parametrize(("grammar", "semiring", "name"), CASES)
def test_the_reference_machine_gives_the_library_goal_weight(
    programs: dict[tuple[str, str, str], Program],
    grammar: str,
    semiring: str,
    name: str,
) -> None:
    categories = SENTENCES[name]
    counting = semiring == "Counting"
    expected = float(
        _library(grammar, counting)(_axioms(categories, counting)).goal_weight()
    )
    module = programs[(grammar, semiring, name)].qiec
    assert module is not None
    run = run_deduction(module, "G", tokens=[f"w{i}" for i in range(len(categories))])
    assert isinstance(run.weight, torch.Tensor | float | int)
    # The library sums in float32 and the reference machine in float64, so
    # the two agree to float32's precision of a log weight near one.
    assert float(run.weight) == pytest.approx(expected, abs=1e-7)


def test_the_cases_distinguish_application_from_composition() -> None:
    """The sentences separate the two grammars, so parity is not vacuous."""
    chain = _axioms(SENTENCES["composable chain"], counting=True)
    assert float(_library("AB", True)(chain).goal_weight()) == 1.0
    assert float(_library("CCG", True)(chain).goal_weight()) == 2.0
    blocked = _axioms(SENTENCES["no adjacent argument"], counting=False)
    assert _library("CCG", False)(blocked).goal_items == []


GALLERY = """import std.grammar.ccg as C

object Term : FinSet 16

deduction signature English
    extends C.Categorial
    atoms NP, N

meta define gallery_quote : Morph !{} =
    let categories <- C.atoms("English", SeqCons("NP", SeqCons("N", SeqNil)))
    let words <- C.atoms("CCG", SeqCons("the", SeqCons("cat", SeqCons("dog", SeqCons("mary", SeqCons("saw", SeqCons("sleeps", SeqCons("purrs", SeqCons("whom", SeqCons("that", SeqCons("probably", SeqCons("today", SeqCons("yesterday", SeqNil)))))))))))))
    let clauses <- seq_append[MorphClause](categories, words)
    return Morph(clauses)

deduction CCG : Term -> Term [start=S, depth=6] deriving (Quote[C.Category via gallery_quote])
    extends English, C.Composition[n <= 1]
    atoms the, cat, dog, mary, saw, sleeps, purrs, whom, that, probably, today, yesterday
    lexicon
        "the" : Fwd(NP, N) = the
        "cat" : N = cat
        "dog" : N = dog
        "Mary" : NP = mary
        "Mary" : Fwd(S, Bwd(S, NP)) = mary
        "saw" : Fwd(Bwd(S, NP), NP) = saw
        "sleeps" : Bwd(S, NP) = sleeps
        "purrs" : Bwd(S, NP) = purrs
        "whom" : Fwd(Bwd(N, N), Fwd(S, NP)) = whom
        "that" : Fwd(Bwd(N, N), Bwd(S, NP)) = that
        "probably" : Fwd(S, S) = probably
        "today" : Bwd(S, S) = today
        "yesterday" : Bwd(Bwd(S, NP), Bwd(S, NP)) = yesterday
"""
"""The gallery's CCG, application and composition of degree one in both
directions, with its lexicon, over the standard library's signatures."""


def test_the_gallery_grammar_gives_the_golden_charts() -> None:
    """Degree-one composition is the gallery's four hand-written combinators."""
    golden = json.loads(GOLDEN.read_text())
    deductions = getattr(loads(GALLERY), "deductions")
    for sentence, expected in golden.items():
        view = deductions["CCG"](sentence.split(" "))
        chart = [
            [key, value]
            for key, value in sorted(
                (repr(item), float(weight.detach()))
                for item, weight in view.chart.items()
            )
        ]
        assert chart == expected["chart"]
        assert float(view.goal_weight().detach()) == expected["goal"]
