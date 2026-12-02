"""The standard library's Lambek fragment reproduces the hand-written one.

The fixture ``tests/fixtures/qvr/lambek_rules.qvr`` writes the chart
fragment of L monolithically, with no library, in Lambek's argument-under
convention, `Bwd(B, A)` for B\\A. The same grammar over
``std.grammar.lambek`` writes categories result first, `Bwd(A, B)`, takes
application, harmonic composition of degree one, and the product from the
library, and states its one type-raising instance itself. Its charts must
be the fixture's charts, item for item under the change of convention, on
the gallery's sentences, on the compiled agenda and on the reference
machine, under the log and the counting semirings.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from quivers.dsl import loads
from quivers.dsl.modules import interpret_file
from quivers.dsl.compiler import Compiler
from quivers.program import Program
from quivers.qiec.program_runtime import run_deduction

HAND_WRITTEN = (
    Path(__file__).resolve().parents[2]
    / "tests"
    / "fixtures"
    / "qvr"
    / "lambek_rules.qvr"
)

LEXICON = """        "Kim" : NP = kim
        "Lee" : NP = lee
        "books" : NP = books
        "every" : Fwd(NP, N) = every
        "linguist" : N = linguist
        "book" : N = book
        "sleeps" : Bwd(S, NP) = sleeps
        "admires" : Fwd(Bwd(S, NP), NP) = admires
        "gives" : Fwd(Bwd(S, NP), Tns(NP, NP)) = gives
        "that" : Fwd(Bwd(N, N), Fwd(S, NP)) = that
        "today" : Bwd(S, S) = today
"""


WORDS = (
    "kim",
    "lee",
    "books",
    "every",
    "linguist",
    "book",
    "sleeps",
    "admires",
    "gives",
    "that",
    "today",
)
"""The lexicon's semantic atoms."""


def _library_source(semiring: str) -> str:
    return f"""import std.grammar.lambek as L
import std.grammar.ccg as C
import std.semiring

object Term : FinSet 16

deduction signature English
    extends C.Categorial
    atoms NP, N

deduction Lambek[W = std.semiring.{semiring}] : Term -> Term [start=S, depth=4, tolerance=0.0]
    extends English, L.Lambek[n <= 1]
    atoms {", ".join(WORDS)}
    rule raise_subject : span(I, J, NP) |- span(I, J, Fwd(S, Bwd(S, NP)))
    lexicon
{LEXICON}"""


SENTENCES = (
    "Kim sleeps",
    "every linguist sleeps",
    "Kim sleeps today",
    "Kim admires Lee",
    "Kim gives Lee books",
    "every linguist that Kim admires sleeps",
    "every book that Kim gives Lee sleeps",
    "Lee Kim admires",
    "admires Kim Lee",
    "Kim sleeps Lee",
    "Kim admires",
    "every linguist that admires Kim sleeps",
)
"""The gallery's positive and negative sentences."""

MACHINE_SENTENCES = tuple(
    sentence for sentence in SENTENCES if len(sentence.split()) <= 5
)
"""The sentences the reference machine runs in the default tier."""

LONG_SENTENCES = tuple(sentence for sentence in SENTENCES if len(sentence.split()) > 5)
"""The sentences the reference machine runs in the slow tier. Its run time on
this grammar grows steeply with the sentence's length (measured: 0.5 s at four
words, 4.5 s at five, 20 s at six, 154 s at seven), so they are checked in
the slow tier rather than dropped."""


def _result_first(category: object) -> object:
    """A fixture category with every backward slash written result first."""
    if not isinstance(category, tuple) or category[0] == "atom":
        return category
    head, left, right = category
    if head == "Bwd":
        left, right = right, left
    return (head, _result_first(left), _result_first(right))


def _hand_written(semiring: str) -> Program:
    module = interpret_file(HAND_WRITTEN).module
    if semiring == "Counting":
        source = HAND_WRITTEN.read_text().replace(
            "std.semiring.LogProb", "std.semiring.Counting"
        )
        return loads(source)
    return Compiler(
        module, module_name="lambek_rules", file_path=str(HAND_WRITTEN)
    ).compile()


@pytest.fixture(scope="module", params=["LogProb", "Counting"])
def pair(request: pytest.FixtureRequest) -> tuple[Program, Program]:
    semiring = str(request.param)
    return _hand_written(semiring), loads(_library_source(semiring))


def test_the_compiled_charts_are_the_hand_written_charts(
    pair: tuple[Program, Program],
) -> None:
    hand_written, library = pair
    for sentence in SENTENCES:
        words = sentence.split(" ")
        expected = getattr(hand_written, "deductions")["Lambek"](words)
        actual = getattr(library, "deductions")["Lambek"](words)
        hand_written_chart = {
            (item[0], item[1], item[2], _result_first(item[3])): float(weight.detach())
            for item, weight in expected.chart.items()
        }
        library_chart = {
            item: float(weight.detach()) for item, weight in actual.chart.items()
        }
        assert library_chart == hand_written_chart, sentence
        assert float(actual.goal_weight().detach()) == float(
            expected.goal_weight().detach()
        )


def _machine_parity(pair: tuple[Program, Program], sentences: tuple[str, ...]) -> None:
    """Both grammars' goal weights on the reference machine agree on each sentence."""
    hand_written, library = pair
    assert hand_written.qiec is not None and library.qiec is not None
    for sentence in sentences:
        words = sentence.split(" ")
        expected = run_deduction(hand_written.qiec, "Lambek", tokens=words).weight
        actual = run_deduction(library.qiec, "Lambek", tokens=words).weight
        assert isinstance(expected, torch.Tensor | float | int)
        assert isinstance(actual, torch.Tensor | float | int)
        assert float(actual) == float(expected), sentence


def test_the_reference_machine_gives_the_hand_written_goal_weights(
    pair: tuple[Program, Program],
) -> None:
    _machine_parity(pair, MACHINE_SENTENCES)


@pytest.mark.slow
def test_the_reference_machine_gives_the_hand_written_goal_weights_on_long_sentences(
    pair: tuple[Program, Program],
) -> None:
    assert len(LONG_SENTENCES) == 3
    _machine_parity(pair, LONG_SENTENCES)


def test_the_proof_counts_are_the_hand_written_counts() -> None:
    counting = getattr(loads(_library_source("Counting")), "deductions")["Lambek"]
    counts = {
        sentence: int(counting(sentence.split(" ")).goal_weight())
        for sentence in ("Kim sleeps", "Kim admires Lee", "Kim gives Lee books")
    }
    assert counts == {"Kim sleeps": 2, "Kim admires Lee": 3, "Kim gives Lee books": 7}
