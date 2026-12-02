"""The standard library's Lambek fragment reproduces the gallery's.

The gallery's type-logical grammar (``docs/examples/source/type_logical.qvr``)
writes the chart fragment of L monolithically in Lambek's argument-under
convention, `Bwd(B, A)` for B\\A. The same grammar over ``std.grammar.lambek``
writes categories result first, `Bwd(A, B)`, takes application, harmonic
composition of degree one, and the product from the library, and states its
one type-raising instance itself. Its charts must be the gallery's charts,
item for item under the change of convention, on the gallery's sentences,
on the compiled agenda and on the reference machine, under the log and the
counting semirings.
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

GALLERY = (
    Path(__file__).resolve().parents[2]
    / "docs"
    / "examples"
    / "source"
    / "type_logical.qvr"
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


def _seq(labels: tuple[str, ...]) -> str:
    """A meta ``Seq[String]`` of the labels."""
    out = "SeqNil"
    for label in reversed(labels):
        out = f'SeqCons("{label}", {out})'
    return out


def _library_source(semiring: str) -> str:
    return f"""import std.grammar.lambek as L
import std.grammar.ccg as C
import std.semiring

object Term : FinSet 16

deduction signature English
    extends C.Categorial
    atoms NP, N

meta define english_quote : Morph !{{}} =
    let categories <- C.atoms("English", SeqCons("NP", SeqCons("N", SeqNil)))
    let words <- C.atoms("Lambek", {_seq(WORDS)})
    let product <- L.product_clause()
    let clauses <- seq_append[MorphClause](categories, SeqCons(product, words))
    return Morph(clauses)

deduction Lambek[W = std.semiring.{semiring}] : Term -> Term [start=S, depth=4, tolerance=0.0] deriving (Quote[C.Category via english_quote])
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
    """A gallery category with every backward slash written result first."""
    if not isinstance(category, tuple) or category[0] == "atom":
        return category
    head, left, right = category
    if head == "Bwd":
        left, right = right, left
    return (head, _result_first(left), _result_first(right))


def _gallery(semiring: str) -> Program:
    module = interpret_file(GALLERY).module
    if semiring == "Counting":
        source = GALLERY.read_text().replace(
            "std.semiring.LogProb", "std.semiring.Counting"
        )
        return loads(source)
    return Compiler(
        module, module_name="type_logical", file_path=str(GALLERY)
    ).compile()


@pytest.fixture(scope="module", params=["LogProb", "Counting"])
def pair(request: pytest.FixtureRequest) -> tuple[Program, Program]:
    semiring = str(request.param)
    return _gallery(semiring), loads(_library_source(semiring))


def test_the_compiled_charts_are_the_gallery_charts(
    pair: tuple[Program, Program],
) -> None:
    gallery, library = pair
    for sentence in SENTENCES:
        words = sentence.split(" ")
        expected = getattr(gallery, "deductions")["Lambek"](words)
        actual = getattr(library, "deductions")["Lambek"](words)
        gallery_chart = {
            (item[0], item[1], item[2], _result_first(item[3])): float(weight.detach())
            for item, weight in expected.chart.items()
        }
        library_chart = {
            item: float(weight.detach()) for item, weight in actual.chart.items()
        }
        assert library_chart == gallery_chart, sentence
        assert float(actual.goal_weight().detach()) == float(
            expected.goal_weight().detach()
        )


def _machine_parity(pair: tuple[Program, Program], sentences: tuple[str, ...]) -> None:
    """Both grammars' goal weights on the reference machine agree on each sentence."""
    gallery, library = pair
    assert gallery.qiec is not None and library.qiec is not None
    for sentence in sentences:
        words = sentence.split(" ")
        expected = run_deduction(gallery.qiec, "Lambek", tokens=words).weight
        actual = run_deduction(library.qiec, "Lambek", tokens=words).weight
        assert isinstance(expected, torch.Tensor | float | int)
        assert isinstance(actual, torch.Tensor | float | int)
        assert float(actual) == float(expected), sentence


def test_the_reference_machine_gives_the_gallery_goal_weights(
    pair: tuple[Program, Program],
) -> None:
    _machine_parity(pair, MACHINE_SENTENCES)


@pytest.mark.slow
def test_the_reference_machine_gives_the_gallery_goal_weights_on_long_sentences(
    pair: tuple[Program, Program],
) -> None:
    assert len(LONG_SENTENCES) == 3
    _machine_parity(pair, LONG_SENTENCES)


def test_the_proof_counts_are_the_gallery_counts() -> None:
    counting = getattr(loads(_library_source("Counting")), "deductions")["Lambek"]
    counts = {
        sentence: int(counting(sentence.split(" ")).goal_weight())
        for sentence in ("Kim sleeps", "Kim admires Lee", "Kim gives Lee books")
    }
    assert counts == {"Kim sleeps": 2, "Kim admires Lee": 3, "Kim gives Lee books": 7}
