"""The grammar and semantics case studies reproduce their pinned results.

Each case study of the gallery is a package built on the standard library
(``std.grammar.ccg``, ``std.grammar.lambek``, ``std.syntax.lambda``) rather
than on combinators, substitution, and normal forms written by hand. These
tests pin the values the hand-written versions computed and check that the
packages compute the same ones: the charts of the CCG's showcase sentences,
the number of grammatical strings of each page's fitting experiment, and
the readings each semantics derives. Where a value differs, the test states
the value before, the value after, and the correction that explains it.
"""

from __future__ import annotations

import ast
import itertools
import json
import math
from pathlib import Path

import pytest
import torch

from quivers.dsl import load
from quivers.stochastic.agenda import DeductionSystem
from tests._gallery import gallery_deduction, program_deductions

GOLDEN = Path(__file__).resolve().parent / "dsl" / "deductions" / "golden"
"""Charts the hand-written grammars computed, before the standard library."""


def _chart(system: DeductionSystem, sentence: str) -> list[list[str | float]]:
    """A sentence's chart, each item with its weight, in a canonical order.

    Parameters
    ----------
    system : DeductionSystem
        The deduction.
    sentence : str
        Space-separated tokens.

    Returns
    -------
    list[list[str | float]]
        ``[repr(item), weight]`` pairs sorted by item.
    """
    view = system(sentence.split(" "))
    return [
        [key, value]
        for key, value in sorted(
            (repr(item), float(weight.detach())) for item, weight in view.chart.items()
        )
    ]


def _grammatical(system: DeductionSystem, vocabulary: list[str], length: int) -> int:
    """The number of strings of a length over a vocabulary that parse.

    Parameters
    ----------
    system : DeductionSystem
        The deduction.
    vocabulary : list[str]
        The words.
    length : int
        The string length.

    Returns
    -------
    int
        How many strings have a finite goal weight.
    """
    return sum(
        bool(torch.isfinite(system(list(words)).goal_weight()))
        for words in itertools.product(vocabulary, repeat=length)
    )


@pytest.mark.parametrize(
    ("stem", "name", "golden"),
    [
        # Before: six hand-written combinators with learnable weights.
        # After: std.grammar.ccg's Composition[n <= 1], weights on the
        # lexicon only.
        ("ccg", "CCG", "ccg_charts.json"),
        # Before: four hand-written rules and two entries for "Mary".
        # After: std.grammar.ccg's HarmonicComposition[n <= 1] and the
        # grammar's lexical type-raising rule deriving the second entry.
        ("custom_rules", "AB", "custom_rules_charts.json"),
        # Before: one file. After: a signature, a lexicon, and the
        # grammar composing them.
        ("pcfg", "PCFG", "pcfg_charts.json"),
    ],
)
def test_the_package_gives_the_hand_written_charts(
    stem: str, name: str, golden: str
) -> None:
    """At the initial weights, every item of every showcase sentence has the
    weight the hand-written grammar gave it."""
    expected_charts = json.loads((GOLDEN / golden).read_text())
    system = gallery_deduction(stem, name)
    for sentence, expected in expected_charts.items():
        assert _chart(system, sentence) == expected["chart"], sentence
        goal = float(system(sentence.split(" ")).goal_weight().detach())
        assert goal == expected["goal"], sentence


def test_the_ccg_package_licenses_the_same_strings() -> None:
    """Before and after, 21 three-word strings parse (the page's count)."""
    vocabulary = [
        "the", "cat", "dog", "Mary", "saw", "sleeps", "purrs",
        "whom", "that", "probably", "today", "yesterday",
    ]  # fmt: skip
    assert _grammatical(gallery_deduction("ccg", "CCG"), vocabulary, 3) == 21


def test_the_custom_rules_package_licenses_the_same_strings() -> None:
    """Before and after, seven three-word strings parse (the page's count)."""
    vocabulary = [
        "the",
        "dog",
        "cat",
        "Mary",
        "saw",
        "runs",
        "barks",
        "whom",
        "that",
        "today",
    ]
    assert _grammatical(gallery_deduction("custom_rules", "AB"), vocabulary, 3) == 7


type _Term = str | int | tuple[_Term, ...]


def _result_first(term: _Term) -> _Term:
    """A chart item with every backward slash written result first.

    Parameters
    ----------
    term : _Term
        A chart item or category, as its ``repr`` reads back.

    Returns
    -------
    _Term
        The same term with each ``("Bwd", argument, result)`` written
        ``("Bwd", result, argument)``.
    """
    if not isinstance(term, tuple):
        return term
    parts = tuple(_result_first(part) for part in term)
    if parts and parts[0] == "Bwd":
        return ("Bwd", parts[2], parts[1])
    return parts


def test_the_multimodal_package_gives_the_hand_written_charts() -> None:
    """Every item of every showcase sentence keeps its weight, once the
    hand-written grammar's backward slash (argument first) is written in
    std.grammar.ccg's convention (result first).

    Before: application, forward composition, and subject raising
    written by hand, with ``Bwd(B, A)`` for B\\A. After: the library's
    application and degree-one forward composition, with ``Bwd(A, B)``
    for B\\A. The charts are the same up to that renaming.
    """
    expected_charts = json.loads((GOLDEN / "multimodal_tlg_charts.json").read_text())
    system = gallery_deduction("multimodal_tlg", "MMTLG")
    for sentence, expected in expected_charts.items():
        renamed = sorted(
            [repr(_result_first(ast.literal_eval(item))), weight]
            for item, weight in expected["chart"]
        )
        assert _chart(system, sentence) == renamed, sentence
        goal = float(system(sentence.split(" ")).goal_weight().detach())
        assert goal == expected["goal"], sentence


LAMBEK_RULES = Path(__file__).resolve().parent / "fixtures" / "qvr" / "lambek_rules.qvr"
"""The chart fragment of L written rule by rule, with no library."""

LAMBEK_SENTENCES = (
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
"""The type-logical page's positive and negative sentences."""


def test_the_type_logical_package_gives_the_hand_written_charts() -> None:
    """Every item of every sentence of the page keeps its weight, once the
    hand-written grammar's backward slash is written result first.

    Before: application, degree-one composition, the product, currying,
    and subject raising written by hand, each with a learned weight per
    binding, and ``Bwd(B, A)`` for B\\A. After: std.grammar.lambek's
    ``Lambek[n <= 1]``, whose rules carry no weight, the grammar's own
    learnable subject raising, and ``Bwd(A, B)`` for B\\A. At zero
    weights the charts are the same up to that renaming, the 299 items of
    the longest sentence included, and the library's backward currying,
    which the hand-written grammar lacks, derives nothing here.
    """
    hand_written = program_deductions(load(LAMBEK_RULES))["Lambek"]
    system = gallery_deduction("type_logical", "Lambek")
    for sentence in LAMBEK_SENTENCES:
        expected = sorted(
            [repr(_result_first(ast.literal_eval(repr(item)))), float(weight.detach())]
            for item, weight in hand_written(sentence.split(" ")).chart.items()
        )
        assert _chart(system, sentence) == expected, sentence


def test_the_semantic_parser_counts_the_same_derivations() -> None:
    """At zero weights the case study's parser counts its derivations of
    S: 6, 45, and 378 for two, three, and four words, before and after.

    Before: three schemata (forward and backward application, forward
    composition) over the depth-one residuated closure of N, NP, and S,
    with a learned weight per word and category. After: the same three
    rules from std.grammar.ccg over the same 21 categories, each word a
    polymorphic entry with one learned weight. The counts at zero weights
    are identical; the parameterization differs, which no pinned value
    reads.
    """
    system = gallery_deduction(
        "bayesian_semantics_case_study",
        "bayesian_semantics_case_study.grammar:SemanticParser",
    )
    sentences = [
        ["linguist", "predicts"],
        ["every", "linguist", "predicts"],
        ["every", "linguist", "surprises", "model"],
    ]
    counts = [
        round(math.exp(float(system(words).goal_weight().detach())))
        for words in sentences
    ]
    assert counts == [6, 45, 378]
