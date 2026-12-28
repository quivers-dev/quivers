"""A refused composition of deductions is published as a deduction's diagnostic."""

from __future__ import annotations

import pytest

from quivers.dsl import loads, parse
from quivers.dsl.compiler import CompileError
from quivers.dsl.qiec_tooling import analyze_module

_UNKNOWN_NAME = """object Token : FinSet 2

deduction G : Token -> Token [start=S]
    atoms S, NP, span, w
    rule apply[n : Nat] : span(I, K, X) |- span(I, K, X)
    rules apply[n <= 1] where X == Missing
    lexicon
        "kim" : NP = w
"""


def test_a_refused_composition_has_the_code_of_a_deduction() -> None:
    with pytest.raises(CompileError, match="'Missing' is no parameter") as caught:
        loads(_UNKNOWN_NAME)
    assert caught.value.code == "qiec-deduction"
    assert caught.value.line == 6


def test_the_analysis_of_a_module_gives_the_same_code() -> None:
    """The tools' analysis composes the deductions itself."""
    with pytest.raises(CompileError, match="'Missing' is no parameter") as caught:
        analyze_module(parse(_UNKNOWN_NAME), module_name="grammar")
    assert caught.value.code == "qiec-deduction"
