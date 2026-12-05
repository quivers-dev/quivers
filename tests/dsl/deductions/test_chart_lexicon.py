"""Check that lexical chart elaboration shares the continuation of a match."""

from quivers.dsl import loads
from quivers.qiec.program_runtime import run_deduction


def test_a_chart_handles_a_lexicon_with_many_entries() -> None:
    source = """import std.semiring

object Token : FinSet 2

deduction G[Weight = std.semiring.Boolean] : Token -> Token [start=accepted]
    atoms span, accepted, S, word
    rule check : span(I,J,S), span(I,J,S) |- accepted(I,J)
    lexicon
"""
    source += "".join(f'        "word{i}" : S = word\n' for i in range(64))
    module = loads(source).qiec
    assert module is not None
    assert any(
        computation.name.endswith("chart_lexicon")
        for computation in module.computations
    )
    assert bool(run_deduction(module, "G", tokens=["word63"]).weight)
    assert not bool(run_deduction(module, "G", tokens=["absent"]).weight)
