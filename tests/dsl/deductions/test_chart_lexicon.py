"""A charted lexicon of many entries is one table of its handler."""

from quivers.dsl import loads
from quivers.qiec.foreign import DeductionChart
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
    (chart,) = (
        handler.foreign
        for handler in module.handlers
        if isinstance(handler.foreign, DeductionChart)
    )
    assert chart.lexicon is not None and len(chart.lexicon) == 64
    assert bool(run_deduction(module, "G", tokens=["word63"]).weight)
    assert not bool(run_deduction(module, "G", tokens=["absent"]).weight)
