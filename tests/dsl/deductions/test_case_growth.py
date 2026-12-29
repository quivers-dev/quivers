"""A charted deduction's entry does not grow with constructors no rule names."""

import pytest

from quivers.dsl import loads
from quivers.qiec import QiecModule
from quivers.qiec.elimination import nodes
from quivers.qiec.foreign import DeductionChart
from quivers.qiec.rules import RulePresentation


def _sizes(extra: int) -> tuple[int, int, int]:
    """The size of what a run of the deduction evaluates.

    Parameters
    ----------
    extra : int
        How many atoms the deduction declares that no rule mentions.

    Returns
    -------
    tuple of int, int and int
        The nodes of the entry's body, and the chart's rules and judgment
        forms.
    """
    unused = "".join(f", unused{position}" for position in range(extra))
    module = loads(
        "import std.semiring\n\nobject Token : FinSet 1\n\n"
        "deduction D[W = std.semiring.Boolean] : Token -> Token [start=done]\n"
        f"    atoms need, done, a{unused}\n"
        "    rule one : need(X), need(Y) |- done(X)\n"
        "    rule two : need(a), done(X) |- done(a)\n"
    ).qiec
    assert isinstance(module, QiecModule)
    (chart,) = (
        handler.foreign
        for handler in module.handlers
        if isinstance(handler.foreign, DeductionChart)
    )
    assert isinstance(chart.presentation, RulePresentation)
    (entry,) = (item for item in module.computations if item.name == "D.run")
    return (
        sum(1 for _ in nodes(entry.body)),
        len(chart.presentation.rules),
        len(chart.presentation.judgments),
    )


@pytest.mark.parametrize("extra", (1, 24))
def test_a_run_does_not_grow_with_the_constructors_no_rule_names(extra: int) -> None:
    alone = _sizes(0)
    assert alone[1] == 2 and _sizes(extra) == alone
