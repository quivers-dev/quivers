"""An experiment is not code, so no transpile target renders or refuses it.

A module's experiments ride beside its statements: each target renders a
module with experiments to exactly the text it renders for the same module
without them.
"""

from __future__ import annotations

import pytest

from quivers.dsl import parse
from quivers.transpile import available_targets, transpile

MODEL = """object Obs : FinSet 4

object Values : Real 1

program regression(scale : Real) : Obs -> Values
    let a <- sample Normal(loc=0.0, scale=scale)
    observe y : Obs <- Normal(loc=a, scale=0.5)
    return a

export regression
"""

EXPERIMENT = """
experiment forward
    program regression
    data y <- "y.json" @blake3:00ff
    infer nuts(warmup = 10, draws = 10, chains = 1)
    seed 3
    sweep scale in [0.5, 1.0]
"""


@pytest.mark.parametrize("target", available_targets())
def test_every_target_renders_a_module_with_experiments_as_without(target: str) -> None:
    with_experiment = parse(MODEL + EXPERIMENT)
    assert len(with_experiment.experiments) == 1
    assert transpile(with_experiment, target=target) == transpile(
        parse(MODEL), target=target
    )
