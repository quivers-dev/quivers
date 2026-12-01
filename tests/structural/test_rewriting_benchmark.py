"""Pin the work of the strategy benchmark on CCG derivations."""

from __future__ import annotations

import pytest

from quivers.structural.rewriting import Strategy
from tests.benchmarks.rewriting_strategies import at_root, nodewise

CONTRACTIONS = {0: 6, 1: 8, 2: 12, 4: 20}
"""Contractions per adjective count on each noun, the same for every strategy."""


@pytest.mark.parametrize("size", sorted(CONTRACTIONS))
def test_every_strategy_contracts_each_created_redex_once(size: int) -> None:
    """Require one normal form and the pinned number of contractions."""
    by_node, node_steps = nodewise(size, size)
    inner, inner_steps = at_root(size, size, Strategy.INNERMOST)
    outer, outer_steps = at_root(size, size, Strategy.OUTERMOST)
    assert by_node == inner == outer
    assert node_steps == inner_steps == outer_steps == CONTRACTIONS[size]
