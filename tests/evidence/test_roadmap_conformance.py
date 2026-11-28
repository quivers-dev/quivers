"""Run the roadmap algorithms on the admitted problems registered in the grid."""

import pytest
import torch

from quivers.core import tree_partition
from quivers.qiec import evaluator
from tests.evidence.checks import roadmap_graphs
from tests.evidence.conformance import parameters, run


@pytest.mark.parametrize("name", parameters("roadmap"))
def test_check(name: str) -> None:
    """Run one registered check."""
    run(name)


def test_projective_oracle_rejects_unrestricted_tree_kernel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replace the checked projective reduction with the broader tree sum."""

    def unrestricted(weights: torch.Tensor) -> torch.Tensor:
        return tree_partition(weights, len(weights) - 1)

    monkeypatch.setattr(evaluator, "projective_tree_partition", unrestricted)
    with pytest.raises(AssertionError, match="Scalars are not close"):
        run("roadmap/checked-projective-tree/Q25")


def test_graph_oracle_rejects_a_weight_change_at_the_parallel_arc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep both arcs and replace the second arc's weight with the first."""
    wrong = roadmap_graphs._SOURCE.replace("weight=left_duplicate", "weight=left_zero")
    assert wrong != roadmap_graphs._SOURCE
    monkeypatch.setattr(roadmap_graphs, "_SOURCE", wrong)
    with pytest.raises(AssertionError, match="Scalars are not close"):
        run("roadmap/checked-string-tree/Q20")
