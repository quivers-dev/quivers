"""Run the roadmap algorithms on the admitted problems registered in the grid."""

from dataclasses import replace

import pytest
import torch

from quivers.core import tree_partition
from quivers.core.relations import ContextualEditChannel
from quivers.core.relations.conditional import ConditionalStringQuery
from quivers.qiec import evaluator
from tests import test_sequence_particles as particle_oracle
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


def test_directed_tree_oracle_rejects_a_mask_omission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preserve root and scores while disabling the checked edge mask."""
    partition = evaluator.directed_tree_log_partition

    def unmasked(scores, root, mask):
        return partition(scores, root, torch.ones_like(mask))

    monkeypatch.setattr(evaluator, "directed_tree_log_partition", unmasked)
    with pytest.raises(AssertionError, match="Scalars are not close"):
        run("roadmap/checked-directed-tree/Q19")


def test_inventory_oracle_rejects_independent_membership(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use normalized diagonal Gram weights without the dependencies."""

    def independent(features, membership):
        squared = features.square().sum(dim=-1)
        return squared[membership].log().sum() - squared.log1p().sum()

    monkeypatch.setattr(evaluator, "dpp_log_prob", independent)
    with pytest.raises(AssertionError, match="Scalars are not close"):
        run("roadmap/checked-finite-dpp/Q26")


def test_particle_oracle_rejects_omission_of_the_mass_normalizer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retain the sampled paths while discarding their common mass."""
    particle_filter = particle_oracle.sequence_particle_filter

    def normalized(*args, **kwargs):
        result = particle_filter(*args, **kwargs)
        return replace(result, log_normalizer=result.log_normalizer.new_zeros(()))

    monkeypatch.setattr(particle_oracle, "sequence_particle_filter", normalized)
    with pytest.raises(AssertionError):
        run("roadmap/sequence-particle-filter/Q27")


def test_global_edit_oracle_rejects_local_normalization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep the original scorer and change the two-path normalization law."""
    monkeypatch.setattr(
        ContextualEditChannel, "global_plan", ContextualEditChannel.plan
    )
    with pytest.raises(AssertionError, match="Tensor-likes are not close"):
        run("roadmap/checked-global-contextual-edit/Q14")


def test_fixed_conditional_grid_detects_rebuilt_output_topology(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preserve every value while rebuilding the observation on each call."""
    monkeypatch.setattr(
        ConditionalStringQuery,
        "_fixed_log_prob",
        lambda query, words: lambda: query.log_prob(words),
    )
    with pytest.raises(AssertionError, match="fixed output topology rebuilt"):
        run("roadmap/checked-fixed-conditional/Q14")
