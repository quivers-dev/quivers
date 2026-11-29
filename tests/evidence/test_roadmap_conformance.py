"""Run the roadmap algorithms on the admitted problems registered in the grid."""

from dataclasses import replace
from fractions import Fraction

import pytest
import torch

from quivers.core import tree_partition
from quivers.core.relations import ContextualEditChannel
from quivers.core.relations.conditional import ConditionalStringQuery
from quivers.qiec import evaluator
from tests import test_sequence_particles as particle_oracle
from tests.evidence.checks import roadmap_effects, roadmap_graphs
from tests.evidence.conformance import parameters, run
from tests.qiec import test_bernoulli_cases as bernoulli_case


@pytest.mark.parametrize("name", parameters("roadmap"))
def test_check(name: str) -> None:
    """Run one registered check."""
    run(name)


def test_addressed_oracle_rejects_a_value_preserving_duplicate_draw(monkeypatch):
    """The ignored extra source draw changes the full law on the right arm."""
    mutant = bernoulli_case._mutated_source("duplicate_draw")
    monkeypatch.setattr(bernoulli_case, "_SOURCE", mutant)
    with pytest.raises(AssertionError, match="original addressed finite law differs"):
        run(roadmap_effects.CHECK)


def test_addressed_replay_refuses_a_lost_call_frame():
    """Keep the same choices and row layout while shortening local addresses."""
    _, discharged, owner, policies = roadmap_effects._case()
    batch, axis = roadmap_effects._axes(discharged, owner, policies)
    tapes = tuple(paths[0].tape for paths in batch.paths)
    replay = batch.replay(tapes)
    shared = bernoulli_case._tensor([])
    rows = bernoulli_case._tensor(bernoulli_case._POINTS)
    assert axis.replay(shared, rows, tapes).tapes == replay.tapes
    mutant = []
    for tape in tapes:
        (((site, calls, shots), bit),) = tape.choices
        assert calls
        mutant.append(replace(tape, choices=(((site, calls[1:], shots), bit),)))
    with pytest.raises(ValueError, match="original addresses"):
        batch.replay(tuple(mutant))
    with pytest.raises(ValueError, match="original request order"):
        axis.replay(shared, rows, tuple(mutant))


def test_recursive_stop_rejects_a_wrong_state_with_the_same_outward_address(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = roadmap_effects._STATE_STOP_SOURCE
    wrong = original.replace(
        "resume(updated) with (updated)", "resume(updated) with (updated + 1.0)"
    )
    assert wrong != original
    good_graph = roadmap_effects.stop_case._compile(original)
    wrong_graph = roadmap_effects.stop_case._compile(wrong)
    point = Fraction(2), Fraction(3, 2), Fraction(1, 2)
    actual = roadmap_effects._state_stop_observation(good_graph, point)
    changed = roadmap_effects._state_stop_observation(wrong_graph, point)
    assert actual[0] == (10, 20) and changed[0] == (32, 64)
    assert actual[1] == ((14, 0, 28), (28, 0, 56))
    assert changed[1] == ((36, 0, 48), (72, 0, 96))
    assert actual[2] == changed[2] and actual[3] == changed[3]
    monkeypatch.setattr(roadmap_effects, "_STATE_STOP_SOURCE", wrong)
    with pytest.raises(AssertionError, match="recursive state value or score differs"):
        run(roadmap_effects.STATE_STOP)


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
