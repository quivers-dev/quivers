"""Conformance for finite inventories, trees, particles, and contextual edits."""

from collections.abc import Callable

import pytest
import torch

from quivers.dsl import loads as load_source
from quivers.inference import sequence_particle_filter
from quivers.qiec import (
    ContextualEditRuntimeProvider,
    FixedGlobalContextualEditRequest,
    QiecModule,
    dumps,
    loads,
    run_program,
)
from quivers.qiec.numbers import NumberDomain
from tests import test_sequence_particles as particle_oracle
from tests.dsl.test_directed_tree_partition import SOURCE as TREE_SOURCE
from tests.dsl.test_directed_tree_partition import _arborescences
from tests.dsl.test_vowel_inventory_dpp import RAW as INVENTORY_SOURCE
from tests.dsl.test_vowel_inventory_dpp import _inventory_weights, _membership
from tests.evidence.checks._registry import Run
from tests.qiec import test_contextual_edit_runtime as edit_fixture
from tests.test_contextual_edit import _StopAfterInsertion, _channel


def _checked(source: str) -> QiecModule:
    """Use the ordinary compiler and reload the checked module."""
    wire = dumps(load_source(source).qiec)
    module = loads(wire)
    assert isinstance(module, QiecModule) and dumps(module) == wire
    return module


def _native_tree() -> None:
    module = _checked(TREE_SOURCE)
    scores = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0],
            [-0.4, 0.0, 0.37, -0.1],
            [0.58, 0.0, 0.0, 0.28],
            [-0.12, 0.0, -torch.inf, 0.0],
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    root = 1
    mask = torch.ones_like(scores, dtype=torch.bool)
    mask[2, 0] = False
    data = {"scores": scores, "root": root, "mask": mask}
    for _ in range(2):
        terms, support = _arborescences(scores, root, mask)
        assert ((1, 0), (0, 2), (1, 3)) in support
        assert ((1, 0), (1, 2), (1, 3)) in support
        expected = terms.logsumexp(0)
        actual = run_program(
            module, "tree", data=data, sites={}, numbers=NumberDomain.of(scores)
        ).value
        assert isinstance(actual, torch.Tensor)
        torch.testing.assert_close(actual, expected)
        gradient = torch.autograd.grad(actual, scores)
        torch.testing.assert_close(gradient, torch.autograd.grad(expected, scores))
        with torch.no_grad():
            scores.add_(0.05 * gradient[0])


def _root_outside_nodes() -> object:
    return run_program(
        _checked(TREE_SOURCE),
        "tree",
        data={"scores": [[0.0, 0.1], [0.2, 0.0]], "root": 2, "mask": [[True] * 2] * 2},
        sites={},
    )


def _finite_inventory() -> None:
    module = _checked(INVENTORY_SOURCE)
    features = torch.tensor(
        [[1.0, 0.0], [0.4, 1.1], [0.2, -0.5]],
        dtype=torch.float64,
        requires_grad=True,
    )
    mass = _inventory_weights(features)
    partition = sum(mass.values(), features.new_zeros(()))
    entries = []
    for subset, weight in mass.items():
        actual = run_program(
            module,
            "inventory",
            data={
                "features": features,
                "membership": _membership(subset, len(features)),
            },
            sites={},
            numbers=NumberDomain.of(features),
        ).value
        assert isinstance(actual, torch.Tensor)
        expected = weight / partition
        probability = actual.exp()
        torch.testing.assert_close(probability, expected, rtol=1e-12, atol=1e-14)
        entries.append(probability.detach())
        if len(subset) == 3:
            assert actual.isneginf()
            torch.testing.assert_close(
                torch.autograd.grad(actual, features)[0],
                features.new_zeros(features.shape),
            )
        else:
            torch.testing.assert_close(
                torch.autograd.grad(probability, features),
                torch.autograd.grad(expected, features, retain_graph=True),
                rtol=1e-12,
                atol=1e-14,
            )
    torch.testing.assert_close(sum(entries), features.new_ones(()))


def _real_membership() -> object:
    return load_source(
        INVENTORY_SOURCE.replace(
            "membership : Tensor[Bool]([n])", "membership : Tensor[Real]([n])"
        )
    )


def _bounded_particles() -> None:
    # Enumerate the existing exact joint law of the three ordered draws.
    # This checks the expectation of the unnormalized mass and derivative.
    with pytest.MonkeyPatch.context() as patch:
        particle_oracle.test_complete_ordered_particle_law_recovers_mass_and_target_derivative(
            patch
        )


def _proposal_missing_support() -> object:
    initial = torch.zeros(1, dtype=torch.float64)

    def advance(_step, states):
        return states[:, None, :].expand(-1, 2, -1), initial.new_zeros(2, 2)

    def propose(_step, _candidates, targets):
        logits = targets.new_tensor((0.0, -torch.inf)).expand_as(targets)
        return logits, torch.zeros_like(targets)

    return sequence_particle_filter(
        initial,
        advance,
        propose,
        steps=2,
        particles=2,
        actions=2,
        max_candidates=8,
        max_state_elements=4,
    )


def _global_edit_request(*, work: int = 33) -> FixedGlobalContextualEditRequest:
    return FixedGlobalContextualEditRequest(
        observation=edit_fixture._request(
            inputs=((), ()),
            outputs=((), (0,)),
            output_alphabet=("outputs", 1),
            max_states=7,
            max_work=work,
        ),
    )


def _global_edit() -> None:
    wire = dumps(_global_edit_request())
    request = loads(wire)
    assert isinstance(request, FixedGlobalContextualEditRequest)
    assert dumps(request) == wire
    scorer = _StopAfterInsertion(offset=1e300)
    provider = ContextualEditRuntimeProvider(
        request, {edit_fixture._CHANNEL: _channel(scorer, output_size=1)}
    )
    module = edit_fixture._native(request)
    # The two complete paths have the same huge first action and terminal
    # factors 1 and 3 (or 1 after refitting the continuation log weight).
    for step, (insert, derivative) in enumerate(((3 / 4, 3 / 16), (1 / 2, 1 / 4)), 1):
        value = edit_fixture._run(module, provider).value
        assert isinstance(value, torch.Tensor)
        probabilities = value.exp()
        torch.testing.assert_close(
            probabilities, value.new_tensor((1 - insert, insert)), atol=1e-15, rtol=0
        )
        (gradient,) = torch.autograd.grad(probabilities[1], scorer.stop)
        torch.testing.assert_close(
            gradient, value.new_tensor(derivative), atol=1e-15, rtol=0
        )
        assert scorer.calls == step
        with torch.no_grad():
            scorer.stop.zero_()


def _global_edit_below_work() -> object:
    request = _global_edit_request(work=32)
    scorer = _StopAfterInsertion()
    try:
        return ContextualEditRuntimeProvider(
            request, {edit_fixture._CHANNEL: _channel(scorer, output_size=1)}
        )
    finally:
        assert scorer.calls == 0


CASES: dict[tuple[str, str], Run] = {
    ("checked-directed-tree", "Q19"): _native_tree,
    ("checked-finite-dpp", "Q26"): _finite_inventory,
    ("sequence-particle-filter", "Q27"): _bounded_particles,
    ("checked-global-contextual-edit", "Q14"): _global_edit,
}

REFUSALS: dict[tuple[str, str], Callable[[], object]] = {
    ("checked-directed-tree", "Q19-root"): _root_outside_nodes,
    ("checked-finite-dpp", "Q26-membership"): _real_membership,
    ("sequence-particle-filter", "Q27-support"): _proposal_missing_support,
    ("checked-global-contextual-edit", "Q14-budget"): _global_edit_below_work,
}

QUESTIONS = {
    "Q19-root": "checked directed tree query with an out-of-range root",
    "Q26": "finite inventory likelihood with a subset normalizer and live derivatives",
    "Q26-membership": "finite inventory query with real-valued membership",
    "Q27": "bounded sequential estimates of unnormalized path mass and its derivative",
    "Q27-support": "sequential proposal excludes a positive target action",
    "Q14-budget": "global contextual normalization exceeds combined chart work",
}
