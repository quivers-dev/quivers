"""Exact ordered outcome checks for sequential path particle estimates."""

from fractions import Fraction
from itertools import product

import pytest
import torch

from quivers.inference.sequence_particles import sequence_particle_filter


_PARTICLES = tuple(product(range(2), repeat=2))
_FIRST_PROPOSAL = Fraction(1, 4), Fraction(3, 4)
_TWIST = Fraction(3), Fraction(1, 2)
_LIMITS = dict(steps=2, particles=2, actions=2, max_candidates=8, max_state_elements=4)


def _path_mass(first, last):
    h = Fraction(1 + first, 2)
    return h * (2 + (last + 1) * h) / 4


def _path_score(first, last):
    h = Fraction(1 + first, 2)
    return 2 + (1 + first) * (last + 1) / (2 + (last + 1) * h)


def _successor_proposal(first):
    left = Fraction(1 + first, 4)
    return left, 1 - left


def _outcomes():
    """Enumerate the independent categorical laws in sampling order."""
    for first in _PARTICLES:
        w1 = tuple(Fraction(1 + a, 2) * _TWIST[a] / _FIRST_PROPOSAL[a] for a in first)
        ancestry = tuple(weight / sum(w1) for weight in w1)
        for parents in _PARTICLES:
            prefixes = tuple(first[i] for i in parents)
            proposal = tuple(_successor_proposal(a) for a in prefixes)
            for last in _PARTICLES:
                probability = (
                    _FIRST_PROPOSAL[first[0]]
                    * _FIRST_PROPOSAL[first[1]]
                    * ancestry[parents[0]]
                    * ancestry[parents[1]]
                    * proposal[0][last[0]]
                    * proposal[1][last[1]]
                )
                paths = tuple(zip(prefixes, last, strict=True))
                w2 = tuple(
                    _path_mass(a, b) / (Fraction(1 + a, 2) * _TWIST[a] * proposal[i][b])
                    for i, (a, b) in enumerate(paths)
                )
                yield (
                    probability,
                    paths,
                    w1,
                    w2,
                    (
                        ([_FIRST_PROPOSAL] * 2, first),
                        (ancestry, parents),
                        (proposal, last),
                    ),
                )


def _callbacks(theta, proposal_owner):
    action = theta.new_tensor([1.0, 2.0])

    def advance(step, states):
        if step == 0:
            successor = (action * theta).expand(states.shape[0], -1)
            return successor[:, :, None], successor.log()
        successor = states[:, None, :].expand(-1, 2, -1)
        return successor, ((2 + states * action) / 4).log()

    def propose(step, candidates, log_targets):
        assert not candidates.requires_grad and not log_targets.requires_grad
        assert not torch.is_grad_enabled()
        if step == 0:
            row = torch.stack((proposal_owner, 1 - proposal_owner))
            log_twist = candidates.new_tensor(_TWIST_AS_FLOAT).log()
            return row.log().expand_as(log_targets), log_twist.expand_as(log_targets)
        left = candidates[:, 0, 0] / 2
        row = torch.stack((left, 1 - left), dim=1)
        return row.log(), torch.zeros_like(log_targets)

    return advance, propose


_TWIST_AS_FLOAT = tuple(map(float, _TWIST))


def _float_tensor(value):
    if isinstance(value[0], (list, tuple)):
        value = [tuple(map(float, row)) for row in value]
    else:
        value = tuple(map(float, value))
    return torch.tensor(value, dtype=torch.float64)


def test_complete_ordered_particle_law_recovers_mass_and_target_derivative(monkeypatch):
    theta = torch.nn.Parameter(torch.tensor(0.5, dtype=torch.float64))
    proposal = torch.nn.Parameter(theta.new_tensor(0.25))
    advance, propose = _callbacks(theta, proposal)
    initial = theta.new_zeros(1)
    mass_total = mass = event_mass = derivative = Fraction(0)
    posterior_mean = dropped_ancestor_twist = missing_proposal = Fraction(0)

    for probability, paths, w1, w2, draws in _outcomes():
        tape = iter(draws)

        def replay(weights, count, *, generator=None, replacement=False):
            expected, chosen = next(tape)
            expected_weights = _float_tensor(expected)
            torch.testing.assert_close(weights, expected_weights, rtol=0, atol=2e-15)
            chosen = torch.tensor(chosen, dtype=torch.long, device=weights.device)
            if weights.ndim == 2:
                assert count == 1
                return chosen[:, None]
            assert replacement and count == 2
            return chosen

        monkeypatch.setattr(torch, "multinomial", replay)
        result = sequence_particle_filter(initial, advance, propose, **_LIMITS)
        assert next(tape, None) is None
        assert result.candidate_count == 8
        assert tuple(map(tuple, result.paths.tolist())) == paths
        assert not result.log_normalizer.requires_grad
        assert not result.log_probabilities.requires_grad
        normalizer = sum(w1) * sum(w2) / 4
        assert result.log_normalizer.exp().item() == pytest.approx(
            float(normalizer), rel=0, abs=2e-14
        )
        torch.testing.assert_close(
            result.target_log_scores.exp(),
            theta.new_tensor([float(_path_mass(*p)) for p in paths]),
            rtol=0,
            atol=2e-15,
        )
        torch.testing.assert_close(
            result.log_probabilities.exp(),
            theta.new_tensor([float(w / sum(w2)) for w in w2]),
            rtol=0,
            atol=2e-15,
        )
        event = result.paths[:, 1] == 1
        estimate, no_proposal_gradient = torch.autograd.grad(
            result.score_surrogate(event), (theta, proposal), allow_unused=True
        )
        assert no_proposal_gradient is None
        path_weights = tuple(w * sum(w1) / 4 for w in w2)
        event_estimator = sum(
            w for w, (_, b) in zip(path_weights, paths, strict=True) if b
        )
        exact_score = sum(
            w * _path_score(a, b)
            for w, (a, b) in zip(path_weights, paths, strict=True)
            if b
        )
        assert estimate.item() == pytest.approx(float(exact_score), rel=0, abs=5e-14)

        mass_total += probability
        mass += probability * normalizer
        event_mass += probability * event_estimator
        derivative += probability * exact_score
        posterior_mean += probability * event_estimator / normalizer
        dropped_ancestor_twist += probability * sum(
            weight * _TWIST[a]
            for weight, (a, _) in zip(path_weights, paths, strict=True)
        )
        missing_proposal += probability * sum(
            weight * _successor_proposal(a)[b]
            for weight, (a, b) in zip(path_weights, paths, strict=True)
        )

    assert mass_total == 1
    assert mass == sum(_path_mass(a, b) for a, b in _PARTICLES)
    assert event_mass == sum(_path_mass(a, 1) for a in range(2))
    assert derivative == sum(_path_mass(a, 1) * _path_score(a, 1) for a in range(2))
    assert posterior_mean != event_mass / mass
    assert dropped_ancestor_twist != mass
    assert missing_proposal != mass


def test_seeded_kernel_uses_ordered_multinomial_replay():
    initial = torch.zeros(1, dtype=torch.float64)
    advance, propose = _callbacks(initial.new_tensor(0.5), initial.new_tensor(0.25))
    trials = tuple(
        sequence_particle_filter(
            initial,
            advance,
            propose,
            **_LIMITS,
            generator=torch.Generator().manual_seed(10),
        )
        for _ in range(2)
    )
    assert torch.equal(trials[0].paths, trials[1].paths)
    assert torch.equal(trials[0].log_probabilities, trials[1].log_probabilities)
    assert torch.equal(trials[0].log_normalizer, trials[1].log_normalizer)


def test_support_range_terminal_twist_and_caps_are_explicit_failures():
    initial = torch.zeros(1, dtype=torch.float64)
    first_mask = torch.tensor([[False, True], [False, True]])

    def advance(step, states):
        return states[:, None, :].expand(-1, 2, -1), initial.new_zeros(2, 2)

    def propose(step, candidates, targets):
        return targets, targets.new_zeros(targets.shape)

    def missing_proposal(step, candidates, targets):
        return targets.masked_fill(first_mask, -torch.inf), targets.new_zeros(
            targets.shape
        )

    def nontrivial_terminal_twist(step, candidates, targets):
        return targets, targets.new_ones(targets.shape)

    def proposal_underflow(step, candidates, targets):
        return targets.masked_fill(first_mask, -1000.0), targets.new_zeros(
            targets.shape
        )

    def forbidden_action(step, states):
        next_state, scores = advance(step, states)
        return next_state, scores.masked_fill(first_mask, -torch.inf)

    for key in ("max_candidates", "max_state_elements"):
        with pytest.raises(ValueError, match=key):
            sequence_particle_filter(initial, advance, propose, **(_LIMITS | {key: 0}))
    with pytest.raises(ValueError, match="support"):
        sequence_particle_filter(initial, advance, missing_proposal, **_LIMITS)
    with pytest.raises(ValueError, match="terminal"):
        sequence_particle_filter(initial, advance, nontrivial_terminal_twist, **_LIMITS)
    with pytest.raises(OverflowError, match="proposal underflow"):
        sequence_particle_filter(initial, advance, proposal_underflow, **_LIMITS)

    result = sequence_particle_filter(initial, forbidden_action, propose, **_LIMITS)
    assert result.paths.tolist() == [[0, 0], [0, 0]]
    assert result.log_normalizer.item() == 0


def test_binary64_log_evidence_can_outlive_linear_score_coefficients():
    score = torch.nn.Parameter(torch.tensor(-1000.0, dtype=torch.float64))

    def advance(step, states):
        return states[:, None, :].expand(-1, 2, -1), score.expand(2, 2)

    def propose(step, candidates, targets):
        return torch.zeros_like(targets), torch.zeros_like(targets)

    result = sequence_particle_filter(
        score.new_zeros(1), advance, propose, **(_LIMITS | {"steps": 1})
    )
    assert result.log_normalizer.item() == pytest.approx(
        -1000 + torch.log(score.new_tensor(2.0)).item(), rel=0, abs=2e-13
    )
    with pytest.raises(OverflowError, match="unnormalized particle weights"):
        result.score_surrogate()
    empty = result.score_surrogate(torch.zeros(2, dtype=torch.bool))
    assert empty.item() == 0
    assert torch.autograd.grad(empty, score)[0].item() == 0
