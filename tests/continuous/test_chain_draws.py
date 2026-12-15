"""Forward filtering, backward sampling: state draws against exact smoothing posteriors.

Each check compares the empirical moments of many draws with the exact
posterior at a pinned number of standard errors, and pairs it with a wrong
posterior (the filtered law instead of the smoothed one) that the same
check rejects.
"""

from __future__ import annotations

import itertools
import math

import pytest
import torch

from quivers.continuous.chain_draws import (
    categorical_draw,
    finite_path,
    gaussian_path,
    psd_root,
)
from quivers.continuous.kalman import predict, smooth, update

_F64 = torch.float64
_DRAWS = 20_000
_STANDARD_ERRORS = 5.0


def _within(estimate: float, exact: float, error: float) -> bool:
    return abs(estimate - exact) <= _STANDARD_ERRORS * error


# ---------------------------------------------------------------------------
# Gaussian


F = torch.tensor([[0.9, 0.2], [-0.1, 0.8]], dtype=_F64)
C = torch.tensor([0.1, -0.2], dtype=_F64)
Q = torch.tensor([[0.3, 0.05], [0.05, 0.2]], dtype=_F64)
H = torch.tensor([[1.0, 0.5]], dtype=_F64)
D = torch.tensor([0.1], dtype=_F64)
R = torch.tensor([[0.25]], dtype=_F64)
Y = torch.tensor([[0.4], [-1.2], [0.9], [0.3]], dtype=_F64)


def _filtered() -> tuple[
    list[tuple[torch.Tensor, torch.Tensor]],
    list[tuple[torch.Tensor, torch.Tensor]],
]:
    mean = torch.zeros(2, dtype=_F64)
    covariance = torch.zeros(2, 2, dtype=_F64)
    filtered, predicted = [], []
    for y in Y:
        mean, covariance = predict(mean, covariance, F, C, Q)
        predicted.append((mean, covariance))
        mean, covariance, _ = update(mean, covariance, y, H, D, R)
        filtered.append((mean, covariance))
    return filtered, predicted


def test_gaussian_state_draws_have_the_smoothed_moments() -> None:
    filtered, predicted = _filtered()
    transitions = [F] * len(Y)
    smoothed_means, smoothed_covariances = smooth(
        torch.stack([m for m, _ in filtered]),
        torch.stack([p for _, p in filtered]),
        torch.stack([m for m, _ in predicted]),
        torch.stack([p for _, p in predicted]),
        torch.stack(transitions),
    )
    torch.manual_seed(0)
    draws = torch.stack(
        [
            torch.stack(gaussian_path(filtered, predicted, transitions))
            for _ in range(_DRAWS)
        ]
    )
    means = draws.mean(0)
    for t in range(len(Y)):
        for i in range(2):
            variance = float(smoothed_covariances[t, i, i])
            error = math.sqrt(variance / _DRAWS)
            assert _within(float(means[t, i]), float(smoothed_means[t, i]), error)
        centered = draws[:, t] - smoothed_means[t]
        empirical = centered.T @ centered / _DRAWS
        for i, j in itertools.product(range(2), repeat=2):
            exact = smoothed_covariances[t]
            error = math.sqrt(
                float(exact[i, i] * exact[j, j] + exact[i, j] ** 2) / _DRAWS
            )
            assert _within(float(empirical[i, j]), float(exact[i, j]), error)
    # Consecutive states are drawn jointly: their cross-covariance is the
    # smoother's J P^s, not zero.
    smoother_gain = filtered[0][1] @ F.T @ torch.linalg.inv(predicted[1][1])
    cross = smoother_gain @ smoothed_covariances[1]
    centered0 = draws[:, 0] - smoothed_means[0]
    centered1 = draws[:, 1] - smoothed_means[1]
    empirical_cross = centered0.T @ centered1 / _DRAWS
    for i, j in itertools.product(range(2), repeat=2):
        error = math.sqrt(
            float(
                smoothed_covariances[0, i, i] * smoothed_covariances[1, j, j]
                + cross[i, j] ** 2
            )
            / _DRAWS
        )
        assert _within(float(empirical_cross[i, j]), float(cross[i, j]), error)
        if i == j:
            # Independent draws of each position would give zero here,
            # which the same check rejects.
            assert not _within(0.0, float(cross[i, j]), error)


def test_the_gaussian_check_rejects_the_filtered_law() -> None:
    filtered, predicted = _filtered()
    smoothed_means, _ = smooth(
        torch.stack([m for m, _ in filtered]),
        torch.stack([p for _, p in filtered]),
        torch.stack([m for m, _ in predicted]),
        torch.stack([p for _, p in predicted]),
        torch.stack([F] * len(Y)),
    )
    torch.manual_seed(1)
    # Independent draws of the filtered laws: the wrong posterior.
    wrong = torch.stack(
        [
            torch.stack(
                [
                    mean + psd_root(covariance) @ torch.randn(2, dtype=_F64)
                    for mean, covariance in filtered
                ]
            )
            for _ in range(_DRAWS)
        ]
    )
    rejected = False
    for t in range(len(Y) - 1):
        for i in range(2):
            variance = float(wrong[:, t, i].var())
            error = math.sqrt(variance / _DRAWS)
            if not _within(
                float(wrong[:, t, i].mean()), float(smoothed_means[t, i]), error
            ):
                rejected = True
    assert rejected


def test_a_singular_covariance_has_a_root() -> None:
    covariance = torch.tensor([[1.0, 1.0], [1.0, 1.0]], dtype=_F64)
    root = psd_root(covariance)
    torch.testing.assert_close(root @ root.T, covariance, rtol=0, atol=1e-12)


# ---------------------------------------------------------------------------
# Finite


START = torch.tensor([0.6, 0.4], dtype=_F64)
TRANSITION = torch.tensor([[0.8, 0.2], [0.3, 0.7]], dtype=_F64)
EMISSION = torch.tensor([[0.7, 0.2, 0.1], [0.1, 0.3, 0.6]], dtype=_F64)
SYMBOLS = (0, 2, 2, 1)


def _finite_filters() -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    log_filter = START.log()
    log_filters, pairs = [log_filter], []
    for symbol in SYMBOLS:
        pair = TRANSITION.log() + EMISSION[:, symbol].log().unsqueeze(0)
        table = torch.logsumexp(log_filter.unsqueeze(-1) + pair, 0)
        log_filter = table - torch.logsumexp(table, 0)
        log_filters.append(log_filter)
        pairs.append(pair)
    return log_filters, pairs


def _exact_path_law() -> dict[tuple[int, ...], float]:
    weights: dict[tuple[int, ...], float] = {}
    for path in itertools.product(range(2), repeat=len(SYMBOLS) + 1):
        weight = float(START[path[0]])
        for t, symbol in enumerate(SYMBOLS):
            weight *= float(
                TRANSITION[path[t], path[t + 1]] * EMISSION[path[t + 1], symbol]
            )
        weights[path] = weight
    total = sum(weights.values())
    return {path: weight / total for path, weight in weights.items()}


def test_finite_paths_have_the_exact_posterior() -> None:
    log_filters, pairs = _finite_filters()
    exact = _exact_path_law()
    torch.manual_seed(2)
    counts: dict[tuple[int, ...], int] = dict.fromkeys(exact, 0)
    for _ in range(_DRAWS):
        path = tuple(int(state) for state in finite_path(log_filters, pairs))
        counts[path] += 1
    for path, probability in exact.items():
        error = math.sqrt(probability * (1 - probability) / _DRAWS)
        assert _within(counts[path] / _DRAWS, probability, error)


def test_the_finite_check_rejects_the_filtered_law() -> None:
    log_filters, _ = _finite_filters()
    exact = _exact_path_law()
    torch.manual_seed(3)
    counts: dict[tuple[int, ...], int] = dict.fromkeys(exact, 0)
    for _ in range(_DRAWS):
        path = tuple(int(categorical_draw(log_filter)) for log_filter in log_filters)
        counts[path] += 1
    assert any(
        not _within(
            counts[path] / _DRAWS,
            probability,
            math.sqrt(probability * (1 - probability) / _DRAWS),
        )
        for path, probability in exact.items()
    )


@pytest.mark.parametrize("weights", [(0.0, 0.0, 1.0), (2.0, -1.0, 0.5)])
def test_a_categorical_draw_has_the_softmax_law(
    weights: tuple[float, float, float],
) -> None:
    logits = torch.tensor(weights, dtype=_F64)
    probabilities = torch.softmax(logits, 0)
    torch.manual_seed(4)
    draws = torch.stack([categorical_draw(logits) for _ in range(_DRAWS)])
    for index in range(3):
        probability = float(probabilities[index])
        error = math.sqrt(probability * (1 - probability) / _DRAWS)
        assert _within(float((draws == index).double().mean()), probability, error)
