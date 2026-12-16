"""``std.statespace`` against the linear-Gaussian state-space oracles.

The model of the linear-Gaussian state-space example (a two-dimensional
state driven by a one-dimensional input, isotropic noise) is run through
an import of the module on the reference machine. Its oracles are the
example's hand-written float64 smoother and an explicit-gain Kalman
filter, both written here without the library's kernels. The driver
enters as a per-position offset ``B u_t + b`` through the ``_varying``
form, and as a constant offset (zero driver) through the constant forms.
Every comparison is at ``abs=1e-10`` in float64, the agreement of two
backward-stable recursions over twelve positions of a system with
condition number below 1e2, and each is paired with a wrong oracle (the
transition transposed) that the same tolerance rejects.
"""

from __future__ import annotations

import pytest
import torch
import torch.distributions as D

from quivers.dsl import loads
from quivers.qiec import QiecModule, invoke_entry

_F64 = torch.float64
_ATOL = 1e-10

A = torch.tensor([[0.8, 0.1], [-0.2, 0.7]], dtype=_F64)
B = torch.tensor([[0.5], [-0.3]], dtype=_F64)
B_SHIFT = torch.tensor([0.1, 0.0], dtype=_F64)
C = torch.tensor([[1.0, 0.5], [0.0, 1.0]], dtype=_F64)
C_SHIFT = torch.tensor([0.0, 0.2], dtype=_F64)
Q, R = 0.4, 0.3
LENGTH = 12
EYE = torch.eye(2, dtype=_F64)

_SOURCE = """
import std.statespace as S

export define score[m : Nat](transition : Real[Fin 2, Fin 2], offset : Real[Fin 2], noise : Real[Fin 2, Fin 2], loading : Real[Fin 2, Fin 2], observation_offset : Real[Fin 2], observation_noise : Real[Fin 2, Fin 2], ys : Real[Fin m, Fin 2], observed : Real[Fin m]) : Real !{} =
    let total <- S.log_likelihood[2, 2, m](transition, offset, noise, loading, observation_offset, observation_noise, [0.0, 0.0], [[0.0, 0.0], [0.0, 0.0]], ys, observed)
    return total

export define score_sqrt[m : Nat](transition : Real[Fin 2, Fin 2], offset : Real[Fin 2], noise_factor : Real[Fin 2, Fin 2], loading : Real[Fin 2, Fin 2], observation_offset : Real[Fin 2], observation_noise_factor : Real[Fin 2, Fin 2], ys : Real[Fin m, Fin 2], observed : Real[Fin m]) : Real !{} =
    let total <- S.log_likelihood_sqrt[2, 2, m](transition, offset, noise_factor, loading, observation_offset, observation_noise_factor, [0.0, 0.0], [[0.0, 0.0], [0.0, 0.0]], ys, observed)
    return total

export define score_varying[m : Nat](transitions : Real[Fin m, Fin 2, Fin 2], offsets : Real[Fin m, Fin 2], noises : Real[Fin m, Fin 2, Fin 2], loadings : Real[Fin m, Fin 2, Fin 2], observation_offsets : Real[Fin m, Fin 2], observation_noises : Real[Fin m, Fin 2, Fin 2], ys : Real[Fin m, Fin 2], observed : Real[Fin m]) : Real !{} =
    let total <- S.log_likelihood_varying[2, 2, m](transitions, offsets, noises, loadings, observation_offsets, observation_noises, [0.0, 0.0], [[0.0, 0.0], [0.0, 0.0]], ys, observed)
    return total

export define smoothed[m : Nat](transition : Real[Fin 2, Fin 2], offset : Real[Fin 2], noise : Real[Fin 2, Fin 2], loading : Real[Fin 2, Fin 2], observation_offset : Real[Fin 2], observation_noise : Real[Fin 2, Fin 2], ys : Real[Fin m, Fin 2], observed : Real[Fin m]) : Real[Fin m, Fin 2] !{} =
    let states <- S.rts_smoother[2, 2, m](transition, offset, noise, loading, observation_offset, observation_noise, [0.0, 0.0], [[0.0, 0.0], [0.0, 0.0]], ys, observed)
    return map(states, s -> s.mean)

export define filtered[m : Nat](transition : Real[Fin 2, Fin 2], offset : Real[Fin 2], noise : Real[Fin 2, Fin 2], loading : Real[Fin 2, Fin 2], observation_offset : Real[Fin 2], observation_noise : Real[Fin 2, Fin 2], ys : Real[Fin m, Fin 2], observed : Real[Fin m]) : Real[Fin m, Fin 2] !{} =
    let steps <- S.kalman_filter[2, 2, m](transition, offset, noise, loading, observation_offset, observation_noise, [0.0, 0.0], [[0.0, 0.0], [0.0, 0.0]], ys, observed)
    return map(steps, s -> s.mean)
"""


@pytest.fixture(scope="module")
def module() -> QiecModule:
    checked = loads(_SOURCE).qiec
    assert checked is not None
    return checked


def _simulate(seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Drivers and observations from the known model, as the example simulates them."""
    generator = torch.Generator().manual_seed(seed)
    u = torch.randn(LENGTH, 1, generator=generator, dtype=_F64)
    o = torch.empty(LENGTH, 2, dtype=_F64)
    previous = torch.zeros(2, dtype=_F64)
    for t in range(LENGTH):
        state = (
            A @ previous
            + B @ u[t]
            + B_SHIFT
            + Q * torch.randn(2, generator=generator, dtype=_F64)
        )
        o[t] = C @ state + C_SHIFT + R * torch.randn(2, generator=generator, dtype=_F64)
        previous = state
    return u, o


def _example_smoother(
    u: torch.Tensor, o: torch.Tensor, transition: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The example's smoother, plus the filtered means and the log likelihood."""
    mean, cov = torch.zeros(2, dtype=_F64), torch.zeros(2, 2, dtype=_F64)
    filtered_means, filtered_covs, predicted_means, predicted_covs = [], [], [], []
    total = torch.zeros((), dtype=_F64)
    for t in range(u.shape[0]):
        prior_mean = transition @ mean + B @ u[t] + B_SHIFT
        prior_cov = transition @ cov @ transition.T + Q**2 * EYE
        innovation = C @ prior_cov @ C.T + R**2 * EYE
        total = total + D.MultivariateNormal(
            C @ prior_mean + C_SHIFT, innovation
        ).log_prob(o[t])
        gain = prior_cov @ C.T @ torch.linalg.inv(innovation)
        mean = prior_mean + gain @ (o[t] - C @ prior_mean - C_SHIFT)
        cov = (EYE - gain @ C) @ prior_cov
        predicted_means.append(prior_mean)
        predicted_covs.append(prior_cov)
        filtered_means.append(mean)
        filtered_covs.append(cov)
    means = list(filtered_means)
    covs = list(filtered_covs)
    for t in range(u.shape[0] - 2, -1, -1):
        gain = filtered_covs[t] @ transition.T @ torch.linalg.inv(predicted_covs[t + 1])
        means[t] = filtered_means[t] + gain @ (means[t + 1] - predicted_means[t + 1])
        covs[t] = (
            filtered_covs[t] + gain @ (covs[t + 1] - predicted_covs[t + 1]) @ gain.T
        )
    return torch.stack(means), torch.stack(filtered_means), total


def _call(module: QiecModule, name: str, *arguments: torch.Tensor) -> torch.Tensor:
    value = invoke_entry(
        module, name, arguments, static_arguments=(f"m={LENGTH}",)
    ).value
    assert isinstance(value, torch.Tensor)
    return value


def _constant(transition: torch.Tensor = A) -> tuple[torch.Tensor, ...]:
    return (transition, B_SHIFT, Q**2 * EYE, C, C_SHIFT, R**2 * EYE)


def _undriven() -> torch.Tensor:
    return torch.zeros(LENGTH, 1, dtype=_F64)


def test_constant_forms_equal_the_example_with_a_zero_driver(
    module: QiecModule,
) -> None:
    _, o = _simulate(seed=3)
    u = _undriven()
    observed = torch.ones(LENGTH, dtype=_F64)
    means, filtered_means, total = _example_smoother(u, o, A)
    _, _, wrong = _example_smoother(u, o, A.T)
    got = _call(module, "score", *_constant(), o, observed)
    assert float(got) == pytest.approx(float(total), abs=_ATOL)
    assert float(got) != pytest.approx(float(wrong), abs=_ATOL)
    torch.testing.assert_close(
        _call(module, "filtered", *_constant(), o, observed),
        filtered_means,
        atol=_ATOL,
        rtol=0.0,
    )
    smoothed = _call(module, "smoothed", *_constant(), o, observed)
    torch.testing.assert_close(smoothed, means, atol=_ATOL, rtol=0.0)
    wrong_means, _, _ = _example_smoother(u, o, A.T)
    assert not torch.allclose(smoothed, wrong_means, atol=1e3 * _ATOL)
    # The smoothed means are not the filtered ones before the last position.
    assert not torch.allclose(smoothed[:-1], filtered_means[:-1], atol=1e3 * _ATOL)


def test_the_square_root_form_equals_the_covariance_form(module: QiecModule) -> None:
    _, o = _simulate(seed=4)
    observed = torch.ones(LENGTH, dtype=_F64)
    covariance = _call(module, "score", *_constant(), o, observed)
    sqrt = _call(
        module, "score_sqrt", A, B_SHIFT, Q * EYE, C, C_SHIFT, R * EYE, o, observed
    )
    assert float(sqrt) == pytest.approx(float(covariance), abs=_ATOL)


def test_the_varying_form_reads_the_driver_as_a_per_position_offset(
    module: QiecModule,
) -> None:
    u, o = _simulate(seed=5)
    observed = torch.ones(LENGTH, dtype=_F64)
    _, _, total = _example_smoother(u, o, A)
    _, _, wrong = _example_smoother(u, o, A.T)

    def repeated(matrix: torch.Tensor) -> torch.Tensor:
        return matrix.expand(LENGTH, *matrix.shape).clone()

    offsets = u @ B.T + B_SHIFT
    got = _call(
        module,
        "score_varying",
        repeated(A),
        offsets,
        repeated(Q**2 * EYE),
        repeated(C),
        repeated(C_SHIFT),
        repeated(R**2 * EYE),
        o,
        observed,
    )
    assert float(got) == pytest.approx(float(total), abs=_ATOL)
    assert float(got) != pytest.approx(float(wrong), abs=_ATOL)


def test_a_missing_observation_is_left_out_of_the_likelihood(
    module: QiecModule,
) -> None:
    _, o = _simulate(seed=6)
    observed = torch.ones(LENGTH, dtype=_F64)
    observed[[2, 7]] = 0.0
    got = _call(module, "score", *_constant(), o, observed)
    # The oracle: the dense Gaussian joint of the kept observations.
    loading = torch.block_diag(*([C] * LENGTH))
    powers = [EYE]
    for _ in range(LENGTH):
        powers.append(A @ powers[-1])
    state_mean = torch.cat(
        [
            sum(
                (powers[t - j] @ B_SHIFT for j in range(t + 1)),
                torch.zeros(2, dtype=_F64),
            )
            for t in range(LENGTH)
        ]
    )
    state_cov = torch.zeros(2 * LENGTH, 2 * LENGTH, dtype=_F64)
    for t in range(LENGTH):
        for s in range(LENGTH):
            block = torch.zeros(2, 2, dtype=_F64)
            for j in range(min(t, s) + 1):
                block = block + Q**2 * powers[t - j] @ powers[s - j].T
            state_cov[2 * t : 2 * t + 2, 2 * s : 2 * s + 2] = block
    obs_mean = loading @ state_mean + C_SHIFT.repeat(LENGTH)
    obs_cov = loading @ state_cov @ loading.T + R**2 * torch.eye(2 * LENGTH, dtype=_F64)
    kept = [t for t in range(LENGTH) if t not in (2, 7)]
    rows = torch.tensor([2 * t + i for t in kept for i in range(2)])
    expected = D.MultivariateNormal(obs_mean[rows], obs_cov[rows][:, rows]).log_prob(
        o[kept].reshape(-1)
    )
    assert float(got) == pytest.approx(float(expected), abs=_ATOL)
    every = _call(module, "score", *_constant(), o, torch.ones(LENGTH, dtype=_F64))
    assert float(every) != pytest.approx(float(expected), abs=_ATOL)


def test_the_log_likelihood_has_reverse_mode_derivatives(module: QiecModule) -> None:
    _, o = _simulate(seed=7)
    observed = torch.ones(LENGTH, dtype=_F64)
    observed[4] = 0.0

    def score(transition: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
        return _call(
            module,
            "score",
            transition,
            offset,
            Q**2 * EYE,
            C,
            C_SHIFT,
            R**2 * EYE,
            o,
            observed,
        )

    assert torch.autograd.gradcheck(
        score,
        (A.clone().requires_grad_(), B_SHIFT.clone().requires_grad_()),
    )
