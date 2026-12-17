"""The state-space kernels: values, derivatives, batching, refusals.

The filter's oracle is the dense Gaussian joint of a linear-Gaussian
state-space model: the observations of ``T`` positions are jointly normal,
with a mean and a covariance assembled block by block from the transition
and emission, so the log likelihood is one ``MultivariateNormal`` log
density of a ``T k``-vector, computed without any recursion. A missing
observation is the same joint with that block deleted. The smoother's
oracle is the conditional mean and covariance of the stacked states given
the stacked observations, also from the dense joint. All comparisons are
in float64 at ``_ATOL = 1e-10``: the test systems have condition numbers
below 1e2 and at most 24 rows, so a backward-stable recursion and the dense
factorization agree to about 1e3 times the unit roundoff, which the
tolerance bounds. Each comparison is paired with a wrong oracle that the
same tolerance rejects. Derivatives are checked by
``torch.autograd.gradcheck`` at its default tolerances.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.distributions as D

from quivers.continuous.kalman import filter_fixed
from quivers.qiec.canonical import tensor_type
from quivers.qiec.kernel_application import (
    eager_kernel,
    kernel_result_type,
    normalize_options,
)
from quivers.qiec.kernels import TENSOR_KERNELS
from quivers.qiec.kinds import NAT
from quivers.qiec.tensor_kernels import KernelTypeError, SingularSystem
from quivers.qiec.types import REAL, IndexLiteral, RecordType, TypeExpr

_ATOL = 1e-10
_F64 = torch.float64

_Moments = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


def _generator(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _spd(size: int, seed: int, scale: float = 1.0) -> torch.Tensor:
    base = torch.randn(size, size, generator=_generator(seed), dtype=_F64)
    return scale * (base @ base.T / size + 0.5 * torch.eye(size, dtype=_F64))


class _System:
    """A random linear-Gaussian state-space model and its observations."""

    def __init__(self, width: int, observed: int, length: int, seed: int) -> None:
        generator = _generator(seed)
        self.width, self.observed, self.length = width, observed, length
        self.transition = 0.5 * torch.randn(
            width, width, generator=generator, dtype=_F64
        )
        self.shift = torch.randn(width, generator=generator, dtype=_F64)
        self.noise = _spd(width, seed + 1, 0.5)
        self.loading = torch.randn(observed, width, generator=generator, dtype=_F64)
        self.offset = torch.randn(observed, generator=generator, dtype=_F64)
        self.observation_noise = _spd(observed, seed + 2, 0.7)
        self.start = torch.randn(width, generator=generator, dtype=_F64)
        self.start_covariance = _spd(width, seed + 3)
        self.ys = torch.randn(length, observed, generator=generator, dtype=_F64)


@pytest.mark.parametrize("reverse", [False, True])
def test_fixed_filter_keeps_scores_and_forward_tangents(reverse):
    system = _System(3, 2, 7, 472)
    positions = range(6, -1, -1) if reverse else range(7)
    observations = [
        (system.ys, system.loading, system.offset, system.observation_noise)
    ]

    def score(initial):
        return filter_fixed(
            initial,
            system.start_covariance,
            system.transition,
            system.shift,
            system.noise,
            observations,
            positions,
        )

    initial = system.start.requires_grad_()
    expected = score(initial)
    (gradient,) = torch.autograd.grad(expected, initial)
    with torch.no_grad():
        actual = score(initial)
        assert not actual.is_inference()
        assert torch.equal(actual, expected)
        with torch.autograd.forward_ad.dual_level():
            dual = torch.autograd.forward_ad.make_dual(
                initial, torch.ones_like(initial)
            )
            primal, tangent = torch.autograd.forward_ad.unpack_dual(score(dual))
            assert torch.equal(primal, expected)
            torch.testing.assert_close(tangent, gradient.sum(), rtol=1e-12, atol=1e-12)

        observations[0] = (
            system.ys,
            system.loading,
            system.offset,
            -1000 * torch.eye(2, dtype=_F64),
        )
        with pytest.raises(SingularSystem, match="innovation covariance"):
            score(initial)
        assert not torch.is_inference_mode_enabled()


def _joint(
    system: _System, transition: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The stacked states' mean and covariance, the observations', and their cross covariance.

    With ``s_{-1} ~ N(m0, P0)`` and ``s_t = A s_{t-1} + c + e_t``,
    ``s_t = A^{t+1} s_{-1} + sum_{j <= t} A^{t-j} (c + e_j)``.
    """
    a = system.transition if transition is None else transition
    d, n = system.width, system.length
    powers = [torch.eye(d, dtype=_F64)]
    for _ in range(n + 1):
        powers.append(a @ powers[-1])
    state_mean = torch.zeros(n * d, dtype=_F64)
    state_cov = torch.zeros(n * d, n * d, dtype=_F64)
    for t in range(n):
        mean = powers[t + 1] @ system.start
        for j in range(t + 1):
            mean = mean + powers[t - j] @ system.shift
        state_mean[t * d : (t + 1) * d] = mean
        for u in range(n):
            block = powers[t + 1] @ system.start_covariance @ powers[u + 1].T
            for j in range(min(t, u) + 1):
                block = block + powers[t - j] @ system.noise @ powers[u - j].T
            state_cov[t * d : (t + 1) * d, u * d : (u + 1) * d] = block
    loading = torch.block_diag(*([system.loading] * n))
    obs_mean = loading @ state_mean + system.offset.repeat(n)
    obs_cov = loading @ state_cov @ loading.T + torch.block_diag(
        *([system.observation_noise] * n)
    )
    return state_mean, state_cov, obs_mean, obs_cov, state_cov @ loading.T


def _dense_log_likelihood(
    system: _System, kept: list[int], transition: torch.Tensor | None = None
) -> float:
    """The log density of the kept positions' observations under the dense joint."""
    _, _, obs_mean, obs_cov, _ = _joint(system, transition)
    index = torch.tensor(
        [t * system.observed + i for t in kept for i in range(system.observed)]
    )
    return float(
        D.MultivariateNormal(obs_mean[index], obs_cov[index][:, index]).log_prob(
            system.ys[kept].reshape(-1)
        )
    )


def _filter(
    system: _System, kept: set[int] | None = None
) -> tuple[torch.Tensor, list[_Moments]]:
    """The kernels' filter: the log likelihood and each position's moments.

    A position outside ``kept`` is updated at weight zero, the masked form
    of a missing observation. Each position's moments are the filtered
    mean and covariance and the predicted mean and covariance.
    """
    predict, update = eager_kernel("kalman_predict"), eager_kernel("kalman_update")
    mean, covariance = system.start, system.start_covariance
    total = torch.zeros((), dtype=_F64)
    moments: list[_Moments] = []
    for t in range(system.length):
        predicted_cov, predicted_mean = predict(
            mean, covariance, system.transition, system.shift, system.noise
        )
        weight = torch.tensor(1.0 if kept is None or t in kept else 0.0, dtype=_F64)
        covariance, evidence, mean = update(
            predicted_mean,
            predicted_cov,
            system.ys[t],
            system.loading,
            system.offset,
            system.observation_noise,
            weight,
        )
        total = total + evidence
        moments.append((mean, covariance, predicted_mean, predicted_cov))
    return total, moments


def test_the_filter_equals_the_dense_joint_and_rejects_a_transposed_transition():
    system = _System(width=3, observed=2, length=7, seed=0)
    got, _ = _filter(system)
    every = list(range(system.length))
    expected = _dense_log_likelihood(system, every)
    wrong = _dense_log_likelihood(system, every, system.transition.T)
    assert float(got) == pytest.approx(expected, abs=_ATOL)
    assert abs(float(got) - wrong) > 1e3 * _ATOL


def test_a_missing_observation_is_the_dense_marginal_over_the_kept_positions():
    system = _System(width=3, observed=2, length=8, seed=4)
    kept = [0, 1, 3, 4, 7]
    got, _ = _filter(system, set(kept))
    assert float(got) == pytest.approx(_dense_log_likelihood(system, kept), abs=_ATOL)
    # Scoring the missing positions too is another quantity.
    full = _dense_log_likelihood(system, list(range(system.length)))
    assert abs(float(got) - full) > 1e3 * _ATOL


def test_the_ar1_with_a_missing_sample_fixture():
    """AR(1) at rho = 1/2 and unit innovations, seen exactly at 2, -, 0.5.

    The stationary law N(0, 4/3) is its own image under one step, so the
    message one step before the first sample is N(0, 4/3) as well. Past the gap, x_2 given x_0 = 2 is
    N(0.25 * 2, 1 + 0.25) = N(0.5, 1.25). An exact observation is a
    singular noise covariance, admitted at weight one, and the gap is
    weight zero.
    """
    predict, update = eager_kernel("kalman_predict"), eager_kernel("kalman_update")
    rho, one = torch.tensor([[0.5]], dtype=_F64), torch.eye(1, dtype=_F64)
    zero, exact = torch.zeros(1, dtype=_F64), torch.zeros(1, 1, dtype=_F64)
    mean, covariance = zero, torch.tensor([[4.0 / 3.0]], dtype=_F64)
    total = torch.zeros((), dtype=_F64)
    for value, weight in ((2.0, 1.0), (math.nan, 0.0), (0.5, 1.0)):
        covariance, mean = predict(mean, covariance, rho, zero, one)
        covariance, evidence, mean = update(
            mean,
            covariance,
            torch.tensor([0.0 if math.isnan(value) else value], dtype=_F64),
            one,
            zero,
            exact,
            torch.tensor(weight, dtype=_F64),
        )
        total = total + evidence
    expected = math.log(
        math.exp(-2.0 * 2.0 / (2 * 4.0 / 3.0)) / math.sqrt(2 * math.pi * 4.0 / 3.0)
    ) + math.log(1.0 / math.sqrt(2 * math.pi * 1.25))
    assert float(total) == pytest.approx(expected, abs=_ATOL)
    # Scoring the gap's placeholder as an observation is another model.
    assert float(total) != pytest.approx(expected + math.log(0.5), abs=_ATOL)


def test_a_tempered_observation_is_the_exact_power_of_its_density():
    """At weight w the update is the normalized product with N(y; Hx + d, R)^w.

    The evidence of a scalar model is checked against the integral of
    N(x; m, P) N(y; h x + d, r)^w over x in closed form:
    the integrand is Gaussian in x, with precision 1/P + w h^2 / r.
    """
    update = eager_kernel("kalman_update")
    m, p, h, d, r, y = 0.3, 1.7, 0.8, -0.2, 0.6, 1.1
    for w in (0.3, 1.0, 2.5):
        covariance, evidence, mean = update(
            torch.tensor([m], dtype=_F64),
            torch.tensor([[p]], dtype=_F64),
            torch.tensor([y], dtype=_F64),
            torch.tensor([[h]], dtype=_F64),
            torch.tensor([d], dtype=_F64),
            torch.tensor([[r]], dtype=_F64),
            torch.tensor(w, dtype=_F64),
        )
        precision = 1.0 / p + w * h * h / r
        posterior_mean = (m / p + w * h * (y - d) / r) / precision
        log_integral = (
            -0.5 * math.log(2 * math.pi * p)
            - 0.5 * w * math.log(2 * math.pi * r)
            + 0.5 * math.log(2 * math.pi / precision)
            - 0.5 * (m * m / p + w * (y - d) ** 2 / r)
            + 0.5 * precision * posterior_mean**2
        )
        assert float(evidence) == pytest.approx(log_integral, abs=_ATOL)
        assert float(mean[0]) == pytest.approx(posterior_mean, abs=_ATOL)
        assert float(covariance[0, 0]) == pytest.approx(1.0 / precision, abs=_ATOL)


def test_the_smoother_equals_the_dense_conditional_moments():
    system = _System(width=2, observed=2, length=6, seed=9)
    _, moments = _filter(system)
    step = eager_kernel("rts_step")
    smoothed_mean, smoothed_cov = moments[-1][0], moments[-1][1]
    means, covariances = [smoothed_mean], [smoothed_cov]
    for t in range(system.length - 2, -1, -1):
        filtered_mean, filtered_cov = moments[t][0], moments[t][1]
        predicted_mean, predicted_cov = moments[t + 1][2], moments[t + 1][3]
        smoothed_cov, smoothed_mean = step(
            filtered_mean,
            filtered_cov,
            predicted_mean,
            predicted_cov,
            system.transition,
            smoothed_mean,
            smoothed_cov,
        )
        means.insert(0, smoothed_mean)
        covariances.insert(0, smoothed_cov)
    state_mean, state_cov, obs_mean, obs_cov, cross = _joint(system)
    gain = torch.linalg.solve(obs_cov, cross.T).T
    expected_mean = state_mean + gain @ (system.ys.reshape(-1) - obs_mean)
    expected_cov = state_cov - gain @ cross.T
    d = system.width
    for t in range(system.length):
        block = slice(t * d, (t + 1) * d)
        torch.testing.assert_close(means[t], expected_mean[block], atol=_ATOL, rtol=0.0)
        torch.testing.assert_close(
            covariances[t], expected_cov[block, block], atol=_ATOL, rtol=0.0
        )
    # The filtered means are not the smoothed ones before the last position.
    assert not torch.allclose(moments[0][0], expected_mean[:d], atol=1e3 * _ATOL)


def test_the_square_root_forms_agree_with_the_covariance_forms():
    system = _System(width=4, observed=3, length=5, seed=13)
    predict_factor = eager_kernel("kalman_predict_factor")
    update_factor = eager_kernel("kalman_update_factor")
    mean = system.start
    factor = torch.linalg.cholesky(system.start_covariance)
    noise_factor = torch.linalg.cholesky(system.noise)
    observation_factor = torch.linalg.cholesky(system.observation_noise)
    total = torch.zeros((), dtype=_F64)
    for t in range(system.length):
        factor, mean = predict_factor(
            mean, factor, system.transition, system.shift, noise_factor
        )
        factor, evidence, mean = update_factor(
            mean,
            factor,
            system.ys[t],
            system.loading,
            system.offset,
            observation_factor,
        )
        total = total + evidence
    expected, moments = _filter(system)
    assert float(total) == pytest.approx(float(expected), abs=_ATOL)
    torch.testing.assert_close(mean, moments[-1][0], atol=_ATOL, rtol=0.0)
    torch.testing.assert_close(factor @ factor.T, moments[-1][1], atol=_ATOL, rtol=0.0)


def test_batched_calls_equal_looped_calls():
    update = eager_kernel("kalman_update")
    systems = [_System(width=3, observed=2, length=1, seed=seed) for seed in (1, 2)]
    args = [
        (
            s.start,
            s.start_covariance,
            s.ys[0],
            s.loading,
            s.offset,
            s.observation_noise,
        )
        for s in systems
    ]
    batched = update(*(torch.stack(items) for items in zip(*args, strict=True)))
    for index, single in enumerate(args):
        for got, expected in zip(batched, update(*single), strict=True):
            torch.testing.assert_close(got[index], expected, atol=_ATOL, rtol=0.0)


def test_the_filter_has_reverse_mode_derivatives():
    system = _System(width=2, observed=2, length=3, seed=21)

    def log_likelihood(
        transition: torch.Tensor, noise_root: torch.Tensor, offset: torch.Tensor
    ) -> torch.Tensor:
        system.transition = transition
        system.noise = noise_root @ noise_root.T + 0.1 * torch.eye(2, dtype=_F64)
        system.offset = offset
        total, _ = _filter(system, {0, 2})
        return total

    inputs = (
        system.transition.clone().requires_grad_(),
        torch.linalg.cholesky(system.noise).clone().requires_grad_(),
        system.offset.clone().requires_grad_(),
    )
    assert torch.autograd.gradcheck(log_likelihood, inputs)


def test_the_tempered_update_and_smoother_have_reverse_mode_derivatives():
    update, step = eager_kernel("kalman_update"), eager_kernel("rts_step")
    system = _System(width=2, observed=2, length=2, seed=23)

    def tempered(weight: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        covariance, evidence, mean = update(
            system.start,
            system.start_covariance,
            system.ys[0],
            system.loading,
            system.offset,
            noise @ noise.T + 0.2 * torch.eye(2, dtype=_F64),
            weight,
        )
        return evidence + covariance.sum() + mean.sum()

    assert torch.autograd.gradcheck(
        tempered,
        (
            torch.tensor(0.7, dtype=_F64, requires_grad=True),
            system.observation_noise.clone().requires_grad_(),
        ),
    )

    def smoothed(transition: torch.Tensor, later: torch.Tensor) -> torch.Tensor:
        predicted = transition @ system.start_covariance @ transition.T + system.noise
        covariance, mean = step(
            system.start,
            system.start_covariance,
            transition @ system.start + system.shift,
            predicted,
            transition,
            later,
            0.5 * predicted,
        )
        return covariance.sum() + mean.sum()

    assert torch.autograd.gradcheck(
        smoothed,
        (
            system.transition.clone().requires_grad_(),
            system.shift.clone().requires_grad_(),
        ),
    )


# ---------------------------------------------------------------------------
# Rules and refusals
# ---------------------------------------------------------------------------


def _n(extent: int) -> IndexLiteral:
    return IndexLiteral(value=extent, sort=NAT)


def _real(*extents: int) -> TypeExpr:
    return tensor_type(REAL, tuple(_n(extent) for extent in extents))


def _typed(
    name: str, *operands: TypeExpr, **options: bool | int | float | str | IndexLiteral
) -> TypeExpr:
    spec = TENSOR_KERNELS[name]
    return kernel_result_type(name, operands, normalize_options(spec, options))


def _labels(type_: TypeExpr) -> dict[str, TypeExpr]:
    assert isinstance(type_, RecordType)
    return {field.label: field.type for field in type_.row.fields}


def test_rules_assign_record_types_with_batch_axes():
    assert _labels(
        _typed(
            "kalman_predict",
            _real(5, 3),
            _real(5, 3, 3),
            _real(3, 3),
            _real(3),
            _real(3, 3),
        )
    ) == {"covariance": _real(5, 3, 3), "mean": _real(5, 3)}
    assert _labels(
        _typed(
            "kalman_update",
            _real(3),
            _real(3, 3),
            _real(2),
            _real(2, 3),
            _real(2),
            _real(2, 2),
            REAL,
        )
    ) == {"covariance": _real(3, 3), "log_evidence": REAL, "mean": _real(3)}
    assert _typed("gaussian_covariance", REAL, form="scale", width=_n(3)) == _real(3, 3)
    assert _typed("gaussian_covariance", _real(3), form="scale", width=_n(3)) == _real(
        3, 3
    )
    assert _typed(
        "gaussian_covariance", _real(3, 3), form="precision", width=_n(3)
    ) == _real(3, 3)


@pytest.mark.parametrize(
    ("name", "operands", "options"),
    [
        (
            "kalman_predict",
            (_real(3), _real(3, 3), _real(3, 2), _real(3), _real(3, 3)),
            {},
        ),
        (
            "kalman_update",
            (_real(3), _real(3, 3), _real(2), _real(3, 3), _real(2), _real(2, 2)),
            {},
        ),
        (
            "kalman_update",
            (_real(3), _real(3, 3), _real(2), _real(2, 3), _real(2), _real(3, 3)),
            {},
        ),
        ("gaussian_covariance", (_real(2),), {"form": "scale", "width": _n(3)}),
        ("gaussian_covariance", (_real(2, 2),), {"form": "covariance", "width": _n(3)}),
    ],
)
def test_rules_refuse_ill_shaped_calls_with_a_code(name, operands, options):
    with pytest.raises(KernelTypeError) as raised:
        _typed(name, *operands, **options)
    assert raised.value.code.startswith(f"kernel:{name}")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_innovation_replay_writes_only_the_new_product(dtype):
    from quivers._traced import TracedGraph, trace
    from quivers.continuous.kalman import update

    model = _System(4, 7, 1, 334)
    inputs = (
        model.start.to(dtype),
        model.start_covariance.to(dtype),
        model.ys[0].to(dtype),
        model.loading.to(dtype),
        model.offset.to(dtype),
        model.observation_noise.to(dtype),
    )
    snapshots = [(value.clone(), value._version) for value in inputs]
    expected = update(*inputs)
    with torch.no_grad():
        first, graph = trace(update, inputs)
        assert isinstance(graph, TracedGraph)
        torch.testing.assert_close(first, expected, rtol=0, atol=0)
        for args in (inputs, (*inputs[:-1], inputs[-1] * 2), inputs):
            with torch.enable_grad():
                reference = update(*args)
            torch.testing.assert_close(graph.replay(args), reference, rtol=0, atol=0)
        with torch.autograd.forward_ad.dual_level():
            noise = inputs[-1]
            dual = torch.autograd.forward_ad.make_dual(noise, torch.ones_like(noise))
            args = (*inputs[:-1], dual)
            with torch.enable_grad():
                reference = update(*args)
            actual = update(*args)
            for result, target in zip(actual, reference, strict=True):
                torch.testing.assert_close(
                    torch.autograd.forward_ad.unpack_dual(result),
                    torch.autograd.forward_ad.unpack_dual(target),
                    rtol=0,
                    atol=0,
                )
        with pytest.raises(SingularSystem, match="innovation covariance"):
            update(*inputs[:-1], -1e4 * torch.eye(7, dtype=dtype))
    for value, (original, version) in zip(inputs, snapshots, strict=True):
        assert value._version == version
        assert torch.equal(value, original)


def test_an_indefinite_innovation_raises_a_typed_failure():
    update = eager_kernel("kalman_update")
    indefinite = torch.tensor([[1.0, 2.0], [2.0, 1.0]], dtype=_F64)
    with pytest.raises(SingularSystem) as raised:
        update(
            torch.zeros(2, dtype=_F64),
            torch.zeros(2, 2, dtype=_F64),
            torch.zeros(2, dtype=_F64),
            torch.eye(2, dtype=_F64),
            torch.zeros(2, dtype=_F64),
            indefinite,
        )
    assert raised.value.code == "linalg:singular-system"
    assert "kalman_update" in str(raised.value)


def test_a_tempered_observation_needs_a_positive_definite_noise():
    update = eager_kernel("kalman_update")
    args = (
        torch.zeros(1, dtype=_F64),
        torch.eye(1, dtype=_F64),
        torch.ones(1, dtype=_F64),
        torch.eye(1, dtype=_F64),
        torch.zeros(1, dtype=_F64),
        torch.zeros(1, 1, dtype=_F64),
    )
    # Exact and missing observations read no log|R| ...
    update(*args, torch.tensor(1.0, dtype=_F64))
    update(*args, torch.tensor(0.0, dtype=_F64))
    # ... but a tempered one does.
    with pytest.raises(SingularSystem):
        update(*args, torch.tensor(0.5, dtype=_F64))
