"""Proximal MAP estimation against independent convex solvers.

Each program's negative log joint is, up to a constant, a penalized least
squares objective that scikit-learn or SciPy minimizes by a different
algorithm (coordinate descent, bounded least squares). The estimates must
agree, the reported objective must equal the objective recomputed from the
estimate, and the zeros of the estimate must be exact and fall where the
reference puts them.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
from didactic.api import ValidationError
from scipy.optimize import lsq_linear
from sklearn.linear_model import ElasticNet, Lasso, MultiTaskLasso

from quivers.inference.modes import observed_tensors
from quivers.inference.proximal_map import (
    ProximalMAP,
    ProximalMAPDraws,
    ProximalRefusal,
)
from quivers.experiments.methods import experiment_method
from quivers.inference.reporting import ReportsDiagnostics
from quivers.modeling import Model, ModelFit, ProximalMAPMethod, load_fit, save_fit


@pytest.fixture(autouse=True)
def _float64():
    """Build every literal tensor in float64, matching the references' inputs."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(previous)


_HALF_LOG_TWO_PI = 0.5 * math.log(2.0 * math.pi)


def _fit(
    source: str,
    data: dict[str, torch.Tensor],
    estimator: ProximalMAP | None = None,
) -> ProximalMAPDraws:
    """Bind a program's data and run the estimator."""
    bound = Model(source).bind(data)
    return (estimator or ProximalMAP()).run(
        bound.require_tensor_program(),
        bound.input,
        observed_tensors(bound.tensor_data()),
    )


def _regression(
    seed: int, rows: int, features: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """A design and a response with a sparse truth."""
    generator = torch.Generator().manual_seed(seed)
    design = torch.randn(rows, features, generator=generator, dtype=torch.float64)
    truth = torch.zeros(features, dtype=torch.float64)
    active = torch.arange(0, features, 3)
    truth[active] = torch.tensor([2.0, -1.5, 0.75, 1.0], dtype=torch.float64).repeat(
        features
    )[: len(active)]
    response = design @ truth + 0.3 * torch.randn(
        rows, generator=generator, dtype=torch.float64
    )
    return design, response


_LASSO = """object Row : FinSet _
object Feat : FinSet _
object Out : Real 1
program lasso(y : Real[Fin Row], X : Real[Fin Row, Fin Feat]) : Row -> Out
    let w : Feat <- sample Laplace(loc=0.0, scale=0.5)
    let mean = matmul(X, w)
    observe y : Row <- Normal(loc=mean, scale=1.0)
    return y
export lasso
"""


def test_lasso_matches_coordinate_descent_with_exact_zeros() -> None:
    design, response = _regression(0, 40, 8)
    result = _fit(_LASSO, {"y": response, "X": design})
    estimate = result.samples["w"].reshape(-1).numpy()
    rows, features = design.shape
    reference = Lasso(
        alpha=2.0 / rows, fit_intercept=False, tol=1e-15, max_iter=1_000_000
    ).fit(design.numpy(), response.numpy())

    def objective(w: np.ndarray) -> float:
        residual = response.numpy() - design.numpy() @ w
        return 0.5 * float(residual @ residual) + 2.0 * float(np.abs(w).sum())

    assert result.stopped_by == "tolerance"
    assert np.array_equal(estimate == 0.0, reference.coef_ == 0.0)
    assert (estimate == 0.0).sum() >= 2
    assert result.zeros == {"w": int((estimate == 0.0).sum())}
    assert abs(objective(estimate) - objective(reference.coef_)) <= 1e-8
    np.testing.assert_allclose(estimate, reference.coef_, atol=1e-7)
    constant = rows * _HALF_LOG_TWO_PI + features * math.log(2.0 * 0.5)
    assert result.objective == pytest.approx(objective(estimate) + constant, abs=1e-9)
    assert result.gradient_mapping <= 1e-6


def test_an_iteration_budget_still_ends_on_a_proximal_point() -> None:
    design, response = _regression(0, 40, 8)
    result = _fit(_LASSO, {"y": response, "X": design}, ProximalMAP(max_iterations=3))
    estimate = result.samples["w"].reshape(-1)
    assert result.stopped_by == "iterations"
    assert result.iterations == 3
    assert int((estimate == 0.0).sum()) == result.zeros["w"]
    assert result.objective <= result.history[0]


_GROUP = """object Row : FinSet _
object Src : FinSet _
object Time : FinSet _
object Out : Real 1
program mxne(Y : Real[Fin Row, Fin Time], G : Real[Fin Row, Fin Src], center : Real[Fin Time], b : Real) : Row -> Out
    let J : Src <- sample GroupLaplace(loc=center, scale=b) [over=Time, iid_over=Src]
    let mean = matmul(G, J)
    observe Y : Row <- Normal(loc=mean, scale=1.0) [over=Time]
    return Y
export mxne
"""


@pytest.mark.parametrize(
    ("rows", "sources", "times", "scale"), [(30, 12, 5, 0.25), (60, 150, 20, 0.05)]
)
def test_group_lasso_matches_multitask_lasso(
    rows: int, sources: int, times: int, scale: float
) -> None:
    generator = torch.Generator().manual_seed(rows + sources)
    gain = torch.randn(rows, sources, generator=generator, dtype=torch.float64)
    truth = torch.zeros(sources, times, dtype=torch.float64)
    active = torch.randperm(sources, generator=generator)[:3]
    truth[active] = 2.0 * torch.randn(
        3, times, generator=generator, dtype=torch.float64
    )
    measured = gain @ truth + 0.3 * torch.randn(
        rows, times, generator=generator, dtype=torch.float64
    )
    result = _fit(
        _GROUP,
        {
            "Y": measured,
            "G": gain,
            "center": torch.zeros(times, dtype=torch.float64),
            "b": torch.tensor(scale, dtype=torch.float64),
        },
    )
    estimate = result.samples["J"].reshape(sources, times).numpy()
    reference = MultiTaskLasso(
        alpha=1.0 / (scale * rows), fit_intercept=False, tol=1e-15, max_iter=1_000_000
    ).fit(gain.numpy(), measured.numpy())
    expected = reference.coef_.T

    def objective(j: np.ndarray) -> float:
        residual = measured.numpy() - gain.numpy() @ j
        return (
            0.5 * float((residual**2).sum())
            + float(np.linalg.norm(j, axis=1).sum()) / scale
        )

    rows_zero = np.all(estimate == 0.0, axis=1)
    assert np.array_equal(rows_zero, np.all(expected == 0.0, axis=1))
    assert rows_zero.sum() >= sources // 2
    assert np.array_equal(estimate == 0.0, np.repeat(rows_zero[:, None], times, axis=1))
    assert abs(objective(estimate) - objective(expected)) <= 1e-8
    assert result.gradient_mapping <= 1e-6


_ELASTIC = """object Row : FinSet _
object Feat : FinSet _
object Out : Real 1
program net(y : Real[Fin Row], X : Real[Fin Row, Fin Feat], zero : Real[Fin Feat]) : Row -> Out
    let w : Feat <- sample Laplace(loc=0.0, scale=0.5)
    observe zero : Feat <- Normal(loc=w, scale=0.5)
    let mean = matmul(X, w)
    observe y : Row <- Normal(loc=mean, scale=1.0)
    return y
export net
"""


def test_a_gaussian_factor_on_a_laplace_latent_is_the_elastic_net() -> None:
    design, response = _regression(3, 30, 9)
    zero = torch.zeros(design.shape[1], dtype=torch.float64)
    result = _fit(_ELASTIC, {"y": response, "X": design, "zero": zero})
    estimate = result.samples["w"].reshape(-1).numpy()
    rows = design.shape[0]
    l1, l2 = 2.0 / rows, 4.0 / rows
    reference = ElasticNet(
        alpha=l1 + l2,
        l1_ratio=l1 / (l1 + l2),
        fit_intercept=False,
        tol=1e-15,
        max_iter=1_000_000,
    ).fit(design.numpy(), response.numpy())
    assert np.array_equal(estimate == 0.0, reference.coef_ == 0.0)
    np.testing.assert_allclose(estimate, reference.coef_, atol=1e-7)


_NONNEGATIVE = """object Row : FinSet _
object Feat : FinSet _
object Out : Real 1
program nn(y : Real[Fin Row], X : Real[Fin Row, Fin Feat]) : Row -> Out
    let w : Feat <- sample HalfNormal(scale=2.0)
    let mean = matmul(X, w)
    observe y : Row <- Normal(loc=mean, scale=1.0)
    return y
export nn
"""

_BOX = """object Row : FinSet _
object Feat : FinSet _
object Out : Real 1
program box(y : Real[Fin Row], X : Real[Fin Row, Fin Feat]) : Row -> Out
    let w : Feat <- sample Uniform(low=-0.25, high=0.5)
    let mean = matmul(X, w)
    observe y : Row <- Normal(loc=mean, scale=1.0)
    return y
export box
"""


def test_a_half_normal_latent_is_a_bounded_ridge_with_exact_zeros() -> None:
    design, response = _regression(5, 25, 7)
    response = response - 1.5 * design[:, 1]
    result = _fit(_NONNEGATIVE, {"y": response, "X": design})
    estimate = result.samples["w"].reshape(-1).numpy()
    features = design.shape[1]
    augmented = np.vstack([design.numpy(), np.eye(features) / 2.0])
    target = np.concatenate([response.numpy(), np.zeros(features)])
    reference = lsq_linear(augmented, target, bounds=(0.0, np.inf), tol=1e-15)
    assert np.array_equal(estimate == 0.0, reference.x <= 1e-12)
    assert (estimate == 0.0).sum() >= 1
    np.testing.assert_allclose(estimate, reference.x, atol=1e-7)


def test_a_uniform_latent_is_box_constrained_least_squares() -> None:
    design, response = _regression(7, 25, 7)
    result = _fit(_BOX, {"y": response, "X": design})
    estimate = result.samples["w"].reshape(-1).numpy()
    reference = lsq_linear(
        design.numpy(), response.numpy(), bounds=(-0.25, 0.5), tol=1e-15
    )
    # Torch's uniform excludes its upper end: the box's top is the largest
    # number below it.
    top = np.nextafter(0.5, -np.inf)
    on_bound = (estimate == -0.25) | (estimate == top)
    assert on_bound.sum() >= 2
    assert not (estimate >= 0.5).any()
    assert np.array_equal(
        on_bound,
        (np.abs(reference.x + 0.25) <= 1e-12) | (np.abs(reference.x - 0.5) <= 1e-12),
    )
    np.testing.assert_allclose(estimate, reference.x, atol=1e-7)


_HIERARCHICAL = """object Row : FinSet _
object Feat : FinSet _
object Out : Real 1
program adaptive(y : Real[Fin Row], X : Real[Fin Row, Fin Feat]) : Row -> Out
    let b <- sample LogNormal(loc=-1.0, scale=0.5)
    let w : Feat <- sample Laplace(loc=0.0, scale=b)
    let mean = matmul(X, w)
    observe y : Row <- Normal(loc=mean, scale=1.0)
    return y
export adaptive
"""


def test_a_latent_laplace_scale_alternates_to_a_stationary_point() -> None:
    design, response = _regression(9, 40, 8)
    result = _fit(_HIERARCHICAL, {"y": response, "X": design})
    assert result.scheme == "alternating"
    scale = float(result.samples["b"].reshape(()))
    estimate = result.samples["w"].reshape(-1).numpy()
    rows, features = design.shape
    reference = Lasso(
        alpha=1.0 / (scale * rows), fit_intercept=False, tol=1e-15, max_iter=1_000_000
    ).fit(design.numpy(), response.numpy())
    assert np.array_equal(estimate == 0.0, reference.coef_ == 0.0)
    np.testing.assert_allclose(estimate, reference.coef_, atol=1e-6)
    # The objective's terms in b are ||w||_1 / b + p log b - log LogNormal(b),
    # with -log LogNormal(b) = log b + (log b + 1)^2 / (2 * 0.25) + const; the
    # estimator reads the mode in b (no Jacobian), so the derivative in b
    # vanishes at the estimate.
    l1 = float(np.abs(estimate).sum())
    derivative = (
        -l1 / scale**2
        + features / scale
        + (math.log(scale) + 1.0) / (0.25 * scale)
        + 1.0 / scale
    )
    assert abs(derivative) <= 1e-5


_ASYMMETRIC = """object Feat : FinSet 3
object Out : Real 1
object Row : FinSet 1
program quantile_prior(y : Real[Fin Row]) : Row -> Out
    let w : Feat <- sample AsymmetricLaplace(loc=0.0, scale=1.0, quantile=0.3)
    let total = sum(w)
    observe y : Row <- Normal(loc=total, scale=1.0)
    return y
export quantile_prior
"""

_ABSOLUTE = """object Row : FinSet _
object Feat : FinSet _
object Out : Real 1
program lad(y : Real[Fin Row], X : Real[Fin Row, Fin Feat]) : Row -> Out
    let w : Feat <- sample Normal(loc=0.0, scale=1.0)
    let mean = matmul(X, w)
    observe y : Row <- Laplace(loc=mean, scale=1.0)
    return y
export lad
"""

_SHIFTED = """object Row : FinSet _
object Feat : FinSet _
object Out : Real 1
program shifted(y : Real[Fin Row], X : Real[Fin Row, Fin Feat]) : Row -> Out
    let c <- sample Normal(loc=0.0, scale=1.0)
    let w : Feat <- sample Laplace(loc=c, scale=1.0)
    let mean = matmul(X, w)
    observe y : Row <- Normal(loc=mean, scale=1.0)
    return y
export shifted
"""


def test_refusals_name_their_codes() -> None:
    design, response = _regression(0, 12, 4)
    data = {"y": response, "X": design}
    with pytest.raises(ProximalRefusal) as unsupported:
        _fit(_ASYMMETRIC, {"y": torch.ones(1, dtype=torch.float64)})
    assert unsupported.value.code == "proximal-unsupported"
    with pytest.raises(ProximalRefusal) as likelihood:
        _fit(_ABSOLUTE, data)
    assert likelihood.value.code == "proximal-nonsmooth-likelihood"
    with pytest.raises(ProximalRefusal) as dependent:
        _fit(_SHIFTED, data)
    assert dependent.value.code == "proximal-dependent-parameter"


@pytest.mark.parametrize(
    "options",
    [
        {"max_iterations": 0},
        {"tolerance": 0.0},
        {"tolerance": math.inf},
        {"lipschitz": -1.0},
        {"backtrack": 1.0},
        {"relax": 0.0},
        {"relax": 1.5},
    ],
)
def test_settings_out_of_range_are_refused(options: dict[str, float]) -> None:
    with pytest.raises(ValidationError, match="ProximalMAP"):
        ProximalMAP.model_validate(options)


def test_diagnostics_are_json_values() -> None:
    design, response = _regression(0, 20, 5)
    result = _fit(_LASSO, {"y": response, "X": design})
    diagnostics = result.diagnostics()
    assert diagnostics["scheme"] == "accelerated"
    assert diagnostics["iterations"] == result.iterations
    history = diagnostics["history"]
    assert isinstance(history, list)
    assert history[-1] == pytest.approx(result.objective)
    assert result.evaluations > result.iterations
    assert isinstance(result, ReportsDiagnostics)


def test_a_fit_round_trips_through_a_saved_artifact(tmp_path: Path) -> None:
    design, response = _regression(0, 40, 8)
    fit = Model(_LASSO).fit({"y": response, "X": design}, method=ProximalMAPMethod())
    assert isinstance(fit.posterior, ProximalMAPDraws)
    draws = fit.draws()["w"]
    assert int((draws == 0.0).sum()) == fit.posterior.zeros["w"]
    path = tmp_path / "fit.qvrfit"
    save_fit(fit, path)
    restored = load_fit(path)
    assert isinstance(restored, ModelFit)
    assert isinstance(restored.posterior, ProximalMAPDraws)
    assert restored.posterior.diagnostics() == fit.posterior.diagnostics()
    torch.testing.assert_close(restored.draws()["w"], draws, rtol=0, atol=0)


def test_the_experiment_method_builds_the_estimator_from_its_options() -> None:
    method = experiment_method("proximal_map")
    assert method is not None and method.build_fit is not None
    built = method.build_fit(
        {"iterations": 7, "tolerance": 1e-8, "lipschitz": 2.0, "restart": False}, 11
    )
    assert isinstance(built, ProximalMAPMethod)
    assert built.estimator == ProximalMAP(
        max_iterations=7, tolerance=1e-8, lipschitz=2.0, restart=False, seed=11
    )
    tolerance = method.option("tolerance")
    assert tolerance is not None and not tolerance.admits(0.0)
    absent = method.build_fit(
        {"iterations": 7, "tolerance": 1e-8, "lipschitz": None, "restart": True}, 11
    )
    assert isinstance(absent, ProximalMAPMethod)
    assert absent.estimator.lipschitz is None


_NORMAL_MEAN = """object Obs : FinSet 4
object Values : Real 1

export program mean(scale : Real) : Obs -> Values
    let a <- sample Normal(loc=0.0, scale=scale)
    observe y : Obs <- Normal(loc=a, scale=0.5)
    return a
"""


def test_single_precision_backtracking_stops_at_the_mode() -> None:
    # In float32 the decrease the backtracking bound measures near the mode
    # falls below the objective's rounding; a test without a slack at that
    # precision rejects every step there and inflates the estimate.
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        bound = Model(_NORMAL_MEAN).bind(
            {"y": torch.tensor([0.1, 0.2, 0.3, 0.4]), "scale": torch.tensor(1.0)}
        )
        result = ProximalMAP(tolerance=1e-12).run(
            bound.require_tensor_program(),
            bound.input,
            observed_tensors(bound.tensor_data()),
        )
    finally:
        torch.set_default_dtype(previous)
    # The curvature is 1 / 1 + 4 / 0.25 = 17 and the mode 4 / 17.
    assert result.samples["a"].dtype == torch.float32
    assert result.lipschitz == pytest.approx(17.0, rel=1e-5)
    assert result.backtracks == 0
    assert float(result.samples["a"].reshape(())) == pytest.approx(4 / 17, abs=4e-7)
    assert result.stopped_by == "tolerance"
