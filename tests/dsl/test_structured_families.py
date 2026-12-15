"""The sparse Gaussian field and the series laws as QVR families.

Each family is observed and sampled in a program on the compiled runtime
and on the reference machine. Both machines must agree with each other to
float64 rounding and with an independent dense Gaussian oracle written
here with SciPy; the series laws are scored with samples missing, which
the oracle marginalizes out.
"""

from __future__ import annotations

import math
from typing import cast

import numpy as np
import pytest
import torch
from scipy import stats

from quivers._traced import TracedGraph
from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads
from quivers.dsl.compiler._prelude import _get_family_registry
from quivers.effects import joint_plan
from quivers.inference.trace import trace
from quivers.transpile.family_meta import FAMILY_META

D = torch.float64
N = 4
X = np.array([1.0, 0.5, -0.5, 2.0])
OBSERVED = np.array([True, False, True, True])
VALUE = np.array([0.3, math.nan, -0.2, 0.5])
FULL_VALUE = np.array([0.3, 0.1, -0.2, 0.5])
AR, MA = 0.4, 0.3
GMRF_TRIPLES = (
    [0, 0, 1, 1, 1, 2, 2, 3, 3],
    [0, 1, 0, 1, 2, 1, 2, 2, 3],
    [2.0, -0.5, -0.5, 2.0, -0.5, -0.5, 2.0, 0.0, 1.5],
)
COVARIANCE = 0.3 * np.ones((N, N)) + 0.7 * np.eye(N)
RHO = 0.4
SAR_TRIPLES = ([0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2], [1.0, 0.5, 0.5, 0.5, 0.5, 1.0])


def _literal(items: list[float] | list[int]) -> str:
    return "[" + ", ".join(repr(item) for item in items) + "]"


def _matrix_literal(matrix: np.ndarray) -> str:
    return "[" + ", ".join(_literal(row.tolist()) for row in matrix) + "]"


def _triples(triples: tuple[list[int], list[int], list[float]]) -> str:
    rows, cols, values = triples
    return f"rows={_literal(rows)}, cols={_literal(cols)}, values={_literal(values)}"


ARGUMENTS = {
    "GaussianMarkov": _triples(GMRF_TRIPLES),
    "ArmaSeries": f"scale=s, ar=a, ma=[{MA}], observed=obs",
    "CovarianceSeries": f"covariance={_matrix_literal(COVARIANCE)}, observed=obs",
    "SarSeries": f"rho={RHO}, scale=s, {_triples(SAR_TRIPLES)}, observed=obs",
}
FAMILIES = sorted(ARGUMENTS)
#: The sparse field has no missing-sample mask; the series laws do.
MASKED = {"ArmaSeries", "CovarianceSeries", "SarSeries"}


def _observe_source(family: str) -> str:
    return f"""object Resp : FinSet 1
program model(x : Real[Fin {N}], obs : Bool[Fin {N}], a : Real[Fin 1]) : Resp -> Resp
    let s <- sample HalfNormal(scale=1.0)
    let mu <- sample Normal(loc=0.0, scale=1.0)
    let m = mu * x
    observe y <- {family}(loc=m, {ARGUMENTS[family]})
    return y
export model
"""


def _sample_source(family: str) -> str:
    arguments = ARGUMENTS[family].replace("scale=s", "scale=0.7").replace(
        "ar=a", f"ar=[{AR}]"
    )
    return f"""object Resp : FinSet 1
program model(obs : Bool[Fin {N}]) : Resp -> Resp
    let v <- sample {family}(loc={_literal((0.5 * X).tolist())}, {arguments})
    return v
export model
"""


def _dense(triples: tuple[list[int], list[int], list[float]]) -> np.ndarray:
    matrix = np.zeros((N, N))
    np.add.at(matrix, (triples[0], triples[1]), triples[2])
    return matrix


def _arma_covariance(scale: float) -> np.ndarray:
    """Autocovariances from the MA(infinity) weights, summed to convergence."""
    psi = np.zeros(4000)
    psi[0] = 1.0
    psi[1] = AR + MA
    for j in range(2, psi.size):
        psi[j] = AR * psi[j - 1]
    gamma = [scale**2 * float(psi[: psi.size - h] @ psi[h:]) for h in range(N)]
    lags = np.abs(np.subtract.outer(np.arange(N), np.arange(N)))
    return np.asarray(gamma)[lags]


def _covariance(family: str, scale: float) -> np.ndarray:
    if family == "GaussianMarkov":
        return np.linalg.inv(_dense(GMRF_TRIPLES))
    if family == "ArmaSeries":
        return _arma_covariance(scale)
    if family == "CovarianceSeries":
        return COVARIANCE
    operator = np.linalg.inv(np.eye(N) - RHO * _dense(SAR_TRIPLES))
    return scale**2 * operator @ operator.T


def _oracle(family: str, value: np.ndarray, loc: np.ndarray, scale: float) -> float:
    keep = OBSERVED if family in MASKED else np.ones(N, dtype=bool)
    covariance = _covariance(family, scale)[np.ix_(keep, keep)]
    return float(
        stats.multivariate_normal(loc[keep], covariance).logpdf(value[keep])
    )


def _data(value: np.ndarray) -> dict[str, torch.Tensor]:
    return {
        "x": torch.tensor(X, dtype=D),
        "obs": torch.tensor(OBSERVED),
        "a": torch.tensor([AR], dtype=D),
        "y": torch.tensor(value, dtype=D),
    }


def _value(family: str) -> np.ndarray:
    return VALUE if family in MASKED else FULL_VALUE


def test_every_structured_family_is_a_registered_conditional_family():
    registry = _get_family_registry()
    for family in FAMILIES:
        assert registry[family].__name__ == f"Conditional{family}"
        assert FAMILY_META[family].quivers_class is registry[family]
        # Every target refuses these families by capability.
        assert FAMILY_META[family].target_names == {}


@pytest.mark.parametrize("family", FAMILIES)
def test_observed_family_agrees_across_machines_and_with_the_dense_oracle(family):
    compiled = loads(_observe_source(family))
    program = cast(MonadicProgram, compiled.morphism)
    scale, mu = 0.7, 0.3
    data = _data(_value(family))
    sites = {"s": torch.tensor(scale, dtype=D), "mu": torch.tensor(mu, dtype=D)}
    runtime = program.log_joint(torch.zeros(1, dtype=torch.long), {**data, **sites})
    reference = compiled.run(
        "model",
        data={name: tensor.tolist() for name, tensor in data.items()},
        sites={name: float(tensor) for name, tensor in sites.items()},
    ).log_joint
    assert reference is not None
    prior = stats.halfnorm.logpdf(scale) + stats.norm.logpdf(mu)
    expected = prior + _oracle(family, _value(family), mu * X, scale)
    torch.testing.assert_close(
        runtime.sum(), torch.tensor(expected, dtype=D), rtol=1e-12, atol=1e-12
    )
    torch.testing.assert_close(
        reference.sum(), torch.tensor(expected, dtype=D), rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize("family", sorted(MASKED))
def test_missing_samples_are_ignored_on_both_machines(family):
    compiled = loads(_observe_source(family))
    program = cast(MonadicProgram, compiled.morphism)
    sites = {"s": torch.tensor(0.7, dtype=D), "mu": torch.tensor(0.3, dtype=D)}
    scores = []
    for missing in (math.nan, 50.0):
        value = VALUE.copy()
        value[~OBSERVED] = missing
        data = _data(value)
        scores.append(
            (
                program.log_joint(torch.zeros(1, dtype=torch.long), {**data, **sites}),
                compiled.run(
                    "model",
                    data={name: tensor.tolist() for name, tensor in data.items()},
                    sites={name: float(tensor) for name, tensor in sites.items()},
                ).log_joint,
            )
        )
    assert torch.equal(scores[0][0], scores[1][0])
    assert scores[0][1] is not None and scores[1][1] is not None
    assert torch.equal(scores[0][1], scores[1][1])
    # An observed sample does change the score: the mask, not the value, decides.
    value = VALUE.copy()
    value[0] = 50.0
    data = _data(value)
    moved = program.log_joint(torch.zeros(1, dtype=torch.long), {**data, **sites})
    assert not torch.equal(moved, scores[0][0])


@pytest.mark.parametrize("family", FAMILIES)
def test_sampled_family_draws_on_both_machines_and_scores_alike(family):
    compiled = loads(_sample_source(family))
    program = cast(MonadicProgram, compiled.morphism)
    data = {"obs": torch.tensor(OBSERVED)}
    drawn = trace(program, torch.zeros(1, 1, dtype=torch.long), dict(data))
    draw = drawn.sites["v"].value
    assert draw.shape == (1, N)
    assert bool(torch.isfinite(draw).all())
    run = compiled.run("model", data={"obs": OBSERVED.tolist()}, seed=11)
    value = torch.as_tensor(run.value, dtype=D).reshape(N)
    assert bool(torch.isfinite(value).all())
    assert run.log_joint is not None
    runtime = program.log_joint(
        torch.zeros(1, dtype=torch.long), {**data, "v": value}
    )
    expected = _oracle(family, value.numpy(), 0.5 * X, 0.7)
    torch.testing.assert_close(
        runtime.sum(), torch.tensor(expected, dtype=D), rtol=1e-12, atol=1e-12
    )
    torch.testing.assert_close(
        run.log_joint.sum(), torch.tensor(expected, dtype=D), rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize("family", FAMILIES)
def test_compiled_joint_is_traced_and_replays_exactly(family):
    """Host work runs as one recorded call, so the joint is a traced graph."""
    program = cast(MonadicProgram, loads(_observe_source(family)).morphism)
    x = torch.zeros(1, dtype=torch.long)
    values = {
        **_data(_value(family)),
        "s": torch.tensor(0.7, dtype=D),
        "mu": torch.tensor(0.3, dtype=D, requires_grad=True),
    }
    first = program.log_joint(x, values)
    plan = joint_plan.compiled_joint(program, x, dict(values))
    assert isinstance(plan, joint_plan.JointPlan)
    graphs = list(joint_plan._JOINT_GRAPHS.entries(plan).values())
    assert graphs and all(isinstance(graph, TracedGraph) for graph in graphs)
    moved = {**values, "mu": torch.tensor(-0.6, dtype=D, requires_grad=True)}
    replayed = program.log_joint(x, moved)
    eager = plan.score(x, moved, {})[1]
    assert torch.equal(replayed, eager)
    assert not torch.equal(replayed, first)
    (grad,) = torch.autograd.grad(replayed.sum(), moved["mu"])
    (eager_grad,) = torch.autograd.grad(
        plan.score(x, moved, {})[1].sum(), moved["mu"]
    )
    torch.testing.assert_close(grad, eager_grad, rtol=1e-12, atol=1e-12)
