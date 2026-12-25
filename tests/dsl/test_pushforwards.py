"""Pushforwards through registered bijectors in sample and observe steps.

``Transformed(base=..., transforms=...)`` pushes a law through a
bijector or a chain of them. Each program here is scored by the
reference runtime and the compiled runtime against the closed-form
density of the law it denotes, written with NumPy, so a wrong
log-Jacobian, a link applied in the wrong order, or a parameter read at
the wrong plate row moves the score off the reference. Refusals are
shown for each way a chain can be ill-typed.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from quivers.dsl import lower_flat_to_qiec
from quivers.dsl.modules import interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.inference.prior import PriorDraws
from quivers.modeling import Model
from quivers.qiec import QiecModule, validate_module
from quivers.qiec.bijectors import find_bijector
from quivers.qiec.execution import run_named
from quivers.qiec.program_runtime import run_program, sample_program

SOURCE = """object Row : FinSet 3
object Values : Real 1

program expo(y : Real[Fin Row]) : Row -> Values
    let mu <- sample Normal(loc=0.0, scale=1.0)
    observe y : Row <- Transformed(base=Normal(loc=mu, scale=1.0), transforms=Exp)
    return mu
program shifted(y : Real[Fin Row], t0 : Real) : Row -> Values
    let mu <- sample Normal(loc=0.0, scale=1.0)
    observe y : Row <- Transformed(base=Gamma(concentration=2.0, rate=1.5), transforms=Affine(loc=t0, scale=1.0))
    return mu
program chain(y : Real[Fin Row], x : Real[Fin Row]) : Row -> Values
    let mu <- sample Normal(loc=0.0, scale=1.0)
    observe y : Row <- Transformed(base=Normal(loc=mu, scale=0.5), transforms=[Exp, Affine(loc=x, scale=2.0)])
    return mu
program wald(y : Real[Fin Row], t0 : Real) : Row -> Values
    let mu <- sample Normal(loc=0.0, scale=1.0)
    observe y : Row <- Transformed(base=InverseGaussian(mu=0.8, shape=2.5), transforms=Affine(loc=t0, scale=1.0))
    return mu
program draw() : Row -> Values
    let v <- sample Transformed(base=Normal(loc=0.4, scale=0.3), transforms=[Exp, Affine(loc=1.0, scale=2.0)])
    return v
export expo
export shifted
export chain
export wald
export draw
"""

Y = np.array([0.5, 1.0, 2.0])
X = np.array([0.1, -0.2, 0.3])
MU = 0.3
T0 = 0.2


def _normal(value: np.ndarray | float, loc: float, scale: float) -> np.ndarray:
    """The normal log density."""
    z = (np.asarray(value) - loc) / scale
    return -0.5 * z**2 - math.log(scale) - 0.5 * math.log(2.0 * math.pi)


def _lognormal(value: np.ndarray, loc: float, scale: float) -> np.ndarray:
    """The log-normal log density, written from the normal's."""
    return _normal(np.log(value), loc, scale) - np.log(value)


def _gamma(value: np.ndarray, concentration: float, rate: float) -> np.ndarray:
    """The gamma log density."""
    return (
        concentration * math.log(rate)
        - math.lgamma(concentration)
        + (concentration - 1.0) * np.log(value)
        - rate * value
    )


def _wald(value: np.ndarray, mean: float, shape: float) -> np.ndarray:
    """The inverse Gaussian (Wald) log density."""
    return 0.5 * (np.log(shape) - np.log(2.0 * math.pi) - 3.0 * np.log(value)) - (
        shape * (value - mean) ** 2 / (2.0 * mean**2 * value)
    )


#: Each program's data and its closed-form log joint at ``mu = MU``.
CASES: dict[str, tuple[dict[str, tuple[float, ...] | float], float]] = {
    "expo": (
        {"y": tuple(Y)},
        float(_normal(MU, 0.0, 1.0) + _lognormal(Y, MU, 1.0).sum()),
    ),
    "shifted": (
        {"y": tuple(Y), "t0": T0},
        float(_normal(MU, 0.0, 1.0) + _gamma(Y - T0, 2.0, 1.5).sum()),
    ),
    "chain": (
        {"y": tuple(Y), "x": tuple(X)},
        float(
            _normal(MU, 0.0, 1.0)
            + (_lognormal((Y - X) / 2.0, MU, 0.5) - math.log(2.0)).sum()
        ),
    ),
    "wald": (
        {"y": tuple(Y), "t0": T0},
        float(_normal(MU, 0.0, 1.0) + _wald(Y - T0, 0.8, 2.5).sum()),
    ),
}


@pytest.fixture(scope="module")
def module() -> QiecModule:
    """The checked module of every program."""
    lowered = lower_flat_to_qiec(
        interpret_source(SOURCE), module_name="pushforwards", file_path="p.qvr"
    )
    validate_module(lowered)
    return lowered


@pytest.mark.parametrize("program", sorted(CASES))
def test_reference_runtime_scores_the_pushforward(
    module: QiecModule, program: str
) -> None:
    """The reference runtime gives the closed-form log joint."""
    data, expected = CASES[program]
    run = run_program(module, program, data=data, sites={"mu": MU})
    assert float(run.log_joint) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("program", sorted(CASES))
def test_compiled_runtime_scores_the_pushforward(program: str) -> None:
    """The compiled runtime gives the closed-form log joint."""
    data, expected = CASES[program]
    trace = (
        Model(SOURCE, entry=program)
        .bind(data)
        .trace({"mu": torch.tensor(MU, dtype=torch.float64)})
    )
    assert trace.log_joint is not None
    assert float(trace.log_joint.sum()) == pytest.approx(expected, rel=1e-6)


def test_the_reference_scores_move_with_the_link_order(module: QiecModule) -> None:
    """Applying the affine link before the exponential is another law."""
    data, expected = CASES["chain"]
    swapped = float(
        _normal(MU, 0.0, 1.0)
        + (_normal((np.log(Y) - X) / 2.0, MU, 0.5) - np.log(Y) - math.log(2.0)).sum()
    )
    run = run_program(module, "chain", data=data, sites={"mu": MU})
    assert float(run.log_joint) == pytest.approx(expected, rel=1e-12)
    assert abs(float(run.log_joint) - swapped) > 1e-3


def test_a_draw_through_the_chain_is_scored_where_it_lands(
    module: QiecModule,
) -> None:
    """A drawn value lies in the chain's image and replays to its density."""
    for _ in range(5):
        run = sample_program(module, "draw", data={})
        value = float(run.value)  # type: ignore[arg-type]
        assert value > 1.0
        expected = float(_lognormal(np.array([(value - 1.0) / 2.0]), 0.4, 0.3)[0])
        expected -= math.log(2.0)
        assert float(run.log_joint) == pytest.approx(expected, rel=1e-12)
        replay = run_program(module, "draw", data={}, sites={"v": value})
        assert float(replay.log_joint) == pytest.approx(expected, rel=1e-12)


def test_the_compiled_draws_follow_the_pushforward() -> None:
    """The compiled sampler's draws have the pushforward's moments."""
    draws = Model(SOURCE, entry="draw").bind({}).prior_draws(num_samples=4000, seed=0)
    assert isinstance(draws, PriorDraws)
    values = draws.samples["v"].double().reshape(-1)
    assert bool((values > 1.0).all())
    logs = torch.log((values - 1.0) / 2.0)
    assert float(logs.mean()) == pytest.approx(0.4, abs=0.03)
    assert float(logs.std()) == pytest.approx(0.3, abs=0.03)


REFUSALS = {
    "unknown": (
        "Transformed(base=Normal(loc=0.0, scale=1.0), transforms=Cube)",
        "not a registered bijector",
    ),
    "discrete": (
        "Transformed(base=Poisson(rate=2.0), transforms=Exp)",
        "over the reals",
    ),
    "arity": (
        "Transformed(base=Normal(loc=0.0, scale=1.0), transforms=Affine(loc=1.0))",
        "scale",
    ),
    "shape": (
        "Transformed(base=Normal(loc=0.0, scale=1.0), transforms=Linear(weight=w))",
        "does not map these values",
    ),
    "number": (
        "Transformed(base=Normal(loc=0.0, scale=1.0), transforms=2.0)",
        "bijector",
    ),
}


@pytest.mark.parametrize("case", sorted(REFUSALS))
def test_ill_typed_chains_are_refused(case: str) -> None:
    """A chain that names no bijector, misapplies one, or does not fit the
    law's values is refused when the module is checked."""
    construction, message = REFUSALS[case]
    source = f"""object Row : FinSet 2
program bad(y : Real, w : Real[Fin Row, Fin Row]) : Row -> Row
    observe y <- {construction}
    return y
export bad
"""
    with pytest.raises(QiecDiagnosticError, match=message):
        lower_flat_to_qiec(interpret_source(source), module_name="b", file_path="b.qvr")


CENSORED = """object Row : FinSet 4
object Values : Real 1

program p(y : Real[Fin Row], c : Int[Fin Row], u : Real[Fin Row]) : Row -> Values
    let a <- sample Normal(loc=0.0, scale=2.0)
    observe y : Row <- Transformed(base=Normal(loc=a, scale=1.0), transforms=[Exp, Affine(loc=0.5, scale=2.0)]) [cens=c, cens_upper=u]
    return a
export p
"""


def test_recorded_events_score_the_pushforward_tails() -> None:
    """A censored row scores the pushforward's mass over its interval.

    The law is ``0.5 + 2 exp(N(a, 1))``, whose distribution function at
    ``v`` is the normal's at ``log((v - 0.5) / 2)``; both runtimes give
    the left, exact, right and interval rows from it.
    """
    data = {
        "y": (0.9, 1.4, 2.6, 1.0),
        "c": (-1, 0, 1, 2),
        "u": (0.0, 0.0, 0.0, 3.1),
    }
    a = 0.2

    def chart(value: float) -> float:
        return math.log((value - 0.5) / 2.0)

    def cdf(value: float) -> float:
        return 0.5 * math.erfc(-(chart(value) - a) / math.sqrt(2.0))

    expected = (
        float(_normal(a, 0.0, 2.0))
        + math.log(cdf(0.9))
        + float(_normal(chart(1.4), a, 1.0))
        - math.log(1.4 - 0.5)
        + math.log(1.0 - cdf(2.6))
        + math.log(cdf(3.1) - cdf(1.0))
    )
    lowered = lower_flat_to_qiec(
        interpret_source(CENSORED), module_name="c", file_path="c.qvr"
    )
    reference = run_program(lowered, "p", data=data, sites={"a": a})
    assert float(reference.log_joint) == pytest.approx(expected, rel=1e-9)
    compiled = (
        Model(CENSORED, entry="p")
        .bind(data)
        .trace({"a": torch.tensor(a, dtype=torch.float64)})
    )
    assert compiled.log_joint is not None
    assert float(compiled.log_joint.sum()) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("exact", [True, False])
def test_below_the_image_exact_rows_are_impossible_and_right_tails_are_certain(
    exact: bool,
) -> None:
    """The final affine map shifts the lower endpoint of exp to 0.5."""
    data = {
        "y": (0.1, 0.2, 0.3, 0.4),
        "c": (1, 0, 1, 0) if exact else (1, 1, 1, 1),
        "u": (0.1, 0.2, 0.3, 0.4),
    }
    a = torch.tensor(1.8834308093613288, dtype=torch.float64, requires_grad=True)
    lowered = lower_flat_to_qiec(
        interpret_source(CENSORED), module_name="c", file_path="c.qvr"
    )
    reference = run_program(lowered, "p", data=data, sites={"a": a.item()})
    expected = -math.inf if exact else float(_normal(a.item(), 0.0, 2.0))
    assert float(reference.log_joint) == pytest.approx(expected)
    trace = Model(CENSORED, entry="p").bind(data).trace({"a": a})
    assert trace.log_joint is not None
    score = trace.log_joint.sum()
    assert score.item() == pytest.approx(expected)
    (gradient,) = torch.autograd.grad(score, a)
    torch.testing.assert_close(gradient, -a / 4)


PURE = """define pushed_density(t : Real, y : Real) : LogWeight !{} =
    return log_prob(Transformed(base=Normal(loc=0.0, scale=1.0), transforms=[Exp, Affine(loc=t, scale=2.0)]), y)
export pushed_density
"""


def test_a_pure_definition_scores_a_pushforward() -> None:
    """A ``define`` body builds the same pushforward a program draws from."""
    lowered = lower_flat_to_qiec(
        interpret_source(PURE), module_name="pure", file_path="pure.qvr"
    )
    validate_module(lowered)
    for t, y in ((0.3, 1.9), (-0.4, 0.2)):
        value = float(run_named(lowered, "pushed_density", (t, y)).value)  # type: ignore[arg-type]
        expected = float(_lognormal(np.array([(y - t) / 2.0]), 0.0, 1.0)[0])
        assert value == pytest.approx(expected - math.log(2.0), rel=1e-12)


SIMPLEX = """object K : FinSet 3
object One : FinSet 1
object Values : Real 1

program draw() : One -> Values
    let w <- sample Transformed(base=MultivariateNormal(loc=[0.3, -0.4], scale_tril=[[1.0, 0.0], [0.5, 0.8]]), transforms=StickBreaking)
    return w
program score(y : Real[Fin K]) : One -> Values
    observe y <- Transformed(base=MultivariateNormal(loc=[0.3, -0.4], scale_tril=[[1.0, 0.0], [0.5, 0.8]]), transforms=StickBreaking)
    return y
export draw
export score
"""


def test_a_bijection_that_changes_the_event_shape_compiles_at_its_image() -> None:
    """A law on R^2 pushed onto the 3-simplex draws and scores 3-vectors.

    The base keeps its own event shape (2,) while the draw lives on the
    image (3,): the compiled runtime and the reference runtime both score
    ``base.log_prob(f^-1(y)) - log|det J_f(f^-1(y))|``.
    """
    stick = find_bijector("StickBreaking")
    assert stick is not None
    bijection = stick.factory()
    base = torch.distributions.MultivariateNormal(
        torch.tensor([0.3, -0.4], dtype=torch.float64),
        scale_tril=torch.tensor([[1.0, 0.0], [0.5, 0.8]], dtype=torch.float64),
    )
    x = torch.tensor([0.7, -0.2], dtype=torch.float64)
    y = bijection.forward(x)
    expected = float(base.log_prob(x) - bijection.forward_log_det_jacobian(x))
    draws = (
        Model(SIMPLEX, entry="draw").bind({}).prior_draws(num_samples=64, seed=0)
    ).samples["w"]
    assert draws.shape[-1] == 3
    assert torch.allclose(draws.sum(-1), torch.ones((), dtype=draws.dtype))
    assert bool((draws > 0).all())
    compiled = Model(SIMPLEX, entry="score").bind({"y": y}).trace({})
    assert compiled.log_joint is not None
    assert float(compiled.log_joint.sum()) == pytest.approx(expected, rel=1e-9)
    lowered = lower_flat_to_qiec(
        interpret_source(SIMPLEX), module_name="s", file_path="s.qvr"
    )
    reference = run_program(lowered, "score", data={"y": y}, sites={})
    assert float(reference.log_joint) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize(
    "point", [(0.375, 0.625, 0.25), (0.1, 0.2, 0.3), (0.0, 0.5, 0.5)]
)
def test_stick_breaking_has_no_density_off_the_open_simplex(point) -> None:
    """An impossible observation must not add an infinite Jacobian to -inf."""
    y = torch.tensor(point, dtype=torch.float64, requires_grad=True)
    compiled = Model(SIMPLEX, entry="score").bind({"y": y}).trace({})
    assert compiled.log_joint is not None
    assert compiled.log_joint.item() == -math.inf
    (grad,) = torch.autograd.grad(compiled.log_joint.sum(), y)
    assert torch.equal(grad, torch.zeros_like(y))
    lowered = lower_flat_to_qiec(
        interpret_source(SIMPLEX), module_name="s", file_path="s.qvr"
    )
    reference = run_program(lowered, "score", data={"y": y.detach()}, sites={})
    assert float(reference.log_joint) == -math.inf
