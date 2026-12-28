"""Bijections a module declares, pushed through on both runtimes and checked.

A ``bijector`` declaration gives ``forward``, ``inverse`` and
``log_abs_det_jacobian`` as computations. A pushforward through one scores
by the change of variables on the reference machine and on the compiled
runtime, and ``check_declared_bijector`` tests the members against one
another: each mutation below fails exactly the check that reads it.
"""

from __future__ import annotations

import math

import pytest
import torch

from quivers.continuous.declared_checks import (
    JACOBIAN_POINTS,
    JACOBIAN_TOLERANCE,
    ROUND_TRIP_TOLERANCE,
    DeclarationCheckError,
    check_declared_bijector,
)
from quivers.dsl import loads, lower_flat_to_qiec
from quivers.dsl.modules import interpret_source
from quivers.modeling import Model
from quivers.qiec import KernelError, QiecModule
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec.program_runtime import run_program

DTYPE = torch.float64

BIJECTORS = """bijector Shift(loc : Real) : Real -> Real
    define forward(x : Real) : Real !{} =
        return x + loc
    define inverse(y : Real) : Real !{} =
        return y - loc
    define log_abs_det_jacobian(x : Real) : Real !{} =
        return 0.0

bijector Cube(scale : Real) [scale=positive] : Real -> Real
    define forward(x : Real) : Real !{} =
        return scale * x * x * x
    define inverse(y : Real) : Real !{} =
        return sign(y) * pow(abs(y) / scale, 1.0 / 3.0)
    define log_abs_det_jacobian(x : Real) : Real !{} =
        return log(3.0 * scale * x * x)

bijector Grow(rate : Real) [rate=positive, codomain=positive] : Real -> Real
    define forward(x : Real) : Real !{} =
        return exp(rate * x)
    define inverse(y : Real) : Real !{} =
        return log(y) / rate
    define log_abs_det_jacobian(x : Real) : Real !{} =
        return log(rate) + rate * x

bijector Shear(scale : Real, slope : Real) [scale=positive] : Real[Fin 2] -> Real[Fin 2]
    define forward(x : Real[Fin 2]) : Real[Fin 2] !{} =
        return [scale * x[0], x[1] + slope * x[0]]
    define inverse(y : Real[Fin 2]) : Real[Fin 2] !{} =
        return [y[0] / scale, y[1] - slope * y[0] / scale]
    define log_abs_det_jacobian(x : Real[Fin 2]) : Real !{} =
        return log(scale)
"""

PROGRAMS = """
object Row : FinSet 3
object One : FinSet 1

family Measurement : Type = Real

program fit(y : Real[Fin Row]) : Row -> Measurement
    let mu <- sample Normal(loc=0.0, scale=1.0)
    observe y : Row <- Transformed(base=Normal(loc=mu, scale=1.0), transforms=[Shift(loc=1.5), Cube(scale=2.0)])
    return mu

program sheared(y : Real[Fin 2]) : One -> Measurement
    observe y <- Transformed(base=MultivariateNormal(loc=[0.3, -0.4], scale_tril=[[1.0, 0.0], [0.5, 0.8]]), transforms=Shear(scale=2.0, slope=0.5))
    return y

program draw() : One -> Measurement
    let z <- sample Transformed(base=Normal(loc=0.2, scale=0.5), transforms=Grow(rate=0.5))
    return z

export fit
export sheared
export draw
"""

SOURCE = BIJECTORS + PROGRAMS
Y = (0.5, 3.0, 20.0)
MU = 0.3


def _module(source: str) -> QiecModule:
    """Lower and check a module."""
    return lower_flat_to_qiec(
        interpret_source(source), module_name="bijections", file_path="b.qvr"
    )


def _normal(x: float, loc: float, scale: float) -> float:
    """The normal log density, written out."""
    return (
        -0.5 * ((x - loc) / scale) ** 2 - math.log(scale) - 0.5 * math.log(2 * math.pi)
    )


def _fit_expected(mu: float) -> float:
    """The prior on ``mu`` plus each row through ``Cube(2) . Shift(1.5)``."""
    total = _normal(mu, 0.0, 1.0)
    for y in Y:
        z = math.copysign((abs(y) / 2.0) ** (1.0 / 3.0), y)
        total += _normal(z - 1.5, mu, 1.0) - math.log(3.0 * 2.0 * z * z)
    return total


def _fit_gradient(mu: float) -> float:
    """The derivative of `_fit_expected` in ``mu``."""
    return -mu + sum(
        math.copysign((abs(y) / 2.0) ** (1.0 / 3.0), y) - 1.5 - mu for y in Y
    )


def _sheared_expected(y: tuple[float, float]) -> float:
    """The base density at the sheared preimage, less ``log 2``."""
    base = torch.distributions.MultivariateNormal(
        torch.tensor([0.3, -0.4], dtype=DTYPE),
        scale_tril=torch.tensor([[1.0, 0.0], [0.5, 0.8]], dtype=DTYPE),
    )
    x = torch.tensor([y[0] / 2.0, y[1] - 0.5 * y[0] / 2.0], dtype=DTYPE)
    return float(base.log_prob(x)) - math.log(2.0)


def test_the_reference_machine_pushes_through_a_declared_chain() -> None:
    """A chain of two declared bijectors scores by the change of variables."""
    run = run_program(_module(SOURCE), "fit", data={"y": Y}, sites={"mu": MU})
    assert float(run.log_joint) == pytest.approx(_fit_expected(MU), rel=1e-12)


def test_the_compiled_runtime_pushes_through_a_declared_chain() -> None:
    """The compiled score matches, and so does its gradient in ``mu``."""
    mu = torch.tensor(MU, dtype=DTYPE, requires_grad=True)
    trace = Model(SOURCE, entry="fit").bind({"y": Y}).trace({"mu": mu})
    assert trace.log_joint is not None
    joint = trace.log_joint.sum()
    (gradient,) = torch.autograd.grad(joint, mu)
    assert float(joint.detach()) == pytest.approx(_fit_expected(MU), rel=1e-6)
    assert float(gradient) == pytest.approx(_fit_gradient(MU), rel=1e-6)


def test_a_declared_bijector_of_vectors_pushes_on_both_runtimes() -> None:
    """A bijector of 2-vectors moves a bivariate normal on both runtimes."""
    y = (0.8, -0.1)
    expected = _sheared_expected(y)
    reference = run_program(_module(SOURCE), "sheared", data={"y": y}, sites={})
    assert float(reference.log_joint) == pytest.approx(expected, rel=1e-12)
    compiled = Model(SOURCE, entry="sheared").bind({"y": y}).trace({})
    assert compiled.log_joint is not None
    assert float(compiled.log_joint.sum()) == pytest.approx(expected, rel=1e-6)


def test_the_compiled_runtime_draws_through_a_declared_bijector() -> None:
    """Draws through ``Grow`` are positive, and their logs are the base's draws.

    ``log(z) / 0.5`` follows ``Normal(0.2, 0.5)``; with 4000 draws its mean
    lies within five standard errors of 0.2.
    """
    draws = (
        Model(SOURCE, entry="draw").bind({}).prior_draws(num_samples=4000, seed=0)
    ).samples["z"]
    assert bool((draws > 0).all())
    base = torch.log(draws.double()) / 0.5
    assert abs(float(base.mean()) - 0.2) < 5 * 0.5 / math.sqrt(4000)


def test_the_generated_checks_pass_for_consistent_bijectors() -> None:
    """Every declared bijector passes its four checks, at pinned thresholds."""
    assert (ROUND_TRIP_TOLERANCE, JACOBIAN_TOLERANCE, JACOBIAN_POINTS) == (
        1e-9,
        1e-8,
        32,
    )
    module = _module(SOURCE)
    for name, arguments, shape in (
        ("Shift", {"loc": 1.5}, ()),
        ("Cube", {"scale": 2.0}, ()),
        ("Grow", {"rate": 0.5}, ()),
        ("Shear", {"scale": 2.0, "slope": 0.5}, (2,)),
    ):
        report = check_declared_bijector(module, name, arguments, domain_shape=shape)
        assert {check.name for check in report.checks} == {
            "round_trip",
            "inverse_round_trip",
            "codomain",
            "log_abs_det_jacobian",
        }
        report.raise_for_failures()


@pytest.mark.parametrize(
    "old,new,arguments,failing",
    [
        # An inverse off by a constant breaks both round trips and nothing else.
        (
            "return y - loc",
            "return y - loc + 0.001",
            {"loc": 1.5},
            {"round_trip", "inverse_round_trip"},
        ),
        # A Jacobian missing its constant breaks only the Jacobian check.
        (
            "return log(3.0 * scale * x * x)",
            "return log(scale * x * x)",
            {"scale": 2.0},
            {"log_abs_det_jacobian"},
        ),
        # A map leaving its declared codomain breaks the codomain check and,
        # being no longer the inverse's inverse, both round trips; the
        # Jacobian, unchanged by a shift, still holds.
        (
            "return exp(rate * x)\n",
            "return exp(rate * x) - 1.0\n",
            {"rate": 0.5},
            {"codomain", "round_trip", "inverse_round_trip"},
        ),
        # A shear whose inverse forgets the scale breaks the round trips.
        (
            "y[1] - slope * y[0] / scale",
            "y[1] - slope * y[0]",
            {"scale": 2.0, "slope": 0.5},
            {"round_trip", "inverse_round_trip"},
        ),
    ],
)
def test_a_mutated_member_fails_the_checks_that_read_it(
    old: str, new: str, arguments: dict[str, float], failing: set[str]
) -> None:
    """Each mutation fails exactly the checks it should, and the report raises."""
    assert BIJECTORS.count(old) == 1
    names = {"loc": "Shift", "scale": "Cube", "rate": "Grow"}
    name = "Shear" if "slope" in arguments else names[next(iter(arguments))]
    shape = (2,) if name == "Shear" else ()
    report = check_declared_bijector(
        _module(BIJECTORS.replace(old, new)), name, arguments, domain_shape=shape
    )
    assert {check.name for check in report.checks if not check.passed} == failing
    with pytest.raises(DeclarationCheckError, match=f"bijector '{name}'"):
        report.raise_for_failures()


def test_a_declared_bijector_may_not_take_a_registered_name() -> None:
    """Declaring ``Exp`` would shadow the registered bijector, so it is refused."""
    source = BIJECTORS.replace("bijector Shift(", "bijector Exp(")
    with pytest.raises(QiecDiagnosticError, match="registered bijector"):
        _module(source)


def test_an_unknown_bijector_is_still_refused() -> None:
    """A pushforward through a name nobody declares or registers is refused."""
    source = SOURCE.replace("transforms=Grow(rate=0.5)", "transforms=Grows(rate=0.5)")
    with pytest.raises(QiecDiagnosticError, match="Grows"):
        _module(source)


def test_the_check_refuses_an_undeclared_bijector() -> None:
    """Checking a name the module does not declare raises a KeyError."""
    with pytest.raises(KeyError, match="Exp"):
        check_declared_bijector(_module(BIJECTORS), "Exp", {})


HANDLED = """import std.weights as Weights

object Trial : FinSet 1
object Side : FinSet 2

family Measurement : Type = Real

program coin(bias : Real, y : Fin Side) : Trial -> Side
    let prior = [0.5, 0.5]
    marginalize z : Side <- Categorical(probs=prior)
        let law = [1.0 - bias, bias]
        observe y <- Categorical(probs=law)
    return y

define weighed(bias : Real) : Fin 2 * LogWeight !{} =
    handle score with Weights.weigh[Fin 2] in
        coin(bias, 1)

define mass(bias : Real) : Real !{} =
    let run <- weighed(bias)
    return exp(weight_value(run[1]))

bijector Moved(bias : Real) [bias=unit_interval] : Real -> Real
    define forward(x : Real) : Real !{} =
        let m <- mass(bias)
        return x + m
    define inverse(y : Real) : Real !{} =
        let m <- mass(bias)
        return y - m
    define log_abs_det_jacobian(x : Real) : Real !{} =
        return 0.0

program fit(y : Real) : Trial -> Measurement
    observe y <- Transformed(base=Normal(loc=0.0, scale=1.0), transforms=[Moved(bias=0.25)])
    return y
"""


def test_a_member_may_run_a_handled_program_that_marginalizes() -> None:
    """The handlers a member's own run installs are served on both runtimes."""
    run = run_program(_module(HANDLED), "fit", data={"y": 1.0}, sites={})
    expected = -0.5 * 0.75**2 - 0.5 * math.log(2.0 * math.pi)
    assert float(run.log_joint) == pytest.approx(expected, rel=1e-12)
    trace = Model(HANDLED, entry="fit").bind({"y": 1.0}).trace({})
    assert trace.log_joint is not None
    assert float(trace.log_joint.sum()) == pytest.approx(expected, rel=1e-6)


_COUPLED = """object One : FinSet 1

bijector Offset[n : Nat, m : Nat](a : Real[Fin (n + m)], b : Real[Fin ({second})]) : Real -> Real
    define forward(x : Real) : Real !{{}} =
        return x + sum(for i : Fin n. 1.0) + 10.0 * sum(for j : Fin m. 1.0)
    define inverse(y : Real) : Real !{{}} =
        return y - sum(for i : Fin n. 1.0) - 10.0 * sum(for j : Fin m. 1.0)
    define log_abs_det_jacobian(x : Real) : Real !{{}} =
        return 0.0

family Measurement : Type = Real

program seen(a : Real[Fin 5], b : Real[Fin 8], y : Real) : One -> Measurement
    observe y <- Transformed(base=Normal(loc=0.0, scale=1.0), transforms=Offset(a=a, b=b))
    return y

export seen
"""


def test_sizes_two_parameters_fix_together_are_found() -> None:
    """Lengths 5 and 8 give ``n = 2`` and ``m = 3``, an offset of 32."""
    source = _COUPLED.format(second="n + m + m")
    data = {"a": [0.0] * 5, "b": [0.0] * 8, "y": 33.0}
    run = run_program(_module(source), "seen", data=data, sites={})
    assert float(run.log_joint) == pytest.approx(_normal(1.0, 0.0, 1.0), rel=1e-12)
    tensors = {
        "a": torch.zeros(5, dtype=DTYPE),
        "b": torch.zeros(8, dtype=DTYPE),
        "y": torch.tensor([33.0], dtype=DTYPE),
    }
    compiled = loads(source).morphism.log_joint(torch.zeros(1, 1), tensors)
    assert float(compiled) == pytest.approx(_normal(1.0, 0.0, 1.0), rel=1e-6)


@pytest.mark.parametrize("second", ["n + m", "n + n + m + m"])
def test_sizes_no_use_can_fix_are_refused_at_the_declaration(second: str) -> None:
    """The two lengths are multiples of one sum, which fixes neither size.

    Parameters
    ----------
    second : str
        The second parameter's length.
    """
    declaration = _COUPLED.format(second=second).partition("program seen")[0]
    with pytest.raises(KernelError) as refused:
        _module(declaration)
    assert "bijector 'Offset' binds n, m, which no parameter's" in str(refused.value)


def test_lengths_no_sizes_give_are_refused_by_the_binders_names() -> None:
    """Lengths 5 and 4 ask for a negative ``m``."""
    source = _COUPLED.format(second="n + m + m").replace("Real[Fin 8]", "Real[Fin 4]")
    with pytest.raises(QiecDiagnosticError) as refused:
        _module(source)
    assert "extent 'm' has no nonnegative integer solution" in str(refused.value)
