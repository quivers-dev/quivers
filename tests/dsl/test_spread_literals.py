"""A number written for a tensor parameter fills it at every entry.

A family parameter of positive rank whose constraint holds entrywise
(``real``, ``positive``, ...) takes a single number as the constant
tensor of that number, at the extents the family's shape signature ties
to the other arguments or the step's axes. A parameter whose constraint
holds only of the tensor as a whole (a simplex, a Cholesky factor) and a
parameter whose extents nothing fixes refuse the number at check time.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from scipy import special

from quivers.dsl import lower_flat_to_qiec, parse
from quivers.dsl.modules import interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.modeling import Model
from quivers.qiec import QiecModule, validate_module
from quivers.qiec.program_runtime import run_program
from quivers.transpile import UnsupportedConstruct, available_targets, transpile

SOURCE = """object Row : FinSet 2
object Coordinate : FinSet 3

object Values : Real 1

program mvn(L : Real[Fin Coordinate, Fin Coordinate], y : Real[Fin Row, Fin Coordinate]) : Row -> Values
    observe y : Row <- MultivariateNormal(loc=0.5, scale_tril=L) [over=Coordinate]
    return y

program student(L : Real[Fin Coordinate, Fin Coordinate], y : Real[Fin Row, Fin Coordinate]) : Row -> Values
    observe y : Row <- MultivariateStudentT(df=4.0, loc=-0.25, scale_tril=L) [over=Coordinate]
    return y

program lowrank(F : Real[Fin Coordinate, Fin Coordinate], y : Real[Fin Row, Fin Coordinate]) : Row -> Values
    observe y : Row <- LowRankMVN(loc=0.0, cov_factor=F, cov_diag=2.0) [over=Coordinate]
    return y

export mvn
export student
export lowrank
"""

L = np.array([[1.0, 0.0, 0.0], [0.3, 1.2, 0.0], [-0.2, 0.1, 0.8]], dtype=np.float64)
COVARIANCE = np.asarray(L @ L.T, dtype=np.float64)
Y = np.array([[0.1, 0.7, -0.3], [1.0, 0.2, 0.5]])


def _mahalanobis(mean: float, covariance: np.ndarray) -> np.ndarray:
    """Each row of ``Y``'s squared Mahalanobis distance from a constant mean."""
    centered = Y - mean
    return np.einsum("ri,ij,rj->r", centered, np.linalg.inv(covariance), centered)


def _normal(mean: float, covariance: np.ndarray) -> float:
    """The summed Gaussian log density of the rows of ``Y``, by NumPy."""
    _, logdet = np.linalg.slogdet(covariance)
    quadratic = _mahalanobis(mean, covariance)
    return float(np.sum(-0.5 * (3 * math.log(2 * math.pi) + logdet + quadratic)))


def _student(mean: float, shape: np.ndarray, df: float) -> float:
    """The summed multivariate Student t log density of the rows of ``Y``."""
    _, logdet = np.linalg.slogdet(shape)
    quadratic = _mahalanobis(mean, shape)
    constant = (
        special.gammaln((df + 3) / 2)
        - special.gammaln(df / 2)
        - 1.5 * math.log(df * math.pi)
        - 0.5 * logdet
    )
    return float(np.sum(constant - (df + 3) / 2 * np.log1p(quadratic / df)))


def _expected(program: str) -> float:
    if program == "mvn":
        return _normal(0.5, COVARIANCE)
    if program == "student":
        return _student(-0.25, COVARIANCE, 4.0)
    assert program == "lowrank"
    return _normal(0.0, COVARIANCE + 2.0 * np.eye(3))


def _matrix_name(program: str) -> str:
    return "F" if program == "lowrank" else "L"


@pytest.fixture(scope="module")
def module() -> QiecModule:
    checked = lower_flat_to_qiec(
        interpret_source(SOURCE), module_name="spread", file_path="spread.qvr"
    )
    validate_module(checked)
    return checked


PROGRAMS = ("mvn", "student", "lowrank")


@pytest.mark.parametrize("program", PROGRAMS)
def test_reference_machine_spreads_the_number(module: QiecModule, program: str) -> None:
    """The reference machine scores the constant tensor, as the NumPy closed form does."""
    data = {
        _matrix_name(program): tuple(map(tuple, L)),
        "y": tuple(map(tuple, Y)),
    }
    run = run_program(module, program, data=data, sites={})
    assert float(run.log_joint) == pytest.approx(_expected(program), rel=1e-12)


@pytest.mark.parametrize("program", PROGRAMS)
def test_compiled_runtime_spreads_the_number(program: str) -> None:
    """The compiled runtime builds the constant tensor at the extents
    the other arguments carry, and scores as the NumPy closed form does."""
    data = {
        _matrix_name(program): torch.tensor(L, dtype=torch.float64),
        "y": torch.tensor(Y, dtype=torch.float64),
    }
    log_joint = Model(SOURCE, entry=program).bind(data).trace({}).log_joint
    assert log_joint is not None
    assert float(log_joint.sum()) == pytest.approx(_expected(program), rel=1e-9)


def test_the_spread_number_is_the_one_written(module: QiecModule) -> None:
    """A mutated literal moves the score: the spread carries the number
    written, not a default."""
    mutated = SOURCE.replace("loc=0.5,", "loc=0.0,")
    checked = lower_flat_to_qiec(
        interpret_source(mutated), module_name="mutated", file_path="mutated.qvr"
    )
    data = {"L": tuple(map(tuple, L)), "y": tuple(map(tuple, Y))}
    original = float(run_program(module, "mvn", data=data, sites={}).log_joint)
    moved = float(run_program(checked, "mvn", data=data, sites={}).log_joint)
    assert original == pytest.approx(_expected("mvn"), rel=1e-12)
    assert abs(moved - original) > 1e-3


@pytest.mark.parametrize(
    ("draw", "message"),
    [
        (
            "Multinomial(total_count=5, probs=0.3)",
            "holds of the tensor as a whole",
        ),
    ],
)
def test_unsound_spreads_are_refused_at_check_time(draw: str, message: str) -> None:
    """A number cannot fill a simplex, nor a tensor of unfixed extents."""
    source = f"""object Row : FinSet 2
object Component : FinSet 3

program bad(w : Real[Fin Component], y : Real[Fin Row]) : Row -> Row
    observe y : Row <- {draw}
    return y

export bad
"""
    with pytest.raises(QiecDiagnosticError) as raised:
        lower_flat_to_qiec(
            interpret_source(source), module_name="bad", file_path="bad.qvr"
        )
    assert raised.value.code == "qiec-program"
    assert message in raised.value.message


MIXTURE = """object Row : FinSet 2
object Component : FinSet 3

object Values : Real 1

program mix(w : Real[Fin Component], m : Real[Fin Component], y : Real[Fin Row]) : Row -> Values
    observe y : Row <- MixtureNormal(weights=w, loc=m, scale=0.5)
    return y

program centred(w : Real[Fin Component], y : Real[Fin Row]) : Row -> Values
    observe y : Row <- MixtureNormal(weights=w, loc=0.0, scale=[0.5, 1.0, 2.0])
    return y

export mix
export centred
"""

WEIGHTS = np.array([0.2, 0.5, 0.3])
MEANS = np.array([-1.0, 0.0, 2.0])
RESPONSES = np.array([0.4, -1.3])


def _mixture(means: np.ndarray, scales: np.ndarray) -> float:
    """The summed normal-mixture log density of ``RESPONSES``, by NumPy."""
    z = (RESPONSES[:, None] - means[None, :]) / scales[None, :]
    log_components = -0.5 * z**2 - np.log(scales) - 0.5 * math.log(2 * math.pi)
    return float(
        np.sum(np.log(np.sum(WEIGHTS[None, :] * np.exp(log_components), axis=1)))
    )


MIXTURES = {
    "mix": (
        {"w": tuple(WEIGHTS), "m": tuple(MEANS), "y": tuple(RESPONSES)},
        _mixture(MEANS, np.full(3, 0.5)),
    ),
    "centred": (
        {"w": tuple(WEIGHTS), "y": tuple(RESPONSES)},
        _mixture(np.zeros(3), np.array([0.5, 1.0, 2.0])),
    ),
}


@pytest.mark.parametrize("program", sorted(MIXTURES))
def test_mixture_components_share_one_index(program: str) -> None:
    """A number for one component parameter spreads over the components
    the weights fix, on both machines, as the NumPy closed form scores."""
    data, expected = MIXTURES[program]
    checked = lower_flat_to_qiec(
        interpret_source(MIXTURE), module_name="mixture", file_path="mixture.qvr"
    )
    reference = run_program(checked, program, data=data, sites={})
    assert float(reference.log_joint) == pytest.approx(expected, rel=1e-12)
    compiled = (
        Model(MIXTURE, entry=program)
        .bind(
            {
                name: torch.tensor(value, dtype=torch.float64)
                for name, value in data.items()
            }
        )
        .trace({})
        .log_joint
    )
    assert compiled is not None
    assert float(compiled.sum()) == pytest.approx(expected, rel=1e-9)


def test_mixture_components_of_different_counts_are_refused() -> None:
    """Weights over three components and locations over two are one
    component index with two extents, which the checker refuses."""
    source = MIXTURE.replace(
        "loc=0.0, scale=[0.5, 1.0, 2.0]", "loc=[0.0, 1.0], scale=0.5"
    )
    with pytest.raises(QiecDiagnosticError) as raised:
        lower_flat_to_qiec(
            interpret_source(source), module_name="bad", file_path="bad.qvr"
        )
    assert raised.value.code == "qiec-program"
    assert "incompatible or underdetermined parameter/event extents" in (
        raised.value.message
    )


TARGET_SOURCE = """object Row : FinSet 2
object Coordinate : FinSet 3
object Values : Real 1

program mvn(L : Real[Fin Coordinate, Fin Coordinate], y : Real[Fin Row, Fin Coordinate]) : Row -> Values
    observe y : Row <- MultivariateNormal(loc=LOC, scale_tril=L) [over=Coordinate]
    return y
export mvn
"""


@pytest.mark.parametrize("target", available_targets())
def test_targets_render_the_spread_as_the_written_tensor(target: str) -> None:
    """A target renders the spread number where it renders the tensor
    written out, and refuses it for the same reasons otherwise."""
    written = TARGET_SOURCE.replace("LOC", "[0.5, 0.5, 0.5]")
    spread = TARGET_SOURCE.replace("LOC", "0.5")
    try:
        transpile(parse(written), target=target)
    except UnsupportedConstruct as refused:
        with pytest.raises(UnsupportedConstruct) as raised:
            transpile(parse(spread), target=target)
        assert raised.value.kinds == refused.kinds
        return
    rendered = transpile(parse(spread), target=target)
    if target == "stan":
        text = rendered.decode() if isinstance(rendered, bytes) else str(rendered)
        assert "rep_vector(0.5,3)" in text
