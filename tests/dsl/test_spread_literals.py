"""A number written for a tensor parameter fills it at every entry.

A family parameter of positive rank whose constraint holds entrywise
(``real``, ``positive``, ...) takes a single number as the constant
tensor of that number, at the extents the family's shape signature ties
to the other arguments or the step's axes. A parameter whose constraint
holds only of the tensor as a whole (a simplex, a Cholesky factor) and a
parameter whose extents nothing fixes refuse the number at check time.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy import stats

from quivers.dsl import lower_flat_to_qiec, parse
from quivers.dsl.modules import interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.modeling import Model
from quivers.qiec import QiecModule, validate_module
from quivers.qiec.program_runtime import run_program
from quivers.transpile import UnsupportedConstruct, available_targets, transpile

SOURCE = """object Row : FinSet 2
object Coordinate : FinSet 3

program mvn(L : Real[Fin Coordinate, Fin Coordinate], y : Real[Fin Row, Fin Coordinate]) : Row -> Row
    observe y : Row <- MultivariateNormal(loc=0.5, scale_tril=L) [over=Coordinate]
    return y

program student(L : Real[Fin Coordinate, Fin Coordinate], y : Real[Fin Row, Fin Coordinate]) : Row -> Row
    observe y : Row <- MultivariateStudentT(df=4.0, loc=-0.25, scale_tril=L) [over=Coordinate]
    return y

program lowrank(F : Real[Fin Coordinate, Fin Coordinate], y : Real[Fin Row, Fin Coordinate]) : Row -> Row
    observe y : Row <- LowRankMVN(loc=0.0, cov_factor=F, cov_diag=2.0) [over=Coordinate]
    return y

export mvn
export student
export lowrank
"""

L = np.array([[1.0, 0.0, 0.0], [0.3, 1.2, 0.0], [-0.2, 0.1, 0.8]])
Y = np.array([[0.1, 0.7, -0.3], [1.0, 0.2, 0.5]])


def _expected(program: str) -> float:
    if program == "mvn":
        return float(
            stats.multivariate_normal(np.full(3, 0.5), L @ L.T).logpdf(Y).sum()
        )
    if program == "student":
        law = stats.multivariate_t(np.full(3, -0.25), L @ L.T, df=4.0)
        return float(law.logpdf(Y).sum())
    assert program == "lowrank"
    covariance = L @ L.T + 2.0 * np.eye(3)
    return float(stats.multivariate_normal(np.zeros(3), covariance).logpdf(Y).sum())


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
    """The reference machine scores the constant tensor, as SciPy does."""
    data = {
        _matrix_name(program): tuple(map(tuple, L)),
        "y": tuple(map(tuple, Y)),
    }
    run = run_program(module, program, data=data, sites={})
    assert float(run.log_joint) == pytest.approx(_expected(program), rel=1e-12)


@pytest.mark.parametrize("program", PROGRAMS)
def test_compiled_runtime_spreads_the_number(program: str) -> None:
    """The compiled runtime builds the constant tensor at the extents
    the other arguments carry, and scores as SciPy does."""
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
        (
            "MixtureNormal(weights=w, loc=0.0, scale=1.0)",
            "whose extents neither another argument nor the step's axes fix",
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


TARGET_SOURCE = """object Row : FinSet 2
object Coordinate : FinSet 3
program mvn(L : Real[Fin Coordinate, Fin Coordinate], y : Real[Fin Row, Fin Coordinate]) : Row -> Row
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
