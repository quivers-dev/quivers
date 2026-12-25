"""Programs over a binder-sized state, and the chains that scan them.

A program's static binder sizes the comprehensions its lets build, as it
sizes its objects. A marginalized chain's cell over `Real n` reads and
returns one object, wherever each `Real n` is written, and its Kalman filter
runs at whatever dimension the scanning program is run at. The transition's
location may tabulate the previous state position by position, as the
companion form of an autoregression does. When such a chain cannot be
elaborated, a define that calls the program reports the program's own
reason, not that the program is an unknown computation.

The oracle is a Kalman filter written here with ``torch.distributions``, in
float64, compared at ``abs=1e-10`` on both runtimes and paired with a wrong
model the same tolerance rejects.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.distributions as D

from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads
from quivers.dsl.compiler._prelude import CompileError
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.modeling import Model
from quivers.testing.runner import run_module

_F64 = torch.float64
_TOLERANCE = 1e-10

_TABULATED = """\
object Trial : FinSet 1

program law[n : Nat](scale : Real) : Trial -> Real n
    let mean = for i : Fin n. 0.0
    let x : Real n <- sample Normal(loc=mean, scale=scale)
    return x

define run() : Real[Fin 2] !{random} =
    law[2](1.0)
"""

_CHAIN = """\
import std.weights as weights

instance score : Score

object Entry : Real 1

program cell[n : Nat](entry, previous) : Entry * Real n -> Real n
    let spread = for i : Fin n, j : Fin n. select(i == j, 0.8, 0.3 * int(int(j) < int(i)))
    let location = LOCATION
    marginalize state : Real n <- MultivariateNormal(loc=location, scale_tril=spread)
        let level = state[0]
        observe residual <- Normal(loc=level, scale=0.7)
    return state

define chain = scan(cell, init=start)

program law[n : Nat](start : Real[Fin n]) : Entry -> Real n
    let path <- apply chain [start]
    return start

define weighed(entries : Real[Fin 3, Fin 1], residual : Real[Fin 3]) : Real[Fin 2] * LogWeight !{} =
    handle score with weights.weigh in
        law[2, 3](entries, [0.0, 0.0], residual)
"""


def _refusal(source: str) -> str:
    """The message a source that fails to compile reports.

    Parameters
    ----------
    source : str
        The source.

    Returns
    -------
    str
        The message.
    """
    with pytest.raises((CompileError, QiecDiagnosticError)) as refused:
        loads(source)
    return str(refused.value)


def test_a_let_comprehension_is_sized_by_the_program_binder() -> None:
    assert loads(_TABULATED).qiec is not None


IDENTITY = "previous"
SHIFT = "for i : Fin n. previous[max(int(i) - 1, 0)]"
COMPANION = (
    "for i : Fin n. select(int(i) == 0, "
    "entry[0] + sum(for j : Fin n. previous[j] / (int(j) + 2.0)), "
    "previous[max(int(i) - 1, 0)])"
)

ENTRIES = torch.tensor([[0.5], [-0.3], [0.8], [0.1]], dtype=_F64)
RESIDUALS = torch.tensor([0.4, 1.1, -0.2, 0.7], dtype=_F64)


def _start(width: int) -> torch.Tensor:
    return torch.tensor([0.4, -0.6, 0.9][:width], dtype=_F64)


def _matrix(location: str, width: int) -> torch.Tensor:
    """The transition's matrix, written out for each location."""
    if location == IDENTITY:
        return torch.eye(width, dtype=_F64)
    matrix = torch.zeros(width, width, dtype=_F64)
    for row in range(width):
        matrix[row, max(row - 1, 0)] = 1.0
    if location == COMPANION:
        matrix[0] = torch.tensor([1.0 / (j + 2.0) for j in range(width)], dtype=_F64)
    return matrix


def _kalman(location: str, width: int, *, transpose: bool = False) -> float:
    """The log evidence of the residuals, by an explicit-gain filter."""
    matrix = _matrix(location, width)
    if transpose:
        matrix = matrix.T
    factor = torch.zeros(width, width, dtype=_F64)
    for row in range(width):
        for column in range(row + 1):
            factor[row, column] = 0.8 if row == column else 0.3
    mean = _start(width)
    covariance = torch.zeros(width, width, dtype=_F64)
    total = 0.0
    for entry, residual in zip(ENTRIES, RESIDUALS, strict=True):
        mean = matrix @ mean
        if location == COMPANION:
            mean = mean + entry[0] * torch.eye(width, dtype=_F64)[0]
        covariance = matrix @ covariance @ matrix.T + factor @ factor.T
        spread = covariance[0, 0] + 0.49
        total += float(D.Normal(mean[0], spread.sqrt()).log_prob(residual))
        gain = covariance[:, 0] / spread
        mean = mean + gain * (residual - mean[0])
        covariance = covariance - spread * torch.outer(gain, gain)
    return total


def _host(value: torch.Tensor) -> float | tuple:
    return float(value) if value.dim() == 0 else tuple(_host(row) for row in value)


def _reference(source: str, width: int) -> float:
    run = loads(source).run(
        "law",
        data={
            "entry": _host(ENTRIES),
            "start": _host(_start(width)),
            "residual": _host(RESIDUALS),
        },
        seed=0,
    )
    assert run.log_joint is not None
    return float(run.log_joint)


def _compiled(source: str, width: int) -> float:
    source = source[: source.index("define weighed")]
    data = {"start": _start(width), "residual": RESIDUALS}
    program = Model(source, entry="law").bind(data, input=ENTRIES[None]).program
    assert type(program) is MonadicProgram
    return float(program.log_joint(ENTRIES[None], data)[0])


@pytest.mark.parametrize("location", [IDENTITY, SHIFT, COMPANION])
@pytest.mark.parametrize("width", [1, 2, 3])
def test_one_chain_is_the_kalman_filter_at_every_dimension(
    location: str, width: int
) -> None:
    source = _CHAIN.replace("LOCATION", location)
    expected = _kalman(location, width)
    wrong = _kalman(location, width, transpose=True)
    for value in (_reference(source, width), _compiled(source, width)):
        assert value == pytest.approx(expected, abs=_TOLERANCE)
        if location != IDENTITY and width > 1:
            assert value != pytest.approx(wrong, abs=_TOLERANCE)


@pytest.mark.parametrize("location", [SHIFT, COMPANION])
@pytest.mark.parametrize("width", [1, 2, 3])
def test_a_state_of_literal_width_takes_the_same_locations(
    location: str, width: int
) -> None:
    source = (
        _CHAIN.replace("LOCATION", location)
        .replace("[n : Nat]", "")
        .replace("Real n", "Levels")
        .replace("Fin n", f"Fin {width}")
        .replace("law[2, 3]", "law[3]")
        .replace(
            "object Entry : Real 1\n",
            f"object Entry : Real 1\nobject Levels : Real {width}\n",
        )
    )
    source = source[: source.index("define weighed")] + "export law\n"
    program = loads(source).morphism
    assert type(program) is MonadicProgram
    compiled = program.log_joint(
        ENTRIES[None], {"start": _start(width), "residual": RESIDUALS[None]}
    )
    expected = _kalman(location, width)
    assert float(compiled[0]) == pytest.approx(expected, abs=_TOLERANCE)
    assert _reference(source, width) == pytest.approx(expected, abs=_TOLERANCE)


def test_a_define_runs_the_chain_at_the_statics_it_gives(tmp_path: Path) -> None:
    source = _CHAIN.replace("LOCATION", COMPANION)
    levels = "[[0.5], [-0.3], [0.8], [0.1]], [0.4, 1.1, -0.2, 0.7]"
    evidence = (
        "\ndefine run{n}() : Real[Fin {n}] * LogWeight !{{}} =\n"
        "    handle score with weights.weigh in\n"
        "        law[{n}, 4](ENTRIES, {start}, RESIDUALS)\n"
        "\ndefine evidence{n}() : Real !{{}} =\n"
        "    let run <- run{n}()\n"
        "    return weight_value(run[1])\n"
    )
    entries, residuals = levels[: levels.index("]], ") + 2], levels.split("]], ")[1]
    tests = ""
    for width in (1, 2, 3):
        source += (
            evidence.format(n=width, start=[float(x) for x in _start(width)])
            .replace("ENTRIES", entries)
            .replace("RESIDUALS", residuals)
        )
        tests += (
            f'\ntest "at {width}" [numbers=float64] =\n'
            f"    expect evidence{width}() == {_kalman(COMPANION, width)!r} "
            f"within 1e-10\n"
        )
    path = tmp_path / "sized.qvr"
    path.write_text(source + tests, encoding="utf-8")
    report = run_module(path)
    assert report.error == ""
    assert [result.status for result in report.results] == ["passed"] * 3


@pytest.mark.parametrize(
    ("location", "obstacle"),
    [
        ("for i : Fin n. previous[int(previous[0])]", "an index that reads the state"),
        (
            "for i : Fin n. select(previous[0] > 0.0, previous[i], 0.0)",
            "`select` on a condition that reads the state",
        ),
        (
            "for i : Fin n. previous[i] * previous[0]",
            "a product of two terms that read the state",
        ),
    ],
)
def test_a_location_that_is_not_affine_names_its_obstacle(
    location: str, obstacle: str
) -> None:
    message = _refusal(_CHAIN.replace("LOCATION", location))
    assert "scan:marginal:affine:cell" in message
    assert obstacle in message
    assert "let_expr" not in message


def test_a_call_of_a_program_the_chain_refuses_reports_the_program_gap() -> None:
    message = _refusal(_CHAIN.replace("LOCATION", "exp(previous)"))
    assert "unknown computation" not in message
    assert "affine in the previous state" in message
