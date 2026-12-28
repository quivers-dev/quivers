"""Sparse, GMRF and stationary-series kernels in programs, on both machines."""

import numpy as np
import pytest
import torch

from quivers.continuous import sparse as sp
from quivers.continuous.gmrf import GaussianMarkov
from quivers.continuous.stationary import (
    ArmaSeries,
    CovarianceSeries,
    SarSeries,
    arma_autocovariance,
    pacf_to_ar,
)
from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec.kernels import TENSOR_KERNELS

DTYPE = torch.float64
_ROWS = [0, 0, 1, 1, 1, 2, 2, 3, 3]
_COLS = [0, 1, 0, 1, 2, 1, 2, 2, 3]
_VALUES = [2.0, -0.5, -0.5, 2.5, -0.7, -0.7, 1.8, 0.3, 1.1]
_DENSE = torch.zeros(4, 4, dtype=DTYPE)
for r, c, v in zip(_ROWS, _COLS, _VALUES):
    _DENSE[r, c] += v
# Make the matrix symmetric for the positive-definite kernels.
_SYM_ROWS = _ROWS + [3]
_SYM_COLS = _COLS + [2]
_SYM_VALUES = _VALUES + [0.3]
_X = torch.tensor([0.4, -1.0, 0.7, 0.2], dtype=DTYPE)
_Y = torch.tensor([0.5, 1.0, 2.0, -0.3], dtype=DTYPE)
_S = 0.7

_HEADER = """
object Resp : FinSet 4

family Measurement : Type = Real

program model(rows : Int[Fin 9], cols : Int[Fin 9], vals : Real[Fin 9], srows : Int[Fin 10], scols : Int[Fin 10], svals : Real[Fin 10], x : Real[Fin 4], obs : Bool[Fin 4], fst : Bool[Fin 4], ar : Real[Fin 2], ma : Real[Fin 1], cov : Real[Fin 4, Fin 4]) : Resp -> Measurement
    let s <- sample HalfNormal(scale=1.0)
{body}
    observe y : Resp <- Normal(loc=m, scale=s)
    return y

export model
"""


def _data():
    covariance = 0.5 * torch.eye(4, dtype=DTYPE) + 0.2
    return {
        "rows": torch.tensor(_ROWS),
        "cols": torch.tensor(_COLS),
        "vals": torch.tensor(_VALUES, dtype=DTYPE),
        "srows": torch.tensor(_SYM_ROWS),
        "scols": torch.tensor(_SYM_COLS),
        "svals": torch.tensor(_SYM_VALUES, dtype=DTYPE),
        "x": _X,
        "obs": torch.tensor([True, False, True, True]),
        "fst": torch.tensor([True, False, True, False]),
        "ar": torch.tensor([0.5, -0.2], dtype=DTYPE),
        "ma": torch.tensor([0.3], dtype=DTYPE),
        "cov": covariance,
    }


def _log_joints(body, data):
    program = loads(_HEADER.format(body=body))
    run = program.run(
        "model",
        data={name: value.tolist() for name, value in {**data, "y": _Y}.items()},
        sites={"s": _S},
    )
    compiled = program.morphism.log_joint(
        torch.zeros(1, dtype=torch.long),
        {**data, "y": _Y, "s": torch.tensor(_S, dtype=DTYPE)},
    )
    return float(run.log_joint), float(compiled.squeeze())


_GIVEN_MEAN = """
object Resp : FinSet 4

object Values : Real 1

program model(mu : Real[Fin 4]) : Resp -> Values
    let s <- sample HalfNormal(scale=1.0)
    observe y : Resp <- Normal(loc=mu, scale=s)
    return y

export model
"""


def _expected(mean):
    """Both machines' log joints of the program whose mean is given as data."""
    program = loads(_GIVEN_MEAN)
    data = {"mu": mean.detach(), "y": _Y}
    run = program.run(
        "model", data={k: v.tolist() for k, v in data.items()}, sites={"s": _S}
    )
    compiled = program.morphism.log_joint(
        torch.zeros(1, dtype=torch.long), {**data, "s": torch.tensor(_S, dtype=DTYPE)}
    )
    return float(run.log_joint), float(compiled.squeeze())


def _symmetric():
    return sp.sparse_coo(
        np.array(_SYM_ROWS),
        np.array(_SYM_COLS),
        torch.tensor(_SYM_VALUES, dtype=DTYPE),
        4,
        4,
    )


def _cases():
    data = _data()
    symmetric = _symmetric()
    observed = data["obs"].numpy()
    first = data["fst"].numpy()
    arma = ArmaSeries(
        torch.zeros(4, dtype=DTYPE),
        torch.tensor(_S, dtype=DTYPE),
        ar=data["ar"],
        ma=data["ma"],
        observed=observed,
        first=first,
    )
    student = ArmaSeries(
        torch.zeros(4, dtype=DTYPE),
        torch.tensor(_S, dtype=DTYPE),
        ar=data["ar"],
        ma=data["ma"],
        white=torch.tensor(0.2, dtype=DTYPE),
        observed=observed,
        first=first,
        df=torch.tensor(4.0, dtype=DTYPE),
    )
    cov = CovarianceSeries(
        torch.zeros(4, dtype=DTYPE), data["cov"], observed=observed, first=first
    )
    sar = SarSeries(
        torch.zeros(4, dtype=DTYPE),
        torch.tensor(0.1, dtype=DTYPE),
        torch.tensor(_S, dtype=DTYPE),
        weights=symmetric,
        observed=observed,
    )
    gmrf = GaussianMarkov(torch.zeros(4, dtype=DTYPE), symmetric)
    return [
        ("let m = sparse_matvec(rows, cols, vals, x)", _DENSE @ _X),
        (
            "let m = x + sparse_quadratic_form(rows, cols, vals, x)",
            _X + _X @ _DENSE @ _X,
        ),
        (
            "let m = sparse_solve(srows, scols, svals, x, positive_definite=true)",
            torch.linalg.solve(sp.to_dense(symmetric), _X),
        ),
        ("let m = sparse_solve(rows, cols, vals, x)", torch.linalg.solve(_DENSE, _X)),
        (
            "let m = x + sparse_logdet(srows, scols, svals, order=4)",
            _X + torch.logdet(sp.to_dense(symmetric)),
        ),
        (
            "let m = x + gmrf_log_density(x, 0.0 * x, srows, scols, svals)",
            _X + gmrf.log_prob(_X),
        ),
        (
            "let m = x + arma_log_density(x, obs, fst, ar, ma, s)",
            _X + arma.log_prob(_X),
        ),
        (
            "let m = x + arma_log_density(x, obs, fst, ar, ma, s, 0.2, 4.0)",
            _X + student.log_prob(_X),
        ),
        (
            "let m = x + series_covariance_log_density(x, obs, fst, cov)",
            _X + cov.log_prob(_X),
        ),
        (
            "let m = x + sar_log_density(x, obs, srows, scols, svals, 0.1, s)",
            _X + sar.log_prob(_X),
        ),
        (
            "let a = pacf_to_ar(ar)\n    let m = x + a[0] + a[1]",
            _X + pacf_to_ar(data["ar"]).sum(),
        ),
        (
            "let g = arma_autocovariance(ar, ma, s, lags=4)\n    let m = x + g",
            _X
            + arma_autocovariance(
                data["ar"], data["ma"], torch.tensor(_S, dtype=DTYPE), 4
            ),
        ),
    ]


@pytest.mark.parametrize("index", range(12))
def test_kernels_agree_with_the_python_laws_on_both_machines(index):
    body, mean = _cases()[index]
    # Each machine is compared with itself on the program whose mean is the
    # Python law's value, which isolates the kernels from the densities.
    reference, compiled = _log_joints("    " + body, _data())
    given_reference, given_compiled = _expected(mean)
    assert abs(reference - given_reference) < 1e-10
    assert abs(compiled - given_compiled) < 1e-10


def test_sparse_solve_replay_checks_changed_coordinates():
    body = "    let m = sparse_solve(srows, scols, svals, x, positive_definite=true)"
    program = loads(_HEADER.format(body=body)).morphism
    data = {**_data(), "s": torch.tensor(_S, dtype=DTYPE), "y": _Y}
    argument = torch.zeros(1, dtype=torch.long)
    before = program.log_joint(argument, data)
    torch.testing.assert_close(program.log_joint(argument, data), before)

    order = torch.tensor([2, 1, 0, 3])
    data["srows"].copy_(order[data["srows"]])
    data["scols"].copy_(order[data["scols"]])
    expected = torch.linalg.solve(sp.to_dense(_symmetric())[order][:, order], _X)
    _, density = _expected(expected)
    after = program.log_joint(argument, data)
    assert float(after.squeeze()) == pytest.approx(density, rel=1e-12)
    assert not torch.equal(before, after)


@pytest.mark.parametrize(
    ("body", "match"),
    [
        ("let m = sparse_matvec(vals, cols, vals, x)", "Int"),
        ("let m = sparse_matvec(srows, cols, vals, x)", "one column per row index"),
        ("let m = x + arma_log_density(x, ar, fst, ar, ma, s)", "Bool"),
        (
            "let m = x + series_covariance_log_density(x, obs, fst, ar)",
            "at least 2 axes",
        ),
    ],
)
def test_ill_typed_calls_are_refused(body, match):
    with pytest.raises(QiecDiagnosticError, match=match):
        loads(_HEADER.format(body="    " + body))


def test_kernels_are_registered_without_target_spellings():
    for name in (
        "sparse_matvec",
        "gmrf_log_density",
        "arma_log_density",
        "whittle_log_likelihood",
    ):
        spec = TENSOR_KERNELS[name]
        assert spec.spelling("stan").kind == "refused"
