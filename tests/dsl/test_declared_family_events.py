"""Declared families in observations: series scores and recorded events.

An ARMA family declared in QVR scores a series as the Python residual
response does, and a censored observation of a declared family is measured
by the declaration's own tails on both runtimes, or by its density when it
declares none.
"""

from __future__ import annotations

import math

import pytest
import torch

from quivers.dsl import lower_flat_to_qiec
from quivers.dsl.modules import interpret_source
from quivers.formulas._residual_dependence import ResidualLayout, ResidualResponse
from quivers.modeling import Model
from quivers.qiec import QiecModule
from quivers.qiec.program_runtime import run_program

DTYPE = torch.float64

ARMA = """instance random : Random

define innovation(s : Real) : Real !{random} =
    let e <- perform random.sample[Real](site("e"), Normal(loc=0.0, scale=s))
    return e

distribution Arma[n : Nat](loc : Real[Fin n], ar : Real[Fin 2], ma : Real[Fin 1], scale : Real) [scale=positive] : Real[Fin n]
    define log_density(y : Real[Fin n]) : Real !{} =
        let eps = lfilter(concat([1.0], 0.0 - ar), concat([1.0], ma), y - loc)
        let z = eps / scale
        return 0.0 - sum(0.5 * z * z + log(scale) + 0.9189385332046727)
    define sample() : Real[Fin n] !{random} =
        let eps <- traverse(loc, m -> innovation(scale))
        return loc + lfilter(concat([1.0], ma), concat([1.0], 0.0 - ar), eps)

object T : FinSet 6
object Values : Real 1

program score(y : Real[Fin T], eta : Real[Fin T]) : T -> Values
    let phi1 <- sample Normal(loc=0.0, scale=0.5)
    let ar = [phi1, -0.2]
    observe y <- Arma(loc=eta, ar=ar, ma=[0.3], scale=0.9)
    return phi1
export score
"""

Y = [0.3, -1.1, 0.8, 2.0, 0.1, -0.4]
ETA = [0.2, 0.0, 0.5, 1.1, -0.3, 0.0]
PHI1 = 0.45

SHIFTED = """instance random : Random

distribution Shifted(loc : Real, scale : Real) [scale=positive] : Real
    define log_density(y : Real) : Real !{} =
        let z = (y - loc) / scale
        return -0.5 * z * z - log(scale) - 0.9189385332046727
    define log_cdf(y : Real) : Real !{} =
        return log_ndtr((y - loc) / scale)
    define log_ccdf(y : Real) : Real !{} =
        return log_ndtr((loc - y) / scale)
    define sample() : Real !{random} =
        let e <- perform random.sample[Real](site("e"), Normal(loc=0.0, scale=1.0))
        return loc + scale * e

object Row : FinSet 4
object Values : Real 1

program p(y : Real[Fin Row], c : Int[Fin Row], u : Real[Fin Row]) : Row -> Values
    let a <- sample Normal(loc=0.0, scale=2.0)
    observe y : Row <- Shifted(loc=a, scale=1.5) [cens=c, cens_upper=u]
    return a
export p
"""

EVENTS = {"y": (0.9, 1.4, 2.6, 1.0), "c": (-1, 0, 1, 2), "u": (0.0, 0.0, 0.0, 3.1)}
A = 0.2


def _module(source: str) -> QiecModule:
    """Lower and check a module."""
    return lower_flat_to_qiec(
        interpret_source(source), module_name="events", file_path="events.qvr"
    )


def _normal(x: float, loc: float, scale: float) -> float:
    """The normal log density, written out."""
    return (
        -0.5 * ((x - loc) / scale) ** 2 - math.log(scale) - 0.5 * math.log(2 * math.pi)
    )


def _arma_expected() -> float:
    """The prior on ``phi1`` plus the Python conditional ARMA(2, 1) score."""
    layout = ResidualLayout(
        kind="arma",
        rows=6,
        order=tuple(range(6)),
        starts=(0,),
        lengths=(6,),
        p=2,
        q=1,
        stationary=False,
    )
    response = ResidualResponse(
        layout,
        torch.tensor(ETA, dtype=DTYPE),
        torch.full((6,), 0.9, dtype=DTYPE),
        {
            "ar_1": torch.tensor(PHI1, dtype=DTYPE),
            "ar_2": torch.tensor(-0.2, dtype=DTYPE),
            "ma_1": torch.tensor(0.3, dtype=DTYPE),
        },
    )
    return float(response.log_prob(torch.tensor(Y, dtype=DTYPE)).sum()) + _normal(
        PHI1, 0.0, 0.5
    )


def test_a_declared_arma_family_scores_as_the_residual_response() -> None:
    """The reference runtime matches the Python ARMA score to rounding."""
    run = run_program(
        _module(ARMA), "score", data={"y": Y, "eta": ETA}, sites={"phi1": PHI1}
    )
    assert float(run.log_joint) == pytest.approx(_arma_expected(), rel=1e-12)


def test_the_compiled_arma_family_scores_as_the_residual_response() -> None:
    """The compiled runtime matches it too."""
    trace = (
        Model(ARMA, entry="score")
        .bind({"y": Y, "eta": ETA})
        .trace({"phi1": torch.tensor(PHI1, dtype=DTYPE)})
    )
    assert trace.log_joint is not None
    assert float(trace.log_joint.sum()) == pytest.approx(_arma_expected(), rel=1e-6)


def test_a_wrong_arma_sign_changes_the_score() -> None:
    """The comparison is sensitive: flipping the MA sign moves the score."""
    flipped = ARMA.replace(
        "concat([1.0], ma), y - loc", "concat([1.0], 0.0 - ma), y - loc"
    )
    run = run_program(
        _module(flipped), "score", data={"y": Y, "eta": ETA}, sites={"phi1": PHI1}
    )
    assert abs(float(run.log_joint) - _arma_expected()) > 1e-2


def _censored(shift: float) -> float:
    """The closed form of the censored program, its tails shifted by ``shift``.

    Rows are left-censored at 0.9, exact at 1.4, right-censored at 2.6, and
    interval-censored on (1.0, 3.1).
    """

    def cdf(value: float) -> float:
        return 0.5 * math.erfc(-((value - shift - A) / 1.5) / math.sqrt(2.0))

    return (
        _normal(A, 0.0, 2.0)
        + math.log(cdf(0.9))
        + _normal(1.4, A, 1.5)
        + math.log(1.0 - cdf(2.6))
        + math.log(cdf(3.1) - cdf(1.0))
    )


@pytest.mark.parametrize("shift", [0.0, 0.1], ids=["declared", "shifted-tails"])
def test_censored_rows_are_measured_by_the_declared_tails(shift: float) -> None:
    """Both runtimes measure censored rows by ``log_cdf`` and ``log_ccdf``.

    Shifting only the declared tails, the density untouched, moves exactly
    the censored rows to the shifted closed form: the tails are what is used.
    """
    source = SHIFTED
    if shift:
        source = source.replace(
            "log_ndtr((y - loc) / scale)", "log_ndtr((y - 0.1 - loc) / scale)"
        ).replace("log_ndtr((loc - y) / scale)", "log_ndtr((loc - y + 0.1) / scale)")
    expected = _censored(shift)
    reference = run_program(_module(source), "p", data=EVENTS, sites={"a": A})
    assert float(reference.log_joint) == pytest.approx(expected, rel=1e-12)
    compiled = (
        Model(source, entry="p").bind(EVENTS).trace({"a": torch.tensor(A, dtype=DTYPE)})
    )
    assert compiled.log_joint is not None
    assert float(compiled.log_joint.sum()) == pytest.approx(expected, rel=1e-6)


def test_censored_rows_without_declared_tails_integrate_the_density() -> None:
    """A declaration with no tails is measured by integrating its density."""
    source = SHIFTED.replace(
        "    define log_cdf(y : Real) : Real !{} =\n"
        "        return log_ndtr((y - loc) / scale)\n"
        "    define log_ccdf(y : Real) : Real !{} =\n"
        "        return log_ndtr((loc - y) / scale)\n",
        "",
    )
    assert "log_cdf" not in source
    expected = _censored(0.0)
    reference = run_program(_module(source), "p", data=EVENTS, sites={"a": A})
    assert float(reference.log_joint) == pytest.approx(expected, rel=1e-9)
    compiled = (
        Model(source, entry="p").bind(EVENTS).trace({"a": torch.tensor(A, dtype=DTYPE)})
    )
    assert compiled.log_joint is not None
    assert float(compiled.log_joint.sum()) == pytest.approx(expected, rel=1e-6)
