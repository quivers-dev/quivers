"""Laws whose density does not exist where a parameter meets the edge of its range."""

import mpmath as mp
import pytest
import torch

from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.modeling.model import Model
from quivers.qiec import ExecutionFailure, sample_program

_HEAD = """object Once : FinSet 1
object Values : Real 1
program p({inputs}) : Once -> Values
    let z <- sample Normal(loc=0.0, scale=1.0)
    observe y <- {law}
    return z
export p
"""

_LAWS = {
    "RelaxedBernoulli": "RelaxedBernoulli(temperature=0.5, probs={probs})",
    "ContinuousBernoulli": "ContinuousBernoulli(probs={probs})",
    "RelaxedOneHotCategorical": (
        "RelaxedOneHotCategorical(temperature=0.5, probs={probs})"
    ),
}

_OPEN = "must be a number strictly between zero and one"
_INTERIOR = "must be a point of the probability simplex"


def _vector(family: str) -> bool:
    return family == "RelaxedOneHotCategorical"


def _source(family: str, probs: str, *, given: bool = False) -> str:
    type_ = "Real[Fin 2]" if _vector(family) else "Real"
    inputs = f"y : {type_}" + (f", q : {type_}" if given else "")
    return _HEAD.format(inputs=inputs, law=_LAWS[family].format(probs=probs))


def _point(family: str) -> float | list[float]:
    return [0.3, 0.7] if _vector(family) else 0.3


def _machine(source: str, data: dict[str, float | list[float]]) -> float:
    held = {n: tuple(v) if isinstance(v, list) else v for n, v in data.items()}
    module = loads(source).qiec
    assert module is not None
    score = sample_program(module, "p", data=held, sites={"z": 0.0}).log_joint
    return float(score)


def _compiled(source: str, data: dict[str, float | list[float]]) -> float:
    held = {n: torch.tensor(v, dtype=torch.float64) for n, v in data.items()}
    bound = Model(source).bind(held)
    latent = {"z": torch.zeros(1, 1, dtype=torch.float64)}
    score = bound.program.log_joint(bound.input, {**bound.tensor_data(), **latent})
    return float(score.sum())


def _density(family: str, probs: float) -> float:
    """The log density at the point, from the law's formula at 700 digits."""
    with mp.workdps(700):
        p, x, t = mp.mpf(probs), mp.mpf(0.3), mp.mpf(0.5)
        if family == "ContinuousBernoulli":
            odds = mp.log(p) - mp.log(1 - p)
            constant = odds / (2 * p - 1) if odds else mp.mpf(2)
            return float(mp.log(constant * p**x * (1 - p) ** (1 - x)))
        # Two categories of the concrete law, whose first coordinate is the
        # relaxed Bernoulli value.
        rest = mp.mpf(0.7) if _vector(family) else 1 - x
        other = mp.mpf(1.0 - probs) if _vector(family) else 1 - p
        weight = p * x**-t + other * rest**-t
        return float(mp.log(t * p * other * (x * rest) ** (-t - 1) / weight**2))


_LADDER = [1e-300, 1e-20, 1e-8, 0.25, 0.5, 1.0 - 1e-8, 1.0 - 2.0**-53]
"""Probabilities down to the smallest, and up to the last below one."""

_NORMAL_AT_ZERO = float(-mp.log(2 * mp.pi) / 2)


@pytest.mark.parametrize("family", _LAWS)
@pytest.mark.parametrize("edge", [0.0, 1.0])
def test_a_written_edge_is_refused_where_it_is_written(
    family: str, edge: float
) -> None:
    """Neither runtime gives a density; the refusal names the argument."""
    written = f"[{edge}, {1.0 - edge}]" if _vector(family) else f"{edge}"
    source = _source(family, written)
    refusals: list[tuple[str, int, int, str]] = []
    for load in (loads, lambda text: Model(text).bind({"y": torch.tensor(0.3)})):
        with pytest.raises(QiecDiagnosticError) as refused:
            load(source)
        found = refused.value
        refusals.append((found.code, found.line, found.column, str(found)))
    assert refusals[0] == refusals[1]
    line = next(n for n, text in enumerate(source.splitlines(), 1) if "observe" in text)
    code, at, _, message = refusals[0]
    assert (code, at) == (
        "qiec-simplex" if _vector(family) else "qiec-parameter",
        line,
    )
    assert f"{family} probs " + (_INTERIOR if _vector(family) else _OPEN) in message


@pytest.mark.parametrize("family", _LAWS)
@pytest.mark.parametrize("edge", [0.0, 1.0])
def test_an_edge_in_the_data_is_refused_by_both_runtimes(
    family: str, edge: float
) -> None:
    source = _source(family, "q", given=True)
    given = [edge, 1.0 - edge] if _vector(family) else edge
    data = {"y": _point(family), "q": given}
    asked = f"{family} probs " + (_INTERIOR if _vector(family) else _OPEN)
    with pytest.raises(ExecutionFailure) as machine:
        _machine(source, data)
    assert asked in str(machine.value)
    with pytest.raises(ValueError) as compiled:
        _compiled(source, data)
    assert asked in str(compiled.value)


@pytest.mark.parametrize("family", _LAWS)
@pytest.mark.parametrize("probs", _LADDER)
def test_the_density_just_inside_is_the_formula(family: str, probs: float) -> None:
    source = _source(family, "q", given=True)
    given = [probs, 1.0 - probs] if _vector(family) else probs
    data = {"y": _point(family), "q": given}
    expected = _density(family, probs) + _NORMAL_AT_ZERO
    assert _machine(source, data) == pytest.approx(expected, rel=1e-12)
    assert _compiled(source, data) == pytest.approx(expected, rel=1e-12)
