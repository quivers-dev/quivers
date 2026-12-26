"""The densities the Church and WebPPL runtimes write out, at each law's edges.

A law is scored at values inside its support against `torch.distributions`,
and at values outside it, where the log density is negative infinity: a
negative duration, a fractional count, a class past the last one.
"""

from __future__ import annotations

from collections.abc import Sequence
import json
import math
import pathlib
import re

import pytest
import torch
import torch.distributions as D

from quivers.continuous._zero_inflated_count import BetaBinomial
import quivers.transpile
from quivers.continuous.inline import _HalfStudentT
from quivers.dsl.parser import parse
from quivers.transpile import transpile
from tests.transpile._tools import require_scheme, require_tool, run_tool
from tests.transpile._webppl import run_webppl

type Value = int | float | list[float] | list[list[float]]
"""An observation, as the emitted program's data carries it."""

type Law = tuple[str, D.Distribution, list[Value], list[Value]]
"""The runtime's call, the law, and values inside and outside its support."""

_TRANSPILE = pathlib.Path(quivers.transpile.__file__).parent


def _t(value: Value) -> torch.Tensor:
    """A value in double precision.

    Parameters
    ----------
    value : Value
        The value.

    Returns
    -------
    torch.Tensor
        The value as a float64 tensor.
    """
    return torch.tensor(value, dtype=torch.float64)


_FACTOR = torch.linalg.cholesky(_t([[1.0, 0.3], [0.3, 1.0]])).tolist()

CHURCH: dict[str, Law] = {
    "exponential": (
        "(exponential 1.5)",
        D.Exponential(_t(1.5)),
        [0, 0.7],
        [-0.5],
    ),
    "gamma": ("(gamma 2.0 1.5)", D.Gamma(_t(2.0), _t(1.5)), [0.7], [0, -0.5]),
    "beta": (
        "(beta 2.0 3.0)",
        D.Beta(_t(2.0), _t(3.0)),
        [0.2, 0.9],
        [-0.1, 1.5],
    ),
    "beta-uniform": ("(beta 1.0 1.0)", D.Beta(_t(1.0), _t(1.0)), [0, 0.4, 1], [1.5]),
    "uniform": (
        "(uniform -1.0 3.0)",
        D.Uniform(_t(-1.0), _t(3.0)),
        [-1, 0.5],
        [-1.5, 3, 4],
    ),
    "lognormal": (
        "(lognormal 0.2 1.5)",
        D.LogNormal(_t(0.2), _t(1.5)),
        [0.7],
        [0, -0.5],
    ),
    "weibull": (
        "(weibull 1.5 2.0)",
        D.Weibull(_t(1.5), _t(2.0)),
        [0.7],
        [0, -0.5],
    ),
    "pareto": (
        "(pareto 1.5 2.0)",
        D.Pareto(_t(1.5), _t(2.0)),
        [1.5, 4],
        [1.4, -2],
    ),
    "half-normal": (
        "(half (gaussian 0 1.5))",
        D.HalfNormal(_t(1.5)),
        [0, 0.7],
        [-0.5],
    ),
    "poisson": ("(poisson 1.5)", D.Poisson(_t(1.5)), [0, 3], [-1, 2.5]),
    "poisson-zero-rate": ("(poisson 0.0)", D.Poisson(_t(0.0)), [0], [1, 0.5, -1]),
    "geometric": ("(geometric 0.3)", D.Geometric(_t(0.3)), [0, 3], [-1, 2.5]),
    "negative-binomial": (
        "(negative-binomial 2.5 0.3)",
        D.NegativeBinomial(_t(2.5), _t(0.3)),
        [0, 3],
        [-1, 2.5],
    ),
    "flip": ("(flip 0.3)", D.Bernoulli(_t(0.3)), [0, 1], [2, -1, 0.7]),
    "flip-logit": (
        "(flip-logit 0.3)",
        D.Bernoulli(logits=_t(0.3)),
        [0, 1],
        [2, -1, 0.7],
    ),
    "categorical": (
        "(categorical '(0.2 0.3 0.5))",
        D.Categorical(_t([0.2, 0.3, 0.5])),
        [0, 2],
        [3, -1, 1.5],
    ),
    "dirichlet": (
        "(dirichlet '(1.0 2.0 3.0))",
        D.Dirichlet(_t([1.0, 2.0, 3.0])),
        [[0.2, 0.3, 0.5], [0.0, 0.4, 0.6]],
        [[0.2, 0.3, 0.9], [-0.2, 0.6, 0.6]],
    ),
}
"""The laws of the Church runtime whose support is not every value."""

WEBPPL: dict[str, Law] = {
    "BernoulliLogit": (
        "BernoulliLogit({logits: 0.3})",
        D.Bernoulli(logits=_t(0.3)),
        [0, 1],
        [2, -1, 0.7],
    ),
    "BetaBinomial": (
        "BetaBinomial({total_count: 5, concentration1: 2, concentration0: 3})",
        BetaBinomial(_t(5.0), _t(2.0), _t(3.0)),
        [0, 2, 5],
        [-1, 6, 2.5],
    ),
    "HalfNormal": (
        "HalfNormal({scale: 1.5})",
        D.HalfNormal(_t(1.5)),
        [0, 0.7],
        [-0.5],
    ),
    "HalfCauchy": (
        "HalfCauchy({scale: 1.5})",
        D.HalfCauchy(_t(1.5)),
        [0, 0.7],
        [-0.5],
    ),
    "HalfStudentT": (
        "HalfStudentT({df: 4, scale: 1.5})",
        _HalfStudentT(_t(4.0), _t(1.5)),
        [0, 0.7],
        [-0.5],
    ),
    "Kumaraswamy": (
        "Kumaraswamy({concentration1: 2, concentration0: 3})",
        D.Kumaraswamy(_t(2.0), _t(3.0)),
        [0.2, 0.9],
        [-0.1, 1.5],
    ),
    "LKJCholesky": (
        "LKJCholesky({dim: 2, concentration: 2})",
        D.LKJCholesky(2, _t(2.0)),
        [_FACTOR],
        [
            [[1.0, 0.0], [0.3, 1.0]],
            [[1.0, 0.3], [0.0, 1.0]],
            [[1.0, 0.0], [0.6, -0.8]],
        ],
    ),
    "ContinuousBernoulli": (
        "ContinuousBernoulli({probs: 0.3})",
        D.ContinuousBernoulli(_t(0.3)),
        [0, 0.4, 1],
        [-0.1, 1.5],
    ),
    "LogNormal": (
        "LogNormal({loc: 0.2, scale: 1.5})",
        D.LogNormal(_t(0.2), _t(1.5)),
        [0.7],
        [0, -0.5],
    ),
    "Weibull": (
        "Weibull({scale: 1.5, concentration: 2})",
        D.Weibull(_t(1.5), _t(2.0)),
        [0.7],
        [0, -0.5],
    ),
    "NegativeBinomial": (
        "NegativeBinomial({total_count: 2.5, probs: 0.3})",
        D.NegativeBinomial(_t(2.5), _t(0.3)),
        [0, 3],
        [-1, 2.5],
    ),
    "Poisson": (
        "{score: value => _qvr_poisson_score({mu: 1.5}, value)}",
        D.Poisson(_t(1.5)),
        [0, 3],
        [-1, 2.5],
    ),
    "Poisson at a zero rate": (
        "{score: value => _qvr_poisson_score({mu: 0}, value)}",
        D.Poisson(_t(0.0)),
        [0],
        [1, 0.5, -1],
    ),
}
"""The laws of the WebPPL runtime whose support is not every value."""

_WEBPPL_LIBRARY = """\
const map = (f, xs) => xs.map(x => f(x));
const mapN = (f, n) => Array.from({length: n}, (_, i) => f(i));
const mapIndexed = (f, xs) => xs.map((x, i) => f(i, x));
const sum = xs => xs.reduce((total, x) => total + x, 0);
"""
"""WebPPL's own library functions that a score calls."""


def _scheme(value: Value) -> str:
    """A value as a Scheme datum.

    Parameters
    ----------
    value : Value
        The value.

    Returns
    -------
    str
        The datum's text.
    """
    if isinstance(value, list):
        return f"({' '.join(_scheme(item) for item in value)})"
    return repr(value)


def _church_scores(
    call: str, values: Sequence[Value], scratch: pathlib.Path
) -> list[float]:
    """The Church runtime's log densities.

    Parameters
    ----------
    call : str
        The distribution's constructor call.
    values : Sequence[Value]
        The values to score.
    scratch : pathlib.Path
        A directory for the program.

    Returns
    -------
    list[float]
        One log density per value.
    """
    program = scratch / "score.scm"
    program.write_text(
        (_TRANSPILE / "runtime_church.scm").read_text()
        + f"\n(for-each (lambda (x) (display (dist-score {call} x)) (newline))\n"
        + f"  '({' '.join(_scheme(value) for value in values)}))\n"
    )
    finished = run_tool(
        [require_scheme(), "--script", str(program)],
        capture_output=True,
        text=True,
        check=True,
    )
    return [
        float(line.replace("inf.0", "inf").replace("nan.0", "nan"))
        for line in finished.stdout.split()
    ]


def _webppl_scores(call: str, values: Sequence[Value]) -> list[float]:
    """The WebPPL runtime's log densities.

    Parameters
    ----------
    call : str
        The distribution's constructor call.
    values : Sequence[Value]
        The values to score.

    Returns
    -------
    list[float]
        One log density per value.
    """
    query = (
        f"\nconst law = ({call});\n"
        f"{json.dumps(list(values))}.forEach(x => console.log(String(law.score(x))));\n"
    )
    finished = run_tool(
        [require_tool("node"), "-"],
        input=_WEBPPL_LIBRARY + (_TRANSPILE / "runtime_webppl.js").read_text() + query,
        capture_output=True,
        text=True,
        check=True,
    )
    return [float(line.replace("Infinity", "inf")) for line in finished.stdout.split()]


def _check(law: Law, found: list[float]) -> None:
    """Compare a runtime's scores with the law's.

    Parameters
    ----------
    law : Law
        The law, whose values were scored inside its support first.
    found : list[float]
        The scores.
    """
    _, distribution, inside, outside = law
    expected = [float(distribution.log_prob(_t(value))) for value in inside]
    assert found == pytest.approx([*expected, *[-math.inf] * len(outside)], abs=1e-9)


@pytest.mark.parametrize("name", sorted(CHURCH))
def test_church_scores_each_law_on_its_support_alone(
    name: str, tmp_path: pathlib.Path
) -> None:
    law = CHURCH[name]
    _check(law, _church_scores(law[0], [*law[2], *law[3]], tmp_path))


@pytest.mark.parametrize("name", sorted(WEBPPL))
def test_webppl_scores_each_law_on_its_support_alone(name: str) -> None:
    law = WEBPPL[name]
    _check(law, _webppl_scores(law[0], [*law[2], *law[3]]))


@pytest.mark.parametrize(
    ("family", "target"),
    [
        ("HalfNormal", "church"),
        ("HalfCauchy", "church"),
        ("HalfNormal", "webppl"),
        ("HalfCauchy", "webppl"),
        ("HalfStudentT", "webppl"),
    ],
)
def test_a_folded_draw_is_never_negative(
    family: str, target: str, tmp_path: pathlib.Path
) -> None:
    arguments = "df=3.0, scale=1.0" if family == "HalfStudentT" else "scale=1.0"
    program = transpile(
        parse(
            "object One : FinSet 1\nobject Values : Real 1\n\n"
            "program p : One -> Values\n"
            f"    let sigma <- sample {family}({arguments})\n"
            "    return sigma\n\nexport p\n"
        ),
        target=target,
    ).decode()
    if target == "webppl":
        path = tmp_path / "draws.wppl"
        path.write_text(
            program
            + "\ndisplay(JSON.stringify(map(function(i) { return model(); }, _.range(200))));\n"
        )
        finished = run_webppl(path)
    else:
        path = tmp_path / "draws.scm"
        path.write_text(
            program
            + "\n(for-each (lambda (i) (display (model)) (newline)) (iota 200))\n"
        )
        command = [require_scheme(), "--script", str(path)]
        finished = run_tool(
            command, capture_output=True, text=True, check=True, timeout=120
        )
    draws = [
        float(text) for text in re.findall(r"-?\d+\.?\d*(?:e-?\d+)?", finished.stdout)
    ]
    assert len(draws) >= 200, finished.stdout[:400]
    assert min(draws) >= 0.0
