"""The densities the WebPPL runtime writes out, run and compared with torch."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import pytest
import torch
from torch.distributions import LKJCholesky

import quivers.transpile
from tests.transpile._tools import require_tool

ETAS = [0.7, 2.0, 3.5]
"""The concentrations scored."""

RUNTIME = Path(quivers.transpile.__file__).with_name("runtime_webppl.js")

LIBRARY = """\
const map = (f, xs) => xs.map(x => f(x));
const mapN = (f, n) => Array.from({length: n}, (_, i) => f(i));
const mapIndexed = (f, xs) => xs.map((x, i) => f(i, x));
const sum = xs => xs.reduce((total, x) => total + x, 0);
"""
"""WebPPL's own library functions that a score calls."""


def _scores(dimension: int, points: list[list[list[float]]]) -> list[list[float]]:
    """The runtime's LKJ scores of some factors at each concentration.

    Parameters
    ----------
    dimension : int
        The size of the correlation matrix.
    points : list[list[list[float]]]
        Cholesky factors.

    Returns
    -------
    list[list[float]]
        For each concentration of `ETAS`, the score of each factor.
    """
    query = f"""
const points = {json.dumps(points)};
const scores = {json.dumps(ETAS)}.map(eta => {{
  const law = LKJCholesky({{dim: {dimension}, concentration: eta}});
  return points.map(point => law.score(point));
}});
console.log(JSON.stringify(scores));
"""
    finished = subprocess.run(
        [require_tool("node"), "-"],
        input=LIBRARY + RUNTIME.read_text() + query,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(finished.stdout)


@pytest.mark.parametrize("dimension", [2, 3, 5])
def test_the_lkj_score_is_a_normalized_density_at_every_concentration(
    dimension: int,
) -> None:
    generator = torch.Generator().manual_seed(7)
    data = torch.randn(
        4, dimension, 2 * dimension, dtype=torch.float64, generator=generator
    )
    factors = torch.stack(
        [torch.linalg.cholesky(torch.corrcoef(rows)) for rows in data]
    )
    found = torch.tensor(_scores(dimension, factors.tolist()), dtype=torch.float64)
    expected = torch.stack(
        [
            LKJCholesky(dimension, torch.tensor(eta, dtype=torch.float64)).log_prob(
                factors
            )
            for eta in ETAS
        ]
    )
    torch.testing.assert_close(found, expected, atol=1e-9, rtol=1e-9)


def test_webppl_enumerates_and_conditions_custom_laws(tmp_path: Path) -> None:
    """The two values have equal prior mass and likelihoods 1/4 and 3/4."""
    path = tmp_path / "infer.wppl"
    path.write_text(
        RUNTIME.read_text()
        + """
var posterior = Infer({method: 'enumerate'}, function() {
  var bit = _qvr_sample(BernoulliLogit({logits: 0}));
  var odds = bit ? Math.log(3) : -Math.log(3);
  _qvr_observe(BernoulliLogit({logits: odds}), true);
  return bit;
});
display(JSON.stringify([posterior.score(true), posterior.score(false)]));
"""
    )
    result = subprocess.run(
        [require_tool("webppl"), str(path)],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    assert json.loads(result.stdout.splitlines()[0]) == pytest.approx(
        [math.log(0.75), math.log(0.25)]
    )
