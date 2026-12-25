"""Target-native laws retain both normalized scores and authored draws."""

from __future__ import annotations

import math
import re
import subprocess
from pathlib import Path
from types import FunctionType

import numpy as np
import pymc
import pytest

from quivers.dsl import parse
from quivers.transpile import transpile
from tests.transpile._tools import require_tool

_PUSHFORWARD = """
object Row : FinSet 3
object Values : Real 1

program fit(y : Real[Fin Row]) : Row -> Values
    let x <- sample Pushforward(base=Normal(loc=0.0, scale=0.25), bijector=Exp)
    observe y : Row <- Pushforward(base=Normal(loc=0.0, scale=x), bijector=Exp)
    return x
export fit
"""

_DECLARED = """
instance random : Random

distribution Shifted(loc : Real, scale : Real) [scale=positive] : Real
    define log_density(y : Real) : Real !{} =
        let z = (y - loc) / scale
        return -0.5 * z * z - log(scale) - 0.9189385332046727
    define sample() : Real !{random} =
        let e <- perform random.sample[Real](site("e"), Normal(scale=1.0, loc=0.0))
        return loc + scale * e

object Row : FinSet 3

object Values : Real 1

program fit(y : Real[Fin Row]) : Row -> Values
    let mu <- sample Shifted(loc=2.0, scale=0.25)
    observe y : Row <- Shifted(loc=mu, scale=2.0)
    return mu
export fit
"""

_VALUES = np.asarray([0.4, 2.8, 4.3], dtype=np.float64)


def _normal(point: np.ndarray | float, centre: float, scale: float) -> np.ndarray:
    """Evaluate the normalized Gaussian density in float64.

    Parameters
    ----------
    point : np.ndarray | float
        The points scored.
    centre : float
        The mean.
    scale : float
        The standard deviation.

    Returns
    -------
    np.ndarray
        The log density, point by point.
    """
    standardized = (np.asarray(point) - centre) / scale
    return np.asarray(-0.5 * standardized**2 - math.log(scale * math.sqrt(2 * math.pi)))


def _pymc_model(source: str, observations: np.ndarray) -> pymc.Model:
    """Build the model that the PyMC renderer emitted.

    Parameters
    ----------
    source : str
        The QVR source.
    observations : np.ndarray
        One value for each observed position.

    Returns
    -------
    pymc.Model
        The model with the data bound.
    """
    emitted = transpile(parse(source), target="pymc").decode()
    scope = {"pymc": pymc, "np": np}
    exec(compile(emitted, "<qvr-pymc>", "exec"), scope)  # noqa: S102
    build = scope["build_model"]
    assert isinstance(build, FunctionType)
    model = build(observations)
    assert isinstance(model, pymc.Model)
    return model


def test_pymc_declared_family_keeps_its_exact_density_and_sampler() -> None:
    """The CustomDist scores the declared law and draws from its sampler."""
    model = _pymc_model(_DECLARED, _VALUES)
    evaluate = model.compile_logp(jacobian=False)
    for location in [-1.0, 1.4, 2.2]:
        expected = _normal(location, 2.0, 0.25) + _normal(_VALUES, location, 2.0).sum()
        assert float(evaluate({"mu": location})) == pytest.approx(
            float(expected), abs=2e-12
        )

    count = 1000
    samples = pymc.draw(model["mu"], draws=count, random_seed=510)
    assert samples.shape == (count,)
    assert float(samples.mean()) == pytest.approx(2.0, abs=6 * 0.25 / math.sqrt(count))
    assert float(samples.std(ddof=1)) == pytest.approx(
        0.25, abs=6 * 0.25 / math.sqrt(2 * (count - 1))
    )


def test_pymc_pushforward_scores_the_image_and_draws_from_the_base() -> None:
    """The image is the named latent and the sampled pushforward is exact."""
    model = _pymc_model(_PUSHFORWARD, _VALUES)
    assert [variable.name for variable in model.free_RVs] == ["x"]
    evaluate = model.compile_logp(jacobian=False)
    for base in [-1.0, 0.4, 1.2]:
        point = math.exp(base)
        prior = _normal(base, 0.0, 0.25) - base
        likelihood = _normal(np.log(_VALUES), 0.0, point) - np.log(_VALUES)
        assert float(evaluate({"x_log__": base})) == pytest.approx(
            float(prior + likelihood.sum()), abs=2e-12
        )

    count = 1000
    base_draws = np.log(pymc.draw(model["x"], draws=count, random_seed=520))
    assert base_draws.shape == (count,)
    assert float(base_draws.mean()) == pytest.approx(
        0.0, abs=6 * 0.25 / math.sqrt(count)
    )
    assert float(base_draws.std(ddof=1)) == pytest.approx(
        0.25, abs=6 * 0.25 / math.sqrt(2 * (count - 1))
    )


def test_pymc_pushforward_is_zero_outside_its_image() -> None:
    """The inverse map's invalid inputs score zero probability."""
    model = _pymc_model(_PUSHFORWARD, np.asarray([-0.4, 2.8, 4.3], dtype=np.float64))
    evaluate = model.compile_logp(jacobian=False)
    assert evaluate({"x_log__": 0.0}) == -np.inf


def test_pymc_composed_pushforward_checks_intermediate_image() -> None:
    """An affine map after Exp still requires a positive Exp image."""
    source = _PUSHFORWARD.replace(
        "scale=x), bijector=Exp)",
        "scale=x), bijector=[Exp, Affine(loc=1.0, scale=2.0)])",
    )
    points = np.asarray([1.6, 2.8, 4.3], dtype=np.float64)
    preimage = (points - 1.0) / 2.0
    model = _pymc_model(source, points)
    score = model.compile_logp(jacobian=False)
    expected = (
        _normal(0.0, 0.0, 0.25)
        + (_normal(np.log(preimage), 0.0, 1.0) - np.log(preimage) - math.log(2.0)).sum()
    )
    assert float(score({"x_log__": 0.0})) == pytest.approx(float(expected), abs=2e-12)

    invalid = _pymc_model(source, _VALUES).compile_logp(jacobian=False)
    assert invalid({"x_log__": 0.0}) == -np.inf


@pytest.mark.parametrize(
    ("source", "site", "arguments"),
    [(_DECLARED, "mu", "2.0, 0.25"), (_PUSHFORWARD, "x", "0.0, 0.25")],
    ids=["declared", "pushforward"],
)
def test_stan_compiles_native_density_and_sample_functions(
    source: str, site: str, arguments: str, tmp_path: Path
) -> None:
    """The probability function scores the original site and its RNG is callable."""
    emitted = transpile(parse(source), target="stan").decode()
    match = re.search(rf"target\s*\+=\s*(qvr_law_[0-9a-f]+)_lpdf\({site}\s*\|", emitted)
    assert match is not None
    law = match[1]
    assert f"real {law}_rng(" in emitted
    assert f"{site}_base" not in emitted
    program = tmp_path / "native_law.stan"
    augmented, count = re.subn(
        r"(generated\s+quantities\s*\{)",
        rf"\1\nreal prior_draw = {law}_rng({arguments});",
        emitted,
    )
    assert count == 1
    program.write_text(augmented, encoding="utf-8")
    subprocess.run(
        [require_tool("stanc"), "--print-cpp", str(program)],
        check=True,
        capture_output=True,
    )
