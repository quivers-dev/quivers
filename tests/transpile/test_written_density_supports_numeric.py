"""An impossible observation has no mass under a density Quivers writes out.

Where a target's library lacks a family, the emitted program carries the
density itself. The closed form alone is finite, or not a number, at values
outside the family's support, so each is scored there: a continuous
Bernoulli at 1.5, half a success, a matrix that is no correlation factor.
Its log density is the target's negative infinity. JAGS evaluates the
written densities on this machine; the other hosts run in their containers.
"""

from __future__ import annotations

import math
import pathlib
import re
import subprocess

import numpy as np
import pytensor.tensor as pt
import pytest
import torch
import torch.distributions as D

from quivers.dsl.parser import parse
from quivers.transpile import runtime_pymc, runtime_pyro, transpile
from tests.transpile import _docker
from tests.transpile._tools import require_tool
from tests.transpile.test_numeric_equivalence import _BACKENDS_WITH_IMAGES

type Case = tuple[str, tuple[float, ...], tuple[float, ...]]
"""A family's call, and values inside and outside its support."""

_CASES: dict[str, Case] = {
    "ContinuousBernoulli": (
        "ContinuousBernoulli(probs=0.3)",
        (0.2, 0.9),
        (-0.1, 1.5),
    ),
    "Kumaraswamy": (
        "Kumaraswamy(concentration1=2.0, concentration0=3.0)",
        (0.2, 0.9),
        (-0.1, 1.5),
    ),
    "LogitNormal": ("LogitNormal(mu=0.2, sigma=1.5)", (0.2, 0.9), (-0.1, 1.5)),
    "FisherSnedecor": ("FisherSnedecor(df1=5.0, df2=4.0)", (0.2, 3.0), (0.0, -0.5)),
    "BetaBinomial": (
        "BetaBinomial(total_count=5.0, concentration1=2.0, concentration0=3.0)",
        (0.0, 5.0),
        (-1.0, 6.0, 2.5),
    ),
    "HalfNormal": ("HalfNormal(scale=1.5)", (0.0, 0.7), (-0.5,)),
    "HalfCauchy": ("HalfCauchy(scale=1.5)", (0.0, 0.7), (-0.5,)),
    "HalfStudentT": ("HalfStudentT(df=3.0, scale=1.5)", (0.0, 0.7), (-0.5,)),
    "Bernoulli": ("Bernoulli(logits=0.3)", (0.0, 1.0), (2.0, 0.7)),
}

#: The targets whose program carries each family's density in the source.
_WRITTEN: tuple[tuple[str, str], ...] = (
    ("ContinuousBernoulli", "gen"),
    ("ContinuousBernoulli", "numpyro"),
    ("ContinuousBernoulli", "pymc"),
    ("ContinuousBernoulli", "stan"),
    ("ContinuousBernoulli", "turing"),
    ("ContinuousBernoulli", "webppl"),
    ("FisherSnedecor", "numpyro"),
    ("HalfCauchy", "gen"),
    ("HalfCauchy", "webppl"),
    ("HalfNormal", "gen"),
    ("HalfNormal", "webppl"),
    ("HalfStudentT", "gen"),
    ("HalfStudentT", "turing"),
    ("HalfStudentT", "webppl"),
    ("Kumaraswamy", "gen"),
    ("Kumaraswamy", "stan"),
    ("Kumaraswamy", "webppl"),
    ("LogitNormal", "stan"),
)


def _source(family: str) -> str:
    """A program observing two rows under a family.

    Parameters
    ----------
    family : str
        A key of `_CASES`.

    Returns
    -------
    str
        The program.
    """
    codomain = {"Bernoulli": "Bool", "BetaBinomial": "Int"}.get(family, "Real 1")
    return (
        "object Obs : FinSet 2\n"
        + f"object Values : {codomain}\n\n"
        + "program p : Obs -> Values\n"
        + f"    observe y : Obs <- {_CASES[family][0]}\n"
        + "    return y\n\nexport p\n"
    )


def _jags_deviance(family: str, row: float, scratch: pathlib.Path) -> float | None:
    """The deviance JAGS gives a program with one row observed at a value.

    Parameters
    ----------
    family : str
        A key of `_CASES`.
    row : float
        The second row's value; the first lies in the support.
    scratch : pathlib.Path
        A directory for the program.

    Returns
    -------
    float | None
        The deviance, or None where JAGS refuses the observation as
        inconsistent with its parents.
    """
    inside = _CASES[family][1][0]
    (scratch / "model.jags").write_bytes(
        transpile(parse(_source(family)), target="jags")
    )
    (scratch / "data.R").write_text(f"y <- c({inside}, {row})\n")
    (scratch / "run.cmd").write_text(
        'load dic\nmodel in "model.jags"\ndata in "data.R"\ncompile\ninitialize\n'
        'monitor deviance\nupdate 1\ncoda *, stem("draws")\nexit\n'
    )
    finished = subprocess.run(
        [require_tool("jags"), "run.cmd"],
        cwd=scratch,
        capture_output=True,
        text=True,
        timeout=60,
    )
    log = finished.stdout + finished.stderr
    if "inconsistent with parents" in log or "Invalid parent values" in log:
        return None
    draws = scratch / "drawschain1.txt"
    assert draws.exists(), log
    return float(draws.read_text().split()[1].replace("Inf", "inf"))


@pytest.mark.parametrize(
    "family",
    [
        "BetaBinomial",
        "Bernoulli",
        "ContinuousBernoulli",
        "HalfCauchy",
        "HalfNormal",
        "HalfStudentT",
        "Kumaraswamy",
    ],
)
def test_jags_gives_an_impossible_row_no_mass(
    family: str, tmp_path: pathlib.Path
) -> None:
    _, inside, outside = _CASES[family]
    for position, value in enumerate(inside):
        scratch = tmp_path / f"inside-{position}"
        scratch.mkdir()
        deviance = _jags_deviance(family, value, scratch)
        assert deviance is not None and math.isfinite(deviance), value
    for position, value in enumerate(outside):
        scratch = tmp_path / f"outside-{position}"
        scratch.mkdir()
        assert _jags_deviance(family, value, scratch) in (None, math.inf), value


def test_the_pymc_densities_are_negative_infinity_off_their_support() -> None:
    points = pt.as_tensor_variable(np.array([0.0, 0.4, 1.0, -0.1, 1.5]))
    found = runtime_pymc._continuous_bernoulli_logp(points, 0.3).eval()
    expected = D.ContinuousBernoulli(torch.tensor(0.3, dtype=torch.float64)).log_prob(
        torch.tensor([0.0, 0.4, 1.0], dtype=torch.float64)
    )
    assert found.tolist() == pytest.approx(
        [*expected.tolist(), -math.inf, -math.inf], abs=1e-9
    )
    outcomes = pt.as_tensor_variable(np.array([0, 1, 2, -1]))
    found = runtime_pymc._bernoulli_logit_logp(outcomes, 0.3).eval()
    expected = D.Bernoulli(logits=torch.tensor(0.3, dtype=torch.float64)).log_prob(
        torch.tensor([0.0, 1.0], dtype=torch.float64)
    )
    assert found.tolist() == pytest.approx(
        [*expected.tolist(), -math.inf, -math.inf], abs=1e-9
    )


@pytest.mark.parametrize(
    ("matrix", "inside"),
    [
        ([[1.0, 0.0], [0.6, 0.8]], True),
        ([[1.0, 0.0], [0.3, 1.0]], False),
        ([[1.0, 0.3], [0.6, 0.8]], False),
        ([[1.0, 0.0], [0.6, -0.8]], False),
    ],
)
def test_the_pymc_factor_density_is_negative_infinity_off_the_factors(
    matrix: list[list[float]], inside: bool
) -> None:
    value = pt.as_tensor_variable(np.array(matrix))
    found = float(
        runtime_pymc._lkj_cholesky_logp(value, 2, pt.as_tensor_variable(2.0)).eval()
    )
    law = D.LKJCholesky(2, torch.tensor(2.0, dtype=torch.float64))
    expected = (
        float(law.log_prob(torch.tensor(matrix, dtype=torch.float64)))
        if inside
        else -math.inf
    )
    assert found == pytest.approx(expected, abs=1e-9)


def test_the_pyro_inverse_wishart_is_negative_infinity_off_the_cone() -> None:
    law = runtime_pyro.InverseWishart(torch.tensor(4.0), torch.eye(2))
    found = law.log_prob(
        torch.tensor([[[2.0, 0.3], [0.3, 1.0]], [[1.0, 2.0], [2.0, 1.0]]])
    )
    assert math.isfinite(float(found[0]))
    assert float(found[1]) == -math.inf


@pytest.mark.parametrize(("family", "backend"), _WRITTEN)
def test_a_target_gives_an_impossible_row_no_mass(
    family: str, backend: str, scratch: pathlib.Path
) -> None:
    _, inside, outside = _CASES[family]
    image, extension, script_name = _BACKENDS_WITH_IMAGES[backend]
    if not _docker.image_available(image):
        raise RuntimeError(f"docker image {image!r} not available")
    rows = [*inside, *outside]
    source = transpile(parse(_source(family)), target=backend)
    if backend == "stan":
        # Stan rejects these rows at data loading, before running the
        # density. Check the emitted bounds, then exercise the actual
        # lpdf on the whole real line, including the impossible rows.
        bounded = rb"real\s*<lower\s*=\s*0\s*,\s*upper\s*=\s*1>\s+y;"
        source, changes = re.subn(bounded, b"real y;", source)
        assert changes == 1
    raw = _docker.run_probe(
        image=image,
        script=pathlib.Path(__file__).parent / "probes" / "_scripts" / script_name,
        source=source,
        source_ext=extension,
        points=[{"params": {}, "data": {"y": [inside[0], row]}} for row in rows],
        scratch=scratch / family / backend,
        shapes={"y": [2]},
        dtypes={"y": "float32"},
    )
    found = [float(value) for value in raw["log_densities"]]
    assert all(math.isfinite(value) for value in found[: len(inside)]), found
    assert found[len(inside) :] == [-math.inf] * len(outside)


@pytest.mark.parametrize(("family", "backend"), _WRITTEN)
def test_a_target_renders_the_family_observed(family: str, backend: str) -> None:
    assert transpile(parse(_source(family)), target=backend)


@pytest.mark.parametrize("family", ["HalfNormal", "HalfCauchy", "HalfStudentT"])
@pytest.mark.parametrize("site", ["scalar", "plate", "event", "observed"])
def test_stan_declares_every_folded_site_nonnegative(family: str, site: str) -> None:
    call = _CASES[family][0]
    step = {
        "scalar": f"let v <- sample {call}",
        "plate": f"let v : Obs <- sample {call}",
        "event": f"let v <- sample {call} [over=Obs]",
        "observed": f"observe v : Obs <- {call}",
    }[site]
    source = (
        "object Obs : FinSet 2\nobject Values : Real 1\n\n"
        f"program p : Obs -> Values\n    {step}\n    return v\n\nexport p\n"
    )
    program = transpile(parse(source), target="stan").decode()
    declarations = [
        line
        for line in program.splitlines()
        if re.search(r"\bv\b[^~(]*;", line) and "~" not in line and "target" not in line
    ]
    assert declarations and all(
        "<lower=0>" in line.replace(" ", "") for line in declarations[:1]
    ), program
