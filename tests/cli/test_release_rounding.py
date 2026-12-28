"""What rounding decides of a density, and what it does not excuse.

The runtimes of a program can differ by more than the comparison's tolerance
where the density is ill conditioned. The Gaussian process below is read at
locations that nearly coincide, so its covariance is nearly singular. Its joint
is computed here at 65 digits from the closed form, and the density of each
runtime must be as near to it as other roundings of the reference machine's
arithmetic leave that machine's own density.
"""

from __future__ import annotations

import math
from pathlib import Path

import mpmath as mp
import pytest
import torch
from mpmath.ctx_mp_python import mpf

from quivers.dsl import loads
from quivers.qiec import distributions
from quivers.qiec.families import FAMILIES
from tests.cli.release_values.compare_releases import runtimes_disagree
from tests.cli.release_values.law_domains import family_laws
from tests.cli.release_values.read_programs import ProgramReader
from tests.cli.release_values.records import (
    RunRecord,
    decode,
    difference,
    encode,
)
from tests.cli.release_values.rounding import (
    ROUNDINGS,
    rounding_spread,
    within_rounding,
)

JITTER = 1e-6
"""What the family adds to the diagonal of its covariance."""

POINTS = [0.375, 0.625, 0.25, 0.8125, 0.5, 0.375, 0.625, 0.25]
"""Locations, three of which occur twice."""

PROCESS = """object Place : FinSet 8
object Values : Real 1

program process(x : Real[Fin Place], y : Real[Fin Place]) : Place -> Values
    let scale <- sample LogNormal(loc=0.0, scale=0.5)
    observe y : Place <- GP(length_scale=scale, amplitude={amplitude}, inputs=x)
    return y
export process
"""

NORMAL = """object Place : FinSet 8
object Values : Real 1

program process(x : Real[Fin Place], y : Real[Fin Place]) : Place -> Values
    let scale <- sample LogNormal(loc=0.0, scale=0.5)
    observe y : Place <- Normal(loc=x, scale=scale)
    return y
export process
"""


def _joint(scale: float, amplitude: float, y: list[float]) -> mpf:
    """The log joint density of the process, at the working precision of mpmath."""
    length, size = mp.mpf(scale), len(POINTS)
    covariance = mp.matrix(size)
    for i, p in enumerate(POINTS):
        for j, q in enumerate(POINTS):
            apart = (mp.mpf(p) - mp.mpf(q)) ** 2 / (2 * length**2)
            covariance[i, j] = mp.mpf(amplitude) ** 2 * mp.exp(-apart)
            covariance[i, j] += mp.mpf(JITTER) if i == j else 0
    values = mp.matrix(y)
    fit = (values.T * mp.lu_solve(covariance, values))[0]
    observed = -(size * mp.log(2 * mp.pi) + mp.log(mp.det(covariance)) + fit) / 2
    prior = -2 * mp.log(length) ** 2 - mp.log(length * mp.sqrt(2 * mp.pi) / 2)
    return prior + observed


def _runs(source: str, tmp_path: Path, y: list[float]) -> list[RunRecord]:
    """Six runs of a program at the locations, scored in both runtimes."""
    path = tmp_path / "process.qvr"
    path.write_text(source)
    module = loads(source).qiec
    assert module is not None
    reader = ProgramReader(module, family_laws(FAMILIES), path, ["process"])
    given = RunRecord(
        style="stated", seed=0, inputs={"x": encode(POINTS, {}), "y": encode(y, {})}
    )
    runs = [
        reader.run(module.entries[0], given.with_(seed=seed), repeat=False)
        for seed in range(6)
    ]
    assert all(run.runtime == "compiled" for run in runs), runs
    return runs


def _number(text: str) -> float:
    return float(torch.as_tensor(decode(text), dtype=torch.float64))


@pytest.fixture(scope="module")
def process_runs(tmp_path_factory: pytest.TempPathFactory) -> list[RunRecord]:
    source = PROCESS.format(amplitude=1.3)
    return _runs(source, tmp_path_factory.mktemp("process"), POINTS)


def test_each_runtime_is_as_near_to_the_closed_form_as_rounding_allows(
    process_runs: list[RunRecord],
) -> None:
    apart = [
        run
        for run in process_runs
        if difference(run.compiled, run.log_joint, tolerance=1e-12)
    ]
    assert apart, "no run is ill conditioned enough to show what is measured"
    with mp.workdps(65):
        for run in apart:
            scale = _number(run.draws[0].value)
            exact = _joint(scale, 1.3, POINTS)
            for text in (run.log_joint, run.compiled):
                assert abs(_number(text) - exact) <= 2 * run.rounding
            other = _joint(scale, 1.3 + 1e-6, POINTS)
            assert abs(_number(run.log_joint) - other) > 100 * run.rounding
    assert runtimes_disagree(process_runs) == ""


def test_a_density_beyond_its_rounding_is_a_disagreement(
    process_runs: list[RunRecord],
) -> None:
    """A changed amplitude, a changed place and a flat offset are each seen."""
    for run in process_runs:
        scale, stated = _number(run.draws[0].value), _number(run.log_joint)
        with mp.workdps(65):
            wrong = float(_joint(scale, 1.3 + 1e-6, POINTS))
        for density in (stated * (1 + 1e-8), stated * (1 - 1e-8)):
            assert runtimes_disagree([run.with_(compiled=encode(density, {}))])
        for density in (wrong, stated + 1e-7, stated - 1e-7, math.nan, math.inf):
            assert runtimes_disagree([run.with_(compiled=encode(density, {}))])
        moved = run.with_(rounding=0.0, compiled=encode(stated * (1 + 1e-11), {}))
        assert runtimes_disagree([moved])


def test_rounding_accounts_for_nothing_of_a_well_conditioned_density(
    tmp_path: Path,
) -> None:
    for run in _runs(NORMAL, tmp_path, POINTS):
        assert not difference(run.compiled, run.log_joint, tolerance=1e-12)
        assert run.rounding == 0.0
        shifted = encode(_number(run.log_joint) + 1e-10, {})
        assert runtimes_disagree([run.with_(compiled=shifted)])


def test_two_densities_agree_to_twelve_places() -> None:
    stated = RunRecord(
        style="stated",
        seed=0,
        runtime="compiled",
        value=encode(0.0, {}),
        log_joint=encode(1.0, {}),
    )
    near, far = (encode(1.0 + apart, {}) for apart in (0.9e-12, 1.1e-12))
    assert not runtimes_disagree([stated.with_(compiled=near)])
    assert runtimes_disagree([stated.with_(compiled=far)])


def test_the_measure_reads_the_reference_machine_alone(
    tmp_path: Path, process_runs: list[RunRecord]
) -> None:
    """The densities of the other runtime do not move it, and it leaves the
    library's families as they are."""
    path = tmp_path / "process.qvr"
    source = PROCESS.format(amplitude=1.3)
    path.write_text(source)
    module = loads(source).qiec
    assert module is not None
    reader = ProgramReader(module, family_laws(FAMILIES), path, ["process"])
    (entry,) = module.entries
    run = next(run for run in process_runs if run.rounding)
    densities = distributions._DENSITIES
    for density in ("0.0", "1e30"):
        again = reader.rounded(entry, run.with_(compiled=density))
        assert again.rounding == run.rounding
    assert distributions._DENSITIES is densities
    assert reader.machine(entry, run, repeat=True)[0].log_joint == run.log_joint


def test_a_density_that_is_not_determined_is_no_agreement() -> None:
    assert within_rounding(1.0, 1.0 + 1e-10, 2e-10)
    assert not within_rounding(1.0, 1.0 + 3e-10, 2e-10)
    assert within_rounding(1.0, 1.0, 0.9e-9)
    assert not within_rounding(1.0, 1.0, 1.1e-9)
    assert not within_rounding(100.0, 100.0, 1.1e-7)
    assert within_rounding(1e6, 1e6 + 1e-5, 1e-4)
    assert not within_rounding(math.inf, math.inf, 0.0)
    values = iter(float(place) for place in range(100))
    assert ROUNDINGS == 16
    assert rounding_spread(lambda: next(values), 4.0) == 11.0
