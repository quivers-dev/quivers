"""An emitted program refuses an input that is no position of its type.

Each host runs the program at every position, where it agrees with the
reference up to the constant the target owes, and at ``-1`` and one past the
last position, where it raises or gives the joint no density.
"""

from __future__ import annotations

import math
import pathlib

import pytest

from quivers.dsl import parse
from quivers.transpile import transpile
from tests.transpile import _docker
from tests.transpile.test_finite_inputs import SCALARS, WEIGHTS, expected
from tests.transpile.test_numeric_equivalence import _BACKENDS_WITH_IMAGES


def _joints(
    backend: str, source: str, positions: list[int], scratch: pathlib.Path
) -> list[float]:
    """The joint a host gives the datum zero at each input.

    Parameters
    ----------
    backend : str
        The target.
    source : str
        The program.
    positions : list[int]
        The inputs.
    scratch : pathlib.Path
        A directory for the run.

    Returns
    -------
    list[float]
        The log densities.
    """
    image, extension, script = _BACKENDS_WITH_IMAGES[backend]
    if not _docker.probe_available(image):
        raise RuntimeError(f"docker image {image!r} not available")
    # BUGS and JAGS reject any input absent from the emitted graph.
    # Only the object case uses w and none of the three reads r.
    if backend in {"bugs", "jags"}:
        inputs = {"w": WEIGHTS} if source == SCALARS["object"][0] else {}
    else:
        inputs = {"r": [0.0], "w": WEIGHTS}
    raw = _docker.run_probe(
        image=image,
        script=pathlib.Path(__file__).parent / "probes" / "_scripts" / script,
        source=transpile(parse(source), target=backend),
        source_ext=extension,
        points=[
            {"params": {}, "data": {**inputs, "c": at, "y": 0.0}} for at in positions
        ],
        scratch=scratch,
        shapes={"r": [1], "w": [3]},
        dtypes={"r": "float32", "c": "int", "w": "float32", "y": "float32"},
    )
    return [float(value) for value in raw["log_densities"]]


@pytest.mark.parametrize("name", SCALARS)
@pytest.mark.parametrize("backend", sorted(_BACKENDS_WITH_IMAGES))
def test_a_host_scores_the_positions_and_no_other_number(
    backend: str, name: str, scratch: pathlib.Path
) -> None:
    source, size, mean = SCALARS[name]
    owed = -math.log(size) if backend == "bugs" else 0.0
    found = _joints(backend, source, list(range(size)), scratch / "inside")
    assert [value - owed for value in found] == pytest.approx(
        [expected(mean(at)) for at in range(size)], abs=1e-4
    )
    for at in (-1, size):
        try:
            outside = _joints(backend, source, [at], scratch / f"outside{at}")
        except RuntimeError as refused:
            assert "docker image" not in str(refused)
        else:
            assert outside == [-math.inf], at
