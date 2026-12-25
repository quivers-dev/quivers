"""A correlation Cholesky factor scores one joint on every path.

A program draws a concentration and a three-dimensional LKJ Cholesky
factor. Three is the least dimension at which the density of the factor
and the density of the correlation matrix differ, so a target that names
the matrix's law scores another joint. The joint is scored on the compiled
runtime and the reference machine, both pinned to an independent
`torch.distributions` joint in double precision, and on every target that
renders it, below, at, and above the concentration that makes the
correlation matrix uniform. Each point has its own factor and its own
concentration, since a target is compared up to an additive constant: the
two laws differ by a term in the factor alone, and a law without its
normalizer differs by a term in the concentration alone.
"""

from __future__ import annotations

import pathlib

import pytest
import torch
import torch.distributions as D

from quivers.dsl import loads
from quivers.dsl.parser import parse
from quivers.transpile import UnsupportedConstruct, transpile
from tests.transpile import _docker, _equivalence, _offsets
from tests.transpile.test_numeric_equivalence import _BACKENDS_WITH_IMAGES

_SOURCE = """
object Dim : FinSet 3
object One : FinSet 1
object Values : Real 1

program p : One -> Values
    let eta <- sample HalfNormal(scale=2.0)
    let chol : Dim <- sample LKJCholesky(concentration=eta)
    return eta

export p
"""

#: Each point: a concentration, and the correlations of the pairs (1, 2),
#: (1, 3) and (2, 3).
_POINTS: tuple[tuple[float, tuple[float, float, float]], ...] = (
    (0.7, (0.3, 0.2, 0.4)),
    (1.0, (-0.6, 0.1, 0.5)),
    (3.5, (0.8, -0.2, 0.1)),
)

#: The targets that have no law of a correlation Cholesky factor.
_REFUSED: frozenset[str] = frozenset({"bugs", "church", "jags"})


def _factor(correlations: tuple[float, float, float]) -> torch.Tensor:
    """The Cholesky factor of a three-dimensional correlation matrix.

    Parameters
    ----------
    correlations : tuple[float, float, float]
        The entries (1, 2), (1, 3) and (2, 3).

    Returns
    -------
    torch.Tensor
        The factor, in double precision.
    """
    first, second, third = correlations
    matrix = [[1.0, first, second], [first, 1.0, third], [second, third, 1.0]]
    return torch.linalg.cholesky(torch.tensor(matrix, dtype=torch.float64))


def _expected(concentration: float, factor: torch.Tensor) -> float:
    """The joint by `torch.distributions`.

    Parameters
    ----------
    concentration : float
        The value of the program's first draw.
    factor : torch.Tensor
        The value of its second.

    Returns
    -------
    float
        The log density of the concentration and of the factor given it.
    """
    eta = torch.tensor(concentration, dtype=torch.float64)
    scale = torch.tensor(2.0, dtype=torch.float64)
    return float(
        D.HalfNormal(scale).log_prob(eta) + D.LKJCholesky(3, eta).log_prob(factor)
    )


@pytest.mark.parametrize(("concentration", "correlations"), _POINTS)
def test_both_execution_paths_score_the_factor(
    concentration: float, correlations: tuple[float, float, float]
) -> None:
    program = loads(_SOURCE)
    (entry,) = program.entry_points()
    factor = _factor(correlations)
    expected = _expected(concentration, factor)
    joint = program.morphism.log_joint(
        torch.zeros(1, 1),
        {
            "eta": torch.tensor([concentration]),
            "chol": factor.to(torch.float32).unsqueeze(0),
        },
    )
    assert float(joint.sum()) == pytest.approx(expected, rel=1e-5)
    run = program.run(
        entry.name,
        data={},
        sites={
            "eta": concentration,
            "chol": tuple(tuple(row) for row in factor.tolist()),
        },
    )
    assert run.log_joint == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize(
    ("backend", "call"),
    [
        ("gen", "lkj_cholesky(3,eta)"),
        ("webppl", "LKJCholesky({dim:3,concentration:eta})"),
    ],
)
def test_matrix_dimension_reaches_the_runtime(backend: str, call: str) -> None:
    """The matrix extent belongs to the event, not the scalar concentration."""
    source = transpile(parse(_SOURCE), target=backend).decode()
    assert call in "".join(source.split())


@pytest.mark.parametrize("backend", sorted(set(_BACKENDS_WITH_IMAGES) - _REFUSED))
def test_target_scores_the_factor(backend: str, scratch: pathlib.Path) -> None:
    image, extension, script_name = _BACKENDS_WITH_IMAGES[backend]
    if not _docker.image_available(image):
        raise RuntimeError(f"docker image {image!r} not available")
    module = parse(_SOURCE)
    source = transpile(module, target=backend)
    raw = _docker.run_probe(
        image=image,
        script=pathlib.Path(__file__).parent / "probes" / "_scripts" / script_name,
        source=source,
        source_ext=extension,
        points=[
            {
                "params": {
                    "eta": concentration,
                    "chol": _factor(correlations).reshape(-1).tolist(),
                },
                "data": {},
            }
            for concentration, correlations in _POINTS
        ],
        scratch=scratch / backend,
        shapes={"eta": [], "chol": [3, 3]},
        dtypes={"eta": "float32", "chol": "float32"},
    )
    _equivalence.assert_log_density_match(
        [
            _expected(concentration, _factor(correlations))
            for concentration, correlations in _POINTS
        ],
        [float(value) for value in raw["log_densities"]],
        owed=_offsets.owed_offset(backend, module, source),
        atol=_equivalence.adaptive_atol(n_obs=1),
        context=f"{backend}@lkj-cholesky",
    )


@pytest.mark.parametrize("backend", sorted(_REFUSED))
def test_target_without_the_law_refuses_the_family(backend: str) -> None:
    with pytest.raises(UnsupportedConstruct) as caught:
        transpile(parse(_SOURCE), target=backend)
    assert any("LKJCholesky" in kind for kind in caught.value.kinds), caught.value.kinds
