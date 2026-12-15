"""Every registered bijector against automatic differentiation.

A bijector is admitted to programs by declaring a contract, so these
checks run over the registry rather than a list: each registered
bijector is built from its contract at random parameters, and its
inverse and both log absolute Jacobian determinants are compared with
the round trip and with ``torch.func.jacrev`` of its forward map. The
volume a log-Jacobian measures is fixed by the kind of the codomain: a
chart of the simplex or of the positive-definite cone, or the embedded
Hausdorff volume of the Stiefel manifold. The checker itself is shown to
reject a wrong inverse, a wrong Jacobian, and a wrong manifold volume.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from typing import cast

import pytest
import torch
from torch import Tensor

from quivers.continuous.bijectors import AffineBijector, Bijector, ExpBijector
from quivers.continuous.manifold_bijectors import (
    CayleyBijector,
    SymmetricExpBijector,
)
from quivers.qiec.bijectors import (
    BijectorContract,
    BijectorEntry,
    registered_bijectors,
)
from quivers.qiec.kinds import NAT
from quivers.qiec.types import IndexLiteral, IndexTerm

#: The side of every vector a jointly acting bijector maps, and of every
#: matrix parameter.
SIDE = 3

#: Entries an entrywise bijector maps at once.
ENTRIES = 5


def _point(support: str, shape: tuple[int, ...], generator: torch.Generator) -> Tensor:
    """A random point of a support.

    Parameters
    ----------
    support : str
        The support, in the vocabulary of family supports.
    shape : tuple[int, ...]
        The point's shape.
    generator : torch.Generator
        The random source.

    Returns
    -------
    Tensor
        A float64 point inside the support.

    Raises
    ------
    ValueError
        If the support has no generator here.
    """
    normal = torch.randn(shape, generator=generator, dtype=torch.float64)
    if support == "real":
        return normal
    if support == "positive":
        return normal.exp()
    if support == "unit_interval":
        return torch.sigmoid(normal)
    if support == "lower_cholesky":
        lower = torch.tril(normal, diagonal=-1)
        return lower + torch.diag_embed(normal.diagonal(dim1=-2, dim2=-1).exp())
    if support == "positive_definite":
        return normal @ normal.mT + torch.eye(shape[-1], dtype=torch.float64)
    if support == "stiefel":
        # Orthonormal columns, the sign of each fixed by the diagonal of R.
        q, r = torch.linalg.qr(normal)
        return q * torch.sign(r.diagonal(dim1=-2, dim2=-1)).unsqueeze(-2)
    raise ValueError(f"no generator for the support {support!r}")


def _extents(rank: int) -> tuple[IndexTerm, ...]:
    """The static shape of ``rank`` axes of side ``SIDE``.

    Parameters
    ----------
    rank : int
        The number of axes.

    Returns
    -------
    tuple[IndexTerm, ...]
        ``rank`` literal extents ``SIDE``.
    """
    return (IndexLiteral(value=SIDE, sort=NAT),) * rank


def _sizes(entry: BijectorEntry) -> dict[str, int]:
    """Integer parameters under which a bijector maps vectors of ``SIDE``.

    The assignments of ``1..SIDE`` to the integer parameters are tried in
    order, and the first the bijector's shape rule accepts for the domain
    shape ``(SIDE,)`` is taken.

    Parameters
    ----------
    entry : BijectorEntry
        The registered bijector.

    Returns
    -------
    dict[str, int]
        Each integer parameter's value by name; empty when it has none.

    Raises
    ------
    AssertionError
        If no assignment lets the bijector map vectors of ``SIDE``.
    """
    contract = entry.contract
    integers = [p.name for p in contract.parameters if "integer" in p.constraint]
    shapes = {
        p.name: _extents(p.rank)
        for p in contract.parameters
        if "integer" not in p.constraint
    }
    domain = _extents(1 if contract.event_rank else 0)
    for values in itertools.product(range(1, SIDE + 1), repeat=len(integers)):
        static = dict(zip(integers, values, strict=True))
        try:
            entry.shape(domain, shapes, static)
        except ValueError:
            continue
        return static
    raise AssertionError(f"{contract.name} maps no vector of length {SIDE}")


def _built(entry: BijectorEntry, generator: torch.Generator) -> dict[str, Tensor | int]:
    """Random parameters satisfying a contract.

    Parameters
    ----------
    entry : BijectorEntry
        The registered bijector.
    generator : torch.Generator
        The random source.

    Returns
    -------
    dict[str, Tensor | int]
        Each tensor parameter's value by name, a point of its constraint
        of its rank with side ``SIDE``, and each integer parameter's value
        from ``_sizes``.
    """
    built: dict[str, Tensor | int] = dict(_sizes(entry))
    for parameter in entry.contract.parameters:
        if parameter.name not in built:
            built[parameter.name] = _point(
                parameter.constraint, (SIDE,) * parameter.rank, generator
            )
    return built


type _Volume = Callable[[Callable[[Tensor], Tensor], Tensor], Tensor]
"""The log volume factor of a map at a point, by automatic differentiation."""


def _chart_volume(chart: Callable[[Tensor], Tensor]) -> _Volume:
    """The volume measured in a chart of the codomain.

    Parameters
    ----------
    chart : Callable[[Tensor], Tensor]
        The coordinates of a codomain point the density is taken over.

    Returns
    -------
    _Volume
        The log absolute determinant of the square Jacobian of the map
        followed by the chart.
    """

    def volume(forward: Callable[[Tensor], Tensor], x: Tensor) -> Tensor:
        jacobian = cast(Tensor, torch.func.jacrev(lambda v: chart(forward(v)))(x))
        return torch.linalg.slogdet(jacobian).logabsdet

    return volume


def _lower_triangle(y: Tensor) -> Tensor:
    """The lower triangle of a square matrix with its diagonal, row by row.

    Parameters
    ----------
    y : Tensor
        A square matrix.

    Returns
    -------
    Tensor
        Its ``n (n + 1) / 2`` lower-triangle entries.
    """
    rows, columns = torch.tril_indices(y.shape[-1], y.shape[-1])
    return y[..., rows, columns]


def _embedded_volume(forward: Callable[[Tensor], Tensor], x: Tensor) -> Tensor:
    """The Hausdorff volume of the image in the ambient Euclidean space.

    Parameters
    ----------
    forward : Callable[[Tensor], Tensor]
        The map.
    x : Tensor
        The point.

    Returns
    -------
    Tensor
        ``0.5 log det(J^T J)`` for the Jacobian ``J`` of the flattened map.
    """
    jacobian = cast(Tensor, torch.func.jacrev(lambda v: forward(v).reshape(-1))(x))
    return 0.5 * torch.linalg.slogdet(jacobian.mT @ jacobian).logabsdet


#: The volume a joint bijector's log-Jacobian measures, by the kind of its
#: codomain: the simplex's density is over the chart dropping the last
#: coordinate, the positive-definite cone's over the lower triangle with
#: the diagonal, and the Stiefel manifold's is its embedded Hausdorff
#: volume. A codomain of any other kind is its own chart.
_VOLUMES: dict[str, _Volume] = {
    "simplex": _chart_volume(lambda y: y[..., :-1]),
    "positive_definite": _chart_volume(_lower_triangle),
    "stiefel": _embedded_volume,
}


def _check(bijector: Bijector, contract: BijectorContract, seed: int) -> None:
    """Compare a bijector's primitives with its round trip and its Jacobian.

    Parameters
    ----------
    bijector : Bijector
        The bijector.
    contract : BijectorContract
        Its contract, giving its domain and how many axes it maps jointly.
    seed : int
        The seed of the domain points.

    Raises
    ------
    AssertionError
        If the inverse does not undo the map, or a log absolute Jacobian
        determinant differs from the one automatic differentiation gives.
    """
    generator = torch.Generator().manual_seed(seed)
    shape = (SIDE,) if contract.event_rank else (ENTRIES,)
    x = _point(contract.domain, shape, generator)
    y = bijector.forward(x)
    torch.testing.assert_close(bijector.inverse(y), x, rtol=1e-9, atol=1e-11)
    if contract.event_rank == 0:
        jacobian = cast(Tensor, torch.func.jacrev(bijector.forward)(x))
        expected = jacobian.diagonal().abs().log()
        actual = bijector.forward_log_det_jacobian(x).expand(shape)
    else:
        volume = _VOLUMES.get(contract.codomain, _chart_volume(lambda v: v.reshape(-1)))
        expected = volume(bijector.forward, x)
        actual = bijector.forward_log_det_jacobian(x)
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-11)
    torch.testing.assert_close(
        bijector.inverse_log_det_jacobian(y).expand(actual.shape),
        -actual,
        rtol=1e-9,
        atol=1e-11,
    )


@pytest.mark.parametrize("name", sorted(registered_bijectors()))
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_registered_bijector_matches_automatic_differentiation(
    name: str, seed: int
) -> None:
    """Each registered bijector inverts its map and has the Jacobian of it."""
    entry = registered_bijectors()[name]
    generator = torch.Generator().manual_seed(100 + seed)
    bijector = entry.factory(**_built(entry, generator))
    assert isinstance(bijector, Bijector)
    _check(bijector, entry.contract, seed)


class _WrongJacobian(ExpBijector):
    """The exponential with its log-Jacobian doubled."""

    def forward_log_det_jacobian(self, x: Tensor) -> Tensor:
        return 2.0 * x


class _WrongInverse(AffineBijector):
    """An affine map whose inverse forgets the shift."""

    def inverse(self, y: Tensor) -> Tensor:
        return y / self.scale


def test_checker_rejects_a_wrong_jacobian() -> None:
    """A doubled log-Jacobian fails the comparison with ``jacrev``."""
    contract = ExpBijector.contract
    assert contract is not None
    with pytest.raises(AssertionError):
        _check(_WrongJacobian(), contract, 0)


def test_checker_rejects_a_wrong_inverse() -> None:
    """An inverse that does not undo the map fails the round trip."""
    contract = AffineBijector.contract
    assert contract is not None
    bijector = _WrongInverse(
        loc=torch.tensor(0.7, dtype=torch.float64),
        scale=torch.tensor(1.5, dtype=torch.float64),
    )
    with pytest.raises(AssertionError):
        _check(bijector, contract, 0)


class _HalfSkewCayley(CayleyBijector):
    """The Cayley map with the skew directions at their submersion length.

    Its log-Jacobian drops the ``k (k - 1) / 4 log 2`` that the Frobenius
    length of the skew directions adds to the Hausdorff volume.
    """

    def forward_log_det_jacobian(self, x: Tensor) -> Tensor:
        skew = 0.25 * self.k * (self.k - 1) * torch.log(x.new_tensor(2.0))
        return super().forward_log_det_jacobian(x) - skew


class _FullMatrixSymmetricExp(SymmetricExpBijector):
    """The matrix exponential scored over every entry of the symmetric matrix.

    Its log-Jacobian counts each off-diagonal coordinate twice, as a
    density over the full matrix rather than its lower triangle would.
    """

    def forward_log_det_jacobian(self, x: Tensor) -> Tensor:
        repeats = 0.5 * self.n * (self.n - 1) * torch.log(x.new_tensor(2.0))
        return super().forward_log_det_jacobian(x) + repeats


@pytest.mark.parametrize(
    "bijector",
    [_HalfSkewCayley(3, 2), _FullMatrixSymmetricExp(2)],
    ids=["stiefel", "positive_definite"],
)
def test_checker_rejects_a_wrong_manifold_volume(bijector: Bijector) -> None:
    """A log-Jacobian measuring another volume than its codomain's fails."""
    contract = type(bijector).contract
    assert contract is not None
    with pytest.raises(AssertionError):
        _check(bijector, contract, 0)


def test_the_manifold_bijectors_are_registered() -> None:
    """Each manifold map is named in pushforwards onto its codomain kind."""
    codomains = {
        name: entry.contract.codomain for name, entry in registered_bijectors().items()
    }
    assert codomains["Cayley"] == "stiefel"
    assert codomains["SymmetricExp"] == "positive_definite"
    assert codomains["CholeskyProduct"] == "positive_definite"
    assert codomains["Householder"] == "real"


def test_subclasses_without_a_contract_are_not_registered() -> None:
    """Only a class declaring its own contract enters the registry."""
    registered = {entry.factory for entry in registered_bijectors().values()}
    assert _WrongJacobian not in registered
    assert _WrongInverse not in registered
    assert _HalfSkewCayley not in registered
    assert _FullMatrixSymmetricExp not in registered
    assert ExpBijector in registered
