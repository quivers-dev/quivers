"""Every registered bijector against automatic differentiation.

A bijector is admitted to programs by declaring a contract, so these
checks run over the registry rather than a list: each registered
bijector is built from its contract at random parameters, and its
inverse and both log absolute Jacobian determinants are compared with
the round trip and with ``torch.func.jacrev`` of its forward map. The
checker itself is shown to reject a wrong inverse and a wrong Jacobian.
"""

from __future__ import annotations

from typing import cast

import pytest
import torch
from torch import Tensor

from quivers.continuous.bijectors import AffineBijector, Bijector, ExpBijector
from quivers.qiec.bijectors import BijectorContract, registered_bijectors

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


def _built(
    contract: BijectorContract, generator: torch.Generator
) -> dict[str, Tensor | int]:
    """Random parameters satisfying a contract.

    Parameters
    ----------
    contract : BijectorContract
        The contract.
    generator : torch.Generator
        The random source.

    Returns
    -------
    dict[str, Tensor | int]
        Each parameter's value by name: a tensor of its rank with side
        ``SIDE``.
    """
    return {
        parameter.name: _point(
            parameter.constraint, (SIDE,) * parameter.rank, generator
        )
        for parameter in contract.parameters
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
    jacobian = cast(Tensor, torch.func.jacrev(bijector.forward)(x))
    if contract.event_rank == 0:
        expected = jacobian.diagonal().abs().log()
        actual = bijector.forward_log_det_jacobian(x).expand(shape)
    else:
        if jacobian.shape[0] != jacobian.shape[1]:
            # A map onto the simplex has one coordinate fewer than it
            # returns; its density is over the chart dropping the last.
            jacobian = jacobian[: jacobian.shape[1]]
        expected = torch.linalg.slogdet(jacobian).logabsdet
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
    bijector = entry.factory(**_built(entry.contract, generator))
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


def test_subclasses_without_a_contract_are_not_registered() -> None:
    """Only a class declaring its own contract enters the registry."""
    registered = {entry.factory for entry in registered_bijectors().values()}
    assert _WrongJacobian not in registered
    assert _WrongInverse not in registered
    assert ExpBijector in registered
