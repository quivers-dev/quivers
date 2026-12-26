"""The field of rational numbers, computed exactly.

`RationalAlgebra` is the semiring ``(ℚ, +, ·, 0, 1)`` of the algebra
hierarchy whose elements are exact: every operation takes and returns
[`RationalTensor`][quivers.core.exact.RationalTensor] values, whose sums,
products, differences, and quotients carry no rounding. A finite model
composed in it (a chain of stochastic matrices, the sum over the worlds of a
finite enumeration) yields the exact rational its float counterpart only
approximates, which is what makes an expected value statable exactly in a
test.

An operand that is not already rational enters by the reading every exact
computation uses (`quivers.core.exact`): integer and truth entries exactly,
and a floating entry as the shortest decimal that rounds to it, so the float
``0.1`` is the rational ``1/10``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from quivers.core.algebras import RealAlgebra, _GOLAN, _UNITAL_TESTS
from quivers.core.laws import Proved
from quivers._lazy import lazy_module
from quivers.core.exact import (
    InexactOperation,
    RationalTensor,
    entries_of,
    exact_scalar,
)

if TYPE_CHECKING:
    import numpy as np
else:
    # a floating tensor becomes an object array of fractions only on demand
    np = lazy_module("numpy")


def as_rational(t: torch.Tensor) -> RationalTensor:
    """A tensor's entries as exact rationals.

    Parameters
    ----------
    t : torch.Tensor
        A rational, integer, truth, or floating tensor.

    Returns
    -------
    RationalTensor
        The same numbers, a floating entry read as its shortest decimal.

    Raises
    ------
    quivers.core.exact.InexactOperation
        If a floating entry is infinite or not a number, which no rational
        is.
    """
    if isinstance(t, RationalTensor):
        if not bool(torch.isfinite(t).all()):
            raise InexactOperation("rational", "an infinity is not a rational number")
        return t
    if t.is_floating_point():
        host = t.detach().cpu().to(torch.float64)
        entries = np.empty(host.numel(), dtype=object)
        entries[:] = [exact_scalar(float(item)) for item in host.reshape(-1).tolist()]
        return RationalTensor(entries.reshape(tuple(host.shape)))
    return RationalTensor(entries_of(t))


class RationalAlgebra(RealAlgebra):
    """The field of rational numbers (ℚ, +, ·), computed exactly.

    It is the subfield of `quivers.core.algebras.RealAlgebra` whose
    elements are exact: the operations are the real ones, applied to
    rational tensors, so a sum or product of rationals is its exact value
    and a quotient by a nonzero rational is too. Every operand is read by
    `as_rational` first.
    """

    proof = Proved(argument="semantics/algebras.md#proof-rational", sources=(_GOLAN,))
    tested = _UNITAL_TESTS

    @property
    def name(self) -> str:
        """``"Rational"``.

        Returns
        -------
        str
            The name.
        """
        return "Rational"

    def tensor_op(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """The exact product ``a b``.

        Parameters
        ----------
        a : torch.Tensor
            Left operand.
        b : torch.Tensor
            Right operand.

        Returns
        -------
        torch.Tensor
            The product, a rational tensor.
        """
        return as_rational(a) * as_rational(b)

    def join(self, t: torch.Tensor, dim: int | tuple[int, ...]) -> torch.Tensor:
        """The exact sum over axes.

        Parameters
        ----------
        t : torch.Tensor
            Operands.
        dim : int or tuple of int
            Axes to reduce.

        Returns
        -------
        torch.Tensor
            The sum, which is 0 over no terms.
        """
        return super().join(as_rational(t), dim)

    def join_pair(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """The exact sum ``a + b``.

        Parameters
        ----------
        a : torch.Tensor
            Left operand.
        b : torch.Tensor
            Right operand.

        Returns
        -------
        torch.Tensor
            The sum, a rational tensor.
        """
        return as_rational(a) + as_rational(b)

    def meet(self, t: torch.Tensor, dim: int | tuple[int, ...]) -> torch.Tensor:
        """The exact minimum, refused over no terms.

        Parameters
        ----------
        t : torch.Tensor
            Operands.
        dim : int or tuple of int
            Axes to reduce.

        Returns
        -------
        torch.Tensor
            The minimum.

        Raises
        ------
        ValueError
            If a reduced axis has size zero.
        """
        return super().meet(as_rational(t), dim)

    def negate(self, t: torch.Tensor) -> torch.Tensor:
        """The additive inverse ``-t``.

        Parameters
        ----------
        t : torch.Tensor
            Operands.

        Returns
        -------
        torch.Tensor
            ``-t``, a rational tensor.
        """
        return -as_rational(t)

    def subtract(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """The exact difference ``a - b``.

        Parameters
        ----------
        a : torch.Tensor
            The minuend.
        b : torch.Tensor
            The subtrahend.

        Returns
        -------
        torch.Tensor
            ``a - b``, a rational tensor.
        """
        return as_rational(a) - as_rational(b)

    def divide(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """The exact quotient ``a / b``.

        Parameters
        ----------
        a : torch.Tensor
            The dividend.
        b : torch.Tensor
            The divisor, with no zero element.

        Returns
        -------
        torch.Tensor
            ``a / b``, a rational tensor.

        Raises
        ------
        ZeroDivisionError
            If an element of ``b`` is 0.
        """
        divisor = as_rational(b)
        self.require_nonzero(divisor)
        return as_rational(a) / divisor

    def contains(self, t: torch.Tensor) -> torch.Tensor:
        """Membership in ``ℚ``.

        Parameters
        ----------
        t : torch.Tensor
            Entries.

        Returns
        -------
        torch.Tensor
            Whether each entry is a rational number: every entry of a
            rational, integer, or truth tensor, and every finite entry of a
            floating one.
        """
        if t.is_floating_point():
            return torch.isfinite(t)
        return torch.ones(tuple(t.shape), dtype=torch.bool)


RATIONAL = RationalAlgebra()
"""The `RationalAlgebra` singleton."""


__all__ = ["RATIONAL", "RationalAlgebra", "as_rational"]
