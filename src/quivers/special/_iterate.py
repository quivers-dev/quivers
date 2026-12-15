"""The convergence tolerance and failure of the special-function iterations.

The series and continued fractions of the special-function kernels run a
fixed number of steps, or fixed-size chunks of steps, over whole batches, and
check once at the end that every element's last increment is below the
binary64 machine epsilon relative to its sum. An element that has not
converged raises [`NonConvergence`][quivers.special._iterate.NonConvergence]
rather than returning an imprecise value.
"""

from __future__ import annotations

import torch

#: The machine epsilon the iterations converge to, for binary64.
EPSILON = torch.finfo(torch.float64).eps


class NonConvergence(ArithmeticError):
    """A series or continued fraction failed to converge within its bound."""


__all__ = ["EPSILON", "NonConvergence"]
