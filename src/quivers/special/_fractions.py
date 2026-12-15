"""Series and continued fractions evaluated as whole-tensor operations.

A power series whose terms are running products, ``1 + sum_n prod_{k<=n} r_k``,
is one cumulative product and one sum over a ``(batch, steps)`` tensor of
ratios.

A continued fraction

.. math::

    g = b_0 + \\cfrac{a_1}{b_1 + \\cfrac{a_2}{b_2 + \\cdots}}

has the convergents ``g_n = A_n / B_n``, where

.. math::

    \\begin{pmatrix} A_n & A_{n-1} \\\\ B_n & B_{n-1} \\end{pmatrix}
    = \\begin{pmatrix} b_0 & 1 \\\\ 1 & 0 \\end{pmatrix}
      \\prod_{k=1}^{n} \\begin{pmatrix} b_k & 1 \\\\ a_k & 0 \\end{pmatrix},

the three-term recurrence of Wallis written as a product of ``2 x 2``
matrices. The product of ``N = 2^j`` factors is taken as a balanced tree, ``j``
levels of elementwise products over the whole batch, each matrix divided by
its largest entry (a factor that cancels in ``A_n / B_n``) so that nothing
overflows. The convergent at ``3N / 4`` falls out of the tree's last levels
and serves as the convergence check.

So neither form loops over steps in Python: the work is a handful of tensor
operations per level whatever the batch, and autograd differentiates them to
every order.
"""

from __future__ import annotations

import torch

type Matrix = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
"""A batch of ``2 x 2`` matrices as its four entries ``(m00, m01, m10, m11)``."""


def running_product_sum(ratios: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``1 + sum_n prod_{k<=n} r_k`` and its last term.

    Parameters
    ----------
    ratios : torch.Tensor
        Shape ``(..., steps)``: the term ratios ``r_1 .. r_steps``.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        The sum and the last term ``prod_{k<=steps} r_k``, for the
        convergence check.
    """
    terms = torch.cumprod(ratios, dim=-1)
    return 1.0 + terms.sum(dim=-1), terms[..., -1]


def _multiply(left: Matrix, right: Matrix) -> Matrix:
    """The product of two batches of ``2 x 2`` matrices, rescaled.

    Parameters
    ----------
    left, right : Matrix
        The factors.

    Returns
    -------
    Matrix
        ``left @ right`` divided by its largest entry in magnitude.
    """
    p00 = left[0] * right[0] + left[1] * right[2]
    p01 = left[0] * right[1] + left[1] * right[3]
    p10 = left[2] * right[0] + left[3] * right[2]
    p11 = left[2] * right[1] + left[3] * right[3]
    scale = torch.maximum(
        torch.maximum(p00.abs(), p01.abs()), torch.maximum(p10.abs(), p11.abs())
    ).detach()
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    return p00 / scale, p01 / scale, p10 / scale, p11 / scale


def _select(matrix: Matrix, index: slice | int) -> Matrix:
    """Index every entry of a batch of matrices along the last axis.

    Parameters
    ----------
    matrix : Matrix
        The entries.
    index : slice | int
        The index.

    Returns
    -------
    Matrix
        The indexed entries.
    """
    return (
        matrix[0][..., index],
        matrix[1][..., index],
        matrix[2][..., index],
        matrix[3][..., index],
    )


def _tree(factors: Matrix) -> tuple[Matrix, Matrix]:
    """The product of ``2^j`` matrices along the last axis, and of its first three quarters.

    Parameters
    ----------
    factors : Matrix
        Entries of shape ``(..., 2^j)`` with ``j >= 2``.

    Returns
    -------
    tuple[Matrix, Matrix]
        The product of all factors and the product of the first
        three quarters of them.
    """
    current = factors
    while current[0].shape[-1] > 4:
        current = _multiply(
            _select(current, slice(0, None, 2)), _select(current, slice(1, None, 2))
        )
    head = _multiply(_select(current, 0), _select(current, 1))
    prefix = _multiply(head, _select(current, 2))
    return _multiply(prefix, _select(current, 3)), prefix


def continued_fraction(
    start: Matrix, numerators: torch.Tensor, denominators: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, Matrix]:
    """Advance a continued fraction's convergent matrix by ``2^j`` terms.

    Parameters
    ----------
    start : Matrix
        The convergent matrix so far: ``[[b_0, 1], [1, 0]]`` at the start.
    numerators, denominators : torch.Tensor
        Shape ``(..., 2^j)`` with ``j >= 2``: the next partial numerators
        ``a_k`` and denominators ``b_k``.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, Matrix]
        The convergent after all the terms, the convergent after the first
        three quarters of them (for the convergence check), and the advanced
        matrix, to continue from.
    """
    ones = torch.ones_like(numerators)
    zeros = torch.zeros_like(numerators)
    total, prefix = _tree((denominators, ones, numerators, zeros))
    full = _multiply(start, total)
    partial = _multiply(start, prefix)
    return full[0] / full[2], partial[0] / partial[2], full


def fraction_start(lead: torch.Tensor) -> Matrix:
    """The convergent matrix ``[[b_0, 1], [1, 0]]`` of a fraction's leading term.

    Parameters
    ----------
    lead : torch.Tensor
        The leading term ``b_0``.

    Returns
    -------
    Matrix
        The matrix.
    """
    return lead, torch.ones_like(lead), torch.ones_like(lead), torch.zeros_like(lead)


__all__ = [
    "Matrix",
    "continued_fraction",
    "fraction_start",
    "running_product_sum",
]
