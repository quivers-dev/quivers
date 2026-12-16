"""Special functions on batched tensors, differentiable in every argument.

The functions here are the kernels behind the QVR special-function builtins
and the tensor kernels of the ``special`` catalogue:

* the regularized incomplete gamma and beta functions and their logarithms
  (``gammainc``, ``betainc``, ...), differentiable in every argument,
  shapes included;
* ``polygamma`` of any order;
* the log-space helpers ``log_add``, ``log_diff``, ``log_sum``,
  ``log1mexp`` and ``log1pexp``, with ``xlogy``, ``xlog1py``, ``ndtr`` and
  ``finite``;
* the classical orthogonal polynomials (Jacobi, Gegenbauer, Legendre,
  Chebyshev, Hermite, Laguerre), the associated Legendre functions, the
  real spherical harmonics and the Bernstein polynomials, pointwise and as
  whole tables of every degree up to a size;
* Gauss quadrature rules of any order (Gauss-Legendre, Gauss-Hermite,
  generalized Gauss-Laguerre, Gauss-Jacobi) by the Golub-Welsch method;
* B-spline bases of any degree with their derivatives and antiderivatives,
  and the M-spline, I-spline, natural cubic, cyclic, Fourier and Bernstein
  bases.

Each function broadcasts its arguments and runs as batched tensor
operations with a fixed amount of work per element and region, and autograd
differentiates it to every order.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from quivers._positions import elementwise
from quivers.special._bsplines import (
    bernstein_basis as _bernstein_basis,
    bspline_basis as _bspline_basis,
    cyclic_bspline_basis as _cyclic_bspline_basis,
    fourier_basis as _fourier_basis,
    ispline_basis as _ispline_basis,
    mspline_basis as _mspline_basis,
    natural_spline_basis as _natural_spline_basis,
)
from quivers.special._elementary import (
    finite as _finite,
    lgamma1p as _lgamma1p,
    log1mexp as _log1mexp,
    log1pexp as _log1pexp,
    log_add as _log_add,
    log_diff as _log_diff,
    log_sum,
    ndtr as _ndtr,
    xlog1py as _xlog1py,
    xlogy as _xlogy,
)
from quivers.special._incomplete import (
    betainc as _betainc,
    betaincc as _betaincc,
    gammainc as _gammainc,
    gammaincc as _gammaincc,
    log_betainc as _log_betainc,
    log_betaincc as _log_betaincc,
    log_gammainc as _log_gammainc,
    log_gammaincc as _log_gammaincc,
)
from quivers.special._iterate import NonConvergence
from quivers.special._polygamma import polygamma as _polygamma
from quivers.special._polynomials import (
    assoc_legendre as _assoc_legendre,
    assoc_legendre_normalized as _assoc_legendre_normalized,
    assoc_legendre_table as _assoc_legendre_table,
    bernstein as _bernstein,
    chebyshev_t as _chebyshev_t,
    chebyshev_u as _chebyshev_u,
    gegenbauer as _gegenbauer,
    hermite as _hermite,
    hermite_e as _hermite_e,
    jacobi as _jacobi,
    laguerre as _laguerre,
    legendre as _legendre,
    legendre_table as _legendre_table,
    sph_harm_real as _sph_harm_real,
    sph_harm_real_table as _sph_harm_real_table,
)
from quivers.special._quadrature import (
    HermiteKind,
    gauss_hermite as _gauss_hermite,
    gauss_jacobi as _gauss_jacobi,
    gauss_laguerre as _gauss_laguerre,
    gauss_legendre as _gauss_legendre,
)


def _points(
    basis: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor | float
) -> torch.Tensor:
    """Evaluate a basis whose points map entry by entry and whose knots do not.

    Parameters
    ----------
    basis : Callable[[torch.Tensor], torch.Tensor]
        The basis of the points, its knots fixed.
    x : torch.Tensor | float
        The points.

    Returns
    -------
    torch.Tensor
        The basis at every point, a column axis last.
    """
    return elementwise(basis)(
        torch.as_tensor(x, dtype=torch.get_default_dtype())
        if not isinstance(x, torch.Tensor)
        else x
    )


# Each routine maps the entries of its arguments, so over many positions it is
# called once with the position axis leading rather than under the mapping,
# where its convergence checks and region selection could not read values.
assoc_legendre = elementwise(_assoc_legendre)
assoc_legendre_normalized = elementwise(_assoc_legendre_normalized)
assoc_legendre_table = elementwise(_assoc_legendre_table)
bernstein = elementwise(_bernstein)
bernstein_basis = elementwise(_bernstein_basis)
betainc = elementwise(_betainc)
betaincc = elementwise(_betaincc)
chebyshev_t = elementwise(_chebyshev_t)
chebyshev_u = elementwise(_chebyshev_u)
finite = elementwise(_finite)
fourier_basis = elementwise(_fourier_basis)
gammainc = elementwise(_gammainc)
gammaincc = elementwise(_gammaincc)
gauss_hermite = elementwise(_gauss_hermite)
gauss_jacobi = elementwise(_gauss_jacobi)
gauss_laguerre = elementwise(_gauss_laguerre)
gauss_legendre = elementwise(_gauss_legendre)
gegenbauer = elementwise(_gegenbauer)
hermite = elementwise(_hermite)
hermite_e = elementwise(_hermite_e)
jacobi = elementwise(_jacobi)
laguerre = elementwise(_laguerre)
legendre = elementwise(_legendre)
legendre_table = elementwise(_legendre_table)
lgamma1p = elementwise(_lgamma1p)
log1mexp = elementwise(_log1mexp)
log1pexp = elementwise(_log1pexp)
log_add = elementwise(_log_add)
log_betainc = elementwise(_log_betainc)
log_betaincc = elementwise(_log_betaincc)
log_diff = elementwise(_log_diff)
log_gammainc = elementwise(_log_gammainc)
log_gammaincc = elementwise(_log_gammaincc)
ndtr = elementwise(_ndtr)
polygamma = elementwise(_polygamma)
sph_harm_real = elementwise(_sph_harm_real)
sph_harm_real_table = elementwise(_sph_harm_real_table)
xlog1py = elementwise(_xlog1py)
xlogy = elementwise(_xlogy)


def bspline_basis(
    x: torch.Tensor | float,
    knots: torch.Tensor | tuple[float, ...],
    degree: int,
    derivative: int = 0,
) -> torch.Tensor:
    """The B-spline basis at each point; see `quivers.special._bsplines.bspline_basis`.

    The points map entry by entry; the knot vector is one per call.

    Parameters
    ----------
    x : torch.Tensor | float
        Points.
    knots : torch.Tensor | tuple[float, ...]
        The knot vector, shared by every point.
    degree : int
        The degree.
    derivative : int
        The derivative's order, or the antiderivative's when negative.

    Returns
    -------
    torch.Tensor
        ``x.shape + (len(knots) - degree - 1,)``.
    """
    return _points(lambda points: _bspline_basis(points, knots, degree, derivative), x)


def mspline_basis(
    x: torch.Tensor | float, knots: torch.Tensor | tuple[float, ...], degree: int
) -> torch.Tensor:
    """The M-spline basis at each point; see `quivers.special._bsplines.mspline_basis`.

    Parameters
    ----------
    x : torch.Tensor | float
        Points.
    knots : torch.Tensor | tuple[float, ...]
        The knot vector, shared by every point.
    degree : int
        The degree.

    Returns
    -------
    torch.Tensor
        ``x.shape + (len(knots) - degree - 1,)``.
    """
    return _points(lambda points: _mspline_basis(points, knots, degree), x)


def ispline_basis(
    x: torch.Tensor | float, knots: torch.Tensor | tuple[float, ...], degree: int
) -> torch.Tensor:
    """The I-spline basis at each point; see `quivers.special._bsplines.ispline_basis`.

    Parameters
    ----------
    x : torch.Tensor | float
        Points.
    knots : torch.Tensor | tuple[float, ...]
        The knot vector, shared by every point.
    degree : int
        The degree.

    Returns
    -------
    torch.Tensor
        ``x.shape + (len(knots) - degree - 1,)``.
    """
    return _points(lambda points: _ispline_basis(points, knots, degree), x)


def cyclic_bspline_basis(
    x: torch.Tensor | float, knots: torch.Tensor | tuple[float, ...], degree: int
) -> torch.Tensor:
    """The periodic B-spline basis; see `quivers.special._bsplines.cyclic_bspline_basis`.

    Parameters
    ----------
    x : torch.Tensor | float
        Points.
    knots : torch.Tensor | tuple[float, ...]
        The knots, the first and last bounding the period.
    degree : int
        The degree.

    Returns
    -------
    torch.Tensor
        ``x.shape + (len(knots) - 1,)``.
    """
    return _points(lambda points: _cyclic_bspline_basis(points, knots, degree), x)


def natural_spline_basis(
    x: torch.Tensor | float,
    boundary: tuple[float, float],
    interior: torch.Tensor | tuple[float, ...],
    *,
    intercept: bool = False,
) -> torch.Tensor:
    """The natural cubic spline basis; see `quivers.special._bsplines.natural_spline_basis`.

    Parameters
    ----------
    x : torch.Tensor | float
        Points.
    boundary : tuple[float, float]
        The boundary knots.
    interior : torch.Tensor | tuple[float, ...]
        The interior knots, shared by every point.
    intercept : bool
        Whether to keep the column the formula interface drops for the
        intercept.

    Returns
    -------
    torch.Tensor
        ``x.shape + (len(interior) + 1 + intercept,)``.
    """
    return _points(
        lambda points: _natural_spline_basis(
            points, boundary, interior, intercept=intercept
        ),
        x,
    )


__all__ = [
    "HermiteKind",
    "NonConvergence",
    "assoc_legendre",
    "assoc_legendre_normalized",
    "assoc_legendre_table",
    "bernstein",
    "bernstein_basis",
    "betainc",
    "betaincc",
    "bspline_basis",
    "chebyshev_t",
    "chebyshev_u",
    "cyclic_bspline_basis",
    "finite",
    "fourier_basis",
    "gammainc",
    "gammaincc",
    "gauss_hermite",
    "gauss_jacobi",
    "gauss_laguerre",
    "gauss_legendre",
    "gegenbauer",
    "hermite",
    "hermite_e",
    "ispline_basis",
    "jacobi",
    "laguerre",
    "legendre",
    "legendre_table",
    "lgamma1p",
    "log1mexp",
    "log1pexp",
    "log_add",
    "log_betainc",
    "log_betaincc",
    "log_diff",
    "log_gammainc",
    "log_gammaincc",
    "log_sum",
    "mspline_basis",
    "natural_spline_basis",
    "ndtr",
    "polygamma",
    "sph_harm_real",
    "sph_harm_real_table",
    "xlog1py",
    "xlogy",
]
