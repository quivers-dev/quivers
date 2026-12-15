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

from quivers.special._bsplines import (
    bernstein_basis,
    bspline_basis,
    cyclic_bspline_basis,
    fourier_basis,
    ispline_basis,
    mspline_basis,
    natural_spline_basis,
)
from quivers.special._elementary import (
    finite,
    lgamma1p,
    log1mexp,
    log1pexp,
    log_add,
    log_diff,
    log_sum,
    ndtr,
    xlog1py,
    xlogy,
)
from quivers.special._incomplete import (
    betainc,
    betaincc,
    gammainc,
    gammaincc,
    log_betainc,
    log_betaincc,
    log_gammainc,
    log_gammaincc,
)
from quivers.special._iterate import NonConvergence
from quivers.special._polygamma import polygamma
from quivers.special._polynomials import (
    assoc_legendre,
    assoc_legendre_normalized,
    assoc_legendre_table,
    bernstein,
    chebyshev_t,
    chebyshev_u,
    gegenbauer,
    hermite,
    hermite_e,
    jacobi,
    laguerre,
    legendre,
    legendre_table,
    sph_harm_real,
    sph_harm_real_table,
)
from quivers.special._quadrature import (
    HermiteKind,
    gauss_hermite,
    gauss_jacobi,
    gauss_laguerre,
    gauss_legendre,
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
