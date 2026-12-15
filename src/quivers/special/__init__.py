"""Special functions on batched tensors, differentiable in every argument.

The functions here are the kernels behind the QVR special-function builtins
(``gammainc``, ``betainc``, the Legendre and spherical-harmonic families, the
orthogonal polynomials, the Gauss quadrature rules and the B-spline bases).
Each broadcasts its arguments, runs as batched tensor operations, and has
reverse-mode derivatives; where Torch lacks a derivative (the shapes of the
incomplete gamma and beta functions) the derivative is computed by
propagating Taylor jets through the defining series and continued fractions.
"""

from __future__ import annotations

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

__all__ = [
    "NonConvergence",
    "betainc",
    "betaincc",
    "gammainc",
    "gammaincc",
    "log_betainc",
    "log_betaincc",
    "log_gammainc",
    "log_gammaincc",
]
