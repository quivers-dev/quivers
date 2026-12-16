"""The reference backend's samplers and densities beyond the scalar core.

Every family of the semantic registry has a plain-Python sampler and log
density here or in :mod:`quivers.qiec.distributions`, so the reference
machine runs any model end to end and can be held to an independent
oracle. The structured families work on nested tuples: a vector is a
tuple of floats and a matrix a tuple of rows. The small linear algebra
they need, Cholesky factors, triangular solves, and determinants, is
written out here rather than taken from a host library, which is the
point of a reference.
"""

from __future__ import annotations

from quivers.special._exponential_integral import (
    log_scaled_exp1_half_square_float,
)

from collections.abc import Callable, Mapping, Sequence
import heapq
import math
from typing import cast
import random

from quivers.qiec._onion import onion_cholesky_rows
from quivers.qiec._sampling import (
    _log_standard_gamma,
    _dirichlet_weights,
    _binomial_sample as _sample_binomial_count,
    _trial_count,
)
from quivers.qiec._count_mixtures import (
    _negative_binomial_log_mass,
    _poisson as _sample_poisson_count,
    _poisson_log_mass,
    _require_sample_capacity as _require_count_sample_capacity,
    _beta_binomial_log_mass,
    _validate_beta_concentrations,
    _log_gamma_increment,
)
from quivers.qiec.families import FAMILIES, GAUSSIAN_PROCESS_JITTER
from quivers.qiec.host_bijectors import HostBijector, HostPoint
from quivers.qiec.hosted_laws import HostedLaw
from quivers.qiec.reference_support import (
    Density,
    DistributionError,
    Sampler,
    finite_value,
    _integer_observation,
    log_probabilities,
    normal_log_prob,
    probability,
    real_parameter,
    simplex,
    vector_parameter,
    log1p_square,
)

type Vector = tuple[float, ...]
type Matrix = tuple[tuple[float, ...], ...]

#: The relaxation temperature of the concrete Bernoulli and one-hot
#: categorical families when a construction leaves it out.
RELAXATION_TEMPERATURE = 0.5

#: The log of the largest finite float, past which ``exp`` overflows.
_LOG_FLOAT_MAX = math.log(2.0**1023 * (2.0 - 2.0**-52))


def relaxation_temperature(a: Mapping[str, object], family: str) -> float:
    """The temperature a relaxed family is constructed at.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    family : str
        The family, for the diagnostic.

    Returns
    -------
    float
        The ``temperature`` parameter, or the default when absent.

    Raises
    ------
    DistributionError
        If the temperature is not a positive number.
    """
    if "temperature" not in a:
        return RELAXATION_TEMPERATURE
    temperature = real_parameter(a, "temperature", family)
    if not temperature > 0.0:
        raise DistributionError(f"{family} needs a positive temperature")
    return temperature


#: Standard Gauss-Legendre nodes and weights on ``[-1, 1]`` for the
#: horseshoe marginal, mapped to ``[0, 1]`` where they are used.
_HALF_LOG_TWO_PI_CUBED = 0.5 * math.log(2.0 * math.pi**3)


# ---------------------------------------------------------------------------
# scalar helpers


def _logsumexp(values: Sequence[float]) -> float:
    """The log of a sum of exponentials, stable for large magnitudes.

    Parameters
    ----------
    values : Sequence[float]
        The log terms.

    Returns
    -------
    float
        ``log(sum(exp(v)))``, ``-inf`` for no finite term.
    """
    finite = [value for value in values if value != -math.inf]
    if not finite:
        return -math.inf
    peak = max(finite)
    return peak + math.log(sum(math.exp(value - peak) for value in finite))


def _sigmoid(value: float) -> float:
    """The logistic function.

    Parameters
    ----------
    value : float
        The logit.

    Returns
    -------
    float
        ``1 / (1 + exp(-value))``, computed without overflow.
    """
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exponent = math.exp(value)
    return exponent / (1.0 + exponent)


def _log_sigmoid(value: float) -> float:
    """The log of the logistic function.

    Parameters
    ----------
    value : float
        The logit.

    Returns
    -------
    float
        ``log(sigmoid(value))``, computed without overflow.
    """
    if value >= 0:
        return -math.log1p(math.exp(-value))
    return value - math.log1p(math.exp(value))


def _normal_cdf(value: float) -> float:
    """The standard normal distribution function.

    Parameters
    ----------
    value : float
        The point.

    Returns
    -------
    float
        ``P(Z <= value)``.
    """
    return 0.5 * math.erfc(-value / math.sqrt(2.0))


def _normal_icdf(probability_: float) -> float:
    """The standard normal quantile function.

    Parameters
    ----------
    probability_ : float
        A probability strictly between zero and one.

    Returns
    -------
    float
        The point ``z`` with ``P(Z <= z)`` equal to the probability,
        from a rational approximation refined by Newton steps on
        :func:`_normal_cdf`.

    Raises
    ------
    DistributionError
        If the probability is not strictly between zero and one.
    """
    if not 0.0 < probability_ < 1.0:
        raise DistributionError("a normal quantile needs a probability in (0, 1)")
    # Acklam's rational approximation, then Newton refinement.
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    low = 0.02425
    if probability_ < low:
        q = math.sqrt(-2 * math.log(probability_))
        z = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1
        )
    elif probability_ > 1 - low:
        q = math.sqrt(-2 * math.log(1 - probability_))
        z = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1
        )
    else:
        q = probability_ - 0.5
        r = q * q
        z = (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
            * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
        )
    for _ in range(3):
        error = _normal_cdf(z) - probability_
        density = math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
        if density == 0.0:
            break
        z -= error / density
    return z


def _log_beta(a: float, b: float) -> float:
    """The log of the beta function.

    Parameters
    ----------
    a : float
        The first argument.
    b : float
        The second argument.

    Returns
    -------
    float
        ``lgamma(a) + lgamma(b) - lgamma(a + b)``.
    """
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def _log_multivariate_gamma(a: float, dimension: int) -> float:
    """The log of the multivariate gamma function.

    Parameters
    ----------
    a : float
        The argument.
    dimension : int
        The dimension.

    Returns
    -------
    float
        ``log Gamma_d(a)``.
    """
    return dimension * (dimension - 1) / 4 * math.log(math.pi) + sum(
        math.lgamma(a - index / 2) for index in range(dimension)
    )


def _bessel_i0(value: float) -> float:
    """The modified Bessel function of the first kind and order zero.

    Parameters
    ----------
    value : float
        The argument.

    Returns
    -------
    float
        ``I_0(value)``, from its power series, which converges for every
        argument and is summed until a term no longer changes the sum.
    """
    total = 1.0
    term = 1.0
    quarter = value * value / 4.0
    index = 1
    while True:
        term *= quarter / (index * index)
        total += term
        if term < total * 1e-17:
            return total
        index += 1


def _log_bessel_i0(value: float) -> float:
    """The log of the modified Bessel function of order zero.

    Parameters
    ----------
    value : float
        The argument.

    Returns
    -------
    float
        ``log I_0(value)``; the asymptotic expansion carries large
        arguments the series would overflow on.
    """
    magnitude = abs(value)
    if magnitude < 500.0:
        return math.log(_bessel_i0(magnitude))
    # I_0(x) ~ exp(x) / sqrt(2 pi x) * (1 + 1/(8x) + 9/(128 x^2) + ...)
    inverse = 1.0 / magnitude
    correction = 1.0 + inverse / 8.0 + 9.0 * inverse * inverse / 128.0
    return magnitude - 0.5 * math.log(2 * math.pi * magnitude) + math.log(correction)


# ---------------------------------------------------------------------------
# vectors and matrices


def _matrix_parameter(
    arguments: Mapping[str, object], name: str, family: str
) -> Matrix:
    """Read one matrix-valued parameter.

    Parameters
    ----------
    arguments : Mapping[str, object]
        The named parameters.
    name : str
        The parameter wanted.
    family : str
        The family, for the diagnostic.

    Returns
    -------
    Matrix
        The parameter's rows.

    Raises
    ------
    DistributionError
        If the parameter is absent, not a sequence of equal-length rows,
        or holds a non-number.
    """
    try:
        value = arguments[name]
    except KeyError as error:
        raise DistributionError(
            f"reference backend needs parameter {name!r} of {family}"
        ) from error
    return _as_matrix(value, f"parameter {name!r} of {family}")


def _as_vector(value: object, subject: str) -> Vector:
    """Read a host value as a vector.

    Parameters
    ----------
    value : object
        The value.
    subject : str
        What the value is, for the diagnostic.

    Returns
    -------
    Vector
        The components.

    Raises
    ------
    DistributionError
        If the value is not a sequence of numbers.
    """
    if not isinstance(value, Sequence) or isinstance(value, str | bytes):
        raise DistributionError(f"{subject} is not a vector")
    components: list[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int | float):
            raise DistributionError(f"{subject} is not a vector of numbers")
        components.append(float(item))
    return tuple(components)


def _as_matrix(value: object, subject: str) -> Matrix:
    """Read a host value as a matrix.

    Parameters
    ----------
    value : object
        The value.
    subject : str
        What the value is, for the diagnostic.

    Returns
    -------
    Matrix
        The rows.

    Raises
    ------
    DistributionError
        If the value is not a sequence of equal-length vectors.
    """
    if not isinstance(value, Sequence) or isinstance(value, str | bytes):
        raise DistributionError(f"{subject} is not a matrix")
    rows = tuple(_as_vector(row, subject) for row in value)
    if rows and any(len(row) != len(rows[0]) for row in rows):
        raise DistributionError(f"{subject} has rows of different lengths")
    return rows


def _transpose(matrix: Matrix) -> Matrix:
    """Transpose a matrix.

    Parameters
    ----------
    matrix : Matrix
        The rows.

    Returns
    -------
    Matrix
        The columns as rows.
    """
    if not matrix:
        return ()
    return tuple(
        tuple(matrix[row][column] for row in range(len(matrix)))
        for column in range(len(matrix[0]))
    )


def _matmul(left: Matrix, right: Matrix) -> Matrix:
    """Multiply two matrices.

    Parameters
    ----------
    left : Matrix
        The left factor.
    right : Matrix
        The right factor.

    Returns
    -------
    Matrix
        The product.

    Raises
    ------
    DistributionError
        If the inner dimensions differ.
    """
    if left and right and len(left[0]) != len(right):
        raise DistributionError("matrix product of incompatible shapes")
    columns = _transpose(right)
    return tuple(
        tuple(
            math.fsum(a * b for a, b in zip(row, column, strict=True))
            for column in columns
        )
        for row in left
    )


def _matvec(matrix: Matrix, vector: Vector) -> Vector:
    """Apply a matrix to a vector.

    Parameters
    ----------
    matrix : Matrix
        The rows.
    vector : Vector
        The vector.

    Returns
    -------
    Vector
        The product.

    Raises
    ------
    DistributionError
        If the widths differ.
    """
    if matrix and len(matrix[0]) != len(vector):
        raise DistributionError("matrix applied to a vector of the wrong length")
    return tuple(
        math.fsum(a * b for a, b in zip(row, vector, strict=True)) for row in matrix
    )


def _cholesky(matrix: Matrix, subject: str) -> Matrix:
    """The lower Cholesky factor of a symmetric positive definite matrix.

    Parameters
    ----------
    matrix : Matrix
        The matrix.
    subject : str
        What the matrix is, for the diagnostic.

    Returns
    -------
    Matrix
        The lower triangular ``L`` with ``L L^T`` the matrix.

    Raises
    ------
    DistributionError
        If the matrix is not square or not positive definite.
    """
    size = len(matrix)
    if any(len(row) != size for row in matrix):
        raise DistributionError(f"{subject} is not square")
    if any(
        not math.isclose(matrix[i][j], matrix[j][i], rel_tol=1e-5, abs_tol=1e-6)
        for i in range(size)
        for j in range(i)
    ):
        raise DistributionError(f"{subject} is not symmetric")
    factor = [[0.0] * size for _ in range(size)]
    for i in range(size):
        for j in range(i + 1):
            total = matrix[i][j] - math.fsum(
                factor[i][k] * factor[j][k] for k in range(j)
            )
            if i == j:
                if total <= 0.0:
                    raise DistributionError(f"{subject} is not positive definite")
                factor[i][j] = math.sqrt(total)
            else:
                factor[i][j] = total / factor[j][j]
    return tuple(tuple(row) for row in factor)


def _solve_lower(factor: Matrix, vector: Vector) -> Vector:
    """Solve ``L x = b`` for lower triangular ``L``.

    Parameters
    ----------
    factor : Matrix
        The lower triangular matrix.
    vector : Vector
        The right-hand side.

    Returns
    -------
    Vector
        The solution.
    """
    solution: list[float] = []
    for i, row in enumerate(factor):
        total = vector[i] - math.fsum(row[k] * solution[k] for k in range(i))
        solution.append(total / row[i])
    return tuple(solution)


def _solve_upper(factor: Matrix, vector: Vector) -> Vector:
    """Solve ``U x = b`` for upper triangular ``U``.

    Parameters
    ----------
    factor : Matrix
        The upper triangular matrix.
    vector : Vector
        The right-hand side.

    Returns
    -------
    Vector
        The solution.
    """
    size = len(factor)
    solution = [0.0] * size
    for i in range(size - 1, -1, -1):
        total = vector[i] - math.fsum(
            factor[i][k] * solution[k] for k in range(i + 1, size)
        )
        solution[i] = total / factor[i][i]
    return tuple(solution)


def _spd_solve(factor: Matrix, vector: Vector) -> Vector:
    """Solve ``A x = b`` given the lower Cholesky factor of ``A``.

    Parameters
    ----------
    factor : Matrix
        The lower Cholesky factor.
    vector : Vector
        The right-hand side.

    Returns
    -------
    Vector
        The solution.
    """
    return _solve_upper(_transpose(factor), _solve_lower(factor, vector))


def _spd_inverse(factor: Matrix) -> Matrix:
    """Invert a symmetric positive definite matrix from its Cholesky factor.

    Parameters
    ----------
    factor : Matrix
        The lower Cholesky factor.

    Returns
    -------
    Matrix
        The inverse.
    """
    size = len(factor)
    columns = [
        _spd_solve(factor, tuple(1.0 if i == j else 0.0 for i in range(size)))
        for j in range(size)
    ]
    return _transpose(tuple(columns))


def _log_det_from_cholesky(factor: Matrix) -> float:
    """The log determinant of ``L L^T`` from its Cholesky factor.

    Parameters
    ----------
    factor : Matrix
        The lower Cholesky factor.

    Returns
    -------
    float
        ``2 * sum(log(diag(L)))``.
    """
    return 2.0 * math.fsum(math.log(factor[i][i]) for i in range(len(factor)))


def _trace(matrix: Matrix) -> float:
    """The trace of a square matrix.

    Parameters
    ----------
    matrix : Matrix
        The matrix.

    Returns
    -------
    float
        The sum of the diagonal.
    """
    return math.fsum(matrix[i][i] for i in range(len(matrix)))


def _mvn_log_prob(point: Vector, loc: Vector, factor: Matrix) -> float:
    """The multivariate normal log density from a Cholesky factor.

    Parameters
    ----------
    point : Vector
        The point.
    loc : Vector
        The mean.
    factor : Matrix
        The lower Cholesky factor of the covariance.

    Returns
    -------
    float
        The log density.

    Raises
    ------
    DistributionError
        If the point's length differs from the mean's.
    """
    if len(point) != len(loc):
        raise DistributionError("a multivariate normal is scored at the wrong length")
    residual = tuple(a - b for a, b in zip(point, loc, strict=True))
    whitened = _solve_lower(factor, residual)
    return (
        -0.5 * math.fsum(item * item for item in whitened)
        - 0.5 * _log_det_from_cholesky(factor)
        - 0.5 * len(loc) * math.log(2 * math.pi)
    )


def _draw_mvn(loc: Vector, factor: Matrix, rng: random.Random) -> Vector:
    """Draw from a multivariate normal through its Cholesky factor.

    Parameters
    ----------
    loc : Vector
        The mean.
    factor : Matrix
        The lower Cholesky factor of the covariance.
    rng : random.Random
        The generator.

    Returns
    -------
    Vector
        The draw.
    """
    noise = tuple(rng.gauss(0.0, 1.0) for _ in loc)
    return tuple(a + b for a, b in zip(loc, _matvec(factor, noise), strict=True))


def _covariance_factor(arguments: Mapping[str, object], family: str) -> Matrix:
    """The Cholesky factor of a covariance given in any of three forms.

    Parameters
    ----------
    arguments : Mapping[str, object]
        The named parameters, holding ``covariance_matrix``,
        ``precision_matrix``, or ``scale_tril``.
    family : str
        The family, for the diagnostic.

    Returns
    -------
    Matrix
        The lower Cholesky factor of the covariance.

    Raises
    ------
    DistributionError
        If none of the three is supplied.
    """
    if "scale_tril" in arguments:
        return _matrix_parameter(arguments, "scale_tril", family)
    if "covariance_matrix" in arguments:
        return _cholesky(
            _matrix_parameter(arguments, "covariance_matrix", family),
            f"covariance of {family}",
        )
    if "precision_matrix" in arguments:
        precision = _matrix_parameter(arguments, "precision_matrix", family)
        covariance = _spd_inverse(_cholesky(precision, f"precision of {family}"))
        return _cholesky(covariance, f"covariance of {family}")
    raise DistributionError(
        f"{family} needs covariance_matrix, precision_matrix, or scale_tril"
    )


#: Kronrod nodes on [-1, 1] of the 7-point Gauss, 15-point Kronrod pair, the
#: centre last; the odd-indexed nodes and the centre are the Gauss nodes.
_KRONROD_NODES = (
    0.991455371120812639206854697526329,
    0.949107912342758524526189684047851,
    0.864864423359769072789712788640926,
    0.741531185599394439863864773280788,
    0.586087235467691130294144845693013,
    0.405845151377397166906606412076961,
    0.207784955007898467600689403773245,
    0.0,
)
_KRONROD_WEIGHTS = (
    0.022935322010529224963732008058970,
    0.063092092629978553290700663189204,
    0.104790010322250183839876322541518,
    0.140653259715525918745189590510238,
    0.169004726639267902826583426598550,
    0.190350578064785409913256402421014,
    0.204432940075298892414161999234649,
    0.209482141084727828012999174891714,
)
#: Gauss weights of the nodes 1, 3, 5 and of the centre.
_GAUSS_WEIGHTS = (
    0.129484966168869693270611432679082,
    0.279705391489276667901467771423780,
    0.381830050505118944950369775488975,
    0.417959183673469387755102040816327,
)
#: The integral is returned once its error bound is below half an ulp of it.
_QUADRATURE_RELATIVE = 2.0**-53
#: A panel whose Kronrod and Gauss estimates differ by no more than rounding
#: of its absolute integral is resolved: its Kronrod value is accurate to
#: rounding, since the Kronrod rule is exact to a higher degree.
_QUADRATURE_ROUNDOFF = 50 * 2.0**-52
#: Panels the global subdivision may create before it refuses.
_QUADRATURE_PANELS = 20000


def _integrate(density: Callable[[float], float], low: float, high: float) -> float:
    """Integrate a density over an interval, either end possibly infinite.

    Parameters
    ----------
    density : Callable[[float], float]
        The integrand.
    low : float
        The lower end.
    high : float
        The upper end.

    Returns
    -------
    float
        The integral to Float64 rounding, by globally adaptive
        Gauss-Kronrod quadrature; an infinite end is mapped onto a finite
        one by ``x = c + t / (1 - t)``.

    Raises
    ------
    DistributionError
        If the quadrature cannot certify the integral to Float64 rounding.
    """
    if low >= high:
        return 0.0
    if math.isinf(low) and math.isinf(high):

        def mapped_both(t: float) -> float:
            """The integrand over ``(-1, 1)`` standing for the real line.

            Parameters
            ----------
            t : float
                The mapped coordinate.

            Returns
            -------
            float
                The density at ``t / (1 - t^2)`` times the map's
                derivative, zero at the ends.
            """
            if abs(t) >= 1.0:
                return 0.0
            square = t * t
            return density(t / (1.0 - square)) * (1.0 + square) / (1.0 - square) ** 2

        return _adaptive_kronrod(mapped_both, -1.0, 1.0)
    if math.isinf(high):

        def mapped_high(t: float) -> float:
            """The integrand over ``[0, 1)`` standing for ``[low, inf)``.

            Parameters
            ----------
            t : float
                The mapped coordinate.

            Returns
            -------
            float
                The density at ``low + t / (1 - t)`` times the map's
                derivative, zero at the far end.
            """
            if t >= 1.0:
                return 0.0
            return density(low + t / (1.0 - t)) / (1.0 - t) ** 2

        return _adaptive_kronrod(mapped_high, 0.0, 1.0)
    if math.isinf(low):

        def mapped_low(t: float) -> float:
            """The integrand over ``[0, 1)`` standing for ``(-inf, high]``.

            Parameters
            ----------
            t : float
                The mapped coordinate.

            Returns
            -------
            float
                The density at ``high - t / (1 - t)`` times the map's
                derivative, zero at the far end.
            """
            if t >= 1.0:
                return 0.0
            return density(high - t / (1.0 - t)) / (1.0 - t) ** 2

        return _adaptive_kronrod(mapped_low, 0.0, 1.0)
    return _adaptive_kronrod(density, low, high)


def _kronrod_panel(
    function: Callable[[float], float], low: float, high: float
) -> tuple[float, float, float]:
    """Apply the 7-point Gauss and 15-point Kronrod rules to one panel.

    Parameters
    ----------
    function : Callable[[float], float]
        The integrand.
    low : float
        The panel's lower end.
    high : float
        The panel's upper end.

    Returns
    -------
    tuple[float, float, float]
        The Kronrod estimate, the bound ``|Kronrod - Gauss|`` on its
        error, and the Kronrod estimate of the integral of ``|function|``.
    """
    centre = 0.5 * (low + high)
    half = 0.5 * (high - low)
    middle = function(centre)
    kronrod = _KRONROD_WEIGHTS[7] * middle
    gauss = _GAUSS_WEIGHTS[3] * middle
    absolute = _KRONROD_WEIGHTS[7] * abs(middle)
    for index in range(7):
        offset = half * _KRONROD_NODES[index]
        left, right = function(centre - offset), function(centre + offset)
        kronrod += _KRONROD_WEIGHTS[index] * (left + right)
        absolute += _KRONROD_WEIGHTS[index] * (abs(left) + abs(right))
        if index % 2 == 1:
            gauss += _GAUSS_WEIGHTS[index // 2] * (left + right)
    return kronrod * half, abs((kronrod - gauss) * half), absolute * abs(half)


def _adaptive_kronrod(
    function: Callable[[float], float], low: float, high: float
) -> float:
    """Integrate over a finite interval to Float64 rounding.

    The panel with the largest error bound is bisected until the bounds
    sum to less than half an ulp of the integral, or until the largest
    bound is at the rounding level of its panel, where every panel's
    Kronrod value is accurate to rounding.

    Parameters
    ----------
    function : Callable[[float], float]
        The integrand.
    low : float
        The lower end.
    high : float
        The upper end.

    Returns
    -------
    float
        The integral.

    Raises
    ------
    DistributionError
        If a panel cannot be bisected further or the panel budget is
        exhausted before the integral is certified.
    """
    value, error, absolute = _kronrod_panel(function, low, high)
    panels = [(-error, low, high, value, absolute)]
    total, total_error = value, error
    for _ in range(_QUADRATURE_PANELS):
        if total_error <= _QUADRATURE_RELATIVE * abs(total):
            # Confirm on exactly rounded sums before accepting.
            total = math.fsum(panel[3] for panel in panels)
            total_error = math.fsum(-panel[0] for panel in panels)
            if total_error <= _QUADRATURE_RELATIVE * abs(total):
                return total
        negative_error, a, b, value, absolute = panels[0]
        if -negative_error <= _QUADRATURE_ROUNDOFF * absolute:
            return math.fsum(panel[3] for panel in panels)
        heapq.heappop(panels)
        middle = 0.5 * (a + b)
        if not a < middle < b:
            raise DistributionError(
                "reference quadrature cannot bisect a panel further"
            )
        left = _kronrod_panel(function, a, middle)
        right = _kronrod_panel(function, middle, b)
        heapq.heappush(panels, (-left[1], a, middle, left[0], left[2]))
        heapq.heappush(panels, (-right[1], middle, b, right[0], right[2]))
        total += left[0] + right[0] - value
        total_error += left[1] + right[1] + negative_error
    raise DistributionError(
        "reference quadrature could not certify an interval mass to Float64 "
        f"rounding within {_QUADRATURE_PANELS} panels"
    )


# ---------------------------------------------------------------------------
# nested sampleables


def _sampleable(arguments: Mapping[str, object], name: str, family: str) -> object:
    """Read a nested distribution parameter.

    Parameters
    ----------
    arguments : Mapping[str, object]
        The named parameters.
    name : str
        The parameter wanted.
    family : str
        The family, for the diagnostic.

    Returns
    -------
    object
        The nested distribution, which offers ``log_prob`` and ``sample``.

    Raises
    ------
    DistributionError
        If the parameter is absent or offers no density.
    """
    try:
        value = arguments[name]
    except KeyError as error:
        raise DistributionError(
            f"reference backend needs parameter {name!r} of {family}"
        ) from error
    if not callable(getattr(value, "log_prob", None)) or not callable(
        getattr(value, "sample", None)
    ):
        raise DistributionError(f"parameter {name!r} of {family} is not a distribution")
    return value


def _components(arguments: Mapping[str, object], family: str) -> tuple[object, ...]:
    """The components of a mixture, one distribution each.

    Parameters
    ----------
    arguments : Mapping[str, object]
        The family's named parameters, whose ``component`` is either a
        distribution plated over the mixture axis or a tuple of
        distributions.
    family : str
        The family, for the diagnostic.

    Returns
    -------
    tuple[object, ...]
        The components, each offering ``log_prob``, ``sample``, and
        ``log_mass``.

    Raises
    ------
    DistributionError
        If the parameter is absent, a plated distribution has no batch
        axis to index, or an entry of the tuple is not a distribution.
    """
    try:
        component = arguments["component"]
    except KeyError as error:
        raise DistributionError(
            f"reference backend needs parameter 'component' of {family}"
        ) from error
    if isinstance(component, tuple):
        for item in component:
            if not callable(getattr(item, "log_prob", None)):
                raise DistributionError(
                    f"a component of {family} is not a distribution"
                )
        return component
    batch = getattr(component, "batch", ())
    at = getattr(component, "at", None)
    if not batch or not callable(at):
        raise DistributionError(
            f"the component of {family} must be plated over the mixture axis or "
            "be a vector of distributions"
        )
    return tuple(at((index,)) for index in range(int(batch[0])))


def _log_mass_of(distribution: object) -> float:
    """The log mass of a nested distribution.

    Parameters
    ----------
    distribution : object
        The distribution.

    Returns
    -------
    float
        Its ``log_mass``, zero for a distribution that offers none, which
        is a probability measure.
    """
    log_mass = getattr(distribution, "log_mass", None)
    if callable(log_mass):
        return float(log_mass())
    return 0.0


# ---------------------------------------------------------------------------
# scalar continuous families


def _logitnormal_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Draw one value from ``LogitNormal``.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    rng : random.Random
        The generator to draw from.

    Returns
    -------
    object
        The drawn value.
    """
    return _sigmoid(
        rng.gauss(
            real_parameter(a, "loc", "LogitNormal"),
            real_parameter(a, "scale", "LogitNormal"),
        )
    )


def _logitnormal_density(a: Mapping[str, object], value: object) -> float:
    """The log density of ``LogitNormal`` at a point.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    value : object
        The point evaluated.

    Returns
    -------
    float
        The log density, ``-inf`` outside the open unit interval.
    """
    point = finite_value(value, "LogitNormal")
    if not 0.0 < point < 1.0:
        return -math.inf
    logit = math.log(point) - math.log1p(-point)
    return (
        normal_log_prob(
            logit,
            real_parameter(a, "loc", "LogitNormal"),
            real_parameter(a, "scale", "LogitNormal"),
        )
        - math.log(point)
        - math.log1p(-point)
    )


def _positive_parameter(a: Mapping[str, object], name: str, family: str) -> float:
    """A parameter that must be a positive number.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    name : str
        The parameter.
    family : str
        The family, for the diagnostic.

    Returns
    -------
    float
        The parameter's value.

    Raises
    ------
    DistributionError
        If the value is not a positive number.
    """
    value = real_parameter(a, name, family)
    if not value > 0.0:
        raise DistributionError(f"{family} needs a positive {name}, got {value!r}")
    return value


def _loggamma_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Draw one value from ``LogGamma``, the log of a Gamma variable.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    rng : random.Random
        The generator to draw from.

    Returns
    -------
    object
        The drawn value.
    """
    shape = _positive_parameter(a, "concentration", "LogGamma")
    rate = _positive_parameter(a, "rate", "LogGamma")
    return _log_standard_gamma(shape, rng) - math.log(rate)


def _loggamma_density(a: Mapping[str, object], value: object) -> float:
    """The log density of ``LogGamma`` at a point of the real line.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    value : object
        The point evaluated.

    Returns
    -------
    float
        ``a (log r + y) - r exp(y) - lgamma(a)``, ``-inf`` where
        ``r exp(y)`` exceeds the largest float.
    """
    point = finite_value(value, "LogGamma")
    shape = _positive_parameter(a, "concentration", "LogGamma")
    rate = _positive_parameter(a, "rate", "LogGamma")
    exponent = point + math.log(rate)
    if exponent > _LOG_FLOAT_MAX:
        return -math.inf
    return shape * exponent - math.exp(exponent) - math.lgamma(shape)


def _logitbeta_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Draw one value from ``LogitBeta``, the logit of a Beta variable.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    rng : random.Random
        The generator to draw from.

    Returns
    -------
    object
        The drawn value, a difference of two log-Gamma draws.
    """
    first = _positive_parameter(a, "concentration1", "LogitBeta")
    second = _positive_parameter(a, "concentration0", "LogitBeta")
    return _log_standard_gamma(first, rng) - _log_standard_gamma(second, rng)


def _logitbeta_density(a: Mapping[str, object], value: object) -> float:
    """The log density of ``LogitBeta`` at a point of the real line.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    value : object
        The point evaluated.

    Returns
    -------
    float
        ``a logsigmoid(x) + b logsigmoid(-x) - log B(a, b)``.
    """
    point = finite_value(value, "LogitBeta")
    first = _positive_parameter(a, "concentration1", "LogitBeta")
    second = _positive_parameter(a, "concentration0", "LogitBeta")
    return (
        first * _log_sigmoid(point)
        + second * _log_sigmoid(-point)
        - math.lgamma(first)
        - math.lgamma(second)
        + math.lgamma(first + second)
    )


def _truncatednormal_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Draw one value from ``TruncatedNormal`` by inverting its distribution function.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    rng : random.Random
        The generator to draw from.

    Returns
    -------
    object
        The drawn value.
    """
    loc = real_parameter(a, "loc", "TruncatedNormal")
    scale = real_parameter(a, "scale", "TruncatedNormal")
    low = real_parameter(a, "low", "TruncatedNormal")
    high = real_parameter(a, "high", "TruncatedNormal")
    lower = _normal_cdf((low - loc) / scale)
    upper = _normal_cdf((high - loc) / scale)
    probability_ = lower + rng.random() * (upper - lower)
    probability_ = min(max(probability_, 1e-300), 1.0 - 1e-16)
    return loc + scale * _normal_icdf(probability_)


def _truncatednormal_density(a: Mapping[str, object], value: object) -> float:
    """The log density of ``TruncatedNormal`` at a point.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    value : object
        The point evaluated.

    Returns
    -------
    float
        The log density, ``-inf`` outside ``[low, high]``.
    """
    point = finite_value(value, "TruncatedNormal")
    loc = real_parameter(a, "loc", "TruncatedNormal")
    scale = real_parameter(a, "scale", "TruncatedNormal")
    low = real_parameter(a, "low", "TruncatedNormal")
    high = real_parameter(a, "high", "TruncatedNormal")
    if not low <= point <= high:
        return -math.inf
    mass = _normal_cdf((high - loc) / scale) - _normal_cdf((low - loc) / scale)
    return normal_log_prob(point, loc, scale) - math.log(mass)


def _gumbel_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Draw one value from ``Gumbel``.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    rng : random.Random
        The generator to draw from.

    Returns
    -------
    object
        The drawn value.
    """
    uniform = rng.random()
    while uniform <= 0.0:
        uniform = rng.random()
    return real_parameter(a, "loc", "Gumbel") - real_parameter(
        a, "scale", "Gumbel"
    ) * math.log(-math.log(uniform))


def _gumbel_density(a: Mapping[str, object], value: object) -> float:
    """The log density of ``Gumbel`` at a point.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    value : object
        The point evaluated.

    Returns
    -------
    float
        The log density.
    """
    scale = real_parameter(a, "scale", "Gumbel")
    z = (finite_value(value, "Gumbel") - real_parameter(a, "loc", "Gumbel")) / scale
    if -z > _LOG_FLOAT_MAX:
        # exp(-z) exceeds the largest float: the log density is -inf.
        return -math.inf
    return -(z + math.exp(-z)) - math.log(scale)


def _chi2_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Draw one value from ``Chi2``.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    rng : random.Random
        The generator to draw from.

    Returns
    -------
    object
        The drawn value.
    """
    return rng.gammavariate(real_parameter(a, "df", "Chi2") / 2.0, 2.0)


def _chi2_density(a: Mapping[str, object], value: object) -> float:
    """The log density of ``Chi2`` at a point.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    value : object
        The point evaluated.

    Returns
    -------
    float
        The log density, ``-inf`` outside the positive reals.
    """
    point = finite_value(value, "Chi2")
    half = real_parameter(a, "df", "Chi2") / 2.0
    if point <= 0.0:
        return -math.inf
    return (
        (half - 1) * math.log(point)
        - point / 2
        - half * math.log(2)
        - math.lgamma(half)
    )


def _halfcauchy_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Draw one value from ``HalfCauchy``.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    rng : random.Random
        The generator to draw from.

    Returns
    -------
    object
        The drawn value.
    """
    return abs(
        real_parameter(a, "scale", "HalfCauchy")
        * math.tan(math.pi * (rng.random() - 0.5))
    )


def _halfcauchy_density(a: Mapping[str, object], value: object) -> float:
    """The log density of ``HalfCauchy`` at a point.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    value : object
        The point evaluated.

    Returns
    -------
    float
        The log density, ``-inf`` below zero.
    """
    point = finite_value(value, "HalfCauchy")
    scale = real_parameter(a, "scale", "HalfCauchy")
    if point < 0.0:
        return -math.inf
    return math.log(2.0 / (math.pi * scale)) - log1p_square(point / scale)


def _inversegamma_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Draw one value from ``InverseGamma``.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    rng : random.Random
        The generator to draw from.

    Returns
    -------
    object
        The drawn value.
    """
    return 1.0 / rng.gammavariate(
        real_parameter(a, "concentration", "InverseGamma"),
        1.0 / real_parameter(a, "rate", "InverseGamma"),
    )


def _inversegamma_density(a: Mapping[str, object], value: object) -> float:
    """The log density of ``InverseGamma`` at a point.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    value : object
        The point evaluated.

    Returns
    -------
    float
        The log density, ``-inf`` outside the positive reals.
    """
    point = finite_value(value, "InverseGamma")
    concentration = real_parameter(a, "concentration", "InverseGamma")
    rate = real_parameter(a, "rate", "InverseGamma")
    if point <= 0.0:
        return -math.inf
    return (
        concentration * math.log(rate)
        - math.lgamma(concentration)
        - (concentration + 1) * math.log(point)
        - rate / point
    )


def _weibull_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Draw one value from ``Weibull``.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    rng : random.Random
        The generator to draw from.

    Returns
    -------
    object
        The drawn value.
    """
    return rng.weibullvariate(
        real_parameter(a, "scale", "Weibull"),
        real_parameter(a, "concentration", "Weibull"),
    )


def _weibull_density(a: Mapping[str, object], value: object) -> float:
    """The log density of ``Weibull`` at a point.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    value : object
        The point evaluated.

    Returns
    -------
    float
        The log density, ``-inf`` outside the positive reals.
    """
    point = finite_value(value, "Weibull")
    scale = real_parameter(a, "scale", "Weibull")
    shape = real_parameter(a, "concentration", "Weibull")
    if point <= 0.0:
        return -math.inf
    if shape * (math.log(point) - math.log(scale)) > _LOG_FLOAT_MAX:
        # (point / scale)^shape exceeds the largest float: the log density is -inf.
        return -math.inf
    return (
        math.log(shape)
        - math.log(scale)
        + (shape - 1) * (math.log(point) - math.log(scale))
        - (point / scale) ** shape
    )


def _pareto_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Draw one value from ``Pareto``.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    rng : random.Random
        The generator to draw from.

    Returns
    -------
    object
        The drawn value.
    """
    return real_parameter(a, "scale", "Pareto") * rng.paretovariate(
        real_parameter(a, "alpha", "Pareto")
    )


def _pareto_density(a: Mapping[str, object], value: object) -> float:
    """The log density of ``Pareto`` at a point.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    value : object
        The point evaluated.

    Returns
    -------
    float
        The log density, ``-inf`` below the scale.
    """
    point = finite_value(value, "Pareto")
    alpha = real_parameter(a, "alpha", "Pareto")
    scale = real_parameter(a, "scale", "Pareto")
    if point < scale:
        return -math.inf
    return math.log(alpha) + alpha * math.log(scale) - (alpha + 1) * math.log(point)


def _kumaraswamy_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Draw one value from ``Kumaraswamy`` by inverting its distribution function.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    rng : random.Random
        The generator to draw from.

    Returns
    -------
    object
        The drawn value.
    """
    first = real_parameter(a, "concentration1", "Kumaraswamy")
    second = real_parameter(a, "concentration0", "Kumaraswamy")
    return (1.0 - (1.0 - rng.random()) ** (1.0 / second)) ** (1.0 / first)


def _kumaraswamy_density(a: Mapping[str, object], value: object) -> float:
    """The log density of ``Kumaraswamy`` at a point.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    value : object
        The point evaluated.

    Returns
    -------
    float
        The log density, ``-inf`` outside the open unit interval.
    """
    point = finite_value(value, "Kumaraswamy")
    first = real_parameter(a, "concentration1", "Kumaraswamy")
    second = real_parameter(a, "concentration0", "Kumaraswamy")
    if not 0.0 < point < 1.0:
        return -math.inf
    return (
        math.log(first)
        + math.log(second)
        + (first - 1) * math.log(point)
        + (second - 1) * math.log1p(-(point**first))
    )


def _continuousbernoulli_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Draw one value from ``ContinuousBernoulli`` by inverting its distribution function.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    rng : random.Random
        The generator to draw from.

    Returns
    -------
    object
        The drawn value.
    """
    uniform = rng.random()
    if "logits" in a:
        logit = real_parameter(a, "logits", "ContinuousBernoulli")
        if abs(logit) < 4e-3:
            return uniform
        # With ``lambda = sigmoid(l)``, ``(2 lambda - 1) / (1 - lambda)`` is
        # ``expm1(l)``, so the inverse distribution function needs no
        # probability that could round to zero or one.
        if logit > 0.0:
            # ``log1p(expm1(l) u) = l + log(u + (1 - u) exp(-l))``, which
            # does not overflow at a large logit.
            return (logit + math.log(uniform + (1.0 - uniform) * math.exp(-logit))) / (
                logit
            )
        return math.log1p(math.expm1(logit) * uniform) / logit
    lam = probability(a, "ContinuousBernoulli")
    if abs(lam - 0.5) < 1e-3:
        return uniform
    return math.log1p((2 * lam - 1) * uniform / (1 - lam)) / (
        math.log(lam) - math.log1p(-lam)
    )


def _continuousbernoulli_density(a: Mapping[str, object], value: object) -> float:
    """The log density of ``ContinuousBernoulli`` at a point.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    value : object
        The point evaluated.

    Returns
    -------
    float
        The log density, ``-inf`` outside the closed unit interval. The
        normalizer is ``2 atanh(1 - 2 lambda) / (1 - 2 lambda)`` away from
        one half, where its limit is two; near one half a Taylor
        expansion of the same function replaces the quotient. From
        ``logits`` the same normalizer is ``l / tanh(l / 2)`` and the
        endpoint masses are ``log sigmoid(l)`` and ``log sigmoid(-l)``,
        so no probability is formed that could round to zero or one.
    """
    point = finite_value(value, "ContinuousBernoulli")
    if not 0.0 <= point <= 1.0:
        return -math.inf
    if "logits" in a:
        logit = real_parameter(a, "logits", "ContinuousBernoulli")
        magnitude = abs(logit)
        if magnitude < 0.1:
            square = logit * logit
            log_normalizer = math.log(2.0) + math.log1p(
                square / 12.0 - square * square / 720.0
            )
        else:
            log_normalizer = math.log(magnitude) - math.log(math.tanh(magnitude / 2.0))
        return (
            point * _log_sigmoid(logit)
            + (1.0 - point) * _log_sigmoid(-logit)
            + log_normalizer
        )
    lam = probability(a, "ContinuousBernoulli")
    shift = 1.0 - 2.0 * lam
    if abs(shift) < 1e-3:
        log_normalizer = math.log(2.0) + math.log1p(shift * shift / 3 + shift**4 / 5)
    else:
        log_normalizer = math.log(2.0 * math.atanh(shift) / shift)
    return point * math.log(lam) + (1.0 - point) * math.log1p(-lam) + log_normalizer


def _fishersnedecor_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Draw one value from ``FisherSnedecor``.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    rng : random.Random
        The generator to draw from.

    Returns
    -------
    object
        The drawn value.
    """
    df1 = real_parameter(a, "df1", "FisherSnedecor")
    df2 = real_parameter(a, "df2", "FisherSnedecor")
    first = rng.gammavariate(df1 / 2.0, 2.0) / df1
    second = rng.gammavariate(df2 / 2.0, 2.0) / df2
    return first / second


def _fishersnedecor_density(a: Mapping[str, object], value: object) -> float:
    """The log density of ``FisherSnedecor`` at a point.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    value : object
        The point evaluated.

    Returns
    -------
    float
        The log density, ``-inf`` outside the positive reals.
    """
    point = finite_value(value, "FisherSnedecor")
    df1 = real_parameter(a, "df1", "FisherSnedecor")
    df2 = real_parameter(a, "df2", "FisherSnedecor")
    if point <= 0.0:
        return -math.inf
    return (
        0.5 * (df1 * math.log(df1) + df2 * math.log(df2))
        + (df1 / 2 - 1) * math.log(point)
        - (df1 + df2) / 2 * math.log(df2 + df1 * point)
        - _log_beta(df1 / 2, df2 / 2)
    )


def _relaxedbernoulli_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Draw one value from ``RelaxedBernoulli``.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    rng : random.Random
        The generator to draw from.

    Returns
    -------
    object
        The drawn value: a logistic draw shifted by the logit and divided
        by the temperature, pushed through the logistic function.
    """
    lam = probability(a, "RelaxedBernoulli")
    uniform = rng.random()
    while uniform <= 0.0 or uniform >= 1.0:
        uniform = rng.random()
    logit = math.log(lam) - math.log1p(-lam)
    noise = math.log(uniform) - math.log1p(-uniform)
    return _sigmoid((logit + noise) / relaxation_temperature(a, "RelaxedBernoulli"))


def _relaxedbernoulli_density(a: Mapping[str, object], value: object) -> float:
    """The log density of ``RelaxedBernoulli`` at a point.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    value : object
        The point evaluated.

    Returns
    -------
    float
        The log density, ``-inf`` outside the open unit interval: the
        logistic-relaxed density at the point's logit, less the log
        derivative of the logistic map.
    """
    point = finite_value(value, "RelaxedBernoulli")
    lam = probability(a, "RelaxedBernoulli")
    if not 0.0 < point < 1.0:
        return -math.inf
    temperature = relaxation_temperature(a, "RelaxedBernoulli")
    logit = math.log(lam) - math.log1p(-lam)
    y = math.log(point) - math.log1p(-point)
    difference = logit - temperature * y
    log_logistic = (
        math.log(temperature) + difference - 2.0 * math.log1p(math.exp(difference))
        if difference < 0
        else math.log(temperature)
        - difference
        - 2.0 * math.log1p(math.exp(-difference))
    )
    return log_logistic - math.log(point) - math.log1p(-point)


def _logistic_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Draw one value from ``Logistic``.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    rng : random.Random
        The generator to draw from.

    Returns
    -------
    object
        The drawn value.
    """
    uniform = rng.random()
    while uniform <= 0.0 or uniform >= 1.0:
        uniform = rng.random()
    return real_parameter(a, "loc", "Logistic") + real_parameter(
        a, "scale", "Logistic"
    ) * (math.log(uniform) - math.log1p(-uniform))


def _logistic_density(a: Mapping[str, object], value: object) -> float:
    """The log density of ``Logistic`` at a point.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    value : object
        The point evaluated.

    Returns
    -------
    float
        The log density.
    """
    scale = real_parameter(a, "scale", "Logistic")
    z = (finite_value(value, "Logistic") - real_parameter(a, "loc", "Logistic")) / scale
    return -math.log(scale) + _log_sigmoid(z) + _log_sigmoid(-z)


def _halfstudentt_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Draw one value from ``HalfStudentT``.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    rng : random.Random
        The generator to draw from.

    Returns
    -------
    object
        The drawn value.
    """
    df = real_parameter(a, "df", "HalfStudentT")
    scale = real_parameter(a, "scale", "HalfStudentT")
    chi = rng.gammavariate(df / 2.0, 2.0)
    return abs(scale * rng.gauss(0.0, 1.0) / math.sqrt(chi / df))


def _halfstudentt_density(a: Mapping[str, object], value: object) -> float:
    """The log density of ``HalfStudentT`` at a point.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    value : object
        The point evaluated.

    Returns
    -------
    float
        The log density, ``-inf`` below zero: twice the Student t
        density folded at zero.
    """
    point = finite_value(value, "HalfStudentT")
    df = real_parameter(a, "df", "HalfStudentT")
    scale = real_parameter(a, "scale", "HalfStudentT")
    if point < 0.0:
        return -math.inf
    standardized = point / scale
    return (
        math.log(2.0)
        + math.lgamma((df + 1) / 2)
        - math.lgamma(df / 2)
        - 0.5 * math.log(df * math.pi)
        - math.log(scale)
        - (df + 1) / 2 * log1p_square(standardized / math.sqrt(df))
    )


def _vonmises_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Draw one value from ``VonMises``.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    rng : random.Random
        The generator to draw from.

    Returns
    -------
    object
        The drawn angle in ``[-pi, pi)``.
    """
    loc = real_parameter(a, "loc", "VonMises")
    concentration = real_parameter(a, "concentration", "VonMises")
    draw = rng.vonmisesvariate(loc, concentration)
    return (draw + math.pi) % (2 * math.pi) - math.pi


def _vonmises_density(a: Mapping[str, object], value: object) -> float:
    """The log density of ``VonMises`` at a point.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    value : object
        The point evaluated.

    Returns
    -------
    float
        The log density.
    """
    point = finite_value(value, "VonMises")
    loc = real_parameter(a, "loc", "VonMises")
    concentration = real_parameter(a, "concentration", "VonMises")
    return (
        concentration * math.cos(point - loc)
        - math.log(2 * math.pi)
        - _log_bessel_i0(concentration)
    )


def _horseshoe_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Draw one value from ``Horseshoe``.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    rng : random.Random
        The generator to draw from.

    Returns
    -------
    object
        The drawn value: a normal draw whose scale is the family's global
        scale times a half-Cauchy local scale.
    """
    local = abs(math.tan(math.pi * (rng.random() - 0.5)))
    return rng.gauss(0.0, real_parameter(a, "scale", "Horseshoe") * local)


def _horseshoe_density(a: Mapping[str, object], value: object) -> float:
    """The log density of ``Horseshoe`` at a point.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    value : object
        The point evaluated.

    Returns
    -------
    float
        The marginal log density over the half-Cauchy local scale,
        ``log(exp(u) E1(u)) - log(scale) - log(2 pi^3) / 2`` with
        ``u = value^2 / (2 scale^2)``; ``inf`` at zero.
    """
    point = finite_value(value, "Horseshoe")
    tau = real_parameter(a, "scale", "Horseshoe")
    return (
        log_scaled_exp1_half_square_float(point / tau)
        - math.log(tau)
        - _HALF_LOG_TWO_PI_CUBED
    )


# ---------------------------------------------------------------------------
# scalar discrete families


def _negativebinomial_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Draw one value from ``NegativeBinomial``.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    rng : random.Random
        The generator to draw from.

    Returns
    -------
    object
        The drawn count: a Poisson draw whose rate is a gamma draw, which
        is the gamma-Poisson mixture the family is.
    """
    total = real_parameter(a, "total_count", "NegativeBinomial")
    success = probability(a, "NegativeBinomial")
    if total == 0 or success == 0:
        return 0
    rate = rng.gammavariate(total, success / (1.0 - success))
    return _sample_poisson_count(rate, rng)


def _negativebinomial_density(a: Mapping[str, object], value: object) -> float:
    """The log density of ``NegativeBinomial`` at a point.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    value : object
        The point evaluated.

    Returns
    -------
    float
        The log probability, ``-inf`` below zero, with ``probs`` the
        success probability of each of the ``total_count`` failures the
        count is waited on, as the torch convention has it. A
        ``total_count`` of zero is the point mass at zero.
    """
    count = _integer_observation(value, "NegativeBinomial", float64=True)
    if count is None:
        return -math.inf
    total = real_parameter(a, "total_count", "NegativeBinomial")
    log_success, log_failure = log_probabilities(a, "NegativeBinomial")
    return _negative_binomial_log_mass(total, count, log_success, log_failure)


def _betabinomial_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Draw one value from ``BetaBinomial``.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    rng : random.Random
        The generator to draw from.

    Returns
    -------
    object
        The drawn count, from a binomial whose probability is a beta draw.
    """
    total = _trial_count(a.get("total_count"))
    concentrations = (
        real_parameter(a, "concentration1", "BetaBinomial"),
        real_parameter(a, "concentration0", "BetaBinomial"),
    )
    _validate_beta_concentrations(*concentrations)
    if total == 0:
        return 0
    success = _dirichlet_weights(concentrations, rng)[0]
    return _sample_binomial_count(total, success, rng)


def _betabinomial_density(a: Mapping[str, object], value: object) -> float:
    """The log density of ``BetaBinomial`` at a point.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    value : object
        The point evaluated.

    Returns
    -------
    float
        The log probability, ``-inf`` outside ``0..total_count``.
    """
    count = _integer_observation(value, "BetaBinomial", float64=True)
    if count is None:
        return -math.inf
    total = _trial_count(a.get("total_count"))
    first = real_parameter(a, "concentration1", "BetaBinomial")
    second = real_parameter(a, "concentration0", "BetaBinomial")
    return _beta_binomial_log_mass(total, count, first, second)


def _ordered_log_probabilities(
    a: Mapping[str, object], family: str, link: str
) -> tuple[float, ...]:
    """Evaluate cumulative ordinal masses with the native log-space identities.

    Parameters
    ----------
    a : Mapping[str, object]
        Finite predictor and strictly increasing cutpoints.
    family : str
        Native family for diagnostics.
    link : str
        Logit or probit cumulative link.

    Returns
    -------
    tuple[float, ...]
        Log probability of every ordered category.

    Raises
    ------
    DistributionError
        If the predictor, cutpoints, or link are invalid.
    """
    from quivers.qiec.primitives import _log1mexp, _log_ndtr

    eta = real_parameter(a, "eta", family)
    cutpoints = vector_parameter(a, "cutpoints", family)
    if not cutpoints:
        raise DistributionError(f"{family} needs at least one cutpoint")
    if not math.isfinite(eta) or not all(math.isfinite(cut) for cut in cutpoints):
        raise DistributionError(f"{family} predictor and cutpoints must be finite")
    if any(high <= low for low, high in zip(cutpoints, cutpoints[1:])):
        raise DistributionError(f"{family} cutpoints must be strictly increasing")
    z = tuple(cut - eta for cut in cutpoints)
    if link == "logit":
        cdf = tuple(_log_sigmoid(value) for value in z)
        sf = tuple(_log_sigmoid(-value) for value in z)
        middle = tuple(
            cdf[i + 1] + sf[i] + _log1mexp(z[i] - z[i + 1]) for i in range(len(z) - 1)
        )
    elif link == "probit":
        cdf = tuple(_log_ndtr(value) for value in z)
        sf = tuple(_log_ndtr(-value) for value in z)
        middle_values = []
        for i in range(len(z) - 1):
            # Mirror positive-tail intervals before subtracting log masses.
            high, low = (
                (sf[i], sf[i + 1]) if cdf[i] > -math.log(2) else (cdf[i + 1], cdf[i])
            )
            middle_values.append(
                high + _log1mexp(low - high) if math.isfinite(high) else -math.inf
            )
        middle = tuple(middle_values)
    else:
        raise DistributionError(f"unsupported ordinal cumulative link {link!r}")
    return (cdf[0], *middle, sf[-1])


def _ordered_sample(
    a: Mapping[str, object],
    rng: random.Random,
    family: str,
    link: str,
) -> int:
    """Draw one category from an ordered regression family.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    rng : random.Random
        The generator to draw from.
    family : str
        The family, for the diagnostic.
    link : str
        Logit or probit cumulative link.

    Returns
    -------
    int
        The drawn category.
    """
    log_probabilities = _ordered_log_probabilities(a, family, link)
    uniform = rng.random()
    total = 0.0
    for index, item in enumerate(log_probabilities):
        total += math.exp(item)
        if uniform < total:
            return index
    return len(log_probabilities) - 1


def _ordered_density(
    a: Mapping[str, object], value: object, family: str, link: str
) -> float:
    """The log probability of one category of an ordered regression family.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    value : object
        The category.
    family : str
        The family, for the diagnostic.
    link : str
        Logit or probit cumulative link.

    Returns
    -------
    float
        The log probability, ``-inf`` outside the categories.

    Raises
    ------
    DistributionError
        If the category is boolean or nonnumeric, or parameters are invalid.
    """
    if isinstance(value, bool):
        raise DistributionError(f"{family} response categories cannot be boolean")
    category = _integer_observation(value, family)
    log_probabilities = _ordered_log_probabilities(a, family, link)
    if category is None or not 0 <= category < len(log_probabilities):
        return -math.inf
    return log_probabilities[category]


def _orderedlogistic_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Draw one value from ``OrderedLogistic``.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    rng : random.Random
        The generator to draw from.

    Returns
    -------
    object
        The drawn category.
    """
    return _ordered_sample(a, rng, "OrderedLogistic", "logit")


def _orderedlogistic_density(a: Mapping[str, object], value: object) -> float:
    """The log density of ``OrderedLogistic`` at a point.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    value : object
        The point evaluated.

    Returns
    -------
    float
        The log probability, ``-inf`` outside the categories.
    """
    return _ordered_density(a, value, "OrderedLogistic", "logit")


def _orderedprobit_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Draw one value from ``OrderedProbit``.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    rng : random.Random
        The generator to draw from.

    Returns
    -------
    object
        The drawn category.
    """
    return _ordered_sample(a, rng, "OrderedProbit", "probit")


def _orderedprobit_density(a: Mapping[str, object], value: object) -> float:
    """The log density of ``OrderedProbit`` at a point.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    value : object
        The point evaluated.

    Returns
    -------
    float
        The log probability, ``-inf`` outside the categories.
    """
    return _ordered_density(a, value, "OrderedProbit", "probit")


# ---------------------------------------------------------------------------
# vector families


def _onehotcategorical_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Draw one value from ``OneHotCategorical``.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    rng : random.Random
        The generator to draw from.

    Returns
    -------
    object
        The drawn indicator vector, its entries the integers 0 and 1 of
        the family's `Int` sample element.
    """
    probabilities = simplex(a, "OneHotCategorical")
    uniform = rng.random()
    total = 0.0
    chosen = len(probabilities) - 1
    for index, item in enumerate(probabilities):
        total += item
        if uniform < total:
            chosen = index
            break
    return tuple(1 if index == chosen else 0 for index in range(len(probabilities)))


def _onehotcategorical_density(a: Mapping[str, object], value: object) -> float:
    """The log density of ``OneHotCategorical`` at a point.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    value : object
        The point evaluated.

    Returns
    -------
    float
        The log probability of the indicated category, ``-inf`` for a
        vector that is not an indicator.
    """
    probabilities = simplex(a, "OneHotCategorical")
    point = _as_vector(value, "OneHotCategorical point")
    if (
        len(point) != len(probabilities)
        or sum(point) != 1.0
        or any(item not in (0.0, 1.0) for item in point)
    ):
        return -math.inf
    mass = probabilities[point.index(1.0)]
    return math.log(mass) if mass > 0.0 else -math.inf


def _relaxedonehot_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Draw one value from ``RelaxedOneHotCategorical``.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    rng : random.Random
        The generator to draw from.

    Returns
    -------
    object
        The drawn point of the simplex: Gumbel-perturbed logits divided
        by the temperature, through the softmax.
    """
    probabilities = simplex(a, "RelaxedOneHotCategorical")
    temperature = relaxation_temperature(a, "RelaxedOneHotCategorical")
    perturbed: list[float] = []
    for item in probabilities:
        uniform = rng.random()
        while uniform <= 0.0:
            uniform = rng.random()
        perturbed.append((math.log(item) - math.log(-math.log(uniform))) / temperature)
    peak = max(perturbed)
    weights = [math.exp(item - peak) for item in perturbed]
    total = sum(weights)
    return tuple(item / total for item in weights)


def _relaxedonehot_density(a: Mapping[str, object], value: object) -> float:
    """The log density of ``RelaxedOneHotCategorical`` at a point.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    value : object
        The point evaluated.

    Returns
    -------
    float
        The concrete-distribution log density of Maddison, Mnih, and Teh
        on the interior of the simplex, ``-inf`` elsewhere.
    """
    probabilities = simplex(a, "RelaxedOneHotCategorical")
    point = _as_vector(value, "RelaxedOneHotCategorical point")
    k = len(probabilities)
    if len(point) != k or any(item <= 0.0 for item in point):
        return -math.inf
    temperature = relaxation_temperature(a, "RelaxedOneHotCategorical")
    log_scale = math.lgamma(k) + (k - 1) * math.log(temperature)
    scores = [
        math.log(probability_) - (temperature + 1) * math.log(item)
        for probability_, item in zip(probabilities, point, strict=True)
    ]
    log_sum = _logsumexp(
        [
            math.log(probability_) - temperature * math.log(item)
            for probability_, item in zip(probabilities, point, strict=True)
        ]
    )
    return log_scale + math.fsum(scores) - k * log_sum


def _logisticnormal_parameters(
    a: Mapping[str, object], count: int
) -> tuple[Vector, Vector]:
    """The location and scale of ``LogisticNormal`` over a simplex of a size.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters, scalars or vectors of the
        transformed length.
    count : int
        The simplex's length, one more than the transformed length.

    Returns
    -------
    tuple[Vector, Vector]
        The location and scale, each of length ``count - 1``.

    Raises
    ------
    DistributionError
        If a vector parameter has the wrong length.
    """
    read: list[Vector] = []
    for name in ("loc", "scale"):
        raw = a.get(name)
        if isinstance(raw, Sequence) and not isinstance(raw, str | bytes):
            vector = vector_parameter(a, name, "LogisticNormal")
            if len(vector) != count - 1:
                raise DistributionError(
                    f"LogisticNormal {name} has length {len(vector)}; the simplex "
                    f"of length {count} needs {count - 1}"
                )
            read.append(vector)
        else:
            read.append(
                tuple(
                    real_parameter(a, name, "LogisticNormal") for _ in range(count - 1)
                )
            )
    return read[0], read[1]


def _stick_breaking(reals: Vector) -> Vector:
    """Map reals to the simplex by stick breaking.

    Parameters
    ----------
    reals : Vector
        The unconstrained coordinates, one fewer than the simplex's.

    Returns
    -------
    Vector
        The simplex point: each coordinate takes the logistic fraction of
        the stick that remains, with an offset ``log(K - 1 - i)`` on the
        logit so that zero maps to the uniform point, as torch's stick
        breaking transform has it.
    """
    count = len(reals)
    remaining = 1.0
    point: list[float] = []
    for index, value in enumerate(reals):
        fraction = _sigmoid(value - math.log(count - index))
        point.append(fraction * remaining)
        remaining *= 1.0 - fraction
    point.append(remaining)
    return tuple(point)


def _stick_breaking_inverse(point: Vector) -> tuple[Vector, float]:
    """Map a simplex point back to the reals, with the transform's log Jacobian.

    Parameters
    ----------
    point : Vector
        The simplex point.

    Returns
    -------
    tuple[Vector, float]
        The unconstrained coordinates and the log absolute determinant of
        the stick-breaking map at them, as torch computes it.
    """
    count = len(point) - 1
    reals: list[float] = []
    log_jacobian = 0.0
    consumed = 0.0
    for index in range(count):
        consumed += point[index]
        remaining = max(1.0 - consumed, 5e-324)
        shifted = math.log(point[index]) - math.log(remaining)
        reals.append(shifted + math.log(count - index))
        log_jacobian += -shifted + _log_sigmoid(shifted) + math.log(point[index])
    return tuple(reals), log_jacobian


def _logisticnormal_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Draw one value from ``LogisticNormal``.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters; a vector ``loc`` or ``scale``
        fixes the simplex's length, and scalars give a two-point simplex.
    rng : random.Random
        The generator to draw from.

    Returns
    -------
    object
        The drawn point of the simplex.
    """
    count = 2
    for name in ("loc", "scale"):
        raw = a.get(name)
        if isinstance(raw, Sequence) and not isinstance(raw, str | bytes):
            count = len(raw) + 1
    loc, scale = _logisticnormal_parameters(a, count)
    return _stick_breaking(
        tuple(rng.gauss(m, s) for m, s in zip(loc, scale, strict=True))
    )


def _logisticnormal_density(a: Mapping[str, object], value: object) -> float:
    """The log density of ``LogisticNormal`` at a point.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    value : object
        The point evaluated, a point of the simplex.

    Returns
    -------
    float
        The normal log density of the stick-breaking coordinates less
        the transform's log Jacobian, ``-inf`` off the open simplex.
    """
    point = _as_vector(value, "LogisticNormal point")
    if not point or any(item <= 0.0 for item in point):
        return -math.inf
    loc, scale = _logisticnormal_parameters(a, len(point))
    reals, log_jacobian = _stick_breaking_inverse(point)
    total = math.fsum(
        normal_log_prob(real, m, s)
        for real, m, s in zip(reals, loc, scale, strict=True)
    )
    return total - log_jacobian


def _mixturenormal_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Draw one value from ``MixtureNormal``.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    rng : random.Random
        The generator to draw from.

    Returns
    -------
    object
        The drawn value.
    """
    weights = vector_parameter(a, "weights", "MixtureNormal")
    loc = vector_parameter(a, "loc", "MixtureNormal")
    scale = vector_parameter(a, "scale", "MixtureNormal")
    uniform = rng.random() * sum(weights)
    total = 0.0
    chosen = len(weights) - 1
    for index, weight in enumerate(weights):
        total += weight
        if uniform < total:
            chosen = index
            break
    return rng.gauss(loc[chosen], scale[chosen])


def _mixturenormal_density(a: Mapping[str, object], value: object) -> float:
    """The log density of ``MixtureNormal`` at a point.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    value : object
        The point evaluated.

    Returns
    -------
    float
        The log of the weighted sum of component densities.

    Raises
    ------
    DistributionError
        If the weights, locations, and scales differ in length.
    """
    point = finite_value(value, "MixtureNormal")
    weights = vector_parameter(a, "weights", "MixtureNormal")
    loc = vector_parameter(a, "loc", "MixtureNormal")
    scale = vector_parameter(a, "scale", "MixtureNormal")
    if not len(weights) == len(loc) == len(scale):
        raise DistributionError("MixtureNormal parameters have different lengths")
    total = sum(weights)
    return _logsumexp(
        [
            math.log(weight / total) + normal_log_prob(point, m, s)
            for weight, m, s in zip(weights, loc, scale, strict=True)
            if weight > 0.0
        ]
    )


def _gaussian_parameters(a: Mapping[str, object], family: str) -> tuple[Vector, Matrix]:
    """Validate the shared location and Gaussian factor geometry.

    Parameters
    ----------
    a : Mapping[str, object]
        Gaussian location and lower Cholesky factor.
    family : str
        Law name retained in located parameter diagnostics.

    Returns
    -------
    tuple[Vector, Matrix]
        Nonempty location and matching positive-diagonal lower factor.

    Raises
    ------
    DistributionError
        If the Gaussian dimensions or Cholesky constraints fail.
    """
    if (
        sum(
            name in a
            for name in ("scale_tril", "covariance_matrix", "precision_matrix")
        )
        != 1
    ):
        raise DistributionError(f"{family} requires exactly one scale representation")
    loc = vector_parameter(a, "loc", family)
    factor = _covariance_factor(a, family)
    d = len(loc)
    if (
        not d
        or len(factor) != d
        or any(len(row) != d for row in factor)
        or any(not math.isfinite(v) for v in loc)
        or any(
            not math.isfinite(v) or (i < j and v != 0) or (i == j and v <= 0)
            for i, row in enumerate(factor)
            for j, v in enumerate(row)
        )
    ):
        raise DistributionError(
            f"{family} requires matching finite location and lower Cholesky factor"
        )
    return loc, factor


def _alr_reference(a: Mapping[str, object], width: int) -> int:
    """Resolve an optional discrete reference component before indexing.

    Parameters
    ----------
    a : Mapping[str, object]
        Native named parameters.
    width : int
        Complete simplex width.

    Returns
    -------
    int
        Reference component, final by default.

    Raises
    ------
    DistributionError
        If the selector is not an in-range integer.
    """
    reference = a.get("reference", width - 1)
    if (
        isinstance(reference, bool)
        or not isinstance(reference, int | float)
        or not math.isfinite(reference)
        or reference != int(reference)
        or not 0 <= reference < width
    ):
        raise DistributionError(
            "AdditiveLogRatioNormal reference must be an integer component index"
        )
    return int(reference)


def _alr_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Draw an interior simplex from correlated Gaussian log ratios.

    Parameters
    ----------
    a : Mapping[str, object]
        Gaussian parameters.
    rng : random.Random
        Random generator.

    Returns
    -------
    object
        Simplex coordinates with the final coordinate as reference.

    Raises
    ------
    DistributionError
        If floating point cannot represent the sampled interior point.
    """
    loc, factor = _gaussian_parameters(a, "AdditiveLogRatioNormal")
    reference = _alr_reference(a, len(loc) + 1)
    ratios_list = list(_draw_mvn(loc, factor, rng))
    ratios_list.insert(reference, 0.0)
    ratios = tuple(ratios_list)
    peak = max(ratios)
    weights = tuple(math.exp(v - peak) for v in ratios)
    total = math.fsum(weights)
    if not all(v > 0 for v in weights):
        raise DistributionError(
            "AdditiveLogRatioNormal draw underflowed the simplex interior"
        )
    return tuple(v / total for v in weights)


def _alr_density(a: Mapping[str, object], value: object) -> float:
    """Score an ALR simplex with the full change-of-variables Jacobian.

    Parameters
    ----------
    a : Mapping[str, object]
        Gaussian parameters.
    value : object
        Candidate simplex point.

    Returns
    -------
    float
        Log density, or negative infinity outside the simplex interior.

    Raises
    ------
    DistributionError
        If the event has the wrong number of components.
    """
    loc, factor = _gaussian_parameters(a, "AdditiveLogRatioNormal")
    reference = _alr_reference(a, len(loc) + 1)
    point = _as_vector(value, "AdditiveLogRatioNormal point")
    if len(point) != len(loc) + 1:
        raise DistributionError(
            "AdditiveLogRatioNormal event has the wrong component count"
        )
    if any(not math.isfinite(v) or v <= 0 for v in point) or not math.isclose(
        math.fsum(point), 1.0, rel_tol=0, abs_tol=1e-6
    ):
        return -math.inf
    logs = tuple(math.log(v) for v in point)
    return _mvn_log_prob(
        tuple(
            v - logs[reference] for index, v in enumerate(logs) if index != reference
        ),
        loc,
        factor,
    ) - math.fsum(logs)


def _mvn_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Draw one value from ``MultivariateNormal``.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    rng : random.Random
        The generator to draw from.

    Returns
    -------
    object
        The drawn vector.
    """
    loc, factor = _gaussian_parameters(a, "MultivariateNormal")
    return _draw_mvn(loc, factor, rng)


def _mvn_density(a: Mapping[str, object], value: object) -> float:
    """The log density of ``MultivariateNormal`` at a point.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    value : object
        The point evaluated.

    Returns
    -------
    float
        The log density.
    """
    loc, factor = _gaussian_parameters(a, "MultivariateNormal")
    return _mvn_log_prob(_as_vector(value, "MultivariateNormal point"), loc, factor)


def _mvstudent_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Sample one shared Student radial scale around the Gaussian geometry.

    Parameters
    ----------
    a : Mapping[str, object]
        Degrees of freedom, location, and one scale representation.
    rng : random.Random
        Explicit host random stream.

    Returns
    -------
    object
        One vector draw on the native event carrier.

    Raises
    ------
    DistributionError
        If parameters are invalid or a draw exceeds finite host capacity.
    """
    df = _positive_parameter(a, "df", "MultivariateStudentT")
    loc, factor = _gaussian_parameters(a, "MultivariateStudentT")
    noise = _draw_mvn(tuple(0.0 for _ in loc), factor, rng)
    log_scale = (math.log(df / 2) - _log_standard_gamma(df / 2, rng)) / 2
    if log_scale > _LOG_FLOAT_MAX:
        raise DistributionError(
            "MultivariateStudentT draw exceeds finite host capacity"
        )
    scale = math.exp(log_scale)
    return tuple(mean + scale * value for mean, value in zip(loc, noise, strict=True))


def _mvstudent_density(a: Mapping[str, object], value: object) -> float:
    """Score a marginal Student vector without latent radial augmentation.

    Parameters
    ----------
    a : Mapping[str, object]
        Degrees of freedom, location, and one scale representation.
    value : object
        Vector observation in retained event order.

    Returns
    -------
    float
        Marginal log density.

    Raises
    ------
    DistributionError
        If the Gaussian geometry, degrees of freedom, or event width is invalid.
    """
    df = _positive_parameter(a, "df", "MultivariateStudentT")
    loc, factor = _gaussian_parameters(a, "MultivariateStudentT")
    point = _as_vector(value, "MultivariateStudentT point")
    if len(point) != len(loc):
        raise DistributionError("MultivariateStudentT point has the wrong event width")
    residual = tuple(x - mean for x, mean in zip(point, loc, strict=True))
    whitened = _solve_lower(factor, residual)
    squared = math.fsum(x * x for x in whitened)
    width = len(loc)
    return (
        _log_gamma_increment(df / 2, width / 2)
        - width / 2 * (math.log(df) + math.log(math.pi))
        - _log_det_from_cholesky(factor) / 2
        - (df + width) / 2 * math.log1p(squared / df)
    )


def _group_laplace_parameters(a: Mapping[str, object]) -> tuple[Vector, float]:
    """The center and radius scale of ``GroupLaplace``.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters ``loc`` and ``scale``.

    Returns
    -------
    tuple[Vector, float]
        A nonempty finite center and a positive scale.

    Raises
    ------
    DistributionError
        If the center is empty or not finite, or the scale is not positive.
    """
    loc = vector_parameter(a, "loc", "GroupLaplace")
    scale = _positive_parameter(a, "scale", "GroupLaplace")
    if not loc or any(not math.isfinite(value) for value in loc):
        raise DistributionError("GroupLaplace requires a nonempty finite location")
    return loc, scale


def _group_laplace_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Draw a gamma radius along a uniform direction about the center.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    rng : random.Random
        Explicit host random stream.

    Returns
    -------
    object
        One vector draw.

    Raises
    ------
    DistributionError
        If the parameters are invalid.
    """
    loc, scale = _group_laplace_parameters(a)
    direction = [rng.gauss(0.0, 1.0) for _ in loc]
    norm = math.sqrt(math.fsum(value * value for value in direction))
    while norm == 0.0:
        direction = [rng.gauss(0.0, 1.0) for _ in loc]
        norm = math.sqrt(math.fsum(value * value for value in direction))
    radius = rng.gammavariate(float(len(loc)), 1.0) * scale
    return tuple(
        center + radius * value / norm
        for center, value in zip(loc, direction, strict=True)
    )


def _group_laplace_density(a: Mapping[str, object], value: object) -> float:
    """Score a point under ``GroupLaplace``.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    value : object
        A vector of the center's width.

    Returns
    -------
    float
        :math:`-\\lVert x - \\mu\\rVert_2 / b - \\log Z` with
        :math:`Z = 2\\pi^{d/2}\\Gamma(d) b^d / \\Gamma(d/2)`.

    Raises
    ------
    DistributionError
        If the parameters are invalid or the point has the wrong width.
    """
    loc, scale = _group_laplace_parameters(a)
    point = _as_vector(value, "GroupLaplace point")
    if len(point) != len(loc):
        raise DistributionError("GroupLaplace point has the wrong event width")
    d = len(loc)
    radius = math.sqrt(
        math.fsum((x - center) ** 2 for x, center in zip(point, loc, strict=True))
    )
    return (
        -radius / scale
        - math.log(2.0)
        - 0.5 * d * math.log(math.pi)
        + math.lgamma(0.5 * d)
        - math.lgamma(d)
        - d * math.log(scale)
    )


def _lowrank_factor(a: Mapping[str, object]) -> tuple[Vector, Matrix]:
    """The mean and covariance Cholesky factor of ``LowRankMVN``.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters: ``loc``, the ``cov_factor`` with
        one row per coordinate, and the ``cov_diag`` added to the
        diagonal.

    Returns
    -------
    tuple[Vector, Matrix]
        The mean and the lower Cholesky factor of ``W W^T + diag(D)``.

    Raises
    ------
    DistributionError
        If the parameters differ in length or the covariance is not
        positive definite.
    """
    loc = vector_parameter(a, "loc", "LowRankMVN")
    factor = _matrix_parameter(a, "cov_factor", "LowRankMVN")
    diagonal = vector_parameter(a, "cov_diag", "LowRankMVN")
    if len(factor) != len(loc) or len(diagonal) != len(loc):
        raise DistributionError("LowRankMVN parameters have different lengths")
    covariance = _matmul(factor, _transpose(factor))
    full = tuple(
        tuple(
            covariance[i][j] + (diagonal[i] if i == j else 0.0) for j in range(len(loc))
        )
        for i in range(len(loc))
    )
    return loc, _cholesky(full, "covariance of LowRankMVN")


def _lowrankmvn_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Draw one value from ``LowRankMVN``.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    rng : random.Random
        The generator to draw from.

    Returns
    -------
    object
        The drawn vector.
    """
    loc, factor = _lowrank_factor(a)
    return _draw_mvn(loc, factor, rng)


def _lowrankmvn_density(a: Mapping[str, object], value: object) -> float:
    """The log density of ``LowRankMVN`` at a point.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    value : object
        The point evaluated.

    Returns
    -------
    float
        The log density.
    """
    loc, factor = _lowrank_factor(a)
    return _mvn_log_prob(_as_vector(value, "LowRankMVN point"), loc, factor)


def _gp_factor(a: Mapping[str, object]) -> Matrix:
    """The Cholesky factor of a ``GP`` covariance at its input locations.

    The covariance is
    ``amplitude^2 exp(-|x_i - x_j|^2 / (2 length_scale^2))`` plus
    `GAUSSIAN_PROCESS_JITTER` on the diagonal.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters: the positive ``length_scale`` and
        ``amplitude``, and the ``inputs``, one row of features per
        location.

    Returns
    -------
    Matrix
        The lower Cholesky factor of the covariance.

    Raises
    ------
    DistributionError
        If a hyperparameter is not positive, the inputs are not a matrix
        of numbers, or the covariance has no Cholesky factor.
    """
    length_scale = _positive_parameter(a, "length_scale", "GP")
    amplitude = _positive_parameter(a, "amplitude", "GP")
    inputs = _matrix_parameter(a, "inputs", "GP")
    variance = amplitude * amplitude
    covariance = tuple(
        tuple(
            variance
            * math.exp(
                -0.5
                * math.fsum(
                    ((left - right) / length_scale) ** 2
                    for left, right in zip(row, column, strict=True)
                )
            )
            + (GAUSSIAN_PROCESS_JITTER if i == j else 0.0)
            for j, column in enumerate(inputs)
        )
        for i, row in enumerate(inputs)
    )
    return _cholesky(covariance, "covariance of GP")


def _gp_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Draw one value from ``GP``.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters: the ``length_scale``, the
        ``amplitude`` and the ``inputs``.
    rng : random.Random
        The generator to draw from.

    Returns
    -------
    object
        The drawn function values, one per input location.

    Raises
    ------
    DistributionError
        If the parameters admit no covariance.
    """
    factor = _gp_factor(a)
    return _draw_mvn(tuple(0.0 for _ in factor), factor, rng)


def _gp_density(a: Mapping[str, object], value: object) -> float:
    """The log density of ``GP`` at a point.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters: the ``length_scale``, the
        ``amplitude`` and the ``inputs``.
    value : object
        The function values evaluated, one per input location.

    Returns
    -------
    float
        The zero-mean multivariate normal log density under the
        covariance the parameters build.

    Raises
    ------
    DistributionError
        If the parameters admit no covariance.
    """
    factor = _gp_factor(a)
    return _mvn_log_prob(
        _as_vector(value, "GP point"), tuple(0.0 for _ in factor), factor
    )


# ---------------------------------------------------------------------------
# matrix families


def _wishart_sample_at(df: float, factor: Matrix, rng: random.Random) -> Matrix:
    """Draw a Wishart matrix by the Bartlett decomposition.

    Parameters
    ----------
    df : float
        The degrees of freedom.
    factor : Matrix
        The lower Cholesky factor of the scale matrix.
    rng : random.Random
        The generator.

    Returns
    -------
    Matrix
        The draw ``L A A^T L^T`` with ``A`` the Bartlett factor.
    """
    size = len(factor)
    bartlett = [[0.0] * size for _ in range(size)]
    for i in range(size):
        bartlett[i][i] = math.sqrt(rng.gammavariate((df - i) / 2.0, 2.0))
        for j in range(i):
            bartlett[i][j] = rng.gauss(0.0, 1.0)
    product = _matmul(factor, tuple(tuple(row) for row in bartlett))
    return _matmul(product, _transpose(product))


def _wishart_log_prob(df: float, factor: Matrix, point: Matrix) -> float:
    """The Wishart log density from the scale's Cholesky factor.

    Parameters
    ----------
    df : float
        The degrees of freedom.
    factor : Matrix
        The lower Cholesky factor of the scale matrix ``V``.
    point : Matrix
        The positive definite matrix scored.

    Returns
    -------
    float
        The log density, ``-inf`` for a matrix that is not positive
        definite.

    Raises
    ------
    DistributionError
        If the matrix scored is not of the scale's size.
    """
    size = len(factor)
    if len(point) != size or any(len(row) != size for row in point):
        raise DistributionError("a Wishart is scored at a matrix of the wrong size")
    try:
        point_factor = _cholesky(point, "Wishart point")
    except DistributionError:
        return -math.inf
    inverse_scale = _spd_inverse(factor)
    return (
        (df - size - 1) / 2 * _log_det_from_cholesky(point_factor)
        - 0.5 * _trace(_matmul(inverse_scale, point))
        - df * size / 2 * math.log(2)
        - df / 2 * _log_det_from_cholesky(factor)
        - _log_multivariate_gamma(df / 2, size)
    )


def _wishart_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Draw one value from ``Wishart``.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters: ``df`` and the scale matrix as
        whichever of ``scale_tril``, ``covariance_matrix``, or
        ``precision_matrix`` the source wrote.
    rng : random.Random
        The generator to draw from.

    Returns
    -------
    object
        The drawn matrix.
    """
    return _wishart_sample_at(
        real_parameter(a, "df", "Wishart"),
        _covariance_factor(a, "Wishart"),
        rng,
    )


def _wishart_density(a: Mapping[str, object], value: object) -> float:
    """The log density of ``Wishart`` at a point.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters: ``df`` and the scale matrix as
        whichever of ``scale_tril``, ``covariance_matrix``, or
        ``precision_matrix`` the source wrote.
    value : object
        The matrix evaluated.

    Returns
    -------
    float
        The log density.
    """
    return _wishart_log_prob(
        real_parameter(a, "df", "Wishart"),
        _covariance_factor(a, "Wishart"),
        _as_matrix(value, "Wishart point"),
    )


# ---------------------------------------------------------------------------
# complex families
#
# A complex normal is the real normal of ``(Re z, Im z)``, and a Hermitian
# matrix ``W`` is carried by its real representation
# ``R(W) = [[Re W, -Im W], [Im W, Re W]]``, for which
# ``det R(W) = det(W)^2`` and ``tr R(A) R(B) = 2 Re tr(A B)``. The complex
# families thus reuse the real Cholesky, solve, and determinant above.

type ComplexVector = tuple[complex, ...]
type ComplexMatrix = tuple[tuple[complex, ...], ...]


def _as_complex_vector(value: object, subject: str) -> ComplexVector:
    """Read a host value as a complex vector.

    Parameters
    ----------
    value : object
        The value: a sequence of real or complex numbers.
    subject : str
        What the value is, for the diagnostic.

    Returns
    -------
    ComplexVector
        The components.

    Raises
    ------
    DistributionError
        If the value is not a sequence of finite numbers.
    """
    if not isinstance(value, Sequence) or isinstance(value, str | bytes):
        raise DistributionError(f"{subject} is not a vector")
    components: list[complex] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int | float | complex):
            raise DistributionError(f"{subject} is not a vector of numbers")
        number = complex(item)
        if not (math.isfinite(number.real) and math.isfinite(number.imag)):
            raise DistributionError(f"{subject} has a non-finite entry")
        components.append(number)
    return tuple(components)


def _as_complex_matrix(value: object, subject: str) -> ComplexMatrix:
    """Read a host value as a square complex matrix.

    Parameters
    ----------
    value : object
        The value: a sequence of rows of real or complex numbers.
    subject : str
        What the value is, for the diagnostic.

    Returns
    -------
    ComplexMatrix
        The rows.

    Raises
    ------
    DistributionError
        If the value is not a square matrix of finite numbers.
    """
    if not isinstance(value, Sequence) or isinstance(value, str | bytes):
        raise DistributionError(f"{subject} is not a matrix")
    rows = tuple(_as_complex_vector(row, subject) for row in value)
    if any(len(row) != len(rows) for row in rows):
        raise DistributionError(f"{subject} is not square")
    return rows


def _complex_sum(terms: Sequence[complex]) -> complex:
    """Sum complex numbers with compensated real and imaginary parts.

    Parameters
    ----------
    terms : Sequence[complex]
        The summands.

    Returns
    -------
    complex
        The sum.
    """
    return complex(
        math.fsum(term.real for term in terms), math.fsum(term.imag for term in terms)
    )


def _complex_adjoint_product(
    left: ComplexMatrix, right: ComplexMatrix
) -> ComplexMatrix:
    """The product ``left right^H``.

    Parameters
    ----------
    left : ComplexMatrix
        The left factor.
    right : ComplexMatrix
        The factor whose conjugate transpose multiplies on the right.

    Returns
    -------
    ComplexMatrix
        The product.
    """
    return tuple(
        tuple(
            _complex_sum([a * b.conjugate() for a, b in zip(row, other, strict=True)])
            for other in right
        )
        for row in left
    )


def _complex_matmul(left: ComplexMatrix, right: ComplexMatrix) -> ComplexMatrix:
    """The product of two square complex matrices.

    Parameters
    ----------
    left : ComplexMatrix
        The left factor.
    right : ComplexMatrix
        The right factor.

    Returns
    -------
    ComplexMatrix
        The product.
    """
    size = len(right)
    return tuple(
        tuple(
            _complex_sum([row[k] * right[k][j] for k in range(size)])
            for j in range(size)
        )
        for row in left
    )


def _realified(matrix: ComplexMatrix) -> Matrix:
    """The real representation ``[[Re M, -Im M], [Im M, Re M]]``.

    Parameters
    ----------
    matrix : ComplexMatrix
        The complex matrix.

    Returns
    -------
    Matrix
        Its real ``2n x 2n`` representation.
    """
    top = tuple(
        tuple(entry.real for entry in row) + tuple(-entry.imag for entry in row)
        for row in matrix
    )
    bottom = tuple(
        tuple(entry.imag for entry in row) + tuple(entry.real for entry in row)
        for row in matrix
    )
    return top + bottom


def _complex_scale(a: Mapping[str, object], family: str) -> ComplexMatrix:
    """The Hermitian covariance or scale a complex family was given.

    Parameters
    ----------
    a : Mapping[str, object]
        The named parameters, holding ``covariance_matrix`` or a
        ``scale_tril`` ``L`` standing for ``L L^H``.
    family : str
        The family, for the diagnostic.

    Returns
    -------
    ComplexMatrix
        The covariance.

    Raises
    ------
    DistributionError
        If neither form is given, or the factor is not lower triangular
        with a positive real diagonal.
    """
    if "covariance_matrix" in a:
        return _as_complex_matrix(
            a["covariance_matrix"], f"parameter 'covariance_matrix' of {family}"
        )
    if "scale_tril" not in a:
        raise DistributionError(
            f"reference backend needs 'covariance_matrix' or 'scale_tril' of {family}"
        )
    factor = _as_complex_matrix(a["scale_tril"], f"parameter 'scale_tril' of {family}")
    size = len(factor)
    if any(factor[i][j] != 0 for i in range(size) for j in range(i + 1, size)) or any(
        factor[i][i].imag != 0 or factor[i][i].real <= 0 for i in range(size)
    ):
        raise DistributionError(
            f"parameter 'scale_tril' of {family} is not lower triangular with a "
            "positive real diagonal"
        )
    return _complex_adjoint_product(factor, factor)


def _complex_normal_embedding(
    a: Mapping[str, object],
) -> tuple[ComplexVector, Matrix]:
    """The mean and the real covariance factor of a complex normal.

    Parameters
    ----------
    a : Mapping[str, object]
        The named parameters: ``loc``, the covariance as
        ``covariance_matrix`` or ``scale_tril``, and optionally
        ``pseudo_covariance``.

    Returns
    -------
    tuple[ComplexVector, Matrix]
        The mean and the lower Cholesky factor of the covariance of
        ``(Re z, Im z)``.

    Raises
    ------
    DistributionError
        If a parameter is malformed or of the wrong size, the
        pseudo-covariance is not symmetric, or the real covariance is not
        positive definite.
    """
    if "loc" not in a:
        raise DistributionError(
            "reference backend needs parameter 'loc' of ComplexNormal"
        )
    loc = _as_complex_vector(a["loc"], "parameter 'loc' of ComplexNormal")
    covariance = _complex_scale(a, "ComplexNormal")
    size = len(loc)
    pseudo: ComplexMatrix = tuple((0j,) * size for _ in range(size))
    if "pseudo_covariance" in a:
        pseudo = _as_complex_matrix(
            a["pseudo_covariance"], "parameter 'pseudo_covariance' of ComplexNormal"
        )
    if len(covariance) != size or len(pseudo) != size:
        raise DistributionError("ComplexNormal parameters disagree on the dimension")
    if any(
        abs(pseudo[i][j] - pseudo[j][i]) > 1e-6 * (1.0 + abs(pseudo[i][j]))
        for i in range(size)
        for j in range(i)
    ):
        raise DistributionError(
            "parameter 'pseudo_covariance' of ComplexNormal is not symmetric"
        )
    embedded = tuple(
        tuple(0.5 * value for value in row)
        for row in (
            tuple((covariance[i][j] + pseudo[i][j]).real for j in range(size))
            + tuple((pseudo[i][j] - covariance[i][j]).imag for j in range(size))
            for i in range(size)
        )
    ) + tuple(
        tuple(0.5 * value for value in row)
        for row in (
            tuple((covariance[i][j] + pseudo[i][j]).imag for j in range(size))
            + tuple((covariance[i][j] - pseudo[i][j]).real for j in range(size))
            for i in range(size)
        )
    )
    return loc, _cholesky(embedded, "the real covariance of ComplexNormal")


def _complex_normal_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Draw one value from ``ComplexNormal``.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    rng : random.Random
        The generator to draw from.

    Returns
    -------
    object
        The drawn complex vector.
    """
    loc, factor = _complex_normal_embedding(a)
    size = len(loc)
    zero = (0.0,) * (2 * size)
    draw = _draw_mvn(zero, factor, rng)
    return tuple(loc[i] + complex(draw[i], draw[size + i]) for i in range(size))


def _complex_normal_density(a: Mapping[str, object], value: object) -> float:
    """The log density of ``ComplexNormal`` at a point.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    value : object
        The complex vector evaluated.

    Returns
    -------
    float
        The log density with respect to Lebesgue measure on
        ``(Re z, Im z)``.

    Raises
    ------
    DistributionError
        If the value length differs from the location length.
    """
    loc, factor = _complex_normal_embedding(a)
    point = _as_complex_vector(value, "ComplexNormal point")
    if len(point) != len(loc):
        raise DistributionError("a ComplexNormal is scored at the wrong length")
    residual = tuple(p - m for p, m in zip(point, loc, strict=True))
    stacked = tuple(r.real for r in residual) + tuple(r.imag for r in residual)
    return _mvn_log_prob(stacked, (0.0,) * len(stacked), factor)


def _log_complex_multivariate_gamma(a: float, dimension: int) -> float:
    """The log of the complex multivariate gamma function.

    Parameters
    ----------
    a : float
        The argument, above ``dimension - 1``.
    dimension : int
        The dimension ``p``.

    Returns
    -------
    float
        ``p (p - 1) / 2 log(pi) + sum_{k=0}^{p-1} log Gamma(a - k)``.
    """
    return dimension * (dimension - 1) / 2 * math.log(math.pi) + math.fsum(
        math.lgamma(a - k) for k in range(dimension)
    )


def _complex_wishart_parameters(
    a: Mapping[str, object],
) -> tuple[float, ComplexMatrix, Matrix]:
    """The degrees of freedom and scale of a complex Wishart.

    Parameters
    ----------
    a : Mapping[str, object]
        The named parameters: ``df`` and the scale as ``covariance_matrix``
        or ``scale_tril``.

    Returns
    -------
    tuple[float, ComplexMatrix, Matrix]
        ``df``, the scale ``Sigma``, and the real Cholesky factor of
        ``R(Sigma)``.

    Raises
    ------
    DistributionError
        If the scale is not Hermitian positive definite, or ``df`` does
        not exceed ``p - 1``.
    """
    df = real_parameter(a, "df", "ComplexWishart")
    scale = _complex_scale(a, "ComplexWishart")
    factor = _cholesky(_realified(scale), "the scale of ComplexWishart")
    if not df > len(scale) - 1:
        raise DistributionError(
            f"ComplexWishart df must exceed p - 1 = {len(scale) - 1}"
        )
    return df, scale, factor


def _complex_cholesky(matrix: ComplexMatrix) -> ComplexMatrix:
    """The lower Cholesky factor of a Hermitian positive-definite matrix.

    Parameters
    ----------
    matrix : ComplexMatrix
        A matrix already known to be Hermitian positive definite.

    Returns
    -------
    ComplexMatrix
        The lower triangular ``L`` with positive real diagonal and
        ``L L^H`` the matrix.
    """
    size = len(matrix)
    factor = [[0j] * size for _ in range(size)]
    for i in range(size):
        for j in range(i + 1):
            total = matrix[i][j] - _complex_sum(
                [factor[i][k] * factor[j][k].conjugate() for k in range(j)]
            )
            if i == j:
                factor[i][j] = complex(math.sqrt(total.real), 0.0)
            else:
                factor[i][j] = total / factor[j][j].real
    return tuple(tuple(row) for row in factor)


def _complex_wishart_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Draw one value from ``ComplexWishart`` by the complex Bartlett decomposition.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    rng : random.Random
        The generator to draw from.

    Returns
    -------
    object
        The drawn Hermitian matrix ``L A A^H L^H``, with ``A`` lower
        triangular, ``|A_kk|^2 ~ Gamma(df - k, 1)`` and standard circular
        normal entries below the diagonal.
    """
    df, scale, _ = _complex_wishart_parameters(a)
    size = len(scale)
    root = math.sqrt(0.5)
    bartlett = tuple(
        tuple(
            complex(math.sqrt(rng.gammavariate(df - i, 1.0)), 0.0)
            if i == j
            else complex(rng.gauss(0.0, root), rng.gauss(0.0, root))
            if j < i
            else 0j
            for j in range(size)
        )
        for i in range(size)
    )
    product = _complex_matmul(_complex_cholesky(scale), bartlett)
    draw = _complex_adjoint_product(product, product)
    return tuple(
        tuple(
            complex(draw[i][i].real, 0.0)
            if i == j
            else draw[i][j]
            if j < i
            else draw[j][i].conjugate()
            for j in range(size)
        )
        for i in range(size)
    )


def _complex_wishart_density(a: Mapping[str, object], value: object) -> float:
    """The log density of ``ComplexWishart`` at a point.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    value : object
        The Hermitian matrix evaluated.

    Returns
    -------
    float
        Goodman's log density with respect to Lebesgue measure on the
        diagonal and the real and imaginary parts of the strict lower
        triangle, ``-inf`` at a matrix that is not Hermitian positive
        definite.

    Raises
    ------
    DistributionError
        If the matrix is not of the scale's size.
    """
    df, scale, factor = _complex_wishart_parameters(a)
    point = _as_complex_matrix(value, "ComplexWishart point")
    size = len(scale)
    if len(point) != size:
        raise DistributionError(
            "a ComplexWishart is scored at a matrix of the wrong size"
        )
    realified = _realified(point)
    try:
        point_factor = _cholesky(realified, "ComplexWishart point")
    except DistributionError:
        return -math.inf
    inverse_scale = _spd_inverse(factor)
    return (
        (df - size) / 2 * _log_det_from_cholesky(point_factor)
        - 0.5 * _trace(_matmul(inverse_scale, realified))
        - df / 2 * _log_det_from_cholesky(factor)
        - _log_complex_multivariate_gamma(df, size)
    )


def _inversewishart_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Draw one value from ``InverseWishart``.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters: ``df`` and the ``scale_tril`` of
        the Wishart whose inverse the draw is.
    rng : random.Random
        The generator to draw from.

    Returns
    -------
    object
        The drawn matrix, the inverse of a Wishart draw.
    """
    draw = _wishart_sample_at(
        real_parameter(a, "df", "InverseWishart"),
        _matrix_parameter(a, "scale_tril", "InverseWishart"),
        rng,
    )
    return _spd_inverse(_cholesky(draw, "InverseWishart draw"))


def _inversewishart_density(a: Mapping[str, object], value: object) -> float:
    """The log density of ``InverseWishart`` at a point.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    value : object
        The matrix evaluated.

    Returns
    -------
    float
        The Wishart log density of the inverse matrix, less ``(d + 1)``
        times the log determinant for the inversion's Jacobian, which is
        the torch runtime's convention.
    """
    point = _as_matrix(value, "InverseWishart point")
    try:
        point_factor = _cholesky(point, "InverseWishart point")
    except DistributionError:
        return -math.inf
    inverse = _spd_inverse(point_factor)
    return _wishart_log_prob(
        real_parameter(a, "df", "InverseWishart"),
        _matrix_parameter(a, "scale_tril", "InverseWishart"),
        inverse,
    ) - (len(point) + 1) * _log_det_from_cholesky(point_factor)


def _matrixnormal_factor(a: Mapping[str, object], axis: str, size: int) -> Matrix:
    """Read one covariance or its validated lower factor.

    Parameters
    ----------
    a : Mapping[str, object]
        Checked constructor arguments.
    axis : str
        Row or column parameter prefix.
    size : int
        Corresponding location event extent.

    Returns
    -------
    Matrix
        Lower Cholesky factor, without covariance reconstruction.

    Raises
    ------
    DistributionError
        If the parameterization, shape, or triangular factor is invalid.
    """
    covariance, factor = axis + "_covariance", axis + "_scale_tril"
    if (covariance in a) == (factor in a):
        raise DistributionError(
            f"MatrixNormal requires exactly one {axis} covariance or factor"
        )
    value = _matrix_parameter(a, factor if factor in a else covariance, "MatrixNormal")
    if len(value) != size or any(len(row) != size for row in value):
        raise DistributionError(
            f"MatrixNormal {axis} matrix disagrees with location extent"
        )
    if factor in a:
        if any(
            value[i][i] <= 0 or any(value[i][j] != 0 for j in range(i + 1, size))
            for i in range(size)
        ):
            raise DistributionError(
                f"MatrixNormal {factor} must be lower triangular with positive diagonal"
            )
        return value
    return _cholesky(value, f"{axis} covariance of MatrixNormal")


def _matrixnormal_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Draw one value from ``MatrixNormal``.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    rng : random.Random
        The generator to draw from.

    Returns
    -------
    object
        The drawn matrix ``M + A Z B^T`` for standard normal ``Z`` and
        ``A``, ``B`` the Cholesky factors of the row and column covariances.
    """
    loc = _matrix_parameter(a, "loc", "MatrixNormal")
    rows = _matrixnormal_factor(a, "row", len(loc))
    columns = _matrixnormal_factor(a, "col", len(loc[0]))
    noise = tuple(tuple(rng.gauss(0.0, 1.0) for _ in loc[0]) for _ in loc)
    shaped = _matmul(_matmul(rows, noise), _transpose(columns))
    return tuple(
        tuple(m + z for m, z in zip(row, noise_row, strict=True))
        for row, noise_row in zip(loc, shaped, strict=True)
    )


def _matrixnormal_density(a: Mapping[str, object], value: object) -> float:
    """The log density of ``MatrixNormal`` at a point.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    value : object
        The matrix evaluated.

    Returns
    -------
    float
        The log density ``-0.5 tr(V^-1 (X - M)^T U^-1 (X - M))`` with the
        determinant terms, for row covariance ``U`` and column
        covariance ``V``.

    Raises
    ------
    DistributionError
        If the matrix scored is not of the location's size.
    """
    point = _as_matrix(value, "MatrixNormal point")
    loc = _matrix_parameter(a, "loc", "MatrixNormal")
    n, p = len(loc), len(loc[0]) if loc else 0
    if len(point) != n or any(len(row) != p for row in point):
        raise DistributionError("MatrixNormal is scored at a matrix of the wrong size")
    row_factor = _matrixnormal_factor(a, "row", n)
    column_factor = _matrixnormal_factor(a, "col", p)
    residual = tuple(
        tuple(x - m for x, m in zip(row, loc_row, strict=True))
        for row, loc_row in zip(point, loc, strict=True)
    )
    # With U = A A^T and V = B B^T the quadratic form is the squared
    # Frobenius norm of Z = A^-1 R B^-T: whiten each column of R by A,
    # then each row of the result by B.
    by_rows = _transpose(
        tuple(_solve_lower(row_factor, column) for column in _transpose(residual))
    )
    whitened = tuple(_solve_lower(column_factor, row) for row in by_rows)
    quadratic = math.fsum(item * item for row in whitened for item in row)
    return (
        -0.5 * quadratic
        - n * p / 2 * math.log(2 * math.pi)
        - p / 2 * _log_det_from_cholesky(row_factor)
        - n / 2 * _log_det_from_cholesky(column_factor)
    )


def _lkj_unnormalized(point: Matrix, concentration: float) -> float:
    """The LKJ log density of a correlation Cholesky factor, up to its constant.

    Parameters
    ----------
    point : Matrix
        The lower Cholesky factor of a correlation matrix.
    concentration : float
        The shape ``eta``.

    Returns
    -------
    float
        ``sum_k (d - 1 - k + 2 (eta - 1)) log L_kk`` over the rows after the
        first, ``-inf`` for a factor with a nonpositive diagonal.
    """
    size = len(point)
    total = 0.0
    for k in range(1, size):
        diagonal = point[k][k]
        if diagonal <= 0.0:
            return -math.inf
        total += (size - 1 - k + 2.0 * (concentration - 1.0)) * math.log(diagonal)
    return total


def _lkj_log_normalizer(size: int, concentration: float) -> float:
    """The log normalizer of the LKJ density over Cholesky factors.

    Parameters
    ----------
    size : int
        The matrix dimension.
    concentration : float
        The shape ``eta``.

    Returns
    -------
    float
        The constant torch's ``LKJCholesky`` subtracts, from the
        multivariate gamma function of Lewandowski, Kurowicka, and Joe:
        ``(d - 1) / 2 log pi + log Gamma_{d-1}(alpha - 1/2) - (d - 1)
        lgamma(alpha)`` for ``alpha = eta + (d - 1) / 2``.
    """
    lesser = size - 1
    alpha = concentration + 0.5 * lesser
    return (
        0.5 * lesser * math.log(math.pi)
        + _log_multivariate_gamma(alpha - 0.5, lesser)
        - lesser * math.lgamma(alpha)
    )


def _lkj_sample(size: int, concentration: float, rng: random.Random) -> Matrix:
    """Draw a correlation Cholesky factor by the onion method.

    The construction is ``quivers.qiec._onion.onion_cholesky_rows`` on
    floats, the implementation the compiled runtime's LKJ families also
    draw by (Lewandowski, Kurowicka, and Joe 2009, section 3.2,
    [doi:10.1016/j.jmva.2009.04.008](https://doi.org/10.1016/j.jmva.2009.04.008)).

    Parameters
    ----------
    size : int
        The matrix dimension.
    concentration : float
        The shape ``eta``.
    rng : random.Random
        The generator.

    Returns
    -------
    Matrix
        The lower Cholesky factor of an LKJ correlation matrix.
    """

    def draw_direction(count: int) -> list[float]:
        """Draw independent standard normal coordinates.

        Parameters
        ----------
        count : int
            The number of coordinates.

        Returns
        -------
        list[float]
            The coordinates.
        """
        return [rng.gauss(0.0, 1.0) for _ in range(count)]

    rows = onion_cholesky_rows(
        size, concentration, rng.betavariate, draw_direction, math.sqrt
    )
    lower = [[1.0], *rows]
    return tuple(tuple(row) + (0.0,) * (size - len(row)) for row in lower)


def _lkj_dimension(value: object, family: str) -> tuple[Matrix, int]:
    """Read a square matrix point and its dimension.

    Parameters
    ----------
    value : object
        The matrix.
    family : str
        The family, for the diagnostic.

    Returns
    -------
    tuple[Matrix, int]
        The matrix and its size.

    Raises
    ------
    DistributionError
        If the matrix is not square.
    """
    point = _as_matrix(value, f"{family} point")
    if any(len(row) != len(point) for row in point):
        raise DistributionError(f"{family} is scored at a non-square matrix")
    return point, len(point)


def _lkjcholesky_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Draw one value from ``LKJCholesky``.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters, with the matrix ``dimension`` the
        construction fixes beside the ``concentration``.
    rng : random.Random
        The generator to draw from.

    Returns
    -------
    object
        The drawn Cholesky factor.
    """
    return _lkj_sample(
        int(real_parameter(a, "dimension", "LKJCholesky")),
        real_parameter(a, "concentration", "LKJCholesky"),
        rng,
    )


def _lkjcholesky_density(a: Mapping[str, object], value: object) -> float:
    """The log density of ``LKJCholesky`` at a point.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    value : object
        The Cholesky factor evaluated.

    Returns
    -------
    float
        The normalized LKJ log density, as torch's ``LKJCholesky`` scores it.
    """
    point, size = _lkj_dimension(value, "LKJCholesky")
    concentration = real_parameter(a, "concentration", "LKJCholesky")
    unnormalized = _lkj_unnormalized(point, concentration)
    if unnormalized == -math.inf:
        return unnormalized
    return unnormalized - _lkj_log_normalizer(size, concentration)


def _lkjfactor_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Draw one value from ``LKJCorrelationFactor``.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters, with the matrix ``dimension`` the
        construction fixes beside the ``concentration``.
    rng : random.Random
        The generator to draw from.

    Returns
    -------
    object
        The drawn Cholesky factor.
    """
    return _lkj_sample(
        int(real_parameter(a, "dimension", "LKJCorrelationFactor")),
        real_parameter(a, "concentration", "LKJCorrelationFactor"),
        rng,
    )


def _lkjfactor_density(a: Mapping[str, object], value: object) -> float:
    """The log density of ``LKJCorrelationFactor`` at a point.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    value : object
        The Cholesky factor evaluated.

    Returns
    -------
    float
        The LKJ log density up to its constant, which is what the torch
        runtime's ``LKJCorrelationFactor`` scores.
    """
    point, _ = _lkj_dimension(value, "LKJCorrelationFactor")
    return _lkj_unnormalized(
        point, real_parameter(a, "concentration", "LKJCorrelationFactor")
    )


# ---------------------------------------------------------------------------
# compositional families


def _mixture_weights(a: Mapping[str, object]) -> Vector:
    """The mixture weights, which must be nonnegative and not all zero.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.

    Returns
    -------
    Vector
        The raw weights; a mixture is a weighted sum of measures and its
        mass is the weights' sum of the components' masses.

    Raises
    ------
    DistributionError
        If a weight is negative or every weight is zero.
    """
    weights = vector_parameter(a, "weights", "Mixture")
    if any(not math.isfinite(weight) or weight < 0.0 for weight in weights) or not any(
        weights
    ):
        raise DistributionError(
            "Mixture weights must be finite, nonnegative and not all zero"
        )
    return weights


def _mixture_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Draw one value from ``Mixture``.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters: the ``weights`` and the
        ``component`` distributions.
    rng : random.Random
        The generator to draw from.

    Returns
    -------
    object
        A draw from a component chosen with probability proportional to
        its weight times its mass.

    Raises
    ------
    DistributionError
        If the weights and the components differ in number.
    """
    weights = _mixture_weights(a)
    components = _components(a, "Mixture")
    if len(components) != len(weights):
        raise DistributionError("Mixture weights and components differ in number")
    log_masses = tuple(
        math.log(weight) + _log_mass_of(component) if weight > 0.0 else -math.inf
        for weight, component in zip(weights, components, strict=True)
    )
    probabilities = simplex({"logits": log_masses}, "Mixture component masses")
    uniform = rng.random()
    total = 0.0
    # A rounded-down CDF can leave residual mass at the final live component.
    chosen = max(
        index
        for index, mass_fraction in enumerate(probabilities)
        if mass_fraction > 0.0
    )
    for index, mass_fraction in enumerate(probabilities):
        total += mass_fraction
        if uniform < total:
            chosen = index
            break
    return components[chosen].sample(rng)  # type: ignore[attr-defined]


def _mixture_density(a: Mapping[str, object], value: object) -> float:
    """The log density of ``Mixture`` at a point.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    value : object
        The point evaluated.

    Returns
    -------
    float
        The log of the weighted sum of the component densities, the
        density of the mixture as a measure; ``Normalize`` divides it by
        the mixture's mass.

    Raises
    ------
    DistributionError
        If the weights and the components differ in number.
    """
    weights = _mixture_weights(a)
    components = _components(a, "Mixture")
    if len(components) != len(weights):
        raise DistributionError("Mixture weights and components differ in number")
    from quivers.qiec._atoms import atom_reference, atomicity, log_atom_mass

    if isinstance(value, tuple):
        kinds = {atomicity(c) for c in components}
        if len(kinds) != 1 or "mixed" in kinds:
            raise DistributionError(
                "mixed vector mixtures require a common stratified reference measure"
            )
        atomic = False
    else:
        atomic = any(atom_reference(c, value) for c in components)
    return _logsumexp(
        [
            math.log(weight)
            + (
                log_atom_mass(component, value)
                if atomic
                else float(component.log_prob(value))
            )
            for weight, component in zip(weights, components, strict=True)
            if weight > 0.0
        ]
    )


def _mixture_log_mass(a: Mapping[str, object]) -> float:
    """The log mass of ``Mixture``: the weights' sum of the components' masses.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.

    Returns
    -------
    float
        ``log(sum(w_k * m_k))``.

    Raises
    ------
    DistributionError
        If the weights and the components differ in number.
    """
    weights = _mixture_weights(a)
    components = _components(a, "Mixture")
    if len(components) != len(weights):
        raise DistributionError("Mixture weights and components differ in number")
    return _logsumexp(
        [
            math.log(weight) + _log_mass_of(component)
            for weight, component in zip(weights, components, strict=True)
            if weight > 0.0
        ]
    )


def _independent_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Draw one value from ``Independent``.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters: the plated ``base`` and the count
        of its batch axes read as one event.
    rng : random.Random
        The generator to draw from.

    Returns
    -------
    object
        The base's draw over its whole plate.
    """
    base = _sampleable(a, "base", "Independent")
    _reinterpreted(a, base)
    return base.sample(rng)  # type: ignore[attr-defined]


def _reinterpreted(a: Mapping[str, object], base: object) -> int:
    """Check the reinterpreted batch count against the base's plate.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    base : object
        The base distribution.

    Returns
    -------
    int
        The count of batch axes joined into the event.

    Raises
    ------
    DistributionError
        If the count is not an actual nonnegative integer or exceeds the
        base's batch rank. Leading batch axes remain independently scored.
    """
    from quivers._independent import independent_ndims

    try:
        return independent_ndims(
            a["reinterpreted_batch_ndims"], len(getattr(base, "batch", ()))
        )
    except (KeyError, TypeError, ValueError) as error:
        raise DistributionError(str(error)) from error


def _independent_density(a: Mapping[str, object], value: object) -> float:
    """The log density of ``Independent`` at a point.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    value : object
        The point evaluated, shaped like the base's plate.

    Returns
    -------
    float
        The base's log density totaled over its plate.
    """
    base = _sampleable(a, "base", "Independent")
    _reinterpreted(a, base)
    return float(base.log_prob(value))  # type: ignore[attr-defined]


def _bijections(a: Mapping[str, object]) -> tuple[HostBijector, ...]:
    """Read the bijections ``Transformed`` applies, in order.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters, with ``transforms`` a bijection
        or a tuple of them.

    Returns
    -------
    tuple[HostBijector, ...]
        The bijections in application order.

    Raises
    ------
    DistributionError
        If ``transforms`` is not a bijection or a tuple of them.
    """
    raw = a.get("transforms")
    if isinstance(raw, HostBijector):
        return (raw,)
    if isinstance(raw, tuple) and raw:
        chain = tuple(item for item in raw if isinstance(item, HostBijector))
        if len(chain) == len(raw):
            return chain
    raise DistributionError("Transformed needs a bijection or a chain of them")


def pulled_back(a: Mapping[str, object], value: object) -> tuple[object, float]:
    """A point of ``Transformed`` pulled back to the base law.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    value : object
        A point of the pushforward, in host numbers.

    Returns
    -------
    tuple[object, float]
        The preimage under the chain and the log absolute Jacobian
        determinant of the chain's inverse there.

    Raises
    ------
    ValueError
        If a link's inverse leaves the reals at the point.
    """
    point = cast(HostPoint, value)
    log_det = 0.0
    for bijection in reversed(_bijections(a)):
        log_det += bijection.inverse_log_det_jacobian(point)
        point = bijection.inverse(point)
        if not all(math.isfinite(entry) for entry in _flat(point)):
            raise ValueError("the inverse leaves the reals")
    return point, log_det


def _flat(point: HostPoint) -> list[float]:
    """The entries of a point in host numbers.

    Parameters
    ----------
    point : HostPoint
        A number or nested tuples of them.

    Returns
    -------
    list[float]
        Its entries in row-major order.
    """
    if isinstance(point, tuple):
        return [entry for item in point for entry in _flat(item)]
    return [float(point)]


def _transformed_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Draw one value from ``Transformed``.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters: the ``base`` and its
        ``transforms``.
    rng : random.Random
        The generator to draw from.

    Returns
    -------
    object
        The base's draw pushed through the chain.
    """
    base = _sampleable(a, "base", "Transformed")
    point = cast(HostPoint, base.sample(rng))  # type: ignore[attr-defined]
    for bijection in _bijections(a):
        point = bijection.forward(point)
    return point


def _transformed_density(a: Mapping[str, object], value: object) -> float:
    """The log density of ``Transformed`` at a point.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    value : object
        The point evaluated.

    Returns
    -------
    float
        The base's log density at the chain's inverse image plus the log
        absolute Jacobian determinant of the chain's inverse there;
        ``-inf`` where the inverse leaves the reals. An atom of the base
        is pushed forward with its mass and no Jacobian.
    """
    base = _sampleable(a, "base", "Transformed")
    # A malformed chain is an error, not a point outside the support.
    _bijections(a)
    try:
        point, log_det = pulled_back(a, value)
    except ValueError, OverflowError, ZeroDivisionError:
        return -math.inf
    from quivers.qiec._atoms import atom_reference, log_atom_mass

    if not isinstance(point, tuple) and atom_reference(base, point):
        return log_atom_mass(base, point)
    return float(base.log_prob(point)) + log_det  # type: ignore[attr-defined]


def _truncated_mass(base: object, low: float, high: float) -> float:
    """The probability a scalar base places on an interval.

    Parameters
    ----------
    base : object
        The base distribution.
    low : float
        The lower end.
    high : float
        The upper end.

    Returns
    -------
    float
        The integral of the base density over the interval.
    """

    def density(point: float) -> float:
        """The base density at a point, zero where it underflows.

        Parameters
        ----------
        point : float
            The point.

        Returns
        -------
        float
            The density.
        """
        log_density = float(base.log_prob(point))  # type: ignore[attr-defined]
        return math.exp(log_density) if log_density > -700.0 else 0.0

    return _integrate(density, low, high)


def _truncated_bounds(a: Mapping[str, object]) -> tuple[float, float]:
    """Read the bounds of ``Truncated``.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.

    Returns
    -------
    tuple[float, float]
        The lower and upper bounds; a non-finite bound leaves that side
        open.

    Raises
    ------
    DistributionError
        If the bounds are not ordered.
    """
    low = real_parameter(a, "low", "Truncated")
    high = real_parameter(a, "high", "Truncated")
    if low >= high:
        raise DistributionError("Truncated needs low < high")
    return low, high


def _truncated_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Draw one value from ``Truncated`` by rejection from the base.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    rng : random.Random
        The generator to draw from.

    Returns
    -------
    object
        A base draw inside the interval.

    Raises
    ------
    DistributionError
        If the base places so little mass on the interval that no draw
        lands in it within the attempt budget.
    """
    base = _sampleable(a, "base", "Truncated")
    low, high = _truncated_bounds(a)
    for _ in range(100_000):
        draw = finite_value(base.sample(rng), "Truncated base")  # type: ignore[attr-defined]
        if low <= draw <= high:
            return draw
    raise DistributionError("Truncated found no base draw inside its interval")


def _truncated_density(a: Mapping[str, object], value: object) -> float:
    """The log density of ``Truncated`` at a point.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    value : object
        The point evaluated.

    Returns
    -------
    float
        The base's log density less the log mass of the interval,
        ``-inf`` outside it.
    """
    base = _sampleable(a, "base", "Truncated")
    low, high = _truncated_bounds(a)
    point = finite_value(value, "Truncated")
    if not low <= point <= high:
        return -math.inf
    log_mass = _restrict_log_mass_of(base, low, high)
    return (
        float(base.log_prob(point)) - log_mass if math.isfinite(log_mass) else -math.inf
    )  # type: ignore[attr-defined]


def _zip_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Draw one value from ``ZeroInflatedPoisson``.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    rng : random.Random
        The generator to draw from.

    Returns
    -------
    object
        Zero with the inflation probability, else a Poisson draw.
    """
    if rng.random() < real_parameter(a, "zero_prob", "ZeroInflatedPoisson"):
        return 0
    rate = real_parameter(a, "rate", "ZeroInflatedPoisson")
    return _sample_poisson_count(rate, rng)


def _log(value: float) -> float:
    """The natural logarithm, ``-inf`` at zero.

    Parameters
    ----------
    value : float
        A nonnegative number.

    Returns
    -------
    float
        ``log value``.
    """
    return math.log(value) if value > 0.0 else -math.inf


def _zip_density(a: Mapping[str, object], value: object) -> float:
    """The log density of ``ZeroInflatedPoisson`` at a point.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    value : object
        The point evaluated.

    Returns
    -------
    float
        ``log(pi + (1 - pi) e^-rate)`` at zero, ``log(1 - pi)`` plus the
        Poisson log mass elsewhere, ``-inf`` below zero.
    """
    count = _integer_observation(value, "ZeroInflatedPoisson", float64=True)
    zero_prob = real_parameter(a, "zero_prob", "ZeroInflatedPoisson")
    rate = real_parameter(a, "rate", "ZeroInflatedPoisson")
    if count is None or count < 0:
        return -math.inf
    if count == 0:
        return _logsumexp((_log(zero_prob), _log(1.0 - zero_prob) - rate))
    return _log(1.0 - zero_prob) + _poisson_log_mass(count, rate)


def _hurdle_parameters(a: Mapping[str, object]) -> tuple[float, float]:
    """Read a valid hurdle probability and nonnegative Poisson rate.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.

    Returns
    -------
    tuple[float, float]
        The zero probability and rate.

    Raises
    ------
    DistributionError
        If a parameter lies outside its domain.
    """
    zero_prob = real_parameter(a, "zero_prob", "HurdlePoisson")
    rate = real_parameter(a, "rate", "HurdlePoisson")
    if not 0 <= zero_prob <= 1 or not rate >= 0:
        raise DistributionError(
            "HurdlePoisson requires zero_prob in [0, 1] and rate >= 0"
        )
    return zero_prob, rate


def _hurdle_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Draw one value from ``HurdlePoisson``.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    rng : random.Random
        The generator to draw from.

    Returns
    -------
    object
        Zero with the hurdle probability, else a zero-truncated Poisson
        draw using the first-arrival construction, or one at rate zero.
    """
    zero_prob, rate = _hurdle_parameters(a)
    if rng.random() < zero_prob:
        return 0
    u = rng.random()
    remaining = (
        math.log1p((1 - u) * math.expm1(rate))
        if rate <= 8
        else rate + math.log1p(u * math.expm1(-rate))
    )
    count = 1 + _sample_poisson_count(remaining, rng)
    _require_count_sample_capacity(count)
    return count


def _hurdle_density(a: Mapping[str, object], value: object) -> float:
    """The log density of ``HurdlePoisson`` at a point.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    value : object
        The point evaluated.

    Returns
    -------
    float
        ``log pi`` at zero, ``log(1 - pi)`` plus the zero-truncated
        Poisson log mass elsewhere, ``-inf`` below zero.
    """
    count = _integer_observation(value, "HurdlePoisson", float64=True)
    zero_prob, rate = _hurdle_parameters(a)
    if count is None or count < 0:
        return -math.inf
    if count == 0:
        return _log(zero_prob)
    if rate == 0.0:
        return _log(1.0 - zero_prob) if count == 1 else -math.inf
    return (
        _log(1.0 - zero_prob)
        + _poisson_log_mass(count, rate)
        - math.log(-math.expm1(-rate))
    )


def _zoib_parameters(a: Mapping[str, object]) -> tuple[float, float, float, float]:
    """Read valid mean, precision, inflation, and conditional-one parameters.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.

    Returns
    -------
    tuple[float, float, float, float]
        The validated parameters in their declared order.

    Raises
    ------
    DistributionError
        If the mean is not strictly between zero and one, the precision
        is not positive, or a mixture probability is outside the unit interval.
    """
    mu = real_parameter(a, "mu", "ZeroOneInflatedBeta")
    phi = _positive_parameter(a, "phi", "ZeroOneInflatedBeta")
    zoi = real_parameter(a, "zoi", "ZeroOneInflatedBeta")
    coi = real_parameter(a, "coi", "ZeroOneInflatedBeta")
    if not 0 < mu < 1:
        raise DistributionError("ZeroOneInflatedBeta requires 0 < mu < 1")
    if not 0 <= zoi <= 1 or not 0 <= coi <= 1:
        raise DistributionError("ZeroOneInflatedBeta requires zoi and coi in [0, 1]")
    return mu, phi, zoi, coi


def _zoib_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Draw one value from ``ZeroOneInflatedBeta``.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    rng : random.Random
        The generator to draw from.

    Returns
    -------
    object
        An endpoint with the inflation probabilities, else a beta draw in
        the mean-precision parameterization.
    """
    mu, phi, zoi, coi = _zoib_parameters(a)
    if rng.random() < zoi:
        return 1.0 if rng.random() < coi else 0.0
    return rng.betavariate(mu * phi, (1.0 - mu) * phi)


def _zoib_density(a: Mapping[str, object], value: object) -> float:
    """The log density of ``ZeroOneInflatedBeta`` at a point.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    value : object
        The point evaluated.

    Returns
    -------
    float
        ``log(zoi (1 - coi))`` at zero, ``log(zoi coi)`` at one, and
        ``log(1 - zoi)`` plus the beta log density between, ``-inf``
        outside the closed unit interval.
    """
    point = finite_value(value, "ZeroOneInflatedBeta")
    mu, phi, zoi, coi = _zoib_parameters(a)
    if point < 0.0 or point > 1.0:
        return -math.inf
    if point == 0.0:
        return _log(zoi) + (math.log1p(-coi) if coi < 1 else -math.inf)
    if point == 1.0:
        return _log(zoi) + _log(coi)
    first = mu * phi
    second = (1.0 - mu) * phi
    return (
        (math.log1p(-zoi) if zoi < 1 else -math.inf)
        + (first - 1.0) * math.log(point)
        + (second - 1.0) * math.log1p(-point)
        - _log_beta(first, second)
    )


def _optional_bound(a: Mapping[str, object], name: str, family: str) -> float | None:
    """Read an optional interval bound.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    name : str
        ``low`` or ``high``.
    family : str
        The family, for the diagnostic.

    Returns
    -------
    float | None
        The bound, or ``None`` when the parameter is absent or not
        finite, which leaves that side of the interval open.
    """
    if name not in a:
        return None
    return real_parameter(a, name, family)


def _within(
    point: object,
    low: float | None,
    high: float | None,
    *,
    lower_closed: bool = True,
    upper_closed: bool = True,
) -> bool:
    """Whether a point lies in a closed interval with optional ends.

    Parameters
    ----------
    point : object
        A scalar point or nested tuple of coordinates, all of which must
        satisfy the same interval bounds.
    low : float | None
        The lower end, or ``None`` for none.
    high : float | None
        The upper end, or ``None`` for none.

    Returns
    -------
    bool
        True when the point is inside.
    """
    if isinstance(point, tuple):
        return all(
            _within(
                coordinate,
                low,
                high,
                lower_closed=lower_closed,
                upper_closed=upper_closed,
            )
            for coordinate in point
        )
    if not isinstance(point, bool):
        finite_value(point, "Restrict")
    assert isinstance(point, int | float)
    return (low is None or point > low or lower_closed and point == low) and (
        high is None or point < high or upper_closed and point == high
    )


def _base_is_discrete(base: object) -> bool:
    """Whether a nested distribution is discrete.

    Parameters
    ----------
    base : object
        The distribution, which names its family.

    Returns
    -------
    bool
        The law's own discreteness for a hosted law, otherwise the
        registry's discreteness of the family, false for a distribution
        naming none.
    """
    if isinstance(base, HostedLaw):
        return base.discrete
    name = getattr(base, "family", None)
    if not isinstance(name, str) or name not in FAMILIES:
        return False
    return FAMILIES[name].discrete


def _restrict_log_mass_of(
    base: object,
    low: float | None,
    high: float | None,
    *,
    lower_closed: bool = True,
    upper_closed: bool = True,
) -> float:
    """The log mass a base places on an interval.

    Parameters
    ----------
    base : object
        The base distribution.
    low : float | None
        The lower end, or ``None`` for none.
    high : float | None
        The upper end, or ``None`` for none.

    Returns
    -------
    float
        For a continuous base the log of the integral of its density
        over the interval; for a discrete base the log of the sum of its
        mass over the integers in the interval, an open upper end summed
        until the tail is negligible.
    """
    from quivers.qiec._interval import log_interval_mass

    return log_interval_mass(
        base, low, high, lower_closed=lower_closed, upper_closed=upper_closed
    )


def _restrict_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Draw one value from ``Restrict`` by rejection from the base.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    rng : random.Random
        The generator to draw from.

    Returns
    -------
    object
        A base draw inside the interval.

    Raises
    ------
    DistributionError
        If the base places so little mass on the interval that no draw
        lands in it within the attempt budget.
    """
    from quivers.qiec._interval import _closed

    base = _sampleable(a, "base", "Restrict")
    low = _optional_bound(a, "low", "Restrict")
    high = _optional_bound(a, "high", "Restrict")
    if not math.isfinite(_restrict_log_mass(a)):
        raise DistributionError(
            "Restrict sampling requires finite positive interval mass"
        )
    for _ in range(100_000):
        draw = base.sample(rng)  # type: ignore[attr-defined]
        if _within(
            draw,
            low,
            high,
            lower_closed=_closed(a, "lower_closed"),
            upper_closed=_closed(a, "upper_closed"),
        ):
            return draw
    raise DistributionError("Restrict found no base draw inside its interval")


def _restrict_density(a: Mapping[str, object], value: object) -> float:
    """The log density of ``Restrict`` at a point.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    value : object
        The point evaluated.

    Returns
    -------
    float
        The base's log density inside the interval, ``-inf`` outside;
        the restriction is a sub-probability measure, and ``Normalize``
        divides by its mass.
    """
    from quivers.qiec._interval import _closed

    base = _sampleable(a, "base", "Restrict")
    low = _optional_bound(a, "low", "Restrict")
    high = _optional_bound(a, "high", "Restrict")
    if not _within(
        value,
        low,
        high,
        lower_closed=_closed(a, "lower_closed"),
        upper_closed=_closed(a, "upper_closed"),
    ):
        return -math.inf
    return float(base.log_prob(value))  # type: ignore[attr-defined]


def _restrict_log_mass(a: Mapping[str, object]) -> float:
    """The log mass of ``Restrict``: the base's mass on the interval.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.

    Returns
    -------
    float
        The log mass.
    """
    from quivers.qiec._interval import _closed

    base = _sampleable(a, "base", "Restrict")
    return _restrict_log_mass_of(
        base,
        _optional_bound(a, "low", "Restrict"),
        _optional_bound(a, "high", "Restrict"),
        lower_closed=_closed(a, "lower_closed"),
        upper_closed=_closed(a, "upper_closed"),
    )


def _normalizable_base(a: Mapping[str, object]) -> tuple[object, float]:
    """Read the base law and its finite log mass.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters at one position.

    Returns
    -------
    tuple[object, float]
        The unnormalized law and its log mass.

    Raises
    ------
    DistributionError
        If the base mass is zero or nonfinite.
    """
    base = _sampleable(a, "base", "Normalize")
    log_mass = _log_mass_of(base)
    if not math.isfinite(log_mass):
        raise DistributionError("Normalize requires a finite positive measure mass")
    return base, log_mass


def _normalize_log_mass(a: Mapping[str, object]) -> float:
    """Return the log mass of an admitted probability law.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters at one position.

    Returns
    -------
    float
        Zero, the log of unit mass.
    """
    _normalizable_base(a)
    return 0.0


def _normalize_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Draw one value from ``Normalize``.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    rng : random.Random
        The generator to draw from.

    Returns
    -------
    object
        A draw of the base, whose sampler already draws from the
        normalized measure.
    """
    base, _ = _normalizable_base(a)
    return base.sample(rng)  # type: ignore[attr-defined]


def _normalize_density(a: Mapping[str, object], value: object) -> float:
    """The log density of ``Normalize`` at a point.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    value : object
        The point evaluated.

    Returns
    -------
    float
        The base's log density less its log mass.
    """
    base, log_mass = _normalizable_base(a)
    log_density = float(base.log_prob(value))  # type: ignore[attr-defined]
    return log_density - log_mass


def _pointmass_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Draw one value from ``PointMass``.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    rng : random.Random
        The generator, unused.

    Returns
    -------
    object
        The point.
    """
    del rng
    return a["value"]


def _pointmass_density(a: Mapping[str, object], value: object) -> float:
    """The log density of ``PointMass`` at a point.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    value : object
        The point evaluated.

    Returns
    -------
    float
        Zero at the point, ``-inf`` elsewhere: the Dirac measure's
        density against counting measure at its point.
    """
    return 0.0 if value == a["value"] else -math.inf


def _transformed_log_mass(a: Mapping[str, object]) -> float:
    """The log mass of ``Transformed``, which is its base's.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.

    Returns
    -------
    float
        The base's log mass; a bijection moves mass without changing it.
    """
    return _log_mass_of(_sampleable(a, "base", "Transformed"))


def _independent_log_mass(a: Mapping[str, object]) -> float:
    """The log mass of ``Independent``, which is its base's over the plate.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.

    Returns
    -------
    float
        The base's log mass, which a plated base totals over its plate.
    """
    base = _sampleable(a, "base", "Independent")
    _reinterpreted(a, base)
    return _log_mass_of(base)


#: Log masses of the families that are not probability measures, or are
#: built from ones that may not be, by family name; a family absent here
#: has mass one.
LOG_MASSES: Mapping[str, Callable[[Mapping[str, object]], float]] = {
    "Restrict": _restrict_log_mass,
    "Normalize": _normalize_log_mass,
    "Mixture": _mixture_log_mass,
    "Transformed": _transformed_log_mass,
    "Independent": _independent_log_mass,
}


#: Samplers of the families beyond the scalar core, by family name.
def _whole_indices(
    a: Mapping[str, object], name: str, family: str, size: int
) -> tuple[int, ...]:
    """Read a vector of indices below ``size``.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    name : str
        The parameter.
    family : str
        The family, for the diagnostic.
    size : int
        The exclusive upper bound.

    Returns
    -------
    tuple[int, ...]
        The indices.

    Raises
    ------
    DistributionError
        If an entry is not a whole number in ``[0, size)``.
    """
    indices = []
    for item in vector_parameter(a, name, family):
        if not math.isfinite(item) or item != round(item) or not 0 <= item < size:
            raise DistributionError(
                f"{family} {name} holds {item}, not an index below {size}"
            )
        indices.append(int(item))
    return tuple(indices)


def _sparse_from_triples(a: Mapping[str, object], family: str, size: int) -> Matrix:
    """The dense matrix of the ``rows``, ``cols`` and ``values`` triples.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    family : str
        The family, for the diagnostic.
    size : int
        The matrix order.

    Returns
    -------
    Matrix
        The matrix, repeated positions summed.

    Raises
    ------
    DistributionError
        If the triples have different lengths or an index is out of range.
    """
    rows = _whole_indices(a, "rows", family, size)
    cols = _whole_indices(a, "cols", family, size)
    values = vector_parameter(a, "values", family)
    if not len(rows) == len(cols) == len(values):
        raise DistributionError(f"{family} rows, cols and values differ in length")
    matrix = [[0.0] * size for _ in range(size)]
    for row, col, value in zip(rows, cols, values, strict=True):
        matrix[row][col] += value
    return tuple(tuple(row) for row in matrix)


def _row_pivots(matrix: Matrix) -> tuple[tuple[int, ...], float]:
    """Rows of a tall full-rank matrix whose square block is invertible.

    Gaussian elimination with partial pivoting picks one row per column.

    Parameters
    ----------
    matrix : Matrix
        An ``n`` by ``k`` matrix, ``k <= n``.

    Returns
    -------
    tuple[tuple[int, ...], float]
        The ``k`` chosen rows, sorted, and ``log |det|`` of their block.

    Raises
    ------
    DistributionError
        If the matrix does not have full column rank.
    """
    work = [list(row) for row in matrix]
    columns = len(work[0]) if work else 0
    chosen: list[int] = []
    log_det = 0.0
    for column in range(columns):
        candidates = [row for row in range(len(work)) if row not in chosen]
        pivot = max(candidates, key=lambda row: abs(work[row][column]))
        value = work[pivot][column]
        if value == 0.0:
            raise DistributionError("the null space does not have full column rank")
        chosen.append(pivot)
        log_det += math.log(abs(value))
        for row in candidates:
            if row != pivot:
                ratio = work[row][column] / value
                for inner in range(column, columns):
                    work[row][inner] -= ratio * work[pivot][inner]
    return tuple(sorted(chosen)), log_det


def _solve_square(matrix: Matrix, vector: Vector) -> Vector:
    """Solve ``A x = b`` by Gaussian elimination with partial pivoting.

    Parameters
    ----------
    matrix : Matrix
        A square invertible matrix.
    vector : Vector
        The right-hand side.

    Returns
    -------
    Vector
        The solution.

    Raises
    ------
    DistributionError
        If the matrix is singular.
    """
    size = len(matrix)
    work = [[*row, value] for row, value in zip(matrix, vector, strict=True)]
    for column in range(size):
        pivot = max(range(column, size), key=lambda row: abs(work[row][column]))
        if work[pivot][column] == 0.0:
            raise DistributionError("the system is singular")
        work[column], work[pivot] = work[pivot], work[column]
        for row in range(column + 1, size):
            ratio = work[row][column] / work[column][column]
            for inner in range(column, size + 1):
                work[row][inner] -= ratio * work[column][inner]
    solution = [0.0] * size
    for row in range(size - 1, -1, -1):
        total = work[row][size] - math.fsum(
            work[row][inner] * solution[inner] for inner in range(row + 1, size)
        )
        solution[row] = total / work[row][row]
    return tuple(solution)


def _gmrf_structure(
    a: Mapping[str, object],
) -> tuple[Vector, Matrix, tuple[int, ...], Matrix | None, float]:
    """The location, precision, kept sites and null-space terms of a field.

    Parameters
    ----------
    a : Mapping[str, object]
        ``loc``, the precision triples and an optional ``null_space``.

    Returns
    -------
    tuple
        The location, the dense precision, the sites outside the null-space
        pivots, the null-space basis or None, and
        ``log det(V^T V) - 2 log |det V_I|`` (zero for a proper field).

    Raises
    ------
    DistributionError
        If a parameter is malformed.
    """
    loc = vector_parameter(a, "loc", "GaussianMarkov")
    size = len(loc)
    precision = _sparse_from_triples(a, "GaussianMarkov", size)
    if "null_space" not in a:
        return loc, precision, tuple(range(size)), None, 0.0
    basis = _as_matrix(a["null_space"], "GaussianMarkov null_space")
    if len(basis) != size or not basis[0] or len(basis[0]) >= size:
        raise DistributionError("GaussianMarkov null space must be n by k with k < n")
    pivots, log_block = _row_pivots(basis)
    gram = _matmul(_transpose(basis), basis)
    volume = _log_det_from_cholesky(_cholesky(gram, "null-space Gram matrix"))
    kept = tuple(index for index in range(size) if index not in pivots)
    return loc, precision, kept, basis, volume - 2.0 * log_block


def _gmrf_constraint(
    a: Mapping[str, object], precision: Matrix, size: int
) -> tuple[Matrix, Vector, Matrix, Matrix] | None:
    """The linear constraint ``A x = e`` of a field and its kriging terms.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    precision : Matrix
        The dense precision ``Q``.
    size : int
        The number of sites.

    Returns
    -------
    tuple[Matrix, Vector, Matrix, Matrix] or None
        ``A``, ``e``, the gain ``Q^{-1} A^T`` and the Cholesky factor of
        ``S = A Q^{-1} A^T``; None for an unconstrained field.

    Raises
    ------
    DistributionError
        If the constraint is incomplete, malformed, or given with a null
        space.
    """
    given = ("constraint_matrix" in a, "constraint_value" in a)
    if given == (False, False):
        return None
    if given != (True, True):
        raise DistributionError(
            "GaussianMarkov constraint_matrix and constraint_value go together"
        )
    if "null_space" in a:
        raise DistributionError(
            "an intrinsic GaussianMarkov field is constrained by its null space; "
            "linear constraints apply to proper fields"
        )
    matrix = _as_matrix(a["constraint_matrix"], "GaussianMarkov constraint_matrix")
    value = vector_parameter(a, "constraint_value", "GaussianMarkov")
    if len(matrix[0]) != size or len(matrix) != len(value) or len(matrix) >= size:
        raise DistributionError(
            "GaussianMarkov constraint_matrix must be k by n with one value per row"
        )
    factor = _cholesky(precision, "GaussianMarkov precision")
    columns = tuple(_spd_solve(factor, row) for row in matrix)
    gain = _transpose(columns)
    system = _matmul(matrix, gain)
    return matrix, value, gain, _cholesky(system, "GaussianMarkov constraint system")


def _gmrf_density(a: Mapping[str, object], value: object) -> float:
    """Score a point under ``GaussianMarkov``.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    value : object
        A vector of the location's width.

    Returns
    -------
    float
        ``-(r/2) log 2 pi + (1/2) log|Q|^* - (1/2)(x - mu)^T Q (x - mu)``, with
        ``r`` the rank and ``|Q|^*`` the determinant, or for an intrinsic
        field the pseudo-determinant from a principal minor.

    Raises
    ------
    DistributionError
        If the parameters are invalid or the point has the wrong width.
    """
    loc, precision, kept, basis, volume = _gmrf_structure(a)
    point = _as_vector(value, "GaussianMarkov point")
    if len(point) != len(loc):
        raise DistributionError("GaussianMarkov point has the wrong event width")
    residual = tuple(x - mean for x, mean in zip(point, loc, strict=True))
    quadratic = math.fsum(
        residual[i] * precision[i][j] * residual[j]
        for i in range(len(loc))
        for j in range(len(loc))
    )
    minor = tuple(tuple(precision[i][j] for j in kept) for i in kept)
    log_det = (
        _log_det_from_cholesky(_cholesky(minor, "GaussianMarkov precision")) + volume
    )
    result = (
        -0.5 * len(kept) * math.log(2.0 * math.pi) + 0.5 * log_det - 0.5 * quadratic
    )
    constraint = _gmrf_constraint(a, precision, len(loc))
    if constraint is None:
        return result
    matrix, target, _, system = constraint
    # The density on the affine subspace: the full density, less the
    # Gaussian law of A x at e, less the volume of the map A.
    misfit = tuple(
        value - math.fsum(row[i] * loc[i] for i in range(len(loc)))
        for row, value in zip(matrix, target, strict=True)
    )
    whitened = _spd_solve(system, misfit)
    constraint_density = (
        -0.5 * len(target) * math.log(2.0 * math.pi)
        - 0.5 * _log_det_from_cholesky(system)
        - 0.5 * math.fsum(m * w for m, w in zip(misfit, whitened, strict=True))
    )
    volume_map = _log_det_from_cholesky(
        _cholesky(_matmul(matrix, _transpose(matrix)), "constraint Gram matrix")
    )
    return result - constraint_density - 0.5 * volume_map


def _gmrf_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Draw from ``GaussianMarkov`` by Cholesky back-substitution.

    An intrinsic field draws the proper field on the kept sites with the
    pivot sites at zero and projects onto the range of the precision.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    rng : random.Random
        Explicit host random stream.

    Returns
    -------
    object
        One vector draw.

    Raises
    ------
    DistributionError
        If the parameters are invalid.
    """
    loc, precision, kept, basis, _ = _gmrf_structure(a)
    minor = tuple(tuple(precision[i][j] for j in kept) for i in kept)
    factor = _cholesky(minor, "GaussianMarkov precision")
    noise = tuple(rng.gauss(0.0, 1.0) for _ in kept)
    partial = _solve_upper(_transpose(factor), noise)
    draw = [0.0] * len(loc)
    for index, value in zip(kept, partial, strict=True):
        draw[index] = value
    if basis is not None:
        gram = _cholesky(_matmul(_transpose(basis), basis), "null-space Gram matrix")
        projection = tuple(
            math.fsum(basis[i][j] * draw[i] for i in range(len(loc)))
            for j in range(len(basis[0]))
        )
        coefficients = _spd_solve(gram, projection)
        draw = [
            draw[i] - math.fsum(basis[i][j] * c for j, c in enumerate(coefficients))
            for i in range(len(loc))
        ]
    point = tuple(mean + value for mean, value in zip(loc, draw, strict=True))
    constraint = _gmrf_constraint(a, precision, len(loc))
    if constraint is None:
        return point
    matrix, target, gain, system = constraint
    misfit = tuple(
        math.fsum(row[i] * point[i] for i in range(len(loc))) - value
        for row, value in zip(matrix, target, strict=True)
    )
    weights = _spd_solve(system, misfit)
    return tuple(
        point[i] - math.fsum(gain[i][j] * w for j, w in enumerate(weights))
        for i in range(len(loc))
    )


def _series_masks(
    a: Mapping[str, object], family: str, size: int
) -> tuple[tuple[bool, ...], tuple[int, ...]]:
    """The observed mask and the segment of every sample.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    family : str
        The family, for the diagnostic.
    size : int
        The series length.

    Returns
    -------
    tuple[tuple[bool, ...], tuple[int, ...]]
        Observed flags and segment indices from zero.

    Raises
    ------
    DistributionError
        If a mask has the wrong length.
    """
    masks = []
    for name, default in (("observed", True), ("first", False)):
        if name not in a:
            masks.append((default,) * size)
            continue
        flags = tuple(item != 0.0 for item in vector_parameter(a, name, family))
        if len(flags) != size:
            raise DistributionError(
                f"{family} {name} has {len(flags)} entries for a length-{size} series"
            )
        masks.append(flags)
    observed, first = masks
    segment, current = [], -1
    for index, start in enumerate(first):
        if index == 0 or start:
            current += 1
        segment.append(current)
    return observed, tuple(segment)


def _series_log_density(
    residual: Vector, covariance: Matrix, df: float | None
) -> float:
    """Gaussian or multivariate Student log density of one segment.

    Parameters
    ----------
    residual : Vector
        Observed residuals of the segment.
    covariance : Matrix
        Their covariance, or Student scale matrix.
    df : float or None
        Student degrees of freedom; None for Gaussian.

    Returns
    -------
    float
        The log density; minus infinity when the covariance is not positive
        definite.
    """
    width = len(residual)
    if width == 0:
        return 0.0
    try:
        factor = _cholesky(covariance, "series covariance")
    except DistributionError:
        return -math.inf
    whitened = _solve_lower(factor, residual)
    quadratic = math.fsum(value * value for value in whitened)
    log_det = _log_det_from_cholesky(factor)
    if df is None:
        return -0.5 * (width * math.log(2.0 * math.pi) + log_det + quadratic)
    return (
        _log_gamma_increment(df / 2, width / 2)
        - width / 2 * (math.log(df) + math.log(math.pi))
        - 0.5 * log_det
        - (df + width) / 2 * math.log1p(quadratic / df)
    )


def _student_radius_draw(df: float | None, rng: random.Random) -> float:
    """One ``sqrt(nu / chi2_nu)`` multiplier, or one for a Gaussian law.

    Parameters
    ----------
    df : float or None
        Degrees of freedom.
    rng : random.Random
        Explicit host random stream.

    Returns
    -------
    float
        The multiplier.

    Raises
    ------
    DistributionError
        If the multiplier exceeds finite host capacity.
    """
    if df is None:
        return 1.0
    log_scale = (math.log(df / 2) - _log_standard_gamma(df / 2, rng)) / 2
    if log_scale > _LOG_FLOAT_MAX:
        raise DistributionError("Student radius exceeds finite host capacity")
    return math.exp(log_scale)


def _segmented_density(
    a: Mapping[str, object],
    family: str,
    value: object,
    covariance: Callable[[tuple[int, ...]], Matrix],
    whole: bool,
) -> float:
    """Score a series segment by segment from its covariance.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters, ``loc`` and the masks among them.
    family : str
        The family, for the diagnostic.
    value : object
        The series.
    covariance : Callable
        The covariance of the samples at given positions of one segment.
    whole : bool
        Whether the whole series is one segment whatever ``first`` says.

    Returns
    -------
    float
        The sum of the segments' log densities.

    Raises
    ------
    DistributionError
        If the parameters are malformed or the series has the wrong length.
    """
    loc = vector_parameter(a, "loc", family)
    point = _as_vector(value, f"{family} series")
    if len(point) != len(loc):
        raise DistributionError(f"{family} series has the wrong length")
    observed, segment = _series_masks(a, family, len(loc))
    if whole:
        segment = (0,) * len(loc)
    df = _positive_parameter(a, "df", family) if "df" in a else None
    total = 0.0
    for current in range(segment[-1] + 1):
        positions = tuple(
            index
            for index in range(len(loc))
            if segment[index] == current and observed[index]
        )
        residual = tuple(point[index] - loc[index] for index in positions)
        total += _series_log_density(residual, covariance(positions), df)
    return total


def _segmented_sample(
    a: Mapping[str, object],
    family: str,
    rng: random.Random,
    covariance: Callable[[tuple[int, ...]], Matrix],
) -> object:
    """Draw a series segment by segment from its covariance.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    family : str
        The family, for the diagnostic.
    rng : random.Random
        Explicit host random stream.
    covariance : Callable
        The covariance of the samples at given positions of one segment.

    Returns
    -------
    object
        One series, every sample included.

    Raises
    ------
    DistributionError
        If the parameters are invalid.
    """
    loc = vector_parameter(a, "loc", family)
    _, segment = _series_masks(a, family, len(loc))
    df = _positive_parameter(a, "df", family) if "df" in a else None
    draw = list(loc)
    for current in range(segment[-1] + 1):
        positions = tuple(
            index for index in range(len(loc)) if segment[index] == current
        )
        factor = _cholesky(covariance(positions), f"{family} covariance")
        radius = _student_radius_draw(df, rng)
        values = _draw_mvn(tuple(0.0 for _ in positions), factor, rng)
        for index, value in zip(positions, values, strict=True):
            draw[index] += radius * value
    return tuple(draw)


def _ar_stationary(ar: Vector) -> bool:
    """Whether AR coefficients are stationary, by the step-down recursion.

    Parameters
    ----------
    ar : Vector
        Coefficients ``phi_1 .. phi_p``.

    Returns
    -------
    bool
        Whether every partial autocorrelation lies in ``(-1, 1)``.
    """
    current = list(ar)
    while current:
        reflection = current[-1]
        if not math.isfinite(reflection) or abs(reflection) >= 1.0:
            return False
        order = len(current) - 1
        current = [
            (current[j] + reflection * current[order - 1 - j])
            / (1.0 - reflection * reflection)
            for j in range(order)
        ]
    return True


def _arma_autocovariances(ar: Vector, ma: Vector, variance: float, lags: int) -> Vector:
    """Exact ARMA autocovariances ``gamma_0 .. gamma_{lags-1}``.

    Parameters
    ----------
    ar, ma : Vector
        Stationary AR and MA coefficients.
    variance : float
        Innovation variance.
    lags : int
        Number of lags.

    Returns
    -------
    Vector
        The autocovariances.
    """
    p, q = len(ar), len(ma)
    psi = [1.0]
    for j in range(1, q + 1):
        value = ma[j - 1] + math.fsum(
            ar[i - 1] * psi[j - i] for i in range(1, min(j, p) + 1)
        )
        psi.append(value)
    theta = (1.0, *ma)
    span = max(p, q) + 1
    right = [
        variance * math.fsum(theta[j] * psi[j - k] for j in range(k, q + 1))
        for k in range(span)
    ]
    system = [
        [1.0 if row == col else 0.0 for col in range(p + 1)] for row in range(p + 1)
    ]
    for k in range(p + 1):
        for i in range(1, p + 1):
            system[k][abs(k - i)] -= ar[i - 1]
    values = list(
        _solve_square(tuple(tuple(row) for row in system), tuple(right[: p + 1]))
    )
    for k in range(p + 1, lags):
        values.append(
            (right[k] if k < span else 0.0)
            + math.fsum(ar[i - 1] * values[k - i] for i in range(1, p + 1))
        )
    return tuple(values[:lags])


def _arma_covariance(
    a: Mapping[str, object],
) -> Callable[[tuple[int, ...]], Matrix] | None:
    """The segment covariance of ``ArmaSeries``, or None for invalid parameters.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.

    Returns
    -------
    Callable or None
        Positions to covariance; None when the AR part is not stationary or
        a scale is out of range.
    """
    loc = vector_parameter(a, "loc", "ArmaSeries")
    scale = real_parameter(a, "scale", "ArmaSeries")
    ar = vector_parameter(a, "ar", "ArmaSeries") if "ar" in a else ()
    ma = vector_parameter(a, "ma", "ArmaSeries") if "ma" in a else ()
    white = real_parameter(a, "white", "ArmaSeries") if "white" in a else 0.0
    if not scale > 0.0 or not white >= 0.0 or not _ar_stationary(ar):
        return None
    gamma = _arma_autocovariances(ar, ma, scale * scale, len(loc))
    noise = white * white

    def covariance(positions: tuple[int, ...]) -> Matrix:
        """Extract the covariance at the observed positions.

        Parameters
        ----------
        positions : tuple[int, ...]
            The observed positions within this segment.

        Returns
        -------
        Matrix
            The stationary covariance submatrix, including observation noise
            on its diagonal.
        """
        return tuple(
            tuple(gamma[abs(i - j)] + (noise if i == j else 0.0) for j in positions)
            for i in positions
        )

    return covariance


def _arma_density(a: Mapping[str, object], value: object) -> float:
    """Score a series under ``ArmaSeries`` from its dense segment covariances.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    value : object
        The series; unobserved samples are ignored.

    Returns
    -------
    float
        The exact log density of the observed samples; minus infinity for
        nonstationary coefficients or out-of-range scales.

    Raises
    ------
    DistributionError
        If a parameter is malformed.
    """
    covariance = _arma_covariance(a)
    if covariance is None:
        return -math.inf
    return _segmented_density(a, "ArmaSeries", value, covariance, whole=False)


def _arma_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Draw a series of ``ArmaSeries``.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    rng : random.Random
        Explicit host random stream.

    Returns
    -------
    object
        One series.

    Raises
    ------
    DistributionError
        If the parameters are invalid.
    """
    covariance = _arma_covariance(a)
    if covariance is None:
        raise DistributionError("cannot sample an ARMA law with invalid parameters")
    return _segmented_sample(a, "ArmaSeries", rng, covariance)


def _given_covariance(a: Mapping[str, object]) -> Callable[[tuple[int, ...]], Matrix]:
    """The segment covariance of ``CovarianceSeries``.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.

    Returns
    -------
    Callable
        Positions to the corresponding block.

    Raises
    ------
    DistributionError
        If the covariance is not square of the location's length.
    """
    size = len(vector_parameter(a, "loc", "CovarianceSeries"))
    matrix = _as_matrix(a["covariance"], "CovarianceSeries covariance")
    if len(matrix) != size or any(len(row) != size for row in matrix):
        raise DistributionError("CovarianceSeries covariance has the wrong shape")

    def covariance(positions: tuple[int, ...]) -> Matrix:
        """Extract the covariance at the observed positions.

        Parameters
        ----------
        positions : tuple[int, ...]
            The observed positions within this segment.

        Returns
        -------
        Matrix
            The submatrix of the specified covariance.
        """
        return tuple(tuple(matrix[i][j] for j in positions) for i in positions)

    return covariance


def _covariance_series_density(a: Mapping[str, object], value: object) -> float:
    """Score a series under ``CovarianceSeries``.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    value : object
        The series.

    Returns
    -------
    float
        The log density of the observed samples; minus infinity where a block
        is not positive definite.

    Raises
    ------
    DistributionError
        If a parameter is malformed.
    """
    return _segmented_density(
        a, "CovarianceSeries", value, _given_covariance(a), whole=False
    )


def _covariance_series_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Draw a series of ``CovarianceSeries``.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    rng : random.Random
        Explicit host random stream.

    Returns
    -------
    object
        One series.

    Raises
    ------
    DistributionError
        If a block is not positive definite.
    """
    return _segmented_sample(a, "CovarianceSeries", rng, _given_covariance(a))


def _sar_operator_dense(a: Mapping[str, object]) -> tuple[Matrix, float]:
    """``I - rho W`` and the innovation scale of ``SarSeries``.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.

    Returns
    -------
    tuple[Matrix, float]
        The operator and the scale.

    Raises
    ------
    DistributionError
        If a parameter is malformed or the scale is not positive.
    """
    size = len(vector_parameter(a, "loc", "SarSeries"))
    weights = _sparse_from_triples(a, "SarSeries", size)
    rho = real_parameter(a, "rho", "SarSeries")
    scale = _positive_parameter(a, "scale", "SarSeries")
    operator = tuple(
        tuple((1.0 if i == j else 0.0) - rho * weights[i][j] for j in range(size))
        for i in range(size)
    )
    return operator, scale


def _sar_covariance(a: Mapping[str, object]) -> Callable[[tuple[int, ...]], Matrix]:
    """The covariance ``s^2 (A^T A)^{-1}`` of ``SarSeries``, ``A = I - rho W``.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.

    Returns
    -------
    Callable
        Positions to the corresponding block.

    Raises
    ------
    DistributionError
        If the operator is singular.
    """
    operator, scale = _sar_operator_dense(a)
    precision = _matmul(_transpose(operator), operator)
    inverse = _spd_inverse(_cholesky(precision, "SarSeries precision"))
    variance = scale * scale

    def covariance(positions: tuple[int, ...]) -> Matrix:
        """Extract the covariance at the observed positions.

        Parameters
        ----------
        positions : tuple[int, ...]
            The observed positions within this segment.

        Returns
        -------
        Matrix
            The scaled inverse precision restricted to the observed indices.
        """
        return tuple(
            tuple(variance * inverse[i][j] for j in positions) for i in positions
        )

    return covariance


def _sar_density(a: Mapping[str, object], value: object) -> float:
    """Score a series under ``SarSeries``, one segment.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    value : object
        The series.

    Returns
    -------
    float
        The log density of the observed samples.

    Raises
    ------
    DistributionError
        If a parameter is malformed or the operator singular.
    """
    return _segmented_density(a, "SarSeries", value, _sar_covariance(a), whole=True)


def _sar_sample(a: Mapping[str, object], rng: random.Random) -> object:
    """Draw ``mu + (I - rho W)^{-1} e`` from ``SarSeries``.

    Parameters
    ----------
    a : Mapping[str, object]
        The family's named parameters.
    rng : random.Random
        Explicit host random stream.

    Returns
    -------
    object
        One series.

    Raises
    ------
    DistributionError
        If a parameter is malformed or the operator singular.
    """
    loc = vector_parameter(a, "loc", "SarSeries")
    operator, scale = _sar_operator_dense(a)
    df = _positive_parameter(a, "df", "SarSeries") if "df" in a else None
    radius = _student_radius_draw(df, rng)
    noise = tuple(scale * rng.gauss(0.0, 1.0) for _ in loc)
    solution = _solve_square(operator, noise)
    return tuple(
        mean + radius * value for mean, value in zip(loc, solution, strict=True)
    )


SAMPLERS: Mapping[str, Sampler] = {
    "LogitNormal": _logitnormal_sample,
    "LogGamma": _loggamma_sample,
    "LogitBeta": _logitbeta_sample,
    "TruncatedNormal": _truncatednormal_sample,
    "Gumbel": _gumbel_sample,
    "Chi2": _chi2_sample,
    "HalfCauchy": _halfcauchy_sample,
    "InverseGamma": _inversegamma_sample,
    "Weibull": _weibull_sample,
    "Pareto": _pareto_sample,
    "Kumaraswamy": _kumaraswamy_sample,
    "ContinuousBernoulli": _continuousbernoulli_sample,
    "FisherSnedecor": _fishersnedecor_sample,
    "RelaxedBernoulli": _relaxedbernoulli_sample,
    "Logistic": _logistic_sample,
    "HalfStudentT": _halfstudentt_sample,
    "VonMises": _vonmises_sample,
    "Horseshoe": _horseshoe_sample,
    "NegativeBinomial": _negativebinomial_sample,
    "BetaBinomial": _betabinomial_sample,
    "OrderedLogistic": _orderedlogistic_sample,
    "OrderedProbit": _orderedprobit_sample,
    "OneHotCategorical": _onehotcategorical_sample,
    "RelaxedOneHotCategorical": _relaxedonehot_sample,
    "LogisticNormal": _logisticnormal_sample,
    "MixtureNormal": _mixturenormal_sample,
    "AdditiveLogRatioNormal": _alr_sample,
    "MultivariateNormal": _mvn_sample,
    "MultivariateStudentT": _mvstudent_sample,
    "GroupLaplace": _group_laplace_sample,
    "GaussianMarkov": _gmrf_sample,
    "ArmaSeries": _arma_sample,
    "CovarianceSeries": _covariance_series_sample,
    "SarSeries": _sar_sample,
    "LowRankMVN": _lowrankmvn_sample,
    "GP": _gp_sample,
    "Wishart": _wishart_sample,
    "ComplexNormal": _complex_normal_sample,
    "ComplexWishart": _complex_wishart_sample,
    "InverseWishart": _inversewishart_sample,
    "MatrixNormal": _matrixnormal_sample,
    "LKJCholesky": _lkjcholesky_sample,
    "LKJCorrelationFactor": _lkjfactor_sample,
    "Mixture": _mixture_sample,
    "Independent": _independent_sample,
    "Transformed": _transformed_sample,
    "Truncated": _truncated_sample,
    "Restrict": _restrict_sample,
    "Normalize": _normalize_sample,
    "PointMass": _pointmass_sample,
    "ZeroInflatedPoisson": _zip_sample,
    "HurdlePoisson": _hurdle_sample,
    "ZeroOneInflatedBeta": _zoib_sample,
}

#: Log densities of the families beyond the scalar core, by family name.
DENSITIES: Mapping[str, Density] = {
    "LogitNormal": _logitnormal_density,
    "LogGamma": _loggamma_density,
    "LogitBeta": _logitbeta_density,
    "TruncatedNormal": _truncatednormal_density,
    "Gumbel": _gumbel_density,
    "Chi2": _chi2_density,
    "HalfCauchy": _halfcauchy_density,
    "InverseGamma": _inversegamma_density,
    "Weibull": _weibull_density,
    "Pareto": _pareto_density,
    "Kumaraswamy": _kumaraswamy_density,
    "ContinuousBernoulli": _continuousbernoulli_density,
    "FisherSnedecor": _fishersnedecor_density,
    "RelaxedBernoulli": _relaxedbernoulli_density,
    "Logistic": _logistic_density,
    "HalfStudentT": _halfstudentt_density,
    "VonMises": _vonmises_density,
    "Horseshoe": _horseshoe_density,
    "NegativeBinomial": _negativebinomial_density,
    "BetaBinomial": _betabinomial_density,
    "OrderedLogistic": _orderedlogistic_density,
    "OrderedProbit": _orderedprobit_density,
    "OneHotCategorical": _onehotcategorical_density,
    "RelaxedOneHotCategorical": _relaxedonehot_density,
    "LogisticNormal": _logisticnormal_density,
    "MixtureNormal": _mixturenormal_density,
    "AdditiveLogRatioNormal": _alr_density,
    "MultivariateNormal": _mvn_density,
    "MultivariateStudentT": _mvstudent_density,
    "GroupLaplace": _group_laplace_density,
    "GaussianMarkov": _gmrf_density,
    "ArmaSeries": _arma_density,
    "CovarianceSeries": _covariance_series_density,
    "SarSeries": _sar_density,
    "LowRankMVN": _lowrankmvn_density,
    "GP": _gp_density,
    "Wishart": _wishart_density,
    "ComplexNormal": _complex_normal_density,
    "ComplexWishart": _complex_wishart_density,
    "InverseWishart": _inversewishart_density,
    "MatrixNormal": _matrixnormal_density,
    "LKJCholesky": _lkjcholesky_density,
    "LKJCorrelationFactor": _lkjfactor_density,
    "Mixture": _mixture_density,
    "Independent": _independent_density,
    "Transformed": _transformed_density,
    "Truncated": _truncated_density,
    "Restrict": _restrict_density,
    "Normalize": _normalize_density,
    "PointMass": _pointmass_density,
    "ZeroInflatedPoisson": _zip_density,
    "HurdlePoisson": _hurdle_density,
    "ZeroOneInflatedBeta": _zoib_density,
}


__all__: list[str] = []
