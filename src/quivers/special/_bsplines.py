"""B-spline bases of any degree, their derivatives and antiderivatives, and bases built on them.

A knot vector ``t_0 <= ... <= t_{m-1}`` and a degree ``p`` give
``K = m - p - 1`` B-splines ``B_{i,p}``, defined by the Cox-de Boor recurrence

.. math::

    B_{i,0}(x) = [t_i \\le x < t_{i+1}], \\qquad
    B_{i,p}(x) = \\frac{x - t_i}{t_{i+p} - t_i} B_{i,p-1}(x)
    + \\frac{t_{i+p+1} - x}{t_{i+p+1} - t_{i+1}} B_{i+1,p-1}(x),

with a term of zero denominator dropped. The *domain* is
``[t_p, t_{m-p-1}]``; the basis sums to one there. A point outside the domain
continues the polynomial piece of the nearest interval of the domain, and the
upper end of the domain belongs to its last nonempty interval, as
``scipy.interpolate.BSpline`` with ``extrapolate=True`` evaluates (and so as
the formula interface's ``bs()`` design inside its boundary knots).

Each point's ``p + 1`` nonzero B-splines are computed by the triangular
scheme of de Boor (Piegl and Tiller, *The NURBS Book*, algorithm A2.2) for all
points at once and scattered into their columns, so a basis costs
``O(N p^2)`` for ``N`` points whatever ``K``. Every operation is a
differentiable Torch operation: the basis is differentiable in the points
and in the knots.

Derivatives use ``B'_{i,p} = p B_{i,p-1} / (t_{i+p} - t_i) - p B_{i+1,p-1} / (t_{i+p+1} - t_{i+1})``,
applied to the basis of lower degree on the same knots; antiderivatives use
``integral B_{i,p} = (t_{i+p+1} - t_i) / (p + 1) sum_{j > i} B_{j,p+1}`` on
the knots with each end repeated once more, anchored to vanish with all
lower antiderivatives at the start of the domain.
"""

from __future__ import annotations

import math

import torch


def _knots(knots: torch.Tensor | tuple[float, ...], degree: int) -> torch.Tensor:
    """Validate a knot vector for a degree.

    Parameters
    ----------
    knots : torch.Tensor | tuple[float, ...]
        A one-dimensional knot vector.
    degree : int
        The degree.

    Returns
    -------
    torch.Tensor
        The knots as a floating tensor.

    Raises
    ------
    ValueError
        If the degree is negative, the knots are not one-dimensional,
        finite and nondecreasing, there are too few for one B-spline, or
        the domain is empty.
    """
    if isinstance(degree, bool) or not isinstance(degree, int) or degree < 0:
        raise ValueError(f"a B-spline degree is a nonnegative integer, not {degree!r}")
    vector = knots if isinstance(knots, torch.Tensor) else torch.as_tensor(knots)
    if not vector.is_floating_point():
        vector = vector.to(torch.get_default_dtype())
    if vector.dim() != 1:
        raise ValueError("B-spline knots form a one-dimensional vector")
    if vector.shape[0] < degree + 2:
        raise ValueError(
            f"degree {degree} B-splines need at least {degree + 2} knots, "
            f"not {vector.shape[0]}"
        )
    detached = vector.detach()
    if not bool(torch.isfinite(detached).all()):
        raise ValueError("B-spline knots must be finite")
    if bool((detached[1:] < detached[:-1]).any()):
        raise ValueError("B-spline knots must be nondecreasing")
    count = vector.shape[0]
    if not bool(detached[count - degree - 1] > detached[degree]):
        raise ValueError(
            "the B-spline domain [t_p, t_{m-p-1}] is empty: its end knots coincide"
        )
    return vector


def _intervals(x: torch.Tensor, knots: torch.Tensor, degree: int) -> torch.Tensor:
    """The knot interval whose polynomial piece each point evaluates.

    Parameters
    ----------
    x : torch.Tensor
        Points, flat.
    knots : torch.Tensor
        The knot vector.
    degree : int
        The degree that fixes the domain.

    Returns
    -------
    torch.Tensor
        Indices ``j`` with ``t_j < t_{j+1}``, ``degree <= j <= m - degree - 2``:
        the interval containing the point, the last nonempty one for the upper
        end, and the nearest one of the domain outside it.
    """
    detached = knots.detach()
    count = knots.shape[0]
    lower = int(torch.searchsorted(detached, detached[degree], right=True)) - 1
    upper = int(torch.searchsorted(detached, detached[count - degree - 1])) - 1
    found = torch.searchsorted(detached, x.detach().contiguous(), right=True) - 1
    return found.clamp(min=lower, max=upper)


def _nonzero(
    x: torch.Tensor, knots: torch.Tensor, interval: torch.Tensor, degree: int
) -> torch.Tensor:
    """The ``degree + 1`` B-splines of a degree that are nonzero on each point's interval.

    Parameters
    ----------
    x : torch.Tensor
        Flat points.
    knots : torch.Tensor
        The knot vector.
    interval : torch.Tensor
        Each point's interval ``j``.
    degree : int
        The degree ``q``.

    Returns
    -------
    torch.Tensor
        Shape ``(N, q + 1)``: ``B_{j-q+r, q}(x)`` for ``r = 0..q``, the
        polynomial pieces of interval ``j`` (extrapolated off it).
    """
    count = knots.shape[0]
    values = [torch.ones_like(x)]
    left: list[torch.Tensor] = [torch.zeros_like(x)]
    right: list[torch.Tensor] = [torch.zeros_like(x)]
    for r in range(1, degree + 1):
        left.append(x - knots[(interval + 1 - r).clamp(0, count - 1)])
        right.append(knots[(interval + r).clamp(0, count - 1)] - x)
        saved = torch.zeros_like(x)
        following: list[torch.Tensor] = []
        for s in range(r):
            # The denominator t_{j+s+1} - t_{j+s+1-r} spans interval j, which
            # is nonempty, so it is positive.
            temp = values[s] / (right[s + 1] + left[r - s])
            following.append(saved + right[s + 1] * temp)
            saved = left[r - s] * temp
        following.append(saved)
        values = following
    return torch.stack(values, dim=-1)


def _scatter(
    local: torch.Tensor, interval: torch.Tensor, degree: int, columns: int
) -> torch.Tensor:
    """Place each point's nonzero B-splines in their columns.

    Parameters
    ----------
    local : torch.Tensor
        Shape ``(N, degree + 1)``, the B-splines ``j - degree .. j``.
    interval : torch.Tensor
        Each point's interval ``j``.
    degree : int
        The degree of ``local``.
    columns : int
        The number of B-splines of that degree.

    Returns
    -------
    torch.Tensor
        Shape ``(N, columns)``.
    """
    offsets = torch.arange(degree + 1, device=interval.device)
    index = (interval.unsqueeze(-1) - degree + offsets).clamp(0, columns - 1)
    result = torch.zeros(
        (local.shape[0], columns), dtype=local.dtype, device=local.device
    )
    return result.scatter_add(-1, index, local)


def _basis_on(
    x: torch.Tensor, knots: torch.Tensor, degree: int, interval: torch.Tensor
) -> torch.Tensor:
    """The full basis of one degree on a knot vector, from given intervals.

    Parameters
    ----------
    x : torch.Tensor
        Flat points.
    knots : torch.Tensor
        The knot vector.
    degree : int
        The degree.
    interval : torch.Tensor
        Each point's interval.

    Returns
    -------
    torch.Tensor
        Shape ``(N, m - degree - 1)``.
    """
    columns = knots.shape[0] - degree - 1
    return _scatter(_nonzero(x, knots, interval, degree), interval, degree, columns)


def _differentiate(
    basis: torch.Tensor, knots: torch.Tensor, degree: int
) -> torch.Tensor:
    """The derivatives of degree-``degree`` B-splines from the basis one degree below.

    Parameters
    ----------
    basis : torch.Tensor
        Shape ``(N, m - degree)``, the degree ``degree - 1`` basis.
    knots : torch.Tensor
        The knot vector.
    degree : int
        The degree being differentiated, at least one.

    Returns
    -------
    torch.Tensor
        Shape ``(N, m - degree - 1)``.
    """
    count = knots.shape[0] - degree - 1
    index = torch.arange(count, device=knots.device)
    first = knots[index + degree] - knots[index]
    second = knots[index + degree + 1] - knots[index + 1]
    safe_first = torch.where(first > 0, first, torch.ones_like(first))
    safe_second = torch.where(second > 0, second, torch.ones_like(second))
    head = torch.where(first > 0, degree / safe_first, torch.zeros_like(first))
    tail = torch.where(second > 0, degree / safe_second, torch.zeros_like(second))
    return basis[..., :count] * head - basis[..., 1 : count + 1] * tail


def _antiderivative_map(knots: torch.Tensor, degree: int) -> torch.Tensor:
    """The matrix from the degree ``p + 1`` basis on extended knots to the antiderivatives.

    Parameters
    ----------
    knots : torch.Tensor
        The knot vector ``t``.
    degree : int
        The degree ``p``.

    Returns
    -------
    torch.Tensor
        Shape ``(m - p, m - p - 1)``: column ``i`` holds
        ``(t_{i+p+1} - t_i) / (p + 1)`` in rows ``j > i``, so that
        ``B_{p+1}[t'] @ map`` is an antiderivative of ``B_p[t]``, with ``t'``
        the knots with each end repeated once more.
    """
    count = knots.shape[0] - degree - 1
    index = torch.arange(count, device=knots.device)
    width = (knots[index + degree + 1] - knots[index]) / (degree + 1)
    rows = torch.arange(count + 1, device=knots.device).unsqueeze(-1)
    below = (rows > index.unsqueeze(0)).to(knots.dtype)
    return below * width.unsqueeze(0)


def _extend(knots: torch.Tensor) -> torch.Tensor:
    """The knot vector with its first and last knots repeated once more.

    Parameters
    ----------
    knots : torch.Tensor
        The knot vector.

    Returns
    -------
    torch.Tensor
        ``(t_0, t_0, ..., t_{m-1}, t_{m-1})``.
    """
    return torch.cat([knots[:1], knots, knots[-1:]])


def _design(
    x: torch.Tensor, knots: torch.Tensor, degree: int, derivative: int
) -> torch.Tensor:
    """The basis, a derivative of it, or an anchored antiderivative, at flat points.

    Parameters
    ----------
    x : torch.Tensor
        Flat points.
    knots : torch.Tensor
        A validated knot vector.
    degree : int
        The degree.
    derivative : int
        The derivative order, or minus the antiderivative order.

    Returns
    -------
    torch.Tensor
        Shape ``(N, m - degree - 1)``.
    """
    interval = _intervals(x, knots, degree)
    columns = knots.shape[0] - degree - 1
    if derivative >= 0:
        if derivative > degree:
            return torch.zeros((x.shape[0], columns), dtype=x.dtype, device=x.device)
        low = degree - derivative
        basis = _basis_on(x, knots, low, interval)
        for step in range(low + 1, degree + 1):
            basis = _differentiate(basis, knots, step)
        return basis
    order = -derivative
    # Compose the antiderivative maps: B_{p+r}[t^(r)] @ M_r ... M_1.
    extended = knots
    composite: torch.Tensor | None = None
    for level in range(order):
        step_map = _antiderivative_map(extended, degree + level)
        composite = step_map if composite is None else step_map @ composite
        extended = _extend(extended)
    assert composite is not None
    top = degree + order
    # The extended knots keep the domain and the intervals: one more copy of
    # each end shifts every index by one per level.
    raw = _basis_on(x, extended, top, interval + order) @ composite
    # Anchor: subtract the Taylor polynomial at t_p, so the antiderivative
    # and its lower antiderivatives vanish at the start of the domain.
    start = knots[degree].reshape(1)
    start_interval = _intervals(start, knots, degree) + order
    offset = x.unsqueeze(-1) - start
    correction = torch.zeros_like(raw)
    for k in range(order):
        basis = _basis_on(start, extended, top - k, start_interval)
        for level in range(top - k + 1, top + 1):
            basis = _differentiate(basis, extended, level)
        value_at_start = basis @ composite
        correction = correction + value_at_start * offset**k / math.factorial(k)
    return raw - correction


def bspline_basis(
    x: torch.Tensor | float,
    knots: torch.Tensor | tuple[float, ...],
    degree: int,
    derivative: int = 0,
) -> torch.Tensor:
    """The B-spline basis of a degree on a knot vector, or a derivative or antiderivative of it.

    Parameters
    ----------
    x : torch.Tensor | float
        Points, of any shape.
    knots : torch.Tensor | tuple[float, ...]
        The full nondecreasing knot vector ``t_0 .. t_{m-1}``, boundary knots
        repeated as wanted (``degree + 1`` times for a clamped basis).
    degree : int
        The polynomial degree ``p``.
    derivative : int
        ``0`` for the basis, ``d > 0`` for its ``d``-th derivative, and
        ``-r`` for its ``r``-th antiderivative, the one that vanishes with
        its lower antiderivatives at ``t_p``.

    Returns
    -------
    torch.Tensor
        Shape ``x.shape + (m - p - 1,)``.

    Raises
    ------
    ValueError
        If the degree, the knots or the domain are invalid.
    """
    knots_t = _knots(knots, degree)
    points = x if isinstance(x, torch.Tensor) else torch.as_tensor(x)
    if not points.is_floating_point():
        points = points.to(knots_t.dtype)
    dtype = torch.promote_types(points.dtype, knots_t.dtype)
    points = points.to(dtype)
    knots_t = knots_t.to(dtype)
    flat = points.reshape(-1)
    result = _design(flat, knots_t, degree, derivative)
    return result.reshape(*points.shape, result.shape[-1])


def mspline_basis(
    x: torch.Tensor | float, knots: torch.Tensor | tuple[float, ...], degree: int
) -> torch.Tensor:
    """The M-spline basis: B-splines scaled to integrate to one.

    Parameters
    ----------
    x : torch.Tensor | float
        Points.
    knots : torch.Tensor | tuple[float, ...]
        The knot vector.
    degree : int
        The degree.

    Returns
    -------
    torch.Tensor
        ``M_i = (p + 1) B_i / (t_{i+p+1} - t_i)``, of the shape of
        [`bspline_basis`][quivers.special._bsplines.bspline_basis].
    """
    knots_t = _knots(knots, degree)
    basis = bspline_basis(x, knots_t, degree)
    count = basis.shape[-1]
    index = torch.arange(count, device=knots_t.device)
    width = (knots_t[index + degree + 1] - knots_t[index]).to(basis.dtype)
    return basis * ((degree + 1) / width)


def ispline_basis(
    x: torch.Tensor | float, knots: torch.Tensor | tuple[float, ...], degree: int
) -> torch.Tensor:
    """The I-spline basis: the M-splines integrated from the start of the domain.

    Parameters
    ----------
    x : torch.Tensor | float
        Points.
    knots : torch.Tensor | tuple[float, ...]
        The knot vector.
    degree : int
        The degree of the M-splines.

    Returns
    -------
    torch.Tensor
        Monotone nondecreasing functions from zero at ``t_p``, of the
        shape of [`bspline_basis`][quivers.special._bsplines.bspline_basis].
    """
    knots_t = _knots(knots, degree)
    integral = bspline_basis(x, knots_t, degree, derivative=-1)
    count = integral.shape[-1]
    index = torch.arange(count, device=knots_t.device)
    width = (knots_t[index + degree + 1] - knots_t[index]).to(integral.dtype)
    return integral * ((degree + 1) / width)


def _reflect(matrix: torch.Tensor, vector: torch.Tensor, start: int) -> torch.Tensor:
    """Apply one LINPACK Householder reflection to the rows from ``start``.

    Parameters
    ----------
    matrix : torch.Tensor
        The matrix.
    vector : torch.Tensor
        The Householder vector, its first entry the ``qraux`` pivot.
    start : int
        The first row reflected.

    Returns
    -------
    torch.Tensor
        ``rows[start:] + v t`` with ``t = -(v . rows[start:]) / v_0``.
    """
    block = matrix[start:]
    t = -(vector @ block) / vector[0]
    return torch.cat([matrix[:start], block + torch.outer(vector, t)])


def _householder_qt(constraint: torch.Tensor) -> torch.Tensor:
    """``Q^T`` of the QR factorization of a tall matrix, as LINPACK ``dqrdc2``/``dqrsl``.

    Parameters
    ----------
    constraint : torch.Tensor
        Shape ``(n, p)`` of full column rank.

    Returns
    -------
    torch.Tensor
        The ``n`` by ``n`` matrix applying R's ``qr.qty`` (Householder
        reflections in factorization order, signs as R's).
    """
    n, p = constraint.shape
    work = constraint
    qt = torch.eye(n, dtype=constraint.dtype, device=constraint.device)
    for column in range(min(n - 1, p)):
        tail = work[column:, column]
        norm = torch.linalg.vector_norm(tail)
        norm = torch.where(tail[0] < 0, -norm, norm)
        scaled = tail / norm
        vector = torch.cat([scaled[:1] + 1.0, scaled[1:]])
        work = _reflect(work, vector, column)
        qt = _reflect(qt, vector, column)
    return qt


def natural_spline_basis(
    x: torch.Tensor | float,
    boundary: tuple[float, float],
    interior: torch.Tensor | tuple[float, ...],
    *,
    intercept: bool = False,
) -> torch.Tensor:
    """The natural cubic spline basis of the formula interface's ``ns()``.

    Parameters
    ----------
    x : torch.Tensor | float
        Points; outside the boundary knots the basis continues linearly.
    boundary : tuple[float, float]
        The boundary knots.
    interior : torch.Tensor | tuple[float, ...]
        The interior knots, strictly inside the boundary.
    intercept : bool
        Keep the column R drops for the intercept.

    Returns
    -------
    torch.Tensor
        Shape ``x.shape + (len(interior) + 1 + intercept,)``: the cubic
        B-spline basis on the boundary and interior knots projected onto the
        splines with zero second derivative at both boundary knots, through
        the QR factorization of the constraint as R's ``splines::ns``
        computes it.
    """
    interior_t = (
        interior if isinstance(interior, torch.Tensor) else torch.as_tensor(interior)
    )
    if not interior_t.is_floating_point():
        interior_t = interior_t.to(torch.get_default_dtype())
    lower, upper = float(boundary[0]), float(boundary[1])
    knots = torch.cat(
        [
            torch.full((4,), lower, dtype=interior_t.dtype),
            torch.sort(interior_t).values,
            torch.full((4,), upper, dtype=interior_t.dtype),
        ]
    )
    points = x if isinstance(x, torch.Tensor) else torch.as_tensor(x)
    points = points.to(interior_t.dtype)
    flat = points.reshape(-1)
    clamped = flat.clamp(lower, upper)
    basis = bspline_basis(clamped, knots, 3)
    for pivot, side in ((lower, flat < lower), (upper, flat > upper)):
        slope = bspline_basis(torch.full_like(flat, pivot), knots, 3, derivative=1)
        linear = basis + (flat - pivot).unsqueeze(-1) * slope
        basis = torch.where(side.unsqueeze(-1), linear, basis)
    ends = torch.tensor([lower, upper], dtype=interior_t.dtype)
    constraint = bspline_basis(ends, knots, 3, derivative=2)
    if not intercept:
        constraint = constraint[:, 1:]
        basis = basis[:, 1:]
    qt = _householder_qt(constraint.T)
    projected = (qt @ basis.T).T[:, 2:]
    return projected.reshape(*points.shape, projected.shape[-1])


def cyclic_bspline_basis(
    x: torch.Tensor | float, knots: torch.Tensor | tuple[float, ...], degree: int
) -> torch.Tensor:
    """The periodic B-spline basis on the period ``[k_0, k_n)``.

    Parameters
    ----------
    x : torch.Tensor | float
        Points, wrapped into the period.
    knots : torch.Tensor | tuple[float, ...]
        Increasing knots ``k_0 < ... < k_n`` whose ends bound one period.
    degree : int
        The degree, at most ``n - 1``.

    Returns
    -------
    torch.Tensor
        Shape ``x.shape + (n,)``: the B-splines on the knots continued
        periodically, with the ``degree`` splines that wrap around folded
        onto the first, so the basis and its first ``degree - 1``
        derivatives are periodic.

    Raises
    ------
    ValueError
        If the knots are not increasing or the degree is too high.
    """
    base = knots if isinstance(knots, torch.Tensor) else torch.as_tensor(knots)
    if not base.is_floating_point():
        base = base.to(torch.get_default_dtype())
    n = base.shape[0] - 1
    if bool((base[1:] <= base[:-1]).any()):
        raise ValueError("cyclic B-spline knots must be increasing")
    if isinstance(degree, bool) or not isinstance(degree, int) or not 0 <= degree < n:
        raise ValueError(f"a cyclic basis on {n} intervals takes a degree below {n}")
    period = base[-1] - base[0]
    extended = torch.cat(
        [base[n - degree : n] - period, base, base[1 : degree + 1] + period]
    )
    points = x if isinstance(x, torch.Tensor) else torch.as_tensor(x)
    points = points.to(base.dtype)
    wrapped = base[0] + torch.remainder(points - base[0], period)
    basis = bspline_basis(wrapped, extended, degree)
    folded = basis[..., :n].clone()
    if degree:
        folded[..., :degree] = folded[..., :degree] + basis[..., n:]
    return folded


def fourier_basis(
    x: torch.Tensor | float, period: torch.Tensor | float, size: int
) -> torch.Tensor:
    """The Fourier basis ``sin(2 pi k x / P), cos(2 pi k x / P)``, ``k = 1 .. size / 2``.

    Parameters
    ----------
    x : torch.Tensor | float
        Points.
    period : torch.Tensor | float
        The period ``P``, positive.
    size : int
        The number of columns, even.

    Returns
    -------
    torch.Tensor
        Shape ``x.shape + (size,)``: column ``2k - 2`` is the sine and
        column ``2k - 1`` the cosine of harmonic ``k``.

    Raises
    ------
    ValueError
        If ``size`` is not a positive even integer.
    """
    if isinstance(size, bool) or not isinstance(size, int) or size < 2 or size % 2:
        raise ValueError(f"a Fourier basis takes a positive even size, not {size!r}")
    points = x if isinstance(x, torch.Tensor) else torch.as_tensor(x)
    if not points.is_floating_point():
        points = points.to(torch.get_default_dtype())
    harmonics = torch.arange(1, size // 2 + 1, dtype=points.dtype, device=points.device)
    angle = (2.0 * math.pi) * points.unsqueeze(-1) * harmonics / period
    return torch.stack([torch.sin(angle), torch.cos(angle)], dim=-1).reshape(
        *points.shape, size
    )


def bernstein_basis(x: torch.Tensor | float, size: int) -> torch.Tensor:
    """The Bernstein basis of degree ``size - 1`` on ``[0, 1]``.

    Parameters
    ----------
    x : torch.Tensor | float
        Points.
    size : int
        The number of polynomials, the degree plus one.

    Returns
    -------
    torch.Tensor
        Shape ``x.shape + (size,)``; column ``i`` is
        ``C(n, i) x^i (1 - x)^{n - i}``, ``n = size - 1``.

    Raises
    ------
    ValueError
        If ``size`` is not a positive integer.
    """
    if isinstance(size, bool) or not isinstance(size, int) or size < 1:
        raise ValueError(f"a Bernstein basis takes a positive size, not {size!r}")
    points = x if isinstance(x, torch.Tensor) else torch.as_tensor(x)
    if not points.is_floating_point():
        points = points.to(torch.get_default_dtype())
    n = size - 1
    columns = []
    for i in range(size):
        columns.append(math.comb(n, i) * points**i * (1.0 - points) ** (n - i))
    return torch.stack(columns, dim=-1)


__all__ = [
    "bernstein_basis",
    "bspline_basis",
    "cyclic_bspline_basis",
    "fourier_basis",
    "ispline_basis",
    "mspline_basis",
    "natural_spline_basis",
]
