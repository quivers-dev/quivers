"""Tables of special functions, spline bases and Gauss rules as tensor kernels.

Every kernel here is one function of [`quivers.special`][quivers.special]
whose result has an axis the pointwise builtins cannot state:

* ``legendre_table``, ``assoc_legendre_table`` and ``sph_harm_real_table``
  give every degree (and order) below a ``size`` at once, by the
  three-term recurrences, so a table of ``L`` degrees costs ``O(L)`` (or
  ``O(L^2)``) operations on whole tensors rather than ``L`` separate
  evaluations;
* ``bspline_basis``, ``mspline_basis``, ``ispline_basis``,
  ``cyclic_bspline_basis``, ``natural_spline_basis``, ``fourier_basis`` and
  ``bernstein_basis`` give the design columns of a basis at every point;
* ``gauss_legendre``, ``gauss_hermite``, ``gauss_laguerre`` and
  ``gauss_jacobi`` give the nodes and weights of a Gauss rule of order
  ``size``, as the record ``(nodes, weights)``.

A static extent is the ``size`` option, an index: a literal, a named
finite type's cardinality, or an abstract size, which the result's axis
carries as written (``sph_harm_real_table`` has ``nat_mul(size, size)``
entries). The extent of a spline basis is read from its knot vector, whose
length must be known statically.

An argument outside a kernel's domain at run time (knots that decrease, an
exponent of a Gauss rule at most ``-1``) aborts with a
[`KernelAbort`][quivers.qiec.tensor_kernels.KernelAbort] whose code is
``special:<kernel>``.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from quivers import special as S
from quivers.qiec.kinds import NAT
from quivers.qiec.tensor_kernels import (
    KernelAbort,
    KernelCall,
    KernelExample,
    KernelOutput,
    KernelTypeError,
    KernelTyping,
    OperandSpec,
    OptionSpec,
    TensorKernelSpec,
    broadcast_batch,
    literal_extent,
    record,
    split_tensor,
    tensor,
)
from quivers.qiec.types import (
    REAL,
    IndexLiteral,
    IndexTerm,
    TypeExpr,
    multiply_indices,
)
from quivers.qiec.phrases import mention_static, phrase

_FAMILY = "special"

type _Rule = Callable[[KernelTyping], TypeExpr]
type _Implementation = Callable[[KernelCall], KernelOutput]


# ---------------------------------------------------------------------------
# Rule helpers
# ---------------------------------------------------------------------------


def _real(
    kernel: str, operand: str, typing: KernelTyping, index: int
) -> tuple[IndexTerm, ...]:
    """The axes of a ``Real`` operand.

    Parameters
    ----------
    kernel, operand : str
        For the diagnostic.
    typing : KernelTyping
        The call.
    index : int
        The operand's position.

    Returns
    -------
    tuple[IndexTerm, ...]
        Its axes, outermost first; none for a scalar.

    Raises
    ------
    KernelTypeError
        If the operand is not a tensor or a scalar of ``Real`` entries.
    """
    given = typing.operands[index]
    if given == REAL:
        return ()
    element, axes = split_tensor(kernel, operand, given)
    if element != REAL:
        raise KernelTypeError(
            f"kernel:{kernel}:element",
            phrase(
                f"{kernel} takes {operand} with Real entries, not ",
                mention_static(element),
            ),
            expected=REAL,
            actual=element,
        )
    return axes


def _size(typing: KernelTyping) -> IndexTerm:
    """The ``size`` option of a checked call.

    Parameters
    ----------
    typing : KernelTyping
        The call.

    Returns
    -------
    IndexTerm
        The option's index term.

    Raises
    ------
    KernelTypeError
        If the option is not an index.
    """
    size = typing.options["size"]
    if isinstance(size, bool | int | float | str):
        raise KernelTypeError(
            "kernel:special:size", f"the size of a table is an index, not {size!r}"
        )
    return size


def _knot_columns(kernel: str, knots: IndexTerm, removed: int) -> IndexTerm:
    """The column axis of a basis on a knot vector of a static length.

    Parameters
    ----------
    kernel : str
        For the diagnostic.
    knots : IndexTerm
        The knot vector's axis.
    removed : int
        How many fewer columns than knots the basis has.

    Returns
    -------
    IndexTerm
        The positional extent of the columns.

    Raises
    ------
    KernelTypeError
        If the knot count is not known statically or leaves no column.
    """
    count = literal_extent(knots)
    if count is None:
        raise KernelTypeError(
            f"kernel:{kernel}:knots",
            phrase(
                f"{kernel} reads its number of columns from the knot count, and ",
                mention_static(knots),
                " knots is not known statically",
            ),
        )
    if count - removed < 1:
        raise KernelTypeError(
            f"kernel:{kernel}:knots",
            f"{kernel} has no column on {count} knots",
        )
    return IndexLiteral(value=count - removed, sort=NAT)


def _degree(typing: KernelTyping, kernel: str) -> int:
    """The ``degree`` option, a nonnegative integer.

    Parameters
    ----------
    typing : KernelTyping
        The call.
    kernel : str
        For the diagnostic.

    Returns
    -------
    int
        The degree.

    Raises
    ------
    KernelTypeError
        If the degree is negative.
    """
    degree = typing.options["degree"]
    if not isinstance(degree, int) or isinstance(degree, bool) or degree < 0:
        raise KernelTypeError(
            f"kernel:{kernel}:degree",
            f"{kernel} takes a nonnegative integer degree, not {degree!r}",
        )
    return degree


def _vector(kernel: str, operand: str, typing: KernelTyping, index: int) -> IndexTerm:
    """The one axis of a ``Real`` vector operand.

    Parameters
    ----------
    kernel, operand : str
        For the diagnostic.
    typing : KernelTyping
        The call.
    index : int
        The operand's position.

    Returns
    -------
    IndexTerm
        The axis.

    Raises
    ------
    KernelTypeError
        If the operand is not a vector of ``Real`` entries.
    """
    axes = _real(kernel, operand, typing, index)
    if len(axes) != 1:
        raise KernelTypeError(
            f"kernel:{kernel}:{operand}",
            f"{kernel} takes {operand} as a vector, not a tensor of {len(axes)} axes",
        )
    return axes[0]


# ---------------------------------------------------------------------------
# Implementation helpers
# ---------------------------------------------------------------------------


def _operand(call: KernelCall, index: int) -> torch.Tensor:
    """A required operand of a call.

    Parameters
    ----------
    call : KernelCall
        The call.
    index : int
        The operand's position.

    Returns
    -------
    torch.Tensor
        The operand.

    Raises
    ------
    ValueError
        If the operand is absent.
    """
    operand = call.operands[index]
    if operand is None:
        raise ValueError(f"operand {index} of a special kernel is absent")
    return operand


def _integer(call: KernelCall, name: str) -> int:
    """An integer or index option as an integer.

    Parameters
    ----------
    call : KernelCall
        The call.
    name : str
        The option.

    Returns
    -------
    int
        Its value.

    Raises
    ------
    ValueError
        If the option is not an integer.
    """
    value = call.options[name]
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"the option {name!r} is not an integer")
    return value


def _one_knot_vector(kernel: str, knots: torch.Tensor) -> torch.Tensor:
    """The knot vector of a call, shared by every point.

    Parameters
    ----------
    kernel : str
        For the diagnostic.
    knots : torch.Tensor
        The knot operand as the runtime passes it.

    Returns
    -------
    torch.Tensor
        The one knot vector.

    Raises
    ------
    KernelAbort
        If the runtime passes a batch of knot vectors that differ.
    """
    if knots.dim() == 1:
        return knots
    flat = knots.reshape(-1, knots.shape[-1])
    if not bool((flat == flat[:1]).all()):
        raise KernelAbort(
            f"special:{kernel}",
            f"{kernel} evaluates one basis per call, and the batch of knot "
            "vectors it was given differ",
        )
    return flat[0]


def _domain(kernel: str, apply: Callable[[], KernelOutput]) -> KernelOutput:
    """Run an implementation, aborting on an argument outside its domain.

    Parameters
    ----------
    kernel : str
        The kernel, for the abort code.
    apply : Callable[[], KernelOutput]
        The implementation.

    Returns
    -------
    KernelOutput
        Its result.

    Raises
    ------
    KernelAbort
        If the implementation refuses its arguments.
    """
    try:
        return apply()
    except ValueError as error:
        raise KernelAbort(f"special:{kernel}", str(error)) from error


# ---------------------------------------------------------------------------
# Tables of Legendre functions and spherical harmonics
# ---------------------------------------------------------------------------


def _legendre_rule(typing: KernelTyping) -> TypeExpr:
    """Type the Legendre table at each input point.

    Parameters
    ----------
    typing : KernelTyping
        The real evaluation points and the number of polynomial degrees.

    Returns
    -------
    TypeExpr
        The input axes followed by one degree axis.
    """
    return tensor(REAL, (*_real("legendre_table", "x", typing, 0), _size(typing)))


def _legendre(call: KernelCall) -> KernelOutput:
    """Evaluate Legendre polynomials at all input points.

    Parameters
    ----------
    call : KernelCall
        The evaluation points and the number of degrees.

    Returns
    -------
    KernelOutput
        The table of polynomial values ordered by degree.
    """
    return _domain(
        "legendre_table",
        lambda: S.legendre_table(_operand(call, 0), _integer(call, "size")),
    )


def _assoc_rule(typing: KernelTyping) -> TypeExpr:
    """Type the associated Legendre table.

    Parameters
    ----------
    typing : KernelTyping
        The real evaluation points and the shared order and degree extent.

    Returns
    -------
    TypeExpr
        The input axes followed by the degree and order axes.
    """
    size = _size(typing)
    return tensor(REAL, (*_real("assoc_legendre_table", "x", typing, 0), size, size))


def _assoc(call: KernelCall) -> KernelOutput:
    """Evaluate associated Legendre functions.

    Parameters
    ----------
    call : KernelCall
        The evaluation points, table size and normalization option.

    Returns
    -------
    KernelOutput
        The value of each degree and order at each point.
    """
    normalized = call.options["normalized"]
    return _domain(
        "assoc_legendre_table",
        lambda: S.assoc_legendre_table(
            _operand(call, 0), _integer(call, "size"), normalized=bool(normalized)
        ),
    )


def _harmonic_rule(typing: KernelTyping) -> TypeExpr:
    """Type a real spherical-harmonic table.

    Parameters
    ----------
    typing : KernelTyping
        The polar and azimuthal angle types and the number of degrees.

    Returns
    -------
    TypeExpr
        The broadcast angle axes followed by the flattened degree and order axis.
    """
    batch = broadcast_batch(
        "sph_harm_real_table",
        _real("sph_harm_real_table", "theta", typing, 0),
        _real("sph_harm_real_table", "phi", typing, 1),
    )
    size = _size(typing)
    return tensor(REAL, (*batch, multiply_indices(size, size)))


def _harmonic(call: KernelCall) -> KernelOutput:
    """Evaluate real spherical harmonics.

    Parameters
    ----------
    call : KernelCall
        The polar and azimuthal angles and the number of degrees.

    Returns
    -------
    KernelOutput
        The flattened harmonic values at every pair of angles.
    """
    return _domain(
        "sph_harm_real_table",
        lambda: S.sph_harm_real_table(
            _operand(call, 0), _operand(call, 1), _integer(call, "size")
        ),
    )


# ---------------------------------------------------------------------------
# Bases
# ---------------------------------------------------------------------------


def _spline_rule(kernel: str, removed: Callable[[int], int]) -> _Rule:
    """The rule of a basis on a knot vector.

    Parameters
    ----------
    kernel : str
        The kernel.
    removed : Callable[[int], int]
        How many fewer columns than knots the basis has, given the degree.

    Returns
    -------
    _Rule
        The rule: the points' axes and one axis of columns.
    """

    def rule(typing: KernelTyping) -> TypeExpr:
        """Type a knot-based spline design.

        Parameters
        ----------
        typing : KernelTyping
            The evaluation points, knot vector type and basis degree.

        Returns
        -------
        TypeExpr
            The point axes followed by one column per basis function.
        """
        points = _real(kernel, "x", typing, 0)
        knots = _vector(kernel, "knots", typing, 1)
        columns = _knot_columns(kernel, knots, removed(_degree(typing, kernel)))
        return tensor(REAL, (*points, columns))

    return rule


def _spline(
    kernel: str, basis: Callable[[torch.Tensor, torch.Tensor, KernelCall], torch.Tensor]
) -> _Implementation:
    """The implementation of a basis on a knot vector.

    Parameters
    ----------
    kernel : str
        The kernel.
    basis : Callable[[torch.Tensor, torch.Tensor, KernelCall], torch.Tensor]
        The basis of the points and the knot vector.

    Returns
    -------
    _Implementation
        The implementation.
    """

    def implementation(call: KernelCall) -> KernelOutput:
        """Evaluate the configured spline basis on one knot vector.

        Parameters
        ----------
        call : KernelCall
            The evaluation points, shared knots and degree options.

        Returns
        -------
        KernelOutput
            The design matrix with one column for each basis function.
        """
        knots = _one_knot_vector(kernel, _operand(call, 1))
        return _domain(kernel, lambda: basis(_operand(call, 0), knots, call))

    return implementation


def _natural_rule(typing: KernelTyping) -> TypeExpr:
    """Type a natural spline design.

    Parameters
    ----------
    typing : KernelTyping
        The points, two boundary knots, interior knots and intercept option.

    Returns
    -------
    TypeExpr
        The point axes followed by the natural spline basis columns.

    Raises
    ------
    KernelTypeError
        If the boundary vector does not contain exactly two knots.
    """
    kernel = "natural_spline_basis"
    points = _real(kernel, "x", typing, 0)
    boundary = literal_extent(_vector(kernel, "boundary", typing, 1))
    if boundary != 2:
        raise KernelTypeError(
            f"kernel:{kernel}:boundary",
            f"{kernel} takes the two boundary knots, not {boundary!r}",
        )
    interior = _vector(kernel, "interior", typing, 2)
    intercept = typing.options["intercept"]
    # `len(interior) + 1 + intercept` columns.
    columns = _knot_columns(kernel, interior, -2 if intercept else -1)
    return tensor(REAL, (*points, columns))


def _natural(call: KernelCall) -> KernelOutput:
    """Evaluate a natural spline basis.

    Parameters
    ----------
    call : KernelCall
        The points, boundary and interior knots, and intercept option.

    Returns
    -------
    KernelOutput
        The basis values at each input point.
    """
    kernel = "natural_spline_basis"
    boundary = _one_knot_vector(kernel, _operand(call, 1))
    interior = _one_knot_vector(kernel, _operand(call, 2))
    return _domain(
        kernel,
        lambda: S.natural_spline_basis(
            _operand(call, 0),
            (float(boundary[0]), float(boundary[1])),
            interior,
            intercept=bool(call.options["intercept"]),
        ),
    )


def _sized_rule(kernel: str) -> _Rule:
    """The rule of a basis of ``size`` columns at every point.

    Parameters
    ----------
    kernel : str
        The kernel.

    Returns
    -------
    _Rule
        The rule.
    """

    def rule(typing: KernelTyping) -> TypeExpr:
        """Type a finite basis at each input point.

        Parameters
        ----------
        typing : KernelTyping
            The real points and the specified basis size.

        Returns
        -------
        TypeExpr
            The point axes followed by the basis-function axis.
        """
        points = _real(kernel, "x", typing, 0)
        return tensor(REAL, (*points, _size(typing)))

    return rule


def _fourier(call: KernelCall) -> KernelOutput:
    """Evaluate the finite Fourier basis.

    Parameters
    ----------
    call : KernelCall
        The points, period and number of basis columns.

    Returns
    -------
    KernelOutput
        The Fourier basis values at each point.
    """
    return _domain(
        "fourier_basis",
        lambda: S.fourier_basis(
            _operand(call, 0), float(call.options["period"]), _integer(call, "size")
        ),
    )


def _bernstein(call: KernelCall) -> KernelOutput:
    """Evaluate the Bernstein basis.

    Parameters
    ----------
    call : KernelCall
        The real points and number of basis columns.

    Returns
    -------
    KernelOutput
        The Bernstein polynomial values at each point.
    """
    return _domain(
        "bernstein_basis",
        lambda: S.bernstein_basis(_operand(call, 0), _integer(call, "size")),
    )


# ---------------------------------------------------------------------------
# Gauss rules
# ---------------------------------------------------------------------------


def _rule_record(axes: tuple[IndexTerm, ...], size: IndexTerm) -> TypeExpr:
    """The record of a Gauss rule's nodes and weights.

    Parameters
    ----------
    axes : tuple[IndexTerm, ...]
        The axes of the rule's parameters, one rule per entry.
    size : IndexTerm
        The order.

    Returns
    -------
    TypeExpr
        ``(nodes, weights)``, each of the parameters' axes and the order.
    """
    shape = tensor(REAL, (*axes, size))
    return record(nodes=shape, weights=shape)


def _fixed_rule(typing: KernelTyping) -> TypeExpr:
    """Type a quadrature rule with no parameter batch.

    Parameters
    ----------
    typing : KernelTyping
        The requested node count.

    Returns
    -------
    TypeExpr
        The record containing one vector of nodes and one vector of weights.
    """
    return _rule_record((), _size(typing))


def _legendre_rule_nodes(call: KernelCall) -> KernelOutput:
    """Build Gauss–Legendre quadrature nodes and weights.

    Parameters
    ----------
    call : KernelCall
        The requested number of quadrature points.

    Returns
    -------
    KernelOutput
        The nodes and weights on the unit-weight interval.
    """
    return _domain(
        "gauss_legendre",
        lambda: S.gauss_legendre(_integer(call, "size"), dtype=torch.float64),
    )


def _hermite_nodes(call: KernelCall) -> KernelOutput:
    """Build Gauss–Hermite quadrature nodes and weights.

    Parameters
    ----------
    call : KernelCall
        The node count and the physicists’ or probabilists’ weight convention.

    Returns
    -------
    KernelOutput
        The resulting nodes and weights.

    Raises
    ------
    ValueError
        If the weight convention is neither physicists nor probabilists.
    """
    kind = call.options["kind"]
    if kind not in ("physicists", "probabilists"):
        raise ValueError(f"a Gauss-Hermite rule has no kind {kind!r}")
    return _domain(
        "gauss_hermite",
        lambda: S.gauss_hermite(_integer(call, "size"), kind, dtype=torch.float64),
    )


def _laguerre_rule(typing: KernelTyping) -> TypeExpr:
    """Type a batch of Gauss–Laguerre rules.

    Parameters
    ----------
    typing : KernelTyping
        The laguerre weight parameter type and node count.

    Returns
    -------
    TypeExpr
        The node and weight vectors for each weight parameter.
    """
    return _rule_record(_real("gauss_laguerre", "alpha", typing, 0), _size(typing))


def _laguerre_nodes(call: KernelCall) -> KernelOutput:
    """Build generalized Gauss–Laguerre quadrature.

    Parameters
    ----------
    call : KernelCall
        The node count and the exponent of the Laguerre weight.

    Returns
    -------
    KernelOutput
        The nodes and weights for each exponent.
    """
    return _domain(
        "gauss_laguerre",
        lambda: S.gauss_laguerre(_integer(call, "size"), _operand(call, 0)),
    )


def _jacobi_rule(typing: KernelTyping) -> TypeExpr:
    """Type a batch of Gauss–Jacobi rules.

    Parameters
    ----------
    typing : KernelTyping
        The two Jacobi weight parameter types and node count.

    Returns
    -------
    TypeExpr
        The node and weight vectors over the broadcast parameter axes.
    """
    batch = broadcast_batch(
        "gauss_jacobi",
        _real("gauss_jacobi", "alpha", typing, 0),
        _real("gauss_jacobi", "beta", typing, 1),
    )
    return _rule_record(batch, _size(typing))


def _jacobi_nodes(call: KernelCall) -> KernelOutput:
    """Build Gauss–Jacobi quadrature.

    Parameters
    ----------
    call : KernelCall
        The node count and both exponents of the Jacobi weight.

    Returns
    -------
    KernelOutput
        The nodes and weights at each broadcast pair of exponents.
    """
    return _domain(
        "gauss_jacobi",
        lambda: S.gauss_jacobi(
            _integer(call, "size"), _operand(call, 0), _operand(call, 1)
        ),
    )


_SIZE = OptionSpec(name="size", kind="index")
"""The number of degrees, columns or nodes."""

_DEGREE = OptionSpec(name="degree", kind="int", default=3)
"""The polynomial degree of a spline basis; cubic by default."""


KERNELS: tuple[TensorKernelSpec, ...] = (
    TensorKernelSpec(
        name="legendre_table",
        family=_FAMILY,
        summary="the Legendre polynomials of every degree below size at each point",
        operands=(OperandSpec(name="x"),),
        options=(_SIZE,),
        rule=_legendre_rule,
        implementation=_legendre,
        example=KernelExample(
            operands=(torch.linspace(-0.9, 0.9, 6, dtype=torch.float64).reshape(2, 3),),
            options=(("size", 3),),
        ),
    ),
    TensorKernelSpec(
        name="assoc_legendre_table",
        family=_FAMILY,
        summary=(
            "the associated Legendre functions of every degree and order below "
            "size at each point, with the Condon-Shortley phase"
        ),
        operands=(OperandSpec(name="x"),),
        options=(_SIZE, OptionSpec(name="normalized", kind="bool", default=False)),
        rule=_assoc_rule,
        implementation=_assoc,
        example=KernelExample(
            operands=(torch.linspace(-0.9, 0.9, 6, dtype=torch.float64).reshape(2, 3),),
            options=(("size", 3),),
        ),
    ),
    TensorKernelSpec(
        name="sph_harm_real_table",
        family=_FAMILY,
        summary=(
            "the real spherical harmonics of every degree below size at each "
            "direction, degree l and order m at entry l^2 + l + m"
        ),
        operands=(OperandSpec(name="theta"), OperandSpec(name="phi")),
        options=(_SIZE,),
        rule=_harmonic_rule,
        implementation=_harmonic,
    ),
    TensorKernelSpec(
        name="bspline_basis",
        family=_FAMILY,
        summary=(
            "the B-spline basis of a degree on a knot vector at each point, or "
            "a derivative (derivative > 0) or antiderivative (derivative < 0)"
        ),
        operands=(OperandSpec(name="x"), OperandSpec(name="knots")),
        options=(_DEGREE, OptionSpec(name="derivative", kind="int", default=0)),
        rule=_spline_rule("bspline_basis", lambda degree: degree + 1),
        implementation=_spline(
            "bspline_basis",
            lambda x, knots, call: S.bspline_basis(
                x, knots, _integer(call, "degree"), _integer(call, "derivative")
            ),
        ),
    ),
    TensorKernelSpec(
        name="mspline_basis",
        family=_FAMILY,
        summary="the M-spline basis, B-splines scaled to integrate to one",
        operands=(OperandSpec(name="x"), OperandSpec(name="knots")),
        options=(_DEGREE,),
        rule=_spline_rule("mspline_basis", lambda degree: degree + 1),
        implementation=_spline(
            "mspline_basis",
            lambda x, knots, call: S.mspline_basis(x, knots, _integer(call, "degree")),
        ),
    ),
    TensorKernelSpec(
        name="ispline_basis",
        family=_FAMILY,
        summary="the I-spline basis, the M-splines integrated from the domain's start",
        operands=(OperandSpec(name="x"), OperandSpec(name="knots")),
        options=(_DEGREE,),
        rule=_spline_rule("ispline_basis", lambda degree: degree + 1),
        implementation=_spline(
            "ispline_basis",
            lambda x, knots, call: S.ispline_basis(x, knots, _integer(call, "degree")),
        ),
    ),
    TensorKernelSpec(
        name="cyclic_bspline_basis",
        family=_FAMILY,
        summary="the periodic B-spline basis on the period between the first and last knots",
        operands=(OperandSpec(name="x"), OperandSpec(name="knots")),
        options=(_DEGREE,),
        rule=_spline_rule("cyclic_bspline_basis", lambda degree: 1),
        implementation=_spline(
            "cyclic_bspline_basis",
            lambda x, knots, call: S.cyclic_bspline_basis(
                x, knots, _integer(call, "degree")
            ),
        ),
    ),
    TensorKernelSpec(
        name="natural_spline_basis",
        family=_FAMILY,
        summary=(
            "the natural cubic spline basis on boundary and interior knots, as "
            "the formula interface's ns() builds it"
        ),
        operands=(
            OperandSpec(name="x"),
            OperandSpec(name="boundary"),
            OperandSpec(name="interior"),
        ),
        options=(OptionSpec(name="intercept", kind="bool", default=False),),
        rule=_natural_rule,
        implementation=_natural,
    ),
    TensorKernelSpec(
        name="fourier_basis",
        family=_FAMILY,
        summary="the sines and cosines of the first size / 2 harmonics of a period",
        operands=(OperandSpec(name="x"),),
        options=(OptionSpec(name="period", kind="float"), _SIZE),
        rule=_sized_rule("fourier_basis"),
        implementation=_fourier,
        example=KernelExample(
            operands=(torch.linspace(-0.9, 0.9, 6, dtype=torch.float64).reshape(2, 3),),
            options=(("period", 2.0), ("size", 4)),
        ),
    ),
    TensorKernelSpec(
        name="bernstein_basis",
        family=_FAMILY,
        summary="the Bernstein polynomials of degree size - 1 on [0, 1]",
        operands=(OperandSpec(name="x"),),
        options=(_SIZE,),
        rule=_sized_rule("bernstein_basis"),
        implementation=_bernstein,
        example=KernelExample(
            operands=(torch.linspace(0.05, 0.95, 6, dtype=torch.float64),),
            options=(("size", 3),),
        ),
    ),
    TensorKernelSpec(
        name="gauss_legendre",
        family=_FAMILY,
        summary="the nodes and weights of the Gauss-Legendre rule of order size on [-1, 1]",
        operands=(),
        options=(_SIZE,),
        rule=_fixed_rule,
        implementation=_legendre_rule_nodes,
        outputs=("nodes", "weights"),
    ),
    TensorKernelSpec(
        name="gauss_hermite",
        family=_FAMILY,
        summary=(
            "the nodes and weights of the Gauss-Hermite rule of order size, for "
            "the weight exp(-x^2) or, probabilists', exp(-x^2 / 2)"
        ),
        operands=(),
        options=(
            _SIZE,
            OptionSpec(
                name="kind",
                kind="str",
                choices=("physicists", "probabilists"),
                default="physicists",
            ),
        ),
        rule=_fixed_rule,
        implementation=_hermite_nodes,
        outputs=("nodes", "weights"),
    ),
    TensorKernelSpec(
        name="gauss_laguerre",
        family=_FAMILY,
        summary=(
            "the nodes and weights of the generalized Gauss-Laguerre rule of "
            "order size for the weight x^alpha exp(-x)"
        ),
        operands=(OperandSpec(name="alpha"),),
        options=(_SIZE,),
        rule=_laguerre_rule,
        implementation=_laguerre_nodes,
        outputs=("nodes", "weights"),
        example=KernelExample(
            operands=(torch.tensor(0.5, dtype=torch.float64),),
            options=(("size", 4),),
        ),
    ),
    TensorKernelSpec(
        name="gauss_jacobi",
        family=_FAMILY,
        summary=(
            "the nodes and weights of the Gauss-Jacobi rule of order size for "
            "the weight (1 - x)^alpha (1 + x)^beta"
        ),
        operands=(OperandSpec(name="alpha"), OperandSpec(name="beta")),
        options=(_SIZE,),
        rule=_jacobi_rule,
        implementation=_jacobi_nodes,
        outputs=("nodes", "weights"),
    ),
)


__all__: list[str] = []
