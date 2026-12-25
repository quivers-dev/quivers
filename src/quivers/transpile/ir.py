"""Structural intermediate representation for transpile.

The IR is purely structural: no target-language strings, no schema
vertices, no panproto types. Every node is a `dx.Model` or
`dx.TaggedUnion`. `Lower` emits this representation; every
`Renderer[T]` consumes it.

The IR re-exports the existing let-expression tree
([`LetExprNode`][quivers.dsl.ast_nodes.let_expressions.LetExprNode])
as `IRExpr`: the deterministic let / score expressions ride through
unchanged so per-renderer translation can dispatch over the same
tagged union the surface compiler uses.

Support classification lives in the support predicates below: pure
functions over [`torch.distributions.constraints.Constraint`][torch.distributions.constraints.Constraint]
that renderers consult to pick declaration shapes. The IR stores
constraints as a [`ConstraintSpec`][quivers.transpile.ir.ConstraintSpec]
tagged union so the structural representation survives didactic's
encode / decode round-trip; each variant carries a `to_constraint`
that materialises the corresponding `torch.distributions.constraints.Constraint`
for predicate dispatch. Renderers never introspect constraint
classes directly.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal, Self, cast

import didactic.api as dx
import math
import torch.distributions.constraints as _constraints

from quivers.continuous._complex import (
    complex_number,
    complex_vector,
    hermitian_positive_definite,
)
from torch.distributions.constraints import Constraint

from quivers.dsl.ast_nodes.let_expressions import (
    LetExprNode,
    LetExprVar,
)
from quivers.qiec import QiecModule
from quivers.qiec._json import JsonValue
from quivers.transpile.qiec_ir import (
    IRQiecCheckedModule,
    IRQiecComprehension,
    IRQiecId,
    IRQiecIndexFold,
    IRQiecLetBinding,
    IRQiecLetValue,
    IRQiecLocal,
    IRQiecModule,
    IRQiecNamedComputation,
    IRQiecStatic,
    IRQiecValue,
    IRQiecVar,
)


# ---------------------------------------------------------------------------
# Re-export the let-expression tree under the IR namespace.
# ---------------------------------------------------------------------------

#: The let-expression tree, lifted into the IR namespace without
#: wrapping. `IRDeterministic.expr` and `IRScore.expr` carry the
#: existing `LetExprNode` tree unchanged.
IRExpr = LetExprNode


class IRQiecValueExpr(LetExprNode):
    """A checked kernel value in a program body, as a call argument.

    A constructor value built in a program step, such as the
    ``Measurement`` a helper case-analyzes, has no tensor expression
    form; a renderer spells it through the target's QIEC runtime, under
    the value encoding the callee reads.
    """

    value: IRQiecValue
    kind: Literal["qiec_value"] = "qiec_value"

    def let_children(self) -> tuple[LetExprNode, ...]:
        """Read the program names the value reads, as variables.

        A local the value binds itself, as a comprehension, a let or a fold
        does, is not read from the program.

        Returns
        -------
        tuple[LetExprNode, ...]
            One variable per free local of the value, in the order of first
            use.
        """
        return tuple(LetExprVar(name=name) for name in _value_reads(self.value))

    def with_let_children(self, children: tuple[LetExprNode, ...]) -> LetExprNode:
        """Read each name under its rewritten variable's name.

        A binder of the value that a new name would capture is renamed
        first.

        Parameters
        ----------
        children : tuple[LetExprNode, ...]
            The rewritten form of each variable `let_children` gives, in the
            same order.

        Returns
        -------
        LetExprNode
            The node over the renamed value.

        Raises
        ------
        TypeError
            If a child is not a variable: a checked value holds no let
            expression, so its reads can be renamed but not replaced.
        """
        reads = _value_reads(self.value)
        renames: dict[str, str] = {}
        for name, child in zip(reads, children, strict=True):
            if not isinstance(child, LetExprVar):
                raise TypeError(
                    f"a checked value reads {name!r} by name, so it can be renamed "
                    f"but not replaced by a {type(child).__name__}"
                )
            if child.name != name:
                renames[name] = child.name
        if not renames:
            return self
        renamed = _renamed(self.value, renames, _local_names(self.value))
        return self.with_(value=cast(IRQiecValue, renamed))


type _Part = dx.Model | tuple[_Part, ...] | str | int | float | bool | None
"""A field of a checked value: a node, a tuple of fields, or a scalar."""


def _value_reads(value: IRQiecValue) -> tuple[str, ...]:
    """The free locals of a checked value, in the order of first use.

    Parameters
    ----------
    value : IRQiecValue
        The value.

    Returns
    -------
    tuple[str, ...]
        The name of every `IRQiecVar` no enclosing comprehension, let or fold
        of the value binds, each once.
    """
    found: list[str] = []

    def visit(part: _Part, bound: frozenset[str]) -> None:
        """Record the free locals of one field.

        Parameters
        ----------
        part : _Part
            The field.
        bound : frozenset[str]
            The locals the value binds around it.
        """
        if isinstance(part, IRQiecVar):
            name = part.local.name
            if name not in bound and name not in found:
                found.append(name)
        elif isinstance(part, IRQiecStatic | IRQiecLocal):
            return
        elif isinstance(part, IRQiecComprehension):
            visit(part.body, bound | {part.binder.name})
        elif isinstance(part, IRQiecLetValue):
            inner = bound
            for binding in part.bindings:
                visit(binding.value, inner)
                inner = inner | {binding.binder.name}
            visit(part.body, inner)
        elif isinstance(part, IRQiecIndexFold):
            visit(part.initial, bound)
            visit(part.body, bound | {part.state.name, part.index.name})
        elif isinstance(part, tuple):
            for item in part:
                visit(item, bound)
        elif isinstance(part, dx.Model):
            for field in type(part).__field_specs__:
                visit(getattr(part, field), bound)

    visit(value, frozenset())
    return tuple(found)


def _local_names(part: _Part) -> frozenset[str]:
    """Every local name a checked value reads or binds.

    Parameters
    ----------
    part : _Part
        The value, or a field of it.

    Returns
    -------
    frozenset[str]
        The names, free and bound.
    """
    if isinstance(part, IRQiecLocal):
        return frozenset({part.name})
    if isinstance(part, IRQiecStatic):
        return frozenset()
    if isinstance(part, tuple):
        return frozenset().union(*(_local_names(item) for item in part))
    if isinstance(part, dx.Model):
        return frozenset().union(
            *(
                _local_names(getattr(part, field))
                for field in type(part).__field_specs__
            )
        )
    return frozenset()


def _renamed(part: _Part, renames: Mapping[str, str], taken: frozenset[str]) -> _Part:
    """A checked value with free locals renamed, binders renamed against capture.

    Parameters
    ----------
    part : _Part
        The value, or a field of it.
    renames : Mapping[str, str]
        The new name of each free local renamed.
    taken : frozenset[str]
        Every local name of the whole value, which a fresh binder avoids.

    Returns
    -------
    _Part
        The field with every free occurrence of a renamed local renamed.
    """
    if not renames or isinstance(part, IRQiecStatic | str | int | float | bool | None):
        return part
    if isinstance(part, IRQiecVar):
        new = renames.get(part.local.name)
        return part if new is None else part.with_(local=part.local.with_(name=new))

    def scope(
        binder: IRQiecLocal, active: Mapping[str, str]
    ) -> tuple[IRQiecLocal, dict[str, str]]:
        """Enter a binder's scope.

        Parameters
        ----------
        binder : IRQiecLocal
            The local bound.
        active : Mapping[str, str]
            The renames outside it.

        Returns
        -------
        tuple[IRQiecLocal, dict[str, str]]
            The binder, renamed when a new name would be captured by it, and
            the renames inside its scope.
        """
        inner = {name: new for name, new in active.items() if name != binder.name}
        if binder.name not in inner.values():
            return binder, inner
        avoided = taken | set(inner) | set(inner.values())
        fresh = binder.name
        while fresh in avoided:
            fresh += "'"
        return binder.with_(name=fresh), inner | {binder.name: fresh}

    if isinstance(part, IRQiecComprehension):
        binder, inner = scope(part.binder, renames)
        return part.with_(binder=binder, body=_value(part.body, inner, taken))
    if isinstance(part, IRQiecLetValue):
        active: Mapping[str, str] = renames
        bindings: list[IRQiecLetBinding] = []
        for binding in part.bindings:
            value = _value(binding.value, active, taken)
            binder, active = scope(binding.binder, active)
            bindings.append(binding.with_(binder=binder, value=value))
        return part.with_(
            bindings=tuple(bindings), body=_value(part.body, active, taken)
        )
    if isinstance(part, IRQiecIndexFold):
        state, inner = scope(part.state, renames)
        index, inner = scope(part.index, inner)
        return part.with_(
            initial=_value(part.initial, renames, taken),
            state=state,
            index=index,
            body=_value(part.body, inner, taken),
        )
    if isinstance(part, tuple):
        items = tuple(_renamed(item, renames, taken) for item in part)
        return part if all(a is b for a, b in zip(items, part, strict=True)) else items
    changes = {
        field: new
        for field in type(part).__field_specs__
        if (new := _renamed(old := getattr(part, field), renames, taken)) is not old
    }
    return part.with_(**changes) if changes else part


def _value(
    value: IRQiecValue, renames: Mapping[str, str], taken: frozenset[str]
) -> IRQiecValue:
    """A checked value with free locals renamed, as `_renamed` renames them.

    Parameters
    ----------
    value : IRQiecValue
        The value.
    renames : Mapping[str, str]
        The new name of each free local renamed.
    taken : frozenset[str]
        Every local name of the whole value.

    Returns
    -------
    IRQiecValue
        The renamed value.
    """
    renamed = _renamed(value, renames, taken)
    assert isinstance(renamed, IRQiecValue)
    return renamed


# ---------------------------------------------------------------------------
# The one let-expression variant the surface grammar cannot write.
#
# A declared kernel morphism's parameter map is an affine map from the
# concatenated domain coordinates to a block of the family's argument
# row. Spelling it with the arithmetic variants above costs one node
# per (codomain coordinate, domain coordinate) pair, and every node is
# a validated `dx.Model`, so a 16-wide state took hours to lower and
# emitted a program no reader could follow. `LetExprAffineMap` names
# the contraction instead: one node per head, whatever the widths.
#
# It lives here rather than in `quivers.dsl.ast_nodes` because the QVR
# surface has no syntax for it. Nothing parses to a
# `LetExprAffineMap`; `Lower` is its only constructor, and renderers
# its only readers. Being a `LetExprNode` subclass, it rides in
# `IRDeterministic.expr` alongside the variants the parser does
# produce, so plate derivation, name binding, and declaration
# emission treat a mapped head exactly as they treat any other
# deterministic binding.
# ---------------------------------------------------------------------------


class LetAffineSource(dx.Model):
    """One factor of the conditioning row an affine map reads.

    A morphism whose domain is a product reads the concatenation of
    its factors in declaration order, so
    [`LetExprAffineMap.sources`][quivers.transpile.ir.LetExprAffineMap]
    is ordered and `width` is the column count this factor occupies.
    `value` is the expression the factor's coordinates are read from,
    a `LetExprVar` naming a program input or a previously bound site.
    """

    value: LetExprNode
    width: int


class LetExprAffineMap(LetExprNode):
    """Represent one head of a parameter map's ``W x + b`` operation.

    For ``i`` in ``0 .. rows - 1``, the expression computes::

        y[i] = sum_j weight[row_offset + i, j] * x[j] + bias[row_offset + i]

    where ``x`` concatenates `sources` in order. The `transform` is either
    ``identity`` or coordinatewise ``exp``. Indices are zero-based; renderers
    rebase them for one-based targets. The node stores the contraction rather
    than unrolled arithmetic.
    """

    weight: LetExprNode
    bias: LetExprNode
    sources: tuple[LetAffineSource, ...]
    row_offset: int
    rows: int
    transform: Literal["identity", "exp"]
    kind: Literal["let_expr_affine_map"] = "let_expr_affine_map"

    def let_children(self) -> tuple[LetExprNode, ...]:
        """Read the map's operands.

        Returns
        -------
        tuple[LetExprNode, ...]
            The weight, the bias, and each source's value, in that order.
        """
        return (self.weight, self.bias, *(source.value for source in self.sources))

    def with_let_children(self, children: tuple[LetExprNode, ...]) -> LetExprNode:
        """Rebuild the map over rewritten operands, its layout unchanged.

        Parameters
        ----------
        children : tuple[LetExprNode, ...]
            The weight, the bias, and each source's value, as `let_children`
            orders them.

        Returns
        -------
        LetExprNode
            The map over the rewritten operands.
        """
        weight, bias, *values = children
        return self.with_(
            weight=weight,
            bias=bias,
            sources=tuple(
                source.with_(value=value)
                for source, value in zip(self.sources, values, strict=True)
            ),
        )


def affine_domain_width(expr: LetExprAffineMap) -> int:
    """Total column count of an affine map's conditioning row.

    Parameters
    ----------
    expr
        The affine map.

    Returns
    -------
    int
        The summed width of the map's sources.
    """
    return sum(source.width for source in expr.sources)


def affine_column_offsets(
    expr: LetExprAffineMap,
) -> tuple[tuple[LetAffineSource, int], ...]:
    """Each source paired with its zero-based first column.

    A renderer whose language cannot concatenate the factors into one
    vector slices the weight column-block-wise instead, and this
    gives it the block boundaries without recomputing the running
    sum.

    Parameters
    ----------
    expr
        The affine map.

    Returns
    -------
    tuple[tuple[LetAffineSource, int], ...]
        Each source with the zero-based column its block starts at, in
        source order.
    """
    out: list[tuple[LetAffineSource, int]] = []
    column = 0
    for source in expr.sources:
        out.append((source, column))
        column += source.width
    return tuple(out)


# ---------------------------------------------------------------------------
# ConstraintSpec: a structural mirror of `torch.distributions.constraints`.
# ---------------------------------------------------------------------------


class ConstraintSpec(dx.TaggedUnion, discriminator="kind"):
    """Structural mirror of one [`torch.distributions.constraints.Constraint`][torch.distributions.constraints.Constraint].

    Stored on every IR node that carries support / constraint
    information so the IR survives didactic's encode / decode round
    trip (raw `Constraint` instances do not). Predicates dispatch on
    `to_constraint()` to keep renderers reading torch's existing
    taxonomy.
    """

    def to_constraint(self) -> Constraint:
        """Materialise the corresponding torch `Constraint`."""
        raise NotImplementedError


class CSReal(ConstraintSpec):
    """`Real()`."""

    kind: Literal["real"] = "real"

    def to_constraint(self) -> Constraint:
        return _constraints.real


class CSPositive(ConstraintSpec):
    """`GreaterThanEq(0.0)` / `GreaterThan(0.0)` / `Positive()`."""

    strict: bool = False
    kind: Literal["positive"] = "positive"

    def to_constraint(self) -> Constraint:
        return _constraints.positive if self.strict else _constraints.nonnegative


class CSUnitInterval(ConstraintSpec):
    """`Interval(0, 1)` / `UnitInterval()`."""

    kind: Literal["unit_interval"] = "unit_interval"

    def to_constraint(self) -> Constraint:
        return _constraints.unit_interval


class CSInterval(ConstraintSpec):
    """`Interval(lower, upper)`."""

    lower: float
    upper: float
    kind: Literal["interval"] = "interval"

    def to_constraint(self) -> Constraint:
        return _constraints.interval(self.lower, self.upper)


class CSSimplex(ConstraintSpec):
    """`Simplex()`."""

    kind: Literal["simplex"] = "simplex"

    def to_constraint(self) -> Constraint:
        return _constraints.simplex


class CSRealVector(ConstraintSpec):
    """`IndependentConstraint(Real(), 1)`."""

    kind: Literal["real_vector"] = "real_vector"

    def to_constraint(self) -> Constraint:
        return _constraints.real_vector


class CSRealMatrix(ConstraintSpec):
    """`IndependentConstraint(Real(), 2)`."""

    kind: Literal["real_matrix"] = "real_matrix"

    def to_constraint(self) -> Constraint:
        return _constraints.independent(_constraints.real, 2)


class CSPositiveDefinite(ConstraintSpec):
    """`PositiveDefinite()`."""

    kind: Literal["positive_definite"] = "positive_definite"

    def to_constraint(self) -> Constraint:
        return _constraints.positive_definite


class CSCorrCholesky(ConstraintSpec):
    """`CorrCholesky()`."""

    kind: Literal["corr_cholesky"] = "corr_cholesky"

    def to_constraint(self) -> Constraint:
        return _constraints.corr_cholesky


class CSLowerCholesky(ConstraintSpec):
    """`LowerCholesky()`."""

    kind: Literal["lower_cholesky"] = "lower_cholesky"

    def to_constraint(self) -> Constraint:
        return _constraints.lower_cholesky


class CSOneHot(ConstraintSpec):
    """`OneHot()` (one-hot vector support of `OneHotCategorical`)."""

    kind: Literal["one_hot"] = "one_hot"

    def to_constraint(self) -> Constraint:
        return _constraints.one_hot


class CSBoolean(ConstraintSpec):
    """`Boolean()`."""

    kind: Literal["boolean"] = "boolean"

    def to_constraint(self) -> Constraint:
        return _constraints.boolean


class CSInteger(ConstraintSpec):
    """An integer carrier without a nonnegative or finite-interval refinement.

    Parameters
    ----------
    kind : Literal["integer"]
        The serialization discriminator.
    """

    kind: Literal["integer"] = "integer"

    def to_constraint(self) -> Constraint:
        """Materialise the whole integer line.

        Returns
        -------
        Constraint
            The integer interval with infinite bounds.
        """
        return _constraints.integer_interval(-math.inf, math.inf)


class CSIntegerInterval(ConstraintSpec):
    """`IntegerInterval(lower, upper)`."""

    lower: int
    upper: int
    kind: Literal["integer_interval"] = "integer_interval"

    def to_constraint(self) -> Constraint:
        return _constraints.integer_interval(self.lower, self.upper)


class CSNonnegativeInteger(ConstraintSpec):
    """`NonnegativeInteger()`."""

    kind: Literal["nonnegative_integer"] = "nonnegative_integer"

    def to_constraint(self) -> Constraint:
        return _constraints.nonnegative_integer


class CSPositiveInteger(ConstraintSpec):
    """`PositiveInteger()`."""

    kind: Literal["positive_integer"] = "positive_integer"

    def to_constraint(self) -> Constraint:
        return _constraints.positive_integer


class CSComplex(ConstraintSpec):
    """`ComplexNumber()`: a complex scalar, the carrier of complex values."""

    kind: Literal["complex"] = "complex"

    def to_constraint(self) -> Constraint:
        return complex_number


class CSComplexVector(ConstraintSpec):
    """`ComplexVector()`: vectors of complex numbers."""

    kind: Literal["complex_vector"] = "complex_vector"

    def to_constraint(self) -> Constraint:
        return complex_vector


class CSHermitianPositiveDefinite(ConstraintSpec):
    """`HermitianPositiveDefinite()`: Hermitian positive-definite matrices."""

    kind: Literal["hermitian_positive_definite"] = "hermitian_positive_definite"

    def to_constraint(self) -> Constraint:
        return hermitian_positive_definite


def from_constraint(c: Constraint) -> ConstraintSpec:
    """Convert a torch `Constraint` into a `ConstraintSpec` variant.

    Used by `Lower` to encode the family's reported support /
    arg_constraint into the IR. Unknown constraint subclasses raise
    so silent type-erasure cannot happen.

    Parameters
    ----------
    c
        A torch support or argument constraint.

    Returns
    -------
    ConstraintSpec
        The structural variant mirroring ``c``.

    Raises
    ------
    ValueError
        If ``c`` is a constraint kind with no structural variant.
    """
    if isinstance(c, _constraints._Real):
        return CSReal()
    if c is complex_number:
        return CSComplex()
    if c is complex_vector:
        return CSComplexVector()
    if c is hermitian_positive_definite:
        return CSHermitianPositiveDefinite()
    if isinstance(c, _constraints._Interval):
        lo = float(c.lower_bound)
        hi = float(c.upper_bound)
        if lo == 0.0 and hi == 1.0:
            return CSUnitInterval()
        if lo == float("-inf") and hi == float("inf"):
            return CSReal()
        return CSInterval(lower=lo, upper=hi)
    if isinstance(c, _constraints._GreaterThan):
        return CSPositive(strict=True) if float(c.lower_bound) == 0.0 else CSReal()
    if isinstance(c, _constraints._GreaterThanEq):
        return CSPositive(strict=False) if float(c.lower_bound) == 0.0 else CSReal()
    if isinstance(c, _constraints._Simplex):
        return CSSimplex()
    if isinstance(c, _constraints._IndependentConstraint):
        if c.event_dim == 1 and isinstance(c.base_constraint, _constraints._Real):
            return CSRealVector()
        if c.event_dim == 2 and isinstance(c.base_constraint, _constraints._Real):
            return CSRealMatrix()
        # Independent of any base: collapse to the base's flat form
        # plus an annotation in `kind`. The structural information
        # we need (support taxonomy) is captured by the base.
        return from_constraint(c.base_constraint)
    if isinstance(c, _constraints._PositiveDefinite):
        return CSPositiveDefinite()
    if isinstance(c, _constraints._PositiveSemidefinite):
        return CSPositiveDefinite()
    if isinstance(c, _constraints._CorrCholesky):
        return CSCorrCholesky()
    if isinstance(c, _constraints._LowerCholesky):
        return CSLowerCholesky()
    if isinstance(c, _constraints._OneHot):
        return CSOneHot()
    if isinstance(c, _constraints._Boolean):
        return CSBoolean()
    if isinstance(c, _constraints._IntegerInterval):
        if not math.isfinite(c.lower_bound) and not math.isfinite(c.upper_bound):
            return CSInteger()
        return CSIntegerInterval(lower=int(c.lower_bound), upper=int(c.upper_bound))
    if isinstance(c, _constraints._IntegerGreaterThan):
        if int(c.lower_bound) == 0:
            return CSNonnegativeInteger()
        if int(c.lower_bound) == 1:
            return CSPositiveInteger()
        return CSNonnegativeInteger()
    msg = (
        f"from_constraint: unrecognised torch constraint kind "
        f"{type(c).__name__} ({c!r})"
    )
    raise ValueError(msg)


# ---------------------------------------------------------------------------
# Plate decomposition
# ---------------------------------------------------------------------------


class Dim(dx.TaggedUnion, discriminator="kind"):
    """One dimension of a plate."""


class DimStatic(Dim):
    """Statically known cardinality, from a `FinSet N` lookup."""

    size: int
    name: str
    kind: Literal["static"] = "static"


class DimDynamic(Dim):
    """Length arrives at run time as a data input named `size_name`."""

    size_name: str
    name: str
    kind: Literal["dynamic"] = "dynamic"


class Plate(dx.Model):
    """Multi-dim plate decomposition of a sample / observe step.

    `event_dims` capture the family's joint structure (the event
    axes); `batch_dims` capture replication (the iid axes). The
    user's `iid_over` declaration order is preserved in
    `batch_dims`.
    """

    event_dims: tuple[Dim, ...]
    batch_dims: tuple[Dim, ...]


# ---------------------------------------------------------------------------
# Support predicates over `torch.distributions.constraints.Constraint`.
# ---------------------------------------------------------------------------


def _is_independent(c: Constraint, n: int) -> bool:
    """Return True iff `c` is an `IndependentConstraint` of rank `n`."""
    return isinstance(c, _constraints._IndependentConstraint) and c.event_dim == n


def is_real_scalar(c: Constraint) -> bool:
    """`Real()` or any interval that spans the full real line.

    Parameters
    ----------
    c
        A torch support or argument constraint.

    Returns
    -------
    bool
        Whether ``c`` is the whole real line.
    """
    if isinstance(c, _constraints._Real):
        return True
    if isinstance(c, _constraints._Interval):
        return c.lower_bound == float("-inf") and c.upper_bound == float("inf")
    return False


def is_real_positive(c: Constraint) -> bool:
    """`GreaterThan(0)`, `Positive()`, `GreaterThanEq(0)`.

    Parameters
    ----------
    c
        A torch support or argument constraint.

    Returns
    -------
    bool
        Whether ``c`` is the positive or nonnegative half-line.
    """
    if isinstance(c, _constraints._GreaterThan):
        return float(c.lower_bound) == 0.0
    if isinstance(c, _constraints._GreaterThanEq):
        return float(c.lower_bound) == 0.0
    return False


def is_real_unit_interval(c: Constraint) -> bool:
    """`Interval(0, 1)` / `UnitInterval()`.

    Parameters
    ----------
    c
        A torch support or argument constraint.

    Returns
    -------
    bool
        Whether ``c`` is the unit interval.
    """
    if isinstance(c, _constraints._Interval):
        return float(c.lower_bound) == 0.0 and float(c.upper_bound) == 1.0
    return False


def is_real_bounded_interval(c: Constraint) -> bool:
    """`Interval(lo, hi)` with finite, non-(0,1) bounds.

    Distinguishes `Uniform(-1, 1)`-style supports from `UnitInterval`
    so the type emitter can produce `real <lower=lo, upper=hi>` rather
    than falling through to the unsupported-support fallback.

    Parameters
    ----------
    c
        A torch support or argument constraint.

    Returns
    -------
    bool
        Whether ``c`` is a finite interval other than the unit interval.
    """
    if not isinstance(c, _constraints._Interval):
        return False
    lo = float(c.lower_bound)
    hi = float(c.upper_bound)
    if lo == float("-inf") or hi == float("inf"):
        return False
    if lo == 0.0 and hi == 1.0:
        return False
    return lo < hi


def real_interval_bounds(c: Constraint) -> tuple[float, float]:
    """The (lo, hi) bounds of a bounded-interval support.

    Parameters
    ----------
    c
        An interval constraint.

    Returns
    -------
    tuple[float, float]
        The lower and upper bound.
    """
    assert isinstance(c, _constraints._Interval)
    return float(c.lower_bound), float(c.upper_bound)


def is_real_vector(c: Constraint) -> bool:
    """`IndependentConstraint(Real(), 1)` (a vector of real scalars).

    Parameters
    ----------
    c
        A torch support or argument constraint.

    Returns
    -------
    bool
        Whether ``c`` is a vector of unconstrained reals.
    """
    if not _is_independent(c, 1):
        return False
    base = c.base_constraint
    return isinstance(base, _constraints._Real)


def is_real_simplex(c: Constraint) -> bool:
    """`Simplex()`.

    Parameters
    ----------
    c
        A torch support or argument constraint.

    Returns
    -------
    bool
        Whether ``c`` is the probability simplex.
    """
    return isinstance(c, _constraints._Simplex)


def is_real_cov_matrix(c: Constraint) -> bool:
    """`PositiveDefinite()` / `PositiveSemiDefinite()`.

    Parameters
    ----------
    c
        A torch support or argument constraint.

    Returns
    -------
    bool
        Whether ``c`` is a positive-definite or positive-semidefinite
        matrix.
    """
    if isinstance(c, _constraints._PositiveDefinite):
        return True
    if isinstance(c, _constraints._PositiveSemidefinite):
        return True
    return False


def is_real_corr_chol(c: Constraint) -> bool:
    """`CorrCholesky()` / `LowerCholesky()`.

    The predicate covers any lower-triangular Cholesky factor;
    correlation Cholesky is the constrained subcase.

    Parameters
    ----------
    c
        A torch support or argument constraint.

    Returns
    -------
    bool
        Whether ``c`` is a lower-triangular Cholesky factor.
    """
    if isinstance(c, _constraints._CorrCholesky):
        return True
    if isinstance(c, _constraints._LowerCholesky):
        return True
    return False


def is_real_matrix(c: Constraint) -> bool:
    """`IndependentConstraint(Real(), 2)`.

    Parameters
    ----------
    c
        A torch support or argument constraint.

    Returns
    -------
    bool
        Whether ``c`` is a matrix of unconstrained reals.
    """
    if not _is_independent(c, 2):
        return False
    base = c.base_constraint
    return isinstance(base, _constraints._Real)


def is_real_one_hot(c: Constraint) -> bool:
    """`OneHot()` (the one-hot vector support of `OneHotCategorical`).

    Degenerate elements of the simplex.

    Parameters
    ----------
    c
        A torch support or argument constraint.

    Returns
    -------
    bool
        Whether ``c`` is the one-hot vector support.
    """
    return isinstance(c, _constraints._OneHot)


def is_int_bit(c: Constraint) -> bool:
    """`Boolean()` or `IntegerInterval(0, 1)`.

    Parameters
    ----------
    c
        A torch support or argument constraint.

    Returns
    -------
    bool
        Whether ``c`` admits exactly 0 and 1.
    """
    if isinstance(c, _constraints._Boolean):
        return True
    if isinstance(c, _constraints._IntegerInterval):
        return c.lower_bound == 0 and c.upper_bound == 1
    return False


def is_int_category(c: Constraint) -> bool:
    """`IntegerInterval(0, K-1)` with `K > 2`, or `IntegerInterval(1, K)`.

    Parameters
    ----------
    c
        A torch support or argument constraint.

    Returns
    -------
    bool
        Whether ``c`` is a finite range of category indices.
    """
    if not isinstance(c, _constraints._IntegerInterval):
        return False
    if not math.isfinite(c.lower_bound) or not math.isfinite(c.upper_bound):
        return False
    lo = int(c.lower_bound)
    hi = int(c.upper_bound)
    if lo == 0 and hi >= 2:
        return True
    if lo == 1 and hi >= lo:
        return True
    return False


def is_int_count(c: Constraint) -> bool:
    """`NonnegativeInteger()`, `PositiveInteger()`, `IntegerGreaterThan(0)`.

    Parameters
    ----------
    c
        A torch support or argument constraint.

    Returns
    -------
    bool
        Whether ``c`` is an integer half-line.
    """
    if isinstance(c, _constraints._IntegerGreaterThan):
        return True
    return False


def event_dim_of(c: Constraint) -> int:
    """Return the constraint's `event_dim` attribute.

    Parameters
    ----------
    c
        A torch support or argument constraint.

    Returns
    -------
    int
        The constraint's ``event_dim``, 0 when it declares none.
    """
    return int(getattr(c, "event_dim", 0))


def event_shape_of(c: Constraint, base_event: tuple[int, ...]) -> tuple[int, ...]:
    """Lift an event shape from a base shape under the constraint.

    For a scalar constraint returns `base_event` unchanged. For an
    `IndependentConstraint(_, n)` returns `base_event` (the
    independence rank is taken into account by the caller, who
    supplies the per-dim sizes).

    Parameters
    ----------
    c
        A torch support or argument constraint.
    base_event
        The event shape before lifting.

    Returns
    -------
    tuple[int, ...]
        The lifted event shape.
    """
    return base_event


# ---------------------------------------------------------------------------
# IRArg: normalized argument to a distribution call.
# ---------------------------------------------------------------------------


class IRArg(dx.TaggedUnion, discriminator="kind"):
    """One argument position in a distribution call."""


class IRArgNumber(IRArg):
    """A numeric literal preserving its integer or real carrier."""

    value: int | float
    kind: Literal["number"] = "number"


class IRArgRef(IRArg):
    """A reference to a bound name with zero or more index expressions.

    The bracket-indexed form `name[i0][i1]...` parses each index
    expression as another `IRArg`.
    """

    name: str
    indices: tuple[IRArg, ...] = ()
    kind: Literal["ref"] = "ref"


class IRArgBroadcast(IRArg):
    """A scalar broadcast to satisfy a vector / matrix arg constraint.

    `target_shape` is the broadcast target; the renderer emits its
    native broadcast op (`rep_vector(x, K)` in Stan,
    `jnp.full((K,), x)` in NumPyro, etc.). Lower constructs this
    when the user supplied a scalar but `arg_constraints[arg_name]`
    is `IndependentConstraint(base, n)` with `n >= 1`.
    """

    value: IRArg
    target_shape: tuple[int, ...]
    kind: Literal["broadcast"] = "broadcast"


class IRArgList(IRArg):
    """Vector literal from the `[a, b, c]` grammar production."""

    elements: tuple[IRArg, ...]
    kind: Literal["list"] = "list"


class IRArgMatrix(IRArg):
    """Matrix literal from the `[[a, b], [c, d]]` grammar production."""

    rows: tuple[IRArgList, ...]
    kind: Literal["matrix"] = "matrix"


class IRArgFamilyRef(IRArg):
    """A reference to a morphism whose `~ Family(...)` init clause
    names a distribution.

    Wrappers (`Truncated`, `Mixture`, `Independent`, `Transformed`,
    `LKJCorrelationFactor`) use this for their wrapped-distribution
    argument; the renderer reads the referenced morphism's
    declaration when emitting the wrapper call.
    """

    name: str
    kind: Literal["family_ref"] = "family_ref"


class IRArgKernel(IRArg):
    """A squared-exponential Gaussian-process covariance argument.

    The covariance over ``grid_size`` input locations, each a row of
    ``features`` coordinates, is

    ``amplitude^2 * exp(-0.5 * sum_d (x[i, d] - x[j, d])^2 / length_scale^2)
    + jitter * I``

    The hyperparameters and the inputs are ordinary arguments, so a
    literal, a data input and a drawn binding all render through the
    renderer's argument renderer. ``inputs`` is a ``(grid_size,
    features)`` matrix, or a ``grid_size`` vector when ``features`` is
    one. Stan uses ``gp_exp_quad_cov(x, amplitude, length_scale)``;
    the Python targets build the matrix from tensors; Turing and Gen
    build it in Julia; the remaining targets build it entrywise.

    Parameters
    ----------
    length_scale : IRArg
        The positive length scale.
    amplitude : IRArg
        The positive amplitude, whose square scales the matrix.
    inputs : IRArg
        The input locations.
    grid_size : int
        The number of input locations, the extent of the draw's event
        axis.
    features : int
        The number of coordinates per location.
    jitter : float
        The diagonal added for numerical positive definiteness.
    """

    length_scale: IRArg
    amplitude: IRArg
    inputs: IRArg
    grid_size: int
    features: int
    jitter: float
    kind: Literal["kernel"] = "kernel"


# ---------------------------------------------------------------------------
# Structured-args lowering metadata.
#
# A family declares how its arguments map to typed inputs or
# synthesized wire arguments in `FamilyMeta.structured_lowering`.
# ---------------------------------------------------------------------------


class StructuredArgSpec(dx.TaggedUnion, discriminator="kind"):
    """One parameter in a family's structured argument lowering."""


class StructuredDataArg(StructuredArgSpec):
    """The shape and constraint of a supplied tensor parameter.

    `axis_indices` indexes into the family's event-axis tuple to
    build the data-input plate: ``(0, 1)`` for an `event_axis_0 x
    event_axis_1` matrix, ``(0, 0)`` for an `event_axis_0 x
    event_axis_0` square matrix, ``(0,)`` for an `event_axis_0` vector.
    `constraint_kind` selects the IR constraint:

    - ``"real_matrix"`` :class:`CSRealMatrix`
    - ``"real_vector"`` :class:`CSRealVector`
    - ``"positive_definite"`` :class:`CSPositiveDefinite`
    """

    arg_name: str
    axis_indices: tuple[int, ...]
    constraint_kind: Literal[
        "real_matrix",
        "real_vector",
        "positive_definite",
    ]
    kind: Literal["data"] = "data"


class StructuredZeroVectorArg(StructuredArgSpec):
    """A zero-valued :class:`IRArgNumber` stand-in for a vector mean
    that the family treats as the all-zero vector of the sample's
    event size, such as a Gaussian process's mean."""

    arg_name: str
    kind: Literal["zero_vector"] = "zero_vector"


class StructuredKernelArg(StructuredArgSpec):
    """A kernel-covariance arg built from the construction's arguments.

    The planner reads the construction's arguments named
    ``length_scale``, ``amplitude`` and ``inputs`` and builds one
    :class:`IRArgKernel` of the ``kernel`` named here, sized by the
    draw's own event axis.

    Parameters
    ----------
    arg_name : str
        The wire argument the covariance fills.
    kernel : str
        The kernel's name.
    length_scale : str
        The construction argument holding the length scale.
    amplitude : str
        The construction argument holding the amplitude.
    inputs : str
        The construction argument holding the input locations.
    """

    arg_name: str
    kernel: str
    length_scale: str
    amplitude: str
    inputs: str
    kind: Literal["kernel"] = "kernel"


class EventAxisSource(dx.TaggedUnion, discriminator="kind"):
    """Where to read the sample's event axes from."""


class OverOrCodomainAxes(EventAxisSource):
    """Read event axes from the draw's `[over=...]` option, or else
    from the axes its sample's type states. The shape of MN, MVN and
    GP, whose event axis is the axis of its input locations."""

    axis_count: int
    kind: Literal["over_or_codomain"] = "over_or_codomain"


class StructuredSampleLowering(dx.Model):
    """How the planner lays out the structured arguments of a family.

    `args` is the ordered tuple of per-position specs (each one of
    :class:`StructuredDataArg`, :class:`StructuredZeroVectorArg`, or
    :class:`StructuredKernelArg`). `event_axis_source` declares how
    to recover the sample's event axes. `sample_constraint_kind`
    selects the IR constraint on the sample itself
    (``"real_matrix"`` or ``"real_vector"``). With `always_apply`,
    the specification builds the wire arguments for every construction.
    For instance, a Gaussian process's covariance is built from its
    length scale, amplitude, and inputs. Otherwise the specification
    constrains the tensor inputs of the selected parameterization.
    """

    args: tuple[StructuredArgSpec, ...]
    event_axis_source: EventAxisSource
    sample_constraint_kind: Literal["real_matrix", "real_vector"]
    always_apply: bool = False


# ---------------------------------------------------------------------------
# IRNode: top-level statements of a program body.
# ---------------------------------------------------------------------------


class IRNode(dx.TaggedUnion, discriminator="kind"):
    """One node in the lowered program body."""


class IRDataInput(IRNode):
    """An exogenous identifier the program reads but never binds.

    Renderers declare it in their data block / function signature /
    free-variable list. `constraint` is the support constraint
    derived from how the input is used.
    """

    name: str
    constraint: ConstraintSpec
    plate: Plate
    kind: Literal["data_input"] = "data_input"


class IRNativeLaw(dx.Model):
    """A law whose density and sampler are checked module computations.

    Parameters
    ----------
    density : IRQiecNamedComputation
        Takes the law's parameters followed by a point and returns its
        log density at one point.
    sampler : IRQiecNamedComputation | None
        Takes the same parameters and draws one point, when the law
        defines a sampling computation.
    adjustment : IRQiecNamedComputation | None
        The inverse log-Jacobian for a pushforward, at the point scored.
    support : ConstraintSpec
        The support of one point.
    guards : tuple[IRQiecNamedComputation, ...]
        Conditions that keep inverse maps within their domains.
    parameter_ranks : tuple[int, ...]
        The intrinsic rank of each parameter, after any replication axes.
    event_rank : int
        The intrinsic rank of one point.
    """

    density: IRQiecNamedComputation
    sampler: IRQiecNamedComputation | None = None
    adjustment: IRQiecNamedComputation | None = None
    support: ConstraintSpec
    guards: tuple[IRQiecNamedComputation, ...] = ()
    parameter_ranks: tuple[int, ...]
    event_rank: int

    @property
    def helper_name(self) -> str:
        """The collision-free prefix shared by the target's law functions."""
        return f"qvr_law_{self.density.id.digest[:20]}"


class IRSample(IRNode):
    """A latent draw."""

    name: str
    family: str
    args: tuple[IRArg, ...]
    arg_names: tuple[str, ...]
    constraint: ConstraintSpec
    plate: Plate
    native_law: IRNativeLaw | None = None
    kind: Literal["sample"] = "sample"


class IRObserve(IRNode):
    """An observed value."""

    name: str
    family: str
    args: tuple[IRArg, ...]
    arg_names: tuple[str, ...]
    constraint: ConstraintSpec
    plate: Plate
    via: str | None
    native_law: IRNativeLaw | None = None
    kind: Literal["observe"] = "observe"


class IRDeterministic(IRNode):
    """A let-bound deterministic computation."""

    name: str
    expr: IRExpr
    constraint: ConstraintSpec
    plate: Plate
    kind: Literal["deterministic"] = "deterministic"


class IRScore(IRNode):
    """`target += <expr>` style scalar log-density increment."""

    name: str
    expr: IRExpr
    kind: Literal["score"] = "score"


class IRMarginalize(IRNode):
    """A scope that sums a finite latent out.

    Every renderer enumerates the atoms of the latent's support
    (`marginalize_support`), weighs each atom's scope log-density by
    the atom's prior log-mass, and reduces over the atoms, one
    reduction per group of the block's grouping plate; no target
    samples the latent. A family with no finite support is refused
    under `marginalize:non-finite-support`, except where a target
    declares a continuous latent as a parameter of the joint.
    """

    latent: str
    family: str
    args: tuple[IRArg, ...]
    arg_names: tuple[str, ...]
    constraint: ConstraintSpec
    plate: Plate
    reduction: Literal["logsumexp"]
    scope: tuple[IRNode, ...]
    kind: Literal["marginalize"] = "marginalize"


class IRCall(IRNode):
    """A call of one of the module's computations, bound to a name.

    The callee is rendered from the module as a host function; the
    call runs it under the target's own draw and score primitives for
    the program's `random` and `score` instances, whose stable
    identities the node carries so the renderer can attach them. An
    identity is structured rather than a name, so no target spelling of
    names rewrites it: the table the target builds holds the identity the
    requests carry. For the same reason a renderer finds the callee by
    ``computation``, its stable identity, while ``callee`` is its name as
    a diagnostic reports it. The
    ``constraint`` records the checked result's scalar carrier independently
    of its plate axes.
    """

    name: str
    callee: str
    computation: IRQiecId
    static_arguments: tuple[IRQiecStatic, ...]
    arguments: tuple[IRExpr, ...]
    random_instance: IRQiecId
    score_instance: IRQiecId
    plate: Plate
    constraint: ConstraintSpec
    kind: Literal["call"] = "call"


class IRReturn(IRNode):
    """The program's terminal return clause."""

    names: tuple[str, ...]
    kind: Literal["return"] = "return"


# ---------------------------------------------------------------------------
# IRProgram: the lowered top-level program.
# ---------------------------------------------------------------------------


class IRProgram(dx.Model):
    """One lowered root: the checked module and a program's plan.

    `checked_qiec` carries the original checked module in the stable QIEC
    wire format. `checked_module()` reconstructs its typed graph for
    checking, inspection or reference execution. `module` is the renderer's
    projection. `body` and `inputs` describe the selected program's plan.
    A standalone module has an empty body and renders its computations.

    `cards` carries the static cardinalities of every QVR object
    used in the program, keyed by object name. Renderers consult
    it when an expression-level construct binds over a finite-set
    axis by name (`LetExprFactor` binders, for instance) and the
    static size is required to unroll the construct.
    """

    name: str
    inputs: tuple[IRDataInput, ...]
    body: tuple[IRNode, ...]
    module: IRQiecModule | None = None
    cards: dict[str, int] = dx.Field(default_factory=dict)
    checked_qiec: JsonValue = None

    @dx.model_validator()
    def _validate_graph(self) -> None:
        """Require a checked graph, a renderer projection, or both."""
        if self.module is None and self.checked_qiec is None:
            raise ValueError(
                "an IR program requires a checked graph or a renderer projection"
            )

    def checked_module(self) -> QiecModule:
        """Recover and recheck the exact module from before target planning."""
        data = self.checked_qiec
        if data is None:
            raise ValueError("this renderer plan has no checked QIEC graph")
        # Didactic uses tuples for decoded JSON arrays. The canonical QIEC
        # codec checks JSON array shape, so recover the JSON document here.
        return IRQiecCheckedModule.from_data(_checked_qiec_json(data)).module

    @classmethod
    def model_validate(cls, payload: Mapping[str, object]) -> Self:
        """Read a plan and independently check its preserved QIEC graph."""
        plan = super().model_validate(payload)
        if plan.checked_qiec is not None:
            plan.checked_module()
        return plan


def _checked_qiec_json(data: object) -> JsonValue:
    """Restore JSON arrays after Didactic's tuple coercion."""
    if isinstance(data, list | tuple):
        return [_checked_qiec_json(item) for item in data]
    if isinstance(data, dict):
        return {name: _checked_qiec_json(item) for name, item in data.items()}
    return cast(JsonValue, data)


def native_laws(body: tuple[IRNode, ...]) -> tuple[IRNativeLaw, ...]:
    """Find the distinct target-native laws a plan uses.

    Parameters
    ----------
    body : tuple[IRNode, ...]
        The plan, whose marginal scopes may contain native laws.

    Returns
    -------
    tuple[IRNativeLaw, ...]
        One law per helper name, in order of first use.
    """
    found: dict[str, IRNativeLaw] = {}
    for node in body:
        if isinstance(node, IRSample | IRObserve) and node.native_law is not None:
            found.setdefault(node.native_law.helper_name, node.native_law)
        elif isinstance(node, IRMarginalize):
            for law in native_laws(node.scope):
                found.setdefault(law.helper_name, law)
    return tuple(found.values())


__all__ = [
    "CSBoolean",
    "CSCorrCholesky",
    "CSInteger",
    "CSIntegerInterval",
    "CSInterval",
    "CSLowerCholesky",
    "CSNonnegativeInteger",
    "CSOneHot",
    "CSPositive",
    "CSPositiveDefinite",
    "CSPositiveInteger",
    "CSReal",
    "CSRealMatrix",
    "CSRealVector",
    "CSSimplex",
    "CSUnitInterval",
    "ConstraintSpec",
    "Dim",
    "DimDynamic",
    "DimStatic",
    "EventAxisSource",
    "IRArg",
    "IRArgBroadcast",
    "IRArgFamilyRef",
    "IRArgKernel",
    "IRArgList",
    "IRArgMatrix",
    "IRArgNumber",
    "IRArgRef",
    "IRCall",
    "IRDataInput",
    "IRDeterministic",
    "IRMarginalize",
    "IRNativeLaw",
    "native_laws",
    "IRNode",
    "IRObserve",
    "IRProgram",
    "IRQiecValueExpr",
    "IRReturn",
    "IRSample",
    "IRScore",
    "LetAffineSource",
    "LetExprAffineMap",
    "OverOrCodomainAxes",
    "Plate",
    "StructuredArgSpec",
    "StructuredDataArg",
    "StructuredKernelArg",
    "StructuredSampleLowering",
    "StructuredZeroVectorArg",
    "affine_column_offsets",
    "affine_domain_width",
    "event_dim_of",
    "event_shape_of",
    "from_constraint",
    "is_int_bit",
    "is_int_category",
    "is_int_count",
    "is_real_bounded_interval",
    "is_real_corr_chol",
    "is_real_cov_matrix",
    "is_real_matrix",
    "is_real_one_hot",
    "is_real_positive",
    "is_real_scalar",
    "is_real_simplex",
    "is_real_unit_interval",
    "is_real_vector",
    "real_interval_bounds",
]
