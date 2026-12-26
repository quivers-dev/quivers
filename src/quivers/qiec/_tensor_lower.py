"""Specialize checked QIEC computations and eliminate mapped axes."""

from __future__ import annotations

import math
from functools import lru_cache

from quivers.qiec._tensor_contraction import _operands
from quivers.qiec._tensor_operands import _gather_chain, _tabulation
from quivers.qiec._tensor_plan import (
    POINTWISE,
    Shape,
    TensorCompileError,
    TensorPlan,
    _Expr,
    build_plan,
)
from quivers.qiec.canonical import tensor_shape
from quivers.qiec.elimination import free_locals
from quivers.qiec.evaluator import _instantiate_computation
from quivers.qiec.module import QiecModule
from quivers.qiec.numbers import number_kind, static_shape
from quivers.qiec.primitives import primitive
from quivers.qiec.terms import (
    Bind,
    Call,
    CallAddress,
    Comprehension,
    Computation,
    FieldProjection,
    FromOrdinal,
    Gather,
    LetValue,
    LiteralValue,
    Local,
    Ordinal,
    PrimitiveApplication,
    RecordValue,
    Reduction,
    Return,
    SumCase,
    SumInjection,
    TensorKernel,
    Traverse,
    Value,
    Var,
)
from quivers.qiec.types import (
    IndexLiteral,
    IndexTerm,
    TypeExpr,
    fin_extent,
)


def _extent(index: IndexTerm) -> int:
    """Read a specialized axis size.

    Parameters
    ----------
    index
        Checked extent.

    Returns
    -------
    int
        Positive size.

    Raises
    ------
    TensorCompileError
        Size is unresolved or nonpositive.
    """
    if (
        isinstance(index, IndexLiteral)
        and isinstance(index.value, int)
        and index.value > 0
    ):
        return index.value
    raise TensorCompileError("expected a positive static extent")


def _shape(t: TypeExpr) -> Shape:
    """Read the extents of a dense tensor.

    Parameters
    ----------
    t
        Specialized type.

    Returns
    -------
    Shape
        Nonempty shape.

    Raises
    ------
    TensorCompileError
        The shape is empty, unresolved or contains a zero.
    """
    shape = static_shape(t)
    if shape is None or not shape or min(shape) < 1:
        raise TensorCompileError("expected a nonempty static tensor")
    return shape


def _parameter(t: TypeExpr) -> _Expr:
    """Translate a checked tensor parameter into its numerical signature.

    Parameters
    ----------
    t
        Specialized QIEC type.

    Returns
    -------
    _Expr
        Formal operand with its element kind and shape.

    Raises
    ------
    TensorCompileError
        The tensor element kind is unsupported.
    """
    kind = number_kind(t)
    if kind is None or kind == "complex":
        raise TensorCompileError("unsupported tensor element type")
    return _Expr("parameter", _shape(t), kind=kind)


def _literal(n: float | int) -> _Expr:
    """Embed a numeric constant.

    Parameters
    ----------
    n
        Scalar value.

    Returns
    -------
    _Expr
        Constant node.
    """
    return _Expr("literal", (), number=n)


def _gather(x: _Expr, i: _Expr) -> _Expr:
    """Index one leading dimension, simplifying identity ranges.

    Parameters
    ----------
    x
        Source node.
    i
        Symbolic index.

    Returns
    -------
    _Expr
        The selected element or slice.
    """
    if x.op == "range" and i.op == "axis" and i.number == x.shape[0]:
        return i
    return _Expr("gather", x.shape[1:], (x, i))


def _column(x: _Expr) -> _Expr:
    """Append a singleton axis for broadcasting.

    Parameters
    ----------
    x
        Source node.

    Returns
    -------
    _Expr
        A view with a trailing axis.
    """
    return _Expr("column", (*x.shape, 1), (x,))


def _is_column(x: _Expr, y: _Expr) -> bool:
    """Check for a particular broadcast operand.

    Parameters
    ----------
    x
        Candidate view.
    y
        Expected source.

    Returns
    -------
    bool
        Whether x appends one axis to y.
    """
    return x.op == "column" and x.args[0] is y


def _masked_probabilities(mass: _Expr, denom: _Expr) -> tuple[_Expr, _Expr] | None:
    # Recognize stable normalization with an explicit zero for an empty row.
    # Require the SAME mask at the maximum, the safe subtraction and the
    # exponential. A merely similar division has different derivatives.
    """Match the guarded normalization of a matrix of finite scores.

    Parameters
    ----------
    mass
        Candidate masked exponentials.
    denom
        Candidate guarded row totals.

    Returns
    -------
    tuple[_Expr, _Expr] or None
        Original scores and visibility mask on an exact match.
    """
    if mass.op != "select_real" or denom.op != "column":
        return None
    guard = denom.args[0]
    if guard.op != "select_real":
        return None
    pred, total, one = guard.args
    if (
        pred.op != "gt_real"
        or pred.args[0] is not total
        or pred.args[1].op != "literal"
        or pred.args[1].number != 0
        or total.op != "sum_axis"
        or total.args[0] is not mass
        or one.op != "literal"
        or one.number != 1
    ):
        return None
    mask, ex, zero = mass.args
    if zero.op != "literal" or zero.number != 0 or ex.op != "exp":
        return None
    delta = ex.args[0]
    if delta.op != "sub_real":
        return None
    safe, shift = delta.args
    if safe.op != "select_real" or safe.args[0] is not mask or shift.op != "column":
        return None
    scores = safe.args[1]
    peak = shift.args[0]
    if peak.op != "amax" or not _is_column(safe.args[2], peak):
        return None
    allowed = peak.args[0]
    if allowed.op != "select_real" or allowed.args[:2] != (mask, scores):
        return None
    floor = allowed.args[2]
    if (
        floor.op != "column"
        or floor.args[0].op != "amin"
        or floor.args[0].args != (scores,)
    ):
        return None
    if mask.shape != scores.shape or len(scores.shape) != 2:
        return None
    return scores, mask


def _normalization(x: _Expr, denom: _Expr) -> _Expr | None:
    """Recognize division by a regularized root mean square.

    Parameters
    ----------
    x
        Numerator.
    denom
        Broadcast divisor.

    Returns
    -------
    _Expr or None
        A normalization node on an exact match.
    """
    if denom.op != "column" or denom.args[0].op != "sqrt":
        return None
    shifted = denom.args[0].args[0]
    if shifted.op != "add_real":
        return None
    mean, eps = shifted.args
    if mean.op != "mean" or eps.op != "literal" or eps.number <= 0:
        return None
    square = mean.args[0]
    if square.op != "mul_real" or square.args != (x, x):
        return None
    return _Expr("rms", x.shape, (x,), eps.number)


def _point(op: str, shape: Shape, args: tuple[_Expr, ...]) -> _Expr:
    """Build a pointwise expression, folding known constants and normalizations.

    Parameters
    ----------
    op
        Primitive name.
    shape
        Output extents.
    args
        Ordered operands.

    Returns
    -------
    _Expr
        Simplified expression.
    """
    if op in ("int_to_real", "sqrt") and args[0].op == "literal":
        value = float(args[0].number)
        # An attention width fits exactly in a float32 significand. For
        # arbitrary constants round the operand in the execution domain
        # *before* taking its square root, as the evaluator does.
        if op == "sqrt" and not (value.is_integer() and 0 <= value <= 2**24):
            return _Expr("literal_sqrt", (), number=value)
        return _literal(math.sqrt(value) if op == "sqrt" else value)
    if op == "div_real":
        x, denom = args
        norm = _normalization(x, denom)
        if norm is not None:
            return norm
        masked = _masked_probabilities(x, denom)
        if masked is not None:
            return _Expr("masked_softmax", shape, (*masked, x, denom))
    if (
        op == "mul_real"
        and args[0].op == "rms"
        and len(args[0].args) == 1
        and args[1].shape == shape[-1:]
    ):
        return _Expr("rms", shape, (args[0].args[0], args[1]), args[0].number)
    return _Expr(op, shape, args)


def _product(left: _Expr, right: _Expr, shape: Shape) -> _Expr:
    """Fuse a normalized scaled dot product with its value projection if possible.

    Parameters
    ----------
    left
        Left matrix or batch.
    right
        Right matrix or batch.
    shape
        Output extents.

    Returns
    -------
    _Expr
        Attention or ordinary matrix product.
    """
    if left.op in ("masked_softmax", "softmax_axis"):
        scores = left.args[0]
        masks = left.args[1:2]
        if scores.op == "div_real":
            dots, scale = scores.args
            if (
                dots.op == "matmul"
                and dots.args[1].op == "transpose"
                and scale.op == "literal"
            ):
                q, kt = dots.args
                k = kt.args[0]
                if (
                    len(q.shape) == len(k.shape) == len(right.shape) == 2
                    and q.shape[1] == k.shape[1]
                    and right.shape[0] == k.shape[0]
                    and scale.number == math.sqrt(q.shape[1])
                ):
                    return _Expr("attention", shape, (q, k, right, *masks))
    return _Expr("matmul", shape, (left, right))


def _lift(axis: _Expr, body: _Expr) -> _Expr:
    """Eliminate one mapped axis, preserving the alignment of inner axes.

    Parameters
    ----------
    axis
        Bound index.
    body
        Expression for one slice.

    Returns
    -------
    _Expr
        Expression for the complete tensor.

    Raises
    ------
    TensorCompileError
        The mapping cannot be vectorized safely.
    """
    n = int(axis.number)

    # Memoize by binding identity within this axis. Independently lifting
    # three projections of one normalized input would repeat its entire DAG.
    @lru_cache(maxsize=None)
    def lift(x: _Expr) -> _Expr:
        """Lift one slice through this traversal.

        Parameters
        ----------
        x
            Operand in the body.

        Returns
        -------
        _Expr
            The same operand over the outer axis.

        Raises
        ------
        TensorCompileError
            The operand has no supported batched form.
        """
        body = x
        shape = (n, *body.shape)
        if not body.uses(axis):
            raise TensorCompileError(
                "a constant tabulation requires explicit expansion"
            )
        if body is axis:
            return _Expr("range", shape)
        if body.op == "gather":
            src, i = body.args
            # A full traversal admits a static column or one index per row.
            # Only a proven in-bounds literal may become an unchecked slice.
            if (
                src.op == "gather"
                and src.args[1] is axis
                and len(src.args[0].shape) == 2
                and src.args[0].shape[0] == n
                and not src.args[0].uses(axis)
            ):
                matrix = src.args[0]
                if (
                    i.op == "literal"
                    and type(i.number) is int
                    and 0 <= i.number < matrix.shape[1]
                ):
                    return _Expr("fixed_column", shape, (matrix,), i.number)
                if i.uses(axis):
                    ix = lift(i)
                    if ix.shape == (n,):
                        return _Expr("select_columns", shape, (matrix, ix))
            if not src.uses(axis):
                if i is axis and src.shape[0] == n:
                    return src
                if i is not axis and i.uses(axis):
                    ix = lift(i)
                    if ix.shape == (n,):
                        return _Expr("select_rows", shape, (src, ix))
        if body.op in POINTWISE or body.op.startswith("host:"):
            args = []
            for x in body.args:
                if x.uses(axis):
                    y = lift(x)
                    # Each mapped scalar may broadcast only over the inner axes.
                    for _ in range(len(body.shape) - len(x.shape)):
                        y = _column(y)
                    args.append(y)
                else:
                    args.append(x)
            return _point(body.op, shape, tuple(args))
        if body.op in ("column", "mean", "softmax_axis") and body.args[0].uses(axis):
            child = lift(body.args[0])
            return _Expr(body.op, shape, (child,))
        if body.op == "rms":
            x, *weights = body.args
            if x.uses(axis) and not any(w.uses(axis) for w in weights):
                return _Expr("mapped_rms", shape, (lift(x), *weights), body.number)
        if body.op == "matmul":
            x, w = body.args
            if (
                x.uses(axis)
                and not w.uses(axis)
                and len(x.shape) in (2, 3)
                and len(w.shape) in (2, 3)
            ):
                # An outer example axis must not broadcast against the bank axis.
                left = lift(x)
                if len(x.shape) == 2 and len(w.shape) == 3:
                    left = _Expr("expand_bank", (n, 1, *x.shape), (left,))
                return _Expr("mapped_matmul", shape, (left, w))
        if body.op == "select_rows":
            source, ix = body.args
            if source.uses(axis) and not ix.uses(axis):
                return _Expr("mapped_select", shape, (lift(source), ix))
        if body.op == "sum_first":
            return _Expr("mapped_sum", shape, (lift(body.args[0]),))
        if body.op == "attention":
            q, k, v, *masks = body.args
            if all(t.uses(axis) for t in (q, k, v)) and not any(
                m.uses(axis) for m in masks
            ):
                return _Expr(
                    "attention",
                    shape,
                    (lift(q), lift(k), lift(v), *masks),
                )
        raise TensorCompileError(f"cannot lift a mapped axis through {body.op}")

    try:
        return lift(body)
    finally:
        lift.cache_clear()


def _sum_axis(term: Comprehension, env: dict[Local, _Expr]) -> _Expr | None:
    """Collapse a sum of slices only if it visits every axis in order.

    Parameters
    ----------
    term
        Outer comprehension.
    env
        Available bindings.

    Returns
    -------
    _Expr or None
        Reduction over the first axis on a full match.
    """
    axes, body = _tabulation(term)
    if (
        not isinstance(body, Reduction)
        or body.operator != "sum"
        or not isinstance(body.value, Comprehension)
    ):
        return None
    reduced = body.value
    source, indices = _gather_chain(reduced.body)
    if not isinstance(source, Var) or source.local not in env:
        return None
    x = env[source.local]
    expected = (reduced, *axes)
    if (
        indices != tuple(Var(local=a.binder) for a in expected)
        or tuple(_extent(a.extent) for a in expected) != x.shape
    ):
        return None
    return _Expr("sum_first", x.shape[1:], (x,))


class _Lower:
    """Inline calls by declaration identity and keep indices symbolic until lifting.

    Parameters
    ----------
    module
        Validated module containing the called definitions.
    """

    def __init__(self, module: QiecModule) -> None:
        self.values_only = False
        self.bindings: list[_Expr] = []
        self.functions = {c.id: c for c in module.computations}

    def computation(
        self, c: Computation, env: dict[Local, _Expr], active: frozenset
    ) -> _Expr:
        """Inline a pure computation at its static arguments.

        Parameters
        ----------
        c
            Specialized computation.
        env
            Current bindings.
        active
            Declaration identities on the call stack.

        Returns
        -------
        _Expr
            Tensor result.

        Raises
        ------
        TensorCompileError
            The call recurses or leaves the supported fragment.
        """
        if isinstance(c, Return):
            return self.value(c.value, env)
        if isinstance(c, Bind):
            if c.binder not in free_locals(c.then):
                # A closed value export has no trace or address observer.
                # Never discard a chained address or a resumption check.
                if (
                    self.values_only
                    and isinstance(c.first, CallAddress)
                    and c.first.previous is None
                ):
                    return self.computation(c.then, env, active)
                # Evidence passing can leave a return of an already bound
                # local at the end of a handler clause. Reading this local
                # cannot fail. Keep refusing unused computed arguments.
                if (
                    isinstance(c.first, Return)
                    and isinstance(c.first.value, Var)
                    and c.first.value.local in env
                ):
                    return self.computation(c.then, env, active)
                raise TensorCompileError("unused strict binding")
            v = self.computation(c.first, env, active)
            self.bindings.append(v)
            return self.computation(c.then, {**env, c.binder: v}, active)
        if isinstance(c, Call):
            if c.callee in active:
                raise TensorCompileError("recursive call")
            if c.effects.entries or c.effects.tail is not None:
                raise TensorCompileError("effectful call")
            ps, body = _instantiate_computation(
                self.functions[c.callee], c.static_arguments
            )
            used = free_locals(body)
            if any(p not in used for p in ps):
                raise TensorCompileError("unused call argument")
            actual = {
                p: self.value(v, env) for p, v in zip(ps, c.arguments, strict=True)
            }
            return self.computation(body, actual, active | {c.callee})
        if isinstance(c, Traverse):
            axis = _Expr("axis", (), number=_extent(c.extent))
            body = self.computation(c.body, {**env, c.binder: axis}, active)
            lifted = _lift(axis, body)
            if body.op == "gather" and lifted is body.args[0]:
                # Traversal stacks its results. Cancelling the gather in
                # an identity traversal must not expose the input storage.
                return _Expr("copy", lifted.shape, (lifted,))
            return lifted
        if isinstance(c, SumCase):
            # An element of a positional sum is a summand's element with its
            # position, which no tensor holds.
            raise TensorCompileError("a case on an element of a positional sum")
        raise TensorCompileError(f"unsupported computation {type(c).__name__}")

    def value(self, v: Value, env: dict[Local, _Expr]) -> _Expr:
        """Lower one checked value in its lexical environment.

        Parameters
        ----------
        v
            Value term.
        env
            Current bindings.

        Returns
        -------
        _Expr
            Tensor or symbolic operand.

        Raises
        ------
        TensorCompileError
            The value cannot be represented by the available operations.
        """
        if isinstance(v, Var):
            return env[v.local]
        if isinstance(v, LiteralValue) and isinstance(v.value, (float, int)):
            return _literal(v.value)
        if isinstance(v, LetValue):
            local = env.copy()
            used = set(free_locals(v.body))
            for binding in reversed(v.bindings):
                if binding.binder not in used:
                    raise TensorCompileError("unused strict value binding")
                used.update(free_locals(binding.value))
            for binding in v.bindings:
                local[binding.binder] = self.value(binding.value, local)
                self.bindings.append(local[binding.binder])
            return self.value(v.body, local)
        if isinstance(v, RecordValue):
            fields = tuple(self.value(f.value, env) for f in v.fields)
            # Projection may discard a field. A computed field could raise
            # on evaluation even when no later projection reads it.
            if any(field.op != "parameter" for field in fields):
                raise TensorCompileError("expected a record of tensor parameters")
            return _Expr("record", (), fields, labels=tuple(f.label for f in v.fields))
        if isinstance(v, FieldProjection):
            source = self.value(v.record, env)
            if source.op != "record" or v.label not in source.labels:
                raise TensorCompileError("unresolved record projection")
            return source.args[source.labels.index(v.label)]
        if isinstance(v, SumInjection):
            raise TensorCompileError("an element of a positional sum")
        if isinstance(v, Ordinal):
            # An element of Fin e is held as its position; an element of any
            # other finite type is a value no tensor holds.
            if fin_extent(v.axis) is None:
                raise TensorCompileError("the position of an element of a named type")
            return self.value(v.value, env)
        if isinstance(v, FromOrdinal):
            shape = tensor_shape(v.result_type)
            if fin_extent(v.result_type if shape is None else shape[0]) is None:
                raise TensorCompileError("an element of a named type at a position")
            extent = fin_extent(v.result_type)
            position = self.value(v.value, env)
            # The projection's check holds by construction exactly when the
            # position ranges over an axis no longer than the extent; any
            # other position keeps its run-time check, which no tensor
            # operation here performs.
            if (
                position.op == "axis"
                and extent is not None
                and isinstance(extent, IndexLiteral)
                and isinstance(extent.value, int)
                and position.number <= extent.value
            ):
                return position
            raise TensorCompileError("a checked position projection")
        if isinstance(v, Gather):
            x = self.value(v.value, env)
            index = self.value(v.index, env)
            return _gather(x, index)
        if isinstance(v, PrimitiveApplication):
            if v.name not in POINTWISE and v.name != "int_to_real":
                raise TensorCompileError(f"unsupported primitive {v.name}")
            if v.primitive != primitive(v.name).id:
                raise TensorCompileError("nonstandard primitive")
            args = tuple(self.value(t, env) for t in v.arguments)
            shape = static_shape(v.result_type)
            if shape is None:
                raise TensorCompileError("unresolved primitive shape")
            return _point(v.name, shape, args)
        if isinstance(v, TensorKernel):
            args = tuple(self.value(t, env) for t in v.arguments)
            if v.kernel in ("window", "concat_axis") and len(args) == 2:
                a, b = args
                options = {o.name: o.value for o in v.options}
                if a.shape and options.get("axis") == -len(a.shape):
                    shape = _shape(v.result_type)
                    if v.kernel == "concat_axis" and set(options) == {"axis"}:
                        return _Expr("concat_first", shape, (a, b))
                    if (
                        v.kernel == "window"
                        and set(options) == {"axis", "length"}
                        and b.op == "literal"
                        and type(b.number) is int
                        and 0 <= b.number <= a.shape[0] - shape[0]
                    ):
                        return _Expr("slice_first", shape, (a,), b.number)
            if v.kernel == "transpose" and not v.options and len(args[0].shape) == 2:
                return _Expr("transpose", _shape(v.result_type), args)
            if v.kernel in (
                "sum_axis",
                "amax",
                "amin",
                "softmax_axis",
                "log_softmax_axis",
            ) and tuple((o.name, o.value) for o in v.options) == (("axis", -1),):
                return _Expr(v.kernel, _shape(v.result_type), args)
        if isinstance(v, Comprehension):
            product = _operands(v)
            if product is not None and not product[2]:
                (a, _), (b, _), _ = product
                return _product(env[a], env[b], _shape(v.result_type))
            summed = _sum_axis(v, env)
            if summed is not None:
                return summed
            axis = _Expr("axis", (), number=_extent(v.extent))
            body = self.value(v.body, {**env, v.binder: axis})
            return _lift(axis, body)
        if isinstance(v, Reduction):
            if v.operator == "mean":
                item = self.value(v.value, env)
                if len(item.shape) == 1:
                    return _Expr("mean", (), (item,))
            if v.operator == "sum" and isinstance(v.value, Comprehension):
                value = v.value.body
                if isinstance(value, LiteralValue) and value.value == 1:
                    return _literal(_extent(v.value.extent))
        raise TensorCompileError(f"unsupported tensor term {type(v).__name__}")


def lower_region(
    module: QiecModule, ps: tuple[Local, ...], body: Computation
) -> TensorPlan:
    """Form a closed numerical plan for a specialized tensor computation.

    Parameters
    ----------
    module, ps, body
        Checked definitions, ordered lexical parameters and specialized body.

    Returns
    -------
    TensorPlan
        The region before backend selection.

    Raises
    ------
    TensorCompileError
        A parameter or the result lies outside the supported tensor fragment.
    """
    inputs = tuple(_parameter(p.type) for p in ps)
    lower = _Lower(module)
    result = lower.computation(body, dict(zip(ps, inputs, strict=True)), frozenset())
    if not result.shape:
        raise TensorCompileError("expected a tensor result")
    return build_plan(inputs, result, bindings=tuple(lower.bindings))
