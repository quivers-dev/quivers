"""Compile a closed tensor computation once, before any tensor data is available.

Inline calls at their checked specialization, eliminate tabulation axes, then
lower the resulting tensor DAG to Torch. A full-axis identity cancels a
gather. A fused attention call can also discharge paired gathers after
checking the current CPU indices against the complete bank assignment.
An unsupported term fails compilation, including a dead binding whose
evaluation could fail. Compilation reads no sample tensor data.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import lru_cache
from dataclasses import dataclass
import math
import operator
from typing import TYPE_CHECKING

import torch
from torch import fx
from torch.nn import functional as F
from torch.utils._python_dispatch import is_in_torch_dispatch_mode

from quivers._instances import InstanceReference
from quivers._lazy import lazy_module
from quivers._parameter_domains import demand_parameters
from quivers._positions import demand
from quivers.qiec._tensor_contraction import _operands
from quivers.qiec._distribution_axes import distribution_axes
from quivers.continuous.param_transforms import recorded_checks
from quivers.qiec._models import QiecModel
from quivers.qiec._tensor_operands import _gather_chain, _tabulation
from quivers.qiec.canonical import sampled_element, tensor_shape
from quivers.qiec.discharge import discharge_first_order
from quivers.qiec.distributions import RuntimeDistribution
from quivers.qiec.elimination import free_locals
from quivers.qiec.evaluator import _instantiate_computation
from quivers.qiec.execution import (
    ExecutionFailure,
    parse_static_arguments,
    untensored_argument,
)
from quivers.qiec.families import FAMILIES
from quivers.qiec.module import QiecModule, declaration_registry, validate_module
from quivers.qiec.numbers import NumberDomain, static_shape
from quivers.qiec.primitives import (
    _real_sqrt,
    _refuse_zero_divisor,
    observation_weight,
    primitive,
    scale_weight,
)
from quivers.qiec.terms import (
    Bind,
    Call,
    CallAddress,
    Comprehension,
    Computation,
    DistributionValue,
    FieldProjection,
    FromOrdinal,
    Gather,
    Handle,
    Lambda,
    LetRec,
    LetValue,
    LiteralValue,
    Local,
    LogDensity,
    Ordinal,
    SumCase,
    SumInjection,
    PrimitiveApplication,
    Projection,
    RecordValue,
    Reduction,
    Return,
    TensorKernel,
    TensorValue,
    Traverse,
    TupleValue,
    Value,
    Var,
    WeightSum,
)
from quivers.qiec.types import (
    BOOL,
    INT,
    REAL,
    IndexLiteral,
    IndexTerm,
    RecordType,
    TypeExpr,
    fin_extent,
)
from quivers.qiec.evaluator import EvaluationError, RuntimeRecord

if TYPE_CHECKING:
    from quivers.continuous import tensor_backend
else:
    # The densities of a prepared computation are torch's, whose package
    # imports this one.
    tensor_backend = lazy_module("quivers.continuous.tensor_backend")


class TensorCompileError(ValueError):
    """A checked computation lies outside the dense tensor fragment."""


class _SpecializeFunctions(TensorCompileError):
    """A call needs the checked module's existing first-order translation."""


class _DischargeHandlers(_SpecializeFunctions):
    """A handler needs the checked module's existing discharge."""


type Shape = tuple[int, ...]


class _Law(QiecModel):
    """The static part of a distribution constructed inside a tensor graph.

    Parameters
    ----------
    family
        The family's source name.
    parameters
        The names of the parameters given, in the order of the operands.
    batch
        The extents of the axes along which draws are independent.
    event
        The extents of the plate's axes whose draws are scored together.
    natural
        The family's own event extents.
    """

    family: str
    parameters: tuple[str, ...]
    batch: tuple[int, ...]
    event: tuple[int, ...]
    natural: tuple[int, ...]


@dataclass(frozen=True, slots=True, eq=False)
class _Expr:
    """Represent a tensor operation, sharing terms by binding identity.

    Parameters
    ----------
    op
        Operation name.
    shape
        Specialized extents.
    args
        Operand nodes in evaluation order.
    number
        Literal value, whose Python type is its element type, axis size,
        normalization epsilon, or the position of the axis an operation
        stacks, repeats or indexes.
    labels
        Field names for a closed record of tensor parameters.
    law
        The distribution an operand constructs or scores.
    """

    op: str
    shape: Shape
    args: tuple[_Expr, ...] = ()
    number: int | float = 0
    labels: tuple[str, ...] = ()
    law: _Law | None = None

    def uses(self, axis: _Expr) -> bool:
        """Check dependence without revisiting shared subexpressions.

        Parameters
        ----------
        axis
            Symbolic index bound by a surrounding map.

        Returns
        -------
        bool
            Whether the index occurs in this graph.
        """
        pending: list[_Expr] = [self]
        seen = set()
        while pending:
            item = pending.pop()
            if item is axis:
                return True
            if item not in seen:
                seen.add(item)
                pending.extend(item.args)
        return False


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


def _checked(position: _Expr, extent: int) -> _Expr:
    """Hold integers to the positions of an axis.

    Parameters
    ----------
    position
        The integers.
    extent
        The number of positions.

    Returns
    -------
    _Expr
        The integers themselves where they are known to be positions: a
        literal in range, or the index of an axis no longer than this one.
        Otherwise a node that checks them when it runs.
    """
    if (position.op == "axis" and position.number <= extent) or (
        position.op == "literal" and 0 <= position.number < extent
    ):
        return position
    return _Expr("position", position.shape, (position,), extent)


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
    if x.op == "range":
        # A position read out of the positions of an axis is that position.
        return _checked(i, x.shape[0])
    if x.op == "stack" and x.number == 0:
        # A selected entry replaces its literal only if dropping the others
        # drops no evaluation that could fail.
        if i.op == "axis" and i.number == x.shape[0] == 1:
            return x.args[0]
        if (
            i.op == "literal"
            and 0 <= i.number < x.shape[0]
            and all(
                item.op in ("parameter", "metadata", "literal", "axis")
                for position, item in enumerate(x.args)
                if position != i.number
            )
        ):
            return x.args[int(i.number)]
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


def _align(own: Shape, mapped: _Expr, slice_shape: Shape) -> _Expr:
    """Align an operand mapped over a new axis with a pointwise result.

    The checker gives each operand of a pointwise primitive either no axes
    or exactly the axes of the result. Mapping prepends one axis to the
    result and to each operand that varies along it. The axes an operand
    lacks are thus the leading ones of the slice, over which it was held
    constant, unless it is a scalar, which lacks all of them. In both
    cases the new axis comes first and the operand's own axes come last.

    Parameters
    ----------
    own
        Operand shape before mapping.
    mapped
        The operand with the new axis in front.
    slice_shape
        Result shape before mapping.

    Returns
    -------
    _Expr
        A view of the mapped operand with one more axis than the slice.

    Raises
    ------
    TensorCompileError
        The operand's own axes are not the last axes of the slice, up to
        singletons.
    """
    gap = len(slice_shape) - len(own)
    if gap < 0 or any(
        n not in (1, m) for n, m in zip(own, slice_shape[gap:], strict=True)
    ):
        raise TensorCompileError(
            f"an operand of shape {own} is not aligned with a slice of "
            f"shape {slice_shape}"
        )
    if gap == 0:
        return mapped
    if not own:
        # Normalizations are recognized by this spelling of the view.
        for _ in slice_shape:
            mapped = _column(mapped)
        return mapped
    lead = mapped.shape[0]
    return _Expr("align", (lead, *(1,) * gap, *own), (mapped,))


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


def _entries(x: _Expr) -> tuple[float | int, ...]:
    """The entries of a tensor written out as literals.

    Parameters
    ----------
    x
        The tensor.

    Returns
    -------
    tuple[float | int, ...]
        Each distinct place's entry, or none if one is computed.
    """
    if x.op == "literal":
        return (x.number,)
    if x.op not in ("stack", "repeat"):
        return ()
    parts = tuple(_entries(item) for item in x.args)
    return tuple(n for part in parts for n in part) if all(parts) else ()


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
    if op in ("as_weight", "weight_value"):
        # A log weight is held as the real number it weighs by.
        return args[0]
    if op in ("observation_weight", "scale_weight"):
        entries = _entries(args[0])
        # A small whole number is exact in every dtype, so its check is settled.
        if entries and all(0 <= x <= 2**11 and x == int(x) for x in entries):
            if op == "observation_weight":
                return args[0]
            if args[1].shape == shape and all(x == 1 for x in entries):
                return args[1]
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


def _sqrt(value: torch.Tensor) -> torch.Tensor:
    """Keep the domain check on a square root outside a fused normalization.

    Parameters
    ----------
    value
        Tensor of radicands.

    Returns
    -------
    torch.Tensor
        Elementwise square roots.
    """
    return _real_sqrt(NumberDomain.of(value), value)


def _element(value: float | int | bool, like: torch.Tensor) -> torch.dtype:
    """The dtype a scalar has as an entry of a tensor.

    Parameters
    ----------
    value
        A scalar whose Python type is its element type.
    like
        A floating operand of the computation.

    Returns
    -------
    torch.dtype
        Boolean, 64-bit integer, or the operand's own floating dtype.
    """
    if isinstance(value, bool):
        return torch.bool
    return torch.int64 if isinstance(value, int) else like.dtype


def _stack(
    like: torch.Tensor, axis: int, *entries: torch.Tensor | float | int | bool
) -> torch.Tensor:
    """Assemble the entries of a tensor literal along one axis.

    Parameters
    ----------
    like
        A floating operand that fixes the dtype and device of scalar entries.
    axis
        The position of the literal's outermost axis in the result.
    *entries
        Tensors of one shape, or scalars.

    Returns
    -------
    torch.Tensor
        The tensor, differentiable in every tensor entry. It shares no storage
        with them.
    """
    return torch.stack(
        [
            item
            if isinstance(item, torch.Tensor)
            else like.new_tensor(item, dtype=_element(item, like))
            for item in entries
        ],
        axis,
    )


def _repeat(
    like: torch.Tensor,
    value: torch.Tensor | float | int | bool,
    shape: Shape,
    axis: int,
) -> torch.Tensor:
    """Tabulate a value that does not vary along the tabulated axis.

    Parameters
    ----------
    like
        A floating operand that fixes the dtype and device of a scalar.
    value
        The entry at every position.
    shape
        The extents of the result.
    axis
        The position of the tabulated axis in the result.

    Returns
    -------
    torch.Tensor
        A new tensor with independent storage for every position.
    """
    if not isinstance(value, torch.Tensor):
        entry = like.new_tensor(value, dtype=_element(value, like))
        return entry.expand(shape).clone()
    return value.unsqueeze(axis).expand(shape).clone()


def _divide(left: torch.Tensor | float, right: torch.Tensor) -> torch.Tensor:
    """Check a tensor divisor before evaluating a quotient.

    Parameters
    ----------
    left
        Numerator.
    right
        Divisor.

    Returns
    -------
    torch.Tensor
        Elementwise quotients.
    """
    _refuse_zero_divisor("div_real", right)
    return left / right


def _within(index: torch.Tensor | int, extent: int, refusal: str) -> None:
    """Refuse integers outside an axis as the reference machine refuses them.

    Parameters
    ----------
    index
        Integers of any shape, or one host integer.
    extent
        The number of positions.
    refusal
        The machine's message.

    Raises
    ------
    EvaluationError
        If one lies outside the axis.
    """
    if isinstance(index, torch.Tensor):
        demand((index >= 0) & (index < extent), lambda: EvaluationError(refusal))
    elif not 0 <= index < extent:
        raise EvaluationError(refusal)


def _position(index: torch.Tensor | int, extent: int) -> torch.Tensor | int:
    """Check that integers are positions of an axis.

    Parameters
    ----------
    index
        Integers of any shape, or one host integer.
    extent
        The number of positions.

    Returns
    -------
    torch.Tensor
        The integers, unchanged.

    Raises
    ------
    EvaluationError
        If one lies outside the axis.
    """
    _within(
        index,
        extent,
        f"a position is outside Fin {extent}, whose positions are 0 to {extent - 1}",
    )
    return index


def _take(source: torch.Tensor, axis: int, index: torch.Tensor | int) -> torch.Tensor:
    """Read one slice at a position that is known only when it runs.

    Parameters
    ----------
    source
        The tensor read.
    axis
        The axis the position belongs to.
    index
        One integer.

    Returns
    -------
    torch.Tensor
        The slice, differentiable in the source.

    Raises
    ------
    EvaluationError
        If the position lies outside the axis.
    """
    extent = source.shape[axis]
    _within(index, extent, f"gather index is outside {extent} slices")
    if isinstance(index, torch.Tensor):
        return source.index_select(axis, index.reshape(1)).squeeze(axis)
    return source.select(axis, index)


def _scale(
    coefficient: torch.Tensor | float, density: torch.Tensor | float
) -> torch.Tensor:
    """Scale a log weight whose coefficient or value may be a constant.

    Parameters
    ----------
    coefficient, density
        The operands, at least one of them a tensor.

    Returns
    -------
    torch.Tensor
        The product, zero wherever the coefficient is zero.
    """
    if not isinstance(coefficient, torch.Tensor):
        assert isinstance(density, torch.Tensor)
        coefficient = density.new_tensor(coefficient)
    if not isinstance(density, torch.Tensor):
        density = coefficient.new_tensor(density)
    return scale_weight(coefficient, density)


_POINTWISE = {
    "mul_real": operator.mul,
    "div_real": operator.truediv,
    "add_real": operator.add,
    "sub_real": operator.sub,
    "select_real": torch.where,
    "select_bool": torch.where,
    "gt_real": operator.gt,
    "lt_real": operator.lt,
    "le_real": operator.le,
    "ge_real": operator.ge,
    "eq_real": operator.eq,
    "ne_real": operator.ne,
    "sqrt": _sqrt,
    "exp": torch.exp,
    "softplus": F.softplus,
    "sigmoid": torch.sigmoid,
    "relu": torch.relu,
    "neg_real": operator.neg,
    "add_weight": operator.add,
    "scale_weight": _scale,
    "observation_weight": observation_weight,
}


def _density(
    like: torch.Tensor,
    name: str,
    parameters: tuple[str, ...],
    batch: Shape,
    event: Shape,
    natural: Shape,
    *operands: torch.Tensor | float | int | bool,
) -> torch.Tensor:
    """Score a point under a family with its torch density.

    Parameters
    ----------
    like
        A floating operand that fixes the dtype and device of scalars.
    name
        The family's source name.
    parameters
        The names of the parameters given.
    batch, event, natural
        The plate's batch and event extents and the family's own event.
    *operands
        The parameters in order, then the point.

    Returns
    -------
    torch.Tensor
        The log density at each batch position, differentiable in the
        parameters and the point.
    """
    *given, point = (
        item
        if isinstance(item, torch.Tensor)
        else like.new_tensor(item, dtype=_element(item, like))
        for item in operands
    )
    record = FAMILIES[name]
    arguments = dict(zip(parameters, given, strict=True))
    with recorded_checks():
        demand_parameters(
            name,
            ((item.name, item.constraint) for item in record.parameters),
            record.conditions,
            arguments,
        )
        return RuntimeDistribution(
            backend=tensor_backend.TensorBackend(),
            numbers=NumberDomain.of(like),
            family=name,
            arguments=arguments,
            batch=batch,
            event=event,
            ranks={item.name: item.rank for item in record.parameters},
            natural=natural,
        ).log_prob(point, keep_batch=True)


def _lift_density(n: int, body: _Expr, lifted: tuple[_Expr, ...]) -> _Expr:
    """Score one point per position of a mapped axis at once.

    The mapped axis becomes the first batch axis of the plate, and the event
    axes are totalled at each of its positions alone.

    Parameters
    ----------
    n
        The extent of the mapped axis.
    body
        The density at one position.
    lifted
        Its operands over the mapped axis.

    Returns
    -------
    _Expr
        The densities along the mapped axis.
    """
    law = body.law
    assert law is not None
    plate = (*law.batch, *law.event)
    ranks = {item.name: item.rank for item in FAMILIES[law.family].parameters}
    operands = []
    for name, own, mapped in zip(law.parameters, body.args, lifted, strict=False):
        if plate and len(own.shape) == ranks[name]:
            # A parameter shared by the plate keeps its place beside it.
            shape = (n, *(1,) * len(plate), *own.shape)
            mapped = _Expr("align", shape, (mapped,))
        operands.append(mapped)
    return _Expr(
        "density",
        (n, *body.shape),
        (*operands, lifted[-1]),
        law=law.with_(batch=(n, *law.batch)),
    )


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
            if body.op in ("record", "tuple", "law"):
                raise TensorCompileError("a tabulation of products")
            return _Expr("repeat", shape, (body,))
        if body is axis:
            return _Expr("range", shape)
        if body.op == "gather":
            src, i = body.args
            # A separate index for each row, as in logp[row, target[row]].
            # Neither a prefix traversal nor one common index is this operation.
            if (
                src.op == "gather"
                and src.args[1] is axis
                and len(src.args[0].shape) == 2
                and src.args[0].shape[0] == n
                and not src.args[0].uses(axis)
                and i.uses(axis)
            ):
                ix = lift(i)
                if ix.shape == (n,):
                    return _Expr("select_columns", shape, (src.args[0], ix))
            if not src.uses(axis):
                if i is axis and src.shape[0] == n:
                    return src
                if i is not axis and i.uses(axis):
                    ix = lift(i)
                    if ix.shape == (n,):
                        return _Expr("select_rows", shape, (src, ix))
            elif i.op == "literal":
                return _Expr("gather", shape, (lift(src), i), body.number + 1)
        if body.op == "position":
            return _Expr("position", shape, (lift(body.args[0]),), body.number)
        if body.op == "density":
            return _lift_density(n, body, tuple(lift(item) for item in body.args))
        if body.op == "stack":
            # Every row of the map holds the same entries at the same places,
            # so an entry that does not vary is repeated along the new axis.
            entries = tuple(lift(item) for item in body.args)
            return _Expr("stack", shape, entries, body.number + 1)
        if body.op == "repeat":
            return _Expr("repeat", shape, (lift(body.args[0]),), body.number + 1)
        if body.op in _POINTWISE or body.op.startswith("host:"):
            args = []
            for x in body.args:
                if x.uses(axis):
                    args.append(_align(x.shape, lift(x), body.shape))
                else:
                    args.append(x)
            return _point(body.op, shape, tuple(args))
        if body.op in (
            "align",
            "column",
            "mean",
            "sum",
            "prod",
            "amin",
            "amax",
            "sum_axis",
            "softmax_axis",
        ) and body.args[0].uses(axis):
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
    densities
        Whether torch may score a distribution. A run of the reference
        machine scores with the backend it was given.
    """

    def __init__(self, module: QiecModule, densities: bool = True) -> None:
        self.functions = {c.id: c for c in module.computations}
        self.densities = densities
        self.packed: list[_Expr] = []

    def unread(self, body: _Expr) -> tuple[_Expr, ...]:
        """The components of products that a result does not evaluate.

        Parameters
        ----------
        body
            The result.

        Returns
        -------
        tuple of _Expr
            The packed operands absent from its graph whose evaluation
            could fail, in source order.
        """
        if not self.packed:
            return ()
        reached = {body}
        pending = [body]
        while pending:
            for item in pending.pop().args:
                if item not in reached:
                    reached.add(item)
                    pending.append(item)
        total = ("parameter", "metadata", "literal", "axis", "range")
        return tuple(
            item
            for item in dict.fromkeys(self.packed)
            if item not in reached and item.op not in total
        )

    def map(self, axis: _Expr, body: _Expr) -> _Expr:
        """Map a slice over an axis, keeping every evaluation of the slice.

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
            A slice evaluates an operand that its result does not contain,
            or the mapping cannot be vectorized safely.
        """
        if any(item.uses(axis) for item in self.unread(body)):
            raise TensorCompileError("unused strict value in a mapped slice")
        self.packed[:] = [item for item in self.packed if not item.uses(axis)]
        return _lift(axis, body)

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
        if isinstance(c, LetRec):
            raise _SpecializeFunctions("local functions need static specialization")
        if isinstance(c, Handle):
            raise _DischargeHandlers("a handler that could not be discharged")
        if isinstance(c, Return):
            return self.value(c.value, env)
        if isinstance(c, Bind):
            if c.binder not in free_locals(c.then):
                # Evidence passing can leave a return of an already bound
                # local at the end of a handler clause. Reading this local,
                # or a component of it, cannot fail: a dropped component is
                # evaluated where its product is packed. The address of a
                # call reads nothing. Keep refusing unused computed arguments.
                read = c.first.value if isinstance(c.first, Return) else None
                while isinstance(read, Projection):
                    read = read.value
                if isinstance(c.first, CallAddress) or (
                    isinstance(read, Var) and read.local in env
                ):
                    return self.computation(c.then, env, active)
                raise TensorCompileError("unused strict binding")
            v = self.computation(c.first, env, active)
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
            # Lifted functions in the same group can share a captured
            # environment. Reading an unused local is total. Keep refusing
            # an unused expression whose evaluation could fail.
            if any(
                p not in used and not (isinstance(v, Var) and v.local in env)
                for p, v in zip(ps, c.arguments, strict=True)
            ):
                raise TensorCompileError("unused call argument")
            actual = {
                p: self.value(v, env) for p, v in zip(ps, c.arguments, strict=True)
            }
            return self.computation(body, actual, active | {c.callee})
        if isinstance(c, Traverse):
            axis = _Expr("axis", (), number=_extent(c.extent))
            body = self.computation(c.body, {**env, c.binder: axis}, active)
            lifted = self.map(axis, body)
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
            return _literal(float(v.value) if v.type == REAL else v.value)
        if isinstance(v, TensorValue):
            entries = tuple(self.value(item, env) for item in v.items)
            shape = _shape(v.result_type)
            if any(item.shape != shape[1:] for item in entries):
                raise TensorCompileError("expected tensor entries of one shape")
            if any(item.op in ("record", "tuple") for item in entries):
                raise TensorCompileError("a tensor of products")
            return _Expr("stack", shape, entries)
        if isinstance(v, LetValue):
            local = env.copy()
            used = set(free_locals(v.body))
            for binding in reversed(v.bindings):
                if binding.binder not in used:
                    raise TensorCompileError("unused strict value binding")
                used.update(free_locals(binding.value))
            for binding in v.bindings:
                local[binding.binder] = self.value(binding.value, local)
            return self.value(v.body, local)
        if isinstance(v, Lambda):
            raise _SpecializeFunctions("function arguments must be statically known")
        if isinstance(v, TupleValue) and all(isinstance(item, Var) for item in v.items):
            # First-order specialization packs a call's arguments into a
            # product. Only project locals, preserving all strict evaluations.
            items = tuple(self.value(item, env) for item in v.items)
            self.packed.extend(items)
            return _Expr("tuple", (), items)
        if isinstance(v, Projection):
            source = self.value(v.value, env)
            if source.op == "tuple":
                return source.args[v.position]
            raise TensorCompileError("expected a product of local arguments")
        if isinstance(v, RecordValue):
            fields = tuple(self.value(f.value, env) for f in v.fields)
            # Projection may discard a field. A computed field could raise
            # on evaluation even when no later projection reads it.
            if any(field.op not in ("parameter", "record") for field in fields):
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
            extent = fin_extent(v.result_type if shape is None else shape[0])
            position = self.value(v.value, env)
            if not isinstance(extent, IndexLiteral) or not isinstance(
                extent.value, int
            ):
                raise TensorCompileError("expected a positive static extent")
            return _checked(position, extent.value)
        if isinstance(v, Gather):
            x = self.value(v.value, env)
            index = self.value(v.index, env)
            return _gather(x, index)
        if isinstance(v, PrimitiveApplication):
            folded = ("int_to_real", "as_weight", "weight_value")
            if v.name not in _POINTWISE and v.name not in folded:
                raise TensorCompileError(f"unsupported primitive {v.name}")
            if v.primitive != primitive(v.name).id:
                raise TensorCompileError("nonstandard primitive")
            args = tuple(self.value(t, env) for t in v.arguments)
            shape = static_shape(v.result_type)
            if shape is None:
                raise TensorCompileError("unresolved primitive shape")
            return _point(v.name, shape, args)
        if isinstance(v, WeightSum):
            total = self.value(v.value, env)
            while total.shape:
                total = _Expr("sum", total.shape[:-1], (total,))
            return total
        if isinstance(v, DistributionValue):
            return self._law(v, env)
        if isinstance(v, LogDensity):
            source = self.value(v.sampleable, env)
            if source.law is None:
                raise TensorCompileError("expected a constructed distribution")
            point = self.value(v.value, env)
            law = source.law
            if not v.batch:
                # A total over the batch axes treats them as event axes.
                law = law.with_(batch=(), event=(*law.batch, *law.event))
            return _Expr("density", law.batch, (*source.args, point), law=law)
        if isinstance(v, TensorKernel):
            args = tuple(self.value(t, env) for t in v.arguments)
            if v.kernel == "transpose" and not v.options and len(args[0].shape) == 2:
                return _Expr("transpose", _shape(v.result_type), args)
            if v.kernel in (
                "sum_axis",
                "amax",
                "amin",
                "softmax_axis",
                "log_softmax_axis",
            ) and tuple((o.name, o.value) for o in v.options) == (("axis", -1),):
                shape = static_shape(v.result_type)
                if shape is not None and all(n > 0 for n in shape):
                    return _Expr(v.kernel, shape, args)
        if isinstance(v, Comprehension):
            product = _operands(v)
            if product is not None and not product[2]:
                (a, _), (b, _), _ = product
                return _product(env[a], env[b], _shape(v.result_type))
            summed = _sum_axis(v, env)
            if summed is not None:
                return summed
            axis = _Expr("axis", (), number=_extent(v.extent))
            return self.map(axis, self.value(v.body, {**env, v.binder: axis}))
        if isinstance(v, Reduction):
            if v.operator == "sum" and isinstance(v.value, Comprehension):
                value = v.value.body
                if isinstance(value, LiteralValue) and value.value == 1:
                    count = _extent(v.value.extent)
                    return _literal(float(count) if v.result_type == REAL else count)
            if v.operator in ("mean", "sum", "prod") and v.result_type == REAL:
                item = self.value(v.value, env)
                if len(item.shape) == 1:
                    return _Expr(v.operator, (), (item,))
            raise TensorCompileError(f"{v.operator} requires a static real vector")
        raise TensorCompileError(f"unsupported tensor term {type(v).__name__}")

    def _law(self, v: DistributionValue, env: dict[Local, _Expr]) -> _Expr:
        """Construct a distribution of a registered family in the graph.

        Parameters
        ----------
        v
            The construction.
        env
            Current bindings.

        Returns
        -------
        _Expr
            Its parameters, with its family and plate.

        Raises
        ------
        TensorCompileError
            The run scores the family itself, or the module declares it.
        """
        if not self.densities:
            raise TensorCompileError("a density the run's own backend scores")
        record = FAMILIES.get(v.name)
        if record is None or record.id != v.family:
            raise TensorCompileError(f"the declared family {v.name}")
        sampled = sampled_element(v.result_type)
        own = static_shape(sampled) if sampled is not None else None
        if own is None:
            raise TensorCompileError("unresolved distribution shape")
        natural = own[len(own) - record.event_rank :] if record.event_rank else ()
        ranks = {item.name: item.rank for item in record.parameters}
        operands = []
        for name, argument in v.arguments:
            operand = self.value(argument, env)
            if not operand.shape:
                # A scalar given for a tensor parameter fills it.
                sizes = natural[-1:] * ranks[name]
                for size in reversed(natural if len(natural) == ranks[name] else sizes):
                    operand = _Expr("repeat", (size, *operand.shape), (operand,))
            operands.append(operand)
        event = tuple(_extent(axis.size) for axis in v.plate.event)
        return _Expr(
            "law",
            (),
            tuple(operands),
            law=_Law(
                family=v.name,
                parameters=tuple(name for name, _ in v.arguments),
                batch=tuple(_extent(axis.size) for axis in distribution_axes(v)[0]),
                event=event[: max(len(event) - record.event_rank, 0)],
                natural=natural,
            ),
        )


def _rms(x: torch.Tensor, eps: float, gain: torch.Tensor | None = None) -> torch.Tensor:
    """Keep the written quotient, including its zero-divisor check.

    Parameters
    ----------
    x
        Rows to normalize.
    eps
        Regularizer added to each mean square.
    gain
        Optional last-axis weight.

    Returns
    -------
    torch.Tensor
        Normalized rows.
    """
    scale = torch.sqrt((x * x).mean(-1, keepdim=True) + eps)
    # The mean square is nonnegative or NaN. A positive normal epsilon
    # in the working dtype prevents a zero divisor even with denormal
    # flushing. A NaN already passes the nonzero check and propagates.
    # Keep the check when a positive source literal can round to zero.
    if x.dtype in (torch.float32, torch.float64) and eps >= 2.0**-126:
        y = x / scale
    else:
        y = _divide(x, scale)
    return y if gain is None else y * gain


def _attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None = None
) -> torch.Tensor:
    """Batch the original masked normalization without changing its arithmetic.

    PyTorch's fused implementations may reassociate the scaling, handle
    nonfinite scores differently, or lack a second derivative. A later
    effect can inspect the result, including a comparison at a boundary.

    Parameters
    ----------
    q, k, v
        Queries, keys and values, possibly with a leading head axis.
    mask
        Visibility matrix shared by the heads.

    Returns
    -------
    torch.Tensor
        The weighted values.
    """
    # The source traverses heads. A single batched product can round
    # differently from those separate matrix products, even on CPU.
    # Stack only complete contiguous score planes. All reductions still
    # operate on the original last axis. Keep an incomplete vector tail
    # or a higher-rank mapping on the per-head path.
    together = (
        q.ndim == 3
        and mask is not None
        and mask.is_contiguous()
        and mask.numel() % 32 == 0
        and torch.get_num_threads() == 1
    )
    if q.ndim > 2 and not together:
        return torch.stack(
            [_attention(a, b, c, mask) for a, b, c in zip(q, k, v, strict=True)]
        )
    dots = (
        torch.stack([a @ b.mT for a, b in zip(q.unbind(), k.unbind(), strict=True)])
        if together
        else q @ k.mT
    )
    scores = dots / math.sqrt(q.shape[-1])
    if mask is None:
        return scores.softmax(-1) @ v
    low = scores.amin(-1, keepdim=True)
    peak = torch.where(mask, scores, low).amax(-1, keepdim=True)
    delta = torch.where(mask, scores, peak) - peak
    mass = torch.where(mask, delta.exp(), 0.0)
    total = mass.sum(-1, keepdim=True)
    probabilities = mass / torch.where(total > 0, total, 1.0)
    if together:
        return torch.stack(
            [a @ b for a, b in zip(probabilities.unbind(), v.unbind(), strict=True)]
        )
    return probabilities @ v


def _masked_softmax(scores: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Normalize visible finite scores and return zero on an empty row.

    Parameters
    ----------
    scores
        A matrix with vocabulary or key positions on its last axis.
    mask
        A boolean matrix of the same shape, true at visible positions.

    Returns
    -------
    torch.Tensor
        Probabilities with a zero derivative at hidden positions.
    """
    hidden = ~mask
    # Even the smallest finite score must beat an excluded position.
    # The second fill erases empty rows, the first cuts off their adjoints.
    # Anomaly detection also observes the intermediate softmax backward.
    masked = scores.masked_fill(hidden, -math.inf)
    if torch.is_anomaly_enabled():
        masked = masked.masked_fill(hidden.all(-1, keepdim=True), 0.0)
    return masked.softmax(-1).masked_fill(hidden, 0.0)


def _indexed_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
    *,
    attn_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Use grouped-query attention for a regular assignment of heads to banks.

    Parameters
    ----------
    q, k, v
        Query heads and the two unexpanded banks.
    indices
        One key and value bank index per head.
    attn_mask
        A visibility matrix shared by the heads.

    Returns
    -------
    torch.Tensor
        Attention results in the original head order. Compare the current
        CPU indices on every call. Other devices and irregular assignments
        retain both gathers, including their bounds checks.
    """
    if (
        type(q) is type(k) is type(v) is type(indices) is torch.Tensor
        and indices.device.type == "cpu"
        and q.dtype in (torch.float32, torch.float64)
        and q.is_contiguous()
        and k.is_contiguous()
        and v.is_contiguous()
        and _unobserved_cpu(q.dtype == torch.float32)
    ):
        banks = k.shape[0]
        order = torch.arange(q.shape[0], device=indices.device)
        # A cyclic assignment interleaves the groups. Treat the banks
        # as a batch and the repetitions as queries of a single bank.
        if torch.equal(indices, order % banks):
            queries = q.unflatten(0, (-1, banks)).transpose(0, 1)
            heads = F.scaled_dot_product_attention(
                queries,
                k.unsqueeze(1),
                v.unsqueeze(1),
                attn_mask=attn_mask,
                enable_gqa=True,
            )
            return heads.transpose(0, 1).flatten(0, 1)
        if torch.equal(indices, order // (q.shape[0] // banks)):
            return F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, enable_gqa=True
            )
    return F.scaled_dot_product_attention(
        q, k.index_select(0, indices), v.index_select(0, indices), attn_mask=attn_mask
    )


def _sum_row_products(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Contract banks of single rows with their projections in one product.

    Parameters
    ----------
    x, w
        Rows of shape (banks, 1, width) and weights of shape
        (banks, width, output).

    Returns
    -------
    torch.Tensor
        One output row. Fold the banks into the contraction only when
        both views are free and the product runs at native precision.
    """
    if (
        type(x) is type(w) is torch.Tensor
        and x.device.type == "cpu"
        and x.dtype == w.dtype
        and x.dtype in (torch.float32, torch.float64)
        and x.is_contiguous()
        and w.is_contiguous()
        and _unobserved_cpu(x.dtype == torch.float32)
    ):
        return x.view(1, -1) @ w.view(-1, w.shape[-1])
    return torch.bmm(x, w).sum(0)


def _emit(
    inputs: tuple[_Expr, ...],
    result: _Expr,
    *,
    reference: bool,
    real_input: int,
    strict: tuple[_Expr, ...] = (),
) -> Callable[..., torch.Tensor]:
    """Generate a positional Torch function from a tensor graph.

    Parameters
    ----------
    inputs
        Parameters in declaration order.
    result
        Graph root.
    reference
        Keep the source arithmetic and higher derivatives for ordinary evaluation.
    real_input
        Position of an operand determining the floating dtype and device.
    strict
        Additional evaluated operands in a structured computation.

    Returns
    -------
    Callable
        A function retaining ordinary Torch gradients.

    Raises
    ------
    TensorCompileError
        The result is unsupported or contains an unresolved index.
    """
    graph = fx.Graph()
    nodes: dict[_Expr, fx.Node | float | int] = {
        x: graph.placeholder(f"arg{i}") for i, x in enumerate(inputs)
    }

    batches: dict[tuple[_Expr, int], fx.Node] = {}
    row_sums: list[tuple[fx.Node, fx.Node]] = []
    indexed_heads: list[tuple[fx.Node, fx.Node, fx.Node]] = []

    def emit(x: _Expr) -> fx.Node | float | int:
        """Emit an operand once per binding.

        Parameters
        ----------
        x
            Tensor expression.

        Returns
        -------
        fx.Node or float or int
            Torch operation or inline literal.

        Raises
        ------
        TensorCompileError
            An expression lacks a tensor lowering.
        """
        if x in nodes:
            return nodes[x]
        operands = x.args
        if x.op == "masked_softmax":
            operands = x.args[2:] if reference else x.args[:2]
        args = tuple(read(a) if x.op == "density" else emit(a) for a in operands)
        if x.op == "literal":
            return x.number
        if x.op == "literal_sqrt":
            scalar = graph.call_method(
                "new_tensor", (nodes[inputs[real_input]], x.number)
            )
            node = graph.call_function(_sqrt, (scalar,))
        elif x.op in _POINTWISE:
            target = _POINTWISE[x.op]
            if x.op == "div_real":
                if isinstance(args[1], fx.Node):
                    target = _divide
                elif args[1] == 0:
                    raise TensorCompileError("division by a literal zero")
                elif abs(args[1]) < 2**-14:
                    # A nonzero literal can round to zero in a narrow dtype.
                    divisor = graph.call_method(
                        "new_tensor", (nodes[inputs[real_input]], args[1])
                    )
                    args = (args[0], divisor)
                    target = _divide
            if not any(isinstance(arg, fx.Node) for arg in args):
                if x.op in ("select_real", "select_bool"):
                    raise TensorCompileError("unsupported constant expression")
                # Constants are rounded to the run's dtype before each operation.
                args = tuple(
                    graph.call_function(_repeat, (nodes[inputs[real_input]], a, (), 0))
                    for a in args
                )
            if x.op == "select_real" and (
                not isinstance(args[0], fx.Node)
                or not any(isinstance(arg, fx.Node) for arg in args[1:])
            ):
                raise TensorCompileError("expected a tensor mask and a tensor branch")
            node = graph.call_function(target, args)
        elif reference and (x.op.startswith("mapped_") or x.op == "expand_bank"):
            # Batching independent contractions can change rounding.
            raise TensorCompileError("mapped operation needs prepared execution")
        elif x.op == "expand_bank":
            node = graph.call_method("unsqueeze", (args[0], 1))
        elif x.op == "mapped_matmul":
            node = graph.call_function(operator.matmul, args)
        elif x.op == "mapped_select":
            node = graph.call_method("index_select", (args[0], 1, args[1]))
        elif x.op == "mapped_sum":
            node = graph.call_method("sum", (args[0], 1))
        elif x.op == "matmul":
            # A shared left matrix can be expanded once for all projections
            # with this batch size. bmm avoids reshape/expand work in matmul
            # and gives one reduction of the shared view in reverse mode.
            a, b = x.args
            # For (m, k) @ (h, k, n), reverse mode can materialize
            # h*m*k input adjoints before summing over h. When this
            # exceeds the h*k*n weights, or the expanded gradient is
            # large in its own right, let matmul fold the right operand
            # into a matrix. Cap forced expansion at 8192 elements
            # (64 KiB in float64). At 4 x 64 x 256, the pullback through
            # eight decoder transitions exceeded the timing budget even
            # though a single isolated product was competitive.
            # Equal, explicit batch axes need no broadcasting or folding.
            # Keep a rank-two operand on matmul in reference mode, since
            # folding the other operand can change the reduction order.
            if len(a.shape) == len(b.shape) == 3 and a.shape[0] == b.shape[0]:
                node = graph.call_function(torch.bmm, args)
            elif reference:
                node = graph.call_function(operator.matmul, args)
            elif (
                len(b.shape) == 3
                and len(a.shape) == 2
                # With one row, keep the matrix-vector lowering of
                # matmul. Expanding the row across banks creates one
                # extra bank of adjoints for every vector projection.
                and 1 < a.shape[0] <= b.shape[2]
                and b.shape[0] * a.shape[0] * a.shape[1] <= 8192
            ):
                key = (a, b.shape[0])
                if key not in batches:
                    batches[key] = graph.call_method(
                        "expand", (args[0], b.shape[0], -1, -1)
                    )
                node = graph.call_function(torch.bmm, (batches[key], args[1]))
            else:
                node = graph.call_function(operator.matmul, args)
        elif x.op == "copy":
            node = graph.call_function(
                torch.clone, args, {"memory_format": torch.contiguous_format}
            )
        elif x.op == "transpose":
            node = graph.call_function(torch.transpose, (args[0], -2, -1))
        elif x.op == "column":
            node = graph.call_function(torch.unsqueeze, (args[0], -1))
        elif x.op == "align":
            node = graph.call_method("reshape", (args[0], x.shape))
        elif x.op == "select_rows":
            node = graph.call_method("index_select", (args[0], 0, args[1]))
        elif x.op == "select_columns":
            columns = graph.call_method("unsqueeze", (args[1], 1))
            selected = graph.call_method("gather", (args[0], 1, columns))
            node = graph.call_method("squeeze", (selected, 1))
        elif x.op == "sum_first":
            node = graph.call_method("sum", (args[0], 0))
            product = args[0]
            if (
                not reference
                and isinstance(product, fx.Node)
                and product.target is torch.bmm
                and x.args[0].shape[0] > 1
                and x.shape[0] == 1
            ):
                row_sums.append((product, node))
        elif (
            x.op == "gather"
            and type(args[1]) is int
            and 0 <= args[1] < x.args[0].shape[int(x.number)]
        ):
            node = graph.call_method("select", (args[0], x.number, args[1]))
        elif x.op == "gather" and x.args[1].op in ("gather", "position", "metadata"):
            node = graph.call_function(_take, (args[0], int(x.number), args[1]))
        elif x.op == "stack":
            node = graph.call_function(
                _stack, (nodes[inputs[real_input]], x.number, *args)
            )
        elif x.op == "repeat":
            node = graph.call_function(
                _repeat, (nodes[inputs[real_input]], args[0], x.shape, x.number)
            )
        elif x.op == "range":
            node = graph.call_function(
                torch.arange,
                (x.shape[0],),
                {
                    "device": graph.call_function(
                        getattr, (nodes[inputs[real_input]], "device")
                    )
                },
            )
        elif x.op == "position":
            node = graph.call_function(_position, (args[0], x.number))
        elif x.op == "density" and x.law is not None:
            node = graph.call_function(
                _density,
                (
                    nodes[inputs[real_input]],
                    x.law.family,
                    x.law.parameters,
                    x.law.batch,
                    x.law.event,
                    x.law.natural,
                    *args,
                ),
            )
        elif x.op in ("mean", "sum", "prod", "sum_axis", "amin", "amax"):
            node = graph.call_method(
                "sum" if x.op == "sum_axis" else x.op, (args[0], -1)
            )
        elif x.op == "masked_softmax":
            node = graph.call_function(
                operator.truediv if reference else _masked_softmax, args
            )
        elif x.op == "softmax_axis":
            node = graph.call_function(torch.softmax, (args[0], -1))
        elif x.op == "log_softmax_axis":
            node = graph.call_function(torch.log_softmax, (args[0], -1))
        elif x.op == "attention" and reference:
            node = graph.call_function(_attention, args)
        elif x.op == "attention":
            node = graph.call_function(
                F.scaled_dot_product_attention,
                args[:3],
                {"attn_mask": args[3] if len(args) == 4 else None},
            )
            q, k, v, *masks = x.args
            if (
                k.op == v.op == "select_rows"
                and k.args[1] is v.args[1]
                and len(q.shape) == len(k.shape) == len(v.shape) == 3
                and q.shape[1] == 1
                and q.shape[-1] == v.shape[-1]
                and k.args[0].shape == v.args[0].shape
                and q.shape[0] > k.args[0].shape[0]
                and q.shape[0] % k.args[0].shape[0] == 0
                and all(len(mask.shape) == 2 for mask in masks)
                and isinstance(args[1], fx.Node)
                and isinstance(args[2], fx.Node)
            ):
                indexed_heads.append((args[1], args[2], node))
        elif x.op == "rms" and reference:
            node = graph.call_function(_rms, (args[0], x.number, *args[1:]))
        elif x.op in ("rms", "mapped_rms"):
            gain = args[1] if len(args) == 2 else None
            node = graph.call_function(
                F.rms_norm, (args[0], x.shape[-1:], gain, x.number)
            )
        elif x.op == "record" or x.op.startswith(("host:", "structure:")):
            from quivers.qiec._tensor_records import emit_structure

            node = emit_structure(graph, x, args)
        else:
            raise TensorCompileError(f"cannot emit {x.op}")
        nodes[x] = node
        return node

    def read(x: _Expr) -> fx.Node | float | int:
        """Emit an operand that its consumer neither keeps nor returns.

        Parameters
        ----------
        x
            Tensor expression.

        Returns
        -------
        fx.Node or float or int
            As `emit` gives it, except that the literal of one tensor, unless
            already assembled, is a view of that tensor.
        """
        if x in nodes or x.op != "stack" or len(x.args) != 1 or not x.args[0].shape:
            return emit(x)
        return graph.call_method("unsqueeze", (emit(x.args[0]), x.number))

    for operand in strict:
        emit(operand)
    output = emit(result)
    if not isinstance(output, fx.Node):
        raise TensorCompileError("expected a tensor result")
    graph.output(output)
    for keys, values, attention in indexed_heads:
        # Keep the evaluation order of any intervening strict computation.
        if (
            keys.next is values
            and values.next is attention
            and attention.args[0] is not keys
            and attention.args[0] is not values
            and len(keys.users) == len(values.users) == 1
        ):
            attention.target = _indexed_attention
            attention.args = (
                attention.args[0],
                keys.args[0],
                values.args[0],
                keys.args[2],
            )
            graph.erase_node(values)
            graph.erase_node(keys)
    # A product bound by a strict let can also be returned separately.
    # Fuse only after every use, including the result, has been emitted.
    for product, total in row_sums:
        if len(product.users) == 1:
            product.target = _sum_row_products
            total.replace_all_uses_with(product)
            graph.erase_node(total)
    return fx.GraphModule({}, graph).forward


def compile_tensor(
    module: QiecModule, name: str, static_arguments: tuple[str, ...] = ()
) -> Callable[..., torch.Tensor | RuntimeRecord]:
    """Prepare a specialized tensor entry with native autograd.

    Parameters
    ----------
    module
        Checked source module.
    name
        Computation to specialize.
    static_arguments
        Static telescope assignments.

    Returns
    -------
    Callable
        A positional tensor function.

    Raises
    ------
    TensorCompileError
        The entry is outside the supported tensor fragment.
    ExecutionFailure
        With code ``qiec-run-argument``, at the computation's origin, if a
        parameter holds an element of a sum, which has no tensor form.
    """
    validate_module(module)
    function = next((c for c in module.computations if c.name == name), None)
    if function is None:
        raise TensorCompileError(f"unknown computation {name!r}")
    if function.type.effects.entries or function.type.effects.tail is not None:
        raise TensorCompileError("expected a closed pure computation")
    static = parse_static_arguments(module, name, static_arguments)
    ps, body = _instantiate_computation(function, static)
    registry = declaration_registry(module)
    for parameter in ps:
        refusal = untensored_argument(
            function, parameter.name, parameter.type, registry
        )
        if refusal is not None:
            raise ExecutionFailure(refusal)
    origin = function.origin
    location = f"{origin.file or origin.module}:{origin.line or 1}: {name}"
    try:
        product = isinstance(function.type.result, RecordType) or any(
            isinstance(p.type, RecordType) for p in ps
        )
        try:
            if product:
                from quivers.qiec._tensor_records import prepare_record

                return prepare_record(module, ps, body, location)
            return _prepare(module, ps, body, reference=False)
        except _SpecializeFunctions:
            # Reuse closure conversion and specialization, including the
            # existing cache. No tensor input participates in this decision.
            from quivers.qiec.elimination import EliminationError, first_order_module

            try:
                lowered = first_order_module(module, elements=False)
            except EliminationError as exc:
                raise TensorCompileError(f"cannot specialize this call: {exc}") from exc
            entry = next((c for c in lowered.computations if c.id == function.id), None)
            if entry is None or (not product and entry.type != function.type):
                raise TensorCompileError("specialization changed the entry type")

            def prepared(
                source: QiecModule,
            ) -> Callable[..., torch.Tensor | RuntimeRecord]:
                """Prepare the entry from a translation of the module.

                Parameters
                ----------
                source
                    The first-order module, or its discharge.

                Returns
                -------
                Callable
                    The prepared function.
                """
                entry = next(c for c in source.computations if c.id == function.id)
                arguments, direct = _instantiate_computation(entry, static)
                if not product:
                    return _prepare(source, arguments, direct, reference=False)
                from quivers.qiec._tensor_records import prepare_record
                from quivers.qiec.substitution import (
                    instantiate_telescope,
                    substitute_type,
                )

                result = substitute_type(
                    function.type.result,
                    instantiate_telescope(function.telescope, static),
                )
                return prepare_record(
                    source, ps, direct, location, erased=(arguments, result)
                )

            try:
                return prepared(lowered)
            except _DischargeHandlers:
                discharged = discharge_first_order(lowered)
                try:
                    return prepared(discharged.module)
                except _DischargeHandlers as exc:
                    reasons = "; ".join(item.reason for item in discharged.obstacles)
                    raise TensorCompileError(f"{exc}: {reasons}") from exc
            except TensorCompileError as exc:
                raise TensorCompileError(
                    f"expected statically known function calls: {exc}"
                ) from exc
    except TensorCompileError as exc:
        raise TensorCompileError(f"{location}: {exc}") from exc


def _prepare(
    module: QiecModule,
    ps: tuple[Local, ...],
    body: Computation,
    *,
    reference: bool,
    region: bool = False,
) -> Callable[..., torch.Tensor]:
    """Compile an open region with explicit lexical inputs.

    Parameters
    ----------
    module
        Validated definitions available to calls.
    ps
        Free tensor variables in argument order.
    body
        Specialized computation.
    reference
        Preserve source arithmetic for the reference machine.
    region
        Whether the computation is part of a run of the reference machine,
        which scores distributions itself and gains nothing from a scalar.

    Returns
    -------
    Callable
        A checked positional tensor function.

    Raises
    ------
    TensorCompileError
        The region cannot be lowered to dense tensor operations.
    """
    inputs = tuple(_Expr("parameter", _shape(p.type)) for p in ps)
    lower = _Lower(module, densities=not region)
    result = lower.computation(body, dict(zip(ps, inputs, strict=True)), frozenset())
    if region and not result.shape:
        raise TensorCompileError("expected a tensor result")
    real_input = next(
        (
            i
            for i, p in enumerate(ps)
            if (split := tensor_shape(p.type)) and split[0] == REAL
        ),
        None,
    )
    if real_input is None:
        raise TensorCompileError("expected at least one real tensor")
    kernel = _emit(
        inputs,
        result,
        reference=reference,
        real_input=real_input,
        strict=lower.unread(result),
    )
    return _guarded(tuple(p.type for p in ps), inputs, kernel)


def _guarded(
    types: tuple[TypeExpr, ...],
    inputs: tuple[_Expr, ...],
    kernel: Callable[..., torch.Tensor],
) -> Callable[..., torch.Tensor]:
    """Validate dense inputs before dispatching a prepared tensor graph.

    Parameters
    ----------
    types, inputs
        Element types and specialized operands in graph order.
    kernel
        A callable accepting the validated tensors.

    Returns
    -------
    Callable
        The same operation with a checked argument boundary.

    Raises
    ------
    TensorCompileError
        A tensor type is unsupported or no floating tensor is present.
    """
    reals = []
    specs = []
    for i, t in enumerate(types):
        split = tensor_shape(t)
        if split is None:
            raise TensorCompileError("expected tensor parameters")
        element, _ = split
        if element == REAL:
            reals.append(i)
            dtype = None
        elif element == INT:
            dtype = torch.int64
        elif element == BOOL:
            dtype = torch.bool
        else:
            raise TensorCompileError("unsupported tensor element type")
        specs.append((inputs[i].shape, dtype))
    if not reals:
        raise TensorCompileError("expected at least one real tensor")
    first = reals[0]
    # A successful native guard checks the full tensor signature, including
    # extents, strides, device, dispatch keys, dtype and gradient mode. A miss
    # still gets the ordinary checks and diagnostics. Never cache tensor data.
    guard_type = getattr(
        getattr(getattr(torch._C, "_dynamo", None), "guards", None),
        "TensorGuards",
        None,
    )
    matches = None

    def checked(*args: torch.Tensor) -> torch.Tensor:
        """Validate the tensor signature before running the graph.

        Parameters
        ----------
        *args
            Tensors in parameter order.

        Returns
        -------
        torch.Tensor
            The computed value.

        Raises
        ------
        TypeError
            Arity or floating kind is invalid.
        ValueError
            Tensor extents or element kinds disagree.
        """
        nonlocal matches
        if len(args) != len(specs):
            raise TypeError("wrong number of tensor arguments")
        check = matches
        if check is not None and check(*args):
            return kernel(*args)
        if not isinstance(args[first], torch.Tensor):
            raise TypeError("expected tensor arguments")
        device = args[first].device
        real = args[first].dtype
        if not real.is_floating_point:
            raise TypeError("expected floating point parameters")
        for arg, (shape, kind) in zip(args, specs):
            if (
                not isinstance(arg, torch.Tensor)
                or arg.layout != torch.strided
                or arg.is_nested
            ):
                raise TypeError("expected dense tensor arguments")
            if arg.device != device:
                raise ValueError("expected all tensors on the same device")
            if arg.shape != shape or arg.dtype != (kind or real):
                raise ValueError(f"expected {kind or real} tensor of shape {shape}")
        if (
            guard_type is not None
            and device.type in ("cpu", "cuda")
            and all(type(arg) is torch.Tensor for arg in args)
            and len(set(map(id, args))) == len(args)
        ):
            try:
                matches = guard_type(
                    *args, dynamic_dims_sizes=None, dynamic_dims_strides=None
                ).check
            except TypeError, RuntimeError:
                # Some PyTorch builds omit or change the optional native guard.
                matches = None
        return kernel(*args)

    return checked


@lru_cache(maxsize=256)
def _region(
    owner: InstanceReference[QiecModule], body: Computation, fused: bool = False
) -> tuple[tuple[Local, ...], Callable[..., torch.Tensor]] | None:
    """Plan a checked subtree once, including negative decisions.

    Parameters
    ----------
    owner
        Weak reference to the module defining the named computations,
        compared by the module object.
        Caching a region must not keep all declarations and the module's
        validation and evaluation tables alive.
    body
        Specialized subtree, including every extent and effect row.
    fused
        Whether this run permits reassociation in floating point.

    Returns
    -------
    tuple or None
        Ordered free locals and code. No runtime environment is retained.
    """
    module = owner()
    if module is None:
        return None
    # A single contraction already takes the native dense path. Keep
    # its domain and layout checks without preparing another graph.
    if (
        isinstance(body, Return)
        and isinstance(body.value, Comprehension)
        and _operands(body.value) is not None
    ):
        return None
    try:
        parameters = free_locals(body)
        if not parameters:
            return None
        return parameters, _prepare(
            module, parameters, body, reference=not fused, region=True
        )
    except ValueError, TypeError, KeyError, OverflowError, RecursionError:
        return None


# Retrying a failed graph to produce the machine's diagnostic would call
# a saved-tensor pack hook twice. A successful fusion could also change
# which intermediates it sees. Decline if hook state cannot be observed.
_SAVED_TENSOR_HOOKS = getattr(
    getattr(torch._C, "_autograd", None), "_top_saved_tensors_default_hooks", None
)


def _eligible(numbers: NumberDomain) -> bool:
    """Check arithmetic and observer state before running native operations.

    Parameters
    ----------
    numbers
        The current run's number domain.

    Returns
    -------
    bool
        Whether region execution preserves the active PyTorch protocols.
    """
    return numbers.torch_device.type == "cpu" and _unobserved_cpu(
        numbers.real == "float32"
    )


def _unobserved_cpu(single_precision: bool) -> bool:
    """Check the arithmetic and observer protocols shared by CPU rewrites.

    Parameters
    ----------
    single_precision
        Whether the product is subject to the float32 matmul setting.

    Returns
    -------
    bool
        Whether the current context permits native CPU arithmetic.
    """
    return not (
        _SAVED_TENSOR_HOOKS is None
        or _SAVED_TENSOR_HOOKS(False) is not None
        or torch.is_autocast_enabled("cpu")
        or (single_precision and torch.get_float32_matmul_precision() != "highest")
        or torch._C._are_functorch_transforms_active()
        or torch.autograd.forward_ad._current_level >= 0
        or torch.overrides._is_torch_function_mode_enabled()
        or is_in_torch_dispatch_mode()
        or torch.jit.is_tracing()
        or torch.compiler.is_compiling()
    )


def try_region(
    module: QiecModule,
    body: Computation,
    env: Mapping[Local, object],
    numbers: NumberDomain,
) -> torch.Tensor | None:
    """Run a compiled pure region or leave the machine at its original step.

    Parameters
    ----------
    module
        Validated declarations.
    body
        Current computation.
    env
        Current lexical scope, possibly including unrelated handlers.
    numbers
        Number domain of the current run.

    Returns
    -------
    torch.Tensor or None
        Tensor on success. A refusal leaves diagnostics to the evaluator.
    """
    if not _eligible(numbers):
        return None
    plan = _region(InstanceReference(module), body, numbers.fused)
    if plan is None:
        return None
    ps, kernel = plan
    args = tuple(env.get(p) for p in ps)
    for x in args:
        if (
            not isinstance(x, torch.Tensor)
            or type(x) not in (torch.Tensor, torch.nn.Parameter)
            or x.device != numbers.torch_device
            or (x.is_floating_point() and x.dtype != numbers.real_dtype)
        ):
            return None
    try:
        return kernel(*args)
    except ValueError, ArithmeticError, TypeError, RuntimeError, IndexError:
        # Ordinary evaluation locates the first failing term, with the
        # correct call stack. No effect or trace has yet been executed.
        return None
