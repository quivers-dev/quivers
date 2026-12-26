"""Prepare pure, closed products with a bounded number of host decisions.

Host decisions may inspect scalar metadata and counts over Boolean or
integer CPU metadata. Real tensor inputs remain graph operands. Compile both
branches and preserve strict evaluation within the selected path, including
pre-branch work that the result drops.

Int and Bool metadata travel as Python integers and booleans. Int values
have the machine's signed 64-bit range and wrapping arithmetic. A scalar
CPU tensor of the declared kind is also accepted at the boundary, so a
record from the evaluator can initialize a compiled computation. Real
fields retain the floating operand's dtype and device.
"""

from __future__ import annotations
from collections.abc import Callable, Mapping
import operator
from typing import cast

import torch
from torch import fx

from quivers.qiec._tensor_compile import (
    TensorCompileError,
    _Expr,
    _Lower,
    _emit,
    _extent,
    _gather,
    _guarded,
    _lift,
    _literal,
    _shape,
)
from quivers.qiec._tensor_contraction import _operands
from quivers.qiec.evaluator import RuntimeRecord
from quivers.qiec.module import QiecModule
from quivers.qiec.primitives import primitive
from quivers.qiec.terms import (
    Computation,
    Comprehension,
    Gather,
    If,
    LiteralValue,
    Local,
    PrimitiveApplication,
    RecordConcat,
    RecordValue,
    Reduction,
    TensorValue,
    Traverse,
    TupleValue,
    Value,
)
from quivers.qiec.types import BOOL, INT, REAL, RecordType, TypeExpr
from quivers.qiec.canonical import tensor_shape

_INT64 = torch.iinfo(torch.int64)


def _add_int(left: int, right: int) -> int:
    """Add two host integers in the machine's signed 64-bit domain.

    Parameters
    ----------
    left, right
        Two in-range Int operands.

    Returns
    -------
    int
        Their sum with the same wraparound as torch.add on int64 tensors.
    """
    total = left + right
    if total > _INT64.max:
        return total - (1 << 64)
    if total < _INT64.min:
        return total + (1 << 64)
    return total


def _choose(test: bool, yes: int, no: int) -> int:
    """Select a host integer.

    Parameters
    ----------
    test, yes, no
        Host flag and the two integer alternatives.

    Returns
    -------
    int
        The selected value.
    """
    return yes if test else no


_HOST = {
    "eq_int": operator.eq,
    "ne_int": operator.ne,
    "lt_int": operator.lt,
    "le_int": operator.le,
    "ge_int": operator.ge,
    "gt_int": operator.gt,
    "and": operator.and_,
    "or": operator.or_,
    "not": operator.not_,
    "add_int": _add_int,
    "select_int": _choose,
}


def _write(
    x: torch.Tensor, slot: int, value: torch.Tensor | int | bool, axis: int
) -> torch.Tensor:
    """Copy the selected source slice into a new tensor.

    Parameters
    ----------
    x, slot, value, axis
        Original tensor, index, replacement and indexed axis.

    Returns
    -------
    torch.Tensor
        An independent tensor, unchanged for an index outside the axis.
    """
    result = x.clone()
    if 0 <= slot < x.shape[axis]:
        if axis == 0:
            result[slot] = value
        else:
            result[:, slot : slot + 1, :] = value
    elif axis == 1 and isinstance(value, torch.Tensor):
        # The original select evaluates both branches. An empty copy keeps
        # its zero derivative for an unselected row, even if only the row
        # requires gradients. Multiplying by zero could alter the result.
        result[:, :0, :] = value[:, :0, :]
    return result


def emit_structure(
    graph: fx.Graph, x: _Expr, args: tuple[fx.Node | float | int, ...]
) -> fx.Node:
    """Emit a product, host operation or immutable slice replacement.

    Parameters
    ----------
    graph, x, args
        Destination, checked expression and its emitted operands.

    Returns
    -------
    fx.Node
        The value in the generated function.

    Raises
    ------
    TensorCompileError
        An operation is outside the supported product fragment.
    """
    if x.op == "record":
        return graph.call_function(
            RuntimeRecord, (), {"labels": x.labels, "values": args}
        )
    if x.op == "structure:count":
        total = graph.call_method("sum", args)
        return graph.call_method("item", (total,))
    if x.op == "structure:write":
        return graph.call_function(_write, (*args, x.number))
    if x.op == "structure:fill":
        return graph.call_method("new_full", (args[0], x.shape, x.number))
    if x.op == "structure:mask":
        return graph.call_method("new_tensor", args, {"dtype": torch.bool})
    if x.op == "structure:row":
        return graph.call_method("unsqueeze", (args[0], 0))
    if x.op.startswith("host:"):
        name = x.op[5:]
        if name == "add_int" and not _host(x):
            return graph.call_function(operator.add, args)
        if name == "not" and not _host(x):
            return graph.call_function(torch.logical_not, args)
        if name == "select_int" and not _host(x):
            # A zero-dimensional tensor still requires a device read to
            # decide a host choice, even though its shape is empty.
            raise TensorCompileError("expected a host integer choice")
        return graph.call_function(_HOST[name], args)
    raise TensorCompileError("unsupported structured operation")


def _host(x: _Expr) -> bool:
    """Test that only host metadata influences a decision.

    Parameters
    ----------
    x
        Expression to classify.

    Returns
    -------
    bool
        True for scalar literals, input metadata and their pure combinations.
    """
    return x.op in ("metadata", "literal", "structure:count") or (
        x.op.startswith("host:") and not x.shape and all(_host(a) for a in x.args)
    )


def _write_expr(axes: list[_Expr], x: _Expr) -> _Expr | None:
    """Identify exact pointwise replacements over all the original axes.

    Parameters
    ----------
    axes, x
        Consecutive comprehensions and the expression at one coordinate.

    Returns
    -------
    _Expr or None
        One batched replacement on an exact match, otherwise no rewrite.
    """
    if len(axes) == 1 and x.op == "host:or":
        left, right = x.args
        if left.op != "host:and" or right.op != "host:and":
            return None
        eq, value = left.args
        ne, old = right.args
        if ne.op != "host:ne_int" or ne.args != eq.args:
            return None
    elif (len(axes) == 1 and x.op == "host:select_int") or (
        len(axes) == 3 and x.op == "select_real"
    ):
        eq, value, old = x.args
    else:
        return None
    axis = 0 if len(axes) == 1 else 1
    if eq.op != "host:eq_int" or eq.args[0] is not axes[axis] or not _host(eq.args[1]):
        return None
    for i in reversed(axes):
        if old.op != "gather" or old.args[1] is not i:
            return None
        old = old.args[0]
    if old.shape != tuple(a.number for a in axes) or any(old.uses(i) for i in axes):
        return None
    if axis == 0:
        if not _host(value):
            return None
    else:
        for i in reversed(axes):
            if value.op != "gather":
                return None
            arg, index = value.args
            if i is axes[1]:
                if index.op != "literal" or index.number != 0:
                    return None
            elif index is not i:
                return None
            value = arg
        if value.shape != (old.shape[0], 1, old.shape[2]) or any(
            value.uses(i) for i in axes
        ):
            return None
    return _Expr("structure:write", old.shape, (old, eq.args[1], value), axis)


class _Split(Exception):
    """A host decision for which both continuations need lowering."""


class _Product(_Lower):
    """Specialize closed records and one path through pure host control.

    Parameters
    ----------
    module, like, path, discrete
        Definitions, a floating operand for allocations, branch choices and discrete inputs.
    """

    def __init__(
        self,
        module: QiecModule,
        like: _Expr,
        path: tuple[bool, ...],
        discrete: frozenset[_Expr],
    ) -> None:
        super().__init__(module)
        self.like = like
        self.discrete = discrete
        self.cpu_only = False
        self.path = iter(path)
        self.strict: list[_Expr] = []
        self.tested: set[_Expr] = set()
        self.nested = 0

    def computation(
        self, c: Computation, env: dict[Local, _Expr], active: frozenset
    ) -> _Expr:
        """Resolve decisions without inspecting tensor values.

        Parameters
        ----------
        c, env, active
            Term, lexical operands and declarations on the current call stack.

        Returns
        -------
        _Expr
            The result along the given path.

        Raises
        ------
        _Split, TensorCompileError
            A branch still needs a decision or depends on tensor data.
        """
        if isinstance(c, If):
            test = self.value(c.condition, env)
            if not _host(test):
                raise TensorCompileError("expected a host decision")
            if test.op == "literal":
                choice = bool(test.number)
            else:
                choice = next(self.path, None)
                if choice is None:
                    raise _Split(test)
                # Dispatch evaluated the whole predicate on the current call.
                # Its bindings need no second evaluation for strictness. Keep
                # tracking ordinary uses, e.g. the count returned as a field.
                pending = [test]
                while pending:
                    item = pending.pop()
                    if item not in self.tested:
                        self.tested.add(item)
                        pending.extend(item.args)
            return self.computation(c.then if choice else c.otherwise, env, active)
        if isinstance(c, Traverse):
            self.nested += 1
            try:
                result = super().computation(c, env, active)
            finally:
                self.nested -= 1
            if not self.nested:
                self.strict.append(result)
            return result
        return super().computation(c, env, active)

    def value(self, v: Value, env: dict[Local, _Expr]) -> _Expr:
        """Preserve strict arguments across product projections.

        Parameters
        ----------
        v, env
            Value term and lexical operands.

        Returns
        -------
        _Expr
            One operand with the evaluation order of strict arguments recorded.
        """
        self.nested += 1
        try:
            result = self._value(v, env)
        finally:
            self.nested -= 1
        # Retain strict arguments even if the selected branch ignores them.
        # Projecting a computed product must not hide an invalid gather.
        if isinstance(v, (RecordValue, TupleValue)) and result.op in (
            "record",
            "tuple",
        ):
            pending = list(reversed(result.args))
            while pending:
                item = pending.pop()
                if item.op in ("tuple", "record"):
                    pending.extend(reversed(item.args))
                else:
                    self.strict.append(item)
        elif not self.nested and result.op not in (
            "record",
            "tuple",
            "singleton",
            "range",
        ):
            self.strict.append(result)
        return result

    def remaining_strict(self) -> tuple[_Expr, ...]:
        """Keep strict operations not discharged by dispatch or fusion.

        Returns
        -------
        tuple of _Expr
            Operands in source order. A fused gain performs the original
            normalization. Its input remains strict at the original binding
            so that a failed gather is reported before later operations.
        """
        fused = {
            (x.args[0], x.number)
            for x in self.strict
            if x.op == "rms" and len(x.args) == 2
        }
        return tuple(
            x.args[0]
            if x.op == "rms" and len(x.args) == 1 and (x.args[0], x.number) in fused
            else x
            for x in self.strict
            if x not in self.tested
        )

    def _discrete_mask(self, x: _Expr) -> bool:
        """Accept only lifted predicates over discrete inputs and host scalars.

        Parameters
        ----------
        x
            The expression used as a predicate.

        Returns
        -------
        bool
            Whether every leaf is discrete and every operation preserves a
            discrete predicate.
        """
        if not x.shape:
            return _host(x)
        if x in self.discrete:
            return True
        return (
            x.op.startswith("host:")
            and x.op != "host:select_int"
            and all(self._discrete_mask(item) for item in x.args)
        )

    def _value(self, v: Value, env: dict[Local, _Expr]) -> _Expr:
        """Lower records and scalar operations in the current scope.

        Parameters
        ----------
        v, env
            Value term and lexical operands.

        Returns
        -------
        _Expr
            The lowered expression before retaining strict operands.

        Raises
        ------
        TensorCompileError
            The value cannot be represented by the product compiler.
        """
        if isinstance(v, LiteralValue) and type(v.value) is int:
            if not _INT64.min <= v.value <= _INT64.max:
                raise TensorCompileError("expected a signed 64-bit integer literal")
        if isinstance(v, TupleValue):
            return _Expr("tuple", (), tuple(self.value(item, env) for item in v.items))
        if isinstance(v, RecordValue):
            items = tuple(self.value(f.value, env) for f in v.fields)
            items = tuple(
                _Expr("structure:fill", (), (self.like,), item.number)
                if item.op == "literal" and isinstance(item.number, float)
                else item
                for item in items
            )
            return _Expr("record", (), items, labels=tuple(f.label for f in v.fields))
        if isinstance(v, RecordConcat):
            left, right = self.value(v.left, env), self.value(v.right, env)
            if left.op != right.op or left.op != "record":
                raise TensorCompileError("unresolved product")
            fields = sorted(
                zip(left.labels + right.labels, left.args + right.args, strict=True),
                key=lambda p: p[0],
            )
            return _Expr(
                "record",
                (),
                tuple(y for _, y in fields),
                labels=tuple(k for k, _ in fields),
            )
        if isinstance(v, TensorValue) and len(v.items) == 1:
            child = self.value(v.items[0], env)
            if _host(child):
                return _Expr("singleton", (1,), (child,))
        if isinstance(v, Gather):
            src = self.value(v.value, env)
            if src.op == "singleton":
                index = self.value(v.index, env)
                if index.op == "axis" and index.number == 1:
                    return src.args[0]
            return _gather(src, self.value(v.index, env))
        if (
            isinstance(v, Reduction)
            and v.operator == "sum"
            and v.result_type == INT
            and isinstance(v.value, Comprehension)
            and isinstance(v.value.body, PrimitiveApplication)
            and v.value.body.name == "select_int"
        ):
            # Count true positions without constructing the integer indicator.
            # Only direct Boolean and Int vectors may enter the host predicate.
            axis = _Expr("axis", (), number=_extent(v.value.extent))
            indicator = self.value(v.value.body, {**env, v.value.binder: axis})
            if indicator.op != "host:select_int":
                raise TensorCompileError("expected a varying integer indicator")
            mask, yes, no = indicator.args
            if (yes.op, yes.number, no.op, no.number) == ("literal", 1, "literal", 0):
                vector = _lift(axis, mask)
                if self._discrete_mask(vector):
                    self.cpu_only = True
                    return _Expr("structure:count", (), (vector,))
            raise TensorCompileError("expected an indicator over discrete metadata")
        if isinstance(v, PrimitiveApplication) and v.name in _HOST:
            if v.primitive != primitive(v.name).id:
                raise TensorCompileError("nonstandard primitive")
            args = tuple(self.value(t, env) for t in v.arguments)
            if any(x.shape for x in args):
                raise TensorCompileError("expected scalar operands")
            if all(x.op == "literal" for x in args):
                return _literal(_HOST[v.name](*(x.number for x in args)))
            return _Expr("host:" + v.name, (), args)
        if isinstance(v, Comprehension):
            if _operands(v) is None:
                axes = []
                local = env.copy()
                body: Value = v
                while isinstance(body, Comprehension):
                    axis = _Expr("axis", (), number=_extent(body.extent))
                    local[body.binder] = axis
                    axes.append(axis)
                    body = body.body
                if isinstance(
                    body, PrimitiveApplication
                ) and body.name in _HOST.keys() | {"select_real"}:
                    x = self.value(body, local)
                    write = _write_expr(axes, x)
                    if write is not None:
                        return write
                    if len(axes) == 2 and axes[0].number == 1 and not x.uses(axes[0]):
                        row = _lift(axes[1], x)
                        return _Expr("structure:row", (1, *row.shape), (row,))
                if isinstance(body, LiteralValue) and isinstance(body.value, float):
                    return _Expr(
                        "structure:fill",
                        _shape(v.result_type),
                        (self.like,),
                        body.value,
                    )
        result = super().value(v, env)
        if result.op == "select_real" and _host(result.args[0]):
            # A select evaluates both operands and keeps the derivative of
            # each. Giving torch.where a scalar tensor preserves zero adjoints
            # for the unselected operand, even for a Python Boolean argument.
            test, yes, no = result.args
            mask = _Expr("structure:mask", (), (self.like, test))
            return _Expr("select_real", result.shape, (mask, yes, no))
        return result


def _erase_record(x: _Expr) -> _Expr:
    """Apply the first-order record convention to symbolic arguments.

    Parameters
    ----------
    x
        The symbolic argument in canonical field order.

    Returns
    -------
    _Expr
        The nested product with singleton records projected to their field.

    Raises
    ------
    TensorCompileError
        If an empty record has no product representation.
    """
    if x.op != "record":
        return x
    if not x.args:
        raise TensorCompileError("expected a nonempty record")
    items = tuple(_erase_record(item) for item in x.args)
    return items[0] if len(items) == 1 else _Expr("tuple", (), items)


def _restore_record(x: _Expr, result: TypeExpr, like: _Expr) -> _Expr:
    """Recover canonical result labels after closure specialization.

    Parameters
    ----------
    x
        The specialized product or leaf.
    result
        The checked type before erasure.
    like
        The tensor used to materialize real constants.

    Returns
    -------
    _Expr
        The result tree with the labels of the checked record.

    Raises
    ------
    TensorCompileError
        If the product does not have the required number of fields.
    """
    if not isinstance(result, RecordType):
        if x.op == "literal" and isinstance(x.number, float):
            return _Expr("structure:fill", (), (like,), x.number)
        return x
    fields = result.row.fields
    if len(fields) == 1:
        values = (x,)
    elif x.op == "tuple" and len(fields) == len(x.args):
        values = x.args
    else:
        raise TensorCompileError("expected a specialized product")
    return _Expr(
        "record",
        (),
        tuple(
            _restore_record(value, field.type, like)
            for value, field in zip(values, fields, strict=True)
        ),
        labels=tuple(field.label for field in fields),
    )


def prepare_record(
    module: QiecModule,
    ps: tuple[Local, ...],
    body: Computation,
    location: str,
    *,
    erased: tuple[tuple[Local, ...], TypeExpr] | None = None,
) -> Callable[..., RuntimeRecord | torch.Tensor]:
    """Compile a tensor program with closed record arguments or results.

    Parameters
    ----------
    module, ps, body
        Checked module, specialized arguments and computation body.
    location
        Source location of the entry for argument diagnostics.
    erased
        First-order parameters and the original result type when specialization
        has erased record labels and collapsed singleton products.

    Returns
    -------
    Callable
        A prepared routine accepting canonical records and tensor arguments.

    Raises
    ------
    TensorCompileError
        Control flow or types fall outside the supported fragment.
    """
    tensors: list[_Expr] = []
    types: list[TypeExpr] = []
    metadata: list[_Expr] = []
    # Each call starts with the original arguments and appends a record's
    # immediate fields as a contiguous group. Compute their offsets once,
    # including when a record mixes tensors with host metadata.
    records: list[tuple[int, str, tuple[str, ...], frozenset[str]]] = []
    slots: list[int] = []
    kinds: list[tuple[int, type]] = []
    size = len(ps)

    def flatten(t: TypeExpr, path: str, index: int) -> _Expr:
        """Assign tensor and metadata placeholders in canonical field order.

        Parameters
        ----------
        t
            A closed argument type.
        path
            Qualified field name.
        index
            Offset of this value in the expanded argument list.

        Returns
        -------
        _Expr
            Its symbolic value with one placeholder per leaf.

        Raises
        ------
        TensorCompileError
            If a leaf has no supported tensor shape.
        """
        nonlocal size
        if isinstance(t, RecordType) and t.row.tail is None:
            labels = tuple(f.label for f in t.row.fields)
            records.append((index, path, labels, frozenset(labels)))
            start = size
            size += len(labels)
            return _Expr(
                "record",
                (),
                tuple(
                    flatten(f.type, f"{path}.{f.label}", start + i)
                    for i, f in enumerate(t.row.fields)
                ),
                labels=labels,
            )
        if t == INT or t == BOOL:
            metadata.append(_Expr("metadata", ()))
            kinds.append((index, int if t == INT else bool))
            return metadata[-1]
        try:
            shape = _shape(t)
        except TensorCompileError as exc:
            raise TensorCompileError(f"{path}: {exc}") from exc
        slots.append(index)
        tensors.append(_Expr("parameter", shape))
        types.append(t)
        return tensors[-1]

    env = {p: flatten(p.type, p.name, i) for i, p in enumerate(ps)}
    like = next(
        (
            x
            for x, t in zip(tensors, types, strict=True)
            if (shape := tensor_shape(t)) and shape[0] == REAL
        ),
        None,
    )
    if like is None:
        raise TensorCompileError("expected a real tensor")
    inputs = tuple(tensors + metadata)
    plan = tuple(env.values())
    if erased is not None:
        env = {
            arg: _erase_record(value)
            for arg, value in zip(erased[0], plan, strict=True)
        }

    discrete = frozenset(
        x
        for x, t in zip(tensors, types, strict=True)
        if (shape := tensor_shape(t)) and shape[0] in (INT, BOOL)
    )
    cpu_only = False

    def build(path: tuple[bool, ...]) -> Callable[..., RuntimeRecord | torch.Tensor]:
        """Compile all leaves below this prefix of host decisions.

        Parameters
        ----------
        path
            Static decision prefix.

        Returns
        -------
        Callable
            The generated branch or a dispatch between two continuations.

        Raises
        ------
        TensorCompileError
            A path exceeds the branch limit or lacks a tensor or record result.
        """
        nonlocal cpu_only
        lower = _Product(module, like, path, discrete)
        try:
            result = lower.computation(body, env, frozenset())
        except _Split as split:
            if len(path) >= 2:
                raise TensorCompileError("too many host decisions") from None
            condition = _emit(
                inputs, split.args[0], reference=False, real_input=inputs.index(like)
            )
            yes, no = build((*path, True)), build((*path, False))

            def branch(*args: object) -> RuntimeRecord | torch.Tensor:
                """Evaluate only the chosen continuation.

                Parameters
                ----------
                *args
                    Flat tensor arguments followed by host metadata.

                Returns
                -------
                RuntimeRecord or torch.Tensor
                    The selected continuation evaluated on the original arguments.
                """
                return (yes if condition(*args) else no)(*args)

            return branch
        finally:
            cpu_only |= lower.cpu_only
        if erased is not None:
            result = _restore_record(result, erased[1], like)
        if result.op != "record" and not result.shape:
            raise TensorCompileError("expected a record or tensor result")
        return cast(
            Callable[..., RuntimeRecord | torch.Tensor],
            _emit(
                inputs,
                result,
                reference=False,
                strict=lower.remaining_strict(),
                real_input=inputs.index(like),
            ),
        )

    invoke = build(())
    validate = _guarded(tuple(types), tuple(tensors), lambda *args: args[0])
    gather = operator.itemgetter(*slots)
    minimum, maximum = _INT64.min, _INT64.max

    def checked(*args: object) -> RuntimeRecord | torch.Tensor:
        """Check all arguments before dispatch.

        Parameters
        ----------
        *args
            Positional arguments in declaration order.

        Returns
        -------
        RuntimeRecord or torch.Tensor
            The result after validating tensor and metadata inputs.

        Raises
        ------
        TypeError
            The arity or argument kinds disagree with the declaration.
        ValueError
            An integer lies outside the signed 64-bit range, or a tensor
            has the wrong dtype, device or shape.
        """
        if len(args) != len(plan):
            raise TypeError("wrong number of arguments")
        values = list(args)
        for index, path, labels, keys in records:
            record = values[index]
            if isinstance(record, RuntimeRecord) and record.labels == labels:
                if len(record.values) != len(labels):
                    raise ValueError(f"{location}: {path} has misaligned fields")
                values.extend(record.values)
            elif isinstance(record, Mapping):
                if record.keys() != keys:
                    missing = [k for k in labels if k not in record]
                    extra = [k for k in record if k not in keys]
                    raise TypeError(
                        f"{location}: {path} has missing fields {missing!r} and extra fields {extra!r}"
                    )
                values.extend(record[k] for k in labels)
            else:
                raise TypeError(f"{location}: {path} expects fields {labels!r}")

        scalars = []
        for index, kind in kinds:
            value = values[index]
            # Program.run represents metadata with scalar CPU tensors.
            # Do not synchronize accelerators.
            if (
                type(value) is torch.Tensor
                and value.ndim == 0
                and value.device.type == "cpu"
                and value.dtype in (torch.int64, torch.bool)
            ):
                value = value.item()
            if type(value) is not kind:
                raise TypeError("expected host metadata of the declared kind")
            if type(value) is int and not minimum <= value <= maximum:
                raise ValueError("expected signed 64-bit integer metadata")
            scalars.append(value)

        data = gather(values) if len(slots) > 1 else (values[slots[0]],)
        prototype = validate(*data)
        if cpu_only and prototype.device.type != "cpu":
            raise TensorCompileError(
                "counting metadata for a host decision requires CPU inputs"
            )
        return invoke(*data, *scalars)

    return checked
