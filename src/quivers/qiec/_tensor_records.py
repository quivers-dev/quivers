"""Prepare pure, closed products with a bounded number of host decisions.

Only Boolean tests of host metadata may choose a branch. Tensor inputs
remain graph operands. Compile both branches and preserve strict evaluation
within the selected path, including pre-branch work that the result drops.

Int and Bool metadata travel as Python integers and booleans. Int values
have the machine's signed 64-bit range and wrapping arithmetic. A scalar
CPU tensor of the declared kind is also accepted at the boundary, so a
record from the evaluator can initialize a compiled computation. Real
fields retain the floating operand's dtype and device.
"""

from __future__ import annotations

import operator
from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import torch

from quivers.qiec._tensor_compile import _guarded
from quivers.qiec._tensor_contraction import _operands
from quivers.qiec._tensor_lower import (
    _extent,
    _gather,
    _lift,
    _literal,
    _Lower,
    _parameter,
    _shape,
)
from quivers.qiec._tensor_plan import TensorCompileError, TensorPlan, _Expr, build_plan
from quivers.qiec._tensor_torch import emit
from quivers.qiec.canonical import tensor_shape
from quivers.qiec.elimination import free_locals
from quivers.qiec.evaluator import RuntimeRecord
from quivers.qiec.module import QiecModule
from quivers.qiec.primitives import primitive
from quivers.qiec.terms import (
    Bind,
    CallAddress,
    Comprehension,
    Computation,
    Gather,
    If,
    LiteralValue,
    Local,
    PrimitiveApplication,
    Projection,
    RecordConcat,
    RecordValue,
    TensorValue,
    Traverse,
    TupleValue,
    Value,
)
from quivers.qiec.types import BOOL, INT, REAL, RecordType, TypeExpr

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
    "sub_int": lambda a, b: _add_int(a, -b),
    "select_int": _choose,
}


def _host(x: _Expr) -> bool:
    """Test that no tensor data influences a host decision.

    Parameters
    ----------
    x
        Expression to classify.

    Returns
    -------
    bool
        True for scalar literals, input metadata and their pure combinations.
    """
    return x.op in ("metadata", "literal") or (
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
    module, like, path
        Definitions, a floating operand for allocations and branch choices.
    """

    def __init__(self, module: QiecModule, like: _Expr, path: tuple[bool, ...]) -> None:
        super().__init__(module)
        self.like = like
        self.path = iter(path)
        self.strict: list[_Expr] = []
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
        if (
            self.values_only
            and not self.nested
            and isinstance(c, Bind)
            and not isinstance(c.first, CallAddress)
            and c.binder not in free_locals(c.then)
        ):
            # A discharged clause may discard a reply. Evaluate it anyway.
            self.computation(c.first, env, active)
            return self.computation(c.then, env, active)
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
        if result.op == "record" and isinstance(v, (RecordValue, TupleValue)):
            self.strict.extend(result.args)
        elif not self.nested and result.op not in ("record", "singleton", "range"):
            self.strict.append(result)
        return result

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
        if self.values_only and isinstance(v, TupleValue):
            items = tuple(self.value(x, env) for x in v.items)
            return _Expr(
                "record", (), items, labels=tuple(f"item{i}" for i in range(len(items)))
            )
        if self.values_only and isinstance(v, Projection):
            product = self.value(v.value, env)
            if product.op != "record" or not 0 <= v.position < len(product.args):
                raise TensorCompileError("unresolved product projection")
            return product.args[v.position]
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
                if isinstance(body, LiteralValue) and type(body.value) in (int, bool):
                    return _Expr(
                        "fill_metadata",
                        _shape(v.result_type),
                        (self.value(body, local),),
                    )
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


@dataclass(frozen=True)
class Decision:
    """Choose one continuation after evaluating a metadata condition.

    Parameters
    ----------
    test, yes, no
        Plans over the same ordered input leaves.
    """

    test: TensorPlan
    yes: TensorPlan | Decision
    no: TensorPlan | Decision


def flatten_inputs(
    ps: tuple[Local, ...], *, scalar_reals: bool = False
) -> tuple[
    dict[Local, _Expr], tuple[_Expr, ...], tuple[TypeExpr, ...], tuple[type, ...]
]:
    """Form a common parameter tree and its ordered leaves.

    Parameters
    ----------
    ps, scalar_reals
        Specialized parameters and whether Real scalars can occupy input slots.

    Returns
    -------
    tuple
        Environment, inputs, tensor types and host metadata types.
    """
    tensors: list[_Expr] = []
    types: list[TypeExpr] = []
    metadata: list[_Expr] = []
    kinds: list[type] = []

    def flatten(t: TypeExpr) -> _Expr:
        """Assign tensor and metadata placeholders in canonical field order.

        Parameters
        ----------
        t
            A closed argument type.

        Returns
        -------
        _Expr
            Its symbolic value with one placeholder per leaf.
        """
        if isinstance(t, RecordType) and t.row.tail is None:
            return _Expr(
                "record",
                (),
                tuple(flatten(f.type) for f in t.row.fields),
                labels=tuple(f.label for f in t.row.fields),
            )
        if t == INT or t == BOOL:
            metadata.append(
                _Expr("metadata", (), kind="integer" if t == INT else "truth")
            )
            kinds.append(int if t == INT else bool)
            return metadata[-1]
        tensors.append(
            _Expr("parameter", ()) if scalar_reals and t == REAL else _parameter(t)
        )
        types.append(t)
        return tensors[-1]

    env = {p: flatten(p.type) for p in ps}
    return env, tuple(tensors + metadata), tuple(types), tuple(kinds)


def lower_product(
    module: QiecModule,
    body: Computation,
    env: dict[Local, _Expr],
    inputs: tuple[_Expr, ...],
    like: _Expr,
    *,
    values_only: bool = False,
    path: tuple[bool, ...] = (),
) -> TensorPlan | Decision:
    """Specialize a tree of pure computations before choosing a backend.

    Parameters
    ----------
    module, body, env, inputs, like
        Specialized region, argument identities and real allocation exemplar.
    values_only, path
        Permit erasure of unused discharge addresses and record decisions.

    Returns
    -------
    TensorPlan or Decision
        Verified leaves and any bounded host control.

    Raises
    ------
    TensorCompileError
        More decisions are needed than the compiler supports.
    """
    lower = _Product(module, like, path)
    lower.values_only = values_only
    try:
        result = lower.computation(body, env, frozenset())
    except _Split as split:
        if len(path) >= 2:
            raise TensorCompileError("too many host decisions") from None
        yes, no = (
            lower_product(
                module,
                body,
                env,
                inputs,
                like,
                values_only=values_only,
                path=(*path, choice),
            )
            for choice in (True, False)
        )
        return Decision(build_plan(inputs, split.args[0]), yes, no)
    return build_plan(inputs, result, strict=tuple(lower.strict))


def prepare_record(
    module: QiecModule, ps: tuple[Local, ...], body: Computation
) -> Callable[..., RuntimeRecord]:
    """Compile a pure tensor program that returns a closed record.

    Parameters
    ----------
    module, ps, body
        Checked module, specialized arguments and computation body.

    Returns
    -------
    Callable
        A prepared routine accepting canonical records and tensor arguments.

    Raises
    ------
    TensorCompileError
        Control flow or types fall outside the supported fragment.
    """
    env, inputs, types, kinds = flatten_inputs(ps)
    tensors = inputs[: len(types)]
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

    def build(tree: TensorPlan | Decision) -> Callable[..., RuntimeRecord]:
        """Compile each leaf once and select a branch at invocation.

        Parameters
        ----------
        tree
            Numerical plans and metadata decisions.

        Returns
        -------
        Callable
            A positional record kernel.

        Raises
        ------
        TensorCompileError
            A leaf lacks a record result.
        """
        if isinstance(tree, Decision):
            condition = emit(tree.test, reference=False, real_input=inputs.index(like))
            yes, no = build(tree.yes), build(tree.no)

            def branch(*args: object) -> RuntimeRecord:
                """Evaluate only the chosen continuation.

                Parameters
                ----------
                *args
                    Flat tensor arguments followed by host metadata.

                Returns
                -------
                RuntimeRecord
                    The selected continuation evaluated on the original arguments.
                """
                return (yes if condition(*args) else no)(*args)

            return branch
        if tree.nodes[tree.result].op != "record":
            raise TensorCompileError("expected a record result")
        return cast(
            Callable[..., RuntimeRecord],
            emit(tree, reference=False, real_input=inputs.index(like)),
        )

    invoke = build(lower_product(module, body, env, inputs, like))
    validate = _guarded(
        tuple(types), tuple(x.shape for x in tensors), lambda *args: args[0]
    )
    plan = tuple(env.values())

    def checked(*args: object) -> RuntimeRecord:
        """Check all arguments before dispatch.

        Parameters
        ----------
        *args
            Positional arguments in declaration order.

        Returns
        -------
        RuntimeRecord
            The computed fields after validating tensor and metadata inputs.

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
        data = []
        scalars = []

        def unpack(x: _Expr, value: object) -> None:
            """Collect leaves in the order established by flatten.

            Parameters
            ----------
            x, value
                Argument schema and the corresponding runtime value.

            Raises
            ------
            TypeError
                Record labels or metadata kinds disagree with the declaration.
            ValueError
                A host integer cannot be represented by the machine.
            """
            if x.op == "record":
                if not isinstance(value, RuntimeRecord) or value.labels != x.labels:
                    raise TypeError("expected the declared record fields")
                for child, item in zip(x.args, value.values, strict=True):
                    unpack(child, item)
            elif x.op == "metadata":
                # A record returned by Program.run represents its metadata
                # with scalar CPU tensors. Do not synchronize accelerators.
                if (
                    type(value) is torch.Tensor
                    and value.ndim == 0
                    and value.device.type == "cpu"
                    and value.dtype in (torch.int64, torch.bool)
                ):
                    value = value.item()
                if type(value) is not kinds[len(scalars)]:
                    raise TypeError("expected host metadata of the declared kind")
                if type(value) is int and not _INT64.min <= value <= _INT64.max:
                    raise ValueError("expected signed 64-bit integer metadata")
                scalars.append(value)
            else:
                data.append(value)

        for x, value in zip(plan, args, strict=True):
            unpack(x, value)
        validate(*data)
        return invoke(*data, *scalars)

    return checked
