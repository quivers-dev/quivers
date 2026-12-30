"""Compiled loops: a pure fold or scan as generated torch code.

A [`IndexFold`][quivers.qiec.IndexFold] or
[`IndexScan`][quivers.qiec.IndexScan] reads its step as a value term over
the state and the index. The reference machine interprets that term at
every step. `compile_loop` instead translates the checked term once into
the source of a Python function of torch calls, the loop a PyTorch user
writes by hand, and executes it:

1. **Staging.** Every subterm is classified by what it reads: nothing that
   changes between steps (*invariant*), the index but not the state
   (*indexed*), or the state. Invariant subterms are computed once before
   the loop. Indexed subterms are computed for every index at once, as one
   batched expression over a leading index axis, and each step reads its
   slice; a selection ``xs[i]`` of an invariant tensor is such a slice.
   Only state-dependent work runs per step.
2. **Batching.** A [`Comprehension`][quivers.qiec.Comprehension] (the
   elaboration of ``map`` and of matrix products) is evaluated as one
   batched expression over its axis rather than once per entry: primitive
   applications are aligned on their batch axes, whole-tensor reductions
   reduce the element axes, and a sum of products over an axis is a
   contraction (``torch.matmul`` where its axes allow, ``torch.einsum``
   otherwise).
3. **Fusion.** A sum with a product operand is one call
   (``torch.addcmul``, or ``torch.add`` with a Python ``alpha``), and
   arithmetic on literals is folded.
4. **Recurrences.** A step affine in the state, ``s -> M_i s + c_i`` (with
   ``M_i`` diagonal or dense), or linear in the log semiring,
   ``s -> logsumexp_k(M_i[j, k] + s[k])``, is a composition of maps from
   an associative family. Its coefficients are batched over the index and
   composed by a blocked associative scan whose number of torch calls grows
   as the square root of the extent (`_associative_scan`), when its cost
   model is below the sequential loop's.

The generated code calls the same torch functions as the compiled
runtime's builtins and the machine's primitives, so gradients flow through
every step by autograd. Terms outside the fragment above make
`compile_loop` raise [`LoopRefused`][quivers.qiec.loops.LoopRefused] with
the construct named.
"""

from __future__ import annotations

import functools
import math
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from functools import lru_cache
from types import CodeType
from typing import Literal, cast

import torch

from quivers.continuous.literal_precision import literal_precision, run_literal_dtype
from quivers.dsl.pure_builtins import EAGER_BUILTINS, PRIMITIVE_BUILTINS
from quivers.qiec._affine_field import affine_field_locals
from quivers.qiec._models import QiecModel
from quivers.qiec._scalar_field import ScalarFieldProgram, scalar_field_program
from quivers.qiec.axes import product_components
from quivers.qiec.canonical import tensor_shape
from quivers.qiec.kernel_application import bound_kernel
from quivers.qiec.numbers import NumberDomain, decide
from quivers.qiec.primitives import IMPLEMENTATIONS
from quivers.qiec.recurrences import (
    constant_scalar_fold,
    recurrence_kind,
    run_recurrence,
    scan_pays,
)
from quivers.qiec.elimination import nodes
from quivers.qiec.serialization import dumps, loads
from quivers.qiec.tabulation import reads
from quivers.qiec.terms import (
    Comprehension,
    ConditionalValue,
    Gather,
    IndexFold,
    IndexScan,
    Lambda,
    LetValue,
    LiteralValue,
    Local,
    PrimitiveApplication,
    Projection,
    Reduction,
    Return,
    Rowwise,
    TensorKernel,
    TensorValue,
    TupleValue,
    Value,
    Var,
)
from quivers.qiec.types import BOOL, INT, REAL, IndexLiteral, TypeExpr

__all__: list[str] = []

type Loop = IndexFold | IndexScan
"""A pure loop term."""

type Level = Literal[0, 1, 2]
"""What a subterm reads: 0 nothing that changes, 1 the index, 2 the state."""

_INVARIANT: Level = 0
_INDEXED: Level = 1
_STATEFUL: Level = 2

type Literal_ = bool | int | float
"""A compile-time scalar."""

_DEFAULT_DOMAIN = NumberDomain()
"""The numbers of a compiled value called outside a run."""


@lru_cache(maxsize=None)
def _domain_at(dtype: torch.dtype) -> NumberDomain:
    """The numbers of a run at one working precision.

    Parameters
    ----------
    dtype : torch.dtype
        The precision.

    Returns
    -------
    NumberDomain
        The domain.
    """
    return NumberDomain.of(torch.empty((), dtype=dtype))


#: A generated line that builds a number, at the working precision.
_BUILDS_NUMBER = re.compile(r"\b(_domain|_real|_stack|_arange|_empty_states)\b")


def _floating(values: Sequence[object]) -> Iterator[torch.dtype]:
    """The floating dtypes of the tensors among a call's arguments.

    Parameters
    ----------
    values : Sequence[object]
        The arguments, a product of several as a tuple.

    Yields
    ------
    torch.dtype
        The dtype of each floating tensor, at any depth.
    """
    for value in values:
        if isinstance(value, torch.Tensor):
            if value.is_floating_point():
                yield value.dtype
        elif isinstance(value, tuple | list):
            yield from _floating(value)


def _precise[**P, R](run: Callable[P, R], source: str) -> Callable[P, R]:
    """A compiled function that fixes a working precision where no run has one.

    Parameters
    ----------
    run : Callable[P, R]
        The compiled function.
    source : str
        Its source.

    Returns
    -------
    Callable[P, R]
        The function itself if it builds no number. Otherwise one that,
        called outside a run, builds its numbers at the promotion of its
        arguments' floating dtypes, or at double precision if it has none.
    """
    if _BUILDS_NUMBER.search(source) is None:
        return run

    @functools.wraps(run)
    def precise(*values: P.args, **named: P.kwargs) -> R:
        """Call the function at the run's precision, or at its arguments'.

        Parameters
        ----------
        *values : P.args
            The function's arguments.
        **named : P.kwargs
            Its named arguments.

        Returns
        -------
        R
            The function's result.
        """
        if run_literal_dtype() is not None:
            return run(*values, **named)
        dtypes = list(_floating(values))
        dtype = functools.reduce(torch.promote_types, dtypes) if dtypes else None
        with literal_precision(dtype or _DEFAULT_DOMAIN.real_dtype):
            return run(*values, **named)

    return precise


def _domain() -> NumberDomain:
    """The numbers of the run under way.

    Returns
    -------
    NumberDomain
        The domain at the run's working precision
        (`quivers.continuous.literal_precision`), which a call made
        outside a run sets from its arguments (`_precise`).
    """
    dtype = run_literal_dtype()
    return _DEFAULT_DOMAIN if dtype is None else _domain_at(dtype)


#: A generated line that reads the loop's index tensor ``i``.
_READS_INDEX = re.compile(r"\bi\b")

#: A generated line that inspects a value on the host (a range check, a
#: branch, an inner Python loop), which a step read through `torch.func`
#: cannot do.
_HOST_LINE = re.compile(r"\b(_select|_check_rows|_decide|if|else|for|while)\b")

#: The binary primitives spelled as Python operators, which take Python
#: numbers and tensors alike and fold on literals.
_OPERATORS: Mapping[str, str] = {
    "add_real": "+",
    "add_int": "+",
    "sub_real": "-",
    "sub_int": "-",
    "mul_real": "*",
    "mul_int": "*",
    "div_real": "/",
    "eq_real": "==",
    "eq_int": "==",
    "ne_real": "!=",
    "ne_int": "!=",
    "lt_real": "<",
    "lt_int": "<",
    "le_real": "<=",
    "le_int": "<=",
    "gt_real": ">",
    "gt_int": ">",
    "ge_real": ">=",
    "ge_int": ">=",
}

#: Python's evaluation of each operator on two literals.
_FOLD: Mapping[str, Callable[[Literal_, Literal_], Literal_]] = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "/": lambda a, b: a / b,
    "==": lambda a, b: a == b,
    "!=": lambda a, b: a != b,
    "<": lambda a, b: a < b,
    "<=": lambda a, b: a <= b,
    ">": lambda a, b: a > b,
    ">=": lambda a, b: a >= b,
}

#: The unary builtins that are torch functions of the same name, called
#: directly rather than through the builtin table's wrapper.
_TORCH_UNARY: frozenset[str] = frozenset(
    {
        "exp",
        "expm1",
        "log",
        "log1p",
        "log2",
        "log10",
        "sqrt",
        "rsqrt",
        "square",
        "abs",
        "sign",
        "reciprocal",
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "sinh",
        "cosh",
        "tanh",
        "asinh",
        "acosh",
        "atanh",
        "floor",
        "ceil",
        "round",
        "trunc",
        "erf",
        "erfc",
        "erfinv",
        "lgamma",
        "digamma",
        "sigmoid",
    }
)

#: The rowwise operations, as calls along the last axis.
_ROWWISE: Mapping[str, str] = {
    "softmax": "torch.softmax({0}, -1)",
    "log_softmax": "torch.log_softmax({0}, -1)",
    "cumsum": "torch.cumsum({0}, -1)",
    "sort": "torch.sort({0}, -1).values",
    "normalize": "({0} / {0}.sum(-1, keepdim=True))",
}

#: The whole-element reductions, as calls along the last axis of a
#: tensor whose element axes are flattened into it.
_REDUCTIONS: Mapping[str, str] = {
    "sum": "{0}.sum(-1)",
    "prod": "{0}.prod(-1)",
    "logsumexp": "torch.logsumexp({0}, -1)",
    "mean": "{0}.mean(-1)",
    "max": "{0}.max(-1).values",
    "min": "{0}.min(-1).values",
}

#: Seconds of interpreter overhead per torch call, and per scalar
#: multiply-add of a batched kernel, in the cost model that chooses
#: between a sequential loop and an associative scan.
_CALL_SECONDS = 4e-6
_FLOP_SECONDS = 1e-9


class LoopRefused(Exception):
    """A loop whose step the compiled loop has no form for.

    Parameters
    ----------
    reason : str
        The construct, as the refusal states it.
    """

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class _Code:
    """A compiled subterm: the Python expression holding its value.

    Parameters
    ----------
    text : str
        The expression, a name or a literal.
    level : Level
        What it reads.
    axes : tuple[Local, ...]
        The comprehension binders it is batched over, in the order of the
        leading axes of its value.
    rank : int | None
        The rank of its element, or ``None`` for a product.
    literal : Literal_ | None
        Its value, when it is known when the loop is compiled.
    items : tuple[_Code, ...] | None
        The components of a product built in the code.
    whole : str | None
        For a step's slice of a value computed for every index before the
        loop, the name of that whole value, whose leading axis is the
        index.
    table : int
        For a product, the number of axes of the table of products it
        holds field by field: every component carries those axes first.
    """

    __slots__ = (
        "text",
        "level",
        "axes",
        "rank",
        "literal",
        "items",
        "whole",
        "table",
    )

    text: str
    level: Level
    axes: tuple[Local, ...]
    rank: int | None
    literal: Literal_ | None
    items: tuple[_Code, ...] | None
    whole: str | None
    table: int

    def __init__(
        self,
        text: str,
        level: Level,
        axes: tuple[Local, ...] = (),
        rank: int | None = 0,
        literal: Literal_ | None = None,
        items: tuple[_Code, ...] | None = None,
        whole: str | None = None,
        table: int = 0,
    ) -> None:
        self.whole = whole
        self.table = table
        self.text = text
        self.level = level
        self.axes = axes
        self.rank = rank
        self.literal = literal
        self.items = items


class _NotBatchable(Exception):
    """A subterm with no batched form; it is evaluated once per entry."""


class _Context:
    """Where the code of a subterm goes and what it may read.

    Parameters
    ----------
    block : list[str]
        The lines of the block being written (the loop body, a branch,
        an entry of a per-entry comprehension, or the preamble).
    hoist : bool
        Whether invariant subterms go to the preamble.
    env : dict[Local, _Code]
        The code of each local in scope.
    stack : tuple[tuple[Local, str], ...]
        The comprehension binders the code is batched over, outermost
        first, with the expression of each extent.
    """

    __slots__ = ("block", "hoist", "env", "stack")

    def __init__(
        self,
        block: list[str],
        hoist: bool,
        env: dict[Local, _Code],
        stack: tuple[tuple[Local, str], ...] = (),
    ) -> None:
        self.block = block
        self.hoist = hoist
        self.env = env
        self.stack = stack

    def with_(
        self,
        *,
        block: list[str] | None = None,
        hoist: bool | None = None,
        env: dict[Local, _Code] | None = None,
        stack: tuple[tuple[Local, str], ...] | None = None,
    ) -> _Context:
        """A context differing in the fields given.

        Parameters
        ----------
        block : list[str] | None
            The block, or ``None`` to keep this one's.
        hoist : bool | None
            Whether to hoist, or ``None`` to keep this one's.
        env : dict[Local, _Code] | None
            The locals, or ``None`` to keep this one's.
        stack : tuple[tuple[Local, str], ...] | None
            The batch binders, or ``None`` to keep this one's.

        Returns
        -------
        _Context
            The context.
        """
        return _Context(
            self.block if block is None else block,
            self.hoist if hoist is None else hoist,
            self.env if env is None else env,
            self.stack if stack is None else stack,
        )


def _rank(type_: TypeExpr) -> int | None:
    """The rank of a value of a type, or ``None`` for one that is not numeric.

    Parameters
    ----------
    type_ : TypeExpr
        The type.

    Returns
    -------
    int | None
        The number of axes of a tensor, ``0`` for a number or a Boolean,
        ``None`` otherwise.
    """
    split = tensor_shape(type_)
    if split is not None:
        element, dimensions = split
        return len(dimensions) if element in (REAL, INT, BOOL) else None
    if type_ in (REAL, INT, BOOL):
        return 0
    return None


def _value_type(value: Value) -> TypeExpr | None:
    """The type a value term records for itself, if it records one.

    Parameters
    ----------
    value : Value
        The term.

    Returns
    -------
    TypeExpr | None
        Its type.
    """
    if isinstance(value, Var):
        return value.local.type
    if isinstance(value, LiteralValue):
        return value.type
    return cast("TypeExpr | None", getattr(value, "result_type", None))


def _free_names(value: object) -> frozenset[str]:
    """The names of every local a term reads, its own binders' reads included.

    Parameters
    ----------
    value : object
        The term.

    Returns
    -------
    frozenset[str]
        The names.
    """
    found: set[str] = set()
    pending: list[object] = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, Var):
            found.add(item.local.name)
        elif isinstance(item, tuple):
            pending.extend(item)
        elif isinstance(item, QiecModel):
            pending.extend(getattr(item, name) for name in type(item).__field_specs__)
    return frozenset(found)


def _check_rows(tensor: torch.Tensor, axis: int, count: int) -> torch.Tensor:
    """The first ``count`` entries along an axis, refused when it is shorter.

    Parameters
    ----------
    tensor : torch.Tensor
        The tensor selected from.
    axis : int
        The axis.
    count : int
        How many indices the selection reads.

    Returns
    -------
    torch.Tensor
        The tensor, narrowed to ``count`` entries along the axis.

    Raises
    ------
    IndexError
        If the axis has fewer than ``count`` entries.
    """
    size = int(tensor.shape[axis])
    if size < count:
        raise IndexError(
            f"a loop selects {count} entries along an axis of {size} entries"
        )
    return tensor if size == count else tensor.narrow(axis, 0, count)


def _select(tensor: torch.Tensor, index: torch.Tensor | int) -> torch.Tensor:
    """Select along the outermost axis, refusing an index out of range.

    Parameters
    ----------
    tensor : torch.Tensor
        The tensor.
    index : torch.Tensor | int
        An integer, or a tensor of integers.

    Returns
    -------
    torch.Tensor
        The selected slices.

    Raises
    ------
    IndexError
        If an index is negative or not below the axis's extent.
    """
    selector = torch.as_tensor(index)
    size = int(tensor.shape[0])
    if bool(((selector < 0) | (selector >= size)).any()):
        raise IndexError(f"an index is outside the {size} entries it selects from")
    return tensor[selector]


def _as_entry(value: torch.Tensor | float) -> torch.Tensor | float:
    """A scalar every entry of a table shares, as one of its entries.

    Torch leaves a tensor of no axes out of an operation's dtype beside one
    that has some. At a single entry both are scalars, and both weigh.

    Parameters
    ----------
    value : torch.Tensor | float
        The scalar.

    Returns
    -------
    torch.Tensor | float
        The scalar with an axis of one entry; a Python number unchanged.
    """
    return value[None] if isinstance(value, torch.Tensor) else value


def _alike(
    left: torch.Tensor, right: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The factors of a contraction, in the dtype of a product of their entries.

    Parameters
    ----------
    left : torch.Tensor
        The first factor.
    right : torch.Tensor
        The second factor.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        The factors, unchanged where they share a dtype.
    """
    if left.dtype == right.dtype:
        return left, right
    dtype = torch.promote_types(left.dtype, right.dtype)
    return left.to(dtype), right.to(dtype)


def _add_product(
    base: torch.Tensor | float,
    left: torch.Tensor | float,
    right: torch.Tensor | float,
    sign: int,
) -> torch.Tensor | float:
    """A sum with a product, or a difference, as one call where that is the same.

    Parameters
    ----------
    base : torch.Tensor | float
        The term that is not the product.
    left : torch.Tensor | float
        The product's first factor.
    right : torch.Tensor | float
        Its second factor.
    sign : int
        ``1`` for the sum and ``-1`` for the difference.

    Returns
    -------
    torch.Tensor | float
        The result, the product rounded in the dtype of its own factors.
    """
    if (
        isinstance(base, torch.Tensor)
        and isinstance(left, torch.Tensor)
        and isinstance(right, torch.Tensor)
        and base.dtype == left.dtype == right.dtype
    ):
        return torch.addcmul(base, left, right, value=sign)
    return base + left * right if sign > 0 else base - left * right


def _add_scaled(
    base: torch.Tensor | float, scale: float, value: torch.Tensor | float
) -> torch.Tensor | float:
    """A sum with a literal multiple, as one call where that is the same.

    Parameters
    ----------
    base : torch.Tensor | float
        The term that is not the multiple.
    scale : float
        The literal.
    value : torch.Tensor | float
        What it multiplies.

    Returns
    -------
    torch.Tensor | float
        The result, the multiple rounded in the dtype of ``value``.
    """
    if (
        isinstance(base, torch.Tensor)
        and isinstance(value, torch.Tensor)
        and base.dtype == value.dtype
    ):
        return torch.add(base, value, alpha=scale)
    return base + scale * value


def _stack(
    items: Sequence[torch.Tensor | float | int | bool],
    real: torch.dtype | None = None,
) -> torch.Tensor:
    """Stack entries along a new leading axis, numbers read as scalars.

    Parameters
    ----------
    items : Sequence[torch.Tensor | float | int | bool]
        The entries, of one shape.
    real : torch.dtype | None
        The dtype of real numbers with no tensor beside them, or ``None``
        for that of the run under way.

    Returns
    -------
    torch.Tensor
        The stacked tensor.
    """
    tensors = [item for item in items if isinstance(item, torch.Tensor)]
    if not tensors:
        return torch.tensor(list(items), dtype=_literal_dtype(items, real))
    reference = tensors[0]
    return torch.stack(
        [
            item
            if isinstance(item, torch.Tensor)
            else torch.full(
                reference.shape,
                item,
                dtype=torch.result_type(reference, item),
                device=reference.device,
            )
            for item in items
        ]
    )


def _literal_dtype(
    items: Sequence[torch.Tensor | float | int | bool],
    real: torch.dtype | None = None,
) -> torch.dtype:
    """The dtype the machine gives a tensor of literal numbers.

    Parameters
    ----------
    items : Sequence[torch.Tensor | float | int | bool]
        The numbers.
    real : torch.dtype | None
        The dtype of a real number, or ``None`` for that of the run under way.

    Returns
    -------
    torch.dtype
        ``torch.bool``, ``torch.int64`` or the machine's real dtype.
    """
    if all(isinstance(item, bool) for item in items):
        return torch.bool
    if all(isinstance(item, int) for item in items):
        return torch.int64
    return real or _domain().dtype("real")


def _empty_states(initial: torch.Tensor | float | int | bool) -> torch.Tensor:
    """The states of a scan over no index: an empty leading axis.

    Parameters
    ----------
    initial : torch.Tensor | float | int | bool
        The initial state, whose shape the states share.

    Returns
    -------
    torch.Tensor
        A tensor of shape ``(0, *initial.shape)``.
    """
    held = (
        initial
        if isinstance(initial, torch.Tensor)
        else torch.tensor(initial, dtype=_literal_dtype([initial]))
    )
    return held.new_empty((0, *held.shape))


def _arange(count: int) -> torch.Tensor:
    """The indices ``0, ..., count - 1`` as the machine holds integers.

    Parameters
    ----------
    count : int
        The extent.

    Returns
    -------
    torch.Tensor
        An ``int64`` vector.
    """
    return torch.arange(count, dtype=_domain().dtype("integer"))


def _decide(condition: torch.Tensor) -> bool:
    """A conditional value's condition, read as the machine reads it.

    Parameters
    ----------
    condition : torch.Tensor
        A scalar Boolean.

    Returns
    -------
    bool
        Its truth value.

    Raises
    ------
    TypeError
        If it is not a scalar Boolean.
    """
    return decide(condition, "a conditional value's condition")


def _real(value: Literal_) -> torch.Tensor:
    """A literal number as a zero-dimensional tensor of the machine's kind.

    Parameters
    ----------
    value : Literal_
        The number.

    Returns
    -------
    torch.Tensor
        The tensor.
    """
    if isinstance(value, bool):
        return _domain().number("truth", value)
    if isinstance(value, int):
        return _domain().number("integer", value)
    return _domain().number("real", value)


class _Compiler:
    """Translates one loop's or value's terms into the source of its function.

    Parameters
    ----------
    loop : Loop | None
        The loop, or ``None`` for a value, which has no state and no index.
    fixed : bool
        Whether the code is for one working precision, at which its numbers
        are built before the function is defined and not in its calls.
    uniform : bool
        Whether every floating tensor it reads has the working precision, so
        that no operation meets two dtypes.
    """

    def __init__(
        self, loop: Loop | None, *, fixed: bool = False, uniform: bool = False
    ) -> None:
        self.loop = loop
        self.fixed = fixed
        self.uniform = uniform
        self.numbers: list[str] = []
        self.state: Local | None = None
        self.index: Local | None = None
        if loop is not None:
            self.state, self.index = loop.binders
        self.namespace: dict[str, object] = {
            "torch": torch,
            "_check_rows": _check_rows,
            "_select": _select,
            "_as_entry": _as_entry,
            "_alike": _alike,
            "_add_product": _add_product,
            "_add_scaled": _add_scaled,
            "_stack": _stack,
            "_fields": _fields,
            "_entries": _entries,
            "_empty_states": _empty_states,
            "_arange": _arange,
            "_decide": _decide,
            "_domain": _domain,
            "_real": _real,
            "_scan_pays": scan_pays,
            "_run_recurrence": run_recurrence,
            "_constant_scalar_fold": constant_scalar_fold,
        }
        self.constants: dict[int, str] = {}
        self.pre: list[str] = []
        self.entry: list[str] = []
        self.free: dict[str, str] = {}
        self.free_order: list[str] = []
        self.slices: list[tuple[str, str]] = []
        self.field_rows: str | None = None
        self.field_row_indices: set[int] = set()
        self.count = 0
        self.names: dict[int, frozenset[str]] = {}
        self.axis_codes: dict[Local, _Code] = {}
        self.index_code = _Code("i", _INDEXED)

    # -- naming --------------------------------------------------------------

    def fresh(self, prefix: str) -> str:
        """A new name of the generated code.

        Parameters
        ----------
        prefix : str
            Its prefix.

        Returns
        -------
        str
            The name.
        """
        self.count += 1
        return f"{prefix}{self.count}"

    def constant(self, value: object) -> str:
        """The name the generated code reads a constant by.

        Parameters
        ----------
        value : object
            The constant.

        Returns
        -------
        str
            Its name in the namespace.
        """
        name = self.constants.get(id(value))
        if name is None:
            name = self.fresh("k")
            self.constants[id(value)] = name
            self.namespace[name] = value
        return name

    def number(self, text: str) -> str:
        """The name of a number the generated code builds from literals alone.

        Parameters
        ----------
        text : str
            The expression that builds it.

        Returns
        -------
        str
            Its name.
        """
        name = self.fresh("k")
        (self.numbers if self.fixed else self.entry).append(f"{name} = {text}")
        return name

    def as_entry(self, text: str) -> str:
        """The text of a scalar the entries of a table share, as an entry.

        Parameters
        ----------
        text : str
            The scalar's text.

        Returns
        -------
        str
            A call of `_as_entry`, or the scalar itself where it cannot
            differ in dtype from the tensors beside it.
        """
        return text if self.uniform else f"_as_entry({text})"

    # -- staging -------------------------------------------------------------

    def level(self, value: Value, ctx: _Context) -> Level:
        """What a subterm reads among the locals in scope.

        Parameters
        ----------
        value : Value
            The subterm.
        ctx : _Context
            The context.

        Returns
        -------
        Level
            The highest level among the locals it reads.
        """
        names = self.names.get(id(value))
        if names is None:
            names = _free_names(value)
            self.names[id(value)] = names
        level: Level = _INVARIANT
        for local, code in ctx.env.items():
            if local.name in names and code.level > level:
                level = code.level
        return level

    def bind(self, text: str, level: Level, ctx: _Context, prefix: str = "v") -> str:
        """Bind an expression to a fresh name in the block its level allows.

        Parameters
        ----------
        text : str
            The expression.
        level : Level
            What it reads.
        ctx : _Context
            The context.
        prefix : str
            The prefix of the name.

        Returns
        -------
        str
            The name.
        """
        name = self.fresh(prefix)
        target = self.pre if ctx.hoist and level == _INVARIANT else ctx.block
        target.append(f"{name} = {text}")
        return name

    def operand(self, code: _Code) -> str:
        """The text of a code as an argument of a torch function.

        Parameters
        ----------
        code : _Code
            The code.

        Returns
        -------
        str
            Its text, a literal number read as a tensor of its kind.
        """
        if isinstance(code.literal, float):
            # A real takes the precision of the run the code is called in.
            return self.number(f"_real({code.literal!r})")
        if code.literal is not None:
            return self.constant(_real(code.literal))
        return code.text

    # -- values --------------------------------------------------------------

    def value(self, value: Value, ctx: _Context) -> _Code:
        """Compile a value term.

        Parameters
        ----------
        value : Value
            The term.
        ctx : _Context
            Where its code goes.

        Returns
        -------
        _Code
            Its code.

        Raises
        ------
        LoopRefused
            If the term has no compiled form.
        _NotBatchable
            If the context batches and the term has no batched form.
        """
        if isinstance(value, Var):
            return self.var(value, ctx)
        if isinstance(value, LiteralValue):
            return self.literal(value)
        level = self.level(value, ctx)
        if (
            level == _INDEXED
            and ctx.hoist
            and not ctx.stack
            and not (
                isinstance(value, Gather)
                and isinstance(value.index, Var)
                and value.index.local == self.index
                and isinstance(value.value, Var)
            )
        ):
            indexed = self.over_index(value, ctx)
            if indexed is not None:
                return indexed
        if isinstance(value, PrimitiveApplication):
            return self.primitive(value, level, ctx)
        if isinstance(value, Gather):
            return self.gather(value, level, ctx)
        if isinstance(value, LetValue):
            env = dict(ctx.env)
            inner = ctx.with_(env=env)
            for binding in value.bindings:
                env[binding.binder] = self.value(binding.value, inner)
            return self.value(value.body, inner)
        if isinstance(value, TupleValue):
            items = tuple(self.value(item, ctx) for item in value.items)
            return self.product(items, level, ctx, 0)
        if isinstance(value, Projection):
            source = self.value(value.value, ctx)
            if source.items is not None:
                return source.items[value.position]
            if source.axes:
                raise _NotBatchable()
            text = f"{source.text}[{value.position}]"
            return _Code(text, level, rank=_rank(value.result_type))
        if isinstance(value, TensorValue):
            return self.tensor(value, level, ctx)
        if isinstance(value, Reduction):
            return self.reduction(value, level, ctx)
        if isinstance(value, Rowwise):
            source = self.value(value.value, ctx)
            text = _ROWWISE[value.operator].format(source.text)
            return _Code(self.bind(text, level, ctx), level, source.axes, source.rank)
        if isinstance(value, Comprehension):
            return self.comprehension(value, level, ctx)
        if isinstance(value, ConditionalValue):
            return self.conditional(value, level, ctx)
        if isinstance(value, TensorKernel):
            return self.kernel(value, level, ctx)
        if isinstance(value, IndexFold | IndexScan):
            return self.nested(value, level, ctx)
        raise LoopRefused(
            f"a compiled loop has no form for a {type(value).__name__} in its step"
        )

    def var(self, value: Var, ctx: _Context) -> _Code:
        """Compile a read of a local.

        Parameters
        ----------
        value : Var
            The read.
        ctx : _Context
            The context.

        Returns
        -------
        _Code
            The local's code; a local the loop does not bind is an argument
            of the run function.

        Raises
        ------
        LoopRefused
            If a free local is not a number, a tensor, or a product of them.
        """
        local = value.local
        for binder, extent in ctx.stack:
            if binder == local:
                code = self.axis_codes.get(binder)
                if code is None:
                    code = _Code(f"_arange({extent})", _INVARIANT, (binder,), 0)
                    self.axis_codes[binder] = code
                return code
        found = ctx.env.get(local)
        if found is not None:
            if found.whole is not None and any(
                binder == self.index for binder, _ in ctx.stack
            ):
                return _Code(found.whole, _INVARIANT, (self.index,), found.rank)
            return found
        name = self.free.get(local.name)
        if name is None:
            if not compiled_type(local.type):
                raise LoopRefused(
                    f"a compiled loop reads `{local.name}`, which is neither "
                    "a number, a tensor of numbers, a product of them, nor a "
                    "table of such products"
                )
            name = f"a{len(self.free_order)}"
            self.free[local.name] = name
            self.free_order.append(local.name)
            table = _product_table(local.type)
            if table is not None:
                self.entry.append(f"{name} = _fields({name}, {table[0]})")
        return _held(name, local.type, _INVARIANT)

    def literal(self, value: LiteralValue) -> _Code:
        """Compile a literal.

        Parameters
        ----------
        value : LiteralValue
            The literal.

        Returns
        -------
        _Code
            A Python number.

        Raises
        ------
        LoopRefused
            If the literal is not a number or a Boolean.
        """
        data = value.value
        if isinstance(data, bool):
            return _Code(repr(data), _INVARIANT, literal=data)
        if isinstance(data, int):
            if value.type == REAL:
                return _Code(repr(float(data)), _INVARIANT, literal=float(data))
            return _Code(repr(data), _INVARIANT, literal=data)
        if isinstance(data, float):
            if not math.isfinite(data):
                return _Code(self.constant(data), _INVARIANT, literal=data)
            return _Code(repr(data), _INVARIANT, literal=data)
        raise LoopRefused(
            f"a compiled loop has no form for a literal of {type(data).__name__}"
        )

    def over_index(self, value: Value, ctx: _Context) -> _Code | None:
        """An indexed subterm computed for every index before the loop.

        Parameters
        ----------
        value : Value
            A subterm reading the index and not the state.
        ctx : _Context
            The loop body's context.

        Returns
        -------
        _Code | None
            The step's slice of the batched value, or ``None`` when the
            subterm has no batched form.
        """
        preamble: list[str] = []
        batched = ctx.with_(
            block=preamble, hoist=False, stack=((self.index, "extent"),)
        )
        mark = (len(self.pre), len(self.slices))
        try:
            code = self.value(value, batched)
        except _NotBatchable:
            del self.pre[mark[0] :]
            del self.slices[mark[1] :]
            return None
        self.pre.extend(preamble)
        text = code.text
        if self.index not in code.axes:
            text = f"{text}.unsqueeze(0).expand(extent, *{text}.shape)"
        if text.isidentifier():
            whole = text
        else:
            whole = self.fresh("b")
            self.pre.append(f"{whole} = {text}")
        name = self.fresh("x")
        self.slices.append((name, f"{whole}.unbind(0)"))
        return _Code(name, _INDEXED, rank=code.rank, whole=whole)

    def aligned(
        self, codes: Sequence[_Code], rank: int, axes: tuple[Local, ...]
    ) -> list[str]:
        """The texts of operands aligned on batch axes and element ranks.

        Parameters
        ----------
        codes : Sequence[_Code]
            The operands.
        rank : int
            The element rank of the result.
        axes : tuple[Local, ...]
            The batch axes of the result, in stack order.

        Returns
        -------
        list[str]
            Each operand's text, indexed with ``None`` where it lacks a
            batch axis or element axes, so that broadcasting aligns it.
            An operation on tables is one on their entries, so the dtype of
            its result is that of the operation on one entry of each, where
            every operand is a scalar and weighs alike. A literal stays a
            Python number, which takes the dtype of the operand beside it.
        """
        texts: list[str] = []
        arrays = any(code.literal is None and code.rank for code in codes)
        for code in codes:
            if code.literal is not None:
                texts.append(code.text)
                continue
            own = code.rank or 0
            if not own and not code.axes and (axes or arrays):
                texts.append(self.as_entry(code.text))
                continue
            if not code.axes or (code.axes == axes and own == rank):
                texts.append(code.text)
                continue
            parts = [":" if axis in code.axes else "None" for axis in axes]
            parts += ["None"] * (rank - own)
            parts.append("...")
            texts.append(f"{code.text}[{', '.join(parts)}]")
        return texts

    def primitive(
        self, value: PrimitiveApplication, level: Level, ctx: _Context
    ) -> _Code:
        """Compile a primitive application, elementwise over batch axes.

        Parameters
        ----------
        value : PrimitiveApplication
            The application.
        level : Level
            What it reads.
        ctx : _Context
            The context.

        Returns
        -------
        _Code
            Its code.

        Raises
        ------
        LoopRefused
            If the primitive has no numeric lowering for the given
            arguments.
        """
        name = value.name
        operator = _OPERATORS.get(name)
        fused = (
            self.fused(value, level, ctx) if name in {"add_real", "sub_real"} else None
        )
        if fused is not None:
            return fused
        arguments = [self.value(argument, ctx) for argument in value.arguments]
        rank = _rank(value.result_type)
        if rank is None:
            raise LoopRefused(
                f"a compiled loop has no form for `{name}` at a non-numeric type"
            )
        axes = _union(arguments, ctx)
        if operator is not None:
            left, right = arguments
            if isinstance(left.literal, float) and isinstance(right.literal, float):
                # Neither has a value beside it to take a dtype from, so the
                # result is a number of the run's precision, no literal.
                a, b = self.operand(left), self.operand(right)
                name = self.number(f"({a} {operator} {b})")
                return _Code(name, _INVARIANT, rank=rank)
            if left.literal is not None and right.literal is not None:
                try:
                    folded = _FOLD[operator](left.literal, right.literal)
                except ArithmeticError:
                    folded = None
                if folded is not None and (
                    not isinstance(folded, float) or math.isfinite(folded)
                ):
                    return _Code(repr(folded), _INVARIANT, literal=folded)
            a, b = self.aligned(arguments, rank, axes)
            text = f"({a} {operator} {b})"
            return _Code(self.bind(text, level, ctx), level, axes, rank)
        if name in {"neg_real", "neg_int"}:
            (operand,) = arguments
            if operand.literal is not None:
                negated = -operand.literal
                return _Code(repr(negated), _INVARIANT, literal=negated)
            return _Code(self.bind(f"(-{operand.text})", level, ctx), level, axes, rank)
        builtin = PRIMITIVE_BUILTINS.get(name)
        texts = self.aligned(arguments, rank, axes)
        # A literal argument is a number of the run's precision, one of the
        # operands of the function at each entry.
        shared = bool(axes) or any(code.rank for code in arguments)
        texts = [
            text
            if code.literal is None
            else self.as_entry(self.operand(code))
            if shared
            else self.operand(code)
            for code, text in zip(arguments, texts, strict=True)
        ]
        if builtin in _TORCH_UNARY and len(arguments) == 1:
            text = f"torch.{builtin}({texts[0]})"
        elif builtin is not None and builtin in EAGER_BUILTINS:
            text = f"{self.constant(EAGER_BUILTINS[builtin])}({', '.join(texts)})"
        else:
            implementation = IMPLEMENTATIONS.get(name)
            if implementation is None:
                raise LoopRefused(f"a compiled loop has no form for `{name}`")
            text = f"{self.constant(implementation)}(_domain(), {', '.join(texts)})"
        return _Code(self.bind(text, level, ctx), level, axes, rank)

    def fused(
        self, value: PrimitiveApplication, level: Level, ctx: _Context
    ) -> _Code | None:
        """A real sum or difference with a product operand, as one call.

        ``a + b * c`` is ``torch.addcmul(a, b, c)``, or ``torch.add(a, c,
        alpha=b)`` when ``b`` is a literal; ``a - b * c`` the same with
        the product negated. Operands of different dtypes take two calls,
        since one call would round the product as it does the sum.

        Parameters
        ----------
        value : PrimitiveApplication
            An ``add_real`` or ``sub_real``.
        level : Level
            What it reads.
        ctx : _Context
            The context.

        Returns
        -------
        _Code | None
            The fused call, or ``None`` when neither operand is a product
            of tensors of the result's shape and rank.
        """
        rank = _rank(value.result_type)
        if rank is None:
            return None
        left_term, right_term = value.arguments
        subtract = value.name == "sub_real"
        candidates = [(left_term, right_term)]
        if not subtract:
            candidates.append((right_term, left_term))
        for base_term, product_term in candidates:
            if not (
                isinstance(product_term, PrimitiveApplication)
                and product_term.name == "mul_real"
            ):
                continue
            base_type = _value_type(base_term)
            if (
                isinstance(base_term, LiteralValue)
                or base_type is None
                or _rank(base_type) != rank
            ):
                continue
            factor_terms = product_term.arguments
            if all(isinstance(term, LiteralValue) for term in factor_terms):
                continue
            base = self.value(base_term, ctx)
            factors = [self.value(term, ctx) for term in factor_terms]
            codes = [base, *factors]
            axes = _union(codes, ctx)
            if any((factor.rank or 0) > rank for factor in factors) or any(
                factor.literal is not None for factor in factors[1:]
            ):
                return self.unfused(value, base, factors, level, ctx)
            texts = self.aligned(codes, rank, axes)
            literal = factors[0].literal
            if literal is not None:
                scale = -literal if subtract else literal
                text = (
                    f"torch.add({texts[0]}, {texts[2]}, alpha={scale!r})"
                    if self.uniform
                    else f"_add_scaled({texts[0]}, {scale!r}, {texts[2]})"
                )
            else:
                sign = -1 if subtract else 1
                text = (
                    f"torch.addcmul({', '.join(texts)}, value={sign})"
                    if self.uniform
                    else f"_add_product({', '.join(texts)}, {sign})"
                )
            return _Code(self.bind(text, level, ctx), level, axes, rank)
        return None

    def unfused(
        self,
        value: PrimitiveApplication,
        base: _Code,
        factors: list[_Code],
        level: Level,
        ctx: _Context,
    ) -> _Code:
        """A sum or difference with a product, as two calls.

        Parameters
        ----------
        value : PrimitiveApplication
            The ``add_real`` or ``sub_real``.
        base : _Code
            The compiled operand that is not the product.
        factors : list[_Code]
            The compiled factors of the product.
        level : Level
            What it reads.
        ctx : _Context
            The context.

        Returns
        -------
        _Code
            The code.
        """
        rank = cast(int, _rank(value.result_type))
        product_rank = max(factor.rank or 0 for factor in factors)
        axes = _union([base, *factors], ctx)
        a, b = self.aligned(factors, product_rank, axes)
        product = _Code(
            self.bind(f"({a} * {b})", level, ctx), level, axes, product_rank
        )
        operator = "-" if value.name == "sub_real" else "+"
        x, y = self.aligned([base, product], rank, axes)
        return _Code(self.bind(f"({x} {operator} {y})", level, ctx), level, axes, rank)

    def gather(self, value: Gather, level: Level, ctx: _Context) -> _Code:
        """Compile a selection along the outermost axis.

        Parameters
        ----------
        value : Gather
            The selection.
        level : Level
            What it reads.
        ctx : _Context
            The context.

        Returns
        -------
        _Code
            Its code.

        Raises
        ------
        _NotBatchable
            For a selection with no batched form.
        """
        source_type = _value_type(value.value)
        if source_type is not None and _product_table(source_type) is not None:
            whole = self.value(value.value, ctx)
            return self.leafwise(
                whole,
                lambda leaf: self.select(
                    value, leaf, cast(int, leaf.rank) - 1, level, ctx
                ),
                -1,
                level,
                ctx,
            )
        return self.select(value, None, _rank(value.result_type), level, ctx)

    def select(
        self,
        value: Gather,
        given: _Code | None,
        rank: int | None,
        level: Level,
        ctx: _Context,
    ) -> _Code:
        """Compile a selection of a tensor along its outermost axis.

        Parameters
        ----------
        value : Gather
            The selection.
        given : _Code | None
            The code of the tensor selected from, when it is one component
            of a table of products the caller compiled; ``None`` to compile
            the selection's own source.
        rank : int | None
            The rank of the selected element.
        level : Level
            What it reads.
        ctx : _Context
            The context.

        Returns
        -------
        _Code
            Its code.

        Raises
        ------
        LoopRefused
            For a component of a table of products selected by the index of
            a loop's step.
        _NotBatchable
            For a selection with no batched form.
        """

        def source_code() -> _Code:
            """Read the source code of the entry, compiling it on first use.

            Returns
            -------
            _Code
                The supplied or compiled tensor expression.
            """
            return given if given is not None else self.value(value.value, ctx)

        index = value.index
        if isinstance(index, Var):
            held = ctx.env.get(index.local)
            target = index.local
            for binder, code in self.axis_codes.items():
                if held is code:
                    target = binder
            if held is self.index_code:
                target = self.index
            for position, (binder, extent) in enumerate(ctx.stack):
                if binder != target:
                    continue
                source = source_code()
                later = {item for item, _ in ctx.stack[position:]}
                if any(axis in later for axis in source.axes):
                    raise _NotBatchable()
                if source.rank is None or source.rank < 1:
                    raise _NotBatchable()
                if _leading_extent(value.value) == extent:
                    return _Code(
                        source.text,
                        source.level,
                        (*source.axes, binder),
                        source.rank - 1,
                    )
                text = f"_check_rows({source.text}, {len(source.axes)}, {extent})"
                return _Code(
                    self.bind(text, level, ctx),
                    level,
                    (*source.axes, binder),
                    source.rank - 1,
                )
            if (
                target == self.index
                and ctx.hoist
                and not ctx.stack
                and self.level(value.value, ctx) == _INVARIANT
            ):
                if given is not None:
                    raise LoopRefused(
                        "a compiled loop's step selects no table of products"
                    )
                source = self.value(value.value, ctx)
                whole = self.fresh("b")
                self.pre.append(f"{whole} = _check_rows({source.text}, 0, extent)")
                rows = self.fresh("x")
                self.slices.append((rows, f"{whole}.unbind(0)"))
                return _Code(rows, _INDEXED, rank=rank, whole=whole)
        source = source_code()
        selector = self.value(index, ctx)
        if selector.axes:
            raise _NotBatchable()
        if source.axes:
            if selector.literal is None:
                raise _NotBatchable()
            depth = len(source.axes)
            prefix = ":, " * depth
            text = f"{source.text}[{prefix}{selector.literal}]"
            return _Code(self.bind(text, level, ctx), level, source.axes, rank)
        if isinstance(selector.literal, int) and not isinstance(selector.literal, bool):
            if selector.literal < 0:
                raise LoopRefused("a compiled loop selects at a negative index")
            text = f"{source.text}[{selector.literal}]"
            if source.items is not None:
                raise LoopRefused("a compiled loop selects from a product by index")
            if self.field_rows is not None and source.text == "p[1]":
                self.field_row_indices.add(selector.literal)
                text = f"{self.field_rows}[{selector.literal}]"
            return _Code(self.bind(text, level, ctx), level, rank=rank)
        text = f"_select({source.text}, {selector.text})"
        return _Code(self.bind(text, level, ctx), level, rank=rank)

    def tensor(self, value: TensorValue, level: Level, ctx: _Context) -> _Code:
        """Compile a tensor written entry by entry.

        Parameters
        ----------
        value : TensorValue
            The tensor.
        level : Level
            What it reads.
        ctx : _Context
            The context.

        Returns
        -------
        _Code
            Its code.

        Raises
        ------
        LoopRefused
            If the tensor's entries are neither numeric nor products of
            numbers and tensors of numbers.
        """
        items = [self.value(item, ctx) for item in value.items]
        rank = _rank(value.result_type)
        if rank is not None:
            return self.stacked(items, rank, level, ctx)
        if _product_table(value.result_type) is None:
            raise LoopRefused(
                "a compiled loop stacks only tensors of numbers and tables of "
                "their products"
            )
        return self.stacked_products(items, level, ctx)

    def stacked_products(
        self, items: Sequence[_Code], level: Level, ctx: _Context
    ) -> _Code:
        """Stack products into a table of products held field by field.

        Each component of the table stacks that component of every entry,
        so the table carries one more axis than its entries. A component
        that is itself a product is stacked the same way, field by field.

        Parameters
        ----------
        items : Sequence[_Code]
            The entries, products of one shape.
        level : Level
            What the table reads.
        ctx : _Context
            The context.

        Returns
        -------
        _Code
            The table, a product whose components carry its axes first.

        Raises
        ------
        LoopRefused
            If the entries are not products with the same components and
            the same table axes.
        """
        first = items[0]
        if first.items is None or any(
            item.items is None
            or len(item.items) != len(first.items)
            or item.table != first.table
            for item in items
        ):
            raise LoopRefused("a compiled loop stacks only products of one shape")
        components: list[_Code] = []
        for position in range(len(first.items)):
            column = [cast("tuple[_Code, ...]", item.items)[position] for item in items]
            if any(component.items is not None for component in column):
                components.append(self.stacked_products(column, level, ctx))
                continue
            ranks = {component.rank for component in column}
            if len(ranks) != 1 or None in ranks:
                raise LoopRefused(
                    "a compiled loop stacks only products whose components are "
                    "tensors of numbers of one rank"
                )
            components.append(
                self.stacked(column, cast(int, column[0].rank) + 1, level, ctx)
            )
        return self.product(tuple(components), level, ctx, first.table + 1)

    def stacked(
        self, items: Sequence[_Code], rank: int, level: Level, ctx: _Context
    ) -> _Code:
        """Stack numeric entries along a new leading element axis.

        Parameters
        ----------
        items : Sequence[_Code]
            The entries, numbers or tensors of numbers of one rank.
        rank : int
            The rank of the stacked tensor.
        level : Level
            What it reads.
        ctx : _Context
            The context.

        Returns
        -------
        _Code
            The stacked tensor's code.
        """
        if all(item.literal is not None for item in items):
            data = [cast(Literal_, item.literal) for item in items]
            return _Code(self.number(f"_stack({data!r})"), _INVARIANT, rank=rank)
        axes = _union(items, ctx)
        if axes:
            texts = self.aligned(items, rank - 1, axes)
            texts = [
                self.operand(item) if item.literal is not None else text
                for item, text in zip(items, texts, strict=True)
            ]
            text = (
                f"torch.stack(torch.broadcast_tensors({', '.join(texts)}), {len(axes)})"
            )
            return _Code(self.bind(text, level, ctx), level, axes, rank)
        texts = [item.text for item in items]
        # A scalar expression can return a Python number at run time,
        # including when a conditional selects a literal branch.
        stack = "torch.stack" if rank > 1 else "_stack"
        text = f"{stack}(({''.join(t + ', ' for t in texts)}))"
        return _Code(self.bind(text, level, ctx), level, rank=rank)

    def reduction(self, value: Reduction, level: Level, ctx: _Context) -> _Code:
        """Compile a whole-element reduction, a contraction where it is one.

        Parameters
        ----------
        value : Reduction
            The reduction.
        level : Level
            What it reads.
        ctx : _Context
            The context.

        Returns
        -------
        _Code
            Its code.

        Raises
        ------
        _NotBatchable
            If a projective-tree partition carries mapped axes.
        LoopRefused
            If the reduction has a scalar operand.
        """
        if value.operator == "projective_tree_partition":
            source = self.value(value.value, ctx)
            if source.axes:
                raise _NotBatchable()
            function = self.constant(EAGER_BUILTINS["projective_tree_partition"])
            return _Code(self.bind(f"{function}({source.text})", level, ctx), level)
        contraction = (
            self.contraction(value.value, level, ctx)
            if value.operator == "sum"
            else None
        )
        if contraction is not None:
            return contraction
        source = self.value(value.value, ctx)
        depth = len(source.axes)
        rank = source.rank or 0
        flat = source.text
        if rank == 0:
            raise LoopRefused("a compiled loop reduces only tensors")
        if rank > 1:
            flat = f"{source.text}.flatten({depth})"
        text = _REDUCTIONS[value.operator].format(flat)
        return _Code(self.bind(text, level, ctx), level, source.axes, 0)

    def contraction(self, value: Value, level: Level, ctx: _Context) -> _Code | None:
        """A sum over an axis of products of scalars, as one contraction.

        Parameters
        ----------
        value : Value
            The tensor summed: a comprehension over the summed axis whose
            body is a ``mul_real`` of two scalars.
        level : Level
            What it reads.
        ctx : _Context
            The context.

        Returns
        -------
        _Code | None
            The contraction, or ``None`` when the term is not one.
        """
        if not (
            isinstance(value, Comprehension)
            and isinstance(value.body, PrimitiveApplication)
            and value.body.name == "mul_real"
            and isinstance(value.extent, IndexLiteral)
        ):
            return None
        stack = (*ctx.stack, (value.binder, repr(value.extent.value)))
        inner = ctx.with_(stack=stack)
        mark = (len(self.pre), len(ctx.block), len(self.slices))
        try:
            left, right = (self.value(term, inner) for term in value.body.arguments)
        except _NotBatchable:
            del self.pre[mark[0] :]
            del ctx.block[mark[1] :]
            del self.slices[mark[2] :]
            return None
        if (left.rank or 0) or (right.rank or 0):
            return None
        binder = value.binder
        if binder not in left.axes or binder not in right.axes:
            return None
        order = [axis for axis, _ in stack]
        letters = {
            axis: chr(ord("a") + position) for position, axis in enumerate(order)
        }
        out_axes = tuple(
            axis
            for axis in order
            if axis != binder and (axis in left.axes or axis in right.axes)
        )
        text = _contract(left, right, binder, out_axes, letters, self.uniform)
        return _Code(self.bind(text, level, ctx), level, out_axes, 0)

    def comprehension(self, value: Comprehension, level: Level, ctx: _Context) -> _Code:
        """Compile a comprehension, batched over its axis when it can be.

        Parameters
        ----------
        value : Comprehension
            The comprehension.
        level : Level
            What it reads.
        ctx : _Context
            The context.

        Returns
        -------
        _Code
            Its code, whose element gains the comprehension's axis.

        Raises
        ------
        LoopRefused
            If the comprehension does not map to tensors of numbers, or its
            extent is known only at run time and it selects no tensor by
            its index whose rows count it.
        """
        rank = _rank(value.result_type)
        if rank is None and _product_table(value.result_type) is None:
            raise LoopRefused(
                "a compiled loop maps only to tensors of numbers and tables of "
                "their products"
            )
        if isinstance(value.extent, IndexLiteral) and isinstance(
            value.extent.value, int
        ):
            extent = repr(value.extent.value)
        else:
            extent = self.run_extent(value, level, ctx)
        stack = (*ctx.stack, (value.binder, extent))
        mark = (len(self.pre), len(ctx.block), len(self.slices))
        try:
            body = self.value(value.body, ctx.with_(stack=stack))
        except _NotBatchable:
            del self.pre[mark[0] :]
            del ctx.block[mark[1] :]
            del self.slices[mark[2] :]
            if ctx.stack:
                raise
            return self.per_entry(value, extent, level, ctx)
        return self.leafwise(
            body,
            lambda leaf: self.tabulated(leaf, value.binder, extent, level, ctx),
            1,
            level,
            ctx,
        )

    def tabulated(
        self, body: _Code, binder: Local, extent: str, level: Level, ctx: _Context
    ) -> _Code:
        """A comprehension's tensor from its body's code batched over its axis.

        Parameters
        ----------
        body : _Code
            The body's code, a tensor.
        binder : Local
            The comprehension's index.
        extent : str
            The expression of its extent.
        level : Level
            What it reads.
        ctx : _Context
            The context.

        Returns
        -------
        _Code
            The tensor, whose element gains the index's axis.
        """
        outer = tuple(axis for axis in body.axes if axis != binder)
        text = body.text
        if binder not in body.axes:
            held = self.operand(body) if body.literal is not None else body.text
            depth = len(outer)
            text = self.bind(
                f"{held}.unsqueeze({depth}).expand("
                f"*{held}.shape[:{depth}], {extent}, *{held}.shape[{depth}:])",
                level,
                ctx,
            )
        return _Code(text, level, outer, cast(int, body.rank) + 1)

    def leafwise(
        self,
        code: _Code,
        each: Callable[[_Code], _Code],
        table: int,
        level: Level,
        ctx: _Context,
    ) -> _Code:
        """A code with one operation applied to every tensor it holds.

        Parameters
        ----------
        code : _Code
            A tensor, or a product held component by component.
        each : Callable[[_Code], _Code]
            The operation on one tensor.
        table : int
            How many axes the operation adds to (or, negative, takes from)
            a table of products.
        level : Level
            What the result reads.
        ctx : _Context
            The context.

        Returns
        -------
        _Code
            The operation's result, of the same structure.
        """
        if code.items is None:
            return each(code)
        items = tuple(
            self.leafwise(item, each, table, level, ctx) for item in code.items
        )
        return self.product(items, level, ctx, code.table + table)

    def product(
        self, items: tuple[_Code, ...], level: Level, ctx: _Context, table: int
    ) -> _Code:
        """A product held component by component.

        Parameters
        ----------
        items : tuple[_Code, ...]
            The components.
        level : Level
            What it reads.
        ctx : _Context
            The context.
        table : int
            The number of axes of the table of products it holds, which
            every component carries first.

        Returns
        -------
        _Code
            The product, whose text is the tuple of its components.
        """
        texts = [
            self.operand(item) if item.literal is not None else item.text
            for item in items
        ]
        text = "(" + "".join(f"{item}, " for item in texts) + ")"
        return _Code(
            text, level, _union(items, ctx), rank=None, items=items, table=table
        )

    def run_extent(self, value: Comprehension, level: Level, ctx: _Context) -> str:
        """The expression of an extent known only at run time.

        A comprehension whose extent is a size variable (a data length, an
        object a template takes) selects a tensor by its index: that
        tensor's rows count the index's values, so the run reads the
        extent from its shape.

        Parameters
        ----------
        value : Comprehension
            The comprehension.
        level : Level
            What it reads.
        ctx : _Context
            The context.

        Returns
        -------
        str
            The name of the extent in the generated code.

        Raises
        ------
        LoopRefused
            If the body selects no tensor that reads no index by the
            comprehension's index.
        """
        bound = {value.binder.name, *(binder.name for binder, _ in ctx.stack)}
        for item in nodes(value.body):
            if not (
                isinstance(item, Gather)
                and isinstance(item.index, Var)
                and item.index.local == value.binder
                and not (_free_names(item.value) & bound)
                and compiled_type(cast(TypeExpr, _value_type(item.value)))
            ):
                continue
            source = self.value(item.value, ctx)
            while source.items is not None and source.table and source.items:
                source = source.items[0]
            if source.axes or source.items is not None:
                continue
            return self.bind(f"{source.text}.shape[0]", level, ctx, prefix="n")
        raise LoopRefused(
            "a compiled comprehension over an extent known at run time selects "
            "a tensor by its index, whose rows count it"
        )

    def per_entry(
        self, value: Comprehension, extent: str, level: Level, ctx: _Context
    ) -> _Code:
        """A comprehension evaluated once per entry and stacked.

        Parameters
        ----------
        value : Comprehension
            The comprehension.
        extent : str
            The expression of its extent.
        level : Level
            What it reads.
        ctx : _Context
            The context.

        Returns
        -------
        _Code
            Its code.
        """
        target = self.pre if ctx.hoist and level == _INVARIANT else ctx.block
        entries = self.fresh("e")
        position = self.fresh("j")
        body: list[str] = []
        env = dict(ctx.env)
        env[value.binder] = _Code(f"{position}", _STATEFUL)
        inner = _Context(body, False, env)
        code = self.value(value.body, inner)
        target.append(f"{entries} = []")
        target.append(f"for {position} in _arange({extent}).unbind(0):")
        target.extend(f"    {line}" for line in body)
        target.append(
            f"    {entries}.append({self.operand(code) if code.literal is not None else code.text})"
        )
        name = self.fresh("v")
        if _product_table(value.result_type) is not None:
            target.append(f"{name} = _fields({entries}, 1)")
            return _held(name, value.result_type, level)
        target.append(f"{name} = _stack({entries})")
        return _Code(name, level, rank=_rank(value.result_type))

    def conditional(
        self, value: ConditionalValue, level: Level, ctx: _Context
    ) -> _Code:
        """Compile a conditional value: only the branch taken runs.

        Parameters
        ----------
        value : ConditionalValue
            The conditional.
        level : Level
            What it reads.
        ctx : _Context
            The context.

        Returns
        -------
        _Code
            Its code.

        Raises
        ------
        _NotBatchable
            If the condition is batched.
        """
        condition = self.value(value.condition, ctx)
        if condition.axes:
            raise _NotBatchable()
        if condition.literal is not None:
            return self.value(value.then if condition.literal else value.otherwise, ctx)
        target = self.pre if ctx.hoist and level == _INVARIANT else ctx.block
        name = self.fresh("c")
        branches: list[tuple[list[str], _Code]] = []
        for branch in (value.then, value.otherwise):
            lines: list[str] = []
            code = self.value(branch, ctx.with_(block=lines, hoist=False))
            if code.axes:
                raise _NotBatchable()
            branches.append((lines, code))
        target.append(f"if _decide({condition.text}):")
        for header, (lines, code) in zip(("", "else:"), branches, strict=True):
            if header:
                target.append(header)
            target.extend(f"    {line}" for line in lines)
            target.append(f"    {name} = {code.text}")
        rank = _rank(value.result_type)
        return _Code(name, level, rank=rank)

    def kernel(self, value: TensorKernel, level: Level, ctx: _Context) -> _Code:
        """Compile a tensor kernel's application.

        Parameters
        ----------
        value : TensorKernel
            The application.
        level : Level
            What it reads.
        ctx : _Context
            The context.

        Returns
        -------
        _Code
            Its code.

        Raises
        ------
        LoopRefused
            If an option is an extent that is not a literal, or the kernel
            returns other than a tensor.
        _NotBatchable
            If an operand is batched.
        """
        options: dict[str, bool | int | float | str] = {}
        for option in value.options:
            held = option.value
            if isinstance(held, IndexLiteral) and isinstance(held.value, int):
                options[option.name] = held.value
            elif isinstance(held, bool | int | float | str):
                options[option.name] = held
            else:
                raise LoopRefused(
                    f"a compiled loop applies `{value.kernel}` at an extent "
                    "that is not a literal"
                )
        rank = _rank(value.result_type)
        if rank is None:
            raise LoopRefused(
                f"a compiled loop applies only kernels returning a tensor, not "
                f"`{value.kernel}`"
            )
        operands = [self.value(argument, ctx) for argument in value.arguments]
        if any(operand.axes for operand in operands):
            raise _NotBatchable()
        function = self.constant(bound_kernel(value.kernel, options))
        texts = ", ".join(self.operand(operand) for operand in operands)
        return _Code(self.bind(f"{function}({texts})", level, ctx), level, rank=rank)

    def nested(self, value: Loop, level: Level, ctx: _Context) -> _Code:
        """Compile a loop inside the step as a Python loop of its own.

        Parameters
        ----------
        value : Loop
            The inner loop.
        level : Level
            What it reads.
        ctx : _Context
            The context.

        Returns
        -------
        _Code
            Its code.

        Raises
        ------
        LoopRefused
            If its extent is not a literal.
        _NotBatchable
            If the context batches.
        """
        if ctx.stack:
            raise _NotBatchable()
        if not isinstance(value.extent, IndexLiteral) or not isinstance(
            value.extent.value, int
        ):
            raise LoopRefused("a compiled loop nests loops of literal extent only")
        target = self.pre if ctx.hoist and level == _INVARIANT else ctx.block
        initial = self.value(value.initial, ctx)
        state, index = value.binders
        current = self.fresh("s")
        position = self.fresh("i")
        states = self.fresh("ss")
        target.append(f"{current} = {initial.text}")
        collect = isinstance(value, IndexScan)
        if collect:
            target.append(f"{states} = []")
        target.append(f"for {position} in _arange({value.extent.value}).unbind(0):")
        lines: list[str] = []
        env = dict(ctx.env)
        env[state] = _Code(current, _STATEFUL, rank=_rank(state.type))
        env[index] = _Code(position, _STATEFUL)
        code = self.value(value.body, _Context(lines, False, env))
        target.extend(f"    {line}" for line in lines)
        target.append(
            f"    {current} = "
            f"{self.operand(code) if code.literal is not None else code.text}"
        )
        if collect:
            target.append(f"    {states}.append({current})")
            name = self.fresh("v")
            target.append(
                f"{name} = _stack({states}) if {states} else _empty_states({current})"
            )
            return _Code(name, level, rank=_rank(value.result_type))
        return _Code(current, level, rank=_rank(value.result_type))

    # -- the run function ------------------------------------------------------

    def compile_value(
        self, parameter: Local | None, body: Value
    ) -> tuple[str, tuple[str, ...]]:
        """The source of a value's function and the free locals it takes.

        Parameters
        ----------
        parameter : Local | None
            The parameter of a function value, which the function takes
            first, or ``None`` for a value of its free locals alone.
        body : Value
            The value.

        Returns
        -------
        tuple[str, tuple[str, ...]]
            The source of ``run(p, ...)``, or ``run(...)`` without a
            parameter, and the names of the locals it takes after the
            parameter: every local the value reads from outside, in
            sorted order.

        Raises
        ------
        LoopRefused
            If the compiled code reads a local the term does not.
        """
        lines: list[str] = []
        env: dict[Local, _Code] = {}
        field_rows = _small_field_rows(parameter) if parameter is not None else None
        if parameter is not None:
            table = _product_table(parameter.type)
            if table is not None:
                self.entry.append(f"p = _fields(p, {table[0]})")
            env[parameter] = _held("p", parameter.type, _STATEFUL)
            if field_rows is not None:
                self.field_rows = self.fresh("rows")
        code = self.value(body, _Context(lines, False, env))
        if field_rows is not None and self.field_row_indices:
            # Infer coverage from the lowered reads so aliases of the
            # state are counted. One unbind stacks their adjoints.
            rows = "p[1]"
            if self.field_row_indices == set(range(field_rows)):
                rows += ".unbind(0)"
            self.entry.append(f"{self.field_rows} = {rows}")
        result = self.operand(code) if code.literal is not None else code.text
        if code.items is not None and code.table:
            result = f"_entries({result}, {code.table})"
        lines.append(f"return {result}")
        lines[:0] = self.entry
        names = sorted(
            {local.name for local in reads(body)}
            - ({parameter.name} if parameter is not None else set())
        )
        unread = set(self.free) - set(names)
        if unread:
            raise LoopRefused(
                f"a compiled value reads {', '.join(sorted(unread))} outside its term"
            )
        arguments = [
            self.free.get(name, f"_unused{position}")
            for position, name in enumerate(names)
        ]
        if parameter is not None:
            arguments.insert(0, "p")
        source = f"def run({', '.join(arguments)}):\n" + "\n".join(
            f"    {line}" for line in lines
        )
        return source, tuple(names)

    def compile(self) -> tuple[str, tuple[str, ...]]:
        """The source of the run function and the free locals it takes.

        Returns
        -------
        tuple[str, tuple[str, ...]]
            The source of ``run(extent, a0, a1, ...)`` and the names of the
            locals its arguments ``a0, a1, ...`` hold.

        Raises
        ------
        LoopRefused
            If the compiler was given no loop.
        """
        loop = self.loop
        if loop is None or self.state is None or self.index is None:
            raise LoopRefused("a value has no loop to compile")
        start: list[str] = []
        initial = self.value(loop.initial, _Context(start, False, {}))
        body: list[str] = []
        env: dict[Local, _Code] = {
            self.state: _Code("s", _STATEFUL, rank=_rank(self.state.type)),
            self.index: self.index_code,
        }
        code = self.value(loop.body, _Context(body, True, env))
        collect = isinstance(loop, IndexScan)
        lines = list(start)
        lines.append(f"s = {self.operand(initial)}")
        lines.append("if extent == 0:")
        lines.append("    return _empty_states(s)" if collect else "    return s")
        lines.extend(self.pre)
        iterated = [name for name, _ in self.slices]
        sources = [source for _, source in self.slices]
        if any(_READS_INDEX.search(line) for line in (*self.pre, *body)):
            iterated.append("i")
            sources.append("_arange(extent).unbind(0)")
        result = self.operand(code) if code.literal is not None else code.text
        direct = self.scalar_fold(len(body) + 1)
        lines.extend(
            direct
            if direct
            else self.recurrence(body, result, iterated, sources, collect)
        )
        if collect:
            lines.append("ss = []")
        if not iterated:
            lines.append("for _ in range(extent):")
        elif len(iterated) == 1:
            lines.append(f"for {iterated[0]} in {sources[0]}:")
        else:
            lines.append(f"for {', '.join(iterated)} in zip({', '.join(sources)}):")
        lines.extend(f"    {line}" for line in body)
        lines.append(f"    s = {result}")
        if collect:
            lines.append("    ss.append(s)")
            lines.append("return torch.stack(ss)")
        else:
            lines.append("return s")
        lines[:0] = self.entry
        arguments = "".join(
            f", a{position}" for position in range(len(self.free_order))
        )
        source = f"def run(extent{arguments}):\n" + "\n".join(
            f"    {line}" for line in lines
        )
        return source, tuple(self.free_order)

    def scalar_fold(self, step_calls: int) -> list[str]:
        """Emit a direct fold over a scalar multiplier and indexed offsets.

        Parameters
        ----------
        step_calls
            Calls made in one iteration of the ordinary loop.

        Returns
        -------
        list[str]
            A guarded direct call when the exact coefficient and offset
            operands are already present in the checked expression.
        """
        if not isinstance(self.loop, IndexFold) or self.state is None:
            return []
        if self.state.type != REAL or len(self.slices) != 1:
            return []
        match self.loop.body:
            case PrimitiveApplication(
                name="add_real",
                arguments=(
                    PrimitiveApplication(
                        name="mul_real", arguments=(Var(local=left), Var(local=right))
                    ),
                    Gather(value=Var(), index=Var(local=at)),
                ),
            ) if at == self.index:
                if left == self.state:
                    factor = right
                elif right == self.state:
                    factor = left
                else:
                    return []
            case _:
                return []
        weight = self.free.get(factor.name)
        if weight is None or factor == self.state or factor.type != REAL:
            return []
        _, offsets = self.slices[0]
        values = offsets.removesuffix(".unbind(0)")
        return [
            f"if s.is_floating_point() and _scan_pays('diagonal', extent, "
            f"1, {step_calls}, False):",
            f"    return _constant_scalar_fold(s, {weight}, {values})",
        ]

    def recurrence(
        self,
        body: list[str],
        result: str,
        iterated: list[str],
        sources: list[str],
        collect: bool,
    ) -> list[str]:
        """Lines that run the loop as a blocked scan when that pays.

        Parameters
        ----------
        body : list[str]
            The step's lines.
        result : str
            The expression of the next state.
        iterated : list[str]
            The names the step reads per index.
        sources : list[str]
            Their sources, each ``<whole>.unbind(0)``.
        collect : bool
            Whether the loop keeps every state.

        Returns
        -------
        list[str]
            Lines that define the step as a function and return the scan's
            result when the cost model prefers it, or no lines when the
            step is not a map of an associative family
            (`recurrence_kind`) or inspects values on the host.
        """
        if self.loop is None or self.state is None:
            return []
        kind = recurrence_kind(self.loop.body, self.state)
        if kind is None or any(_HOST_LINE.search(line) for line in body):
            return []
        names = list(iterated) or ["i"]
        wholes = [source.removesuffix(".unbind(0)") for source in sources] or [
            "_arange(extent)"
        ]
        lines = [
            f"if s.is_floating_point() and _scan_pays({kind!r}, extent, "
            f"s.numel(), {len(body) + 1}, {collect}):",
            f"    def step(s, {', '.join(names)}):",
        ]
        lines.extend(f"        {line}" for line in body)
        lines.append(f"        return {result}")
        lines.append(
            f"    return _run_recurrence({kind!r}, step, s, "
            f"({''.join(f'{whole}, ' for whole in wholes)}), {collect})"
        )
        return lines


def _small_field_rows(parameter: Local) -> int | None:
    """The leading extent of a small checked tensor field's state.

    Parameters
    ----------
    parameter : Local
        The function argument, a time and the tensor state.

    Returns
    -------
    int or None
        The row count of a small tensor with at least two axes.
    """
    operands = product_components(parameter.type)
    if operands is None or len(operands) != 2 or operands[0] != REAL:
        return None
    state = tensor_shape(operands[1])
    if state is None or state[0] != REAL or len(state[1]) < 2:
        return None
    count = state[1][0]
    if (
        isinstance(count, IndexLiteral)
        and type(count.value) is int
        and 2 <= count.value <= 16
    ):
        return count.value
    return None


def _leading_extent(value: Value) -> str | None:
    """The literal extent a term's type gives its first axis.

    Parameters
    ----------
    value : Value
        A tensor term; when batched, its type describes the axes after
        its batch axes.

    Returns
    -------
    str | None
        The extent of its first own axis as a literal's text, or ``None``
        when the type does not state it.
    """
    type_ = _value_type(value)
    split = tensor_shape(type_) if type_ is not None else None
    if split is None or not split[1]:
        return None
    first = split[1][0]
    if isinstance(first, IndexLiteral) and isinstance(first.value, int):
        return repr(first.value)
    return None


def _is_product(type_: TypeExpr) -> bool:
    """Whether a type is a product of numbers and tensors of numbers.

    Parameters
    ----------
    type_ : TypeExpr
        The type.

    Returns
    -------
    bool
        True for ``Product2[A, B]`` and longer products of numeric types.
    """
    arguments = getattr(type_, "arguments", None)
    constructor = getattr(type_, "constructor", None)
    name = getattr(constructor, "name", "")
    if not isinstance(name, str) or not name.startswith("Product") or arguments is None:
        return False
    return all(
        _rank(argument) is not None or _is_product(argument)
        for argument in cast(tuple[TypeExpr, ...], arguments)
    )


def _union(codes: Sequence[_Code], ctx: _Context) -> tuple[Local, ...]:
    """The batch axes of several operands together, in stack order.

    Parameters
    ----------
    codes : Sequence[_Code]
        The operands.
    ctx : _Context
        The context, whose stack orders the axes.

    Returns
    -------
    tuple[Local, ...]
        The axes.
    """
    present = {axis for code in codes for axis in code.axes}
    return tuple(axis for axis, _ in ctx.stack if axis in present)


def _contract(
    left: _Code,
    right: _Code,
    summed: Local,
    out_axes: tuple[Local, ...],
    letters: Mapping[Local, str],
    uniform: bool,
) -> str:
    """The call contracting two batched scalars over one axis.

    Parameters
    ----------
    left, right : _Code
        The factors, of element rank zero.
    summed : Local
        The axis summed over.
    out_axes : tuple[Local, ...]
        The axes of the result.
    letters : Mapping[Local, str]
        A subscript letter per axis.
    uniform : bool
        Whether the factors have one dtype.

    Returns
    -------
    str
        ``torch.matmul`` for a matrix-vector or matrix-matrix product
        whose axes are in order, ``torch.einsum`` otherwise.
    """
    l_axes, r_axes = left.axes, right.axes
    factors = f"{left.text}, {right.text}"
    if not uniform:
        factors = f"*_alike({factors})"
    if l_axes[-1:] == (summed,) and r_axes == (summed,):
        if out_axes == l_axes[:-1]:
            return f"torch.matmul({factors})"
    if (
        len(l_axes) == 2
        and l_axes[1] == summed
        and len(r_axes) == 2
        and r_axes[0] == summed
        and out_axes == (l_axes[0], r_axes[1])
    ):
        return f"torch.matmul({factors})"
    if l_axes == (summed,) and len(r_axes) == 2 and r_axes[0] == summed:
        if out_axes == (r_axes[1],):
            return f"torch.matmul({factors})"
    spec = (
        "".join(letters[axis] for axis in l_axes)
        + ","
        + "".join(letters[axis] for axis in r_axes)
        + "->"
        + "".join(letters[axis] for axis in out_axes)
    )
    return f"torch.einsum({spec!r}, {factors})"


class CompiledLoop:
    """A pure loop compiled to a Python function of torch calls.

    Parameters
    ----------
    run : Callable[..., torch.Tensor]
        ``run(extent, *free)``: the final state, or the stacked states of
        a scan.
    free : tuple[str, ...]
        The names of the locals the loop reads from outside, in the order
        ``run`` takes them.
    source : str
        The generated source, for inspection.
    """

    __slots__ = ("run", "free", "source")

    def __init__(
        self, run: Callable[..., torch.Tensor], free: tuple[str, ...], source: str
    ) -> None:
        self.run = run
        self.free = free
        self.source = source

    def __call__(self, extent: int, *values: object) -> torch.Tensor:
        """Run the loop.

        Parameters
        ----------
        extent : int
            The number of steps.
        *values : object
            The values of the free locals, in `free` order.

        Returns
        -------
        torch.Tensor
            The final state, or the states after every step.
        """
        return self.run(extent, *values)


def compile_loop(loop: Loop) -> CompiledLoop:
    """Compile a pure loop to a Python function of torch calls.

    Parameters
    ----------
    loop : Loop
        A checked fold or scan.

    Returns
    -------
    CompiledLoop
        The compiled loop.

    Raises
    ------
    LoopRefused
        If its step, or its initial state, has a construct the compiled
        loop has no form for, or its state is not a number or a tensor of
        numbers.
    """
    return _compiled(dumps(loop))


def compiled_loop_text(text: str) -> CompiledLoop:
    """Compile a loop from its serialized term, once per text.

    Parameters
    ----------
    text : str
        The loop as `quivers.qiec.serialization.dumps` writes it.

    Returns
    -------
    CompiledLoop
        The compiled loop.

    Raises
    ------
    LoopRefused
        As `compile_loop` does, or if the text is not a loop.
    """
    return _compiled(text)


@lru_cache(maxsize=512)
def _compiled(text: str) -> CompiledLoop:
    """Compile a serialized loop, cached by its text.

    Parameters
    ----------
    text : str
        The serialized loop.

    Returns
    -------
    CompiledLoop
        The compiled loop.

    Raises
    ------
    LoopRefused
        As `compile_loop` does.
    """
    loop = loads(text)
    if not isinstance(loop, IndexFold | IndexScan):
        raise LoopRefused("the compiled loop was given a term that is not a loop")
    if _rank(loop.binders[0].type) is None:
        raise LoopRefused("a compiled loop's state is a number or a tensor of numbers")
    compiler = _Compiler(loop)
    try:
        source, free = compiler.compile()
    except _NotBatchable as error:
        raise LoopRefused(
            "a compiled loop batches a term it has no form for"
        ) from error
    namespace = dict(compiler.namespace)
    exec(compile(source, "<compiled loop>", "exec"), namespace)  # noqa: S102
    run = cast(Callable[..., torch.Tensor], namespace["run"])
    return CompiledLoop(_precise(run, source), free, source)


def loop_free_names(loop: Loop) -> tuple[str, ...]:
    """The locals a pure loop reads from outside, in the order it takes them.

    Parameters
    ----------
    loop : Loop
        The loop.

    Returns
    -------
    tuple[str, ...]
        The names.

    Raises
    ------
    LoopRefused
        As `compile_loop` does.
    """
    return compile_loop(loop).free


def compiled_type(type_: TypeExpr) -> bool:
    """Whether a compiled value holds values of a type as tensors.

    Numbers, tensors of numbers, products of such values (a closed
    record is the product of its fields), and tables of such products are;
    a variant, a law, a function, or text is a host value, which the
    compiled runtime holds an entry at a time. A compiled value holds a
    table of products field by field, one tensor per component with the
    table's axes first, and takes and returns it as the runtimes hold it,
    nested tuples of entries.

    Parameters
    ----------
    type_ : TypeExpr
        The type.

    Returns
    -------
    bool
        Whether a compiled value or function computes values of the type.
    """
    return (
        _rank(type_) is not None
        or _is_product(type_)
        or _product_table(type_) is not None
    )


type _Table = torch.Tensor | float | int | bool | tuple[_Table, ...] | list[_Table]
"""A product, or a table of products, as a runtime or a compiled value holds it."""


def _product_table(type_: TypeExpr) -> tuple[int, TypeExpr] | None:
    """The axes and the element of a tensor of products of numeric values.

    Parameters
    ----------
    type_ : TypeExpr
        The type.

    Returns
    -------
    tuple[int, TypeExpr] | None
        The number of the tensor's axes and its element, a product of
        numbers and tensors of numbers; ``None`` for any other type.
    """
    split = tensor_shape(type_)
    if split is None or not split[1] or not _is_product(split[0]):
        return None
    return len(split[1]), split[0]


def _held(text: str, type_: TypeExpr, level: Level, table: int = 0) -> _Code:
    """The code of a value of a type held under a name.

    Parameters
    ----------
    text : str
        The expression holding it; a table of products is held field by
        field.
    type_ : TypeExpr
        Its type.
    level : Level
        What it reads.
    table : int
        The axes of the table of products it is a component of.

    Returns
    -------
    _Code
        A tensor's code, or a product's, its components read by position.
    """
    split = _product_table(type_)
    if split is not None:
        return _held(text, split[1], level, table + split[0])
    if _is_product(type_):
        arguments = cast(tuple[TypeExpr, ...], getattr(type_, "arguments"))
        items = tuple(
            _held(f"{text}[{position}]", argument, level, table)
            for position, argument in enumerate(arguments)
        )
        return _Code(text, level, rank=None, items=items, table=table)
    rank = _rank(type_)
    return _Code(text, level, rank=None if rank is None else rank + table)


def _fields(entries: _Table, depth: int) -> _Table:
    """A table of products held field by field from its nested entries.

    Parameters
    ----------
    entries : _Table
        The table as a runtime holds it: ``depth`` levels of sequences of
        entries, each a tuple of components.
    depth : int
        The number of the table's axes.

    Returns
    -------
    _Table
        The tuple of components, each the stack of that component over
        the table's axes.

    Raises
    ------
    ValueError
        If the table is empty, which has no component to stack.
    """
    if depth == 0:
        return entries
    if not isinstance(entries, list | tuple):
        raise ValueError("a table of products is held as a sequence of entries")
    rows = [_fields(entry, depth - 1) for entry in entries]
    if not rows:
        raise ValueError("a compiled value takes no empty table of products")
    return _stacked(rows)


def _stacked(rows: Sequence[_Table]) -> _Table:
    """Values of one product structure stacked component by component.

    Parameters
    ----------
    rows : Sequence[_Table]
        The values, tuples of the same structure or tensors.

    Returns
    -------
    _Table
        The structure whose every tensor stacks the rows' tensors there.
    """
    first = rows[0]
    if isinstance(first, tuple):
        return tuple(
            _stacked([cast(tuple[_Table, ...], row)[position] for row in rows])
            for position in range(len(first))
        )
    return torch.stack([torch.as_tensor(row) for row in rows])


def _entries(fields: _Table, depth: int) -> _Table:
    """A table of products held field by field as nested entries.

    Parameters
    ----------
    fields : _Table
        The tuple of components, each with the table's axes first.
    depth : int
        The number of the table's axes.

    Returns
    -------
    _Table
        ``depth`` levels of tuples of entries, each a tuple of components,
        as the evaluator and the kernels hold a table of products.
    """
    if depth == 0:
        return fields
    leaf = fields
    while isinstance(leaf, tuple):
        leaf = leaf[0]
    count = cast(torch.Tensor, leaf).shape[0]
    return tuple(_entries(_entry(fields, row), depth - 1) for row in range(count))


def _entry(fields: _Table, row: int) -> _Table:
    """One row of a structure of tensors.

    Parameters
    ----------
    fields : _Table
        Tensors, or tuples of them.
    row : int
        The row.

    Returns
    -------
    _Table
        The same structure of each tensor's row.
    """
    if isinstance(fields, tuple):
        return tuple(_entry(item, row) for item in fields)
    return cast(torch.Tensor, fields)[row]


class FixedForms:
    """A compiled function's forms at one working precision.

    A caller that applies a function many times, as an integrator does its
    field, takes the form once. Its numbers are built then, and where every
    tensor has the working precision its calls compare no dtypes.

    Parameters
    ----------
    parameter : Local
        The function's parameter.
    body : Value
        Its body.
    """

    __slots__ = ("parameter", "body", "forms")

    def __init__(self, parameter: Local, body: Value) -> None:
        self.parameter = parameter
        self.body = body
        self.forms: dict[bool, tuple[CodeType, dict[str, object]]] = {}

    def __call__(self, precision: torch.dtype, uniform: bool) -> Callable[..., object]:
        """The function at a working precision.

        Parameters
        ----------
        precision : torch.dtype
            The working precision.
        uniform : bool
            Whether every floating tensor it will read has that dtype.

        Returns
        -------
        Callable[..., object]
            ``run(argument, *free)``.
        """
        if uniform not in self.forms:
            compiler = _Compiler(None, fixed=True, uniform=uniform)
            source, _ = compiler.compile_value(self.parameter, self.body)
            text = "\n".join((*compiler.numbers, source))
            code = compile(text, "<compiled function>", "exec")
            self.forms[uniform] = code, compiler.namespace
        code, names = self.forms[uniform]
        domain = _domain_at(precision)
        namespace = {
            **names,
            "_domain": lambda: domain,
            "_stack": functools.partial(_stack, real=precision),
        }
        # The function outlives this call, and may be differentiated in one
        # to come.
        with literal_precision(precision), torch.inference_mode(False):
            exec(code, namespace)  # noqa: S102
        return cast(Callable[..., object], namespace["run"])


class CompiledValue:
    """A pure value, or a pure function, compiled to torch calls.

    Parameters
    ----------
    run : Callable[..., object]
        ``run(*free)`` for a value, ``run(argument, *free)`` for a
        function.
    free : tuple[str, ...]
        The names of the locals it reads from outside, in the order
        ``run`` takes them.
    source : str
        The generated source, for inspection.
    affine_parameters : tuple[int, int] or None
        The capture positions of an affine field's matrix and offset,
        when both are identified in the checked function body.
    scalar_program : ScalarFieldProgram or None
        The arithmetic program of a supported scalar vector field.
    at : FixedForms or None
        A function's form at a working precision, for a caller that applies
        it many times; ``None`` for a value.
    """

    __slots__ = ("run", "free", "source", "affine_parameters", "scalar_program", "at")

    def __init__(
        self,
        run: Callable[..., object],
        free: tuple[str, ...],
        source: str,
        affine_parameters: tuple[int, int] | None = None,
        scalar_program: ScalarFieldProgram | None = None,
        at: FixedForms | None = None,
    ) -> None:
        self.at = at
        self.run = run
        self.free = free
        self.source = source
        self.affine_parameters = affine_parameters
        self.scalar_program = scalar_program


def compile_value(term: Value) -> CompiledValue:
    """Compile a pure value or function value to a Python function of torch calls.

    A comprehension is batched over its axis and a sum of products over an
    axis is a contraction, as in a compiled loop's step.

    Parameters
    ----------
    term : Value
        The value, or a ``Lambda`` whose body returns one.

    Returns
    -------
    CompiledValue
        The compiled value.

    Raises
    ------
    LoopRefused
        If the term has a construct the compiler has no form for.
    """
    return _compiled_value(dumps(term))


def compiled_value_text(text: str) -> CompiledValue:
    """Compile a value from its serialized term, once per text.

    Parameters
    ----------
    text : str
        The value as `quivers.qiec.serialization.dumps` writes it.

    Returns
    -------
    CompiledValue
        The compiled value.

    Raises
    ------
    LoopRefused
        As `compile_value` does.
    """
    return _compiled_value(text)


@lru_cache(maxsize=512)
def _compiled_value(text: str) -> CompiledValue:
    """Compile a serialized value, cached by its text.

    Parameters
    ----------
    text : str
        The serialized value.

    Returns
    -------
    CompiledValue
        The compiled value.

    Raises
    ------
    LoopRefused
        As `compile_value` does.
    """
    term = loads(text)
    parameter: Local | None = None
    body: object = term
    if isinstance(term, Lambda):
        if not isinstance(term.body, Return):
            raise LoopRefused("a compiled function's body returns a value")
        parameter, body = term.parameter, term.body.value
    if not isinstance(body, QiecModel):
        raise LoopRefused("the compiled value was given a term that is not a value")
    compiler = _Compiler(None)
    try:
        source, free = compiler.compile_value(parameter, cast(Value, body))
    except _NotBatchable as error:
        raise LoopRefused(
            "a compiled value batches a term it has no form for"
        ) from error
    namespace = dict(compiler.namespace)
    exec(compile(source, "<compiled value>", "exec"), namespace)  # noqa: S102
    run = cast(Callable[..., object], namespace["run"])
    affine = affine_field_locals(cast(Value, body), parameter) if parameter else None
    positions = None
    if affine is not None and all(name in free for name in affine):
        positions = (free.index(affine[0]), free.index(affine[1]))
    scalar = None if parameter is None else scalar_field_program(source, parameter.type)
    at = None if parameter is None else FixedForms(parameter, cast(Value, body))
    return CompiledValue(_precise(run, source), free, source, positions, scalar, at)
