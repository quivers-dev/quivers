"""Linear recurrences: loops whose step is a map from an associative family.

A loop's step ``s -> f_i(s)`` composes, over the indices, to
``f_{n-1} o ... o f_0``. When every ``f_i`` belongs to a family closed
under composition with a cheap representation, the composition is
associative and the loop's states are prefix compositions applied to the
initial state, which a blocked scan computes in a number of torch calls
that grows as the square root of the extent rather than linearly.

`recurrence_kind` recognizes three families from the checked step:

- ``"diagonal"``: ``f_i(s) = a_i * s + c_i`` elementwise, the state's own
  shape throughout (an affine scalar recurrence is one);
- ``"dense"``: ``f_i(s) = M_i s + c_i`` for a flattened state (linear
  filters, linear ODE steps);
- ``"log"``: ``f_i(s)_j = log sum_k exp(M_i[j, k] + s_k)``, linear in the
  log semiring (the forward recursion of a hidden Markov model).

`run_recurrence` reads the coefficients of every step at once from the
compiled step function with `torch.func` (a forward derivative is exact
for an affine map; a log map is read at the log basis vectors), composes
them by `blocked_scan`, and applies the prefixes to the initial state.
Gradients flow through the coefficients and every composition by autograd.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Literal, cast

import torch
from torch.func import jacfwd, jvp, vmap

from quivers.qiec._models import QiecModel
from quivers.qiec.axes import product_components
from quivers.qiec.canonical import tensor_shape
from quivers.qiec.terms import (
    Comprehension,
    Gather,
    LetValue,
    LiteralValue,
    Local,
    PrimitiveApplication,
    Projection,
    Reduction,
    TensorValue,
    TupleValue,
    Value,
    Var,
)
from quivers.qiec.types import REAL

__all__ = [
    "RecurrenceKind",
    "blocked_scan",
    "recurrence_kind",
    "run_recurrence",
    "scan_pays",
]

type RecurrenceKind = Literal["diagonal", "dense", "log"]
"""The associative family a step's maps belong to."""

type _Class = Literal["constant", "diagonal", "dense", "log"]
"""How a subterm depends on the state."""

#: The classes of a subterm that reads the state.
_MOVING: frozenset[_Class] = frozenset({"diagonal", "dense", "log"})

type _Map = tuple[torch.Tensor, torch.Tensor]
"""A map of a family: the coefficients, and the offsets (unused for ``log``)."""

#: Seconds of interpreter overhead per torch call, and per scalar
#: multiply-add of a batched kernel, in the model that chooses between a
#: sequential loop and a blocked scan. The exponential and logarithm of the
#: log family cost about ten multiply-adds.
CALL_SECONDS = 4e-6
FLOP_SECONDS = 1e-9
_LOG_FLOPS = 10.0

#: Torch calls a blocked scan makes per composition and per application, and
#: once to read the coefficients.
_CALLS_PER_COMPOSE = 3
_FIXED_CALLS = 40


def _reads(value: object, names: frozenset[str]) -> bool:
    """Whether a term reads any of some locals.

    Parameters
    ----------
    value : object
        The term.
    names : frozenset[str]
        The locals' names.

    Returns
    -------
    bool
        True when a ``Var`` of one of them occurs in it.
    """
    pending: list[object] = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, Var):
            if item.local.name in names:
                return True
        elif isinstance(item, tuple):
            pending.extend(item)
        elif isinstance(item, QiecModel):
            pending.extend(getattr(item, name) for name in type(item).__field_specs__)
    return False


def _rank(value: Value) -> int | None:
    """The rank of a real term, from the type it records.

    Parameters
    ----------
    value : Value
        The term.

    Returns
    -------
    int | None
        Its rank, or ``None`` when it is not a real number or tensor.
    """
    type_ = (
        value.local.type
        if isinstance(value, Var)
        else value.type
        if isinstance(value, LiteralValue)
        else getattr(value, "result_type", None)
    )
    if type_ == REAL:
        return 0
    split = tensor_shape(type_) if type_ is not None else None
    if split is not None and split[0] == REAL:
        return len(split[1])
    return None


class _Classifier:
    """Classifies the subterms of a step by how they depend on the state.

    Parameters
    ----------
    state : Local
        The loop's state.
    log : bool
        Whether to classify in the log semiring rather than the real one.
    """

    def __init__(self, state: Local, log: bool) -> None:
        self.state = state
        self.rank = _rank(Var(local=state))
        self.log = log
        self.env: dict[str, _Class] = {state.name: "log" if log else "diagonal"}
        self.tuples: dict[str, tuple[_Class | None, ...]] = {}

    def stateful(self) -> frozenset[str]:
        """The names of the locals that depend on the state.

        Returns
        -------
        frozenset[str]
            The names.
        """
        return frozenset(name for name, held in self.env.items() if held != "constant")

    def of(self, value: Value) -> _Class | None:
        """Classify a subterm.

        Parameters
        ----------
        value : Value
            The subterm.

        Returns
        -------
        _Class | None
            ``"constant"`` when it does not read the state, the family it
            is a map of the state in otherwise, ``None`` when it is none.
        """
        if not _reads(value, self.stateful()):
            return "constant"
        if isinstance(value, Var):
            return self.env.get(value.local.name, "constant")
        if isinstance(value, Projection):
            items = self.components(value.value)
            if items is None or not 0 <= value.position < len(items):
                return None
            return items[value.position]
        if isinstance(value, LetValue):
            saved = dict(self.env), dict(self.tuples)
            try:
                for binding in value.bindings:
                    name = binding.binder.name
                    if isinstance(binding.value, TupleValue):
                        items = self.components(binding.value)
                        if items is None:
                            return None
                        self.tuples[name] = items
                        moving: list[_Class] = [
                            held for held in items if held in _MOVING
                        ]
                        self.env[name] = moving[0] if moving else "constant"
                        continue
                    held = self.of(binding.value)
                    if held is None:
                        return None
                    self.env[name] = held
                return self.of(value.body)
            finally:
                self.env, self.tuples = saved
        if self.log:
            return self.log_of(value)
        return self.real_of(value)

    def real_of(self, value: Value) -> _Class | None:
        """Classify a state-reading subterm in the real semiring.

        Parameters
        ----------
        value : Value
            The subterm.

        Returns
        -------
        _Class | None
            ``"diagonal"`` for an elementwise affine map that keeps the
            state's shape, ``"dense"`` for another affine map, ``None``
            when it is not affine.
        """
        if isinstance(value, PrimitiveApplication):
            read = [self.of(argument) for argument in value.arguments]
            classes = [held for held in read if held is not None]
            if len(classes) != len(read):
                return None
            moving: list[_Class] = [held for held in classes if held in _MOVING]
            if value.name in {"add_real", "sub_real", "neg_real"}:
                return self.joined(value, moving)
            if value.name == "mul_real" and len(moving) == 1:
                return self.joined(value, moving)
            if value.name == "div_real" and classes[1] == "constant":
                return self.joined(value, moving)
            return None
        if isinstance(value, Gather):
            if self.item(value.index) != "constant":
                return None
            return None if self.item(value.value) is None else "dense"
        if isinstance(value, Comprehension):
            inner = self.of(value.body)
            return None if inner is None else "dense"
        if isinstance(value, Reduction):
            if value.operator not in {"sum", "mean"}:
                return None
            return None if self.item(value.value) is None else "dense"
        if isinstance(value, TensorValue):
            classes = [self.item(item) for item in value.items]
            return None if any(held is None for held in classes) else "dense"
        return None

    def components(self, value: object) -> tuple[_Class | None, ...] | None:
        """Classify the components of a tuple term.

        Parameters
        ----------
        value : object
            A tuple, or a local bound to one in the step; anything else,
            literal data included, is not a tuple the step builds.

        Returns
        -------
        tuple[_Class | None, ...] | None
            The class of each component, or ``None`` when the term is not
            a tuple the step builds.
        """
        if isinstance(value, TupleValue):
            return tuple(self.item(item) for item in value.items)
        if isinstance(value, Var):
            return self.tuples.get(value.local.name)
        return None

    def item(self, item: object) -> _Class | None:
        """Classify an item of a tensor term.

        Parameters
        ----------
        item : object
            The item: a term, or literal data, which reads nothing.

        Returns
        -------
        _Class | None
            As `of` classifies a term; ``"constant"`` for literal data.
        """
        if isinstance(item, QiecModel):
            return self.of(cast(Value, item))
        return "constant"

    def joined(self, value: PrimitiveApplication, moving: list[_Class]) -> _Class:
        """The family of an arithmetic step on affine operands.

        Parameters
        ----------
        value : PrimitiveApplication
            The application.
        moving : list[_Class]
            The classes of its operands that read the state.

        Returns
        -------
        _Class
            ``"diagonal"`` when every such operand is diagonal and the
            result keeps the state's rank, ``"dense"`` otherwise.
        """
        if all(held == "diagonal" for held in moving) and _rank(value) == self.rank:
            return "diagonal"
        return "dense"

    def log_of(self, value: Value) -> _Class | None:
        """Classify a state-reading subterm in the log semiring.

        Parameters
        ----------
        value : Value
            The subterm.

        Returns
        -------
        _Class | None
            ``"log"`` when its exponential is a nonnegative linear map of
            the state's exponential, ``None`` otherwise.
        """
        if isinstance(value, PrimitiveApplication):
            read = [self.of(argument) for argument in value.arguments]
            classes = [held for held in read if held is not None]
            if len(classes) != len(read):
                return None
            if value.name == "add_real" and sorted(classes) == ["constant", "log"]:
                return "log"
            if value.name == "sub_real" and classes == ["log", "constant"]:
                return "log"
            return None
        if isinstance(value, Reduction):
            if value.operator != "logsumexp":
                return None
            return "log" if self.item(value.value) == "log" else None
        if isinstance(value, Comprehension):
            return "log" if self.of(value.body) == "log" else None
        if isinstance(value, Gather):
            if self.item(value.index) != "constant":
                return None
            return "log" if self.item(value.value) == "log" else None
        if isinstance(value, TensorValue):
            classes = [self.item(item) for item in value.items]
            return "log" if all(held == "log" for held in classes) else None
        return None


def recurrence_kind(body: Value, state: Local) -> RecurrenceKind | None:
    """The associative family a loop's step is a map of the state in.

    Parameters
    ----------
    body : Value
        The step: the next state, reading the state and the index.
    state : Local
        The state, a real number or tensor.

    Returns
    -------
    RecurrenceKind | None
        The family, or ``None`` when the step is in none of them (it is
        not affine in the state, or not linear in the log semiring).
    """
    if _rank(Var(local=state)) is None or _rank(body) != _rank(Var(local=state)):
        return None
    real = _Classifier(state, log=False).of(body)
    if real in {"diagonal", "dense"}:
        return "diagonal" if real == "diagonal" else "dense"
    if _Classifier(state, log=True).of(body) == "log":
        return "log"
    return None


def diagonal_affine_field(body: Value, argument: Local) -> bool:
    """Recognize an affine field in the rank-one state of ``(time, state)``."""
    parts = product_components(argument.type)
    if parts is None or len(parts) != 2 or parts[0] != REAL:
        return False
    state = Local(name=argument.name, type=parts[1])
    classifier = _Classifier(state, log=False)
    if classifier.rank != 1 or _rank(body) != 1:
        return False
    classifier.tuples[argument.name] = ("constant", "diagonal")
    return classifier.of(body) in {"constant", "diagonal"}


def scan_pays(
    kind: RecurrenceKind, extent: int, size: int, step_calls: int, collect: bool
) -> bool:
    """Whether a blocked scan is expected to beat the sequential loop.

    Parameters
    ----------
    kind : RecurrenceKind
        The family.
    extent : int
        The number of steps.
    size : int
        The number of entries of the state.
    step_calls : int
        The torch calls one step of the sequential loop makes.
    collect : bool
        Whether every state is kept (a scan) or only the last (a fold).

    Returns
    -------
    bool
        True when the modelled time of the scan is below the loop's.
    """
    sequential = extent * step_calls * CALL_SECONDS
    if collect:
        rounds = 2 * math.isqrt(max(extent - 1, 0)) + 2
    else:
        rounds = max(extent - 1, 1).bit_length()
    work = {
        "diagonal": 3.0 * size,
        "dense": 2.0 * size**3,
        "log": _LOG_FLOPS * size**3,
    }[kind]
    blocked = (rounds * _CALLS_PER_COMPOSE + _FIXED_CALLS) * CALL_SECONDS + (
        2 if collect else 1
    ) * extent * work * FLOP_SECONDS
    return blocked < sequential


def _compose(kind: RecurrenceKind, later: _Map, earlier: _Map) -> _Map:
    """The map ``later o earlier``, batched over leading axes.

    Parameters
    ----------
    kind : RecurrenceKind
        The family.
    later, earlier : _Map
        The maps.

    Returns
    -------
    _Map
        The composition.
    """
    (a2, c2), (a1, c1) = later, earlier
    if kind == "diagonal":
        return a2 * a1, torch.addcmul(c2, a2, c1)
    if kind == "dense":
        return a2 @ a1, (a2 @ c1.unsqueeze(-1)).squeeze(-1) + c2
    return torch.logsumexp(a2.unsqueeze(-1) + a1.unsqueeze(-3), -2), c2


def _apply(kind: RecurrenceKind, map_: _Map, state: torch.Tensor) -> torch.Tensor:
    """A map applied to flattened states, batched over leading axes.

    Parameters
    ----------
    kind : RecurrenceKind
        The family.
    map_ : _Map
        The map.
    state : torch.Tensor
        The states, the last axis the flattened state.

    Returns
    -------
    torch.Tensor
        The images.
    """
    a, c = map_
    if kind == "diagonal":
        return torch.addcmul(c, a, state)
    if kind == "dense":
        return (a @ state.unsqueeze(-1)).squeeze(-1) + c
    return torch.logsumexp(a + state.unsqueeze(-2), -1)


def _identity(kind: RecurrenceKind, like: _Map, count: int) -> _Map:
    """``count`` identity maps of the family, shaped like one map.

    Parameters
    ----------
    kind : RecurrenceKind
        The family.
    like : _Map
        A batch of maps whose per-map shapes the identities take.
    count : int
        How many.

    Returns
    -------
    _Map
        The identities.
    """
    a, c = like
    size = int(c.shape[-1])
    if kind == "diagonal":
        return a.new_ones((count, size)), c.new_zeros((count, size))
    eye = torch.eye(size, dtype=a.dtype, device=a.device).expand(count, size, size)
    if kind == "dense":
        return eye, c.new_zeros((count, size))
    log_eye = torch.where(eye > 0, 0.0, -math.inf).to(a.dtype)
    return log_eye, c.new_zeros((count, size))


def blocked_scan(
    kind: RecurrenceKind, maps: _Map, initial: torch.Tensor, collect: bool
) -> torch.Tensor:
    """Apply the prefix compositions of a sequence of maps to a state.

    For a fold, the maps are composed pairwise, ``log2`` of their number
    of rounds, and the whole composition is applied. For a scan, the
    ``T`` maps are cut into about ``sqrt(T)`` blocks of about ``sqrt(T)``
    maps: the prefix compositions within every block are formed together,
    one batched composition per position; the states at the block starts
    are carried from block to block; and every prefix is applied to its
    block's start at once.

    Parameters
    ----------
    kind : RecurrenceKind
        The family.
    maps : _Map
        The maps in order, a leading axis over the steps.
    initial : torch.Tensor
        The flattened initial state.
    collect : bool
        Whether to return every state rather than the last.

    Returns
    -------
    torch.Tensor
        The last state, or the states after every step along a leading
        axis, flattened.
    """
    count = int(maps[1].shape[0])
    if not collect:
        a, c = maps
        while int(c.shape[0]) > 1:
            odd = int(c.shape[0]) % 2
            pairs = int(c.shape[0]) // 2
            earlier = (a[: 2 * pairs : 2], c[: 2 * pairs : 2])
            later = (a[1 : 2 * pairs : 2], c[1 : 2 * pairs : 2])
            ca, cc = _compose(kind, later, earlier)
            if odd:
                ca = torch.cat((ca, a[-1:]))
                cc = torch.cat((cc, c[-1:]))
            a, c = ca, cc
        return _apply(kind, (a[0], c[0]), initial)
    length = max(1, math.isqrt(count - 1) + 1)
    blocks = -(-count // length)
    padding = blocks * length - count
    a, c = maps
    if padding:
        pa, pc = _identity(kind, maps, padding)
        a = torch.cat((a, pa))
        c = torch.cat((c, pc))
    a = a.reshape(blocks, length, *a.shape[1:])
    c = c.reshape(blocks, length, *c.shape[1:])
    prefix_a = [a[:, 0]]
    prefix_c = [c[:, 0]]
    for position in range(1, length):
        na, nc = _compose(
            kind, (a[:, position], c[:, position]), (prefix_a[-1], prefix_c[-1])
        )
        prefix_a.append(na)
        prefix_c.append(nc)
    pa = torch.stack(prefix_a, 1)
    pc = torch.stack(prefix_c, 1)
    starts = [initial]
    for block in range(1, blocks):
        starts.append(_apply(kind, (pa[block - 1, -1], pc[block - 1, -1]), starts[-1]))
    begin = torch.stack(starts).unsqueeze(1)
    states = _apply(kind, (pa, pc), begin)
    return states.reshape(blocks * length, -1)[:count]


def constant_scalar_fold(
    initial: torch.Tensor, weight: torch.Tensor | float, offsets: torch.Tensor
) -> torch.Tensor:
    """Fold the checked steps ``state -> weight * state + offsets[i]``.

    Parameters
    ----------
    initial
        The initial scalar.
    weight
        The multiplier shared by every step.
    offsets
        The offsets in iteration order.

    Returns
    -------
    torch.Tensor
        The final scalar, with gradients to the initial value, weight,
        and offsets.
    """
    multiplier = (
        weight if isinstance(weight, torch.Tensor) else offsets.new_tensor(weight)
    )
    maps = (multiplier.expand_as(offsets).unsqueeze(-1), offsets.unsqueeze(-1))
    return blocked_scan("diagonal", maps, initial.reshape(1), collect=False).reshape(
        initial.shape
    )


def diagonal_maps(
    step: Callable[..., torch.Tensor],
    zero: torch.Tensor,
    wholes: tuple[torch.Tensor, ...],
) -> _Map:
    """Read each diagonal affine map's slope and intercept with a JVP."""

    def tangent(*inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pair = jvp(
            lambda state: step(state, *inputs), (zero,), (torch.ones_like(zero),)
        )
        return cast(torch.Tensor, pair[1]), cast(torch.Tensor, pair[0])

    return vmap(tangent)(*wholes)


def run_recurrence(
    kind: RecurrenceKind,
    step: Callable[..., torch.Tensor],
    initial: torch.Tensor,
    wholes: tuple[torch.Tensor, ...],
    collect: bool,
) -> torch.Tensor:
    """Run a loop whose step is a map of a family, by a blocked scan.

    Parameters
    ----------
    kind : RecurrenceKind
        The family `recurrence_kind` found.
    step : Callable[..., torch.Tensor]
        The compiled step: the next state from the state and one slice of
        each tensor in ``wholes``.
    initial : torch.Tensor
        The initial state.
    wholes : tuple[torch.Tensor, ...]
        The step's per-step inputs, a leading axis over the steps.
    collect : bool
        Whether to return every state rather than the last.

    Returns
    -------
    torch.Tensor
        The last state, or the states after every step along a new
        leading axis, as the sequential loop returns them.
    """
    shape = initial.shape
    size = initial.numel()

    def flat(state: torch.Tensor, *inputs: torch.Tensor) -> torch.Tensor:
        """Evaluate one affine scan step on flattened state.

        Parameters
        ----------
        state : torch.Tensor
            The flat state vector.
        *inputs : torch.Tensor
            The non-state arguments for the current step.

        Returns
        -------
        torch.Tensor
            The step output flattened to one state vector.
        """
        return step(state.reshape(shape), *inputs).reshape(size)

    zero = initial.new_zeros(size)
    batched: Mapping[str, tuple[int | None, ...]] = {
        "step": (None, *(0 for _ in wholes)),
        "inputs": tuple(0 for _ in wholes),
    }
    if kind == "diagonal":
        maps = diagonal_maps(flat, zero, wholes)
    elif kind == "dense":
        a = vmap(jacfwd(flat), in_dims=batched["step"])(zero, *wholes)
        c = vmap(flat, in_dims=batched["step"])(zero, *wholes)
        maps = (a, c)
    else:
        eye = torch.eye(size, dtype=initial.dtype, device=initial.device)
        basis = torch.where(eye > 0, 0.0, -math.inf).to(initial.dtype)
        columns = vmap(
            vmap(flat, in_dims=(0, *(None for _ in wholes))),
            in_dims=batched["step"],
        )(basis, *wholes)
        maps = (columns.transpose(-1, -2), zero.expand(int(columns.shape[0]), size))
    result = blocked_scan(kind, maps, initial.reshape(size), collect)
    if collect:
        return result.reshape(-1, *shape)
    return result.reshape(shape)
