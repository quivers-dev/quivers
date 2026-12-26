"""Traced graphs: a Python function of tensors compiled to straight-line torch calls.

A compiled QVR path (a prepared log joint, a forward run, an inference
step) is a Python function whose work at call time is mostly Python: it
walks instructions, builds environments, constructs distribution objects,
checks shapes and supports. For one layout of its arguments every one of
those decisions comes out the same way, except the decisions read from
tensor data. `GraphCache.call` runs the function once per cache key under
a recorder and generates a Python function that makes only the torch calls
the run made, in the same order, on the same arguments: a straight-line
graph. Later calls with the same key run the graph.

The recorder works at the level of the torch API (a
`torch.overrides.TorchFunctionMode`), so each recorded call replays the
same public function, with its own autograd formula, and gradients of the
replay are the gradients of the original run. Three things keep the replay
exact:

1. **Guards.** Every value the run read from tensor data into Python
   (``bool(t)``, ``t.item()``, ``t.tolist()``, ``int(t)``, ``float(t)``,
   a tensor's text) is recorded with the value it had. The graph computes
   the same reads and compares them with the recorded values; when one
   differs, the run would have taken another path, and the call runs the
   function itself instead, which takes that path, raises the error it
   raises, or returns what it returns. So a support check, a positive
   definiteness check, or a branch on data costs one comparison and stays
   exact. A shape that depends on data (``nonzero``, boolean masks) is
   guarded the same way.
2. **Opaque calls.** A ``torch.autograd.Function`` is recorded as one call
   of its ``apply``, so its own backward is kept; the calls inside it are
   not recorded. Grad-mode switches are recorded as calls. A random draw is
   recorded with its generator, so every replay draws afresh.
3. **Provenance.** A tensor the run used that neither is an argument nor
   came out of a recorded call is a constant the graph holds by reference
   (a parameter, a buffer, a stored literal): in-place updates of it are
   seen by the replay. A tensor made by an operation the recorder did not
   see (inside the C++ of a call whose output it is not, or through
   NumPy) cannot be traced by this recorder. For refused keys,
   `RefusedRuns` can replay the underlying ATen operations of a mapped
   run when the call does not need gradients.

An operation that raises when the graph replays it also hands the call to
the function, which raises the same error or returns the right value.
"""

from __future__ import annotations

import cmath
import math
import re
import threading
import weakref
from collections import Counter
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from itertools import groupby
from typing import TYPE_CHECKING, Protocol, TypeVar, cast

import torch
import torch.utils._pytree as pytree
from torch._ops import OpOverload
from torch._C._functorch import is_functorch_wrapped_tensor
from torch.autograd.function import Function
from torch.distributions import constraints
from torch.overrides import TorchFunctionMode, _get_current_function_mode
from torch.utils._python_dispatch import (
    TorchDispatchMode,
    _get_current_dispatch_mode_stack,
)

from quivers._aten_graph import RefusedRuns
from quivers._lazy import lazy_module

if TYPE_CHECKING:
    from quivers.core import signal as _signal
else:
    _signal = lazy_module("quivers.core.signal")

T = TypeVar("T")

type Leaf = torch.Tensor | int | float | bool | str | None | torch.dtype | torch.device
"""A value a traced function takes or returns at a leaf of its arguments."""

type ReplayLayout = tuple[tuple[int, ...] | torch.layout, bool]
"""The strides or non-strided layout of a tensor and its gradient flag."""

type Layout = tuple[tuple[int, ...], torch.dtype, torch.device, ReplayLayout]
"""The shape, dtype, device, storage layout, and gradient flag of a tensor."""


class TraceRefused(Exception):
    """A run that cannot be recorded as a straight-line graph.

    Parameters
    ----------
    reason : str
        Why, for the record a cache keeps with the key.
    """

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class _GuardFailed(Exception):
    """A replay read a value from tensor data that differs from the trace's."""


class _Diverged(Exception):
    """A run takes another path than the one a graph recorded."""


#: Calls that read tensor data into Python: their results become guards.
_GUARDS: frozenset[Callable[..., object]] = frozenset(
    {
        torch.Tensor.__bool__,
        torch.equal,
        torch.Tensor.item,
        torch.Tensor.tolist,
        torch.Tensor.__int__,
        torch.Tensor.__float__,
        torch.Tensor.__index__,
        torch.Tensor.__repr__,
        torch.Tensor.__str__,
        torch.Tensor.__format__,
        torch.Tensor.__complex__,
    }
)

# The public bindings of the stock overloads in a mapped draw accept the
# dispatched arguments directly. Keep an explicit overload list because
# names shared by several overloads need not have the same calling convention.
_DRAW_BINDINGS: dict[OpOverload, Callable[..., object]] = {
    torch.ops.aten.empty.memory_format: torch.empty,
    torch.ops.aten.detach.default: torch.Tensor.detach,
    torch.ops.aten.squeeze_.dims: torch.Tensor.squeeze_,
    torch.ops.aten.normal_.default: torch.Tensor.normal_,
    torch.ops.aten.abs.default: torch.abs,
    torch.ops.aten.count_nonzero.default: torch.count_nonzero,
    torch.ops.aten.amin.default: torch.amin,
    torch.ops.aten.mm.default: torch.mm,
    torch.ops.aten.equal.default: torch.equal,
    torch.ops.aten.gt.Tensor: torch.gt,
    torch.ops.aten.unsqueeze.default: torch.unsqueeze,
    torch.ops.aten.squeeze.dims: torch.squeeze,
    torch.ops.aten.view.default: torch.Tensor.view,
    torch.ops.aten.expand.default: torch.Tensor.expand,
    torch.ops.aten.permute.default: torch.permute,
    torch.ops.aten.transpose.int: torch.transpose,
    torch.ops.aten.add.Tensor: torch.add,
    torch.ops.aten.add.out: torch.add,
    torch.ops.aten.mul_.Tensor: torch.Tensor.mul_,
}


#: Calls that leave tensor data for another library; a run using them is
#: not recorded.
_EXITS: frozenset[Callable[..., object]] = frozenset(
    {torch.Tensor.numpy, torch.Tensor.__array__, torch.Tensor.__iter__}
)

#: Calls that return no tensor but change state the run's later calls read.
_EFFECTS: frozenset[Callable[..., object]] = frozenset(
    {
        torch.Tensor.__setitem__,
        torch._C._set_grad_enabled,
        torch.Tensor.backward,
        torch.Tensor.requires_grad_,
    }
)


def _apply_function(
    function: type[Function], *args: object, **kwargs: object
) -> object:
    """Apply a ``torch.autograd.Function``, as a recorded call replays it.

    Parameters
    ----------
    function : type[Function]
        The function class.
    *args : object
        Its arguments.
    **kwargs : object
        Its keyword arguments.

    Returns
    -------
    object
        What ``function.apply`` returns.
    """
    return function.apply(*args, **kwargs)


def _literal(value: object) -> str | None:
    """The source text of a value the generated code can spell, if it can.

    Parameters
    ----------
    value : object
        The value.

    Returns
    -------
    str | None
        Its text, or ``None`` when the code refers to it by name.
    """
    if value is None or value is Ellipsis or isinstance(value, bool | str):
        return repr(value)
    if isinstance(value, int):
        return repr(value)
    if isinstance(value, float):
        return repr(value) if math.isfinite(value) else None
    if isinstance(value, slice):
        parts = [_literal(value.start), _literal(value.stop), _literal(value.step)]
        if any(part is None for part in parts):
            return None
        return f"slice({', '.join(cast(list[str], parts))})"
    if type(value) is torch.Size:
        return f"_Size({list(value)!r})"
    if type(value) in (tuple, list):
        items = [_literal(item) for item in cast(tuple[object, ...], value)]
        if any(item is None for item in items):
            return None
        text = ", ".join(cast(list[str], items))
        if isinstance(value, tuple):
            return f"({text},)" if len(items) == 1 else f"({text})"
        return f"[{text}]"
    return None


class _Line:
    """One line of a generated graph.

    Parameters
    ----------
    target : str | None
        The name the line binds, if any.
    code : str
        The line's source.
    uses : set[str]
        The names it reads.
    effect : bool
        Whether it changes state other lines read, so it is kept even
        when nothing reads its target.

    Attributes
    ----------
    memories : frozenset[int]
        The memory its tensor results read.
    writes : int | None
        The memory it updates in place, if any.
    updates : bool
        Whether its only effect is that update: it draws nothing and
        changes no autograd state.
    autograd : bool
        Whether it changes autograd state of tensors (a backward pass,
        or marking a tensor to carry gradients).
    identity : str | None
        The name of the operand the line's call returns unchanged, when
        the call is an exact identity on it (see `_identity_operand`).
    drawn : bool
        Whether its effect is a draw from a generator.
    row : bool
        Whether its call views a scalar as one row, shape ``(1,)``.
    graded : bool
        Whether its one tensor result carries a gradient.
    """

    __slots__ = (
        "target",
        "code",
        "uses",
        "effect",
        "memories",
        "writes",
        "updates",
        "autograd",
        "identity",
        "drawn",
        "row",
        "graded",
    )

    def __init__(
        self, target: str | None, code: str, uses: set[str], effect: bool
    ) -> None:
        self.target = target
        self.code = code
        self.uses = uses
        self.effect = effect
        self.memories: frozenset[int] = frozenset()
        self.writes: int | None = None
        self.updates = False
        self.autograd = False
        self.identity: str | None = None
        self.drawn = False
        self.row = False
        self.graded = False


def _base(name: str) -> str:
    """The bound name an expression of the generated code reads.

    Parameters
    ----------
    name : str
        A name, an item of one (``r3[0]``), or an attribute (``v2.shape``).

    Returns
    -------
    str
        The name.
    """
    return name.split("[", 1)[0].split(".", 1)[0]


def _in_place(func: Callable[..., object], kwargs: Mapping[str, object]) -> bool:
    """Whether a call updates one of its arguments.

    Parameters
    ----------
    func : Callable[..., object]
        The callee.
    kwargs : Mapping[str, object]
        Its keyword arguments.

    Returns
    -------
    bool
        True for in-place tensor methods (``add_``, ``__iadd__``),
        operations whose schema mutates an argument, and calls writing
        to ``out``.
    """
    if isinstance(func, OpOverload):
        return func._schema.is_mutable
    name = getattr(func, "__name__", "")
    return (
        "out" in kwargs
        or (name.endswith("_") and not name.startswith("_"))
        or name in _AUGMENTED
    )


#: Calls that return their argument itself whenever the dtype and device
#: a key fixes need no conversion.
_IDENTITIES: frozenset[Callable[..., object]] = frozenset(
    {
        torch.Tensor.to,
        torch.Tensor.type_as,
        torch.Tensor.resolve_conj,
        torch.Tensor.resolve_neg,
        torch.as_tensor,
    }
)


#: The augmented assignment operators, which update their left operand.
_AUGMENTED = frozenset(
    {
        "__iadd__",
        "__isub__",
        "__imul__",
        "__imatmul__",
        "__itruediv__",
        "__ifloordiv__",
        "__imod__",
        "__ipow__",
        "__iand__",
        "__ior__",
        "__ixor__",
        "__ilshift__",
        "__irshift__",
    }
)


def _live(lines: Sequence[_Line], roots: set[str]) -> list[_Line]:
    """The lines a graph's results and effects need.

    Parameters
    ----------
    lines : Sequence[_Line]
        The recorded lines, in order.
    roots : set[str]
        The names the graph's result and guards read.

    Returns
    -------
    list[_Line]
        The lines that bind a needed name or have an effect, in order.
    """
    needed = set(roots)
    kept: list[_Line] = []
    for line in reversed(lines):
        if line.effect or (line.target is not None and line.target in needed):
            needed |= line.uses
            kept.append(line)
    kept.reverse()
    return kept


def _default_generator(device: torch.device) -> torch.Generator:
    """The generator a random call on a device draws from by default.

    Parameters
    ----------
    device : torch.device
        The device.

    Returns
    -------
    torch.Generator
        Its default generator.

    Raises
    ------
    TraceRefused
        For a device whose default generator a graph cannot save and
        restore.
    """
    if device.type == "cpu":
        return torch.default_generator
    if device.type == "cuda":
        index = torch.cuda.current_device() if device.index is None else device.index
        return torch.cuda.default_generators[index]
    raise TraceRefused(
        f"the run draws from the default generator of a {device.type} device"
    )


class _Recorder(TorchFunctionMode):
    """Records the torch calls of one run as lines of a generated function.

    Parameters
    ----------
    inputs : Sequence[torch.Tensor]
        The argument tensors, which the generated function takes in order.
    physical : bool
        Whether the recorded calls are the operations below transforms.
    """

    def __init__(self, inputs: Sequence[torch.Tensor], physical: bool) -> None:
        super().__init__()
        self.physical = physical
        self.lines: list[_Line] = []
        self.uses: set[str] = set()
        self.folded: dict[int, torch.Tensor] = {}
        self.recipes: dict[
            int,
            tuple[Callable[..., object], Sequence[object], Mapping[str, object], str],
        ] = {}
        self.facts: dict[int, tuple[str, torch.Tensor]] = {}
        self.origins: dict[int, torch.Tensor] = {}
        self.factorization_errors: dict[int, Callable[[], Exception]] = {}
        self.pieces: dict[int, list[tuple[int, int, torch.Tensor]]] = {}
        self.written: dict[
            tuple[object, ...] | None, tuple[str, torch.Size, torch.Tensor]
        ] = {}
        self.seeded = False
        self.generators: dict[int, torch.Generator] = {}
        self.names: dict[int, str] = {}
        self.namespace: dict[str, object] = {
            "_GuardFailed": _GuardFailed,
            "_Size": torch.Size,
        }
        self.keep: list[object] = []
        self.constants: dict[int, str] = {}
        self.guards: list[tuple[str, object]] = []
        self.truths: list[tuple[str, bool, bool]] = []
        self.read_at: dict[str, int] = {}
        self.produced: dict[int, torch.Tensor] = {}
        # Only live tensors can escape an opaque call into a recorded call.
        self.opaque_produced: weakref.WeakValueDictionary[int, torch.Tensor] = (
            weakref.WeakValueDictionary()
        )
        self.opaque = 0
        self.dynamic = False
        self.refusal: str | None = None
        self.count = 0
        for position, tensor in enumerate(inputs):
            self.names[id(tensor)] = f"a{position}"
            self.keep.append(tensor)

    def fresh(self, prefix: str) -> str:
        """A new name in the generated code.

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
            The constant, held by reference.

        Returns
        -------
        str
            Its name.
        """
        name = self.constants.get(id(value))
        if name is None:
            name = self.fresh("k")
            self.constants[id(value)] = name
            self.namespace[name] = value
            self.keep.append(value)
        return name

    def text(self, value: object) -> str:
        """The source text of an argument of a recorded call.

        Parameters
        ----------
        value : object
            The argument.

        Returns
        -------
        str
            A name or a literal.

        Raises
        ------
        TraceRefused
            If the argument is a tensor made by an operation the recorder
            did not see.
        """
        if isinstance(value, torch.Tensor):
            name = self.names.get(id(value))
            if name is not None:
                self.uses.add(_base(name))
                return name
            if id(value) in self.folded:
                return self.constant(value)
            if is_functorch_wrapped_tensor(value):
                raise TraceRefused(
                    "the run maps a function over positions (torch.func), whose "
                    "batched tensors a graph of torch calls cannot replay"
                )
            if id(value) in self.produced or id(value) in self.opaque_produced:
                raise TraceRefused(
                    "a tensor made by an operation outside the recorded calls is "
                    "used by a later call"
                )
            # A tensor the graph holds but does not own, which may change.
            self.uses.add(_HELD)
            return self.constant(value)
        if type(value) is torch.Size:
            return f"_Size({list(value)!r})"
        if type(value) in (tuple, list) or type(value) is dict:
            pass
        elif isinstance(value, tuple | list | dict) and any(
            isinstance(leaf, torch.Tensor) for leaf in pytree.tree_leaves(value)
        ):
            raise TraceRefused(
                f"a call takes tensors inside a {type(value).__name__}, which a "
                "graph cannot spell"
            )
        if type(value) in (tuple, list):
            items = [self.text(item) for item in cast(tuple[object, ...], value)]
            if isinstance(value, tuple):
                return (
                    f"({', '.join(items)},)"
                    if len(items) == 1
                    else f"({', '.join(items)})"
                )
            return f"[{', '.join(items)}]"
        if type(value) is dict:
            entries = [
                f"{self.text(key)}: {self.text(item)}" for key, item in value.items()
            ]
            return "{" + ", ".join(entries) + "}"
        literal = _literal(value)
        return literal if literal is not None else self.constant(value)

    def call_text(
        self, function: object, args: Sequence[object], kwargs: Mapping[str, object]
    ) -> str:
        """The source text of a call.

        Parameters
        ----------
        function : object
            The callee.
        args : Sequence[object]
            Its arguments.
        kwargs : Mapping[str, object]
            Its keyword arguments.

        Returns
        -------
        str
            ``f(a, b, k=c)``.
        """
        parts = [self.text(arg) for arg in args]
        parts += [f"{key}={self.text(value)}" for key, value in kwargs.items()]
        if (
            self.physical
            and type(function) is OpOverload
            and function._schema.name.startswith("aten::")
            and getattr(function, "_pyobj_dispatcher", False) is None
        ):
            # A vanilla overload's Python entry calls the same dispatcher
            # binding. Keep the wrapper when an overload has a Python
            # dispatcher or this PyTorch version does not expose the flag.
            direct = getattr(function, "_op", None)
            if (
                self.generators
                and function in _DRAW_BINDINGS
                and (
                    not kwargs
                    or (
                        function is torch.ops.aten.empty.memory_format
                        and kwargs.keys() <= {"dtype", "device", "pin_memory"}
                    )
                    or (function is torch.ops.aten.add.out and kwargs.keys() == {"out"})
                )
            ):
                direct = _DRAW_BINDINGS[function]
            elif (
                self.generators
                and function is torch.ops.aten.randn.default
                and len(args) == 1
                and kwargs.keys() == {"dtype", "device", "pin_memory"}
                and kwargs["dtype"] in (torch.float32, torch.float64)
                and kwargs["device"] == torch.device("cpu")
                and kwargs["pin_memory"] is False
            ):
                # Keep the dispatched factory whenever dtype or device
                # would have to be inferred again at replay time.
                direct = torch.randn
            if callable(direct):
                function = direct
        return f"{self.constant(function)}({', '.join(parts)})"

    def fact(self, value: torch.Tensor) -> str | None:
        """The retained fact about a tensor whose memory has not changed.

        Parameters
        ----------
        value : torch.Tensor
            The tensor.

        Returns
        -------
        str or None
            The known fact, if any.
        """
        held = self.facts.get(id(value))
        return held[0] if held is not None else None

    def note_facts(
        self,
        func: Callable[..., object],
        args: Sequence[object],
        kwargs: Mapping[str, object],
        result: object,
    ) -> None:
        """Note what a call's result is known to satisfy.

        Parameters
        ----------
        func : Callable[..., object]
            The callee.
        args : Sequence[object]
            Its arguments.
        kwargs : Mapping[str, object]
            Its keyword arguments.
        result : object
            What it returned.
        """
        produced = _PRODUCES.get(func)
        if produced is not None:
            fact, holds = produced
            if holds(kwargs):
                first = result[0] if isinstance(result, tuple) else result
                if isinstance(first, torch.Tensor):
                    self.facts[id(first)] = (fact, first)
            return
        if not isinstance(result, torch.Tensor) or not args:
            return
        held = self.written.get(_layout_key(result))
        if held is not None and result.shape[-2:] == held[1]:
            self.facts[id(result)] = (held[0], result)
        if func is torch.Tensor.copy_:
            self.note_write(args)
            return
        if func is torch.cat:
            self.note_pieces(args, kwargs, result)
            return
        source = args[0]
        if func is torch.Tensor.__getitem__ and isinstance(source, torch.Tensor):
            source = self.piece(source, args[1] if len(args) > 1 else None, result)
            if source is None:
                return
        elif func not in _SAME_VALUES and func not in _KEEPS_MATRICES:
            return
        if not isinstance(source, torch.Tensor) or result.dtype != source.dtype:
            return
        if func in _KEEPS_MATRICES:
            fact = self.fact(source)
            if (
                fact is not None
                and result.dim() >= 2
                and result.shape[-2:] == source.shape[-2:]
            ):
                self.facts[id(result)] = (fact, result)
            return
        if result.numel() != source.numel():
            return
        origin = self.origins.get(id(source), source)
        self.origins[id(result)] = origin
        fact = self.fact(origin)
        if fact is not None and result.dim() >= 2 and origin.dim() >= 2:
            if result.shape[-2:] == origin.shape[-2:]:
                self.facts[id(result)] = (fact, result)

    def note_write(self, args: Sequence[object]) -> None:
        """Note the facts a copy writes into the memory it fills.

        Parameters
        ----------
        args : Sequence[object]
            The copy's arguments: the destination, then the source.
        """
        if len(args) < 2:
            return
        destination, source = args[0], args[1]
        if not isinstance(destination, torch.Tensor) or not isinstance(
            source, torch.Tensor
        ):
            return
        fact = self.fact(source)
        if (
            fact is None
            or destination.dtype != source.dtype
            or destination.dim() < 2
            or source.dim() < 2
            or destination.shape[-2:] != source.shape[-2:]
        ):
            return
        key = _layout_key(destination)
        if key is not None:
            self.written[key] = (fact, destination.shape[-2:], destination)

    def note_update(
        self,
        func: Callable[..., object],
        args: Sequence[object],
        kwargs: Mapping[str, object],
    ) -> None:
        """Note the memory the last recorded line updates in place.

        Parameters
        ----------
        func : Callable[..., object]
            The recorded call.
        args : Sequence[object]
            Its arguments.
        kwargs : Mapping[str, object]
            Its keyword arguments.
        """
        line = self.lines[-1]
        updating = _in_place(func, kwargs) or func is torch.Tensor.__setitem__
        line.writes = _written(args, kwargs) if updating else None
        line.updates = (
            line.writes is not None
            and not self.seeded
            and func not in (torch._C._set_grad_enabled, torch.Tensor.backward)
            and func is not torch.Tensor.requires_grad_
        )
        line.autograd = func in (torch.Tensor.backward, torch.Tensor.requires_grad_)
        line.drawn = self.seeded

    def forget_writes(self, target: torch.Tensor) -> None:
        """Forget the facts of memory a call is about to update.

        Parameters
        ----------
        target : torch.Tensor
            The tensor the call updates in place.
        """
        span = _span(target)
        if span is None:
            self.written.clear()
            self.facts.clear()
            return

        def disjoint(tensor: torch.Tensor) -> bool:
            """Whether the tensor has no storage in the updated span."""
            other = _span(tensor)
            return other is not None and (
                other[0] != span[0] or other[2] <= span[1] or span[2] <= other[1]
            )

        self.written = {
            key: held for key, held in self.written.items() if disjoint(held[2])
        }
        self.facts = {
            key: held for key, held in self.facts.items() if disjoint(held[1])
        }

    def note_pieces(
        self,
        args: Sequence[object],
        kwargs: Mapping[str, object],
        result: torch.Tensor,
    ) -> None:
        """Note where each row-vector piece of a concatenation lies.

        Parameters
        ----------
        args : Sequence[object]
            The concatenation's arguments.
        kwargs : Mapping[str, object]
            Its keyword arguments.
        result : torch.Tensor
            The concatenation.
        """
        tensors = args[0]
        dim = kwargs.get("dim", args[1] if len(args) > 1 else 0)
        if (
            not isinstance(tensors, list | tuple)
            or dim not in (-1, 1)
            or result.dim() != 2
        ):
            return
        pieces: list[tuple[int, int, torch.Tensor]] = []
        offset = 0
        for piece in tensors:
            if (
                not isinstance(piece, torch.Tensor)
                or piece.dim() != 2
                or piece.shape[0] != result.shape[0]
                or piece.dtype != result.dtype
            ):
                return
            pieces.append((offset, offset + int(piece.shape[1]), piece))
            offset += int(piece.shape[1])
        self.pieces[id(result)] = pieces

    def piece(
        self, whole: torch.Tensor, index: object, result: torch.Tensor
    ) -> torch.Tensor | None:
        """The concatenated piece an index of a concatenation reads back whole.

        Parameters
        ----------
        whole : torch.Tensor
            The indexed tensor.
        index : object
            The index.
        result : torch.Tensor
            What the index read.

        Returns
        -------
        torch.Tensor | None
            The piece whose values the result holds, in order, or
            ``None`` when it reads no single piece whole.
        """
        pieces = self.pieces.get(id(whole))
        if (
            pieces is None
            or not isinstance(index, tuple)
            or len(index) != 2
            or index[0] is not Ellipsis
            or not isinstance(index[1], slice)
            or index[1].step not in (None, 1)
        ):
            return None
        start, stop = index[1].start, index[1].stop
        for first, last, piece in pieces:
            if (first, last) == (start, stop) and result.shape == piece.shape:
                return piece
        return None

    def draws_from(
        self, arguments: Sequence[object], results: Sequence[object]
    ) -> None:
        """Note the generators a random call draws from.

        Parameters
        ----------
        arguments : Sequence[object]
            The leaves of the call's arguments; a generator among them is
            the one it draws from.
        results : Sequence[object]
            The leaves of its result; without a generator argument, it
            draws from the default generator of each result's device.

        Raises
        ------
        TraceRefused
            If it draws from the default generator of a device other than
            the CPU or a CUDA device.
        """
        given = [leaf for leaf in arguments if isinstance(leaf, torch.Generator)]
        if given:
            for generator in given:
                self.generators[id(generator)] = generator
            return
        for leaf in results:
            if isinstance(leaf, torch.Tensor):
                generator = _default_generator(leaf.device)
                self.generators[id(generator)] = generator

    def group(self, target: torch.Tensor) -> list[torch.Tensor]:
        """The folded tensors sharing a folded tensor's memory.

        Parameters
        ----------
        target : torch.Tensor
            A folded tensor.

        Returns
        -------
        list[torch.Tensor]
            The tensor and its folded views, in the order they were made.
        """
        memory = _memory(target)
        return [
            tensor
            for tensor in self.folded.values()
            if memory is not None and _memory(tensor) == memory
        ] or [target]

    def snapshot(self, group: Sequence[torch.Tensor]) -> dict[int, torch.Tensor]:
        """Give the graph's earlier reads of folded tensors their present values.

        Parameters
        ----------
        group : Sequence[torch.Tensor]
            Folded tensors a call is about to update.

        Returns
        -------
        dict[int, torch.Tensor]
            A copy of each tensor's present value, by the tensor's id.
        """
        copies: dict[int, torch.Tensor] = {}
        for tensor in group:
            before = tensor.detach().clone()
            self.folded[id(before)] = before
            self.keep.append(before)
            copies[id(tensor)] = before
            held = self.constants.pop(id(tensor), None)
            if held is not None:
                self.namespace[held] = before
        return copies

    def materialize(
        self, group: Sequence[torch.Tensor], copies: Mapping[int, torch.Tensor]
    ) -> None:
        """Make folded tensors values the graph computes, from their recipes.

        Parameters
        ----------
        group : Sequence[torch.Tensor]
            The folded tensors, in the order they were made.
        copies : Mapping[int, torch.Tensor]
            Their values as the graph's next call reads them, for those
            made by no recorded call.
        """
        for tensor in group:
            del self.folded[id(tensor)]
            self.uses = set()
            recipe = self.recipes.get(id(tensor))
            if recipe is None:
                expression = f"{self.constant(copies[id(tensor)])}.clone()"
            else:
                func, args, kwargs, path = recipe
                expression = self.call_text(func, args, kwargs) + path
            self.bind(tensor, expression, False)

    def refold(self, group: Sequence[torch.Tensor]) -> None:
        """Record folded tensors' values after an update of constants alone.

        Parameters
        ----------
        group : Sequence[torch.Tensor]
            The updated tensors; a tensor not made as a view of another of
            them is made, from now on, as a copy of its updated value.
        """
        members = {id(tensor) for tensor in group}
        for tensor in group:
            recipe = self.recipes.get(id(tensor))
            if recipe is not None and any(
                id(leaf) in members
                for leaf in pytree.tree_leaves((recipe[1], recipe[2]))
                if isinstance(leaf, torch.Tensor)
            ):
                continue
            after = tensor.detach().clone()
            self.folded[id(after)] = after
            self.keep.append(after)
            self.recipes[id(tensor)] = (torch.Tensor.clone, (after,), {}, "")

    def bind(self, result: object, expression: str, effect: bool) -> None:
        """Record a call's result under fresh names.

        Parameters
        ----------
        result : object
            What the call returned.
        expression : str
            The call's source text.
        effect : bool
            Whether the call changes state later calls read, so that it
            is kept when nothing reads its result.
        """
        if isinstance(result, torch.Tensor):
            name = self.fresh("v")
            self.lines.append(_Line(name, f"{name} = {expression}", self.uses, effect))
            self.lines[-1].memories = _memories([result])
            self.names[id(result)] = name
            self.keep.append(result)
            if self.dynamic:
                self.guards.append((f"{name}.shape", tuple(result.shape)))
                self.read_at[f"{name}.shape"] = len(self.lines)
            return
        name = self.fresh("r")
        self.lines.append(_Line(name, f"{name} = {expression}", self.uses, effect))
        self.lines[-1].memories = _memories(pytree.tree_leaves(result))
        leaves, _ = pytree.tree_flatten(result)
        paths = _leaf_paths(result, name)
        for leaf, path in zip(leaves, paths, strict=True):
            if isinstance(leaf, torch.Tensor):
                self.names[id(leaf)] = path
                self.keep.append(leaf)
                if self.dynamic:
                    self.guards.append((f"{path}.shape", tuple(leaf.shape)))
                    self.read_at[f"{path}.shape"] = len(self.lines)
        self.keep.append(result)

    def record(
        self,
        func: Callable[..., T],
        args: Sequence[object],
        kwargs: Mapping[str, object],
        run: Callable[[], T],
    ) -> T:
        """Run a call and record it.

        Parameters
        ----------
        func : Callable[..., T]
            The callee as the generated code calls it.
        args : Sequence[object]
            Its arguments.
        kwargs : Mapping[str, object]
            Its keyword arguments.
        run : Callable[[], T]
            Runs the call.

        Returns
        -------
        T
            What the call returns.
        """
        if self.opaque or self.refusal is not None:
            return run()
        self.dynamic = False
        self.seeded = False
        effect = func in _EFFECTS or _in_place(func, kwargs)
        updated: list[torch.Tensor] = []
        copies: dict[int, torch.Tensor] = {}
        if (
            effect
            and args
            and isinstance(args[0], torch.Tensor)
            and id(args[0]) in self.folded
        ):
            updated = self.group(args[0])
            copies = self.snapshot(updated)
        result = run()
        if updated:
            arguments = pytree.tree_leaves((args, kwargs))
            if (
                func not in (torch.Tensor.requires_grad_, torch.Tensor.backward)
                and not self.seeded
                and all(
                    id(leaf) in self.folded
                    for leaf in arguments
                    if isinstance(leaf, torch.Tensor)
                )
            ):
                # An update of constants by constants: its result is a
                # constant too, computed now.
                self.refold(updated)
                return result
            self.materialize(updated, copies)
        if effect and args and isinstance(args[0], torch.Tensor):
            self.forget_writes(args[0])
        given = kwargs.get("out")
        if isinstance(given, torch.Tensor):
            self.forget_writes(given)
        try:
            if func in _EXITS:
                raise TraceRefused(
                    f"the run hands tensor data to {getattr(func, '__name__', func)}"
                )
            self.uses = set()
            arguments = pytree.tree_leaves((args, kwargs))
            tensors = [leaf for leaf in arguments if isinstance(leaf, torch.Tensor)]
            constant = (
                not effect
                and not self.seeded
                and all(id(tensor) in self.folded for tensor in tensors)
            )
            leaves = pytree.tree_leaves(result)
            if self.seeded:
                # A draw advances its generator: it is kept, read or not.
                effect = True
                self.draws_from(arguments, leaves)
            if (
                func is physical_guard
                or func in _GUARDS
                or (
                    isinstance(func, OpOverload)
                    and not effect
                    and not any(isinstance(leaf, torch.Tensor) for leaf in leaves)
                )
            ):
                truth = args[0] if args else None
                if constant:
                    pass
                elif (
                    func is torch.Tensor.__bool__
                    and isinstance(truth, torch.Tensor)
                    and truth.dim() == 0
                    and truth.dtype == torch.bool
                    and id(truth) in self.names
                ):
                    self.truths.append(
                        (
                            self.names[id(truth)],
                            bool(result),
                            truth.device.type == "cpu",
                        )
                    )
                    self.read_at[self.names[id(truth)]] = len(self.lines)
                else:
                    name = self.fresh("g")
                    code = f"{name} = {self.call_text(func, args, kwargs)}"
                    self.lines.append(_Line(name, code, self.uses, False))
                    self.guards.append((name, result))
                    self.read_at[name] = len(self.lines)
            elif (
                func in _IDENTITIES
                and not effect
                and args
                and result is args[0]
                and "memory_format" not in kwargs
                and "copy" not in kwargs
            ):
                # The call returned its argument, as it does at every
                # layout of the key: the graph reads the argument.
                pass
            elif any(isinstance(leaf, torch.Tensor) for leaf in leaves):
                if constant and not any(
                    isinstance(leaf, torch.Tensor) and leaf.requires_grad
                    for leaf in leaves
                ):
                    paths = _leaf_paths(result, "")
                    for leaf, path in zip(leaves, paths, strict=True):
                        if isinstance(leaf, torch.Tensor):
                            self.folded[id(leaf)] = leaf
                            self.recipes[id(leaf)] = (func, args, kwargs, path)
                            self.keep.append(leaf)
                else:
                    # A broadcast returns each already aligned operand by
                    # identity. Keep its original name even if another
                    # operand expanded. Only reads of expanded operands
                    # then keep the broadcast in the graph.
                    unchanged = None
                    if (
                        func is torch.broadcast_tensors
                        and not kwargs
                        and isinstance(result, tuple)
                        and len(result) == len(args)
                        and all(type(arg) is torch.Tensor for arg in args)
                    ):
                        unchanged = {
                            id(arg): self.names[id(arg)]
                            for arg, out in zip(args, result, strict=True)
                            if out is arg and id(arg) in self.names
                        }
                    self.bind(result, self.call_text(func, args, kwargs), effect)
                    if unchanged:
                        self.names.update(unchanged)
                    self.note_facts(func, args, kwargs, result)
                    if effect:
                        self.note_update(func, args, kwargs)
                    elif isinstance(result, torch.Tensor):
                        operand = _identity_operand(func, args, kwargs, result, self)
                        if operand is not None:
                            self.lines[-1].identity = self.names[id(operand)]
                        self.lines[-1].row = _views_scalar(func, args, kwargs, result)
                        self.lines[-1].graded = result.requires_grad
            elif effect:
                code = self.call_text(func, args, kwargs)
                self.lines.append(_Line(None, code, self.uses, True))
                self.note_update(func, args, kwargs)
        except TraceRefused as refusal:
            self.refusal = refusal.reason
        return result

    def __torch_function__(
        self,
        func: Callable[..., T],
        types: Sequence[type],
        args: Sequence[object] = (),
        kwargs: Mapping[str, object] | None = None,
    ) -> T:
        """Run and record one torch call.

        Parameters
        ----------
        func : Callable[..., T]
            The torch function or tensor method.
        types : Sequence[type]
            The tensor types among the arguments.
        args : Sequence[object]
            Its arguments.
        kwargs : Mapping[str, object] | None
            Its keyword arguments.

        Returns
        -------
        T
            What the call returns.
        """
        del types
        given = dict(kwargs or {})
        return self.record(func, args, given, lambda: func(*args, **given))


class _Provenance(TorchDispatchMode):
    """Notes every tensor an operation makes during a trace.

    Parameters
    ----------
    recorder : _Recorder
        The recorder whose provenance it keeps.
    """

    def __init__(self, recorder: _Recorder) -> None:
        super().__init__()
        self.recorder = recorder

    def __torch_dispatch__(
        self,
        func: OpOverload,
        types: Sequence[type],
        args: Sequence[object] = (),
        kwargs: Mapping[str, object] | None = None,
    ) -> object:
        """Run one operation and note the tensors it makes.

        Parameters
        ----------
        func : OpOverload
            The operation.
        types : Sequence[type]
            The tensor types among the arguments.
        args : Sequence[object]
            Its arguments.
        kwargs : Mapping[str, object] | None
            Its keyword arguments.

        Returns
        -------
        object
            What the operation returns.
        """
        del types
        result = func(*args, **(kwargs or {}))
        recorder = self.recorder
        if torch.Tag.dynamic_output_shape in func.tags:
            recorder.dynamic = True
        if torch.Tag.nondeterministic_seeded in func.tags:
            recorder.seeded = True
        produced = recorder.opaque_produced if recorder.opaque else recorder.produced
        for leaf in pytree.tree_leaves(result):
            if isinstance(leaf, torch.Tensor):
                produced[id(leaf)] = leaf
        return result


class _Physical(TorchDispatchMode):
    """Records the operations of one run below every transform.

    Under ``torch.func.vmap`` the torch calls of a run act on batched
    tensors, which a graph cannot replay; the operations the dispatcher
    runs beneath the transforms act on the physical tensors, a batch of
    positions at a time. This mode records those, into a recorder's
    lines, so a mapped run replays as its physical operations.

    Parameters
    ----------
    recorder : _Recorder
        The recorder whose lines it writes.
    """

    def __init__(self, recorder: _Recorder) -> None:
        super().__init__()
        self.recorder = recorder

    def __torch_dispatch__(
        self,
        func: OpOverload,
        types: Sequence[type],
        args: Sequence[object] = (),
        kwargs: Mapping[str, object] | None = None,
    ) -> object:
        """Run and record one operation.

        Parameters
        ----------
        func : OpOverload
            The operation.
        types : Sequence[type]
            The tensor types among the arguments.
        args : Sequence[object]
            Its arguments.
        kwargs : Mapping[str, object] | None
            Its keyword arguments.

        Returns
        -------
        object
            What the operation returns.
        """
        del types
        given = dict(kwargs or {})
        recorder = self.recorder
        if recorder.refusal is None and torch.is_grad_enabled():
            if any(
                isinstance(leaf, torch.Tensor) and leaf.requires_grad
                for leaf in pytree.tree_leaves((args, given))
            ):
                recorder.refusal = (
                    "the run's operations carry gradients, which a graph of "
                    "operations beneath autograd does not record"
                )

        def run() -> object:
            if torch.Tag.dynamic_output_shape in func.tags:
                recorder.dynamic = True
            if torch.Tag.nondeterministic_seeded in func.tags:
                recorder.seeded = True
            return func(*args, **given)

        return recorder.record(func, args, given, run)


class _Exits(TorchFunctionMode):
    """Refuses a physical trace of a run that hands tensor data to NumPy.

    Parameters
    ----------
    recorder : _Recorder
        The recorder to refuse.
    """

    def __init__(self, recorder: _Recorder) -> None:
        super().__init__()
        self.recorder = recorder

    def __torch_function__(
        self,
        func: Callable[..., T],
        types: Sequence[type],
        args: Sequence[object] = (),
        kwargs: Mapping[str, object] | None = None,
    ) -> T:
        """Run one torch call, refusing the trace at an exit.

        Parameters
        ----------
        func : Callable[..., T]
            The torch function or tensor method.
        types : Sequence[type]
            The tensor types among the arguments.
        args : Sequence[object]
            Its arguments.
        kwargs : Mapping[str, object] | None
            Its keyword arguments.

        Returns
        -------
        T
            What the call returns.
        """
        del types
        if func in _EXITS and self.recorder.refusal is None:
            self.recorder.refusal = (
                f"the run hands tensor data to {getattr(func, '__name__', func)}"
            )
        return func(*args, **(kwargs or {}))


_HELD = "!held"
"""The use a line has of a tensor the graph holds by reference."""


def _memories(values: Sequence[object]) -> frozenset[int]:
    """The memory the tensors among some values read.

    Parameters
    ----------
    values : Sequence[object]
        The values.

    Returns
    -------
    frozenset[int]
        The addresses of their storages.
    """
    return frozenset(
        memory
        for value in values
        if isinstance(value, torch.Tensor) and (memory := _memory(value)) is not None
    )


def _written(args: Sequence[object], kwargs: Mapping[str, object]) -> int | None:
    """The memory an in-place call updates.

    Parameters
    ----------
    args : Sequence[object]
        Its arguments; the first is the updated tensor.
    kwargs : Mapping[str, object]
        Its keyword arguments; ``out`` is the updated tensor where given.

    Returns
    -------
    int | None
        The address of the updated storage, if any.
    """
    target = kwargs.get("out", args[0] if args else None)
    return _memory(target) if isinstance(target, torch.Tensor) else None


def _layout_key(tensor: torch.Tensor) -> tuple[object, ...] | None:
    """Where and how a tensor reads its memory, up to its single-entry axes.

    Two tensors with the same key read the same entries of the same
    memory in the same arrangement.

    Parameters
    ----------
    tensor : torch.Tensor
        The tensor.

    Returns
    -------
    tuple[object, ...] | None
        The memory's address, the offset, the dtype, and the size and
        stride of each axis longer than one; ``None`` for a tensor
        without strided memory.
    """
    memory = _memory(tensor)
    if memory is None:
        return None
    with torch._C.DisableTorchFunction():
        return (
            memory,
            tensor.storage_offset(),
            tensor.dtype,
            tuple(
                (size, stride)
                for size, stride in zip(tensor.shape, tensor.stride(), strict=True)
                if size != 1
            ),
        )


def _span(tensor: torch.Tensor) -> tuple[int, int, int] | None:
    """The memory a tensor's entries lie in, as element offsets.

    Parameters
    ----------
    tensor : torch.Tensor
        The tensor.

    Returns
    -------
    tuple[int, int, int] | None
        The memory's address, the first entry's offset and one past the
        last; ``None`` for a tensor without strided memory or entries.
    """
    memory = _memory(tensor)
    with torch._C.DisableTorchFunction():
        if memory is None or tensor.numel() == 0:
            return None
        low = high = tensor.storage_offset()
        layout = list(zip(tensor.shape, tensor.stride(), strict=True))
    for size, stride in layout:
        reach = (size - 1) * stride
        if reach < 0:
            low += reach
        else:
            high += reach
    return memory, low, high + 1


def _memory(tensor: torch.Tensor) -> int | None:
    """The address of a tensor's memory, shared by its views.

    Parameters
    ----------
    tensor : torch.Tensor
        The tensor.

    Returns
    -------
    int | None
        The address of its storage, or ``None`` for a tensor without
        strided memory of its own.
    """
    # Bookkeeping of the recorder, not a call of the run: no mode sees it.
    with torch._C.DisableTorchFunction():
        if tensor.layout != torch.strided or not tensor.untyped_storage().nbytes():
            return None
        return tensor.untyped_storage().data_ptr()


def _leaf_paths(value: object, root: str) -> list[str]:
    """The source text that reads each leaf of a nested result.

    Parameters
    ----------
    value : object
        A tuple, list, or dictionary of leaves, nested.
    root : str
        The name the whole result is bound to.

    Returns
    -------
    list[str]
        One expression per leaf, in `pytree.tree_flatten` order.
    """
    if isinstance(value, tuple | list):
        paths: list[str] = []
        for index, item in enumerate(value):
            paths += _leaf_paths(item, f"{root}[{index}]")
        return paths
    if isinstance(value, dict):
        paths = []
        for key in pytree.tree_flatten(value)[1].context or ():
            literal = _literal(key)
            if literal is None:
                return [
                    f"{root}[{index}]"
                    for index in range(len(pytree.tree_leaves(value)))
                ]
            paths += _leaf_paths(value[key], f"{root}[{literal}]")
        return paths
    return [root]


def _cholesky_checked(kwargs: Mapping[str, object]) -> bool:
    """Whether a Cholesky call raises where it fails and returns a lower factor.

    Parameters
    ----------
    kwargs : Mapping[str, object]
        The call's keyword arguments.

    Returns
    -------
    bool
        True unless the call asks for the upper factor or for errors as
        values.
    """
    return not kwargs.get("upper", False) and bool(kwargs.get("check_errors", True))


#: Calls whose (first) result satisfies a constraint whenever they return:
#: a Cholesky factorization that raises on failure returns a lower
#: triangle with a positive diagonal (a NaN anywhere reaches a pivot and
#: fails it), which is what ``constraints.lower_cholesky`` checks.
_PRODUCES: dict[
    Callable[..., object], tuple[str, Callable[[Mapping[str, object]], bool]]
] = {
    torch.linalg.cholesky: ("lower_cholesky", _cholesky_checked),
    torch.linalg.cholesky_ex: (
        "lower_cholesky",
        lambda kwargs: (
            _cholesky_checked(kwargs) and bool(kwargs.get("check_errors", False))
        ),
    ),
}

#: Calls that return their first argument's values in the same order (at
#: the same dtype, a check the recorder makes): a result whose trailing
#: two dimensions are its origin's holds the origin's matrices.
_SAME_VALUES: frozenset[Callable[..., object]] = frozenset(
    {
        torch.Tensor.to,
        torch.Tensor.reshape,
        torch.Tensor.view,
        torch.Tensor.contiguous,
        torch.Tensor.clone,
        torch.Tensor.detach,
        torch.Tensor.resolve_conj,
        torch.Tensor.resolve_neg,
        torch.reshape,
    }
)

#: Calls that repeat or add leading dimensions to their first argument's
#: matrices: a result with the same trailing two dimensions keeps its facts.
_KEEPS_MATRICES: frozenset[Callable[..., object]] = frozenset(
    {
        torch.Tensor.expand,
        torch.Tensor.expand_as,
        torch.Tensor.unsqueeze,
        torch.broadcast_to,
    }
)

#: Constraints whose check a fact settles, by the fact.
_SETTLES: dict[type[constraints.Constraint], str] = {
    type(constraints.lower_cholesky): "lower_cholesky",
}


def _settled_check(
    original: Callable[[constraints.Constraint, torch.Tensor], torch.Tensor],
) -> Callable[[constraints.Constraint, torch.Tensor], torch.Tensor]:
    """A constraint's check that a fact of its value settles while recording.

    Parameters
    ----------
    original : Callable[[constraints.Constraint, torch.Tensor], torch.Tensor]
        The constraint class's check.

    Returns
    -------
    Callable[[constraints.Constraint, torch.Tensor], torch.Tensor]
        The check: when the value is known to satisfy the constraint, it
        runs unrecorded and its result is a constant of the graph, so
        the guard on it is dropped.
    """

    def check(constraint: constraints.Constraint, value: torch.Tensor) -> torch.Tensor:
        recorder = _ACTIVE[-1] if _ACTIVE else None
        if (
            recorder is None
            or recorder.opaque
            or _SETTLES.get(type(constraint)) != recorder.fact(value)
        ):
            return original(constraint, value)
        recorder.opaque += 1
        try:
            result = original(constraint, value)
        finally:
            recorder.opaque -= 1
        recorder.folded[id(result)] = result
        recorder.keep.append(result)
        return result

    return check


_PATCH = threading.RLock()
"""Held while a run is recorded; a run that an opaque call makes may record
its own graphs within the recording, on the same thread."""
_ACTIVE: list[_Recorder] = []
_ORIGINAL_APPLY = Function.__dict__["apply"]


def physical_guard(value: torch.Tensor, check: Callable[[torch.Tensor], bool]) -> bool:
    """Record a sufficient test of tensor data as one Boolean guard.

    Parameters
    ----------
    value : torch.Tensor
        An ordinary CPU tensor or the physical tensor beneath a map.
    check : callable
        A pure check of that tensor alone. It can read scalars into
        Python, but only its Boolean result influences the program.

    Returns
    -------
    bool
        Whether the check certified the tensor. Under any other capture
        the caller runs its ordinary tensor checks, so a nested recorder
        can see their dependencies.
    """
    if not torch._C._len_torch_dispatch_stack():
        return check(value)
    modes = _get_current_dispatch_mode_stack()
    if len(modes) != 1:
        return False
    mode = modes[0]
    if isinstance(mode, _Provenance):
        if mode.recorder is not _get_current_function_mode() or mode.recorder.opaque:
            return False
    elif not isinstance(mode, _Physical):
        return False
    recorder = mode.recorder

    def run() -> bool:
        recorder.opaque += 1
        try:
            return check(value)
        finally:
            recorder.opaque -= 1

    return recorder.record(physical_guard, (value, check), {}, run)


def recorded_true(value: torch.Tensor) -> bool:
    """Take a scalar true branch only when the recorder can guard it.

    Parameters
    ----------
    value : torch.Tensor
        A single Boolean entry.

    Returns
    -------
    bool
        Whether the recorder read true and will check the same value on replay.
    """
    mode = _get_current_function_mode()
    return (
        isinstance(mode, _Recorder)
        and not mode.opaque
        and type(value) is torch.Tensor
        and not is_functorch_wrapped_tensor(value)
        and all(
            isinstance(dispatch, _Provenance)
            for dispatch in _get_current_dispatch_mode_stack()
        )
        and bool(value)
    )


def checked_factorization(
    factorization: Callable[..., tuple[torch.Tensor, torch.Tensor]],
    operands: tuple[torch.Tensor, ...],
    error: Callable[[], Exception],
) -> torch.Tensor:
    """Run a checked Torch factorization with its kernel diagnostic.

    Parameters
    ----------
    factorization : Callable
        A Torch factorization that accepts ``check_errors=True``.
    operands : tuple of Tensor
        The factorization's operands.
    error : Callable
        The diagnostic raised when Torch rejects the matrix.

    Returns
    -------
    torch.Tensor
        The factorization's value. A recorded run keeps the diagnostic
        at the original operation without wrapping its successful replay.
    """
    recorder = _ACTIVE[-1] if _ACTIVE else None
    first = len(recorder.lines) if recorder is not None else 0
    try:
        result, _ = factorization(*operands, check_errors=True)
    except torch.linalg.LinAlgError as cause:
        raise error() from cause
    if recorder is not None:
        for position in range(first, len(recorder.lines)):
            recorder.factorization_errors[position] = error
    return result


def known_lower_cholesky(value: torch.Tensor) -> bool:
    """Whether the active recorder can prove this is a checked factor.

    Parameters
    ----------
    value : torch.Tensor
        The candidate factor.

    Returns
    -------
    bool
        True for a recorded checked lower Cholesky factor whose
        relevant storage has not been updated since the factorization.
    """
    recorder = _ACTIVE[-1] if _ACTIVE else None
    return (
        recorder is not None
        and not recorder.opaque
        and recorder.fact(value) == "lower_cholesky"
    )


def _recorded_apply(
    function: type[Function], *args: object, **kwargs: object
) -> object:
    """``Function.apply`` while a run is recorded: one opaque call.

    Parameters
    ----------
    function : type[Function]
        The function class.
    *args : object
        Its arguments.
    **kwargs : object
        Its keyword arguments.

    Returns
    -------
    object
        What ``apply`` returns.
    """
    original = cast(Callable[..., object], _ORIGINAL_APPLY.__get__(None, function))
    if not _ACTIVE:
        return original(*args, **kwargs)
    recorder = _ACTIVE[-1]

    def run() -> object:
        recorder.opaque += 1
        try:
            return original(*args, **kwargs)
        finally:
            recorder.opaque -= 1
            # Unrecorded calls may write any memory the run can reach.
            recorder.written.clear()
            recorder.facts.clear()

    return recorder.record(_apply_function, (function, *args), kwargs, run)


def opaque_call(fn: Callable[..., T], *args: object, **kwargs: object) -> T:
    """Call a function that a recorded run records as one call.

    The calls inside ``fn`` are not recorded: a graph replays ``fn``
    itself on the replayed arguments, under autograd. For a function
    whose torch calls would make a long graph (a compiled loop) and that
    depends only on its arguments. Outside a recorded run it is
    ``fn(*args, **kwargs)``.

    Parameters
    ----------
    fn : Callable[..., T]
        The function, a pure function of its arguments.
    *args : object
        Its arguments.
    **kwargs : object
        Its keyword arguments.

    Returns
    -------
    T
        What ``fn`` returns.
    """
    if not _ACTIVE:
        return fn(*args, **kwargs)
    recorder = _ACTIVE[-1]

    def run() -> T:
        recorder.opaque += 1
        try:
            return fn(*args, **kwargs)
        finally:
            recorder.opaque -= 1
            # Unrecorded calls may write any memory the run can reach.
            recorder.written.clear()
            recorder.facts.clear()

    return recorder.record(fn, args, kwargs, run)


@contextmanager
def _recording(recorder: _Recorder, physical: bool) -> Iterator[None]:
    """Record the torch calls of the enclosed run.

    Parameters
    ----------
    recorder : _Recorder
        The recorder.
    physical : bool
        Whether to record the operations beneath every transform instead
        of the torch calls.

    Yields
    ------
    None
        While the run is recorded.
    """
    if physical:
        with _Physical(recorder), _Exits(recorder):
            yield
        return
    with _PATCH:
        Function.apply = classmethod(_recorded_apply)  # type: ignore[method-assign,assignment]
        checks = {kind: kind.check for kind in _SETTLES}
        for kind, original in checks.items():
            kind.check = _settled_check(original)  # type: ignore[method-assign]
        _ACTIVE.append(recorder)
        try:
            with _Provenance(recorder), recorder:
                yield
        finally:
            _ACTIVE.pop()
            Function.apply = _ORIGINAL_APPLY  # type: ignore[method-assign]
            for kind, original in checks.items():
                kind.check = original  # type: ignore[method-assign]


_SUMS = frozenset({"add", "__add__"})
_SUBTRACTIONS = frozenset({"sub", "__sub__", "subtract"})
_PRODUCTS = frozenset({"mul", "__mul__", "__rmul__", "multiply"})
_QUOTIENTS = frozenset({"div", "__truediv__", "divide", "true_divide"})
_VIEWS = frozenset(
    {
        "view",
        "reshape",
        "expand",
        "_unsafe_view",
        "view_as",
        "expand_as",
        "permute",
        "transpose",
        "t",
        "squeeze",
        "unsqueeze",
        "narrow",
        "slice",
        "alias",
    }
)


def _operator_name(func: object) -> str:
    """The name of a torch operator, whichever overload it is.

    Parameters
    ----------
    func : object
        The operator.

    Returns
    -------
    str
        Its name, empty for a callable without one.
    """
    if isinstance(func, OpOverload):
        return func.overloadpacket.__name__
    return getattr(func, "__name__", "")


def _views_scalar(
    func: Callable[..., object],
    args: Sequence[object],
    kwargs: Mapping[str, object],
    result: torch.Tensor,
) -> bool:
    """Whether a call views a scalar as one row.

    Parameters
    ----------
    func : Callable[..., object]
        The call.
    args : Sequence[object]
        Its arguments.
    kwargs : Mapping[str, object]
        Its keyword arguments; any disqualifies it.
    result : torch.Tensor
        What it returned.

    Returns
    -------
    bool
        Whether the operand has no axes and the result is its memory
        with one axis of extent one.
    """
    if kwargs or len(args) != 2 or _operator_name(func) not in _VIEWS:
        return False
    operand = args[0]
    with torch._C.DisableTorchFunction():
        return (
            isinstance(operand, torch.Tensor)
            and operand.dim() == 0
            and result.shape == (1,)
            and _memory(operand) == _memory(result)
        )


def _neutral(value: object, unit: float, recorder: _Recorder) -> bool:
    """Whether a value is a folded or literal constant equal to a unit everywhere.

    A zero must be positive zero, since subtracting a negative zero
    turns a negative-zero operand positive.

    Parameters
    ----------
    value : object
        The operand.
    unit : float
        ``0.0`` or ``1.0``.
    recorder : _Recorder
        The recorder, whose folded constants qualify.

    Returns
    -------
    bool
        Whether every entry equals the unit, with the unit's sign.
    """
    if type(value) in (int, float):
        number = float(cast(float, value))
        return number == unit and math.copysign(1.0, number) > 0
    if not isinstance(value, torch.Tensor) or id(value) not in recorder.folded:
        return False
    with torch._C.DisableTorchFunction():
        if value.is_complex() or value.numel() == 0:
            return False
        return bool((value == unit).all()) and not bool(torch.signbit(value).any())


def _identity_operand(
    func: Callable[..., object],
    args: Sequence[object],
    kwargs: Mapping[str, object],
    result: torch.Tensor,
    recorder: _Recorder,
) -> torch.Tensor | None:
    """The operand a call returns unchanged, when it is an exact identity.

    Subtracting positive zero, multiplying by one, and dividing by one
    return every entry of the other operand exactly, negative zero,
    infinities, and NaN included, and pass its gradient through
    unchanged; a view, reshape, or expansion to the operand's own layout
    reads the operand's memory as the operand does. The call qualifies
    when the result has the operand's shape, strides, dtype, device, and
    gradient flag.

    Parameters
    ----------
    func : Callable[..., object]
        The call.
    args : Sequence[object]
        Its arguments.
    kwargs : Mapping[str, object]
        Its keyword arguments; any disqualifies it.
    result : torch.Tensor
        What it returned.
    recorder : _Recorder
        The recorder.

    Returns
    -------
    torch.Tensor | None
        The operand, or ``None``.
    """
    name = _operator_name(func)
    operand: object = None
    mapped_draw = recorder.physical and bool(recorder.generators)
    if (name in _VIEWS or (mapped_draw and name == "detach")) and args:
        operand = args[0]
        with torch._C.DisableTorchFunction():
            # Mapping a vector through a matrix inserts a singleton axis
            # and then views the original layout again.
            if mapped_draw and name == "view":
                operand = recorder.origins.get(id(operand), operand)
            if not (
                isinstance(operand, torch.Tensor)
                and operand.storage_offset() == result.storage_offset()
                and _memory(operand) == _memory(result)
            ):
                return None
            if mapped_draw and name == "unsqueeze":
                recorder.origins[id(result)] = operand
    elif kwargs or len(args) != 2:
        return None
    left, right = args[0], args[-1]
    if operand is not None:
        pass
    elif name in _SUBTRACTIONS and _neutral(right, 0.0, recorder):
        operand = left
    elif name in _QUOTIENTS and _neutral(right, 1.0, recorder):
        operand = left
    elif name in _PRODUCTS:
        if _neutral(right, 1.0, recorder):
            operand = left
        elif _neutral(left, 1.0, recorder):
            operand = right
    if (
        not isinstance(operand, torch.Tensor)
        or id(operand) not in recorder.names
        or operand is result
    ):
        return None
    with torch._C.DisableTorchFunction():
        same = (
            operand.shape == result.shape
            and operand.stride() == result.stride()
            and operand.dtype == result.dtype
            and operand.device == result.device
            and operand.requires_grad == result.requires_grad
            and operand.layout == torch.strided
        )
    return operand if same else None


#: The generated names that bind calls' results and guards.
_RESULT_NAME = re.compile(r"\b[grv][0-9]+\b")


def _without_identities(recorder: _Recorder, returned: set[str]) -> None:
    """Read the operand of each exact identity in place of its result.

    A line whose call returns an operand unchanged is dropped, and later
    lines, guards, and truths read the operand, provided the result is
    not returned and no line writes the memory of the result, nor, after
    the identity, the operand's.

    Parameters
    ----------
    recorder : _Recorder
        The recorder, whose lines, guards, and truths are rewritten.
    returned : set[str]
        The names the graph's result reads.
    """
    renamed: dict[str, str] = {}
    lines = recorder.lines
    writes = {
        line.writes: index
        for index, line in enumerate(lines)
        if line.writes is not None
    }
    last_write = max(writes.values(), default=-1)
    made = {
        line.target: (index, line.memories)
        for index, line in enumerate(lines)
        if line.target is not None
    }
    for index, line in enumerate(lines):
        if line.identity is None or line.target is None or line.target in returned:
            continue
        source = renamed.get(line.identity, line.identity)
        if index < last_write:
            produced, memories = made.get(_base(source), (-1, frozenset()))
            if (
                source.startswith("a")
                or line.memories & writes.keys()
                or (
                    produced < index
                    and any(writes.get(m, -1) > index for m in memories)
                )
            ):
                continue
        renamed[line.target] = source
    if not renamed:
        return

    def swap(text: str) -> str:
        return _RESULT_NAME.sub(lambda match: renamed.get(match[0], match[0]), text)

    for line in lines:
        if line.target in renamed:
            line.uses = set()
            line.target = None
            line.code = "pass"
            continue
        line.code = swap(line.code)
        # An operand may be an item of a call's results (``r3[0]``); the
        # line reads the name that binds them.
        line.uses = {_base(renamed.get(name, name)) for name in line.uses}
    recorder.truths = [
        (swap(name), value, host) for name, value, host in recorder.truths
    ]
    recorder.guards = [(swap(name), value) for name, value in recorder.guards]
    recorder.read_at = {swap(name): at for name, at in recorder.read_at.items()}


def _shared_calls(recorder: _Recorder, returned: set[str]) -> None:
    """Read the first result of a call the run makes again on the same values.

    A call without effects whose source, after earlier sharing, repeats
    an earlier call's, with no update or effect between them, computes
    the same value; the later one is dropped and its readers read the
    earlier result, provided neither result is returned or written.

    Parameters
    ----------
    recorder : _Recorder
        The recorder, whose lines, guards, and truths are rewritten.
    returned : set[str]
        The names the graph's result reads.
    """
    lines = recorder.lines
    written = {line.writes for line in lines if line.writes is not None}
    renamed: dict[str, str] = {}

    def swap(text: str) -> str:
        if not renamed:
            return text
        return _RESULT_NAME.sub(lambda match: renamed.get(match[0], match[0]), text)

    seen: dict[str, tuple[str, frozenset[int]]] = {}
    made: dict[str, frozenset[int]] = {}
    produced: set[int] = set()
    for line in lines:
        line.code = swap(line.code)
        line.uses = {renamed.get(name, name) for name in line.uses}
        if line.writes in produced and not line.autograd:
            # An update of memory the run made changes the calls that
            # read it or hold it, and no other.
            memory = line.writes
            seen = {
                call: entry for call, entry in seen.items() if memory not in entry[1]
            }
        elif line.writes is not None or (line.effect and not line.drawn):
            # An update of other memory, or a switch of autograd state,
            # can change what any call computes next.
            seen.clear()
        if line.target is not None:
            made[line.target] = line.memories
            produced.update(line.memories)
        if line.effect:
            continue
        target = line.target
        prefix = f"{target} = "
        if target is None or not line.code.startswith(prefix):
            continue
        call = line.code[len(prefix) :]
        earlier = seen.get(call)
        reads = line.memories.union(
            *(made.get(name, frozenset()) for name in line.uses)
        )
        if (
            earlier is None
            or target in returned
            or earlier[0] in returned
            or (line.memories | earlier[1]) & written
        ):
            seen.setdefault(call, (target, reads))
            continue
        renamed[target] = earlier[0]
        line.target = None
        line.code = "pass"
        line.uses = set()
    if renamed:
        recorder.truths = [
            (swap(name), value, host) for name, value, host in recorder.truths
        ]
        recorder.guards = [(swap(name), value) for name, value in recorder.guards]
        recorder.read_at = {swap(name): at for name, at in recorder.read_at.items()}


_TENSOR_PAIR_CALL = re.compile(r"(v[0-9]+) = (k[0-9]+)\(([av][0-9]+), ([av][0-9]+)\)")
_LAST_AXIS_CALL = re.compile(r"(v[0-9]+) = (k[0-9]+)\(([av][0-9]+), (?:dim=)?-1\)")


_UNARY_CALL = re.compile(r"(v[0-9]+) = (k[0-9]+)\(([av][0-9]+)\)")


_BOUND_COMPARISON = re.compile(r"(v[0-9]+) = (k[0-9]+)\(([avk][0-9]+), ([avk][0-9]+)\)")
_BOOL_READ = re.compile(r"(g[0-9]+) = (k[0-9]+)\((v[0-9]+)\)")


def _lower_host_intervals(recorder: _Recorder, roots: set[str]) -> None:
    """Read an isolated interval test on one CPU entry directly.

    Two adjacent comparisons, their conjunction and the read of that
    conjunction can share a single read of the entry. Neither comparison
    can move over a write. A later use of any of the tensors keeps the
    original operations.

    Parameters
    ----------
    recorder : _Recorder
        The recorded operations and their operands.
    roots : set of str
        Values that escape or control a branch.
    """
    if recorder.physical or not (recorder.guards or recorder.truths):
        return
    namespace = recorder.namespace
    reads = {
        match[3]: line
        for line in recorder.lines
        if (match := _BOOL_READ.fullmatch(line.code))
        and namespace[match[2]] is torch.Tensor.__bool__
    }
    # The recorder packs larger groups of scalar truths as tensors.
    scalar: set[str] = set()
    if len(recorder.truths) <= 8 and all(host for _, _, host in recorder.truths):
        scalar = {name for name, _, _ in recorder.truths} - recorder.uses
        scalar.difference_update(_base(name) for name, _ in recorder.guards)
    if not reads and not scalar:
        return
    uses = Counter(name for line in recorder.lines for name in line.uses)
    tensors = {
        recorder.names[id(value)]: value
        for value in recorder.keep
        if type(value) is torch.Tensor and id(value) in recorder.names
    }
    for index, line in enumerate(recorder.lines):
        if index < 2 or line.effect or line.target is None:
            continue
        read = reads.get(line.target)
        if read is None:
            if line.target not in scalar or uses[line.target]:
                continue
        elif line.target in roots or uses[line.target] != 1:
            continue
        pair = _TENSOR_PAIR_CALL.fullmatch(line.code)
        if pair is None or namespace[pair[2]] is not torch.logical_and:
            continue
        if any(name in roots or uses[name] != 1 for name in (pair[3], pair[4])):
            continue
        left, right = recorder.lines[index - 2 : index]
        lo = _BOUND_COMPARISON.fullmatch(left.code)
        hi = _BOUND_COMPARISON.fullmatch(right.code)
        if (
            left.effect
            or right.effect
            or lo is None
            or hi is None
            or lo[1] != pair[3]
            or hi[1] != pair[4]
            or lo[4] != hi[3]
            or lo[4] not in tensors
            or lo[3] not in namespace
            or hi[4] not in namespace
            or namespace[lo[2]] not in (torch.lt, torch.le)
            or namespace[hi[2]] not in (torch.lt, torch.le)
        ):
            continue
        value = tensors[lo[4]]
        lower, upper = namespace[lo[3]], namespace[hi[4]]
        if type(lower) is not torch.Tensor or type(upper) is not torch.Tensor:
            continue
        if any(
            t.device.type != "cpu"
            or t.layout != torch.strided
            or t.numel() != 1
            or t.dtype not in (torch.float32, torch.float64)
            for t in (value, lower, upper)
        ):
            continue
        # A rank-zero entry may itself round to the dtype of a bound.
        # Keep the tensor comparisons whenever reading it would skip that cast.
        if value.dtype == torch.float64 and any(
            torch.result_type(value, bound) == torch.float32 for bound in (lower, upper)
        ):
            continue
        check = _interval_reader(
            value,
            lower,
            upper,
            namespace[lo[2]] is torch.lt,
            namespace[hi[2]] is torch.lt,
        )
        line.code = f"{pair[1]} = {recorder.constant(check)}({lo[4]})"
        line.uses = left.uses | right.uses
        if read is not None:
            read.code = f"{read.target} = {recorder.constant(bool)}({pair[1]})"


def _interval_reader(
    value: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
    open_left: bool,
    open_right: bool,
) -> Callable[[torch.Tensor], bool | torch.Tensor]:
    """Specialize scalar comparisons with the original promotion rules.

    Parameters
    ----------
    value : torch.Tensor
        The entry whose dtype determines the comparison precision.
    lower, upper : torch.Tensor
        Bounds held by reference. A change to either restores tensor comparison.
    open_left, open_right : bool
        Whether each endpoint is excluded.

    Returns
    -------
    Callable
        The test of a single entry, retaining tensor calls under capture.
    """
    original_low, original_high = lower.item(), upper.item()
    formats = (value.dtype, lower.dtype, upper.dtype)
    shapes = (value.shape, lower.shape, upper.shape)
    low = lower.to(torch.result_type(lower, value)).item()
    high = upper.to(torch.result_type(value, upper)).item()
    strict_left = torch.lt if open_left else torch.le
    strict_right = torch.lt if open_right else torch.le

    def check(entry: torch.Tensor) -> bool | torch.Tensor:
        if (
            not torch._C._len_torch_dispatch_stack()
            and not torch.overrides.has_torch_function((entry, lower, upper))
            and (entry.dtype, lower.dtype, upper.dtype) == formats
            and (entry.shape, lower.shape, upper.shape) == shapes
            and lower.item() == original_low
            and upper.item() == original_high
        ):
            x = entry.item()
            return (low < x if open_left else low <= x) and (
                x < high if open_right else x <= high
            )
        return torch.logical_and(strict_left(lower, entry), strict_right(entry, upper))

    return check


def _host_finite(value: torch.Tensor) -> bool | torch.Tensor:
    """Read the finiteness of one host scalar, retaining nested tensor guards.

    Parameters
    ----------
    value : torch.Tensor
        The scalar tested.

    Returns
    -------
    bool or torch.Tensor
        The same truth that the generated branch would read.
    """
    if torch._C._len_torch_dispatch_stack() or torch.overrides.has_torch_function_unary(
        value
    ):
        return torch.isfinite(value)
    return cmath.isfinite(value.item())


def _host_self_equal(value: torch.Tensor) -> bool | torch.Tensor:
    """Check reflexivity on every entry without allocating an equality mask.

    Parameters
    ----------
    value : torch.Tensor
        The operand on both sides of the comparison.

    Returns
    -------
    bool or torch.Tensor
        Whether every entry equals itself, false in the presence of a NaN.
    """
    if torch._C._len_torch_dispatch_stack() or torch.overrides.has_torch_function_unary(
        value
    ):
        return torch._is_all_true(value == value)
    return torch.equal(value, value)


def _lower_host_truths(recorder: _Recorder, roots: set[str]) -> None:
    """Lower isolated scalar truth checks to one direct host read.

    A boolean that escapes, has a tensor consumer, or joins a stacked
    guard must retain its tensor representation. An enclosing capture
    must also see the original tensor computation to record its guard.

    Parameters
    ----------
    recorder : _Recorder
        The recorder whose truth checks are rewritten.
    roots : set[str]
        Names read by the result or a guard.
    """
    if (
        recorder.physical
        or not 0 < len(recorder.truths) <= 8
        or not all(host for _, _, host in recorder.truths)
    ):
        return
    isolated = {name for name, _, _ in recorder.truths} - recorder.uses
    isolated.difference_update(_base(name) for name, _ in recorder.guards)
    uses = Counter(name for line in recorder.lines for name in line.uses)
    for index, line in enumerate(recorder.lines):
        if line.effect or line.target not in isolated or uses[line.target]:
            continue
        unary = _UNARY_CALL.fullmatch(line.code)
        if unary is None:
            continue
        operator = recorder.namespace[unary[2]]
        operand = unary[3]
        if operator is torch.isfinite:
            check = _host_finite
        elif operator is torch._is_all_true and index:
            previous = recorder.lines[index - 1]
            pair = _TENSOR_PAIR_CALL.fullmatch(previous.code)
            if (
                previous.effect
                or previous.target != operand
                or operand in roots
                or uses[operand] != 1
                or pair is None
                or pair[3] != pair[4]
                or recorder.namespace[pair[2]] is not torch.Tensor.__eq__
            ):
                continue
            operand = pair[3]
            check = _host_self_equal
        else:
            continue
        line.code = f"{line.target} = {recorder.constant(check)}({operand})"
        line.uses = {operand}


def _fuse_squared_product_means(
    recorder: _Recorder, roots: set[str], exposed: frozenset[int]
) -> None:
    """Tile an adjacent product, its square, and a last-axis mean on replay.

    Parameters
    ----------
    recorder : _Recorder
        The recorder whose replay lines are rewritten.
    roots : set of str
        Names read by the result or a guard.
    exposed : frozenset of int
        Storage addresses the graph receives, holds, or returns.
    """
    if recorder.physical:
        return
    multiplies = (torch.mul, torch.Tensor.mul, torch.ops.aten.mul.Tensor)
    means = (torch.mean, torch.Tensor.mean, torch.ops.aten.mean.dim)
    if not any(
        any(value is mean for mean in means) for value in recorder.namespace.values()
    ):
        return
    lines = recorder.lines
    uses = Counter(name for line in lines for name in line.uses)
    for product, square, reduction in zip(lines, lines[1:], lines[2:]):
        if (
            product.target is None
            or square.target is None
            or product.effect
            or square.effect
            or reduction.effect
            or product.target in roots
            or square.target in roots
            or uses[product.target] != 1
            or uses[square.target] != 1
        ):
            continue
        pair = _TENSOR_PAIR_CALL.fullmatch(product.code)
        squared = _TENSOR_PAIR_CALL.fullmatch(square.code)
        average = _LAST_AXIS_CALL.fullmatch(reduction.code)
        if (
            pair is None
            or squared is None
            or average is None
            or squared[3] != pair[1]
            or squared[4] != pair[1]
            or average[3] != squared[1]
            or product.uses != {pair[3], pair[4]}
            or square.uses != {pair[1]}
            or reduction.uses != {squared[1]}
        ):
            continue
        # A compiled broadcast can use torch.mul and its caller the
        # tensor method. Both calls must be pure two-tensor multiplies.
        multiply = recorder.namespace[pair[2]]
        square_op = recorder.namespace[squared[2]]
        mean = recorder.namespace[average[2]]
        if (
            not any(multiply is operator for operator in multiplies)
            or not any(square_op is operator for operator in multiplies)
            or not any(mean is operator for operator in means)
        ):
            continue
        memories = product.memories | square.memories
        if (
            len(memories) != 2
            or memories & exposed
            or any(
                line not in (product, square)
                and (line.memories & memories or line.writes in memories)
                for line in lines
            )
        ):
            continue
        function = recorder.constant(_signal._mean_squared_product)
        reduction.code = (
            f"{average[1]} = {function}({pair[3]}, {pair[4]}, {pair[2]}, {average[2]})"
        )
        reduction.uses = {pair[3], pair[4]}


_VIEW_CALL = re.compile(r"(v[0-9]+) = (k[0-9]+)\(([av][0-9]+), (.+)\)")


def _sum_scalars_before_viewing(
    recorder: _Recorder, lines: Sequence[_Line], roots: set[str]
) -> list[_Line]:
    """Add scalars and view the sum as a row, not the row views of each.

    A row of one entry plus another is the row of the entries' sum, value
    and derivative alike. A sum of views read nowhere else thus needs one
    view, of the last sum. The rewrite keeps to a sum that carries a
    gradient, whose result may be a view without changing which updates
    of it autograd allows.

    Parameters
    ----------
    recorder : _Recorder
        The recorder, whose namespace gives each call's operator.
    lines : Sequence[_Line]
        The live lines, in order; the lines of sums are rewritten.
    roots : set[str]
        Names read by the result or a guard.

    Returns
    -------
    list[_Line]
        The lines, without the views no line reads.
    """
    if recorder.physical:
        return list(lines)
    written = {line.writes for line in lines if line.writes is not None}
    uses = Counter(name for line in lines for name in line.uses)
    # Each row of one entry: the scalar's source, the names it reads, the
    # call that views it, and its line.
    rows: dict[str, tuple[str, set[str], tuple[str, str], _Line]] = {}
    dropped: set[int] = set()
    for line in lines:
        target = line.target
        if target is None or line.effect or line.memories & written:
            continue
        view = _VIEW_CALL.fullmatch(line.code) if line.row else None
        if view is not None:
            rows[target] = (view[3], line.uses, (view[2], view[4]), line)
            continue
        pair = _TENSOR_PAIR_CALL.fullmatch(line.code)
        if (
            pair is None
            or not line.graded
            or _operator_name(recorder.namespace[pair[2]]) not in _SUMS
            or pair[3] == pair[4]
        ):
            continue
        left, right = rows.get(pair[3]), rows.get(pair[4])
        if (
            left is None
            or right is None
            or any(uses[name] != 1 or name in roots for name in (pair[3], pair[4]))
        ):
            continue
        total = f"{pair[2]}({left[0]}, {right[0]})"
        viewer, layout = left[2]
        line.code = f"{target} = {viewer}({total}, {layout})"
        line.uses = left[1] | right[1]
        dropped |= {id(left[3]), id(right[3])}
        rows[target] = (total, line.uses, left[2], line)
    return [line for line in lines if id(line) not in dropped]


class TracedGraph:
    """A function compiled, for one key, to the torch calls of one run.

    Parameters
    ----------
    graph : Callable[..., object]
        The generated function of the argument tensors; it raises
        `_GuardFailed` when a guard differs.
    tree : pytree.TreeSpec
        The structure of the arguments.
    tensors : tuple[int, ...]
        The positions of the argument leaves that are tensors.
    source : str
        The generated source, for inspection.
    calls : int
        How many torch calls the graph makes.
    generators : tuple[torch.Generator, ...]
        The generators the graph draws from, whose states a call that
        takes another path restores.
    origins : Mapping[int, int]
        The position in the recorded run of the call each line of the
        source makes, by line number.
    factorization_errors : Mapping[int, Callable[[], Exception]]
        Checked diagnostics for recorded factorization calls by position.
    reads : tuple[tuple[str, object, bool, int], ...]
        Each read of tensor data the run made: the expression the graph
        computes it by, the value it had, whether it is a truth, and how
        many calls the run had recorded when it read it.
    """

    __slots__ = (
        "graph",
        "tree",
        "tensors",
        "source",
        "calls",
        "generators",
        "origins",
        "factorization_errors",
        "reads",
    )

    def __init__(
        self,
        graph: Callable[..., object],
        tree: pytree.TreeSpec,
        tensors: tuple[int, ...],
        source: str,
        calls: int,
        generators: tuple[torch.Generator, ...],
        origins: Mapping[int, int],
        factorization_errors: Mapping[int, Callable[[], Exception]],
        reads: tuple[tuple[str, object, bool, int], ...],
    ) -> None:
        self.generators = generators
        self.graph = graph
        self.tree = tree
        self.tensors = tensors
        self.source = source
        self.calls = calls
        self.origins = origins
        self.factorization_errors = factorization_errors
        self.reads = reads

    def replay(self, args: tuple[object, ...]) -> object:
        """Run the graph on new arguments of the traced key.

        Parameters
        ----------
        args : tuple[object, ...]
            The arguments, as the function takes them.

        Returns
        -------
        object
            What the function returns.

        Raises
        ------
        _Diverged
            If the run takes another path than the recorded one.
        Exception
            The error a replayed call raises where the run reaches it.
        """
        leaves = pytree.tree_leaves(args)
        return self.call([cast(torch.Tensor, leaves[index]) for index in self.tensors])

    def call(self, tensors: Sequence[torch.Tensor]) -> object:
        """Run the graph on the tensors of new arguments of the traced key.

        A replay that ends early leaves the grad mode it began in. When a
        read of tensor data differs from the recorded run's, the run takes
        another path: the generators are restored and `_Diverged` is
        raised, for the caller to record that path. When a replayed call
        raises and every read before it agrees with the recorded run's,
        the run reaches that call with the same values and raises its
        error. A checked factorization retains the kernel's diagnostic.

        Parameters
        ----------
        tensors : Sequence[torch.Tensor]
            The tensors among the arguments, in order.

        Returns
        -------
        object
            What the function returns.

        Raises
        ------
        _Diverged
            If the run takes another path than the recorded one.
        Exception
            The error a replayed call raises where the run reaches it.
        """
        generators = self.generators
        states = [generator.get_state() for generator in generators]
        enabled = torch.is_grad_enabled()
        try:
            return self.graph(*tensors)
        except _GuardFailed:
            torch._C._set_grad_enabled(enabled)
            for generator, state in zip(generators, states, strict=True):
                generator.set_state(state)
            raise _Diverged() from None
        except Exception as error:
            torch._C._set_grad_enabled(enabled)
            position = self._raising_position(error)
            if position is None:
                for generator, state in zip(generators, states, strict=True):
                    generator.set_state(state)
                raise _Diverged() from error
            if isinstance(error, torch.linalg.LinAlgError):
                diagnostic = self.factorization_errors.get(position)
                if diagnostic is not None:
                    raise diagnostic() from error
            raise
        except BaseException:
            torch._C._set_grad_enabled(enabled)
            raise

    def _raising_position(self, error: Exception) -> int | None:
        """Locate a failed call on the graph's recorded path.

        Parameters
        ----------
        error : Exception
            What a replay raised.

        Returns
        -------
        int or None
            The position of the recorded call if every preceding guard
            holds, otherwise ``None``.
        """
        trace_back = error.__traceback__
        frame = None
        line = None
        while trace_back is not None:
            if trace_back.tb_frame.f_code is self.graph.__code__:
                frame = trace_back.tb_frame
                line = trace_back.tb_lineno
            trace_back = trace_back.tb_next
        if frame is None or line is None or line not in self.origins:
            return None
        position = self.origins[line]
        scope = self.graph.__globals__
        for expression, expected, truth, read in self.reads:
            if read > position:
                continue
            try:
                value = eval(expression, scope, dict(frame.f_locals))  # noqa: S307
                holds = bool(value) == expected if truth else value == expected
            except Exception:  # noqa: BLE001
                return None
            if not holds:
                return None
        return position


def trace(
    fn: Callable[..., T], args: tuple[object, ...], physical: bool = False
) -> tuple[T, TracedGraph | str]:
    """Run a function once and compile its torch calls to a graph.

    Parameters
    ----------
    fn : Callable[..., T]
        The function.
    args : tuple[object, ...]
        Its arguments: a pytree of tensors and Python values.
    physical : bool
        Record the operations beneath every transform rather than the
        torch calls: for a function that maps a run over positions with
        ``torch.func.vmap``. A physical graph replays beneath autograd,
        so a run whose operations carry gradients is refused.

    Returns
    -------
    tuple[T, TracedGraph | str]
        What the run returned, and the graph, or why the run cannot be
        recorded.

    Raises
    ------
    Exception
        Whatever the run raises.
    """
    leaves, tree = pytree.tree_flatten(args)
    positions = tuple(
        index for index, leaf in enumerate(leaves) if isinstance(leaf, torch.Tensor)
    )
    inputs = [cast(torch.Tensor, leaves[index]) for index in positions]
    recorder = _Recorder(inputs, physical)
    with _recording(recorder, physical):
        result = fn(*args)
    if recorder.refusal is not None:
        return result, recorder.refusal
    recorder.uses = set()
    try:
        output = recorder.text(result)
    except TraceRefused as refusal:
        return result, refusal.reason
    held = _aliased_constant(recorder, inputs)
    if held is not None:
        return result, held
    _without_identities(recorder, set(recorder.uses))
    _shared_calls(recorder, set(recorder.uses))
    roots = (
        set(recorder.uses)
        | {_base(name) for name, _ in recorder.guards}
        | {_base(name) for name, _, _ in recorder.truths}
    )
    given = _memories(pytree.tree_leaves(result))
    constants = _memories(list(recorder.namespace.values()))
    exposed = _memories(inputs) | given | constants
    _lower_host_intervals(recorder, roots)
    _lower_host_truths(recorder, roots)
    _fuse_squared_product_means(recorder, roots, exposed)
    lines = _sum_scalars_before_viewing(recorder, _live(recorder.lines, roots), roots)
    steady, rest = _steady(
        lines,
        inputs,
        set(recorder.uses),
        given,
        constants,
        {name for name, _, _ in recorder.truths}
        | {_base(name) for name, _ in recorder.guards},
    )
    origin = {id(line): index for index, line in enumerate(recorder.lines)}
    outside = _memories(inputs) | _memories(list(recorder.namespace.values()))
    external = [
        origin[id(line)]
        for line in lines
        if line.autograd or (line.writes is not None and line.writes in outside)
    ]
    if external and any(read > external[0] for read in recorder.read_at.values()):
        return result, (
            "the run reads tensor data after updating memory it did not make, "
            "so another path could not be taken without that update"
        )
    held = {line.target for line in steady}
    body: list[tuple[str, int | None]] = []
    if steady:
        live = roots.union(*(line.uses for line in rest))
        body += _steady_block(recorder, steady, live, origin)
    truths = [
        (name, value, host) for name, value, host in recorder.truths if name not in held
    ]
    guards = [
        (name, value) for name, value in recorder.guards if _base(name) not in held
    ]
    checks = [(line, None) for line in _checks(recorder, truths, guards)]
    for line in rest:
        if external and origin[id(line)] == external[0]:
            # Every read precedes the first update of memory the run did
            # not make, so a run on another path stops before making it.
            body += checks
            checks = []
        body.append((line.code, origin[id(line)]))
    body += checks
    body.append((f"return {output}", None))
    parameters = ", ".join(f"a{position}" for position in range(len(inputs)))
    source = f"def graph({parameters}):\n" + "\n".join(
        f"    {line}" for line, _ in body
    )
    origins = {
        number: index
        for number, (_, index) in enumerate(body, start=2)
        if index is not None
    }
    reads = tuple(
        (name, value, True, recorder.read_at[name])
        for name, value, _ in recorder.truths
    ) + tuple(
        (name, value, False, recorder.read_at[name]) for name, value in recorder.guards
    )
    namespace = dict(recorder.namespace)
    exec(compile(source, "<traced graph>", "exec"), namespace)  # noqa: S102
    graph = cast(Callable[..., object], namespace["graph"])
    calls = len(lines)
    generators = tuple(recorder.generators.values())
    return result, TracedGraph(
        graph,
        tree,
        positions,
        source,
        calls,
        generators,
        origins,
        recorder.factorization_errors,
        reads,
    )


def _steady(
    lines: Sequence[_Line],
    inputs: Sequence[torch.Tensor],
    returned: set[str],
    given: frozenset[int],
    held: frozenset[int],
    read: set[str],
) -> tuple[list[_Line], list[_Line]]:
    """Split a graph's lines into those its unchanged arguments settle and the rest.

    A line is steady when it reads only arguments that carry no
    gradient and no update of the run writes, folded constants, and
    other steady lines; it draws nothing, its result is not returned,
    and it shares no memory that another line of the run writes. A
    call whose steady arguments are the very tensors of the previous
    call, unchanged since, reuses the steady lines' results.

    Memory that a steady line makes and steady lines alone update, such
    as a buffer filled in place, belongs to the steady lines: its
    updates are steady too, provided no other line reads the memory
    before its last update.

    Parameters
    ----------
    lines : Sequence[_Line]
        The graph's lines, in order.
    inputs : Sequence[torch.Tensor]
        The argument tensors.
    returned : set[str]
        The names the graph's result reads.
    given : frozenset[int]
        The memory the graph's result reads, which a caller may update.
    held : frozenset[int]
        The memory of the tensors the graph holds by reference.
    read : set[str]
        The names whose data the run read, which the graph checks after
        its lines; memory they read is never updated by steady lines.

    Returns
    -------
    tuple[list[_Line], list[_Line]]
        The steady lines and the rest, each in order.
    """
    written = {line.writes for line in lines if line.writes is not None}
    outside = _memories(inputs) | held | given
    owned = {memory for memory in written if memory not in outside}
    last = {
        line.writes: index
        for index, line in enumerate(lines)
        if line.writes is not None
    }
    while True:
        steady, rest, bound = _split(lines, inputs, returned, given, written - owned)
        kept = {id(line) for line in steady}
        lost: set[int] = set()
        for name in read:
            lost |= bound.get(name, frozenset()) & owned
        for index, line in enumerate(lines):
            if id(line) in kept:
                continue
            lost |= line.memories & owned
            if line.writes in owned:
                lost.add(line.writes)
            for name in line.uses:
                for memory in bound.get(name, frozenset()) & owned:
                    if index < last[memory]:
                        lost.add(memory)
        if not lost:
            return steady, rest
        owned -= lost


def _split(
    lines: Sequence[_Line],
    inputs: Sequence[torch.Tensor],
    returned: set[str],
    given: frozenset[int],
    foreign: set[int],
) -> tuple[list[_Line], list[_Line], dict[str, frozenset[int]]]:
    """Split a graph's lines given the memory that steady lines may not touch.

    Parameters
    ----------
    lines : Sequence[_Line]
        The graph's lines, in order.
    inputs : Sequence[torch.Tensor]
        The argument tensors.
    returned : set[str]
        The names the graph's result reads.
    given : frozenset[int]
        The memory the graph's result reads.
    foreign : set[int]
        The written memory the steady lines do not own.

    Returns
    -------
    tuple[list[_Line], list[_Line], dict[str, frozenset[int]]]
        The steady lines, the rest, and the memory of each steady name.
    """
    touched = set().union(
        *(line.uses for line in lines if line.effect and not line.updates)
    )
    settled = {
        f"a{position}"
        for position, tensor in enumerate(inputs)
        if not tensor.requires_grad
        and _memory(tensor) not in foreign
        and f"a{position}" not in touched
    }
    steady: list[_Line] = []
    rest: list[_Line] = []
    bound: dict[str, frozenset[int]] = {}
    for line in lines:
        if (
            (not line.effect or line.updates)
            and (line.target is not None or line.updates)
            and line.target not in returned
            and _HELD not in line.uses
            and line.uses <= settled
            and not line.memories & foreign
            and line.writes not in foreign
            and not line.memories & given
        ):
            steady.append(line)
            if line.target is not None:
                settled.add(line.target)
                bound[line.target] = line.memories
        else:
            rest.append(line)
    return steady, rest, bound


def _steady_dependencies(
    lines: Sequence[_Line], read: Sequence[str]
) -> tuple[list[int], set[str]]:
    """Find dirty masks and the values read across different masks.

    Parameters
    ----------
    lines : Sequence[_Line]
        The steady lines in order, without in-place updates.
    read : Sequence[str]
        The argument names the lines read. Bit zero marks a cold cache;
        bit ``i + 1`` records a change to argument ``i``.

    Returns
    -------
    tuple[list[int], set[str]]
        Each line's mask and the names read by a line that may run
        without recomputing the value it reads.
    """
    dependencies = {name: 1 << (index + 1) for index, name in enumerate(read)}
    masks: list[int] = []
    across: set[str] = set()
    for line in lines:
        mask = 1
        for name in line.uses:
            mask |= dependencies[name]
        assert line.target is not None
        dependencies[line.target] = mask
        masks.append(mask)
        across.update(name for name in line.uses if dependencies[name] != mask)
    return masks, across


def _changed_steady_lines(
    lines: Sequence[_Line], masks: Sequence[int], origin: Mapping[int, int]
) -> list[tuple[str, int | None]]:
    """Run each sequence of steady lines when any of its inputs changed.

    Parameters
    ----------
    lines : Sequence[_Line]
        The steady lines in order, without in-place updates.
    masks : Sequence[int]
        The dirty mask of each line, in order.
    origin : Mapping[int, int]
        The position of each line in the recorded run, by identity.

    Returns
    -------
    list[tuple[str, int | None]]
        Lines of the generated cache miss branch in their original order.
    """
    body: list[tuple[str, int | None]] = []
    for mask, group in groupby(
        zip(masks, lines, strict=True), key=lambda pair: pair[0]
    ):
        body.append((f"    if _dirty & {mask}:", None))
        body.extend((f"        {line.code}", origin[id(line)]) for _, line in group)
    return body


def _steady_block(
    recorder: _Recorder,
    steady: Sequence[_Line],
    live: set[str],
    origin: Mapping[int, int],
) -> list[tuple[str, int | None]]:
    """The source that reuses or recomputes a graph's steady lines.

    Parameters
    ----------
    recorder : _Recorder
        The recorder, for the graph's constants.
    steady : Sequence[_Line]
        The steady lines, in order.
    live : set[str]
        Names read by guards, the return expression, or a volatile line.
    origin : Mapping[int, int]
        The position of each line in the recorded run, by identity.

    Returns
    -------
    list[tuple[str, int | None]]
        Lines of the graph's body, each with the position of the call it
        makes in the recorded run, if it makes one.
    """
    read = sorted(
        {name for line in steady for name in line.uses if name.startswith("a")},
        key=lambda name: int(name[1:]),
    )
    stores = {line.target for line in steady if line.target is not None}
    immutable = all(line.writes is None for line in steady)
    partial = immutable and len(read) > 1
    masks, across = _steady_dependencies(steady, read) if partial else ([], set())
    if immutable:
        # Lines with the same mask run together, even across separate groups.
        stores &= live | across
    if not stores:
        return [(line.code, origin[id(line)]) for line in steady]
    names = sorted(stores, key=lambda name: int(name[1:]))
    cell = recorder.constant([None])
    ref = recorder.constant(weakref.ref)
    targets = ", ".join(names) + ("," if len(names) == 1 else "")
    same = tuple(
        f"_h[{2 * index}]() is {name} and _h[{2 * index + 1}] == {name}._version"
        for index, name in enumerate(read)
    )
    record = ", ".join(f"{ref}({name}), {name}._version" for name in read)
    truths = [
        (name, value, host) for name, value, host in recorder.truths if name in stores
    ]
    guards = [(name, value) for name, value in recorder.guards if _base(name) in stores]
    # An enclosing capture needs to see how these values depend on the
    # inputs. A cached result would be recorded as a constant.
    capture = recorder.constant(torch._C._len_torch_dispatch_stack)
    block: list[tuple[str, int | None]] = [
        (f"_capturing = {capture}()", None),
        (f"_h = None if _capturing else {cell}[0]", None),
    ]
    if partial:
        # In-place updates can affect several cached names through aliases.
        # Leave those runs in one block so all of their writes replay together.
        changed = " | ".join(
            f"((not ({condition})) << {index + 1})"
            for index, condition in enumerate(same)
        )
        cold = (1 << (len(read) + 1)) - 1
        block.extend(
            [
                (f"_dirty = {cold} if _h is None else {changed}", None),
                ("if _h is not None:", None),
                (f"    {targets} = _h[-1]", None),
                ("if _dirty:", None),
            ]
        )
        block.extend(_changed_steady_lines(steady, masks, origin))
    else:
        unchanged = " and ".join(same) or "True"
        block.extend(
            [
                (f"if _h is not None and {unchanged}:", None),
                (f"    {targets} = _h[-1]", None),
                ("else:", None),
                *((f"    {line.code}", origin[id(line)]) for line in steady),
            ]
        )
    # A steady guard was checked before its value entered the cache.
    truth_masks = (
        {
            line.target: mask
            for line, mask in zip(steady, masks, strict=True)
            if line.target is not None
        }
        if partial
        else {}
    )
    block.extend(
        (f"    {line}", None)
        for line in _checks(recorder, truths, guards, truth_masks=truth_masks)
    )
    block.append(("    if not _capturing:", None))
    block.append(
        (f"        {cell}[0] = ({record}{', ' if record else ''}({targets}))", None)
    )
    return block


def _checks(
    recorder: _Recorder,
    truths: Sequence[tuple[str, bool, bool]],
    guards: Sequence[tuple[str, object]],
    *,
    truth_masks: Mapping[str, int] | None = None,
) -> list[str]:
    """The source that compares a graph's reads of data with the trace's.

    Parameters
    ----------
    recorder : _Recorder
        The recorder, for the graph's constants.
    truths : Sequence[tuple[str, bool, bool]]
        Scalar Boolean tensors, their observed truths, and whether they are on CPU.
    guards : Sequence[tuple[str, object]]
        Other read values and the value each had.
    truth_masks : Mapping[str, int] or None
        The existing cache invalidation mask for each immutable steady truth.

    Returns
    -------
    list[str]
        Lines that raise `_GuardFailed` when a read differs.
    """
    checks: list[str] = []
    if truths:
        if len(truths) == 1 or (
            len(truths) <= 8 and all(host for _, _, host in truths)
        ):
            # A few scalar reads on CPU cost less than packing and reducing
            # them. On an accelerator, one read avoids repeated synchronization.
            mismatches = []
            for name, expected, _ in truths:
                mismatch = f"{'not ' if expected else ''}{name}"
                if truth_masks and (mask := truth_masks.get(name)):
                    mismatch = f"(_dirty & {mask} and {mismatch})"
                mismatches.append(mismatch)
            checks.append(f"if {' or '.join(mismatches)}:")
        else:
            # Keep the comparison as a Boolean tensor until one scalar read
            # so an enclosing ATen graph can guard the same truth.
            names = ", ".join(dict.fromkeys(name for name, _, _ in truths))
            values = [value for _, value, _ in truths]
            if all(values):
                checks.append(
                    f"if not {recorder.constant(torch.all)}("
                    f"{recorder.constant(torch.stack)}([{names}])):"
                )
            elif not any(values):
                checks.append(
                    f"if {recorder.constant(torch.any)}("
                    f"{recorder.constant(torch.stack)}([{names}])):"
                )
            else:
                stacked = ", ".join(name for name, _, _ in truths)
                expected_values = torch.tensor(values)
                checks.append(
                    f"if not {recorder.constant(torch.all)}("
                    f"{recorder.constant(torch.eq)}("
                    f"{recorder.constant(torch.stack)}([{stacked}]), "
                    f"{recorder.constant(expected_values)})):"
                )
        checks.append("    raise _GuardFailed()")
    if guards:
        observed = ", ".join(name for name, _ in guards)
        values = recorder.constant(tuple(value for _, value in guards))
        checks.append(f"if ({observed},) != {values}:")
        checks.append("    raise _GuardFailed()")
    return checks


def _aliased_constant(
    recorder: _Recorder, inputs: Sequence[torch.Tensor]
) -> str | None:
    """Why a graph cannot hold its constants, if one shares an argument's memory.

    A constant that shares memory with an argument was made from it by
    an operation the recorder did not see (a view taken inside a
    transform); held by reference, it would keep the traced argument's
    data.

    Parameters
    ----------
    recorder : _Recorder
        The recorder.
    inputs : Sequence[torch.Tensor]
        The argument tensors.

    Returns
    -------
    str | None
        The refusal, or ``None`` when no constant shares an argument's
        memory.
    """
    memory = _memories(inputs)
    for name in recorder.constants.values():
        value = recorder.namespace[name]
        if (
            isinstance(value, torch.Tensor)
            and id(value) not in recorder.folded
            and _memory(value) in memory
        ):
            return (
                "a tensor the run made from an argument, outside the recorded "
                "calls, is used by a later call"
            )
    return None


def replay_layout(value: torch.Tensor) -> ReplayLayout:
    """The properties a replay must fix when it already fixes shape and dtype.

    A trace may specialize views and read one entry of a broadcast axis
    based on its zero stride. Those operations can differ at the same shape.

    Parameters
    ----------
    value : torch.Tensor
        The tensor.

    Returns
    -------
    ReplayLayout
        Its strides (or its non-strided layout) and gradient flag.
    """
    layout = value.layout
    return (value.stride() if layout == torch.strided else layout, value.requires_grad)


def tensor_layout(value: torch.Tensor) -> Layout:
    """A tensor's layout for replay.

    Parameters
    ----------
    value : torch.Tensor
        The tensor.

    Returns
    -------
    Layout
        Its shape, dtype, device, storage layout, and gradient flag.
    """
    return (tuple(value.shape), value.dtype, value.device, replay_layout(value))


def signature(args: tuple[object, ...], extra: Hashable = ()) -> Hashable:
    """The cache key of a call: everything a recorded run's path depends on.

    Parameters
    ----------
    args : tuple[object, ...]
        The arguments: a pytree of tensors and Python values.
    extra : Hashable
        Anything else the run's Python decisions read.

    Returns
    -------
    Hashable
        The structure of the arguments, every tensor's layout, every
        other leaf's value, the grad mode, the default dtype, and
        ``extra``.
    """
    leaves, tree = pytree.tree_flatten(args)
    return (
        tree,
        tuple(
            tensor_layout(leaf)
            if isinstance(leaf, torch.Tensor)
            else (type(leaf), leaf)
            for leaf in leaves
        ),
        torch.is_grad_enabled(),
        torch.get_default_dtype(),
        extra,
    )


class _Owner(Protocol):
    """Anything a cache keys its graphs by, held weakly."""

    def __hash__(self) -> int:
        """Hash by identity.

        Returns
        -------
        int
            The hash.
        """
        ...


_PATHS = 4
"""The most paths a key keeps graphs of; past it the least recently run is dropped."""


class GraphCache:
    """Traced graphs by owner and key.

    A key holds one graph per path its runs have taken through their reads
    of tensor data, at most four. A run replays the graph of its path; a
    run that takes a path no graph of its key records is recorded, and its
    graph kept in place of the key's least recently run one when the key
    holds four. No run of a key is run eagerly once it is recorded.

    Parameters
    ----------
    capacity : int
        The most keys kept per owner; past it the least recently used key
        is dropped.
    aten_fallback : bool
        Whether a refusal to record a logical graph allows recording its
        ATen calls. With false, a refused layout runs through its callable.
    """

    def __init__(self, capacity: int = 16, *, aten_fallback: bool = True) -> None:
        self.capacity = capacity
        self._aten_fallback = aten_fallback
        self._refused = RefusedRuns[_Owner](capacity)
        self._graphs: weakref.WeakKeyDictionary[
            _Owner, dict[Hashable, list[TracedGraph] | str]
        ] = weakref.WeakKeyDictionary()

    def entries(self, owner: _Owner) -> Mapping[Hashable, TracedGraph | str]:
        """The latest graph, or the refusal, of each key kept for an owner.

        Parameters
        ----------
        owner : _Owner
            The owner.

        Returns
        -------
        Mapping[Hashable, TracedGraph | str]
            Each key's most recently recorded graph, or the reason it is
            not traced.
        """
        return {
            key: entry if isinstance(entry, str) else entry[-1]
            for key, entry in self._graphs.get(owner, {}).items()
        }

    def paths(self, owner: _Owner, key: Hashable) -> tuple[TracedGraph, ...]:
        """The graphs kept for a key, one per path its runs have taken.

        Parameters
        ----------
        owner : _Owner
            The owner.
        key : Hashable
            The key.

        Returns
        -------
        tuple[TracedGraph, ...]
            The graphs, oldest first; empty for a key not traced.
        """
        entry = self._graphs.get(owner, {}).get(key)
        return () if entry is None or isinstance(entry, str) else tuple(entry)

    def call(
        self,
        owner: _Owner,
        key: Hashable,
        fn: Callable[..., T],
        args: tuple[object, ...],
        physical: bool = False,
    ) -> T:
        """Call a function through the graphs of its key.

        The first call with a key runs the function under the recorder and
        keeps the graph; later calls run the graph of their path, and a
        call on a path not yet recorded is recorded.

        Parameters
        ----------
        owner : _Owner
            What the graphs are kept with; they go when it goes.
        key : Hashable
            The key, from `signature`.
        fn : Callable[..., T]
            The function.
        args : tuple[object, ...]
            Its arguments.
        physical : bool
            Record the operations beneath every transform (see `trace`).

        Returns
        -------
        T
            What ``fn(*args)`` returns.

        Raises
        ------
        Exception
            Whatever ``fn(*args)`` raises.
        """
        leaves = pytree.tree_leaves(args)
        tensors = [leaf for leaf in leaves if isinstance(leaf, torch.Tensor)]
        return cast(T, self._run(owner, key, fn, args, tensors, physical))

    def call_flat(
        self,
        owner: _Owner,
        key: Hashable,
        fn: Callable[..., T],
        tensors: tuple[torch.Tensor, ...],
        physical: bool = False,
    ) -> T:
        """Call a function of tensors alone through the graphs of its key.

        `call` for a function whose arguments are all tensors, without
        flattening them; the caller's key must fix everything else the
        run reads, as `signature` does.

        Parameters
        ----------
        owner : _Owner
            What the graphs are kept with; they go when it goes.
        key : Hashable
            The key.
        fn : Callable[..., T]
            The function.
        tensors : tuple[torch.Tensor, ...]
            Its arguments.
        physical : bool
            Record the operations beneath every transform (see `trace`).

        Returns
        -------
        T
            What ``fn(*tensors)`` returns.

        Raises
        ------
        Exception
            Whatever ``fn(*tensors)`` raises.
        """
        return cast(T, self._run(owner, key, fn, tensors, tensors, physical))

    def _run(
        self,
        owner: _Owner,
        key: Hashable,
        fn: Callable[..., object],
        args: tuple[object, ...],
        tensors: Sequence[torch.Tensor],
        physical: bool,
    ) -> object:
        """Run the graph of a call's path, recording the path when it has none.

        Parameters
        ----------
        owner : _Owner
            The owner.
        key : Hashable
            The key.
        fn : Callable[..., object]
            The function.
        args : tuple[object, ...]
            Its arguments.
        tensors : Sequence[torch.Tensor]
            The tensors among them, in order.
        physical : bool
            Record the operations beneath every transform.

        Returns
        -------
        object
            What ``fn(*args)`` returns.
        """
        entry = self._entry(owner, key)
        if isinstance(entry, str):
            if self._aten_fallback:
                return self._refused.call(owner, key, fn, args, tensors)
            return fn(*args)
        graphs = [] if entry is None else entry
        for graph in reversed(graphs):
            try:
                output = graph.call(tensors)
            except _Diverged:
                continue
            if graph is not graphs[-1]:
                graphs.remove(graph)
                graphs.append(graph)
            return output
        result, traced = trace(fn, args, physical)
        if isinstance(traced, str):
            if not graphs:
                self._graphs[owner][key] = traced
            return result
        self._graphs[owner][key] = [*graphs, traced][-_PATHS:]
        return result

    def _entry(self, owner: _Owner, key: Hashable) -> list[TracedGraph] | str | None:
        """The graphs or refusal of a key, made most recent, or room for one.

        Parameters
        ----------
        owner : _Owner
            The owner.
        key : Hashable
            The key.

        Returns
        -------
        list[TracedGraph] | str | None
            The entry, or ``None`` when the key has none yet, in which
            case the least recently used key is dropped if the owner is
            at capacity.
        """
        graphs = self._graphs.get(owner)
        if graphs is None:
            graphs = {}
            self._graphs[owner] = graphs
        entry = graphs.pop(key, None)
        if entry is None:
            if len(graphs) >= self.capacity:
                del graphs[next(iter(graphs))]
            return None
        graphs[key] = entry
        return entry


__all__ = [
    "GraphCache",
    "TraceRefused",
    "TracedGraph",
    "opaque_call",
    "signature",
    "trace",
]
