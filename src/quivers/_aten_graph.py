"""Aten graphs: a value-and-gradient function recorded once and replayed below autograd.

An inference step evaluates the same function of tensors many times at one
layout: a potential's log density and its gradient at a position, an
objective and its gradient at a parameter vector. Each evaluation runs the
program's prepared steps in Python, builds distribution objects, checks
supports, and then runs autograd's backward over the operations it
recorded. For one layout every Python decision comes out the same way,
except the decisions read from tensor data.

`record_graph` runs the function once under a `TorchDispatchMode` and keeps
the aten operations it reached, the backward's included, in the order they
ran. The result, an `AtenGraph`, is a straight-line function of the
function's tensor inputs:

1. **Folding.** An operation none of whose tensor arguments depends on an
   input, or on a tensor that requires a gradient (a learnable parameter),
   computes the same value at every call: its result is kept as a constant
   and the operation is not replayed. A tensor the function read that it
   did not make (a datum, a buffer, a literal) is held by reference, and
   its version counter is checked on every call: an in-place update of it
   makes the graph stale, and the call runs the function itself.
2. **Guards.** A value read from input-dependent tensor data into Python
   (``bool(t)``, ``t.item()``: a support check, a positive-definiteness
   check, a branch on data) is replayed and compared with the value it had
   when the graph was recorded. When one differs the function would have
   taken another path, so the call runs the function itself, which takes
   that path, raises the error it raises, or returns what it returns.
   A data-dependent output shape is checked before any operation can
   use the sizes recorded for that output.
3. **Draws.** A random draw is replayed at every call with its generator
   (the default one when the function used it), in the order the function
   draws, so a replay consumes the generator as the function does and draws
   the same numbers the function would.
4. **Refusals.** A function that updates in place a tensor it did not make,
   or hands input-dependent data to NumPy or to raw storage, cannot be
   replayed from its aten operations; `record_graph` raises `GraphRefused`
   with the reason.
5. **Exact simplification.** A view whose result has its operand's size,
   stride and offset, an alias, and (in a graph with no in-place update) a
   repeated call of a deterministic operation on the same operands are
   replaced by the value they repeat. Nothing is reordered and no
   arithmetic is rewritten, so the replay's results equal the function's
   bit for bit.

The replay calls each operation through the public ``torch`` binding of
its name under `torch.no_grad`, where that binding was checked, at
recording, to dispatch to the same aten overload and to return the same
tensor; otherwise through the overload itself.
"""

from __future__ import annotations

import math
import weakref
from collections.abc import Callable, Hashable, Mapping, Sequence
from threading import Lock
from typing import Protocol, cast, runtime_checkable

import torch
import torch.utils._pytree as pytree
from torch._ops import OpOverload, OpOverloadPacket
from torch.overrides import TorchFunctionMode, _get_current_function_mode_stack
from torch.utils._python_dispatch import TorchDispatchMode

type Scalar = bool | int | float
"""A value read from tensor data into Python."""

type Argument = (
    torch.Tensor
    | Scalar
    | str
    | None
    | torch.dtype
    | torch.device
    | torch.layout
    | torch.memory_format
    | Sequence["Argument"]
)
"""An argument of a recorded aten call."""

type TensorFunction = Callable[..., Sequence[torch.Tensor]]
"""A function of tensors returning a sequence of tensors."""


def _aten(name: str, overload: str) -> OpOverload:
    """An aten overload by operator and overload name.

    Parameters
    ----------
    name : str
        The operator, e.g. ``"view"``.
    overload : str
        The overload, e.g. ``"default"``.

    Returns
    -------
    OpOverload
        ``torch.ops.aten.<name>.<overload>``.
    """
    packet = cast(OpOverloadPacket, getattr(torch.ops.aten, name))
    return cast(OpOverload, getattr(packet, overload))


_SCALAR_READ = _aten("_local_scalar_dense", "default")
"""The operation every read of tensor data into Python reaches."""

_ALIASES = frozenset(
    {
        _aten("alias", "default"),
        _aten("detach", "default"),
        _aten("lift_fresh", "default"),
    }
)
"""Operations whose result is their operand under another name."""

_VIEWS = frozenset(
    {
        _aten("view", "default"),
        _aten("_unsafe_view", "default"),
        _aten("reshape", "default"),
        _aten("expand", "default"),
        _aten("squeeze", "dim"),
        _aten("squeeze", "dims"),
        _aten("squeeze", "default"),
        _aten("unsqueeze", "default"),
        _aten("permute", "default"),
        _aten("t", "default"),
        _aten("transpose", "int"),
        _aten("slice", "Tensor"),
        _aten("select", "int"),
        _aten("diagonal", "default"),
        _aten("unfold", "default"),
        _aten("as_strided", "default"),
        _aten("contiguous", "default"),
    }
)
"""Operations that may return a view of their operand: the graph treats a result
that shares its operand's storage as a view of the operand's root."""

_ESCAPES = frozenset(
    {
        "numpy",
        "__array__",
        "__dlpack__",
        "data_ptr",
        "untyped_storage",
        "storage",
        "_typed_storage",
    }
)
"""Tensor methods that hand a tensor's data outside the dispatcher."""


class GraphRefused(Exception):
    """A function whose recorded run cannot be replayed from its aten operations.

    Parameters
    ----------
    reason : str
        Why the run cannot be replayed.
    """

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class _Call:
    """One recorded aten call.

    Parameters
    ----------
    func : OpOverload
        The overload called.
    args : tuple[Argument, ...]
        Its positional arguments.
    kwargs : dict[str, Argument]
        Its keyword arguments.
    result : torch.Tensor | Scalar | Sequence[torch.Tensor] | None
        What it returned.
    """

    __slots__ = ("func", "args", "kwargs", "result")

    def __init__(
        self,
        func: OpOverload,
        args: tuple[Argument, ...],
        kwargs: dict[str, Argument],
        result: torch.Tensor | Scalar | Sequence[torch.Tensor] | None,
    ) -> None:
        self.func = func
        self.args = args
        self.kwargs = kwargs
        self.result = result


class _Tape(TorchDispatchMode):
    """Records every aten call a run makes, the backward's included.

    Parameters
    ----------
    recording : _Recording
        The dependence record the tape keeps current as calls land.
    """

    def __init__(self, recording: _Recording) -> None:
        super().__init__()
        self.calls: list[_Call] = []
        self.states: list[tuple[torch.Generator, torch.Tensor]] = []
        self._recording = recording
        self._external = {id(tensor): tensor for tensor in recording.inputs}

    def __torch_dispatch__(
        self,
        func: OpOverload,
        types: Sequence[type],
        args: Sequence[Argument] = (),
        kwargs: Mapping[str, Argument] | None = None,
    ) -> torch.Tensor | Scalar | Sequence[torch.Tensor] | None:
        """Run an aten call and record it.

        Parameters
        ----------
        func : OpOverload
            The overload.
        types : Sequence[type]
            The tensor subclasses among the arguments.
        args : Sequence[Argument]
            Positional arguments.
        kwargs : Mapping[str, Argument] | None
            Keyword arguments.

        Returns
        -------
        torch.Tensor | Scalar | Sequence[torch.Tensor] | None
            The call's result.

        Raises
        ------
        GraphRefused
            If the call would mutate storage from outside the recording.
        """
        del types
        call = _Call(func, tuple(args), dict(kwargs or {}), None)
        recording = self._recording
        operands = _tensors(cast(Argument, (call.args, call.kwargs)))
        for tensor in operands:
            if id(tensor) not in recording.produced:
                self._external[id(tensor)] = tensor
        # The caller retries a refused recording. Discovering the write
        # during compilation would apply it twice, even through a view.
        if func._schema.is_mutable:
            foreign = {_storage(tensor) for tensor in self._external.values()}
            if any(_storage(tensor) in foreign for tensor in _written(call)):
                raise GraphRefused(
                    f"{func} updates in place a tensor the graph does not make"
                )
        if _draws(func):
            generator = _generator(call)
            if not any(seen is generator for seen, _ in self.states):
                self.states.append((generator, generator.get_state()))
        result = func(*args, **call.kwargs)
        call.result = result
        self.calls.append(call)
        reads = any(recording.depends(tensor) for tensor in operands)
        for tensor in _tensors(result):
            recording.produced.add(id(tensor))
            if reads:
                recording.dependent.add(id(tensor))
        return result


class _Sources(TorchFunctionMode):
    """Refuses a run that hands input-dependent data outside the dispatcher.

    A dependent tensor's data handed to NumPy, DLPack or raw storage could
    come back as a tensor no recorded call made, so the run is refused.

    Parameters
    ----------
    recording : _Recording
        The dependence record of the run.
    """

    def __init__(self, recording: _Recording) -> None:
        super().__init__()
        self._recording = recording

    def __torch_function__(
        self,
        func: Callable[..., object],
        types: Sequence[type],
        args: Sequence[object] = (),
        kwargs: Mapping[str, object] | None = None,
    ) -> object:
        """Refuse an escape of dependent data, else call through.

        Parameters
        ----------
        func : Callable[..., object]
            The torch-level callable.
        types : Sequence[type]
            The tensor subclasses among the arguments.
        args : Sequence[object]
            Positional arguments.
        kwargs : Mapping[str, object] | None
            Keyword arguments.

        Returns
        -------
        object
            What ``func`` returns.

        Raises
        ------
        GraphRefused
            If ``func`` hands an input-dependent tensor's data to NumPy, to
            DLPack, or to raw storage.
        """
        del types
        name = getattr(func, "__name__", "")
        subject = args[0] if args else None
        dependent = isinstance(subject, torch.Tensor) and self._recording.depends(
            subject
        )
        if name in _ESCAPES and dependent:
            raise GraphRefused(
                f"the run reads input-dependent data through Tensor.{name}, "
                "outside the operations a graph replays"
            )
        return func(*args, **(kwargs or {}))


def recording_aten() -> bool:
    """Whether the current call is recording a physical ATen graph."""
    return any(
        isinstance(mode, _Sources) for mode in _get_current_function_mode_stack()
    )


class _Recording:
    """The tensors a recording run has seen, by identity.

    Parameters
    ----------
    inputs : Sequence[torch.Tensor]
        The run's inputs.
    """

    def __init__(self, inputs: Sequence[torch.Tensor]) -> None:
        self.inputs = tuple(inputs)
        self.produced: set[int] = set()
        self.dependent: set[int] = {id(tensor) for tensor in inputs}

    def depends(self, tensor: torch.Tensor) -> bool:
        """Whether a tensor's value depends on an input, as recorded so far.

        Parameters
        ----------
        tensor : torch.Tensor
            The tensor.

        Returns
        -------
        bool
            Whether it is an input, requires a gradient (a parameter read
            by reference), or is the result of a call reading one.
        """
        return id(tensor) in self.dependent or tensor.requires_grad


def _tensors(
    value: Argument | Sequence[torch.Tensor] | Scalar | None,
) -> list[torch.Tensor]:
    """The tensors at the leaves of an argument or a result.

    Parameters
    ----------
    value : Argument | Sequence[torch.Tensor] | Scalar | None
        The argument or result.

    Returns
    -------
    list[torch.Tensor]
        Its tensor leaves, in order.
    """
    leaves, _ = pytree.tree_flatten(value)
    return [leaf for leaf in leaves if isinstance(leaf, torch.Tensor)]


def _written(call: _Call) -> list[torch.Tensor]:
    """The tensors a call updates in place.

    Parameters
    ----------
    call : _Call
        The call.

    Returns
    -------
    list[torch.Tensor]
        Each argument the overload's schema marks as written.
    """
    written: list[torch.Tensor] = []
    schema = call.func._schema
    for index, argument in enumerate(schema.arguments):
        info = argument.alias_info
        if info is None or not info.is_write:
            continue
        if argument.kwarg_only or index >= len(call.args):
            value = call.kwargs.get(argument.name)
        else:
            value = call.args[index]
        written.extend(_tensors(cast(Argument, value)))
    return written


def _storage(tensor: torch.Tensor) -> int:
    """The address of a tensor's storage, shared by all its views.

    Parameters
    ----------
    tensor : torch.Tensor
        The tensor.

    Returns
    -------
    int
        Its storage's data pointer.
    """
    return tensor.untyped_storage().data_ptr()


def _generator(call: _Call) -> torch.Generator:
    """The generator a recorded random draw read.

    Parameters
    ----------
    call : _Call
        A call of an overload that draws, made or about to be made.

    Returns
    -------
    torch.Generator
        The generator passed to the call, or the default generator of the
        device of its result, else of its tensor operands, else of its
        ``device`` argument, else of the CPU.

    Raises
    ------
    GraphRefused
        If the call passed no generator and its result lives on a device
        whose default generator cannot be read and restored here.
    """
    for value in (*call.args, *call.kwargs.values()):
        if isinstance(value, torch.Generator):
            return value
    placed = _tensors(call.result) or _tensors(cast(Argument, (call.args, call.kwargs)))
    named = call.kwargs.get("device")
    if placed:
        device = placed[0].device
    elif isinstance(named, torch.device | str):
        device = torch.device(named)
    else:
        device = torch.device("cpu")
    if device.type == "cpu":
        return torch.default_generator
    if device.type == "cuda":
        index = torch.cuda.current_device() if device.index is None else device.index
        return torch.cuda.default_generators[index]
    raise GraphRefused(
        f"{call.func} draws from the default generator of {device}, which a "
        "graph cannot restore when a guard sends the call to the function"
    )


def _draws(func: OpOverload) -> bool:
    """Whether an overload draws random numbers.

    Parameters
    ----------
    func : OpOverload
        The overload.

    Returns
    -------
    bool
        Whether its tags mark it as seeded by a generator.
    """
    return torch.Tag.nondeterministic_seeded in func.tags


def _same_layout(result: torch.Tensor, operand: torch.Tensor) -> bool:
    """Whether a view's result is its operand: same storage, size, stride, offset.

    Parameters
    ----------
    result : torch.Tensor
        The view's result.
    operand : torch.Tensor
        Its operand.

    Returns
    -------
    bool
        Whether the two describe the same elements in the same layout.
    """
    return (
        result.dtype == operand.dtype
        and result.shape == operand.shape
        and result.stride() == operand.stride()
        and result.storage_offset() == operand.storage_offset()
        and result.untyped_storage().data_ptr() == operand.untyped_storage().data_ptr()
    )


class _Node:
    """One replayed call of the graph.

    Parameters
    ----------
    call : _Call
        The recorded call.
    """

    __slots__ = ("call", "names", "callee", "binding")

    def __init__(self, call: _Call) -> None:
        self.call = call
        self.names: list[str] = []
        self.callee: Callable[..., object] = call.func._op
        self.binding = False


class _Guard:
    """A read of dependent tensor data and the value it had when recorded.

    Parameters
    ----------
    tensor : torch.Tensor
        The one-element tensor read, as recorded.
    value : Scalar
        What the read returned.
    """

    __slots__ = ("tensor", "value", "name")

    def __init__(self, tensor: torch.Tensor, value: Scalar) -> None:
        self.tensor = tensor
        self.value = value
        self.name = ""


_NAMESPACES: tuple[object, ...] = tuple(
    getattr(torch._C, name)
    for name in (
        "_VariableFunctions",
        "TensorBase",
        "_nn",
        "_special",
        "_linalg",
        "_fft",
    )
)
"""Where the public torch bindings of aten operators live, in the order tried."""


def _bindings(func: OpOverload) -> list[Callable[..., object]]:
    """The public torch functions named as an overload's operator.

    Parameters
    ----------
    func : OpOverload
        The overload.

    Returns
    -------
    list[Callable[..., object]]
        The callable of that name in each of `_NAMESPACES` that has one
        (a ``torch`` function, a tensor method, an ``nn``, ``special``,
        ``linalg`` or ``fft`` function), in that order.
    """
    name = func._schema.name.split("::", 1)[-1]
    found: list[Callable[..., object]] = []
    for namespace in _NAMESPACES:
        candidate = getattr(namespace, name, None)
        if callable(candidate):
            found.append(cast(Callable[..., object], candidate))
    return found


def _identical(
    left: torch.Tensor | Scalar | Sequence[torch.Tensor] | None,
    right: object,
) -> bool:
    """Whether two call results are the same tensors, bit for bit.

    Parameters
    ----------
    left : torch.Tensor | Scalar | Sequence[torch.Tensor] | None
        The recorded result.
    right : object
        A replayed result.

    Returns
    -------
    bool
        Whether both are tensors (or sequences of tensors) of the same
        dtype, shape, stride and values (NaN equal to NaN).
    """
    if isinstance(left, torch.Tensor):
        return (
            isinstance(right, torch.Tensor)
            and left.dtype == right.dtype
            and left.shape == right.shape
            and left.stride() == right.stride()
            and bool(torch.equal(left, right) or _equal_with_nan(left, right))
        )
    if isinstance(left, (tuple, list)):
        return (
            isinstance(right, (tuple, list))
            and len(left) == len(right)
            and all(_identical(a, b) for a, b in zip(left, right, strict=True))
        )
    return False


def _equal_with_nan(left: torch.Tensor, right: torch.Tensor) -> bool:
    """Whether two tensors are equal where NaN equals NaN.

    Parameters
    ----------
    left : torch.Tensor
        A tensor.
    right : torch.Tensor
        A tensor of the same dtype and shape.

    Returns
    -------
    bool
        Whether they agree elementwise, NaNs in the same places.
    """
    if not (left.is_floating_point() or left.is_complex()):
        return False
    return bool(torch.equal(torch.isnan(left), torch.isnan(right))) and bool(
        torch.equal(torch.nan_to_num(left), torch.nan_to_num(right))
    )


class _Single(TorchDispatchMode):
    """Records the overloads one call of a binding reaches."""

    def __init__(self) -> None:
        super().__init__()
        self.reached: list[OpOverload] = []

    def __torch_dispatch__(
        self,
        func: OpOverload,
        types: Sequence[type],
        args: Sequence[Argument] = (),
        kwargs: Mapping[str, Argument] | None = None,
    ) -> torch.Tensor | Scalar | Sequence[torch.Tensor] | None:
        """Run an aten call and note its overload.

        Parameters
        ----------
        func : OpOverload
            The overload.
        types : Sequence[type]
            The tensor subclasses among the arguments.
        args : Sequence[Argument]
            Positional arguments.
        kwargs : Mapping[str, Argument] | None
            Keyword arguments.

        Returns
        -------
        torch.Tensor | Scalar | Sequence[torch.Tensor] | None
            The call's result.
        """
        del types
        self.reached.append(func)
        return func(*args, **dict(kwargs or {}))


def _binding_agrees(call: _Call, binding: Callable[..., object]) -> bool:
    """Whether a public binding replays a recorded call exactly.

    Parameters
    ----------
    call : _Call
        The recorded call, with its operands still alive.
    binding : Callable[..., object]
        The public torch function of the call's operator.

    Returns
    -------
    bool
        Whether calling ``binding`` on the recorded operands under
        `torch.no_grad` reaches exactly the recorded overload and returns
        a result identical to the recorded one.
    """
    single = _Single()
    try:
        with torch.no_grad(), single:
            result = binding(*call.args, **call.kwargs)
    except TypeError, RuntimeError, ValueError:
        return False
    return single.reached == [call.func] and _identical(call.result, result)


class AtenGraph:
    """A function of tensors replayed as the aten calls of one recorded run.

    Built by `record_graph`. `run` returns the function's results at new
    inputs of the recorded layout, or ``None`` when a guard finds that the
    function would take another path there, or when a tensor the graph
    holds by reference has been updated in place since the recording.
    ``source`` holds the generated function's text, ``operations`` the
    number of aten calls it makes.

    Parameters
    ----------
    code : Callable[..., tuple[torch.Tensor, ...] | None]
        The straight-line function, which can exit on a changed output shape.
    live : tuple[torch.Tensor, ...]
        Tensors the generated function reads by reference on every call
        (those that require a gradient), after the inputs.
    held : tuple[tuple[torch.Tensor, int], ...]
        Each tensor the graph folded or reads by reference that the run did
        not make, with its version counter when recorded.
    outputs : int
        How many results the function returns.
    checks : tuple[Scalar, ...]
        The value each guard read had when recorded, in the order the
        generated function returns the guards after the results.
    combined : bool
        Whether the generated function returns the guards whose recorded
        value is a boolean as one combined flag (true when all agree)
        before the remaining guards.
    operations : int
        How many aten calls the generated function makes.
    generators : tuple[torch.Generator, ...]
        The generators the graph's random draws read, restored when a
        guard sends the call to the function so that the function draws
        what it would have drawn.
    """

    def __init__(
        self,
        code: Callable[..., tuple[torch.Tensor, ...] | None],
        live: tuple[torch.Tensor, ...],
        held: tuple[tuple[torch.Tensor, int], ...],
        outputs: int,
        checks: tuple[Scalar, ...],
        combined: bool,
        operations: int,
        generators: tuple[torch.Generator, ...],
    ) -> None:
        self._generators = generators
        self._code = code
        self.source = ""
        self._live = live
        self._held = held
        self._outputs = outputs
        self._checks = checks
        self._combined = combined
        self.operations = operations
        self.stale = False

    @property
    def live(self) -> tuple[torch.Tensor, ...]:
        """The tensors that require a gradient, read by reference at every call.

        Returns
        -------
        tuple[torch.Tensor, ...]
            The tensors, in the order the generated function takes them.
        """
        return self._live

    def run(self, inputs: Sequence[torch.Tensor]) -> tuple[torch.Tensor, ...] | None:
        """The function's results at inputs of the recorded layout.

        Parameters
        ----------
        inputs : Sequence[torch.Tensor]
            The inputs, in the order and layout of the recording.

        Returns
        -------
        tuple[torch.Tensor, ...] | None
            The results, or ``None`` when the function itself must run:
            a guard read a value other than the recorded one, a
            factorization failed, or a tensor the graph holds was updated
            in place (the graph is then `stale`).
        """
        for tensor, version in self._held:
            if tensor._version != version:
                self.stale = True
                return None
        states = [generator.get_state() for generator in self._generators]
        try:
            with torch.no_grad():
                produced = self._code(*inputs, *self._live)
        except torch.linalg.LinAlgError:
            produced = None
        if produced is not None and self._holds(produced):
            return tuple(produced[: self._outputs])
        for generator, state in zip(self._generators, states, strict=True):
            generator.set_state(state)
        return None

    def _holds(self, produced: tuple[torch.Tensor, ...]) -> bool:
        """Whether every guard read its recorded value.

        Parameters
        ----------
        produced : tuple[torch.Tensor, ...]
            The generated function's results, then its guards.

        Returns
        -------
        bool
            Whether the combined flag holds and each numeric read equals
            its recorded value (NaN equal to NaN).
        """
        position = self._outputs
        if self._combined:
            if not bool(produced[position]):
                return False
            position += 1
        for expected, read in zip(self._checks, produced[position:], strict=True):
            value = read.item()
            if value != expected and not (
                isinstance(value, float)
                and isinstance(expected, float)
                and math.isnan(value)
                and math.isnan(expected)
            ):
                return False
        return True


def record_graph(
    function: TensorFunction,
    inputs: Sequence[torch.Tensor],
    admit: Callable[[AtenGraph], None] | None = None,
) -> tuple[AtenGraph, tuple[torch.Tensor, ...]]:
    """Run a function once and compile its aten calls to an `AtenGraph`.

    Parameters
    ----------
    function : TensorFunction
        A function of the inputs returning a sequence of tensors. Whatever
        it does in Python besides calling torch must depend only on its
        inputs' layouts and on values it reads from tensor data (which
        become guards); Python state that changes between calls (a
        temperature held in a float, a counter) must not reach it.
    inputs : Sequence[torch.Tensor]
        The inputs to run it at.
    admit : Callable[[AtenGraph], None] | None
        A caller's own condition on the compiled graph, raising
        `GraphRefused` when it fails; checked before the generators are
        given up, so a refusal restores them as any other does.

    Returns
    -------
    tuple[AtenGraph, tuple[torch.Tensor, ...]]
        The graph, and the function's results at ``inputs`` from the
        recording run.

    Raises
    ------
    GraphRefused
        If the run updates in place a tensor it did not make, reads input-dependent data outside the dispatcher,
        returns something other than tensors, or reads tensor data into
        Python through an operation other than a scalar read.
    Exception
        Any error ``function`` raises; nothing is recorded then. Whenever
        this raises, the generators the run drew from are restored to
        their states before it, so a caller that then runs ``function``
        itself draws what the run drew.
    """
    recording = _Recording(inputs)
    tape = _Tape(recording)
    try:
        with _Sources(recording), tape:
            results = tuple(function(*inputs))
        if not all(isinstance(result, torch.Tensor) for result in results):
            raise GraphRefused("the function returns something other than tensors")
        graph = _compile(tape.calls, recording, results)
        if admit is not None:
            admit(graph)
    except BaseException:
        # The caller runs the function's own path next: it draws what the
        # recording drew, as a function called once would.
        for generator, state in tape.states:
            generator.set_state(state)
        raise
    return graph, results


def _compile(
    calls: list[_Call], recording: _Recording, results: tuple[torch.Tensor, ...]
) -> AtenGraph:
    """Compile a tape to an `AtenGraph`.

    Parameters
    ----------
    calls : list[_Call]
        The recorded calls, in order.
    recording : _Recording
        The inputs and the tensors the run made.
    results : tuple[torch.Tensor, ...]
        The function's results.

    Returns
    -------
    AtenGraph
        The graph.

    Raises
    ------
    GraphRefused
        As `record_graph` raises it.
    """
    inputs = recording.inputs
    names: dict[int, str] = {
        id(tensor): f"i{index}" for index, tensor in enumerate(inputs)
    }
    namespace: dict[str, object] = {}
    held: dict[int, torch.Tensor] = {}
    live: dict[int, torch.Tensor] = {}
    nodes: list[_Node] = []
    guards: list[_Guard] = []
    generators: list[torch.Generator] = []
    storages: dict[int, torch.Tensor] = {
        _storage(tensor): tensor for tensor in inputs if tensor.numel()
    }
    overwritten: set[int] = set()
    targets = {_storage(tensor) for call in calls for tensor in _written(call)}

    def external(tensor: torch.Tensor) -> None:
        """Note a tensor the run read but did not make.

        Parameters
        ----------
        tensor : torch.Tensor
            The tensor.
        """
        if id(tensor) in recording.produced or id(tensor) in names:
            return
        source = storages.get(_storage(tensor)) if tensor.numel() else None
        if source is not None:
            # A tensor made outside the dispatcher over the storage of one
            # the graph computes or reads by reference (a parameter's data
            # wrapped anew, a subclass made over a clone): the graph views
            # the same elements of its source at every call.
            if source.dtype != tensor.dtype:
                raise GraphRefused(
                    "the run reinterprets the storage of an input-dependent "
                    f"tensor as {tensor.dtype}"
                )
            nodes.append(
                _Node(
                    _Call(
                        _aten("as_strided", "default"),
                        (
                            source,
                            list(tensor.shape),
                            list(tensor.stride()),
                            tensor.storage_offset(),
                        ),
                        {},
                        tensor,
                    )
                )
            )
            names[id(tensor)] = ""
            return
        if tensor.requires_grad:
            live[id(tensor)] = tensor
            storages.setdefault(_storage(tensor), tensor)
        else:
            held[id(tensor)] = tensor

    def dependent(tensor: torch.Tensor) -> bool:
        """Whether a tensor's value is computed by the graph at each call.

        Parameters
        ----------
        tensor : torch.Tensor
            The tensor.

        Returns
        -------
        bool
            Whether it is an input, is read by reference, or is the result
            of a replayed call.
        """
        return id(tensor) in names or id(tensor) in live

    for call in calls:
        operands = _tensors(cast(Argument, (call.args, call.kwargs)))
        for tensor in operands:
            external(tensor)
        # A random draw is replayed at every call, from the same generator,
        # so each replay draws afresh where the function would.
        # A buffer the run fills in place is made afresh at every call; a
        # buffer made from its operand's layout alone is otherwise constant.
        reads = (
            _draws(call.func)
            or any(_storage(tensor) in targets for tensor in _tensors(call.result))
            or (
                call.func not in _METADATA_FACTORIES
                and any(dependent(tensor) for tensor in operands)
            )
        )
        written = _written(call)
        if written:
            overwritten.update(_storage(tensor) for tensor in written)
            foreign = {
                _storage(tensor) for tensor in (*inputs, *live.values(), *held.values())
            }
            for tensor in written:
                if not dependent(tensor) or _storage(tensor) in foreign:
                    raise GraphRefused(
                        f"{call.func} updates in place a tensor the graph does not make"
                    )
        if not reads:
            continue
        chosen = _selected(call, lambda tensor: not dependent(tensor))
        if chosen is not None and not (
            isinstance(chosen, torch.Tensor) and dependent(chosen)
        ):
            # A selection by a uniform constant mask of a constant operand
            # returns the same tensor at every call.
            continue
        if _draws(call.func):
            generator = _generator(call)
            if all(generator is not known for known in generators):
                generators.append(generator)
        if call.func is _SCALAR_READ:
            (operand,) = call.args
            assert isinstance(operand, torch.Tensor)
            value = call.result
            if not isinstance(value, (bool, int, float)):
                raise GraphRefused(f"a scalar read returned {type(value).__name__}")
            guards.append(_Guard(operand, value))
            continue
        result = call.result
        if not isinstance(result, (torch.Tensor, tuple, list)) or (
            isinstance(result, (tuple, list))
            and not all(
                isinstance(item, torch.Tensor) or item is None for item in result
            )
        ):
            raise GraphRefused(
                f"{call.func} reads input-dependent data and returns "
                f"{type(result).__name__}, which a graph cannot guard"
            )
        node = _Node(call)
        nodes.append(node)
        for tensor in _tensors(result):
            names[id(tensor)] = ""
            if tensor.numel():
                storages.setdefault(_storage(tensor), tensor)

    for tensor in results:
        external(tensor)

    return _generate(
        nodes,
        guards,
        inputs,
        tuple(live.values()),
        held,
        results,
        overwritten,
        namespace,
        tuple(generators),
    )


class _Line:
    """One line of generated code.

    Parameters
    ----------
    target : str or None
        The name it binds, if any.
    code : str
        Its text.
    uses : set[str]
        The names it reads.
    effect : bool
        Whether it must run when nothing reads its target: an in-place
        update, a draw, or a check that can end the replay.
    """

    __slots__ = ("target", "code", "uses", "effect")

    def __init__(
        self, target: str | None, code: str, uses: set[str], effect: bool
    ) -> None:
        self.target = target
        self.code = code
        self.uses = uses
        self.effect = effect


_AS_STRIDED = _aten("as_strided", "default")
"""A view of a tensor's storage at a given size, stride and offset."""

_CLONE = _aten("clone", "default")
"""A copy of a tensor."""

_METADATA_FACTORIES = frozenset(
    {
        _aten("zeros_like", "default"),
        _aten("ones_like", "default"),
        _aten("full_like", "default"),
        _aten("new_zeros", "default"),
        _aten("new_ones", "default"),
        _aten("new_full", "default"),
    }
)
"""Operations whose result depends on their operand's layout, not its values."""

_WHERE = _aten("where", "self")
"""Elementwise selection by a boolean mask."""

_POWER = _aten("pow", "Tensor_Scalar")
"""A tensor raised to a scalar power."""


def _layout_of(tensor: torch.Tensor) -> tuple[torch.Size, torch.dtype, tuple[int, ...]]:
    """A tensor's shape, dtype and strides.

    Parameters
    ----------
    tensor : torch.Tensor
        The tensor.

    Returns
    -------
    tuple[torch.Size, torch.dtype, tuple[int, ...]]
        What two tensors must share for one to stand for the other.
    """
    return tensor.shape, tensor.dtype, tensor.stride()


def _selected(call: _Call, constant: Callable[[torch.Tensor], bool]) -> Argument:
    """The operand a selection by a uniform constant mask returns, if any.

    Parameters
    ----------
    call : _Call
        A recorded call.
    constant : Callable[[torch.Tensor], bool]
        Whether a tensor is the same at every call of the graph.

    Returns
    -------
    Argument
        For ``where(mask, a, b)`` with a constant boolean mask that is
        all true, ``a``; all false, ``b``; otherwise ``None``.
    """
    if call.func is not _WHERE or len(call.args) != 3:
        return None
    mask = call.args[0]
    if not (
        isinstance(mask, torch.Tensor) and mask.dtype == torch.bool and constant(mask)
    ):
        return None
    if mask.numel() and bool(mask.all()):
        return call.args[1]
    if not bool(mask.any()):
        return call.args[2]
    return None


def _same_value(
    call: _Call, computed: Callable[[torch.Tensor], bool]
) -> torch.Tensor | None:
    """An operand a call returns unchanged, element for element and in layout.

    Parameters
    ----------
    call : _Call
        A recorded call.
    computed : Callable[[torch.Tensor], bool]
        Whether a tensor is computed or read at each call of the graph.

    Returns
    -------
    torch.Tensor | None
        The operand whose shape, dtype, strides and values the result has:
        the selected operand of a selection by a uniform constant mask, or
        the base of a power with exponent one; ``None`` otherwise.
    """
    result = call.result
    if not isinstance(result, torch.Tensor):
        return None
    chosen = _selected(call, lambda tensor: not computed(tensor))
    if (
        chosen is None
        and call.func is _POWER
        and len(call.args) == 2
        and call.args[1] == 1
    ):
        chosen = call.args[0]
    if isinstance(chosen, torch.Tensor) and _layout_of(chosen) == _layout_of(result):
        return chosen
    return None


_ADVANCED_INDEX = frozenset({_aten("index", "Tensor"), _aten("index", "Tensor_out")})


def _dynamic_shape(call: _Call) -> bool:
    """Whether the recorded call can change shape with its operands' values.

    Parameters
    ----------
    call : _Call
        The operation and its recorded arguments.

    Returns
    -------
    bool
        Whether to check the result shape before replaying its uses.
    """
    if call.func in _ADVANCED_INDEX:
        # Integer indices fix the result shape. A mask's number of true
        # entries determines one of its extents.
        indices = call.args[1] if len(call.args) > 1 else call.kwargs["indices"]
        return any(
            index.dtype in (torch.bool, torch.uint8)
            for index in _tensors(cast(Argument, indices))
        )
    return torch.Tag.dynamic_output_shape in call.func.tags


def _generate(
    nodes: list[_Node],
    guards: list[_Guard],
    inputs: tuple[torch.Tensor, ...],
    live: tuple[torch.Tensor, ...],
    held: dict[int, torch.Tensor],
    results: tuple[torch.Tensor, ...],
    overwritten: set[int],
    namespace: dict[str, object],
    generators: tuple[torch.Generator, ...],
) -> AtenGraph:
    """Generate the straight-line code of a graph.

    Parameters
    ----------
    nodes : list[_Node]
        The replayed calls, in order.
    guards : list[_Guard]
        The scalar reads of dependent data.
    inputs : tuple[torch.Tensor, ...]
        The inputs.
    live : tuple[torch.Tensor, ...]
        Tensors read by reference on every call.
    held : dict[int, torch.Tensor]
        Tensors the run read but did not make, by identity; folded
        constants were computed from them, so each is checked.
    results : tuple[torch.Tensor, ...]
        The function's results.
    overwritten : set[int]
        The storages a replayed call updates in place; a tensor over one
        of them is never replaced by another that has its value.
    namespace : dict[str, object]
        The generated code's globals, filled here.
    generators : tuple[torch.Generator, ...]
        The generators the replayed draws read.

    Returns
    -------
    AtenGraph
        The graph.
    """
    names: dict[int, str] = {}
    parameters: list[str] = []
    for index, tensor in enumerate(inputs):
        names[id(tensor)] = f"i{index}"
        parameters.append(f"i{index}")
    for index, tensor in enumerate(live):
        names[id(tensor)] = f"p{index}"
        parameters.append(f"p{index}")

    def constant(tensor: torch.Tensor) -> str:
        """Name a folded or held tensor in the generated code.

        Parameters
        ----------
        tensor : torch.Tensor
            The tensor.

        Returns
        -------
        str
            Its name.
        """
        name = names.get(id(tensor))
        if name is not None:
            return name
        name = f"k{len(namespace)}"
        namespace[name] = tensor
        names[id(tensor)] = name
        return name

    def text(value: object) -> str:
        """The source of an argument.

        Parameters
        ----------
        value : object
            The argument.

        Returns
        -------
        str
            Its source text.
        """
        if isinstance(value, torch.Tensor):
            found = names.get(id(value))
            name = found if found else constant(value)
            uses.add(name.split("[", 1)[0])
            return name
        if isinstance(value, list):
            return "[" + ", ".join(text(item) for item in value) + "]"
        if isinstance(value, tuple):
            return "(" + "".join(f"{text(item)}, " for item in value) + ")"
        if isinstance(value, (bool, int, str)) or value is None:
            return repr(value)
        if isinstance(value, float):
            if math.isfinite(value):
                return repr(value)
        name = f"k{len(namespace)}"
        namespace[name] = value
        return name

    lines: list[_Line] = []
    seen: dict[tuple[object, ...], tuple[list[str], bool]] = {}
    roots: dict[int, torch.Tensor] = {}
    returned_storages = {_storage(tensor) for tensor in results if tensor.numel()}
    uses: set[str] = set()

    def free(value: object) -> bool:
        """Whether no replayed call updates a value's storage in place.

        Parameters
        ----------
        value : object
            A recorded value.

        Returns
        -------
        bool
            Whether the value is not a tensor, or its storage is never
            overwritten.
        """
        return not isinstance(value, torch.Tensor) or _storage(value) not in overwritten

    def computed(tensor: torch.Tensor) -> bool:
        """Whether the graph computes or reads a tensor at each call.

        Parameters
        ----------
        tensor : torch.Tensor
            The tensor.

        Returns
        -------
        bool
            Whether its name is an input, a live tensor, or a line's target.
        """
        name = names.get(id(tensor))
        return name is not None and not name.startswith("k")

    for index, node in enumerate(nodes):
        call = node.call
        result = call.result
        operands = _tensors(cast(Argument, (call.args, call.kwargs)))
        same = _same_value(call, computed)
        if same is not None and free(same) and free(result):
            names[id(result)] = text(same)
            continue
        operand = operands[0] if operands else None
        offset: str | None = None
        if (
            (call.func in _ALIASES or call.func in _VIEWS)
            and isinstance(result, torch.Tensor)
            and operand is not None
            and operand is call.args[0]
            and result.numel()
            and _storage(result) == _storage(operand)
        ):
            # A view of a view is a view of their root: the graph views the
            # root directly, so a chain of views costs one call, and a view
            # with its root's layout costs none.
            root = roots.get(id(operand), operand)
            if free(result) and free(root) and _same_layout(result, root):
                names[id(result)] = text(root)
                continue
            roots[id(result)] = root
            if root is not operand or call.func is _AS_STRIDED:
                call = _Call(
                    _AS_STRIDED,
                    (
                        root,
                        list(result.shape),
                        list(result.stride()),
                        result.storage_offset(),
                    ),
                    {},
                    result,
                )
                if names.get(id(root), "k")[0] in "ip":
                    # An input or a tensor read by reference may sit at
                    # another offset of its storage at the next call: the
                    # view keeps its place relative to the root's.
                    relative = result.storage_offset() - root.storage_offset()
                    offset = f"{text(root)}.storage_offset() + {relative}"
        if (
            call.func is _CLONE
            and isinstance(result, torch.Tensor)
            and operand is not None
            and free(result)
            and free(operand)
            and _layout_of(result) == _layout_of(operand)
            and _storage(result) not in returned_storages
        ):
            # A copy nothing overwrites and no result shares is its source.
            names[id(result)] = text(operand)
            continue
        uses = set()
        arguments = [text(argument) for argument in call.args]
        if offset is not None:
            arguments[3] = offset
        keywords = [f"{key}={text(value)}" for key, value in call.kwargs.items()]
        signature = (call.func, *arguments, *keywords)
        if (
            not _draws(call.func)
            and signature in seen
            and all(free(tensor) for tensor in _tensors(result))
            and seen[signature][1]
        ):
            for tensor, name in zip(_tensors(result), seen[signature][0], strict=True):
                names[id(tensor)] = name
            continue
        callee: Callable[..., object] = call.func._op
        if not _written(call) and not _draws(call.func):
            for binding in _bindings(call.func):
                if _binding_agrees(call, binding):
                    callee = binding
                    break
        namespace[f"f{index}"] = callee
        source = f"f{index}({', '.join([*arguments, *keywords])})"
        effect = bool(_written(call)) or _draws(call.func)
        if isinstance(result, torch.Tensor):
            target = f"t{index}"
            lines.append(_Line(target, f"{target} = {source}", uses, effect))
            names[id(result)] = target
            seen[signature] = ([target], free(result))
        else:
            target = f"r{index}"
            lines.append(_Line(target, f"{target} = {source}", uses, effect))
            produced: list[str] = []
            assert isinstance(result, (tuple, list))
            for position, item in enumerate(result):
                if isinstance(item, torch.Tensor):
                    names[id(item)] = f"{target}[{position}]"
                    produced.append(f"{target}[{position}]")
            seen[signature] = (
                produced,
                all(free(item) for item in _tensors(result)),
            )

        if _dynamic_shape(call):
            comparisons = [
                f"{names[id(item)]}.shape != {tuple(item.shape)!r}"
                for item in _tensors(result)
            ]
            if comparisons:
                condition = " or ".join(comparisons)
                lines.append(
                    _Line(None, f"if {condition}: return None", {target}, True)
                )

    uses = set()
    outputs = [text(tensor) for tensor in results]
    flags = [guard for guard in guards if isinstance(guard.value, bool)]
    others = [guard for guard in guards if not isinstance(guard.value, bool)]
    returned = list(outputs)
    combined = False
    if flags:
        combined = True
        shape = tuple(flags[0].tensor.shape)
        terms = []
        for guard in flags:
            term = text(guard.tensor)
            if guard.tensor.shape != shape:
                term = f"{term}.reshape({shape!r})"
            terms.append(term if guard.value else f"VF.logical_not({term})")
        namespace["VF"] = torch._C._VariableFunctions
        if len(terms) == 1:
            flag = f"g = {terms[0]}"
        else:
            flag = f"g = VF.all(VF.stack([{', '.join(terms)}]))"
        lines.append(_Line("g", flag, set(uses), False))
        returned.append("g")
    returned.extend(text(guard.tensor) for guard in others)
    live_names = {item.split("[", 1)[0] for item in returned} | uses
    kept: list[str] = []
    for line in reversed(lines):
        if line.effect or line.target in live_names:
            kept.append(f"    {line.code}")
            live_names |= line.uses
    kept.reverse()
    operations = sum(1 for line in kept if not line.startswith(("    g =", "    if ")))
    kept.append(f"    return ({''.join(f'{item}, ' for item in returned)})")
    source = f"def graph({', '.join(parameters)}):\n" + "\n".join(kept) + "\n"
    exec(compile(source, "<aten graph>", "exec"), namespace)
    code = cast(Callable[..., tuple[torch.Tensor, ...] | None], namespace["graph"])
    graph = AtenGraph(
        code,
        live,
        tuple((tensor, tensor._version) for tensor in held.values()),
        len(results),
        tuple(guard.value for guard in others),
        combined,
        operations,
        generators,
    )
    graph.source = source
    return graph


class AtenGraphs:
    """Graphs of one function, one per key, with the reason a key is refused.

    Parameters
    ----------
    capacity : int
        The most keys kept; past it the least recently used is dropped.
    """

    def __init__(self, capacity: int = 16) -> None:
        self._capacity = capacity
        self._graphs: dict[Hashable, AtenGraph | str] = {}

    def entry(self, key: Hashable) -> AtenGraph | str | None:
        """The graph or refusal kept for a key.

        Parameters
        ----------
        key : Hashable
            The key.

        Returns
        -------
        AtenGraph | str | None
            The graph, the reason the key was refused, or ``None`` when
            nothing is kept for it.
        """
        return self._graphs.get(key)

    def run(
        self,
        key: Hashable,
        function: TensorFunction,
        inputs: Sequence[torch.Tensor],
        admit: Callable[[AtenGraph], None] | None = None,
    ) -> tuple[torch.Tensor, ...] | None:
        """The function's results by the key's graph, recording it on first use.

        For a caller whose own exact path is not ``function`` itself (one
        that turns an error ``function`` raises into a value): the caller
        runs its exact path whenever this returns ``None``.

        Parameters
        ----------
        key : Hashable
            What fixes the function's path apart from tensor data.
        function : TensorFunction
            The function a graph is recorded from.
        inputs : Sequence[torch.Tensor]
            Its inputs.
        admit : Callable[[AtenGraph], None] | None
            The caller's own condition on a newly recorded graph, as
            `record_graph` takes it.

        Returns
        -------
        tuple[torch.Tensor, ...] | None
            The results: of the key's graph when its guards hold, or of the
            recording run when the key had no graph. ``None`` when the
            key's graph is refused, a guard of its graph does not hold, or
            the recording run raised (nothing is kept then, so the caller's
            exact path meets the same error).
        """
        entry = self._graphs.get(key)
        if isinstance(entry, str):
            return None
        if isinstance(entry, AtenGraph):
            produced = entry.run(inputs)
            if produced is not None or not entry.stale:
                return produced
            del self._graphs[key]
        try:
            graph, results = record_graph(function, inputs, admit)
        except GraphRefused as refusal:
            self._store(key, refusal.reason)
            return None
        except Exception:  # noqa: BLE001 - the caller's exact path raises it again
            return None
        self._store(key, graph)
        return results

    def call(
        self,
        key: Hashable,
        function: TensorFunction,
        inputs: Sequence[torch.Tensor],
    ) -> tuple[torch.Tensor, ...]:
        """The function's results, by the key's graph where it applies.

        Parameters
        ----------
        key : Hashable
            What fixes the function's path apart from tensor data: the
            layouts of the inputs and whatever Python state the function
            reads.
        function : TensorFunction
            The function.
        inputs : Sequence[torch.Tensor]
            Its inputs.

        Returns
        -------
        tuple[torch.Tensor, ...]
            The function's results: the graph's, when the key has a graph
            whose guards hold; else the function's own, recording a graph
            when the key has none.

        Raises
        ------
        Exception
            Any error ``function`` raises.
        """
        entry = self._graphs.pop(key, None)
        if isinstance(entry, AtenGraph):
            produced = entry.run(inputs)
            if produced is not None:
                self._graphs[key] = entry
                return produced
            if not entry.stale:
                self._graphs[key] = entry
                return tuple(function(*inputs))
            entry = None
        if isinstance(entry, str):
            self._graphs[key] = entry
            return tuple(function(*inputs))
        try:
            graph, results = record_graph(function, inputs)
        except GraphRefused as refusal:
            self._store(key, refusal.reason)
            return tuple(function(*inputs))
        self._store(key, graph)
        return results

    def refuse(self, key: Hashable, reason: str) -> None:
        """Keep the reason a key is evaluated by its caller's exact path.

        Parameters
        ----------
        key : Hashable
            The key.
        reason : str
            Why no graph is recorded for it.
        """
        self._store(key, reason)

    def _store(self, key: Hashable, entry: AtenGraph | str) -> None:
        """Keep a key's graph or refusal, dropping the oldest past capacity.

        Parameters
        ----------
        key : Hashable
            The key.
        entry : AtenGraph | str
            The graph, or why the key is refused.
        """
        if len(self._graphs) >= self._capacity:
            del self._graphs[next(iter(self._graphs))]
        self._graphs[key] = entry


_EPOCH = [0]
"""How many parameter, buffer and submodule assignments the hooks have seen."""

_REGISTRATION_LOCK = Lock()
_REGISTRATION_HOOKS_INSTALLED = False


def _registered(
    module: torch.nn.Module, name: str, value: torch.Tensor | torch.nn.Module | None
) -> None:
    """Count one assignment of a parameter, buffer or submodule.

    Parameters
    ----------
    module : torch.nn.Module
        The module assigned to.
    name : str
        The attribute.
    value : torch.Tensor | torch.nn.Module | None
        What is assigned.
    """
    del module, name, value
    _EPOCH[0] += 1


def _observe_registrations() -> None:
    """Install the registration hooks when a consumer first needs a stamp."""
    global _REGISTRATION_HOOKS_INSTALLED
    with _REGISTRATION_LOCK:
        if _REGISTRATION_HOOKS_INSTALLED:
            return
        module = torch.nn.modules.module
        module.register_module_parameter_registration_hook(_registered)
        module.register_module_buffer_registration_hook(_registered)
        module.register_module_module_registration_hook(_registered)
        _REGISTRATION_HOOKS_INSTALLED = True


def registration_epoch() -> int:
    """A count that changes whenever any module gains or replaces a tensor or submodule.

    A graph holds a program's parameters and buffers by reference, so a
    program whose parameter or submodule is replaced needs a graph of its
    own. Reading this count is cheap; a consumer recomputes the identities
    of a program's tensors only when it has changed.

    Returns
    -------
    int
        The number of parameter, buffer and submodule assignments made to
        any module since the hooks were installed.
    """
    _observe_registrations()
    return _EPOCH[0]


type TensorLayout = tuple[tuple[int, ...], tuple[int, ...], torch.dtype, torch.device]
"""A tensor's shape, strides, dtype and device."""


def tensor_layout(value: torch.Tensor) -> TensorLayout:
    """The layout of a tensor a graph is keyed by.

    Parameters
    ----------
    value : torch.Tensor
        The tensor.

    Returns
    -------
    TensorLayout
        Its shape, strides, dtype and device.
    """
    return (tuple(value.shape), value.stride(), value.dtype, value.device)


def given_layout(
    values: Mapping[str, torch.Tensor],
) -> tuple[tuple[str, TensorLayout], ...] | None:
    """The names and layouts of given values, in order.

    Parameters
    ----------
    values : Mapping[str, torch.Tensor]
        Observations, conditioned values, or handler-fixed values.

    Returns
    -------
    tuple[tuple[str, TensorLayout], ...] | None
        Each name with its value's layout, or ``None`` when a value is not
        a tensor (a layout no graph describes).
    """
    layout: list[tuple[str, TensorLayout]] = []
    for name, value in values.items():
        if not isinstance(value, torch.Tensor):
            return None
        layout.append((name, tensor_layout(value)))
    return tuple(layout)


class ModuleStamp:
    """The identities of a module's submodules, parameters and buffers.

    A graph reads a module's tensors by reference, so it holds only while
    the module keeps the same ones. The stamp recomputes the identities
    only when `registration_epoch` has moved since it last read them.

    Parameters
    ----------
    module : torch.nn.Module
        The module stamped.
    """

    def __init__(self, module: torch.nn.Module) -> None:
        _observe_registrations()
        self.module = module
        self.epoch = -1
        self.identities: tuple[int, ...] = ()
        self._parameters: tuple[torch.nn.Parameter, ...] = ()

    def __call__(self) -> tuple[int, ...]:
        """The identities, recomputed when any module's registrations changed.

        Returns
        -------
        tuple[int, ...]
            The ids of the module's submodules, then of its parameters and
            buffers, in traversal order.
        """
        epoch = _EPOCH[0]
        if epoch != self.epoch:
            module = self.module
            self._parameters = tuple(module.parameters())
            self.identities = (
                *(id(child) for child in module.modules()),
                *(id(tensor) for tensor in self._parameters),
                *(id(tensor) for tensor in module.buffers()),
            )
            self.epoch = epoch
        return self.identities

    def parameters(self) -> tuple[torch.nn.Parameter, ...]:
        """The module's parameters as of the identities last returned.

        Returns
        -------
        tuple[torch.nn.Parameter, ...]
            The parameters, in traversal order.
        """
        self()
        return self._parameters


@runtime_checkable
class DeclaresGraphState(Protocol):
    """An object that declares the Python state its recorded graphs depend on.

    A graph replays the tensor operations of one recorded run, so it holds
    for a later call only while every Python value the run branched on is
    unchanged. An object taking part in a recorded run declares those
    values through `graph_state`; ``None`` there, or no `graph_state` at
    all, means it cannot vouch for them and the run is interpreted.
    """

    def graph_state(self) -> Hashable | None:
        """The Python values the object's part of a recorded run branches on.

        Returns
        -------
        Hashable | None
            The values, hashable to key the graph; ``None`` when they
            cannot be declared.
        """
        ...


def declared_graph_state(
    owner: DeclaresGraphState | torch.nn.Module | Callable[..., torch.Tensor],
) -> Hashable | None:
    """The graph state an object declares, ``None`` when it declares none.

    Parameters
    ----------
    owner : DeclaresGraphState | torch.nn.Module | Callable[..., torch.Tensor]
        An objective, a guide, or another object taking part in a recorded
        run.

    Returns
    -------
    Hashable | None
        What its `DeclaresGraphState.graph_state` returns, or ``None`` when
        it has no `graph_state`.
    """
    return owner.graph_state() if isinstance(owner, DeclaresGraphState) else None


def inherits_behaviour(kind: type, declarer: type) -> bool:
    """Whether a class runs ``declarer``'s methods unchanged.

    A class that declares the Python state its recorded graphs depend on
    vouches for its own methods. A subclass that replaces one of them,
    other than ``__init__``, may branch on state the declaration omits,
    so the declaration does not hold for it.

    Parameters
    ----------
    kind : type
        The class of the instance whose graphs would be replayed.
    declarer : type
        The class that declares the state.

    Returns
    -------
    bool
        ``True`` when ``kind`` is a subclass of ``declarer`` and no class
        between them in the method resolution order redefines a method
        that ``declarer`` has.
    """
    for cls in kind.__mro__:
        if cls is declarer:
            return True
        for name, value in vars(cls).items():
            if name != "__init__" and callable(value) and hasattr(declarer, name):
                return False
    return False


class RefusedRuns[O]:
    """Aten graphs of the runs a torch-function recorder refuses, by owner and key.

    A run another recorder cannot replay (one that maps a function over
    positions with ``torch.func``, whose batched tensors exist only inside
    the transform) still makes plain aten calls beneath it: the batched
    operations themselves. This records those calls with `record_graph`
    under the caller's key and the layout of every input, and replays them
    at later calls. A call runs the function itself where the graph
    cannot stand in for it: its own recorder refuses the run, a guard
    finds another path, or a gradient must flow through the result (grad
    mode is on and an input, or a tensor the graph reads by reference,
    requires one).

    Parameters
    ----------
    capacity : int
        The most keys kept per owner.
    """

    def __init__(self, capacity: int = 16) -> None:
        self._capacity = capacity
        self._graphs: weakref.WeakKeyDictionary[O, AtenGraphs] = (
            weakref.WeakKeyDictionary()
        )
        self._structures: weakref.WeakKeyDictionary[
            O, dict[Hashable, pytree.TreeSpec]
        ] = weakref.WeakKeyDictionary()

    def graphs(self, owner: O) -> AtenGraphs | None:
        """The graphs kept for an owner.

        Parameters
        ----------
        owner : O
            The owner.

        Returns
        -------
        AtenGraphs | None
            Its graphs, or ``None`` when none has been recorded for it.
        """
        return self._graphs.get(owner)

    def call[T, *Ts](
        self,
        owner: O,
        key: Hashable,
        function: Callable[[*Ts], T],
        args: tuple[*Ts],
        tensors: Sequence[torch.Tensor],
    ) -> T:
        """What ``function(*args)`` returns, by the key's aten graph where it applies.

        Parameters
        ----------
        owner : O
            What the graphs are kept with; they go when it goes.
        key : Hashable
            What fixes the run's path apart from tensor data, as the
            caller's recorder keys it.
        function : Callable[..., T]
            The function.
        args : tuple[Argument, ...]
            Its arguments; the caller's key fixes every one that is not a
            tensor.
        tensors : Sequence[torch.Tensor]
            The tensors among ``args``, in the order pytree flattens them.

        Returns
        -------
        T
            What ``function(*args)`` returns.

        Raises
        ------
        Exception
            Whatever ``function(*args)`` raises.
        """
        if torch.is_grad_enabled() and any(tensor.requires_grad for tensor in tensors):
            return function(*args)
        graphs = self._graphs.get(owner)
        if graphs is None:
            graphs = self._graphs[owner] = AtenGraphs(self._capacity)
            self._structures[owner] = {}
        structures = self._structures[owner]
        full = (key, tuple(tensor_layout(tensor) for tensor in tensors))
        entry = graphs.entry(full)
        if isinstance(entry, AtenGraph) and entry.live and torch.is_grad_enabled():
            return function(*args)
        leaves, layout = pytree.tree_flatten(args)
        places = [
            index for index, leaf in enumerate(leaves) if isinstance(leaf, torch.Tensor)
        ]

        def flat(*given: torch.Tensor) -> tuple[torch.Tensor, ...]:
            filled = list(leaves)
            for index, tensor in zip(places, given, strict=True):
                filled[index] = tensor
            result = function(*pytree.tree_unflatten(filled, layout))
            outputs, structure = pytree.tree_flatten(result)
            structures[full] = structure
            return tuple(cast(list[torch.Tensor], outputs))

        produced = graphs.call(full, flat, tensors)
        return cast(T, pytree.tree_unflatten(list(produced), structures[full]))
