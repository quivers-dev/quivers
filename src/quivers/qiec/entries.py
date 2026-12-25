"""Entry points of a checked module and one way to invoke them.

A checked module has two kinds of executable entry point: a named
computation declared with ``define``, run by
[`run_named`][quivers.qiec.execution.run_named] under a runtime
configuration, and a ``program``, elaborated to a computation over the
module's canonical ``random`` and ``score`` instances and run by
[`sample_program`][quivers.qiec.program_runtime.sample_program] with its
data and any conditioned sites. The command line, the REPL, and a Python
caller invoke either through [`invoke_entry`][quivers.qiec.entries.invoke_entry],
so an entry validates its arguments, selects its providers, traces, and
fails with the same codes however it is reached.
"""

from __future__ import annotations

import json
import weakref
from functools import lru_cache
from fractions import Fraction
from collections.abc import Mapping, Sequence
from typing import Literal, NoReturn, cast

import didactic.api as dx
import torch

from quivers._values import HeldValue, OPAQUE_BY_IDENTITY, OPAQUE_BY_VALUE
from quivers.qiec._models import QiecModel
from quivers._positions import evaluating
from quivers.qiec.execution import (
    _DEFAULT_NUMBERS,
    _TensorEntry,
    _TENSOR_ENTRIES,
    _tensor_compile,
    _unhandled_message,
    ExecutionDiagnostic,
    ExecutionFailure,
    ExecutionResult,
    RuntimeConfiguration,
    RuntimeSelection,
    TraceObserver,
    parse_static_arguments,
    parse_static_assignments,
    run_named,
)
from quivers.qiec.axis_data import AxisDataError, ModuleDeclarations, align_value
from quivers.qiec.axes import named_dimensions
from quivers.qiec.canonical import RANDOM, tensor_shape
from quivers.qiec.builtins import RANDOM_SAMPLE
from quivers.qiec.distributions import DistributionBackend, seed_reference_rng
from quivers.qiec.effects import (
    ComputationType,
    EffectRow,
    HandlerClauseDef,
    HandlerDef,
    ResumptionGrade,
)
from quivers.qiec.identifiers import ComputationId, HandlerId, SourceOrigin
from quivers.qiec.terms import Call, Handle, Local, Var
from quivers.qiec.evaluator import (
    RuntimeClosure,
    RuntimeConstructor,
    RuntimeRecord,
    RuntimeVariant,
    UnhandledEffectError,
)
from quivers.qiec.holes import HoleError, refuse_holes
from quivers.qiec.host_values import ExactJson
from quivers.qiec.numbers import NumberDomain, host_value
from quivers.qiec.module import NamedComputation, QiecModule
from quivers.qiec.kinds import IndexBinder
from quivers.qiec.program_runtime import (
    broadcast_shared_data,
    computation_runtime,
    program_entry,
    sample_program,
    static_arguments_for,
)
from quivers.qiec.programs import ProgramEntry
from quivers.qiec.substitution import StaticSubstitution, substitute_type
from quivers.qiec.types import (
    IndexTerm,
    IndexVariable,
    StaticArgument,
    render_static,
)

type EntryKind = Literal["computation", "program"]
"""How an entry point is declared: with ``define`` or with ``program``."""

type HostValue = (
    None
    | bool
    | int
    | float
    | complex
    | Fraction
    | str
    | torch.Tensor
    | RuntimeClosure
    | RuntimeConstructor
    | RuntimeRecord
    | RuntimeVariant
    | tuple["HostValue", ...]
    | Mapping[str, "HostValue"]
)
"""A value the reference machine takes or returns: a scalar, a tensor, a
family value, or a tuple or record of such values. ``None`` reads as Unit
and as an option's empty case, and a `fractions.Fraction` is an exact
number.

A family value (`RuntimeConstructor`) is the result of evaluating a
constructor. Functions such as ``deduction_item`` also build these values
for callers to pass to a computation that takes the family."""


class EntryParameter(dx.Model):
    """One value parameter of an entry point.

    Parameters
    ----------
    name
        The parameter's name.
    type
        Its type, rendered in the surface spelling.
    role
        How a program parameter is supplied (its data, an observation, a
        index map, a scalar, or the program's domain); ``"value"`` for a
        computation's parameter.
    """

    name: str
    type: str
    role: str


class EntryPoint(dx.Model):
    """An executable entry point of a checked module.

    Parameters
    ----------
    name
        The entry's source name.
    kind
        Whether it is a ``define`` computation or a ``program``.
    parameters
        Its value parameters, in order.
    statics
        The names of the static binders its telescope takes, in order.
    effects
        The effect instances its body performs, rendered as
        ``"<instance> : <Effect>"`` in name order; empty for a pure
        computation and for a program, whose canonical instances the run
        handles.
    result
        Its result type, rendered.
    sites
        The labels of a program's sample sites, which a run may condition
        on; empty for a computation.
    """

    name: str
    kind: EntryKind
    parameters: tuple[EntryParameter, ...]
    statics: tuple[str, ...]
    effects: tuple[str, ...]
    result: str
    sites: tuple[str, ...]


class EntryRun(QiecModel):
    """What invoking an entry point produced.

    Parameters
    ----------
    entry
        The entry invoked.
    value
        The value the entry returned. Numeric values are tensors and retain
        their autograd graphs.
    log_joint
        The log joint density a program run accumulated, as a scalar tensor
        with its autograd graph, or ``None`` for a computation.
    result
        The underlying execution result, with its trace.
    """

    entry: EntryPoint = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    value: HeldValue = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    log_joint: torch.Tensor | None = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    result: ExecutionResult = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)

    def to_data(self) -> dict[str, object]:
        """Render the run as JSON-compatible data.

        Returns
        -------
        dict[str, object]
            The execution result's data, with the entry's kind and, for a
            program, the log joint.
        """
        data = self.result.to_data()
        data["kind"] = self.entry.kind
        if self.log_joint is not None:
            data["log_joint"] = host_value(self.log_joint)
        return data


def _instance_names(module: QiecModule) -> dict[object, str]:
    """The source name of each lexical instance of a module.

    Parameters
    ----------
    module : QiecModule
        The module.

    Returns
    -------
    dict[object, str]
        Instance identity to its declared name.
    """
    return {instance.entry.instance: instance.name for instance in module.instances}


def _computation_entry(module: QiecModule, computation: NamedComputation) -> EntryPoint:
    """Describe a ``define`` computation.

    Parameters
    ----------
    module : QiecModule
        The module declaring it.
    computation : NamedComputation
        The computation.

    Returns
    -------
    EntryPoint
        Its description.
    """
    names = _instance_names(module)
    return EntryPoint(
        name=computation.name,
        kind="computation",
        parameters=tuple(
            EntryParameter(
                name=parameter.name, type=render_static(parameter.type), role="value"
            )
            for parameter in computation.parameters
        ),
        statics=tuple(binder.name for binder in computation.telescope),
        effects=tuple(
            sorted(
                f"{names.get(entry.instance, str(entry.instance))} : {entry.effect.name}"
                for entry in computation.type.effects.entries
            )
        ),
        result=render_static(computation.type.result),
        sites=(),
    )


def _program_entry_point(
    entry: ProgramEntry, computation: NamedComputation
) -> EntryPoint:
    """Describe a program.

    Parameters
    ----------
    entry : ProgramEntry
        The program's elaborated entry.
    computation : NamedComputation
        The computation holding its body.

    Returns
    -------
    EntryPoint
        Its description.
    """
    return EntryPoint(
        name=entry.name,
        kind="program",
        parameters=tuple(
            EntryParameter(
                name=parameter.name,
                type=render_static(parameter.type),
                role=str(parameter.role),
            )
            for parameter in entry.parameters
        ),
        statics=tuple(binder.name for binder in entry.telescope),
        effects=(),
        result=render_static(computation.type.result),
        sites=tuple(site.name for site in entry.sites if site.kind == "sample"),
    )


def entry_points(module: QiecModule) -> tuple[EntryPoint, ...]:
    """Every executable entry point of a module.

    Parameters
    ----------
    module : QiecModule
        The checked module.

    Returns
    -------
    tuple[EntryPoint, ...]
        The programs and the computations, in declaration order; a
        computation a program elaborated to appears once, as the program,
        and a marginalization helper not at all.
    """
    remembered = _ENTRY_TABLES.get(module)
    if remembered is not None:
        return remembered
    programs = {entry.computation: entry for entry in module.entries}
    helpers = {
        computation.id
        for computation in module.computations
        if computation.name.startswith("__")
    }
    points: list[EntryPoint] = []
    for computation in module.computations:
        program = programs.get(computation.id)
        if program is not None:
            points.append(_program_entry_point(program, computation))
        elif computation.id not in helpers:
            points.append(_computation_entry(module, computation))
    table = tuple(points)
    _ENTRY_TABLES[module] = table
    return table


_ENTRY_TABLES: weakref.WeakKeyDictionary[QiecModule, tuple[EntryPoint, ...]] = (
    weakref.WeakKeyDictionary()
)
"""The entry table of each module seen, built once.

A module is an immutable value, so its table never changes; a changed
module is a different key and gets its own table.
"""


def entry_point(module: QiecModule, name: str) -> EntryPoint:
    """One entry point of a module, by name.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    name : str
        The entry's source name.

    Returns
    -------
    EntryPoint
        The entry.

    Raises
    ------
    ExecutionFailure
        With code ``qiec-run-computation`` if the module has no such
        entry.
    """
    for point in entry_points(module):
        if point.name == name:
            return point
    available = ", ".join(point.name for point in entry_points(module)) or "(none)"
    raise ExecutionFailure(
        ExecutionDiagnostic(
            code="qiec-run-computation",
            message=f"unknown entry point {name!r}; available: {available}",
            computation=name,
        )
    )


DRAW_WRAPPER_PREFIX = "__draw_"
"""The name prefix of the wrapper that runs a ``define`` drawing from ``random``."""

DRAW_HANDLER = "__define_draw"
"""The name of the wrapper's handler of the ``Random`` instances it handles."""

_DRAW_WRAPPERS: weakref.WeakKeyDictionary[
    QiecModule, dict[str, tuple[QiecModule, str] | None]
] = weakref.WeakKeyDictionary()
"""The draw wrapper of each computation of each module seen, or ``None``."""


def _draw_wrapper(module: QiecModule, name: str) -> tuple[QiecModule, str] | None:
    """Extend a module with a wrapper drawing a computation's ``Random`` requests.

    A ``define`` whose row names an instance of the prelude ``Random``
    interface, such as a module's ``random`` (a generated ``R.sample``
    performs on it) or the ``random`` of an imported module whose declared
    sampler it is, leaves that instance to its caller. Run directly, the
    wrapper is that caller: it takes the computation's parameters, calls it,
    and handles each such instance with a total, linear foreign handler that
    the core provider serves with its ``draw`` kind, so every draw comes
    from the reference generator a seeded run seeds. A program calling the computation keeps its own
    handlers, since the wrapper is built only for a computation run as the
    entry. Built once per module and computation.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    name : str
        The computation's name.

    Returns
    -------
    tuple[QiecModule, str] | None
        The extended module and the wrapper's name, or ``None`` when the
        computation's row names no ``Random`` instance or its telescope
        binds anything but index variables.
    """
    built = _DRAW_WRAPPERS.setdefault(module, {})
    if name in built:
        return built[name]
    found = _build_draw_wrapper(module, name)
    built[name] = found
    return found


def _build_draw_wrapper(module: QiecModule, name: str) -> tuple[QiecModule, str] | None:
    """Build the wrapper of [`_draw_wrapper`][quivers.qiec.entries._draw_wrapper].

    Parameters
    ----------
    module : QiecModule
        The checked module.
    name : str
        The computation's name.

    Returns
    -------
    tuple[QiecModule, str] | None
        The extended module and the wrapper's name, or ``None``.
    """
    computation = next(
        (item for item in module.computations if item.name == name), None
    )
    if computation is None:
        return None
    row = computation.type.effects
    drawn = tuple(entry for entry in row.entries if entry.effect == RANDOM)
    if not drawn:
        return None
    if not all(isinstance(binder, IndexBinder) for binder in computation.telescope):
        return None
    statics: tuple[StaticArgument, ...] = tuple(
        IndexVariable(name=binder.name, sort=binder.sort)
        for binder in computation.telescope
        if isinstance(binder, IndexBinder)
    )
    answer = computation.type.result
    handler = HandlerDef(
        id=HandlerId.derive(module.module, "handler", DRAW_HANDLER),
        name=DRAW_HANDLER,
        effect=RANDOM,
        clauses=(
            HandlerClauseDef(operation=RANDOM_SAMPLE, grade=ResumptionGrade.LINEAR),
        ),
        input_type=answer,
        output_type=answer,
        introduced=EffectRow(),
        total=True,
        implementation="foreign",
        telescope=computation.telescope,
    )
    parameters = tuple(
        Local(name=parameter.name, type=parameter.type)
        for parameter in computation.parameters
    )
    wrapper_name = f"{DRAW_WRAPPER_PREFIX}{name}"
    call = Call(
        callee=computation.id,
        name=computation.name,
        static_arguments=statics,
        arguments=tuple(Var(local=parameter) for parameter in parameters),
        result_type=answer,
        effects=row,
        origin=SourceOrigin(
            module=module.module,
            structural_path=("computations", name, "draw", "call"),
            role="call",
            source_protocol=module.source_protocol,
        ),
    )
    body: Call | Handle = call
    for entry in drawn:
        body = Handle(
            instance=entry.instance,
            handler=handler.id,
            computation=body,
            static_arguments=statics,
        )
    wrapper = NamedComputation(
        id=ComputationId.owned(
            module.module, wrapper_name, "computation", wrapper_name
        ),
        name=wrapper_name,
        telescope=computation.telescope,
        parameters=parameters,
        body=body,
        type=ComputationType(
            effects=EffectRow(
                entries=tuple(entry for entry in row.entries if entry not in drawn)
            ),
            result=answer,
        ),
        origin=SourceOrigin(
            module=module.module,
            structural_path=("computations", name, "draw"),
            role="computation",
            source_protocol=module.source_protocol,
        ),
    )
    extended = module.with_(
        handlers=(*module.handlers, handler),
        computations=(*module.computations, wrapper),
    )
    return extended, wrapper_name


def run_drawing(
    module: QiecModule,
    name: str,
    arguments: tuple[object, ...],
    *,
    static_arguments: tuple[StaticArgument, ...] = (),
    runtime: RuntimeConfiguration | None = None,
    observer: TraceObserver | None = None,
    record_trace: bool = True,
    fuel: int | None = None,
    numbers: NumberDomain | None = None,
    distributions: DistributionBackend | None = None,
) -> tuple[ExecutionResult, bool]:
    """Run a computation whose own caller serves the draws it leaves open.

    A computation whose row names an instance of the prelude ``Random``
    runs under its draw wrapper, which handles each such instance from the
    reference generator; any other computation runs as it is. This is how
    an entry runs (`invoke_entry`) and how a seeded test calls a
    computation. The result and any refusal name the computation, never
    its wrapper.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    name : str
        The computation's name.
    arguments : tuple[object, ...]
        Its value arguments, in order.
    static_arguments : tuple[StaticArgument, ...]
        Its telescope's instantiation.
    runtime : RuntimeConfiguration | None
        The providers to attach; the computation's default runtime, or its
        wrapper's, when ``None``.
    observer : TraceObserver | None
        A callback receiving every trace event.
    record_trace : bool
        Whether the result keeps every event.
    fuel : int | None
        The machine steps the run may take.
    numbers : NumberDomain | None
        The dtype and device of the run's numbers.
    distributions : DistributionBackend | None
        The backend that samples and scores the run's distributions.

    Returns
    -------
    tuple[ExecutionResult, bool]
        The result, under the computation's name, and whether the draw
        wrapper served its draws.

    Raises
    ------
    ExecutionFailure
        With the codes of [`run_named`][quivers.qiec.execution.run_named];
        a request no handler serves is refused under the computation's name
        and row.
    """
    target, target_name = module, name
    wrapped = _draw_wrapper(module, name)
    if wrapped is not None:
        # the computation leaves its `Random` instances to its caller,
        # and run directly that caller is the draw wrapper
        drawing = _with_draw_handler(
            computation_runtime(*wrapped) if runtime is None else runtime
        )
        if drawing is not None:
            (target, target_name), runtime = wrapped, drawing
    if runtime is None:
        runtime = computation_runtime(module, name)
    try:
        result = run_named(
            target,
            target_name,
            arguments,
            static_arguments=static_arguments,
            runtime=runtime,
            observer=observer,
            record_trace=record_trace,
            fuel=fuel,
            numbers=numbers,
            distributions=distributions,
        )
    except ExecutionFailure as failure:
        if target_name == name or not isinstance(
            failure.__cause__, UnhandledEffectError
        ):
            raise
        # the draw wrapper serves only the `Random` instances, so a
        # request on another instance is refused as the computation's own
        raise _unhandled_by_entry(
            module, name, failure, failure.__cause__
        ) from failure.__cause__
    if target_name == name:
        return result, False
    return result.with_(computation=name), True


def _unhandled_by_entry(
    module: QiecModule,
    name: str,
    failure: ExecutionFailure,
    unhandled: UnhandledEffectError,
) -> ExecutionFailure:
    """Restate a draw wrapper's unhandled request as the entry's refusal.

    Parameters
    ----------
    module : QiecModule
        The module declaring the entry.
    name : str
        The computation run as the entry.
    failure : ExecutionFailure
        The wrapper's ``qiec-run-unhandled`` failure.
    unhandled : UnhandledEffectError
        The request that reached no handler.

    Returns
    -------
    ExecutionFailure
        The failure naming the entry, its row, and its location.
    """
    computation = next(item for item in module.computations if item.name == name)
    return ExecutionFailure(
        failure.diagnostic.with_(
            computation=name,
            message=_unhandled_message(module, computation, unhandled.request),
            origin=computation.origin,
        )
    )


def _with_draw_handler(runtime: RuntimeConfiguration) -> RuntimeConfiguration | None:
    """Add the draw wrapper's handler to a runtime's core selection.

    Parameters
    ----------
    runtime : RuntimeConfiguration
        The runtime a computation would run under.

    Returns
    -------
    RuntimeConfiguration | None
        The same providers with the core selection also serving the
        wrapper's handler by the ``draw`` kind; ``None`` when the runtime
        has selections but no core selection, which the wrapper leaves
        alone.
    """
    draw = {DRAW_HANDLER: {"kind": "draw"}}
    if not runtime.selections and not runtime.providers:
        return RuntimeConfiguration(
            selections=(RuntimeSelection(provider="core", options={"handlers": draw}),)
        )
    selections = list(runtime.selections)
    for position, selection in enumerate(selections):
        if selection.provider != "core":
            continue
        handlers = selection.options.get("handlers", {})
        if not isinstance(handlers, Mapping):
            return None
        selections[position] = RuntimeSelection(
            provider="core",
            options={**selection.options, "handlers": {**handlers, **draw}},
        )
        return RuntimeConfiguration(
            selections=tuple(selections), providers=runtime.providers
        )
    return None


_PASSIVE_RUNS: weakref.WeakKeyDictionary[
    QiecModule, dict[str, tuple[_TensorEntry, EntryRun]]
] = weakref.WeakKeyDictionary()


def _repeat_run(
    module: QiecModule,
    arguments: tuple[HostValue, ...],
    numbers: NumberDomain,
    entry: _TensorEntry,
    template: EntryRun,
) -> EntryRun | None:
    """Reuse a validated entry layout for a passive positional invocation.

    Parameters
    ----------
    module
        Checked module.
    arguments
        Unconverted positional arguments.
    numbers
        Numeric policy for this invocation.
    entry
        Checked input positions and result validator.
    template
        A previous checked result stripped of tensor values.

    Returns
    -------
    EntryRun or None
        A fresh result, or None to retain full alignment and diagnostics.
    """
    if (
        len(arguments) != len(entry.selected.parameters)
        or type(numbers) is not NumberDomain
        or numbers.is_exact
        or evaluating()
        or not _tensor_compile._eligible(numbers)
    ):
        return None
    # The kernel guard checks every shape, element kind, and common device.
    # The public boundary additionally fixes the domain of its real inputs,
    # and must never bypass a caller's labeled coordinates.
    for arg in arguments:
        if (
            type(arg) is not torch.Tensor
            and type(arg) is not torch.nn.Parameter
            or hasattr(arg, "dims")
            or hasattr(arg, "columns")
        ):
            return None
    real = cast(torch.Tensor, arguments[entry.real])
    if real.dtype != numbers.real_dtype or real.device != numbers.torch_device:
        return None
    plan = _tensor_compile._region(weakref.ref(module), entry.body, numbers.fused)
    if plan is None:
        return None
    try:
        value = plan[1](*entry.order(arguments))
    except ValueError, ArithmeticError, TypeError, RuntimeError, IndexError:
        return None
    if entry.validate(value) is False:
        return None
    return template.rebound(value=value, result=template.result.rebound(value=value))


def invoke_entry(
    module: QiecModule,
    name: str,
    arguments: Sequence[HostValue] = (),
    *,
    data: Mapping[str, HostValue] | None = None,
    sites: Mapping[str, HostValue] | None = None,
    static_arguments: Sequence[str] = (),
    runtime: RuntimeConfiguration | None = None,
    fuel: int | None = None,
    seed: int | None = None,
    observer: TraceObserver | None = None,
    record_trace: bool = True,
    numbers: NumberDomain | None = None,
    distributions: DistributionBackend | None = None,
) -> EntryRun:
    """Invoke an entry point.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    name : str
        The entry's source name.
    arguments : Sequence[HostValue]
        Host values for the entry's value parameters, in order. A
        program's parameters may instead, or additionally, be given by
        name through ``data``.
    data : Mapping[str, HostValue] | None
        A program's parameters by name: its data, observations,
        index maps, and scalars. A name given both positionally and here
        is an error.
    sites : Mapping[str, HostValue] | None
        The values a program run conditions its sample sites on, by
        label; every other site is drawn. Not accepted for a computation.
    static_arguments : Sequence[str]
        Closed terms instantiating a computation's telescope, as
        ``NAME=TERM`` text in any order. A program's extents are read
        off its data where the data fix them, so a program takes a
        static argument only for an extent no data fixes, a template's
        object parameter.
    runtime : RuntimeConfiguration | None
        The providers a computation runs under. By default the core provider
        serves its reachable handlers with declared semantics. A program's
        handlers are fixed by the run, so only
        the default configuration is accepted for a program.
    fuel : int | None
        A step budget for the run.
    seed : int | None
        A seed for the reference generator every draw of the run uses;
        two runs seeded alike draw alike. ``None`` continues the
        generator's current state. A computation whose row names the
        module's canonical ``random`` instance draws from this generator
        through a wrapper handling the instance (by the core provider's
        ``draw`` kind), as a program calling it would; a runtime with
        selections but no core selection leaves the instance unhandled.
    observer : TraceObserver | None
        A callback receiving every trace event as it is emitted.
    record_trace : bool
        Whether the result keeps every trace event. A run emits events in
        proportion to its machine steps, so a caller that does not read
        the trace passes ``False`` and the run holds only its live state;
        an observer receives the events either way.
    numbers : NumberDomain | None
        The number domain of a computation's run: ``float64`` when
        ``None``, or `NumberDomain.exact` to compute its reals exactly as
        rationals. A program's draws and densities are floating, so a
        program takes only the default.
    distributions : DistributionBackend | None
        The backend the run samples and scores its distributions through:
        the installed backend when ``None``, which is the reference
        backend unless replaced. The reference backend computes in host
        numbers and refuses an argument that carries a gradient; a
        differentiable backend such as
        [`TensorBackend`][quivers.continuous.tensor_backend.TensorBackend]
        keeps the gradients of densities and log marginals.

    Returns
    -------
    EntryRun
        The value, the log joint for a program, and the execution result.

    Raises
    ------
    ExecutionFailure
        With code ``qiec-run-computation`` for an unknown entry,
        ``qiec-run-config`` for an option the entry's kind does not
        accept or a parameter given twice, ``qiec-run-arity`` for a
        program parameter not given, ``qiec-hole`` for a program of a
        module with typed holes, and the codes of
        [`run_named`][quivers.qiec.execution.run_named] for the run.
    """
    passive = (
        runtime is not None
        and type(runtime) is RuntimeConfiguration
        and not runtime.providers
        and len(runtime.selections) == 1
        and type(runtime.selections[0]) is RuntimeSelection
        and runtime.selections[0].provider == "core"
        and not runtime.selections[0].options
        and data is None
        and sites is None
        and not static_arguments
        and observer is None
        and seed is None
        and fuel is None
        and distributions is None
        and type(arguments) is tuple
    )
    if passive and (template := _PASSIVE_RUNS.get(module, {}).get(name)) is not None:
        repeated = _repeat_run(
            module, tuple(arguments), numbers or _DEFAULT_NUMBERS, *template
        )
        if repeated is not None:
            return repeated
    entry = entry_point(module, name)
    if seed is not None:
        seed_reference_rng(seed)
    if entry.kind == "computation":
        if data:
            _refuse(name, "a computation takes its arguments positionally")
        if sites:
            _refuse(name, "a computation has no sites to condition on")
        arguments = aligned_arguments(module, name, arguments)
        statics = computation_statics(
            module,
            name,
            arguments,
            parse_static_assignments(module, name, tuple(static_arguments)),
        )
        result, drew = run_drawing(
            module,
            name,
            tuple(arguments),
            static_arguments=statics,
            runtime=runtime,
            observer=observer,
            record_trace=record_trace,
            fuel=fuel,
            numbers=numbers,
            distributions=distributions,
        )
        run = EntryRun(
            entry=entry,
            value=result.value,
            log_joint=None,
            result=result,
        )
        if (
            passive
            and not drew
            and (cached := _TENSOR_ENTRIES.get(module, {}).get(name)) is not None
            and cached.trace is result.trace
            and _positional_parameters(cached.selected)
        ):
            _PASSIVE_RUNS.setdefault(module, {})[name] = (
                cached,
                run.rebound(value=None, result=result.rebound(value=None)),
            )
        return run
    if numbers is not None and numbers.is_exact:
        _refuse(
            name,
            "a program draws and scores in floating point; an exact run "
            "evaluates a computation",
        )
    statics = (
        parse_static_arguments(module, name, tuple(static_arguments))
        if static_arguments
        else ()
    )
    if (
        runtime is not None
        and runtime.selections
        and (
            len(runtime.selections) != 1
            or runtime.selections[0].provider != "core"
            or runtime.selections[0].options
        )
    ):
        _refuse(
            name,
            "a program's handlers are fixed by the run; runtime selections "
            "must be the default core provider or empty",
        )
    try:
        # A program run produces draws and a log joint for inference; a
        # hole leaves both undefined, so a module with holes runs only its
        # computations, on the reference machine.
        refuse_holes(module, action=f"a run of program {name!r}")
    except HoleError as error:
        raise ExecutionFailure(
            ExecutionDiagnostic(code=error.code, message=str(error), computation=name)
        ) from error
    program = program_entry(module, name)
    if len(arguments) > len(program.parameters):
        raise ExecutionFailure(
            ExecutionDiagnostic(
                code="qiec-run-arity",
                message=f"program {name!r} takes {len(program.parameters)} parameters, "
                f"got {len(arguments)} positional arguments",
                computation=name,
            )
        )
    supplied: dict[str, HostValue] = {}
    for parameter, value in zip(program.parameters, arguments):
        supplied[parameter.name] = value
    for parameter_name, value in (data or {}).items():
        if parameter_name in supplied:
            _refuse(name, f"parameter {parameter_name!r} is given twice")
        supplied[parameter_name] = value
    missing = [
        parameter.name
        for parameter in program.parameters
        if parameter.name not in supplied
    ]
    if missing:
        raise ExecutionFailure(
            ExecutionDiagnostic(
                code="qiec-run-arity",
                message=f"program {name!r} is missing parameter(s) {', '.join(missing)}",
                computation=name,
            )
        )
    unknown = [
        parameter_name
        for parameter_name in supplied
        if all(parameter.name != parameter_name for parameter in program.parameters)
    ]
    if unknown:
        _refuse(name, f"program {name!r} has no parameter(s) {', '.join(unknown)}")
    supplied = aligned_data(module, name, supplied)
    supplied = cast(dict[str, HostValue], broadcast_shared_data(program, supplied))
    try:
        run = sample_program(
            module,
            name,
            data=supplied,
            sites=sites,
            static_arguments=statics,
            fuel=fuel,
            observer=observer,
            record_trace=record_trace,
            providers=runtime.providers if runtime is not None else (),
            distributions=distributions,
        )
    except KeyError as error:
        _refuse(name, str(error.args[0]))
    computation = next(
        item for item in module.computations if item.id == program.computation
    )
    # The wrapper returns the value paired with the log weight; the
    # entry's result is the program's value at the program's type,
    # instantiated at the extents the run fixed.
    extents = static_arguments_for(program, supplied, statics)
    result = run.result.with_(
        computation=name,
        value=run.value,
        result_type=substitute_type(
            computation.type.result,
            StaticSubstitution(
                indices=tuple(
                    (binder.name, cast(IndexTerm, extent))
                    for binder, extent in zip(program.telescope, extents, strict=True)
                    if isinstance(binder, IndexBinder)
                )
            ),
        ),
    )
    return EntryRun(
        entry=entry,
        value=run.value,
        log_joint=run.log_joint,
        result=result,
    )


def computation_statics(
    module: QiecModule,
    name: str,
    arguments: Sequence[HostValue],
    given: Sequence[StaticArgument | None],
) -> tuple[StaticArgument, ...]:
    """A computation's static arguments, its open extents read off its data.

    A binder no assignment names is fixed by the axis it shapes in a
    parameter's type, read off the argument given for that parameter, as
    a program's extents are read off its data.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    name : str
        The computation's name.
    arguments : Sequence[HostValue]
        Its arguments, in order.
    given : Sequence[StaticArgument | None]
        The assigned static arguments in telescope order, ``None`` for an
        open binder.

    Returns
    -------
    tuple[StaticArgument, ...]
        One argument per telescope binder, in telescope order.

    Raises
    ------
    ExecutionFailure
        With code ``qiec-run-static`` if an open binder shapes no
        parameter, or an assigned extent disagrees with the data.
    """
    computation = next(item for item in module.computations if item.name == name)
    if not computation.telescope:
        return ()
    data = {
        parameter.name: value
        for parameter, value in zip(computation.parameters, arguments)
    }
    try:
        return static_arguments_for(computation, data, given)
    except KeyError as error:
        raise ExecutionFailure(
            ExecutionDiagnostic(
                code="qiec-run-static",
                message=str(error.args[0]),
                computation=name,
            )
        ) from error


@lru_cache(maxsize=128)
def _positional_parameters(computation: NamedComputation) -> bool:
    """Determine whether this entry accepts ordinary positional tensors.

    Parameters
    ----------
    computation
        Named entry before specialization.

    Returns
    -------
    bool
        False if any parameter needs labeled coordinates.
    """
    return not any(
        named_dimensions(shape[1])
        for p in computation.parameters
        if (shape := tensor_shape(p.type)) is not None
    )


def aligned_arguments(
    module: QiecModule, name: str, arguments: Sequence[HostValue]
) -> tuple[HostValue, ...]:
    """A computation's arguments, labeled data aligned to its parameter types.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    name : str
        The computation's name.
    arguments : Sequence[HostValue]
        Its arguments, in order.

    Returns
    -------
    tuple[HostValue, ...]
        Each argument for a tensor with named axes, given as labeled data,
        aligned to the canonical order its type fixes; others unchanged.

    Raises
    ------
    ExecutionFailure
        With code ``qiec-run-data`` if labeled data does not match its
        parameter's axes.
    """
    computation = next(
        (item for item in module.computations if item.name == name), None
    )
    if computation is None:
        return tuple(arguments)
    # Avoid inspecting the full labeled-array and table protocols on every
    # tensor. Keep the full checks for user-attached labels and subclasses.
    if (
        type(arguments) is tuple
        and arguments
        and all(
            type(x) in (torch.Tensor, torch.nn.Parameter)
            and not hasattr(x, "dims")
            and not hasattr(x, "columns")
            for x in arguments
        )
        and _positional_parameters(computation)
    ):
        return arguments
    declarations = ModuleDeclarations(module)
    try:
        return tuple(
            cast(
                HostValue,
                align_value(value, parameter.type, declarations, name=parameter.name),
            )
            for parameter, value in zip(computation.parameters, arguments)
        ) + tuple(arguments[len(computation.parameters) :])
    except AxisDataError as error:
        raise ExecutionFailure(
            ExecutionDiagnostic(
                code="qiec-run-data", message=str(error), computation=name
            )
        ) from error


def aligned_data(
    module: QiecModule, name: str, data: Mapping[str, HostValue]
) -> dict[str, HostValue]:
    """A program's data by parameter, labeled data aligned to its types.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    name : str
        The program's name.
    data : Mapping[str, HostValue]
        Its parameters' values by name.

    Returns
    -------
    dict[str, HostValue]
        Each value for a tensor with named axes, given as labeled data,
        aligned to the canonical order its type fixes; others unchanged.

    Raises
    ------
    ExecutionFailure
        With code ``qiec-run-data`` if labeled data does not match its
        parameter's axes, naming the axis and the coordinate.
    """
    program = program_entry(module, name)
    types = {parameter.name: parameter.type for parameter in program.parameters}
    declarations = ModuleDeclarations(module)
    try:
        return {
            key: cast(
                HostValue,
                align_value(value, types[key], declarations, name=key),
            )
            if key in types
            else value
            for key, value in data.items()
        }
    except AxisDataError as error:
        raise ExecutionFailure(
            ExecutionDiagnostic(
                code="qiec-run-data", message=str(error), computation=name
            )
        ) from error


def _refuse(name: str, message: str) -> NoReturn:
    """Fail an invocation with a configuration diagnostic.

    Parameters
    ----------
    name : str
        The entry's name.
    message : str
        What was wrong.

    Raises
    ------
    ExecutionFailure
        Always, with code ``qiec-run-config``.
    """
    raise ExecutionFailure(
        ExecutionDiagnostic(code="qiec-run-config", message=message, computation=name)
    )


def parse_bindings(items: Sequence[str]) -> dict[str, HostValue]:
    """Read ``NAME=JSON`` bindings, as the command line and REPL take them.

    Parameters
    ----------
    items : Sequence[str]
        The bindings as typed.

    Returns
    -------
    dict[str, HostValue]
        Name to the parsed value, lists read as tuples.

    Raises
    ------
    ValueError
        If an item has no ``=``, names a binding twice, or carries a
        value that is not JSON.
    """
    bindings: dict[str, HostValue] = {}
    for item in items:
        binding_name, separator, text = item.partition("=")
        binding_name = binding_name.strip()
        if not separator or not binding_name:
            raise ValueError(f"binding {item!r} must have the form NAME=JSON")
        if binding_name in bindings:
            raise ValueError(f"binding {binding_name!r} is given twice")
        try:
            bindings[binding_name] = json_value(json.loads(text))
        except json.JSONDecodeError as error:
            raise ValueError(
                f"binding {binding_name!r} has a value that is not JSON: {error.msg}"
            ) from error
    return bindings


def json_value(value: ExactJson) -> HostValue:
    """Read a parsed JSON value as a host value.

    Parameters
    ----------
    value : ExactJson
        The parsed JSON, whose exact numbers may be fractions (as a stored
        run's value reads back).

    Returns
    -------
    HostValue
        The value with every list read as a tuple, which is how the
        runtime carries a tensor.

    ``null`` stays ``None``, which reads only at an option-shaped family
    (`quivers.qiec.host_values.typed_host_value`).
    """
    if isinstance(value, list):
        return tuple(json_value(item) for item in value)
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    return value


def render_entry(entry: EntryPoint) -> str:
    """Render an entry point as one signature line.

    Parameters
    ----------
    entry : EntryPoint
        The entry.

    Returns
    -------
    str
        ``name(params) : result`` with the kind, the statics, the effects,
        and a program's sites where present.
    """
    parameters = ", ".join(
        f"{parameter.name} : {parameter.type}" for parameter in entry.parameters
    )
    statics = f"[{', '.join(entry.statics)}]" if entry.statics else ""
    line = f"{entry.kind} {entry.name}{statics}({parameters}) : {entry.result}"
    if entry.effects:
        line += " !{" + ", ".join(entry.effects) + "}"
    if entry.sites:
        line += " sites " + ", ".join(entry.sites)
    return line


__all__ = [
    "computation_statics",
    "aligned_arguments",
    "aligned_data",
    "EntryKind",
    "EntryParameter",
    "EntryPoint",
    "EntryRun",
    "HostValue",
    "entry_point",
    "entry_points",
    "invoke_entry",
    "json_value",
    "parse_bindings",
    "render_entry",
    "run_drawing",
]
