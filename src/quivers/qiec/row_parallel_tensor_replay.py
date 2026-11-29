"""Replay one checked nominal lane operation beside addressed Bernoulli draws."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from collections.abc import Callable, Mapping
from typing import ClassVar, Literal, cast

import torch

from quivers._values import HeldValue
from quivers.qiec._pure_application import _address_inert
from quivers.qiec._random_site_graph import _Address, _check_scoped_graph
from quivers.qiec.bernoulli_tensor_axis import (
    BernoulliTensorResult,
    _axis_replay_columns,
    _check_axis_inputs,
    _check_tensor_terms,
)
from quivers.qiec.builtins import (
    BUILTIN_EFFECTS,
    RANDOM,
    RANDOM_SAMPLE,
    SCORE,
    SCORE_ADD,
)
from quivers.qiec.checking import KernelRegistry
from quivers.qiec.differentiation import JvpLimit, JvpUnsupported
from quivers.qiec.discharge import discharge_module
from quivers.qiec.effect_law_schema import _module_digest
from quivers.qiec.effects import EMPTY_ROW, EffectRequest, RowEntry
from quivers.qiec.evaluator import (
    Evaluator,
    FuelExhaustedError,
    RuntimeRequest,
    Scope,
    _Continue,
    _Frame,
    _Returned,
)
from quivers.qiec.finite_bernoulli_batch import BernoulliRowReplay
from quivers.qiec.identifiers import ComputationId, EffectInstanceId, OperationId
from quivers.qiec.laws import _validate_limit
from quivers.qiec.module import NamedComputation, QiecModule, validate_module
from quivers.qiec.scored_bernoulli_tensor_replay import (
    _ScoredScalarReplay,
    _ScoredTensorMachine,
    _channels,
    _check_direct_score,
)
from quivers.qiec.bernoulli_estimators import _check_request
from quivers.qiec.terms import Local
from quivers.qiec.types import REAL

type _OperationKey = tuple[EffectInstanceId, OperationId]
type _RequestAddress = tuple[EffectInstanceId, OperationId, _Address]
type _RowAddress = tuple[str, int, _RequestAddress]
type _Channels = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


@dataclass(frozen=True, slots=True)
class RowParallelOperation:
    """Declare one nominal outward operation and its ordinary implementation.

    Parameters
    ----------
    instance : EffectInstanceId
        The exact declared instance present in the source entry's row.
    operation : OperationId
        The operation of that instance's interface.
    implementation : ComputationId
        A named, closed, pure scalar Real computation with the same signature.
    """

    instance: EffectInstanceId
    operation: OperationId
    implementation: ComputationId


@dataclass(frozen=True, slots=True)
class RowParallelTensorReplay:
    """Matched source and physical observations for a declared lane operation.

    Parameters
    ----------
    declarations : tuple of RowParallelOperation
        The checked nominal operation implementations.
    computation : ComputationId
        The original entry.
    source_digest, staged_digest : str
        The original graph and the actual selected discharge.
    replay : BernoulliTensorResult
        The returned values, draw log probabilities, tapes and physical work.
    request_order : tuple
        The chronological outward instance, operation and complete local
        address for every draw, additive factor and declared operation.
    factor_scores, operation_values : torch.Tensor
        The log factor contributions and deterministic answers in separate
        row-major arrays, each in request order for its operation.
    value_jvp, draw_jvp, factor_jvp, operation_jvp : torch.Tensor
        The corresponding fixed-tape directional actions.
    reference_steps : int
        Aggregate metered scalar source work, including implementation steps.
    """

    stage: ClassVar[Literal["row-parallel-tensor-replay"]] = (
        "row-parallel-tensor-replay"
    )
    declarations: tuple[RowParallelOperation, ...]
    computation: ComputationId
    source_digest: str
    staged_digest: str
    replay: BernoulliTensorResult
    request_order: tuple[_RequestAddress, ...]
    factor_scores: torch.Tensor
    operation_values: torch.Tensor
    value_jvp: torch.Tensor
    draw_jvp: torch.Tensor
    factor_jvp: torch.Tensor
    operation_jvp: torch.Tensor
    reference_steps: int

    @property
    def operation_addresses(self) -> tuple[tuple[_RowAddress, ...], ...]:
        """Lift each original declared operation address to its lane.

        Returns
        -------
        tuple
            The ordered complete operation addresses for every row.
        """
        keys = {(item.instance, item.operation) for item in self.declarations}
        local = tuple(address for address in self.request_order if address[:2] in keys)
        return tuple(
            tuple((tape.axis, tape.ordinal, address) for address in local)
            for tape in self.replay.tapes
        )


@dataclass(frozen=True, slots=True)
class _CheckedRow:
    """The exact checked owner and interpretations of its outward row.

    Parameters
    ----------
    registry, owner, lanes, lane_instances, random, score, implementations
        The checked graph and source entry, exact deterministic lane rows
        and instances, optional native rows, and exact nominal bindings.
    """

    registry: KernelRegistry
    owner: NamedComputation
    lanes: tuple[RowEntry, ...]
    lane_instances: frozenset[EffectInstanceId]
    random: RowEntry | None
    score: RowEntry | None
    implementations: Mapping[_OperationKey, NamedComputation]


def _check_row(
    module: QiecModule,
    computation: ComputationId,
    declarations: tuple[RowParallelOperation, ...],
) -> _CheckedRow:
    """Check a source entry and each exact pure nominal operation binding.

    Parameters
    ----------
    module, computation, declarations
        The checked graph candidate and independently selected identities.

    Returns
    -------
    _CheckedRow
        The known row and its closed lexical implementations.

    Raises
    ------
    JvpUnsupported
        If the requested row, operation or implementation is unsupported.
    ValueError
        If declaration keys repeat.
    """
    registry = validate_module(module)
    owners = {item.id: item for item in module.computations}
    owner = owners.get(computation)
    if (
        owner is None
        or owner.telescope
        or owner.type.result != REAL
        or any(parameter.type != REAL for parameter in owner.parameters)
        or owner.type.effects.tail is not None
    ):
        raise JvpUnsupported(
            "row-parallel replay needs a monomorphic scalar Real entry"
        )
    entries = owner.type.effects.entries
    lanes = tuple(entry for entry in entries if entry.effect not in (RANDOM, SCORE))
    by_instance = {entry.instance: entry for entry in lanes}
    lane_instances = frozenset(by_instance)
    builtins = {item.ref.id for item in BUILTIN_EFFECTS}
    if any(entry.effect.id in builtins for entry in lanes) or any(
        sum(entry.effect == effect for entry in entries) > 1
        for effect in (RANDOM, SCORE)
    ):
        raise JvpUnsupported(
            "row-parallel replay needs declared ordinary instances and at most one Random or Score instance each"
        )
    declared_instances = {item.instance for item in declarations}
    if declared_instances - lane_instances:
        raise JvpUnsupported("a declared nominal instance is outside the source row")
    if lane_instances - declared_instances:
        raise JvpUnsupported(
            "an outward nominal instance has no row-parallel declaration"
        )
    random = next((entry for entry in entries if entry.effect == RANDOM), None)
    score = next((entry for entry in entries if entry.effect == SCORE), None)
    implementations: dict[_OperationKey, NamedComputation] = {}
    for declaration in declarations:
        key = declaration.instance, declaration.operation
        if key in implementations:
            raise ValueError(
                "duplicate row-parallel declaration for one nominal operation"
            )
        lane = by_instance[declaration.instance]
        registered = registry.operations.get(declaration.operation)
        if registered is None or registered[0].ref != lane.effect:
            raise JvpUnsupported(
                "the declared operation does not belong to its nominal instance"
            )
        interface, operation = registered
        implementation = owners.get(declaration.implementation)
        argument_types = tuple(argument.type for argument in operation.arguments)
        if (
            interface.telescope
            or operation.telescope
            or operation.result_type != REAL
            or any(type_ != REAL for type_ in argument_types)
            or implementation is None
            or implementation.telescope
            or implementation.type.result != operation.result_type
            or tuple(parameter.type for parameter in implementation.parameters)
            != argument_types
        ):
            raise JvpUnsupported(
                "row-parallel implementation must match the exact scalar Real signature"
            )
        if implementation.type.effects != EMPTY_ROW or not _address_inert(
            implementation.body
        ):
            raise JvpUnsupported(
                "row-parallel implementation must be closed and address-inert"
            )
        _check_tensor_terms(module, implementation)
        implementations[key] = implementation
    return _CheckedRow(
        registry, owner, lanes, lane_instances, random, score, implementations
    )


def _check_row_request(checked: _CheckedRow, request: EffectRequest) -> None:
    """Require one direct checked outward operation at its original site.

    Parameters
    ----------
    checked, request
        The selected nominal row and actual reached request.

    Raises
    ------
    JvpUnsupported
        If a nominal request differs from its rule or has no static address.
    """
    if request.instance in checked.lane_instances:
        if (request.instance, request.operation) not in checked.implementations:
            raise JvpUnsupported(
                "reached nominal operation has no row-parallel declaration"
            )
        if (
            request.result_type != REAL
            or request.static_arguments
            or request.origin.static_site is None
        ):
            raise JvpUnsupported(
                "row-parallel replay needs a direct addressed scalar operation"
            )
    elif checked.random is not None and request.instance == checked.random.instance:
        _check_request(request, checked.random.instance)
    elif checked.score is not None and request.instance == checked.score.instance:
        _check_direct_score(checked.score, request)
    else:
        raise JvpUnsupported(
            "row-parallel replay reached an undeclared outward instance"
        )


def _answer_lane(
    machine: Evaluator,
    implementation: NamedComputation,
    request: RuntimeRequest,
    shape: tuple[int, ...],
) -> torch.Tensor:
    """Execute the checked lexical body with the active machine's fuel.

    Parameters
    ----------
    machine : Evaluator
        The actual reference or physical evaluator.
    implementation : NamedComputation
        The closed address-inert body already checked for this request.
    request : RuntimeRequest
        The original request and its evaluated arguments.
    shape : tuple of int
        Scalar shape for reference or one physical independent row dimension.

    Returns
    -------
    torch.Tensor
        The valid finite Real answer in the expected scalar or lane shape.

    Raises
    ------
    JvpUnsupported
        If the actual result leaves the measurement's value domain.
    """
    # This body cannot allocate an address or access the caller's frames.
    # The ordinary drive meters every executed computation on this machine.
    environment = Scope(zip(implementation.parameters, request.arguments, strict=True))
    value = machine._drive_computation(implementation.body, environment, [], ())
    if (
        not isinstance(value, torch.Tensor)
        or value.dtype != torch.float64
        or value.shape not in ((), shape)
        or not bool(torch.isfinite(value.detach()).all())
    ):
        raise JvpUnsupported(
            "row-parallel operation needs a finite scalar Real answer per lane"
        )
    return value.expand(shape)


class _RowTensorMachine(_ScoredTensorMachine):
    """Run outward declared operations and built-in requests on physical rows.

    Parameters
    ----------
    module, rows, replay, fuel, checked
        The checked graph, physical inputs, addressed tapes, shared fuel,
        and nominal implementation.
    """

    def __init__(
        self,
        module: QiecModule,
        rows: torch.Tensor,
        replay: tuple[tuple[_Address, ...], torch.Tensor],
        fuel: int,
        checked: _CheckedRow,
    ) -> None:
        super().__init__(module, rows, replay, fuel)
        self.checked = checked
        self.ordered: list[_RequestAddress] = []
        self.operations: list[torch.Tensor] = []

    def _dispatch(
        self,
        request: RuntimeRequest,
        environment: Scope[Local, HeldValue],
        stack: list[_Frame],
        search_index: int,
    ) -> _Continue:
        """Run a checked direct request, retaining its original identity.

        Parameters
        ----------
        request, environment, stack, search_index
            The original reached request and physical machine context.

        Returns
        -------
        _Continue
            The original continuation with its operation answer.

        Raises
        ------
        JvpUnsupported
            If a source address repeats or an actual answer has an invalid shape.
        """
        address = request.address
        self.ordered.append((request.instance, request.operation, address))
        if request.instance not in self.checked.lane_instances:
            return super()._dispatch(request, environment, stack, search_index)
        if address in self.seen:
            raise JvpUnsupported("row-parallel tensor replay repeats a source address")
        self.seen.add(address)
        implementation = self.checked.implementations[
            (request.instance, request.operation)
        ]
        answer = _answer_lane(self, implementation, request, (self.count,))
        self.operations.append(answer)
        return _Continue(
            current=_Returned(value=answer),
            environment=environment,
            resumption_path=request.resumption_path,
        )


class _RowScalarReplay(_ScoredScalarReplay):
    """Interpret the original source with its ordinary authored handlers.

    Parameters
    ----------
    module, row, tape, fuel, checked
        The original source, scalar input and tape, fuel, and nominal
        implementation of its selected outward operation.
    """

    def __init__(
        self,
        module: QiecModule,
        row: torch.Tensor,
        tape: BernoulliRowReplay,
        fuel: int,
        checked: _CheckedRow,
    ) -> None:
        super().__init__(module, row, tape, fuel)
        self.checked = checked
        self.ordered: list[_RequestAddress] = []
        self.operations: list[torch.Tensor] = []

    def _dispatch(
        self,
        request: RuntimeRequest,
        environment: Scope[Local, HeldValue],
        stack: list[_Frame],
        search_index: int,
    ) -> object:
        """Use the declared rule only for its selected nominal instance.

        Parameters
        ----------
        request, environment, stack, search_index
            The original reached request and scalar machine context.

        Returns
        -------
        object
            The original scalar continuation, with the checked answer.

        Raises
        ------
        JvpUnsupported
            If a source address repeats or an actual answer has an invalid shape.
        """
        address = request.address
        if request.instance not in self.checked.lane_instances:
            if request.operation in (RANDOM_SAMPLE, SCORE_ADD):
                self.ordered.append((request.instance, request.operation, address))
            return super()._dispatch(request, environment, stack, search_index)
        if address in self.seen:
            raise JvpUnsupported("row-parallel scalar replay repeats a source address")
        self.seen.add(address)
        self.ordered.append((request.instance, request.operation, address))
        implementation = self.checked.implementations[
            (request.instance, request.operation)
        ]
        answer = _answer_lane(self, implementation, request, ())
        self.operations.append(answer)
        return _Continue(
            current=_Returned(value=answer),
            environment=environment,
            resumption_path=request.resumption_path,
        )


def _measure(
    build: Callable[[torch.Tensor], _RowTensorMachine | _RowScalarReplay],
    checked: _CheckedRow,
    inputs: tuple[torch.Tensor, torch.Tensor],
    direction: tuple[torch.Tensor, torch.Tensor],
    draw_count: int,
) -> tuple[_Channels, _Channels, tuple[_RequestAddress, ...], int]:
    """Evaluate one physical or scalar replay and measure every channel.

    Parameters
    ----------
    build, checked, inputs, direction, draw_count
        The private evaluator constructor, checked graph, actual tensors,
        matching first direction and required tape length.

    Returns
    -------
    tuple
        The live measurements, first actions, original request order and
        consumed evaluator steps.

    Raises
    ------
    ValueError
        If a supplied draw was not reached.
    JvpLimit
        If the actual evaluator reaches its previously assigned bound.
    """
    machine: _RowTensorMachine | _RowScalarReplay | None = None

    def execute(shared: torch.Tensor, local: torch.Tensor) -> _Channels:
        """Evaluate the checked replay on its live parameters.

        Parameters
        ----------
        shared, local : torch.Tensor
            Shared and row-local inputs.

        Returns
        -------
        tuple
            The live value and distinguished request outputs.

        Raises
        ------
        ValueError
            If a draw was not reached.
        """
        nonlocal machine
        machine = build(local)
        arguments = (*shared.unbind(), *local.unbind(dim=-1))
        value = machine.evaluate_validated(
            checked.owner.body,
            checked.registry,
            dict(zip(checked.owner.parameters, arguments, strict=True)),
        )
        assert isinstance(value, torch.Tensor)
        if len(machine.scores) != draw_count:
            raise ValueError("row-parallel replay contains unused draws")
        value = value.expand(local.shape[:-1])
        operations = machine.operations
        return (
            *_channels(value, machine.scores, machine.factors),
            torch.stack(operations, dim=-1)
            if operations
            else value.new_empty((*value.shape, 0)),
        )

    try:
        primal, tangent = cast(
            tuple[_Channels, _Channels], torch.func.jvp(execute, inputs, direction)
        )
    except FuelExhaustedError as error:
        raise JvpLimit("row-parallel replay exhausted its evaluator fuel") from error
    assert machine is not None
    return primal, tangent, tuple(machine.ordered), machine._steps


def check_row_parallel_tensor_replay(
    source: QiecModule,
    computation: ComputationId,
    declarations: tuple[RowParallelOperation, ...],
    axis: str,
    shared: torch.Tensor,
    rows: torch.Tensor,
    tapes: tuple[BernoulliRowReplay, ...],
    *,
    shared_direction: torch.Tensor,
    row_directions: torch.Tensor,
    max_rows: int = 256,
    fuel: int = 50_000,
    max_reference_steps: int = 1_000_000,
) -> RowParallelTensorReplay:
    """Replay declared outward operations on admitted independent physical rows.

    The operation's typed Real body must be address-inert and tensor
    elementwise. Source scalar replay independently checks the selected
    discharge on the requested tapes and points. Float64 observations
    require equal zeros and agreement within eight machine epsilons relative
    to nonzero scalar coordinates.

    Parameters
    ----------
    source, computation, declarations
        The original checked source, independently chosen entry and nonempty
        tuple of nominal deterministic operation declarations.
    axis : str
        The row label in every supplied tape.
    shared, rows : torch.Tensor
        The shared scalar input vector and table of row-local inputs.
    tapes : tuple of BernoulliRowReplay
        Complete outward Bernoulli tapes in independent row order.
    shared_direction, row_directions : torch.Tensor
        The requested first directions of the same dtype, shape and device.
    max_rows, fuel, max_reference_steps : int
        Independent bounds on rows, physical steps and aggregate scalar steps.

    Returns
    -------
    RowParallelTensorReplay
        The matched physical observations, complete local addresses and work.

    Raises
    ------
    ValueError
        If an axis, tape, input or measured observation disagrees.
    TypeError
        If the declaration is outside its required host type.
    JvpUnsupported
        If a graph, declaration, or result leaves the checked fragment.
    JvpLimit
        If row count or a metered work bound is exceeded.
    """
    if (
        type(declarations) is not tuple
        or not declarations
        or any(not isinstance(item, RowParallelOperation) for item in declarations)
    ):
        raise TypeError(
            "row-parallel replay needs a nonempty tuple of typed declarations"
        )
    for name, bound in (
        ("max_rows", max_rows),
        ("fuel", fuel),
        ("max_reference_steps", max_reference_steps),
    ):
        _validate_limit(name, bound)
    if not isinstance(axis, str) or not axis.strip():
        raise ValueError("row-parallel replay needs a nonempty axis label")

    raw = _check_row(source, computation, declarations)
    selected = discharge_module(source).module
    staged = _check_row(selected, computation, declarations)
    if (
        staged.owner.type != raw.owner.type
        or staged.implementations != raw.implementations
    ):
        raise JvpUnsupported(
            "row-parallel discharge changed the nominal row implementation"
        )
    for module, checked, authored in ((source, raw, True), (selected, staged, False)):
        _check_scoped_graph(
            module,
            checked.owner,
            "row-parallel replay",
            partial(_check_row_request, checked),
            require_acyclic=True,
            allow_shot_scopes=True,
            allow_authored_control=authored,
            allow_subrows=True,
            lanes=checked.lanes,
        )
    _check_tensor_terms(
        selected,
        staged.owner,
        allow_score=staged.score is not None,
        lanes=staged.lane_instances,
    )
    arity = shared.numel()
    _check_axis_inputs(shared, rows, arity, len(raw.owner.parameters) - arity, max_rows)
    for value, direction in ((shared, shared_direction), (rows, row_directions)):
        if (
            value.dtype != torch.float64
            or direction.dtype != value.dtype
            or direction.shape != value.shape
            or direction.device != value.device
            or direction.layout != torch.strided
            or not bool(torch.isfinite(direction.detach()).all())
        ):
            raise ValueError(
                "row-parallel replay needs matching finite float64 directions"
            )
    replay = _axis_replay_columns(axis, tapes, rows)
    if raw.random is None and replay[0]:
        raise ValueError("deterministic row replay requires empty draw tapes")
    primal, tangent, order, steps = _measure(
        lambda local: _RowTensorMachine(selected, local, replay, fuel, staged),
        staged,
        (shared, rows),
        (shared_direction, row_directions),
        len(replay[0]),
    )
    if any(
        not bool(torch.isfinite(item.detach()).all()) for item in (*primal, *tangent)
    ):
        raise JvpUnsupported("row-parallel replay produced a nonfinite observation")
    reference_steps = 0
    names = (
        "value",
        "draw score",
        "factor score",
        "operation answer",
        "value JVP",
        "draw JVP",
        "factor JVP",
        "operation JVP",
    )
    for ordinal, tape in enumerate(tapes):
        remaining = max_reference_steps - reference_steps
        if remaining < 1:
            raise JvpLimit("row-parallel replay exhausted its aggregate scalar fuel")
        expected, action, original_order, work = _measure(
            lambda local: _RowScalarReplay(source, local, tape, remaining, raw),
            raw,
            (shared, rows[ordinal]),
            (shared_direction, row_directions[ordinal]),
            len(tape.choices),
        )
        reference_steps += work
        if original_order != order:
            raise ValueError(
                "row-parallel replay differs from the scalar nominal request schedule"
            )
        for name, actual, wanted in zip(
            names, (*primal, *tangent), (*expected, *action), strict=True
        ):
            if actual[ordinal].shape != wanted.shape or not torch.allclose(
                actual[ordinal], wanted, rtol=8 * torch.finfo(torch.float64).eps, atol=0
            ):
                raise ValueError(
                    f"row-parallel replay differs from scalar {name} at row {ordinal}"
                )
    values, draw_scores, factor_scores, operations = (
        item.detach().clone() for item in primal
    )
    value_jvp, draw_jvp, factor_jvp, operation_jvp = (
        item.detach().clone() for item in tangent
    )
    return RowParallelTensorReplay(
        declarations,
        computation,
        _module_digest(source),
        _module_digest(selected),
        BernoulliTensorResult(
            values, draw_scores, tapes, 1, steps, rows.shape[0] * steps
        ),
        order,
        factor_scores,
        operations,
        value_jvp,
        draw_jvp,
        factor_jvp,
        operation_jvp,
        reference_steps,
    )


__all__ = [
    "RowParallelOperation",
    "RowParallelTensorReplay",
    "check_row_parallel_tensor_replay",
]
