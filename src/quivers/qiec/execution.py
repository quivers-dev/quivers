"""Named, checked execution for whole QIEC modules.

The evaluator deliberately operates on core terms and process-local
attachments.  This module supplies the user-facing boundary above it: it
selects a named computation, specializes its static telescope, validates host
arguments and results, creates a new attachment table for every invocation,
and reports failures with stable diagnostic codes.

Runtime providers are explicit.  A configuration names registered provider
factories (or carries provider objects when used from Python); no module import
or ambient attachment registry is consulted by ``run_named``.
"""

from __future__ import annotations

import math

from dataclasses import dataclass
from operator import itemgetter
from fractions import Fraction
from functools import lru_cache, partial

from collections.abc import Callable, Mapping
from importlib.metadata import entry_points
import json
from pathlib import Path
import weakref
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, NoReturn, Protocol, cast

import didactic.api as dx
import torch

from quivers._lazy import lazy_module
from quivers._positions import evaluating, everywhere
from quivers._values import HeldValue, OPAQUE_BY_IDENTITY, OPAQUE_BY_VALUE
from quivers.qiec._models import QiecModel
from quivers.qiec.evaluator import (
    EvaluationError,
    Evaluator,
    FuelExhaustedError,
    HoleClosure,
    KernelFailure,
    Indeterminate,
    RuntimeAttachments,
    RuntimeClosure,
    RuntimeConstructor,
    RuntimeRecord,
    RuntimeInjection,
    RuntimeVariant,
    RuntimeClause,
    RuntimeHandler,
    RuntimeRequest,
    RuntimeTypeMismatch,
    RuntimeValidator,
    Resumption,
    UnhandledEffectError,
    _instantiate_computation,
    _ParametricContexts,
)
from quivers.qiec.builtins import (
    BUILTIN_EFFECTS,
    abort_handler,
    draw_handler,
    draw_scoring_handler,
    enumerate_handler,
    param_handler,
    ReplayPolicy,
    replay_handler,
    score_handler,
    search_handler,
    settlement_handler,
    weight_handler,
)
from quivers.qiec.canonical import (
    LOG_WEIGHT,
    RANDOM,
    SAMPLEABLE_CONSTRUCTOR,
    SITE_CONSTRUCTOR,
    tensor_shape,
)
from quivers.qiec.contracts import ContractNotMet, FailurePolicy
from quivers.qiec.effects import (
    EffectRequest,
    HandlerDef,
    ResumptionGrade,
    render_row,
)
from quivers.qiec._boolean_chart import boolean_chart_handler
from quivers.qiec._boolean_deduction_outcomes import deduction_boolean_outcomes_handler
from quivers.qiec.deduction_outcomes import (
    deduction_outcomes_handler,
    deduction_proofs_handler,
    outcome_terms,
    outcome_grouping_handler,
    outcome_law_handler,
)
from quivers.qiec.host_values import (
    HostValueError,
    host_array,
    host_sum,
    typed_host_value,
)
from quivers.qiec.linear_deduction import linear_goal_handler
from quivers.qiec.relation_capped_path_law import CappedRelationPathLaw
from quivers.qiec.relation_path_law import RelationPathLaw
from quivers.qiec.structured_sampleables import FiniteSampleable
from quivers.qiec.foreign import (
    StringGraphBeliefQuery,
    StringGraphQuery,
    DeductionLinearGoal,
    DeductionBooleanChart,
    DeductionQuotient,
    DeductionWitness,
    JudgmentQuery,
    TapeSymbols,
    TextRelationQuery,
    DeductionBooleanOutcomes,
    DeductionOutcomeGrouping,
    DeductionOutcomeLaw,
    DeductionOutcomes,
    DeductionProofs,
    Enumeration,
    SemiringProduct,
    SemiringSum,
    Settlement,
)
from quivers.qiec.evidence import BranchGiven, Reflexivity
from quivers.qiec.identifiers import (
    EffectInstanceId,
    OperationId,
    SourceOrigin,
)
from quivers.qiec.invariants import InternalInvariantError
from quivers.qiec.kinds import (
    EffectBinder,
    IndexBinder,
    IntSort,
    NatSort,
    ShapeSort,
    TypeBinder,
    UserIndexSort,
)
from quivers.qiec.distributions import DistributionBackend
from quivers.qiec.checking import KernelError, KernelRegistry
from quivers.qiec.goals import HoleGoal, check_filling, hole_goals
from quivers.qiec.erasure import is_own_erasure
from quivers.qiec.holes import holes_in
from quivers.qiec.module import (
    NamedComputation,
    QiecModule,
    _named_laws,
    _recheck_bodies,
    _value_functions,
    declaration_registry,
    instance_names,
    validate_module,
)
from quivers.qiec.numbers import (
    NumberDomain,
    NumberKind,
    PositionDependentControl,
    host_value,
    machine_value,
    number_kind,
)
from quivers.qiec.substitution import (
    StaticSubstitution,
    instantiate_telescope,
    substitute_computation,
    substitute_type,
    substitute_value,
)
from quivers.qiec.terms import (
    Call,
    Computation,
    Local,
    Return,
    Value,
    Var,
)
from quivers.qiec.types import (
    sum_summands,
    render_static,
    STRING,
    UNIT,
    EqualityType,
    FunctionType,
    IndexConstructor,
    IndexProduct,
    IndexSum,
    add_indices,
    multiply_indices,
    IndexLiteral,
    IndexTerm,
    ShapeIndex,
    StaticArgument,
    TypeApplication,
    TypeExpr,
    TypeVariable,
    SCALAR_TYPES,
    RecordType,
    VariantType,
    fin_extent,
    product_type,
)

if TYPE_CHECKING:
    from quivers.qiec import (
        _deduction_witness,
        _string_graph_queries,
        _structural_quotient,
        _tape_symbols,
        _tensor_compile,
        _text_relation,
    )
else:
    # finite witnesses derive their nominal layout from a serialized
    # fingerprint, and serialization imports this module
    _deduction_witness = lazy_module("quivers.qiec._deduction_witness")
    # the structural quotient answers through the witness bridge
    _structural_quotient = lazy_module("quivers.qiec._structural_quotient")
    # the query runtimes of relations and string graphs load the relation
    # engine, and with it NumPy, when a handler is installed for a run;
    # importing and checking a module reads only their contracts
    _string_graph_queries = lazy_module("quivers.qiec._string_graph_queries")
    _tape_symbols = lazy_module("quivers.qiec._tape_symbols")
    _tensor_compile = lazy_module("quivers.qiec._tensor_compile")
    _text_relation = lazy_module("quivers.qiec._text_relation")


type TraceObserver = Callable[["ExecutionTraceEvent"], None]
"""A callback receiving each event an execution emits, in order."""


class ExecutionTraceEvent(QiecModel):
    """One stable event emitted by a named QIEC invocation.

    The detail mapping is an owned snapshot retained by identity.

    Parameters
    ----------
    sequence
        The event's position in the invocation's trace, from zero.
    event
        The stable event name, such as ``"run.started"``.
    computation
        The name of the computation being run.
    detail
        JSON-compatible event data; frozen on construction.
    """

    sequence: int
    event: str
    computation: str
    detail: Mapping[str, HeldValue] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_IDENTITY
    )

    @dx.model_validator()
    def _freeze_detail(self) -> None:
        """Freeze ``detail`` so a recorded event cannot change after emission."""
        self._normalize_field("detail", MappingProxyType(dict(self.detail)))

    def to_data(self) -> dict[str, object]:
        """Render the event as JSON-compatible data.

        Returns
        -------
        dict[str, object]
            The sequence number, event name, computation name, and detail
            mapping, with every detail value made JSON-compatible.
        """
        return {
            "sequence": self.sequence,
            "event": self.event,
            "computation": self.computation,
            "detail": _json_value(dict(self.detail)),
        }


class ExecutionTraceRecorder(QiecModel):
    """Collect events while also satisfying the :class:`TraceObserver` API.

    The mutable event list retains its identity through record updates.

    Parameters
    ----------
    events
        The recorded events, in order; empty to start.
    """

    events: list[ExecutionTraceEvent] = dx.field(
        default_factory=list, opaque=True, extras=OPAQUE_BY_IDENTITY
    )

    def __call__(self, event: ExecutionTraceEvent) -> None:
        """Record one event.

        Parameters
        ----------
        event
            The event the invocation just emitted.
        """
        self.events.append(event)


class ExecutionDiagnostic(QiecModel):
    """A stable failure at the source-to-host execution boundary.

    Parameters
    ----------
    code
        The stable diagnostic code, such as ``"qiec-run-arity"``.
    message
        The human-readable explanation.
    computation
        The named computation involved, if any.
    origin
        The source location involved, if any.
    severity
        ``"error"``, ``"warning"``, or ``"note"``.
    """

    code: str
    message: str
    computation: str | None = None
    origin: SourceOrigin | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )
    severity: Literal["error", "warning", "note"] = "error"

    def to_data(self) -> dict[str, object]:
        """Render the diagnostic as JSON-compatible data.

        Returns
        -------
        dict[str, object]
            The code, severity, message, computation name, and origin (or
            ``None`` when the failure has no source location).
        """
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "computation": self.computation,
            "origin": self.origin.to_data() if self.origin is not None else None,
        }


class ExecutionFailure(EvaluationError):
    """Raised with a serializable diagnostic when named execution cannot run.

    Parameters
    ----------
    diagnostic
        The failure, kept on the error as ``diagnostic``; its message
        becomes the error's message.
    """

    def __init__(self, diagnostic: ExecutionDiagnostic) -> None:
        super().__init__(diagnostic.message)
        self.diagnostic = diagnostic


class ProgramAborted(ExecutionFailure):
    """A program discarded its continuation and has zero density.

    Parameters
    ----------
    module
        The module declaring the abort payload's constructors.
    payload
        The checked value passed to ``abort``, retained for inspection.
    """

    log_joint = -math.inf

    def __init__(self, module: QiecModule, payload: object) -> None:
        self.payload = payload
        if isinstance(payload, RuntimeConstructor):
            reason = next(
                (
                    item.name
                    for item in module.constructors
                    if item.id == payload.constructor
                ),
                "unknown constructor",
            )
        else:
            reason = repr(payload)
        super().__init__(
            ExecutionDiagnostic(
                code="qiec-program-abort", message=f"program aborted with {reason}"
            )
        )


def program_abort_handler(
    module: QiecModule, error_type: TypeExpr, answer: TypeExpr, key: str
) -> RuntimeHandler:
    """Terminate a program when its abort instance receives a request.

    Parameters
    ----------
    module
        The module declaring the payload.
    error_type
        The abort instance's argument.
    answer
        The computation's successful answer type.
    key
        The identity of this installation.

    Returns
    -------
    RuntimeHandler
        A zero-resumption handler raising ``ProgramAborted`` on refusal.
    """

    def refuse(payload: object) -> object:
        """Retain the payload and discard this run.

        Parameters
        ----------
        payload
            The checked argument to the abort request.

        Raises
        ------
        ProgramAborted
            On every request. A refusal has no continuation.
        """
        raise ProgramAborted(module, payload)

    return abort_handler(
        error_type=error_type,
        input_type=answer,
        output_type=answer,
        on_abort=refuse,
        duplicable_context=True,
        key=key,
    )


class RuntimeProvider(Protocol):
    """An explicit source of process-local handlers and type validators."""

    @property
    def name(self) -> str:
        """The provider's stable name, reported in traces and result labels."""
        ...

    def attach(self, module: QiecModule, attachments: RuntimeAttachments) -> None:
        """Bind this provider's handlers into a fresh attachment table.

        Parameters
        ----------
        module
            The validated module whose handlers and effects are being served.
        attachments
            The per-invocation table receiving runtime handlers.
        """
        ...

    def validator_for(self, type_: TypeExpr) -> RuntimeValidator | None:
        """Supply a host validator for a runtime type, if this provider has one.

        Parameters
        ----------
        type_
            The closed QIEC type an argument or result must inhabit.

        Returns
        -------
        RuntimeValidator | None
            A predicate over host values, or ``None`` when this provider does
            not cover the type.
        """
        ...


def _replay_values(
    options: Mapping[str, object], handler: str
) -> Mapping[object, object]:
    """The site table a replay handler is configured with.

    Parameters
    ----------
    options : Mapping[str, object]
        The handler's configuration.
    handler : str
        The handler's name, for the diagnostic.

    Returns
    -------
    Mapping[object, object]
        Site label to the value replayed there.

    Raises
    ------
    ValueError
        If the configuration carries no ``values`` mapping.
    """
    values = options.get("values")
    if not isinstance(values, Mapping):
        raise ValueError(f"core replay handler {handler!r} needs a `values` mapping")
    return values


def _replay_policy(options: Mapping[str, object], handler: str) -> ReplayPolicy:
    """The scoring policy a replay handler is configured with.

    Parameters
    ----------
    options : Mapping[str, object]
        The handler's configuration.
    handler : str
        The handler's name, for the diagnostic.

    Returns
    -------
    ReplayPolicy
        The policy named by ``policy``; scoring replay by default.

    Raises
    ------
    ValueError
        If the policy is not one of the enumeration's values.
    """
    policy = options.get("policy", ReplayPolicy.CLAMP_AND_SCORE.value)
    try:
        return ReplayPolicy(policy)
    except ValueError as error:
        raise ValueError(
            f"core replay handler {handler!r} has unknown policy {policy!r}"
        ) from error


def _replay_score_instance(options: Mapping[str, object]) -> EffectInstanceId | None:
    """The score instance a scoring replay handler adds densities to.

    Parameters
    ----------
    options : Mapping[str, object]
        The handler's configuration.

    Returns
    -------
    EffectInstanceId | None
        The instance named by ``score_instance``, or ``None``.

    Raises
    ------
    ValueError
        If the option is present but is no instance identity.
    """
    instance = options.get("score_instance")
    if instance is None:
        return None
    if not isinstance(instance, EffectInstanceId):
        raise ValueError(
            "core replay handler's `score_instance` must be an instance identity"
        )
    return instance


def _rekey(built: RuntimeHandler, definition: HandlerDef) -> RuntimeHandler:
    """Re-key a prelude handler under a module's declaration.

    Every installation the handler builds later, whether fresh through
    its ``context_factory`` or forked for another shot through its
    ``fork_context``, is re-keyed the same way, so the declaration the
    kernel checked governs each of them.

    Parameters
    ----------
    built : RuntimeHandler
        The prelude implementation.
    definition : HandlerDef
        The module's declaration.

    Returns
    -------
    RuntimeHandler
        The implementation under the declaration.
    """
    changes: dict[str, HeldValue] = {"definition": definition}
    if built.context_factory is not None:
        prototype_factory = built.context_factory

        def context_factory() -> RuntimeHandler:
            """Build a fresh installation under the module's declaration.

            Returns
            -------
            RuntimeHandler
                The prelude installation re-keyed to the declaration.
            """
            return _rekey(prototype_factory(), definition)

        changes["context_factory"] = context_factory
    if built.fork_context is not None:
        prototype_fork = built.fork_context

        def fork_context(handler: RuntimeHandler) -> RuntimeHandler:
            """Fork an installation under the module's declaration.

            Parameters
            ----------
            handler : RuntimeHandler
                The installation forked.

            Returns
            -------
            RuntimeHandler
                The prelude fork re-keyed to the declaration.
            """
            return _rekey(prototype_fork(handler), definition)

        changes["fork_context"] = fork_context
    return built.with_(**changes)


def _weight_type(definition: HandlerDef) -> TypeExpr:
    """The weight type a ``Weight[K]`` handler declaration accumulates.

    Parameters
    ----------
    definition
        A handler declaration for a saturated ``Weight`` interface.

    Returns
    -------
    TypeExpr
        The interface's type argument.

    Raises
    ------
    ValueError
        If the declaration does not handle ``Weight[K]`` for a type
        ``K``.
    """
    effect = definition.effect
    if effect.name != "Weight" or len(effect.arguments) != 1:
        raise ValueError(
            f"core handler {definition.name!r} must handle Weight[K] to collect"
        )
    argument = effect.arguments[0]
    if not isinstance(argument, TypeApplication | TypeVariable):
        raise ValueError(
            f"core handler {definition.name!r} handles Weight at a non-type argument"
        )
    return argument


class CoreRuntimeProvider(QiecModel):
    """Primitive validators plus explicitly configured structural handlers.

    ``options.handlers`` maps authored handler names to either
    ``{"kind": "passthrough"}``, ``{"kind": "state", "initial": ...}``,
    or ``{"kind": "scripted", "responses": {"op": [...]}}``.  The source
    handler still controls types, coverage, and resumption grades; options
    supply only process-local clause behavior and state.

    The options mapping is an owned snapshot retained by identity so
    configured live values keep their runtime behavior.

    Parameters
    ----------
    options
        JSON-compatible configuration; frozen on construction.
    name
        The provider's name, reported in traces and result labels.
    """

    options: Mapping[str, HeldValue] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    name: str = "core"

    @dx.model_validator()
    def _freeze_options(self) -> None:
        """Freeze ``options`` so a provider's configuration cannot drift."""
        self._normalize_field("options", MappingProxyType(dict(self.options)))

    def attach(self, module: QiecModule, attachments: RuntimeAttachments) -> None:
        """Bind one structural handler per configured authored handler.

        Parameters
        ----------
        module
            The validated module whose handlers the configuration names.
        attachments
            The per-invocation table receiving the constructed handlers.

        Raises
        ------
        ValueError
            If ``options.handlers`` is not an object, names a handler the module
            does not declare, holds a non-object configuration, or requests a
            kind other than ``passthrough``, ``scripted``, ``state``, or one
            of the prelude kinds ``draw``, ``draw-scoring`` (with the option
            ``score_instance``), ``replay``, ``score``, ``param`` (with the
            option ``values``), and ``declared``, which serves a foreign
            handler by the semantics its declaration states (with the
            options ``on_failure`` and ``reports`` for a settlement).
        """
        numbers = attachments.numbers
        configured = self.options.get("handlers", {})
        if not isinstance(configured, Mapping):
            raise ValueError("core runtime option 'handlers' must be an object")
        definitions = {handler.name: handler for handler in module.handlers}
        unknown = set(configured) - set(definitions)
        if unknown:
            raise ValueError(
                f"core runtime names unknown handlers: {', '.join(sorted(unknown))}"
            )
        operation_names = {
            operation.id: operation.name
            for effect in module.effects
            for operation in effect.operations
        }
        for handler_name, raw_options in configured.items():
            if not isinstance(handler_name, str) or not isinstance(
                raw_options, Mapping
            ):
                raise ValueError("each core handler configuration must be an object")
            definition = definitions[handler_name]
            kind = raw_options.get("kind")
            if kind == "passthrough":
                runtime = self._passthrough(definition, raw_options, operation_names)
            elif kind == "scripted":
                runtime = self._scripted(definition, raw_options, operation_names)
            elif kind == "state":
                runtime = self._state(definition, raw_options, operation_names)
            elif kind == "program-abort":
                runtime = self._prelude(
                    definition,
                    lambda: program_abort_handler(
                        module,
                        cast(TypeExpr, definition.effect.arguments[0]),
                        definition.input_type,
                        definition.name,
                    ),
                    "Abort",
                )
            elif kind == "draw":
                runtime = self._prelude(definition, draw_handler, "Random")
            elif kind == "draw-scoring":
                score_instance = _replay_score_instance(raw_options)
                if score_instance is None:
                    raise ValueError(
                        f"core handler {definition.name!r} of kind 'draw-scoring' "
                        "needs a `score_instance`"
                    )
                runtime = self._prelude(
                    definition,
                    lambda result_validator, answer_type: draw_scoring_handler(
                        score_instance=score_instance,
                        result_validator=result_validator,
                        answer_type=answer_type,
                    ),
                    "Random",
                )
            elif kind == "replay":
                runtime = self._prelude(
                    definition,
                    lambda result_validator, answer_type: replay_handler(
                        _replay_values(raw_options, definition.name),
                        host_numbers=numbers,
                        result_validator=result_validator,
                        policy=_replay_policy(raw_options, definition.name),
                        score_instance=_replay_score_instance(raw_options),
                        answer_type=answer_type,
                        type_validator=_core_validator,
                    ),
                    "Random",
                )
            elif kind == "declared":
                build = partial(
                    self._declared, options=raw_options, numbers=numbers, module=module
                )
                runtime = (
                    self._collector(definition, build)
                    if isinstance(definition.foreign, SemiringProduct)
                    else build(definition)
                )
            elif kind == "param":
                runtime = self._param(definition, raw_options, numbers)
            elif kind == "score":
                runtime = self._collector(
                    definition, partial(self._score, numbers=numbers)
                )
            else:
                raise ValueError(
                    f"core handler {handler_name!r} has unknown kind {kind!r}"
                )
            attachments.bind_handler(runtime)

    @staticmethod
    def _collector(
        definition: HandlerDef, build: Callable[[HandlerDef], RuntimeHandler]
    ) -> RuntimeHandler:
        """Make the answer validators of a collector at its installation.

        Parameters
        ----------
        definition : HandlerDef
            The declaration, possibly over an open static telescope.
        build : Callable
            Builds both the answer validator and its product with the
            validator of the accumulated weight.

        Returns
        -------
        RuntimeHandler
            The collector, retaining its builder when an answer type
            depends on the arguments of the handle expression.
        """
        runtime = build(definition)
        if definition.telescope and runtime.context_factory is not None:
            return runtime.with_(
                context_factory=_ParametricContexts(
                    default=runtime.context_factory, specialize=build
                )
            )
        return runtime

    def _score(self, definition: HandlerDef, numbers: NumberDomain) -> RuntimeHandler:
        """Build a score collector using the answer type of this installation.

        Parameters
        ----------
        definition : HandlerDef
            The declaration to implement.
        numbers : NumberDomain
            The invocation's numerical representation.

        Returns
        -------
        RuntimeHandler
            The collector keyed to the declaration.
        """
        return self._prelude(
            definition,
            lambda **_: score_handler(
                identity=numbers.zero(),
                weight_validator=_require_core_handler_validator(
                    LOG_WEIGHT, definition.name, "weight"
                ),
                answer_validator=_require_core_handler_validator(
                    definition.input_type, definition.name, "input"
                ),
                expose_total=definition.output_type != definition.input_type,
            )[0],
            "Score",
        )

    def _declared(
        self,
        definition: HandlerDef,
        options: Mapping[str, object],
        numbers: NumberDomain,
        module: QiecModule,
    ) -> RuntimeHandler:
        """Serve a foreign handler by the semantics its declaration states.

        Parameters
        ----------
        definition
            The module's handler declaration, whose ``foreign`` says what
            it computes.
        options
            The configuration: for a settlement, ``on_failure`` (a
            `FailurePolicy`, refusing when absent) and ``reports`` (the
            list an unestablished stop's report goes to).
        numbers
            The invocation's numbers, which hold a collector's unit.
        module
            The checked module that supplies the nominal types for a finite law.

        Returns
        -------
        RuntimeHandler
            The implementation keyed under the module's declaration.

        Raises
        ------
        ValueError
            If the declaration states no semantics, its clauses do not fit
            them, or a settlement's options are malformed.
        MissingLaw
            If the semiring does not establish the laws the handler
            relies on.
        """
        semantics = definition.foreign
        if semantics is None:
            raise ValueError(
                f"core handler {definition.name!r} states no foreign semantics to "
                "serve it by"
            )
        if isinstance(semantics, SemiringSum):
            return search_handler(
                definition,
                self._single_clause(definition, ResumptionGrade.UNRESTRICTED),
                semantics=semantics,
                alternative_validator=lambda value: True,
            )
        if isinstance(semantics, SemiringProduct):
            semiring = semantics.semiring
            semiring.require(semantics.laws, f"collector {definition.name!r}")
            weight_type = _weight_type(definition)
            return self._prelude(
                definition,
                lambda **_: weight_handler(
                    machine_value(semiring.carrier, semiring.unit(), numbers),
                    lambda left, right: semiring.times(left, right, numbers),  # type: ignore[arg-type]
                    _kernel_validator(weight_type),
                    weight_type=weight_type,
                    answer_type=definition.input_type,
                    answer_validator=_kernel_validator(definition.input_type),
                    forkable=semantics.forkable,
                )[0],
                "Weight",
            )
        if isinstance(semantics, Enumeration):
            return self._prelude(
                definition,
                lambda result_validator, answer_type: enumerate_handler(
                    result_validator,
                    answer_type=answer_type,
                    weight_type=definition.output_type if semantics.grouped else None,
                    reduction=semantics.reduction,
                ),
                "Random",
            )
        if isinstance(semantics, DeductionLinearGoal):
            return linear_goal_handler(
                definition,
                self._single_clause(definition, ResumptionGrade.LINEAR),
                semantics,
            )
        if isinstance(semantics, TextRelationQuery):
            return _text_relation.text_relation_handler(definition, semantics)
        if isinstance(semantics, JudgmentQuery):
            from quivers.qiec._judgment_query import judgment_handler

            layout = _registry_of(module).layout
            return judgment_handler(definition, semantics, module.module, layout)
        if isinstance(semantics, TapeSymbols):
            return _tape_symbols.tape_symbols_handler(definition, semantics)
        if isinstance(semantics, StringGraphQuery | StringGraphBeliefQuery):
            return _string_graph_queries.string_graph_handler(definition, semantics)
        if isinstance(semantics, DeductionBooleanChart):
            return boolean_chart_handler(
                definition,
                self._single_clause(definition, ResumptionGrade.LINEAR),
                semantics,
                module.constructors,
            )
        if isinstance(semantics, DeductionQuotient):
            return _structural_quotient.quotient_handler(
                definition,
                self._single_clause(definition, ResumptionGrade.LINEAR),
                semantics,
                module.constructors,
                module.families,
            )
        if isinstance(semantics, DeductionWitness):
            return _deduction_witness.witness_handler(
                definition,
                self._single_clause(definition, ResumptionGrade.LINEAR),
                semantics,
                module.constructors,
                module.families,
                module.module,
            )
        if isinstance(semantics, DeductionBooleanOutcomes):
            return deduction_boolean_outcomes_handler(
                definition,
                self._single_clause(definition, ResumptionGrade.LINEAR),
                semantics,
                outcome_terms(semantics.chart, _registry_of(module))
                if semantics.chart.data_types
                else None,
            )
        if isinstance(semantics, DeductionOutcomes):
            return deduction_outcomes_handler(
                definition,
                self._single_clause(definition, ResumptionGrade.LINEAR),
                semantics,
                outcome_terms(semantics, _registry_of(module))
                if semantics.data_types
                else None,
            )
        if isinstance(semantics, DeductionOutcomeGrouping):
            return outcome_grouping_handler(
                definition,
                self._single_clause(definition, ResumptionGrade.LINEAR),
                semantics,
                module=module,
            )
        if isinstance(semantics, DeductionOutcomeLaw):
            return outcome_law_handler(
                definition,
                self._single_clause(definition, ResumptionGrade.LINEAR),
                semantics,
                _registry_of(module),
            )
        if isinstance(semantics, DeductionProofs):
            return deduction_proofs_handler(
                definition,
                self._single_clause(definition, ResumptionGrade.LINEAR),
                semantics,
                outcome_terms(semantics.chart, _registry_of(module))
                if semantics.chart.data_types
                else None,
            )
        assert isinstance(semantics, Settlement)
        policy = options.get("on_failure", FailurePolicy.REFUSE)
        reports = options.get("reports")
        if not isinstance(policy, FailurePolicy) or not (
            reports is None or isinstance(reports, list)
        ):
            raise ValueError(
                f"core handler {definition.name!r} takes a failure policy and a "
                "list for the reports of its unestablished stops"
            )
        return settlement_handler(
            definition,
            self._single_clause(definition, ResumptionGrade.LINEAR),
            semantics=semantics,
            on_failure=policy,
            reports=reports,
        )

    def _single_clause(
        self, definition: HandlerDef, grade: ResumptionGrade
    ) -> OperationId:
        """The one operation a declaration handles at a grade.

        Parameters
        ----------
        definition
            The declaration.
        grade
            The resumption grade its one clause must declare.

        Returns
        -------
        OperationId
            The operation of that clause.

        Raises
        ------
        ValueError
            If the declaration has another number of clauses or another
            grade.
        """
        if len(definition.clauses) != 1 or definition.clauses[0].grade is not grade:
            raise ValueError(
                f"core handler {definition.name!r} must declare one clause of "
                f"grade {grade.value!r}"
            )
        return definition.clauses[0].operation

    def _param(
        self,
        definition: HandlerDef,
        options: Mapping[str, object],
        numbers: NumberDomain,
    ) -> RuntimeHandler:
        """Serve a module's parameter store with the prelude implementation.

        Parameters
        ----------
        definition
            The module's handler declaration over ``Param``.
        options
            The configuration, whose ``values`` map parameter names to
            their values, host numbers or tensors; an absent name reads as
            zero, which is how a learned weight starts.
        numbers
            The invocation's numbers, in which each value is answered; a
            tensor keeps its gradient.

        Returns
        -------
        RuntimeHandler
            The implementation keyed under the module's declaration.

        Raises
        ------
        ValueError
            If the values are not an object.
        """
        values = options.get("values", {})
        if not isinstance(values, Mapping):
            raise ValueError(
                f"core handler {definition.name!r} option 'values' must be an object"
            )
        store = dict(values)

        def lookup(name: str, request: RuntimeRequest) -> object:
            """Read one parameter.

            Parameters
            ----------
            name : str
                The parameter's name.
            request : RuntimeRequest
                The request, unused.

            Returns
            -------
            object
                The stored value, or zero, as the machine holds it.
            """
            return machine_value(
                request.core.result_type, store.get(name, 0.0), numbers
            )

        return self._prelude(
            definition,
            lambda result_validator, answer_type: param_handler(
                lookup, result_validator=result_validator, answer_type=answer_type
            ),
            "Param",
        )

    def _prelude(
        self,
        definition: HandlerDef,
        factory: Callable[..., RuntimeHandler],
        interface: str,
    ) -> RuntimeHandler:
        """Serve a module's foreign handler with a prelude implementation.

        Parameters
        ----------
        definition
            The module's handler declaration, which must handle the
            prelude interface named and declare the prelude handler's
            clauses and grades.
        factory
            The prelude factory building the implementation; called with
            ``result_validator`` when it accepts one.
        interface
            The prelude interface the implementation serves.

        Returns
        -------
        RuntimeHandler
            The prelude implementation re-keyed under the module's
            declaration, so the manifest check passes and the module's
            types and grades govern dispatch.

        Raises
        ------
        ValueError
            If the declaration handles another interface, or its clauses
            or grades differ from the prelude implementation's.
        """
        if definition.effect.name != interface or definition.effect.id != next(
            effect.ref.id for effect in BUILTIN_EFFECTS if effect.ref.name == interface
        ):
            raise ValueError(
                f"core handler {definition.name!r} must handle the prelude "
                f"interface {interface!r} to use this implementation"
            )
        if interface in ("Random", "Param"):
            built = factory(
                result_validator=lambda value: True,
                answer_type=definition.input_type,
            )
        else:
            built = factory()
        if interface == "Weight" and built.definition.effect != definition.effect:
            raise ValueError(
                f"core handler {definition.name!r} handles {definition.effect!r}, "
                "not the weight interface its implementation serves"
            )
        expected = {
            (clause.operation, clause.grade) for clause in built.definition.clauses
        }
        declared = {(clause.operation, clause.grade) for clause in definition.clauses}
        if expected != declared:
            raise ValueError(
                f"core handler {definition.name!r} declares clauses that differ "
                f"from the prelude implementation for {interface!r}"
            )
        return _rekey(built, definition)

    def validator_for(self, type_: TypeExpr) -> RuntimeValidator | None:
        """Supply the primitive validator for a closed runtime type.

        Parameters
        ----------
        type_
            The closed QIEC type an argument or result must inhabit.

        Returns
        -------
        RuntimeValidator | None
            The core validator, or ``None`` for types the core runtime cannot
            check on its own.
        """
        return _core_validator(type_)

    def _passthrough(
        self,
        definition,
        options: Mapping[str, object],
        operation_names: Mapping[OperationId, str],
    ) -> RuntimeHandler:
        """Build a handler that answers each operation with its own argument.

        Parameters
        ----------
        definition
            The authored handler declaration supplying types and clauses.
        options
            The handler's configuration; ``responses`` maps operation names to
            the values used when an operation carries no runtime argument.
        operation_names
            Operation identities mapped to their declared names.

        Returns
        -------
        RuntimeHandler
            A duplicable-context handler over the declaration's clauses.

        Raises
        ------
        ValueError
            If ``responses`` is not an object, or if the core runtime cannot
            validate the handler's input or output type.
        """
        input_validator = _require_core_handler_validator(
            definition.input_type, definition.name, "input"
        )
        output_validator = _require_core_handler_validator(
            definition.output_type, definition.name, "output"
        )
        defaults = options.get("responses", {})
        if not isinstance(defaults, Mapping):
            raise ValueError("passthrough 'responses' must be an object")

        def clause(operation):  # type: ignore[no-untyped-def]
            """Build the runtime clause for one declared operation.

            Parameters
            ----------
            operation
                The handler clause declaration being implemented.

            Returns
            -------
            RuntimeClause
                A clause resuming with the request's argument or configured response.
            """
            operation_name = operation_names.get(
                operation.operation, str(operation.operation)
            )

            def invoke(request, resume, _context):  # type: ignore[no-untyped-def]
                """Answer a request by echoing its argument or the configured response.

                Parameters
                ----------
                request
                    The performed operation and its runtime arguments.
                resume
                    The continuation into the handled computation.
                _context
                    Runtime services, unused by this clause.

                Returns
                -------
                object
                    What the resumed computation produced.

                Raises
                ------
                ValueError
                    If the request carries no argument and no response is configured
                    for the operation.
                """
                if request.arguments:
                    response = request.arguments[0]
                elif operation_name in defaults:
                    response = _tuplify(defaults[operation_name])
                else:
                    raise ValueError(
                        f"passthrough handler needs a response for {operation_name!r}"
                    )
                return _checked_resume(
                    request, resume, response, _context.attachments.numbers
                )

            return RuntimeClause(invoke=invoke, result_validator=lambda _value: True)

        return RuntimeHandler(
            definition=definition,
            clauses={item.operation: clause(item) for item in definition.clauses},
            input_validator=input_validator,
            output_validator=output_validator,
            duplicable_context=True,
        )

    def _scripted(
        self,
        definition,
        options: Mapping[str, object],
        operation_names: Mapping[OperationId, str],
    ) -> RuntimeHandler:
        """Build a handler that answers operations from scripted queues.

        Parameters
        ----------
        definition
            The authored handler declaration supplying types and clauses.
        options
            The handler's configuration; ``responses`` maps operation names to
            a value or list of values consumed in order.
        operation_names
            Operation identities mapped to their declared names.

        Returns
        -------
        RuntimeHandler
            A mutable-context handler whose ``context_factory`` yields a fresh
            copy of the queues for every installation.

        Raises
        ------
        ValueError
            If ``responses`` is missing or not an object, or if the core runtime
            cannot validate the handler's input or output type.
        """
        responses = options.get("responses")
        if not isinstance(responses, Mapping):
            raise ValueError("scripted handler requires a 'responses' object")

        def make() -> RuntimeHandler:
            """Build a handler installation with its own copy of the queues.

            Returns
            -------
            RuntimeHandler
                A handler whose queues no other installation shares.
            """
            queues = {
                str(name): list(value if isinstance(value, list) else [value])
                for name, value in responses.items()
            }

            def clause(operation):  # type: ignore[no-untyped-def]
                """Build the runtime clause for one declared operation.

                Parameters
                ----------
                operation
                    The handler clause declaration being implemented.

                Returns
                -------
                RuntimeClause
                    A clause resuming with the next scripted response.
                """
                operation_name = operation_names.get(
                    operation.operation, str(operation.operation)
                )

                def invoke(_request, resume, _context):  # type: ignore[no-untyped-def]
                    """Answer a request with the next queued response for its operation.

                    Parameters
                    ----------
                    _request
                        The performed operation, used only to validate the response
                        type.
                    resume
                        The continuation into the handled computation.
                    _context
                        Runtime services, unused by this clause.

                    Returns
                    -------
                    object
                        What the resumed computation produced.

                    Raises
                    ------
                    ValueError
                        If the operation's queue is exhausted.
                    """
                    queue = queues.get(operation_name, [])
                    if not queue:
                        raise ValueError(
                            f"scripted responses exhausted for {operation_name!r}"
                        )
                    return _checked_resume(
                        _request,
                        resume,
                        _tuplify(queue.pop(0)),
                        _context.attachments.numbers,
                    )

                return RuntimeClause(
                    invoke=invoke, result_validator=lambda _value: True
                )

            return RuntimeHandler(
                definition=definition,
                clauses={item.operation: clause(item) for item in definition.clauses},
                input_validator=_require_core_handler_validator(
                    definition.input_type, definition.name, "input"
                ),
                output_validator=_require_core_handler_validator(
                    definition.output_type, definition.name, "output"
                ),
                mutable_context=True,
            )

        prototype = make()
        prototype = prototype.with_(context_factory=make)
        return prototype

    def _state(
        self,
        definition,
        options: Mapping[str, object],
        operation_names: Mapping[OperationId, str],
    ) -> RuntimeHandler:
        """Build a handler serving ``get`` and ``put`` over one state cell.

        Parameters
        ----------
        definition
            The authored handler declaration supplying types and clauses.
        options
            The handler's configuration; ``initial`` is the starting state.
        operation_names
            Operation identities mapped to their declared names.

        Returns
        -------
        RuntimeHandler
            A mutable-context handler whose ``context_factory`` yields a fresh
            cell holding ``initial`` for every installation.

        Raises
        ------
        ValueError
            If ``initial`` is absent, or if the core runtime cannot validate the
            handler's input or output type.
        """
        if "initial" not in options:
            raise ValueError("state handler requires an 'initial' value")
        initial = _tuplify(options["initial"])

        def make() -> RuntimeHandler:
            """Build a handler installation with its own state cell.

            Returns
            -------
            RuntimeHandler
                A handler whose state no other installation shares.
            """
            state = [initial]

            def clause(operation):  # type: ignore[no-untyped-def]
                """Build the runtime clause for one declared operation.

                Parameters
                ----------
                operation
                    The handler clause declaration being implemented.

                Returns
                -------
                RuntimeClause
                    A clause reading or replacing the cell, by operation name.
                """
                operation_name = operation_names.get(
                    operation.operation, str(operation.operation)
                )

                def invoke(request, resume, _context):  # type: ignore[no-untyped-def]
                    """Answer ``get`` with the cell's value or ``put`` by replacing it.

                    Parameters
                    ----------
                    request
                        The performed operation and its runtime arguments.
                    resume
                        The continuation into the handled computation.
                    _context
                        Runtime services, unused by this clause.

                    Returns
                    -------
                    object
                        What the resumed computation produced.

                    Raises
                    ------
                    ValueError
                        If ``put`` is given anything other than one argument, or if the
                        operation is neither ``get`` nor ``put``.
                    """
                    numbers = _context.attachments.numbers
                    if operation_name == "get":
                        return _checked_resume(request, resume, state[0], numbers)
                    if operation_name == "put":
                        if len(request.arguments) != 1:
                            raise ValueError("state.put expects one runtime argument")
                        state[0] = request.arguments[0]
                        return _checked_resume(request, resume, None, numbers)
                    raise ValueError(
                        f"state provider does not implement operation {operation_name!r}"
                    )

                return RuntimeClause(
                    invoke=invoke, result_validator=lambda _value: True
                )

            return RuntimeHandler(
                definition=definition,
                clauses={item.operation: clause(item) for item in definition.clauses},
                input_validator=_require_core_handler_validator(
                    definition.input_type, definition.name, "input"
                ),
                output_validator=_require_core_handler_validator(
                    definition.output_type, definition.name, "output"
                ),
                mutable_context=True,
            )

        prototype = make()
        prototype = prototype.with_(context_factory=make)
        return prototype


type RuntimeProviderFactory = Callable[[Mapping[str, object]], RuntimeProvider]
"""Build a runtime provider from the options its configuration entry records."""


_PROVIDER_FACTORIES: dict[str, RuntimeProviderFactory] = {
    "core": lambda options: CoreRuntimeProvider(options=options),
}


def available_runtime_providers() -> tuple[str, ...]:
    """Return built-in and installed ``quivers.qiec_runtime`` entry points.

    Returns
    -------
    tuple[str, ...]
        Every selectable provider name, sorted.
    """

    installed = {
        point.name for point in entry_points().select(group="quivers.qiec_runtime")
    }
    return tuple(sorted({*_PROVIDER_FACTORIES, *installed}))


def _provider_factory(name: str) -> RuntimeProviderFactory:
    """Resolve a provider name to its factory.

    Parameters
    ----------
    name
        A registered name or a ``quivers.qiec_runtime`` entry-point name.

    Returns
    -------
    RuntimeProviderFactory
        The callable building a provider from JSON-compatible options.

    Raises
    ------
    KeyError
        If no factory is registered or installed under ``name``.
    RuntimeError
        If more than one entry point claims ``name``.
    TypeError
        If the entry point loads to something that is not callable.
    """
    local = _PROVIDER_FACTORIES.get(name)
    if local is not None:
        return local
    matches = tuple(entry_points().select(group="quivers.qiec_runtime", name=name))
    if not matches:
        raise KeyError(name)
    if len(matches) != 1:
        raise RuntimeError(f"multiple runtime-provider entry points named {name!r}")
    loaded = matches[0].load()
    if not callable(loaded):
        raise TypeError(f"runtime-provider entry point {name!r} is not callable")
    return cast(RuntimeProviderFactory, loaded)


def register_runtime_provider(name: str, factory: RuntimeProviderFactory) -> None:
    """Register a provider factory for explicit configuration by name.

    Registration makes a provider selectable; it never activates that provider
    for an invocation.  Replacing an existing name is rejected so plugin load
    order cannot silently change execution semantics.

    Parameters
    ----------
    name
        The name a configuration uses to select the provider.
    factory
        The callable building a provider from JSON-compatible options.

    Raises
    ------
    ValueError
        If ``name`` is empty or already registered.
    """

    if not name or name in _PROVIDER_FACTORIES:
        raise ValueError(f"runtime provider {name!r} is already registered or invalid")
    _PROVIDER_FACTORIES[name] = factory


class RuntimeSelection(QiecModel):
    """One named provider and its JSON-compatible construction options.

    The options mapping is an owned snapshot retained by identity.

    Parameters
    ----------
    provider
        The registered or entry-point name of the provider; must be
        non-empty.
    options
        The options passed to the provider's factory; frozen on
        construction.
    """

    provider: str
    options: Mapping[str, HeldValue] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_IDENTITY
    )

    @dx.model_validator()
    def _validate_selection(self) -> None:
        """Reject empty provider names and freeze the options.

        Raises
        ------
        ValueError
            If ``provider`` is empty.
        """
        if not self.provider:
            raise ValueError("runtime provider name cannot be empty")
        self._normalize_field("options", MappingProxyType(dict(self.options)))


class RuntimeConfiguration(QiecModel):
    """Complete, explicit runtime selection for one or more invocations.

    Selections compare by value; already-built providers retain identity.

    Parameters
    ----------
    selections
        Providers to build by name for every invocation; the core provider
        alone by default.
    providers
        Already-built provider objects, appended after the selections when
        used from Python.
    """

    selections: tuple[RuntimeSelection, ...] = dx.field(
        default=(RuntimeSelection(provider="core"),),
        opaque=True,
        extras=OPAQUE_BY_VALUE,
    )
    providers: tuple[RuntimeProvider, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_IDENTITY
    )

    @property
    def label(self) -> str:
        """A ``+``-joined label naming every selected and supplied provider.

        Returns
        -------
        str
            The provider names in order, or ``"detached"`` when there are none.
        """
        names = [selection.provider for selection in self.selections]
        names.extend(provider.name for provider in self.providers)
        return "+".join(names) if names else "detached"

    def instantiate(self) -> tuple[RuntimeProvider, ...]:
        """Build every named provider and append the programmatic ones.

        Returns
        -------
        tuple[RuntimeProvider, ...]
            The providers in selection order, followed by ``providers``.

        Raises
        ------
        ExecutionFailure
            With code ``qiec-run-provider`` if a selection names an unknown
            provider, its factory cannot be loaded, or the factory rejects the
            selection's options.
        """
        providers: list[RuntimeProvider] = []
        for selection in self.selections:
            try:
                factory = _provider_factory(selection.provider)
            except KeyError as error:
                available = ", ".join(available_runtime_providers()) or "(none)"
                raise ExecutionFailure(
                    ExecutionDiagnostic(
                        code="qiec-run-provider",
                        message=f"unknown runtime provider {selection.provider!r}; "
                        f"available providers: {available}",
                    )
                ) from error
            except Exception as error:
                raise ExecutionFailure(
                    ExecutionDiagnostic(
                        code="qiec-run-provider",
                        message=f"could not load runtime provider {selection.provider!r}: {error}",
                    )
                ) from error
            try:
                providers.append(factory(selection.options))
            except Exception as error:
                raise ExecutionFailure(
                    ExecutionDiagnostic(
                        code="qiec-run-provider",
                        message=f"runtime provider {selection.provider!r} rejected its "
                        f"configuration: {error}",
                    )
                ) from error
        providers.extend(self.providers)
        return tuple(providers)

    def to_data(self) -> dict[str, object]:
        """Render the configuration as JSON-compatible data.

        Returns
        -------
        dict[str, object]
            The named selections with their options, and the names of any
            programmatic providers.
        """
        return {
            "providers": [
                {"name": selection.provider, "options": dict(selection.options)}
                for selection in self.selections
            ],
            "programmatic_providers": [provider.name for provider in self.providers],
        }


def runtime_configuration_from_data(data: object) -> RuntimeConfiguration:
    """Decode the non-executable JSON runtime configuration format.

    Parameters
    ----------
    data
        The decoded JSON document; ``providers`` lists names or
        ``{"name": ..., "options": {...}}`` objects and defaults to ``core``.

    Returns
    -------
    RuntimeConfiguration
        The selections in document order, with no programmatic providers.

    Raises
    ------
    ValueError
        If ``data`` is not an object, ``providers`` is not a list, an entry
        is neither a name nor an object with a ``name``, or an entry's
        ``options`` is not an object.
    """

    if not isinstance(data, dict):
        raise ValueError("runtime configuration must be a JSON object")
    raw = data.get("providers", [{"name": "core"}])
    if not isinstance(raw, list):
        raise ValueError("runtime configuration 'providers' must be a list")
    selections: list[RuntimeSelection] = []
    for item in raw:
        if isinstance(item, str):
            if not item:
                raise ValueError("runtime provider name cannot be empty")
            selections.append(RuntimeSelection(provider=item))
            continue
        if not isinstance(item, dict) or not isinstance(item.get("name"), str):
            raise ValueError(
                "each runtime provider must be a name or object with 'name'"
            )
        if not item["name"]:
            raise ValueError("runtime provider name cannot be empty")
        options = item.get("options", {})
        if not isinstance(options, dict):
            raise ValueError("runtime provider 'options' must be an object")
        selections.append(RuntimeSelection(provider=item["name"], options=options))
    return RuntimeConfiguration(selections=tuple(selections))


def load_runtime_configuration(path: str | Path) -> RuntimeConfiguration:
    """Load an explicit runtime selection without importing executable code.

    Parameters
    ----------
    path
        A JSON file in the format :func:`runtime_configuration_from_data`
        accepts.

    Returns
    -------
    RuntimeConfiguration
        The decoded selection.

    Raises
    ------
    ValueError
        If the file cannot be read, is not valid JSON, or does not decode
        as a runtime configuration.
    """

    source = Path(path)
    try:
        data = json.loads(source.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(
            f"could not load runtime configuration {source}: {error}"
        ) from error
    return runtime_configuration_from_data(data)


def parse_static_assignments(
    module: QiecModule,
    computation: str,
    assignments: tuple[str, ...],
) -> tuple[StaticArgument | None, ...]:
    """Resolve ``NAME=TERM`` specializations, some binders left open.

    The terms are read as `parse_static_arguments` reads them; a binder
    no assignment names is left open, for a run to read off its
    arguments.

    Parameters
    ----------
    module
        The module declaring ``computation`` and the names its terms may use.
    computation
        The named computation whose telescope is being instantiated.
    assignments
        ``NAME=TERM`` strings, at most one per telescope binder, in any
        order.

    Returns
    -------
    tuple[StaticArgument | None, ...]
        One entry per telescope binder, in the telescope's order: the
        parsed argument, or ``None`` for a binder no assignment names.

    Raises
    ------
    ExecutionFailure
        With code ``qiec-run-computation`` if the computation is unknown, or
        ``qiec-run-static`` if an assignment is malformed, repeated, names a
        binder the telescope lacks, or does not parse at the binder's sort.
    """

    selected = next(
        (
            candidate
            for candidate in module.computations
            if candidate.name == computation
        ),
        None,
    )
    if selected is None:
        _fail("qiec-run-computation", f"unknown QIEC computation {computation!r}")
    assert selected is not None
    values: dict[str, str] = {}
    for assignment in assignments:
        name, separator, value = assignment.partition("=")
        if not separator or not name or not value:
            _fail(
                "qiec-run-static",
                f"static argument {assignment!r} must have the form NAME=TERM",
                computation,
                selected.origin,
            )
        if name in values:
            _fail(
                "qiec-run-static",
                f"static argument {name!r} was supplied more than once",
                computation,
                selected.origin,
            )
        values[name] = value
    unknown = set(values) - {binder.name for binder in selected.telescope}
    if unknown:
        _fail(
            "qiec-run-static",
            f"invalid static specialization: unknown {', '.join(sorted(unknown))}",
            computation,
            selected.origin,
        )
    try:
        return tuple(
            _parse_static(module, binder, values[binder.name])
            if binder.name in values
            else None
            for binder in selected.telescope
        )
    except (TypeError, ValueError) as error:
        _fail(
            "qiec-run-static",
            f"invalid static specialization for {computation!r}: {error}",
            computation,
            selected.origin,
        )


def parse_static_arguments(
    module: QiecModule,
    computation: str,
    assignments: tuple[str, ...],
) -> tuple[StaticArgument, ...]:
    """Resolve CLI ``NAME=TERM`` specializations in telescope order.

    This intentionally accepts only closed, nominal terms available in the
    module: primitive or declared types, closed index constructors/literals,
    and declared effect applications.  Static variables and inferred holes are
    not runtime configuration values.

    Parameters
    ----------
    module
        The module declaring ``computation`` and the names its terms may use.
    computation
        The named computation whose telescope is being instantiated.
    assignments
        ``NAME=TERM`` strings, one per telescope binder, in any order.

    Returns
    -------
    tuple[StaticArgument, ...]
        The parsed arguments in the telescope's order.

    Raises
    ------
    ExecutionFailure
        With code ``qiec-run-computation`` if the computation is unknown, or
        ``qiec-run-static`` if an assignment is malformed, repeated, names a
        binder the telescope lacks, omits one it has, or does not parse at
        the binder's sort.
    """
    parsed = parse_static_assignments(module, computation, assignments)
    selected = next(
        candidate for candidate in module.computations if candidate.name == computation
    )
    missing = [
        binder.name
        for binder, argument in zip(selected.telescope, parsed, strict=True)
        if argument is None
    ]
    if missing:
        _fail(
            "qiec-run-static",
            f"invalid static specialization: missing {', '.join(sorted(missing))}",
            computation,
            selected.origin,
        )
    return tuple(argument for argument in parsed if argument is not None)


def parse_static_argument(
    module: QiecModule,
    binder: TypeBinder | IndexBinder | EffectBinder,
    text: str,
) -> StaticArgument:
    """Parse one closed static term at a binder's sort.

    The term is read as `parse_static_arguments` reads the term of one
    ``NAME=TERM`` assignment, for a binder of any telescope: a
    computation's, or a family's type constructor's.

    Parameters
    ----------
    module
        The module whose families and effects the term may name.
    binder
        The binder fixing whether a type, index, or effect is expected.
    text
        The term's source.

    Returns
    -------
    StaticArgument
        The parsed type, index term, or effect application.

    Raises
    ------
    ExecutionFailure
        With code ``qiec-run-static`` if the term does not parse at the
        binder's sort.
    """
    try:
        return _parse_static(module, binder, text)
    except (TypeError, ValueError) as error:
        _fail(
            "qiec-run-static",
            f"invalid static argument {text!r} for {binder.name!r}: {error}",
        )


class HoleRun(QiecModel):
    """What continuing an indeterminate run needs.

    Parameters
    ----------
    evaluator
        The evaluator that ran it, which holds the suspension and the
        fillings so far.
    module
        The module run.
    registry
        Its resolved declarations, against which fillings are checked.
    computation
        The computation run.
    substitution
        The static specialization of the run, applied to each filling.
    result_type
        The specialized result type the run's value is validated against.
    providers
        The runtime providers whose validators cover the result.
    recorder
        The trace of the run so far, which a resumption extends.
    introduced
        The goals of holes that earlier fillings contained, each in the
        context of the hole its filling filled.
    """

    evaluator: Evaluator = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    module: QiecModule = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    registry: KernelRegistry = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    computation: NamedComputation = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    substitution: StaticSubstitution = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    result_type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    providers: tuple[RuntimeProvider, ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    recorder: ExecutionTraceRecorder = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    introduced: tuple[HoleGoal, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )


class ExecutionResult(QiecModel):
    """The checked value and trace produced by one named invocation.

    The host result retains identity. Its checked type and trace records
    compare by value.

    Parameters
    ----------
    computation
        The name of the computation run.
    value
        The validated host result.
    result_type
        The computation's result type under its specialization.
    runtime
        The label of the runtime configuration used.
    trace
        Every event the invocation emitted, in order; empty for a run that
        does not record them.
    continuation
        For a run whose value is `Indeterminate` because it needs a typed
        hole, what `resume_run` needs to fill holes and continue it; None
        for a determinate run.
    """

    computation: str
    value: HeldValue = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    result_type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    runtime: str
    trace: tuple[ExecutionTraceEvent, ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    continuation: HoleRun | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_IDENTITY
    )

    @property
    def indeterminate(self) -> bool:
        """Whether the run's value depends on a typed hole with no filling.

        Returns
        -------
        bool
            True when the value is an `Indeterminate`.
        """
        return isinstance(self.value, Indeterminate)

    def to_data(self) -> dict[str, object]:
        """Render the result as JSON-compatible data.

        Returns
        -------
        dict[str, object]
            ``ok`` set to ``True``, the computation name, the JSON-compatible
            value, the rendered result type, the runtime label, and the trace.
        """
        return {
            "ok": True,
            "computation": self.computation,
            "value": _json_value(self.value),
            "result_type": _render_type(self.result_type),
            "runtime": self.runtime,
            "trace": [event.to_data() for event in self.trace],
        }


@dataclass(frozen=True, slots=True)
class _TensorEntry:
    """Static part of one validated, monomorphic tensor run.

    Parameters
    ----------
    body
        The complete region evaluated by the machine.
    bindings
        Region inputs and their positions among the entry's arguments.
    result_type
        The checked type of the returned tensor.
    validate
        The core result validator.
    trace
        Passive events determined entirely by the static call tree.
    selected
        The checked, monomorphic public declaration.
    real
        Index of a real tensor in the original argument list.
    order
        Place the caller's tensors in the order the region expects.
    """

    body: Computation
    bindings: tuple[tuple[Local, int], ...]
    result_type: TypeExpr
    validate: RuntimeValidator
    trace: tuple[ExecutionTraceEvent, ...]
    selected: NamedComputation
    real: int
    order: Callable[[tuple[object, ...]], tuple[torch.Tensor, ...]]


_TENSOR_ENTRIES: weakref.WeakKeyDictionary[QiecModule, dict[str, _TensorEntry]] = (
    weakref.WeakKeyDictionary()
)
_DEFAULT_NUMBERS = NumberDomain()


def _remember_tensor_entry(
    module: QiecModule,
    selected: NamedComputation,
    body: Computation,
    result: ExecutionResult,
    fused: bool,
) -> None:
    """Remember only complete regions with a static argument map.

    Parameters
    ----------
    module
        Validated module, used as a weak cache key.
    selected
        Named computation already run under the bare core provider.
    body
        Region the automatic compiler successfully executed.
    result
        Successful run. Only the type and static trace survive this call.
    fused
        Arithmetic policy of the executed region.
    """
    if (
        selected.telescope
        or selected.type.effects.entries
        or selected.type.effects.tail is not None
        or not isinstance(result.value, torch.Tensor)
        or number_kind(result.result_type) is None
        or any(number_kind(p.type) is None for p in selected.parameters)
    ):
        return
    params = selected.parameters
    positions = tuple(range(len(params)))
    source = selected.body
    # A public monomorphic entry often just forwards to a polymorphic block.
    # Only variables can be forwarded. Computing even one argument here
    # could require a cast, a check or an operation absent from the region.
    if isinstance(source, Call):
        actuals = tuple(a.local for a in source.arguments if isinstance(a, Var))
        if len(actuals) != len(source.arguments) or set(actuals) != set(params):
            return
        positions = tuple(params.index(a) for a in actuals)
        callee = next(c for c in module.computations if c.id == source.callee)
        params, source = _instantiate_computation(callee, source.static_arguments)
    if source != body:
        return
    # The compiler checks all free tensors. Never bypass validation of an
    # unused parameter, or a binder whose type is outside this fragment.
    region = _tensor_compile._region(weakref.ref(module), body, fused)
    if region is None or set(region[0]) != set(params):
        return
    validate = _core_validator(result.result_type)
    if validate is None:
        return
    if any(
        event.event
        not in {
            "run.started",
            "runtime.attached",
            "argument.validated",
            "call.entered",
            "call.returned",
            "run.completed",
        }
        or any(type(v) not in (str, int, bool) for v in event.detail.values())
        for event in result.trace
    ):
        return
    # Use the very locals the cached region expects. Instantiation can build
    # equal locals with different identities and deeply nested types.
    indices = dict(zip(params, positions, strict=True))
    real = next(
        (i for i, p in enumerate(selected.parameters) if number_kind(p.type) == "real"),
        None,
    )
    if real is None:
        return
    ordered = tuple(indices[p] for p in region[0])
    if not ordered:
        return
    first = ordered[0]
    _TENSOR_ENTRIES.setdefault(module, {})[selected.name] = _TensorEntry(
        body,
        tuple((p, indices[p]) for p in region[0]),
        result.result_type,
        validate,
        result.trace,
        selected,
        real,
        itemgetter(*ordered)
        if len(ordered) > 1
        else lambda args: (cast(torch.Tensor, args[first]),),
    )


def run_named(
    module: QiecModule,
    computation: str,
    arguments: tuple[object, ...] = (),
    *,
    static_arguments: tuple[StaticArgument, ...] = (),
    runtime: RuntimeConfiguration | None = None,
    observer: TraceObserver | None = None,
    record_trace: bool = True,
    fuel: int | None = None,
    numbers: NumberDomain | None = None,
    distributions: DistributionBackend | None = None,
) -> ExecutionResult:
    """Validate and execute one named computation from ``module``.

    Each invocation builds its own attachments and configured providers.
    For a complete, statically shaped tensor computation with only the core
    validators, repeated calls can reuse the static trace of a successful
    run. The computation still reads its arguments and builds the result
    anew. A live observer or a step budget always uses the machine.

    Parameters
    ----------
    module
        The module declaring the computation; it is validated before the
        body is evaluated.
    computation
        The name of the computation to run.
    arguments
        Host values for the computation's value parameters, in order.
    static_arguments
        Closed terms instantiating the computation's telescope, in order;
        required whenever the telescope is non-empty.
    runtime
        The providers to attach; defaults to the core provider alone.
    observer
        A callback receiving every trace event as it is emitted.
    record_trace
        Whether the result keeps every event. A run emits events in
        proportion to its machine steps, so a run of unknown length that
        records them has no bound on the memory it holds; one that does not
        holds only its live state. An observer receives the events either
        way, and with neither the machine builds none.
    fuel
        The number of machine steps the run may take, or ``None`` for no
        bound. General recursion may diverge, and a bound is the only way
        a caller can be sure a run ends.
    numbers
        The dtype and device of the run's numbers. Python numbers are
        double precision, so a run of host values defaults to ``float64``
        on the CPU; a run of tensors passes their domain. Every argument
        is converted to it by its parameter's type where it enters, and a
        tensor keeps its gradient.
    distributions
        The backend that samples and scores the run's distributions; the
        installed backend when ``None``.

    Returns
    -------
    ExecutionResult
        The validated result value, its specialized type, the runtime label,
        and the full trace, empty when the run does not record it.

    Raises
    ------
    ExecutionFailure
        With code ``qiec-run-computation`` for an unknown name,
        ``qiec-run-static`` for a bad specialization, ``qiec-run-arity`` for
        a wrong argument count, ``qiec-run-provider`` when a provider cannot
        be built or attached, ``qiec-run-validator`` when no provider covers
        an argument or result type, ``qiec-run-argument`` or
        ``qiec-run-result`` when a value fails validation,
        ``qiec-run-module`` when the module fails validation,
        ``qiec-run-fuel`` when the step budget runs out,
        ``qiec-run-unhandled`` when a request reaches no handler, with the
        unhandled request's error as its cause, and
        ``qiec-run-evaluation`` when evaluation or a runtime clause fails.
    """

    selected = next(
        (
            candidate
            for candidate in module.computations
            if candidate.name == computation
        ),
        None,
    )
    if selected is None:
        available = ", ".join(item.name for item in module.computations) or "(none)"
        _fail(
            "qiec-run-computation",
            f"unknown QIEC computation {computation!r}; available: {available}",
            computation,
        )
    assert selected is not None
    config = runtime or RuntimeConfiguration()
    # A passive, bare-core invocation of a whole static tensor region has no
    # provider state or data-dependent control. Keep the exact arithmetic
    # and guards of the evaluator. Any mismatch returns to the machine for
    # host conversions, validation and diagnostics at the original call site.
    reusable = (
        observer is None
        and fuel is None
        and (
            numbers is None or (type(numbers) is NumberDomain and not numbers.is_exact)
        )
        and distributions is None
        and record_trace
        and not static_arguments
        and type(arguments) is tuple
        and len(arguments) == len(selected.parameters)
        and bool(arguments)
        and type(arguments[0]) in (torch.Tensor, torch.nn.Parameter)
        and type(config) is RuntimeConfiguration
        and not config.providers
        and len(config.selections) == 1
        and type(config.selections[0]) is RuntimeSelection
        and config.selections[0].provider == "core"
        and not config.selections[0].options
        and not evaluating()
    )
    if reusable and (entry := _TENSOR_ENTRIES.get(module, {}).get(computation)):
        inputs = {p: arguments[i] for p, i in entry.bindings}
        tensor = _tensor_compile.try_region(
            module,
            entry.body,
            inputs,
            numbers if numbers is not None else _DEFAULT_NUMBERS,
        )
        if tensor is not None and entry.validate(tensor) is not False:
            return ExecutionResult(
                computation=selected.name,
                value=tensor,
                result_type=entry.result_type,
                runtime="core",
                trace=entry.trace,
            )
    return _run_selected(
        module,
        selected,
        arguments,
        static_arguments=static_arguments,
        config=config,
        observer=observer,
        record_trace=record_trace,
        fuel=fuel,
        numbers=numbers,
        distributions=distributions,
        reusable=reusable,
    )


def _check_expression(module: QiecModule, term: NamedComputation) -> bool:
    """Check a single value expression against a module's declarations.

    A return without nested computations cannot install handlers or
    change the module's call graph. Check the new body in the original
    registry, including the checks on scope, types and tunneling. The
    registry never gains a declaration for the expression. A term that
    needs a new declaration or another type system takes the ordinary
    whole-module path.

    Parameters
    ----------
    module : QiecModule
        The original module.
    term : NamedComputation
        The expression with its free locals as parameters.

    Returns
    -------
    bool
        True if the body checks independently. Otherwise the caller must
        check the extended module, which also reports any diagnostic.
    """
    if (
        type(term) is not NamedComputation
        or not isinstance(term.body, Return)
        or term.telescope
        or term.predicates
        or term.type.effects.entries
        or term.type.effects.tail is not None
        or module.checking
        or _value_functions(term.body)
        or _named_laws(term.body)
        or holes_in(term.body)
        or any(
            old.name == term.name or old.id == term.id for old in module.computations
        )
    ):
        return False
    try:
        registry = _registry_of(module)
        fragment = QiecModule(
            module=module.module,
            source_protocol=module.source_protocol,
            effects=module.effects,
            instances=module.instances,
            computations=(term,),
        )
        layout = registry.layout
        if layout is not None and not is_own_erasure(term, layout.over(registry)):
            return False
        _recheck_bodies(fragment, registry)
    except KernelError, ValueError:
        return False
    return True


def _run_selected(
    module: QiecModule,
    selected: NamedComputation,
    arguments: tuple[object, ...],
    *,
    static_arguments: tuple[StaticArgument, ...] = (),
    config: RuntimeConfiguration,
    observer: TraceObserver | None = None,
    record_trace: bool = False,
    fuel: int | None = None,
    numbers: NumberDomain | None = None,
    distributions: DistributionBackend | None = None,
    reusable: bool = False,
) -> ExecutionResult:
    """Run one declaration or an independently checked expression.

    Parameters
    ----------
    module : QiecModule
        The module whose registry checks the body.
    selected : NamedComputation
        A member of the module or a value accepted by ``_check_expression``.
    arguments : tuple of object
        Host arguments in declaration order.
    static_arguments : tuple of StaticArgument
        The instantiation of the telescope.
    config : RuntimeConfiguration
        The providers to attach.
    observer : TraceObserver or None
        The observer of live trace events.
    record_trace : bool
        Whether to retain the events.
    fuel : int or None
        The machine step budget.
    numbers : NumberDomain or None
        The number domain for this invocation.
    distributions : DistributionBackend or None
        The optional sampling and scoring backend.
    reusable : bool
        Whether the named entry can keep a trace for replay.

    Returns
    -------
    ExecutionResult
        The checked result, with the trace if requested.

    Raises
    ------
    ExecutionFailure
        For a failure to convert, validate or execute, as in ``run_named``.
    """
    recorder = ExecutionTraceRecorder()
    traced = record_trace or observer is not None
    sequence = 0

    def emit(event: str, detail: Mapping[str, object] | None = None) -> None:
        """Record one trace event and forward it to the observer.

        Parameters
        ----------
        event
            The stable event name.
        detail
            JSON-compatible event data; ``None`` records an empty mapping.
        """
        nonlocal sequence
        if not traced:
            return
        trace_event = ExecutionTraceEvent(
            sequence=sequence,
            event=event,
            computation=selected.name,
            detail=detail or {},
        )
        sequence += 1
        if record_trace:
            recorder(trace_event)
        if observer is not None:
            observer(trace_event)

    emit("run.started", {"runtime": config.label})
    substitution = _specialize(selected, static_arguments)
    if static_arguments:
        emit(
            "run.specialized",
            {"arguments": [_render_static(argument) for argument in static_arguments]},
        )
    specialized_parameters, specialized_body = _specialize_computation(
        selected, substitution
    )
    specialized_result = substitute_type(selected.type.result, substitution)
    if len(arguments) != len(selected.parameters):
        _fail(
            "qiec-run-arity",
            f"computation {selected.name!r} expects {len(selected.parameters)} "
            f"value arguments, got {len(arguments)}",
            selected.name,
            selected.origin,
        )

    providers = config.instantiate()
    attachments = (
        RuntimeAttachments(numbers=numbers if numbers is not None else NumberDomain())
        if distributions is None
        else RuntimeAttachments(
            numbers=numbers if numbers is not None else NumberDomain(),
            distributions=distributions,
        )
    )
    try:
        for provider in providers:
            provider.attach(module, attachments)
            emit("runtime.attached", {"provider": provider.name})
    except ExecutionFailure:
        raise
    except Exception as error:
        _fail(
            "qiec-run-provider",
            f"runtime provider failed while attaching: {error}",
            selected.name,
            selected.origin,
        )

    # the arguments are read against the module's declarations before the
    # module is validated (below, where a failure is `qiec-run-module`), so
    # an argument's refusal still comes first
    try:
        declarations = _REGISTRIES.get(module) or declaration_registry(module)
    except Exception:
        declarations = None
    read: list[object] = []
    for position, (parameter, value) in enumerate(
        zip(specialized_parameters, arguments, strict=True)
    ):
        read.append(
            host_argument(
                selected,
                parameter.name,
                parameter.type,
                value,
                declarations,
                attachments.numbers,
                partial(_validator_for, providers=providers),
            )
        )
        emit("argument.validated", {"name": parameter.name, "position": position})
    arguments = tuple(read)

    try:
        registry = _registry_of(module)
    except Exception as error:
        _fail(
            "qiec-run-module",
            f"QIEC module failed validation before execution: {error}",
            selected.name,
            selected.origin,
        )
    environment = dict(zip(specialized_parameters, arguments, strict=True))

    def evaluator_trace(event: str, detail: Mapping[str, object]) -> None:
        """Forward an evaluator trace event into the invocation's trace.

        Parameters
        ----------
        event
            The stable event name the evaluator emitted.
        detail
            The event's data.
        """
        emit(event, detail)

    evaluator = Evaluator(
        attachments,
        trace_hook=evaluator_trace if traced else None,
        module=module,
        fuel=fuel,
        type_validator=lambda type_: _validator_for(type_, providers),
    )
    evaluator._passive_trace = observer is None
    try:
        value = evaluator.evaluate_checked(specialized_body, registry, environment)
    except ExecutionFailure, ContractNotMet, PositionDependentControl:
        raise
    except UnhandledEffectError as error:
        emit("run.failed", {"error": type(error).__name__})
        # the request stays on the failure as its cause, so a caller that
        # ran the computation for another can restate the refusal
        raise ExecutionFailure(
            ExecutionDiagnostic(
                code="qiec-run-unhandled",
                message=_unhandled_message(module, selected, error.request),
                computation=selected.name,
                origin=selected.origin,
            )
        ) from error
    except FuelExhaustedError as error:
        emit("run.failed", {"error": type(error).__name__, "steps": error.steps})
        _fail(
            "qiec-run-fuel",
            f"computation {selected.name!r} did not finish within {error.steps} steps",
            selected.name,
            selected.origin,
        )
    except KernelFailure as error:
        emit("run.failed", {"error": type(error).__name__, "code": error.code})
        _fail(
            error.code,
            f"computation {selected.name!r} failed: {error}",
            selected.name,
            selected.origin,
        )
    except EvaluationError as error:
        emit("run.failed", {"error": type(error).__name__})
        _fail(
            "qiec-run-evaluation",
            f"computation {selected.name!r} failed: {error}",
            selected.name,
            selected.origin,
        )
    except InternalInvariantError as error:
        emit("run.failed", {"error": type(error).__name__})
        raise
    except Exception as error:
        emit("run.failed", {"error": type(error).__name__})
        _fail(
            "qiec-run-evaluation",
            f"runtime clause for computation {selected.name!r} failed: {error}",
            selected.name,
            selected.origin,
        )
    if isinstance(value, Indeterminate):
        emit("run.indeterminate", {"holes": list(value.holes())})
        return ExecutionResult(
            computation=selected.name,
            value=value,
            result_type=specialized_result,
            runtime=config.label,
            trace=tuple(recorder.events),
            continuation=HoleRun(
                evaluator=evaluator,
                module=module,
                registry=registry,
                computation=selected,
                substitution=substitution,
                result_type=specialized_result,
                providers=tuple(providers),
                recorder=recorder,
            ),
        )
    _validate_result(value, specialized_result, tuple(providers), selected)
    emit("run.completed", {"result_type": _render_type(specialized_result)})
    result = ExecutionResult(
        computation=selected.name,
        value=value,
        result_type=specialized_result,
        runtime=config.label,
        trace=tuple(recorder.events),
    )
    if reusable and evaluator._entry_region is not None:
        _remember_tensor_entry(
            module, selected, evaluator._entry_region, result, evaluator.numbers.fused
        )
    return result


def _validate_result(
    value: HeldValue,
    result_type: TypeExpr,
    providers: tuple[RuntimeProvider, ...],
    selected: NamedComputation,
) -> None:
    """Hold a run's determinate value to its specialized result type.

    Parameters
    ----------
    value : HeldValue
        The value the run produced.
    result_type : TypeExpr
        The specialized result type.
    providers : tuple[RuntimeProvider, ...]
        The providers whose validators cover the type.
    selected : NamedComputation
        The computation run, named in a failure.

    Raises
    ------
    ExecutionFailure
        With code ``qiec-run-validator`` when no provider covers the type,
        and ``qiec-run-result`` when the value fails validation.
    """
    validator = _validator_for(result_type, providers)
    if validator is None:
        _fail(
            "qiec-run-validator",
            f"no configured runtime provider can validate result type "
            f"{_render_type(result_type)}",
            selected.name,
            selected.origin,
        )
    try:
        accepted = validator(value)
    except Exception as error:
        _fail(
            "qiec-run-result",
            f"result validator raised: {error}",
            selected.name,
            selected.origin,
        )
    if accepted is False:
        _fail(
            "qiec-run-result",
            f"result does not inhabit {_render_type(result_type)}: {value!r}",
            selected.name,
            selected.origin,
        )


def resume_run(result: ExecutionResult, fills: Mapping[str, Value]) -> ExecutionResult:
    """Fill typed holes of an indeterminate run and continue it.

    Each filling is checked against the goal of every hole of its name
    (its type, in the context of bindings the hole sees), then the run
    continues where it stopped: a run suspended at a step that needed a
    hole replays that step and goes on; a run that finished with holes in
    its value has them replaced. Nothing that ran before the suspension
    runs again, so effects already performed are not repeated.

    Parameters
    ----------
    result : ExecutionResult
        An indeterminate result of `run_named` or of an earlier resumption.
    fills : Mapping[str, Value]
        A filling per hole name. A filling may mention the bindings the
        hole sees, and may itself contain holes.

    Returns
    -------
    ExecutionResult
        The continued run's result, indeterminate again if it needs a hole
        that is still open.

    Raises
    ------
    ExecutionFailure
        With code ``qiec-run-resume`` when ``result`` is not an
        indeterminate run, ``qiec-hole-fill`` when a filling names no hole
        of the module or does not check against a goal, and the codes of
        `run_named` when the continued run fails.
    """
    continuation = result.continuation
    value = result.value
    if continuation is None or not isinstance(value, Indeterminate):
        _fail(
            "qiec-run-resume",
            f"the run of {result.computation!r} is not indeterminate; there is "
            "nothing to resume",
            result.computation,
        )
    selected = continuation.computation
    goals = (*hole_goals(continuation.module), *continuation.introduced)
    introduced = list(continuation.introduced)
    specialized: dict[str, Value] = {}
    for name, filling in fills.items():
        matching = tuple(goal for goal in goals if goal.name == name)
        if not matching:
            _fail(
                "qiec-hole-fill",
                f"module {continuation.module.module!r} has no hole ?{name}",
                selected.name,
                selected.origin,
            )
        for goal in matching:
            try:
                check_filling(goal, filling, continuation.registry)
            except KernelError as error:
                _fail("qiec-hole-fill", str(error), selected.name, goal.origin)
        # A filling may hold holes of its own; each sees what the hole it
        # fills saw, and a later resumption may fill it.
        introduced.extend(
            matching[0].with_(name=inner.name, type=inner.type, origin=inner.origin)
            for inner in holes_in(filling)
        )
        specialized[name] = substitute_value(filling, continuation.substitution)
    continuation = continuation.with_(introduced=tuple(introduced))
    try:
        continued = continuation.evaluator.resume(value, specialized)
    except ExecutionFailure, ContractNotMet, PositionDependentControl:
        raise
    except UnhandledEffectError as error:
        _fail(
            "qiec-run-unhandled",
            _unhandled_message(continuation.module, selected, error.request),
            selected.name,
            selected.origin,
        )
    except FuelExhaustedError as error:
        _fail(
            "qiec-run-fuel",
            f"computation {selected.name!r} did not finish within {error.steps} steps",
            selected.name,
            selected.origin,
        )
    except KernelFailure as error:
        _fail(
            error.code,
            f"computation {selected.name!r} failed: {error}",
            selected.name,
            selected.origin,
        )
    except EvaluationError as error:
        _fail(
            "qiec-run-evaluation",
            f"computation {selected.name!r} failed: {error}",
            selected.name,
            selected.origin,
        )
    if isinstance(continued, Indeterminate):
        return result.with_(
            value=continued,
            trace=tuple(continuation.recorder.events),
            continuation=continuation,
        )
    _validate_result(
        continued, continuation.result_type, continuation.providers, selected
    )
    return ExecutionResult(
        computation=selected.name,
        value=continued,
        result_type=continuation.result_type,
        runtime=result.runtime,
        trace=tuple(continuation.recorder.events),
    )


_REGISTRIES: weakref.WeakKeyDictionary[QiecModule, KernelRegistry] = (
    weakref.WeakKeyDictionary()
)
"""The validated registry of each module a run has been given."""


def trust_validated(module: QiecModule) -> KernelRegistry:
    """Resolve the registry of a module that was validated when it was stored.

    A checked module read back from the project cache was validated
    before it was written, and the store checks its bytes; a run of it
    resolves its declarations without checking every body again.

    Parameters
    ----------
    module : QiecModule
        The module.

    Returns
    -------
    KernelRegistry
        Its registry.
    """
    registry = _REGISTRIES.get(module)
    if registry is None:
        registry = declaration_registry(module)
        _REGISTRIES[module] = registry
    return registry


def _registry_of(module: QiecModule) -> KernelRegistry:
    """A module's validated registry, resolved once per module.

    A module is immutable, so every run of it reads the same registry; a
    run validates and resolves a module it has not seen and reuses the
    registry of one it has, so its cost does not grow with declarations it
    does not use.

    Parameters
    ----------
    module : QiecModule
        The module.

    Returns
    -------
    KernelRegistry
        Its registry.

    Raises
    ------
    KernelError
        If the module fails validation.
    """
    registry = _REGISTRIES.get(module)
    if registry is None:
        registry = validate_module(module)
        _REGISTRIES[module] = registry
    return registry


def _specialize(
    computation: NamedComputation,
    arguments: tuple[StaticArgument, ...],
) -> StaticSubstitution:
    """Build the substitution instantiating a computation's telescope.

    Parameters
    ----------
    computation
        The named computation being specialized.
    arguments
        Closed static terms, one per telescope binder, in order.

    Returns
    -------
    StaticSubstitution
        The binder-to-argument mapping.

    Raises
    ------
    ExecutionFailure
        With code ``qiec-run-static`` if the telescope is non-empty but no
        arguments were supplied, or if the arguments do not instantiate it.
    """
    if computation.telescope and not arguments:
        expected = ", ".join(
            f"{binder.name}:{_binder_sort(binder)}" for binder in computation.telescope
        )
        _fail(
            "qiec-run-static",
            f"computation {computation.name!r} is polymorphic; supply all static "
            f"arguments in telescope order ({expected})",
            computation.name,
            computation.origin,
        )
    try:
        return instantiate_telescope(computation.telescope, arguments)
    except (TypeError, ValueError) as error:
        _fail(
            "qiec-run-static",
            f"invalid static specialization for {computation.name!r}: {error}",
            computation.name,
            computation.origin,
        )


def _parse_static(
    module: QiecModule,
    binder: TypeBinder | IndexBinder | EffectBinder,
    text: str,
) -> StaticArgument:
    """Parse one closed static term at a telescope binder's sort.

    The spellings are the source language's own: a type is ``Int``,
    ``Vec[Int](S(Z))``, ``Pair[Int, Bool]``, or a product ``Int * Bool``;
    an index is ``3``,
    ``S(S(Z))``, or the shape ``[2, 3]``; an effect is ``State[Int]``.

    Parameters
    ----------
    module
        The module whose families and effects the term may name.
    binder
        The binder fixing whether a type, index, or effect is expected.
    text
        The term's source.

    Returns
    -------
    StaticArgument
        The parsed type application, index term, or effect application.

    Raises
    ------
    ValueError
        If the head names nothing the binder's sort admits, the static or
        index argument count does not match the head's telescope, a family
        requiring arguments is given none, a sort without named
        constructors is applied, or an index term cannot be read at the
        binder's sort.
    """
    if isinstance(binder, TypeBinder):
        components = _product_components(text)
        if len(components) > 1:
            return product_type(
                *(_parse_static(module, binder, part) for part in components)
            )
    head, static_parts, index_parts = _static_application(text)
    if isinstance(binder, TypeBinder):
        if index_parts and head == "":
            raise ValueError(f"a shape {text!r} is not a type")
        family = next((item for item in module.families if item.name == head), None)
        if family is not None:
            if len(family.parameters) != len(static_parts):
                raise ValueError(
                    f"family {head!r} expects {len(family.parameters)} static "
                    f"arguments, got {len(static_parts)}"
                )
            if len(family.indices) != len(index_parts):
                raise ValueError(
                    f"family {head!r} expects {len(family.indices)} indices, "
                    f"got {len(index_parts)}"
                )
            return TypeApplication(
                constructor=family.type_constructor,
                arguments=(
                    *(
                        _parse_static(module, expected, part)
                        for expected, part in zip(
                            family.parameters, static_parts, strict=True
                        )
                    ),
                    *(
                        _parse_static(module, expected, part)
                        for expected, part in zip(
                            family.indices, index_parts, strict=True
                        )
                    ),
                ),
            )
        if static_parts or index_parts:
            raise ValueError(f"unknown type constructor {head!r}")
        scalar = SCALAR_TYPES.get(head)
        if scalar is None:
            raise ValueError(f"unknown closed runtime type {head!r}")
        return scalar
    if isinstance(binder, EffectBinder):
        if index_parts:
            raise ValueError(f"an effect application {text!r} takes no indices")
        effect = next((item for item in module.effects if item.ref.name == head), None)
        if effect is None:
            raise ValueError(f"unknown effect interface {head!r}")
        if len(effect.telescope) != len(static_parts):
            raise ValueError(
                f"effect {head!r} expects {len(effect.telescope)} arguments, "
                f"got {len(static_parts)}"
            )
        return effect.apply(
            tuple(
                _parse_static(module, expected, part)
                for expected, part in zip(effect.telescope, static_parts, strict=True)
            )
        )
    if static_parts:
        raise ValueError(f"index term {text!r} cannot take static arguments")
    if head == "":
        if not isinstance(binder.sort, ShapeSort):
            raise ValueError(f"a shape {text!r} is not an index of {binder.sort!r}")
        dimensions = tuple(
            _parse_static(module, IndexBinder(name="_", sort=NatSort()), part)
            for part in index_parts
        )
        return ShapeIndex(dimensions=dimensions)  # type: ignore[arg-type]
    if index_parts:
        if head in _SIZE_OPERATIONS and isinstance(binder.sort, NatSort):
            if len(index_parts) != 2:
                raise ValueError(f"{head} expects two Nat indices")
            return _SIZE_OPERATIONS[head](
                *(_parse_static(module, binder, part) for part in index_parts)
            )
        if not isinstance(binder.sort, UserIndexSort):
            raise ValueError(f"index sort {binder.sort!r} has no named constructors")
        fields = binder.sort.argument_sorts(head, len(index_parts))
        arguments = tuple(
            _parse_static(module, IndexBinder(name="_", sort=field), part)
            for part, field in zip(index_parts, fields, strict=True)
        )
        return IndexConstructor(name=head, arguments=arguments, sort=binder.sort)  # type: ignore[arg-type]
    if isinstance(binder.sort, NatSort) and head.isdigit():
        return IndexLiteral(value=int(head), sort=binder.sort)
    if isinstance(binder.sort, IntSort) and head.removeprefix("-").isdigit():
        return IndexLiteral(value=int(head), sort=binder.sort)
    if isinstance(binder.sort, UserIndexSort):
        # A nullary constructor is the sort's literal, the form the
        # lowering gives it, so a parsed term compares equal to a
        # checked type mentioning the same constructor.
        if binder.sort.constructor_arity(head) != 0:
            raise ValueError(
                f"index constructor {head!r} of {binder.sort.name} takes "
                f"{binder.sort.constructor_arity(head)} arguments"
            )
        return IndexLiteral(value=head, sort=binder.sort)
    raise ValueError(f"cannot parse closed index term {text!r} for {binder.sort!r}")


_SIZE_OPERATIONS: Mapping[str, Callable[..., IndexTerm]] = {
    "nat_add": add_indices,
    "nat_mul": multiply_indices,
}
"""The size operations a closed Nat index term is written with."""


def _product_components(text: str) -> tuple[str, ...]:
    """Split a product type ``A * B * C`` into its components.

    Parameters
    ----------
    text
        A type's source; ``*`` splits it only outside brackets and
        parentheses, and a parenthesized component is unwrapped.

    Returns
    -------
    tuple[str, ...]
        The components, stripped; the text alone when it is no product.
    """
    parts: list[str] = []
    depth = 0
    start = 0
    for index, character in enumerate(text):
        if character in "[(":
            depth += 1
        elif character in "])":
            depth -= 1
        elif character == "*" and depth == 0:
            parts.append(text[start:index].strip())
            start = index + 1
    parts.append(text[start:].strip())
    return tuple(
        part[1:-1].strip() if part.startswith("(") and part.endswith(")") else part
        for part in parts
    )


def _static_application(
    text: str,
) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
    """Split ``HEAD[STATIC, ...](INDEX, ...)`` into its three parts.

    Either argument group may be absent. A bare ``[...]`` with no head is
    a shape literal and is returned as index parts under an empty head.

    Parameters
    ----------
    text
        The term's source; brackets and parentheses nest, and commas split
        only at depth zero.

    Returns
    -------
    tuple[str, tuple[str, ...], tuple[str, ...]]
        The head, the bracketed static arguments, and the parenthesized
        index arguments, each stripped.

    Raises
    ------
    ValueError
        If the text is empty, a group is unbalanced or out of order, the
        head is missing where one is required, or an argument is empty.
    """
    stripped = text.strip()
    if not stripped:
        raise ValueError("static terms cannot be empty")
    head_end = next(
        (index for index, character in enumerate(stripped) if character in "[("),
        len(stripped),
    )
    head = stripped[:head_end].strip()
    rest = stripped[head_end:]
    static_parts: tuple[str, ...] = ()
    index_parts: tuple[str, ...] = ()
    if rest.startswith("["):
        group, rest = _split_group(rest, "[", "]", text)
        static_parts = group
    if rest.startswith("("):
        group, rest = _split_group(rest, "(", ")", text)
        index_parts = group
    if rest.strip():
        raise ValueError(f"malformed static application {text!r}")
    if head == "" and (index_parts or not static_parts):
        raise ValueError(f"malformed static application {text!r}")
    if head == "":
        return "", (), static_parts
    return head, static_parts, index_parts


def _split_group(
    text: str,
    opener: str,
    closer: str,
    subject: str,
) -> tuple[tuple[str, ...], str]:
    """Split one leading bracketed group into its top-level arguments.

    Parameters
    ----------
    text
        Source starting with ``opener``.
    opener
        The group's opening character.
    closer
        The group's closing character.
    subject
        The whole term, named in any diagnostic.

    Returns
    -------
    tuple[tuple[str, ...], str]
        The group's stripped arguments, and the source after the group.

    Raises
    ------
    ValueError
        If the group is unbalanced or an argument is empty.
    """
    depth = 0
    parts: list[str] = []
    start = 1
    for index, character in enumerate(text):
        if character in "[(":
            depth += 1
        elif character in "])":
            depth -= 1
            if depth < 0:
                raise ValueError(f"malformed static application {subject!r}")
            if depth == 0:
                if character != closer:
                    raise ValueError(f"malformed static application {subject!r}")
                parts.append(text[start:index].strip())
                if any(not part for part in parts):
                    raise ValueError(f"malformed static application {subject!r}")
                return tuple(parts), text[index + 1 :]
        elif character == "," and depth == 1:
            parts.append(text[start:index].strip())
            start = index + 1
    raise ValueError(f"malformed static application {subject!r}")


def _binder_sort(binder: TypeBinder | IndexBinder | EffectBinder) -> str:
    """Name a telescope binder's sort for diagnostics.

    Parameters
    ----------
    binder
        The telescope binder.

    Returns
    -------
    str
        ``Type`` or ``Effect`` for kind binders, or the index sort's name.
    """
    if isinstance(binder, TypeBinder):
        return "Type" if getattr(binder.kind, "tag", "") == "type" else "Effect"
    if isinstance(binder, IndexBinder):
        return getattr(binder.sort, "name", getattr(binder.sort, "tag", "index"))
    return "Effect"


@lru_cache(maxsize=256)
def _specialize_computation(
    computation: NamedComputation,
    substitution: StaticSubstitution,
) -> tuple[tuple[Local, ...], Computation]:
    """Apply a named telescope capture-freely to every runtime-relevant term.

    Parameters
    ----------
    computation
        The named computation whose parameters and body are specialized.
    substitution
        The telescope instantiation to apply.

    Returns
    -------
    tuple[tuple[Local, ...], Computation]
        The parameter locals at their specialized types, and the body
        with every static position substituted. A body's references to a
        parameter are rewritten to the same specialized local, so an
        environment keyed by the returned parameters binds them.
    """
    parameters = tuple(
        Local(name=parameter.name, type=substitute_type(parameter.type, substitution))
        for parameter in computation.parameters
    )
    return parameters, substitute_computation(computation.body, substitution)


def _validator_for(
    type_: TypeExpr,
    providers: tuple[RuntimeProvider, ...],
) -> RuntimeValidator | None:
    """Find the validator for a type, preferring later providers.

    Parameters
    ----------
    type_
        The closed QIEC type to validate.
    providers
        The attached providers in configuration order.

    Returns
    -------
    RuntimeValidator | None
        The first validator found scanning from the last provider, or
        ``None`` when no provider covers the type.
    """
    for provider in reversed(providers):
        validator = provider.validator_for(type_)
        if validator is not None:
            return validator
    return None


def _require_core_handler_validator(
    type_: TypeExpr,
    handler: str,
    role: str,
) -> RuntimeValidator:
    """Fetch the core validator for a handler's input or output type.

    Parameters
    ----------
    type_
        The handler's input or output type.
    handler
        The handler's name, for the diagnostic.
    role
        ``"input"`` or ``"output"``, for the diagnostic.

    Returns
    -------
    RuntimeValidator
        The core validator for ``type_``.

    Raises
    ------
    ValueError
        If the core runtime cannot validate ``type_``.
    """
    validator = _core_validator(type_)
    if validator is None:
        raise ValueError(
            f"core runtime cannot validate {role} of open handler {handler!r}; "
            "use a typed provider plugin"
        )
    return validator


def _checked_resume(
    request: RuntimeRequest,
    resume: Resumption,
    value: object,
    numbers: NumberDomain,
) -> object:
    """Resume with a configured response after checking its type.

    Parameters
    ----------
    request
        The performed operation, whose declared result type the response
        must inhabit.
    resume
        The continuation into the handled computation.
    value
        The host value to resume with, converted to the machine's numbers
        by that type.
    numbers
        The invocation's numbers.

    Returns
    -------
    object
        What the resumed computation produced.

    Raises
    ------
    RuntimeTypeMismatch
        If the core runtime cannot validate the operation's result type, the
        validator raises, or the value does not inhabit the type.
    """
    value = machine_value(request.core.result_type, value, numbers)
    validator = _core_validator(request.core.result_type)
    if validator is None:
        raise RuntimeTypeMismatch(
            "core runtime cannot validate operation result type "
            f"{_render_type(request.core.result_type)}; use a typed provider plugin"
        )
    try:
        accepted = validator(value)
    except Exception as error:
        raise RuntimeTypeMismatch(
            f"operation result validator raised for {request.operation}: {error}"
        ) from error
    if accepted is False:
        raise RuntimeTypeMismatch(
            f"configured response for operation {request.operation} does not inhabit "
            f"{_render_type(request.core.result_type)}: {value!r}"
        )
    return resume(value)


def _tuplify(value: object) -> object:
    """Turn JSON lists into tuples recursively, leaving other values alone.

    Parameters
    ----------
    value
        A decoded JSON value.

    Returns
    -------
    object
        The value with every list, at any depth, replaced by a tuple.
    """
    if isinstance(value, list):
        return tuple(_tuplify(item) for item in value)
    if isinstance(value, dict):
        return {key: _tuplify(item) for key, item in value.items()}
    return value


def _core_validator(type_: TypeExpr) -> RuntimeValidator | None:
    """Build the core runtime's validator for a closed type.

    Parameters
    ----------
    type_
        The closed QIEC type to validate.

    Returns
    -------
    RuntimeValidator | None
        A predicate for primitives, products of validatable components,
        declared constructors, equality evidence, and functions; ``None``
        for type variables and products with an unvalidatable component.
    """
    if type_ == UNIT:
        return lambda value: value is None
    split = tensor_shape(type_)
    extent = fin_extent(type_ if split is None else split[0])
    if extent is not None:
        return _position_validator(extent, () if split is None else split[1])
    kind = number_kind(type_)
    if kind is not None and split is None:
        return _number_validator(kind, ())
    if type_ == STRING:
        return lambda value: isinstance(value, str)
    if isinstance(type_, TypeApplication):
        if type_.constructor == SAMPLEABLE_CONSTRUCTOR:
            return lambda value: (
                value.element == type_.arguments[0]
                if isinstance(
                    value, FiniteSampleable | RelationPathLaw | CappedRelationPathLaw
                )
                else callable(getattr(value, "log_prob", None))
                and (
                    callable(getattr(value, "sample", None))
                    or callable(getattr(value, "rsample", None))
                )
            )
        if type_.constructor == SITE_CONSTRUCTOR:
            return lambda value: isinstance(value, str) and bool(value)
        shape = tensor_shape(type_)
        if shape is not None:
            if kind is not None:
                return _number_validator(kind, shape[1])
            element_validator = _core_validator(shape[0])
            if element_validator is None:
                return None
            return _tensor_validator(element_validator, shape[1])
        if type_.constructor.name.startswith("Product"):
            type_nodes = (
                TypeVariable,
                TypeApplication,
                FunctionType,
                EqualityType,
                RecordType,
                VariantType,
            )
            if not all(isinstance(item, type_nodes) for item in type_.arguments):
                return None
            validators = tuple(
                _core_validator(cast(TypeExpr, item)) for item in type_.arguments
            )
            if any(validator is None for validator in validators):
                return None

            def product(value: object) -> bool:
                """Check a tuple component-wise against the product's validators.

                Parameters
                ----------
                value
                    The host value to check.

                Returns
                -------
                bool
                    Whether ``value`` is a tuple of the right length whose every
                    component passes its validator.
                """
                return (
                    isinstance(value, tuple)
                    and len(value) == len(validators)
                    and all(
                        validator is not None and validator(item) is not False
                        for validator, item in zip(validators, value, strict=True)
                    )
                )

            return product

        summands = sum_summands(type_)
        if summands is not None:
            summand_validators = tuple(
                _core_validator(cast(TypeExpr, summand)) for summand in summands
            )

            def injection(value: object) -> bool:
                """Check an element of a sum's summand and its element.

                Parameters
                ----------
                value
                    The host value to check.

                Returns
                -------
                bool
                    Whether ``value`` is an injection at a position of the
                    sum whose element passes that summand's validator.
                """
                if not isinstance(value, RuntimeInjection):
                    return False
                if not 0 <= value.position < len(summand_validators):
                    return False
                validator = summand_validators[value.position]
                return validator is None or validator(value.payload) is not False

            return injection

        def constructor(value: object) -> bool:
            """Check that a value is a runtime constructor of this type.

            Parameters
            ----------
            value
                The host value to check.

            Returns
            -------
            bool
                Whether ``value`` is a :class:`RuntimeConstructor` whose result type
                is exactly ``type_``.
            """
            return isinstance(value, RuntimeConstructor) and value.result_type == type_

        return constructor
    if isinstance(type_, EqualityType):
        return lambda value: isinstance(value, Reflexivity | BranchGiven)
    if isinstance(type_, FunctionType):
        return lambda value: isinstance(value, RuntimeClosure) or callable(value)
    if isinstance(type_, RecordType | VariantType):
        if not type_.row.closed:
            return None
        field_validators = {
            field.label: _core_validator(field.type) for field in type_.row.fields
        }
        if isinstance(type_, RecordType):

            def record(value: object) -> bool:
                """Check a record's labels and each field's value.

                Parameters
                ----------
                value
                    The host value to check.

                Returns
                -------
                bool
                    Whether ``value`` is a record with exactly the row's
                    labels whose every field passes its validator.
                """
                return (
                    isinstance(value, RuntimeRecord)
                    and value.labels == tuple(field_validators)
                    and all(
                        validator is None or validator(item) is not False
                        for validator, item in zip(
                            field_validators.values(), value.values, strict=True
                        )
                    )
                )

            return record

        def variant(value: object) -> bool:
            """Check a variant's alternative and its payload.

            Parameters
            ----------
            value
                The host value to check.

            Returns
            -------
            bool
                Whether ``value`` is a variant whose label is in the row
                and whose payload passes that alternative's validator.
            """
            if not isinstance(value, RuntimeVariant):
                return False
            if value.label not in field_validators:
                return False
            validator = field_validators[value.label]
            return validator is None or validator(value.payload) is not False

        return variant
    if isinstance(type_, TypeVariable):
        return None
    return None


def _position_validator(
    extent: IndexTerm, dimensions: tuple[IndexTerm, ...]
) -> RuntimeValidator:
    """Build the validator for an element of ``Fin e``, or a tensor of them.

    Parameters
    ----------
    extent : IndexTerm
        The extent ``e``; a run's types are closed, so it is a number.
    dimensions : tuple[IndexTerm, ...]
        The tensor's dimensions; empty for one element.

    Returns
    -------
    RuntimeValidator
        A predicate accepting an ``int64`` tensor of the dimensions whose
        every entry is a position below ``e``.
    """
    integers = _number_validator("integer", dimensions)

    def validate(value: object) -> bool:
        """Check a machine value against the positions of ``Fin e``.

        Parameters
        ----------
        value
            The value.

        Returns
        -------
        bool
            Whether it is such a tensor of positions.
        """
        if not integers(value):
            return False
        assert isinstance(value, torch.Tensor)
        if not isinstance(extent, IndexLiteral) or not isinstance(extent.value, int):
            return False
        return everywhere((value >= 0) & (value < extent.value))

    return validate


def _number_validator(
    kind: NumberKind, dimensions: tuple[IndexTerm, ...]
) -> RuntimeValidator:
    """Build the validator for a number or a tensor of numbers.

    Parameters
    ----------
    kind : NumberKind
        The kind of number.
    dimensions : tuple[IndexTerm, ...]
        The static shape; a literal dimension fixes an extent, any other
        index term leaves it open.

    Returns
    -------
    RuntimeValidator
        A predicate accepting a tensor of the dimensions' rank whose
        extents match the literal dimensions and whose dtype holds the
        kind: floating for reals, complex for complex numbers, ``int64``
        for integers, ``bool`` for truth values.
    """

    literal_shape = tuple(
        index.value
        for index in dimensions
        if isinstance(index, IndexLiteral) and type(index.value) is int
    )

    def validate(value: object) -> bool:
        """Check a machine value against the kind and the shape.

        Parameters
        ----------
        value
            The value.

        Returns
        -------
        bool
            Whether it is such a tensor.
        """
        if not isinstance(value, torch.Tensor) or value.dim() != len(dimensions):
            return False
        if kind == "real":
            dtype_fits = value.is_floating_point()
        elif kind == "complex":
            dtype_fits = value.is_complex()
        elif kind == "integer":
            dtype_fits = value.dtype == torch.int64
        else:
            dtype_fits = value.dtype == torch.bool
        if not dtype_fits:
            return False
        if len(literal_shape) == len(dimensions) and type(value) is torch.Tensor:
            return value.shape == literal_shape
        return all(
            not isinstance(dimension, IndexLiteral)
            or not isinstance(dimension.value, int)
            or int(extent) == dimension.value
            for dimension, extent in zip(dimensions, value.shape, strict=True)
        )

    return validate


def _kernel_validator(type_: TypeExpr) -> RuntimeValidator:
    """The validator of a kernel value a collecting handler may leave open.

    Parameters
    ----------
    type_ : TypeExpr
        The declared type: a kernel scalar type, a tensor of one, a unit
        answer, or a type variable a telescope binds.

    Returns
    -------
    RuntimeValidator
        The core validator when the type is closed; otherwise a check that
        the value is a tensor of numbers, since the shape and kind are
        fixed only at instantiation.
    """
    validator = _core_validator(type_)
    if validator is not None:
        return validator
    return lambda value: isinstance(value, torch.Tensor)


def _tensor_validator(
    element: RuntimeValidator,
    dimensions: tuple[IndexTerm, ...],
) -> RuntimeValidator:
    """Build the validator for a tensor of a given shape.

    Parameters
    ----------
    element : RuntimeValidator
        The validator for one element.
    dimensions : tuple[IndexTerm, ...]
        The static shape; a literal dimension fixes a length, any other
        index term leaves it open.

    Returns
    -------
    RuntimeValidator
        A predicate accepting nested tuples of the shape's rank whose
        lengths match the literal dimensions and whose elements pass.
    """

    def validate(value: object, depth: int = 0) -> bool:
        """Check one level of nesting against the shape.

        Parameters
        ----------
        value
            The value at this level.
        depth
            How many dimensions have been descended.

        Returns
        -------
        bool
            Whether the value fits the remaining dimensions.
        """
        if depth == len(dimensions):
            return element(value) is not False
        if not isinstance(value, tuple):
            return False
        dimension = dimensions[depth]
        if isinstance(dimension, IndexLiteral) and isinstance(dimension.value, int):
            if len(value) != dimension.value:
                return False
        return all(validate(item, depth + 1) for item in value)

    return validate


def _unhandled_message(
    module: QiecModule, selected: NamedComputation, request: EffectRequest
) -> str:
    """Explain a request that no handler of a run serves.

    A computation run on its own has no caller to handle the instances its
    row leaves open, so a request on one of them reaches no handler.

    Parameters
    ----------
    module : QiecModule
        The module the run evaluates.
    selected : NamedComputation
        The computation the run invokes.
    request : EffectRequest
        The request that reached no handler.

    Returns
    -------
    str
        The request by its interface, operation, and instance, with the
        computation's row and the two ways to serve it when the instance
        is one the row leaves to the caller.
    """
    names = instance_names(module)
    operations = {
        operation.id: f"{effect.ref.name}.{operation.name}"
        for effect in (*BUILTIN_EFFECTS, *module.effects)
        for operation in effect.operations
    }
    operation = operations.get(request.operation, str(request.operation))
    # an instance with no name in source is named by its interface
    instance = names.get(request.instance, operation.rpartition(".")[0])
    stated = f"computation {selected.name!r} requests {operation} on the instance "
    open_entry = next(
        (
            entry
            for entry in selected.type.effects.entries
            if entry.instance == request.instance
        ),
        None,
    )
    if open_entry is None:
        return f"{stated}{instance!r}, which no handler in the run serves"
    handled = (
        f"Call it from a computation that handles the instance "
        f"(`handle {instance} with HANDLER in ...`)"
    )
    if open_entry.effect == RANDOM:
        # an entry's run serves the draws its computation leaves open
        handled += (
            ", or run it as an entry (`qvr run --seed N`, `Program.run`, or a "
            "call in a test, which draws from the test's `seed`)"
        )
    return (
        f"{stated}{instance!r} of its row "
        f"{render_row(selected.type.effects, names)}, which it leaves to its "
        f"caller, and a run of it alone has no handler there. {handled}"
    )


type HostEntry = Literal["computation", "program"]


def untensored_argument(
    computation: NamedComputation,
    name: str,
    type_: TypeExpr,
    registry: KernelRegistry,
    entry: HostEntry = "computation",
) -> ExecutionDiagnostic | None:
    """The refusal to compile an entry a parameter of which holds a sum's element.

    A compiled computation holds its arguments as tensors, and an element
    of a sum has no tensor form, so the entry is refused where it is
    declared.

    Parameters
    ----------
    computation : NamedComputation
        The entry's computation, whose origin locates the refusal.
    name : str
        The parameter's name.
    type_ : TypeExpr
        The parameter's checked type.
    registry : KernelRegistry
        The module's declarations.
    entry : HostEntry
        What the entry is, as the refusal names it: ``"computation"`` or
        ``"program"``.

    Returns
    -------
    ExecutionDiagnostic or None
        A ``qiec-run-argument`` diagnostic naming the parameter, its type
        and the sum it holds, at the entry's origin; None when the
        parameter's values reach no sum.
    """
    found = host_sum(registry, type_)
    if found is None:
        return None
    held = render_static(type_)
    within = (
        ""
        if found == type_
        else f", which holds elements of the sum {render_static(found)}"
    )
    return ExecutionDiagnostic(
        code="qiec-run-argument",
        message=(
            f"parameter {name!r} of {entry} {computation.name!r} is "
            f"at {held}{within}: a compiled {entry} holds its arguments as "
            "tensors, and an element of a sum has no tensor form; run the "
            f"{entry} on the reference machine"
        ),
        computation=computation.name,
        origin=computation.origin,
    )


def refuse_host_argument(
    computation: NamedComputation,
    name: str,
    detail: str,
    entry: HostEntry = "program",
) -> NoReturn:
    """Refuse a host value for a parameter of an entry, located at the entry.

    Parameters
    ----------
    computation : NamedComputation
        The entry's computation, which names and locates the refusal.
    name : str
        The parameter's name.
    detail : str
        What the value is and why it is refused, following the parameter.
    entry : HostEntry
        What the entry is, as the refusal names it.

    Raises
    ------
    ExecutionFailure
        With code ``qiec-run-argument`` at the entry's origin.
    """
    _fail(
        "qiec-run-argument",
        f"{_host_parameter(computation, name, entry)} {detail}",
        computation.name,
        computation.origin,
    )


def _host_parameter(computation: NamedComputation, name: str, entry: HostEntry) -> str:
    """Name a parameter of an entry in a refusal of its host value.

    Parameters
    ----------
    computation : NamedComputation
        The entry's computation.
    name : str
        The parameter's name.
    entry : HostEntry
        What the entry is. A computation takes its arguments in order, so
        one is named by its position; a program takes its data by name.

    Returns
    -------
    str
        ``argument <position> (<name>)`` for a computation, ``parameter
        '<name>' of program '<program>'`` for a program.

    Raises
    ------
    ValueError
        If a computation has no parameter of that name.
    """
    if entry == "program":
        return f"parameter {name!r} of program {computation.name!r}"
    position = [parameter.name for parameter in computation.parameters].index(name)
    return f"argument {position} ({name})"


def _refuse_host_value(
    computation: NamedComputation,
    name: str,
    type_: TypeExpr,
    error: HostValueError,
    entry: HostEntry,
) -> NoReturn:
    """Refuse a host value that does not read at a parameter's type.

    Parameters
    ----------
    computation : NamedComputation
        The entry's computation.
    name : str
        The parameter's name.
    type_ : TypeExpr
        The type it was read at.
    error : HostValueError
        What did not read, and where in the value.
    entry : HostEntry
        What the entry is, as the refusal names it.

    Raises
    ------
    ExecutionFailure
        With code ``qiec-run-argument`` at the entry's origin.
    """
    raise host_value_failure(computation, name, type_, error, entry)


def host_value_failure(
    computation: NamedComputation,
    name: str,
    type_: TypeExpr,
    error: HostValueError,
    entry: HostEntry,
) -> ExecutionFailure:
    """The located failure of a host value that does not read at its type.

    Parameters
    ----------
    computation : NamedComputation
        The entry's computation.
    name : str
        The parameter's name.
    type_ : TypeExpr
        The type it was read at.
    error : HostValueError
        What did not read, and where in the value.
    entry : HostEntry
        What the entry is, as the refusal names it.

    Returns
    -------
    ExecutionFailure
        The failure, with code ``qiec-run-argument`` at the entry's origin.
    """
    return ExecutionFailure(
        ExecutionDiagnostic(
            code="qiec-run-argument",
            message=(
                f"{_host_parameter(computation, name, entry)} does not inhabit "
                f"{_render_type(type_)}: {error.path} does not read as "
                f"{error.expected}: {error.detail}"
            ),
            computation=computation.name,
            origin=computation.origin,
        )
    )


def host_entries(
    computation: NamedComputation, name: str, value: object
) -> tuple[object, ...]:
    """Read the entries of a host array whose length fixes an extent.

    An entry over ``String[Fin n]`` for a static ``n`` takes ``n`` from the
    array it is run on, so the array is read before the type is closed.
    `host_argument` then reads the entries at the closed type.

    Parameters
    ----------
    computation : NamedComputation
        The entry's computation, which names and locates a refusal.
    name : str
        The parameter's name.
    value : object
        The host value.

    Returns
    -------
    tuple[object, ...]
        The entries, as given.

    Raises
    ------
    ExecutionFailure
        With code ``qiec-run-argument`` at the entry's origin, when the
        value is not an array.
    """
    type_ = next(item.type for item in computation.parameters if item.name == name)
    try:
        return host_array(value, f"${name}", _render_type(type_))
    except HostValueError as error:
        _refuse_host_value(computation, name, type_, error, "computation")


def host_argument(
    computation: NamedComputation,
    name: str,
    type_: TypeExpr,
    value: object,
    registry: KernelRegistry | None,
    numbers: NumberDomain,
    validator_for: Callable[[TypeExpr], RuntimeValidator | None] = _core_validator,
    entry: HostEntry = "computation",
) -> object:
    """Read a host value for a parameter of an entry at its checked type.

    This is the host boundary of every entry: a run of a computation, a
    compiled program's data, and the data of a program that runs its
    checked computation are all read here. The value is read from its
    JSON form at the type (`typed_host_value`), converted to the run's
    numbers, and held against the type's validator, so a value already
    in machine form (a tensor, a constructor, a record) is held to the
    type as a JSON value is: a tensor given for a family, or a
    constructor of another family, does not inhabit it.

    Parameters
    ----------
    computation : NamedComputation
        The entry's computation, which names and locates a refusal.
    name : str
        The parameter's name.
    type_ : TypeExpr
        The type the value is read at: the parameter's checked type, its
        static extents instantiated.
    value : object
        The host value.
    registry : KernelRegistry or None
        The module's declarations, which give each family's constructors;
        None when they failed to build, in which case the value is held
        against the validator in the form given.
    numbers : NumberDomain
        The run's numbers.
    validator_for : Callable[[TypeExpr], RuntimeValidator | None]
        The validator of a closed type, by default the core runtime's.
    entry : HostEntry
        What the entry is, as a refusal names it.

    Returns
    -------
    object
        The value as the machine holds it.

    Raises
    ------
    ExecutionFailure
        With code ``qiec-run-argument`` at the entry's origin, naming the
        parameter and the type, when the value does not read at the type
        or the validator refuses it; with code ``qiec-run-validator`` when
        no validator covers the type.
    """
    rendered = _render_type(type_)
    phrase = _host_parameter(computation, name, entry)

    read = value
    if registry is not None:
        try:
            read = typed_host_value(registry, type_, value, f"${name}", numbers)
        except HostValueError as error:
            _refuse_host_value(computation, name, type_, error, entry)
    held = machine_value(type_, read, numbers)
    validator = validator_for(type_)
    if validator is None:
        _fail(
            "qiec-run-validator",
            f"no configured runtime provider can validate {phrase} at type {rendered}",
            computation.name,
            computation.origin,
        )
    try:
        accepted = validator(held)
    except Exception as error:
        _fail(
            "qiec-run-argument",
            f"validator raised for {phrase}: {error}",
            computation.name,
            computation.origin,
        )
    if accepted is False:
        _fail(
            "qiec-run-argument",
            f"{phrase} does not inhabit {rendered}: {held!r}",
            computation.name,
            computation.origin,
        )
    return held


def _fail(
    code: str,
    message: str,
    computation: str | None = None,
    origin: SourceOrigin | None = None,
) -> NoReturn:
    """Raise an :class:`ExecutionFailure` carrying a stable diagnostic.

    Parameters
    ----------
    code
        The stable diagnostic code.
    message
        The human-readable explanation.
    computation
        The named computation involved, if any.
    origin
        The source location involved, if any.

    Raises
    ------
    ExecutionFailure
        Always.
    """
    raise ExecutionFailure(
        ExecutionDiagnostic(
            code=code, message=message, computation=computation, origin=origin
        )
    )


def _render_type(type_: TypeExpr) -> str:
    """Render a type for diagnostics and result data.

    Parameters
    ----------
    type_
        The type to render.

    Returns
    -------
    str
        Source-like text: variable names, ``Head[args]`` applications,
        ``A -> B`` functions, ``Eq[l, r]`` equalities, and records and
        variants by their rows.
    """
    if isinstance(type_, TypeVariable):
        return type_.name
    if isinstance(type_, TypeApplication):
        if not type_.arguments:
            return type_.constructor.name
        if tensor_shape(type_) is not None:
            return render_static(type_)
        arguments = ", ".join(_render_static(item) for item in type_.arguments)
        return f"{type_.constructor.name}[{arguments}]"
    if isinstance(type_, FunctionType):
        return f"{_render_type(type_.parameter)} -> {_render_type(type_.result)}"
    if isinstance(type_, EqualityType):
        return f"Eq[{_render_static(type_.left)}, {_render_static(type_.right)}]"
    return render_static(type_)


def _render_static(argument: StaticArgument) -> str:
    """Render a static argument for diagnostics and trace data.

    Parameters
    ----------
    argument
        The type, index term, effect application, or shape to render.

    Returns
    -------
    str
        Source-like text for the argument.
    """
    if isinstance(
        argument, TypeVariable | TypeApplication | FunctionType | EqualityType
    ):
        return _render_type(argument)
    if isinstance(argument, IndexSum | IndexProduct):
        return render_static(argument)
    if isinstance(argument, IndexConstructor):
        if not argument.arguments:
            return argument.name
        return f"{argument.name}({', '.join(_render_static(item) for item in argument.arguments)})"
    if isinstance(argument, IndexLiteral):
        return str(argument.value)
    name = getattr(argument, "name", None)
    arguments = getattr(argument, "arguments", ())
    if isinstance(name, str):
        if arguments:
            return f"{name}[{', '.join(_render_static(item) for item in arguments)}]"
        return name
    dimensions = getattr(argument, "dimensions", None)
    if dimensions is not None:
        return f"Shape[{', '.join(_render_static(item) for item in dimensions)}]"
    return repr(argument)


def _json_value(value: object) -> object:
    """Convert a host value into JSON-compatible data.

    Parameters
    ----------
    value
        Any host value an invocation produced or traced.

    Returns
    -------
    object
        JSON scalars unchanged; an exact rational as its ``p/q`` text, so it
        is never rounded; a complex number as the object ``{"re", "im"}``
        of its parts, the form a complex argument is read from; bytes as a hex object; tuples and lists as
        lists; mappings and runtime records as objects with string keys;
        runtime variants as objects with one key, the label, holding the
        payload; runtime constructors as objects naming their constructor, static
        arguments, fields, and result type; and anything else as its Python
        type name and ``repr``.
    """
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, Fraction):
        return str(value)
    if isinstance(value, complex):
        return {"re": value.real, "im": value.imag}
    if isinstance(value, torch.Tensor):
        return _json_value(host_value(value))
    if isinstance(value, bytes):
        return {"bytes": value.hex()}
    if isinstance(value, tuple):
        return [_json_value(item) for item in value]
    if isinstance(value, list):
        return [_json_value(item) for item in value]
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, RuntimeRecord):
        return {
            label: _json_value(item)
            for label, item in zip(value.labels, value.values, strict=True)
        }
    if isinstance(value, RuntimeVariant):
        return {value.label: _json_value(value.payload)}
    if isinstance(value, RuntimeInjection):
        return {f"inj[{value.position}]": _json_value(value.payload)}
    if isinstance(value, Indeterminate):
        return {
            "indeterminate": {
                "holes": [f"?{name}" for name in value.holes()],
                "needed": (
                    None if value.needed is None else f"?{value.needed.hole.name}"
                ),
                "value": None if value.value is None else _json_value(value.value),
            }
        }
    if isinstance(value, HoleClosure):
        return {
            "hole": f"?{value.hole.name}",
            "type": _render_type(value.hole.type),
        }
    if isinstance(value, RuntimeConstructor):
        return {
            "constructor": str(value.constructor),
            "static_arguments": [
                _render_static(cast(StaticArgument, argument))
                for argument in value.static_arguments
            ],
            "fields": [_json_value(field) for field in value.fields],
            "result_type": _render_type(value.result_type),
        }
    return {"python_type": type(value).__name__, "repr": repr(value)}


__all__ = [
    "CoreRuntimeProvider",
    "ExecutionDiagnostic",
    "ExecutionFailure",
    "ProgramAborted",
    "ExecutionResult",
    "HoleRun",
    "ExecutionTraceEvent",
    "ExecutionTraceRecorder",
    "RuntimeConfiguration",
    "RuntimeProvider",
    "RuntimeProviderFactory",
    "RuntimeSelection",
    "TraceObserver",
    "available_runtime_providers",
    "load_runtime_configuration",
    "parse_static_argument",
    "parse_static_arguments",
    "parse_static_assignments",
    "register_runtime_provider",
    "resume_run",
    "run_named",
    "runtime_configuration_from_data",
]
