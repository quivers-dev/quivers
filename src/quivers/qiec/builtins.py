"""Canonical QIEC prelude effects and their small reference handlers.

The declarations in this module are stable structural data.  The factory
functions produce process-local :class:`~quivers.qiec.evaluator.RuntimeHandler`
attachments; samplers, distributions, semirings, and observation tables
consequently never become serializable QIEC fields.
"""

from __future__ import annotations

from functools import lru_cache

from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from enum import Enum
from math import isfinite
import operator
from typing import Protocol, cast, runtime_checkable

import didactic.api as dx
import torch

from quivers._values import HeldValue, OPAQUE_BY_IDENTITY, OPAQUE_BY_VALUE
from quivers.qiec._models import QiecModel
from quivers.qiec.canonical import (
    RANDOM,
    RANDOM_SAMPLE,
    SCORE,
    SCORE_ADD,
    STATE_EFFECT_REF,
    STATE_GET,
    STATE_PUT,
    ABORT,
    ABORT_ABORT,
    CHOOSE,
    CHOOSE_CHOOSE,
    WEIGHT,
    WEIGHT_ADD,
    COMPUTE,
    COMPUTE_APPLY,
    PARAM,
    PARAM_GET,
    ELEMENT,
    ELEMENT_BINDER,
    LOG_WEIGHT,
    SAMPLEABLE_CONSTRUCTOR,
    SITE_CONSTRUCTOR,
    builtin_constructor,
)
from quivers.qiec.effects import (
    ArgumentDef,
    EffectDef,
    EffectRequest,
    EffectRow,
    HandlerClauseDef,
    HandlerDef,
    OperationDef,
    ResumptionGrade,
    RowEntry,
)
from quivers.qiec.contracts import (
    AbsoluteError,
    AbsoluteLogError,
    AccuracyContract,
    AccuracyReport,
    Attainment,
    Completed,
    ControlReached,
    Exact,
    FailurePolicy,
    Numerics,
    Rational,
    StopReason,
    Target,
    Unestablished,
    attained_guarantee,
    settle,
    unmet_fields,
)
from quivers.qiec.distributions import DistributionBackend, RuntimeDistribution
from quivers.qiec.families import family
from quivers.core.algebras import LOG_PROB
from quivers.qiec.foreign import SemiringSum, Settlement
from quivers.qiec.numbers import NumberDomain, decide, host_real, machine_value
from quivers.qiec.evaluator import (
    ClauseContext,
    Forward,
    TailResume,
    InvalidHandlerError,
    Resumption,
    UnusedObservationsError,
    RuntimeClause,
    RuntimeHandler,
    RuntimeRequest,
    RuntimeTypeMismatch,
    RuntimeValidator,
)
from quivers.qiec.identifiers import (
    EffectInstanceId,
    HandlerId,
    OperationId,
    SourceOrigin,
)
from quivers.qiec.kinds import TypeBinder
from quivers.qiec.terms import Perform
from quivers.qiec.types import (
    STRING,
    UNIT,
    EffectRef,
    TypeApplication,
    TypeExpr,
    TypeVariable,
    render_static,
)


_constructor = builtin_constructor

_A_BINDER = ELEMENT_BINDER
_K_BINDER = TypeBinder(name="k")
_P_BINDER = TypeBinder(name="payload")
_S_BINDER = TypeBinder(name="state")
_ANSWER_BINDER = TypeBinder(name="answer")
A = ELEMENT
K = TypeVariable(name="k")
PAYLOAD = TypeVariable(name="payload")
STATE = TypeVariable(name="state")
ANSWER = TypeVariable(name="answer")

CHOICES_CONSTRUCTOR = _constructor("Choices", _A_BINDER)
CHOICE_RESULTS_CONSTRUCTOR = _constructor("ChoiceResults", _A_BINDER)
STATE_RESULT_CONSTRUCTOR = _constructor("StateResult", _A_BINDER, _S_BINDER)
WEIGHTED_RESULT_CONSTRUCTOR = _constructor("WeightedResult", _A_BINDER, _K_BINDER)

SITE_A = TypeApplication(constructor=SITE_CONSTRUCTOR, arguments=(A,))
SAMPLEABLE_A = TypeApplication(constructor=SAMPLEABLE_CONSTRUCTOR, arguments=(A,))
CHOICES_A = TypeApplication(constructor=CHOICES_CONSTRUCTOR, arguments=(A,))
CHOICE_RESULTS_A = TypeApplication(
    constructor=CHOICE_RESULTS_CONSTRUCTOR, arguments=(A,)
)
STATE_RESULT = TypeApplication(
    constructor=STATE_RESULT_CONSTRUCTOR, arguments=(ANSWER, STATE)
)
WEIGHTED_RESULT = TypeApplication(
    constructor=WEIGHTED_RESULT_CONSTRUCTOR, arguments=(ANSWER, K)
)


RANDOM_EFFECT = EffectDef(
    ref=RANDOM,
    telescope=(),
    operations=(
        OperationDef(
            id=RANDOM_SAMPLE,
            name="sample",
            telescope=(_A_BINDER,),
            arguments=(
                ArgumentDef(name="site", type=SITE_A),
                ArgumentDef(name="sampleable", type=SAMPLEABLE_A),
            ),
            result_type=A,
        ),
    ),
)
"""The declaration of :data:`RANDOM`."""

SCORE_EFFECT = EffectDef(
    ref=SCORE,
    telescope=(),
    operations=(
        OperationDef(
            id=SCORE_ADD,
            name="add",
            telescope=(),
            arguments=(ArgumentDef(name="weight", type=LOG_WEIGHT),),
            result_type=UNIT,
        ),
    ),
)
"""The declaration of :data:`SCORE`."""

STATE_EFFECT = EffectDef(
    ref=STATE_EFFECT_REF,
    telescope=(_S_BINDER,),
    operations=(
        OperationDef(
            id=STATE_GET, name="get", telescope=(), arguments=(), result_type=STATE
        ),
        OperationDef(
            id=STATE_PUT,
            name="put",
            telescope=(),
            arguments=(ArgumentDef(name="value", type=STATE),),
            result_type=UNIT,
        ),
    ),
)
"""The declaration of :data:`STATE_EFFECT_REF`; :func:`state_effect` applies it."""

ABORT_EFFECT = EffectDef(
    ref=ABORT,
    telescope=(_P_BINDER,),
    operations=(
        OperationDef(
            id=ABORT_ABORT,
            name="abort",
            telescope=(_A_BINDER,),
            arguments=(ArgumentDef(name="error", type=PAYLOAD),),
            result_type=A,
        ),
    ),
)
"""The declaration of :data:`ABORT`; :func:`abort_effect` applies it."""

CHOOSE_EFFECT = EffectDef(
    ref=CHOOSE,
    telescope=(),
    operations=(
        OperationDef(
            id=CHOOSE_CHOOSE,
            name="choose",
            telescope=(_A_BINDER,),
            arguments=(ArgumentDef(name="alternatives", type=CHOICES_A),),
            result_type=A,
        ),
    ),
)
"""The declaration of :data:`CHOOSE`."""

WEIGHT_EFFECT = EffectDef(
    ref=WEIGHT,
    telescope=(_K_BINDER,),
    operations=(
        OperationDef(
            id=WEIGHT_ADD,
            name="add",
            telescope=(),
            arguments=(ArgumentDef(name="weight", type=K),),
            result_type=UNIT,
        ),
    ),
)
"""The declaration of :data:`WEIGHT`; :func:`weight_effect` applies it."""

_X_BINDER = TypeBinder(name="input")
INPUT = TypeVariable(name="input")

COMPUTE_EFFECT = EffectDef(
    ref=COMPUTE,
    telescope=(_X_BINDER, _ANSWER_BINDER),
    operations=(
        OperationDef(
            id=COMPUTE_APPLY,
            name="apply",
            telescope=(),
            arguments=(ArgumentDef(name="argument", type=INPUT),),
            result_type=ANSWER,
        ),
    ),
)
"""``Compute[X, A]``: a host computation as an effect interface.

A morphism, a closure, or any other process-local function a program
depends on is not a kernel value; performing ``apply`` on an instance of
this interface asks the handler installed for it, which a runtime
provider supplies, so the dependence is explicit in the row.
"""

PARAM_EFFECT = EffectDef(
    ref=PARAM,
    telescope=(),
    operations=(
        OperationDef(
            id=PARAM_GET,
            name="get",
            telescope=(_A_BINDER,),
            arguments=(ArgumentDef(name="name", type=STRING),),
            result_type=A,
        ),
    ),
)
"""``Param``: learned parameter lookup as an effect.

A host computation reads each learned tensor it depends on by name
through ``get``, so a handler between it and the parameter store can
answer with a perturbed value, as a prior lift does, or record the read.
"""

BUILTIN_EFFECTS = (
    RANDOM_EFFECT,
    SCORE_EFFECT,
    STATE_EFFECT,
    ABORT_EFFECT,
    CHOOSE_EFFECT,
    WEIGHT_EFFECT,
    COMPUTE_EFFECT,
    PARAM_EFFECT,
)
"""Every prelude interface declaration, which every module may name without
declaring."""

_RUNTIME_ADD = cast(Callable[[object, object], object], operator.add)


def state_effect(state_type: TypeExpr) -> EffectRef:
    """Construct the concrete ``State[state_type]`` interface.

    Parameters
    ----------
    state_type : TypeExpr
        The type to instantiate the interface's binder at.

    Returns
    -------
    EffectRef
        The saturated application.

    Raises
    ------
    TypeError
        If the argument is not a type.
    ValueError
        If it is ill-kinded.
    """
    return STATE_EFFECT.apply((state_type,))


def abort_effect(error_type: TypeExpr) -> EffectRef:
    """Construct the concrete ``Abort[error_type]`` interface.

    Parameters
    ----------
    error_type : TypeExpr
        The type to instantiate the interface's binder at.

    Returns
    -------
    EffectRef
        The saturated application.

    Raises
    ------
    TypeError
        If the argument is not a type.
    ValueError
        If it is ill-kinded.
    """
    return ABORT_EFFECT.apply((error_type,))


def weight_effect(weight_type: TypeExpr) -> EffectRef:
    """Construct the concrete ``Weight[weight_type]`` interface.

    Parameters
    ----------
    weight_type : TypeExpr
        The type to instantiate the interface's binder at.

    Returns
    -------
    EffectRef
        The saturated application.

    Raises
    ------
    TypeError
        If the argument is not a type.
    ValueError
        If it is ill-kinded.
    """
    return WEIGHT_EFFECT.apply((weight_type,))


def _unit(value: object) -> bool:
    """Whether a host value inhabits `Unit`.

    Parameters
    ----------
    value : object
        The value to test.

    Returns
    -------
    bool
        True only for None, which is `Unit`'s single inhabitant.
    """
    return value is None


def _accepts(validator: RuntimeValidator, value: object) -> bool:
    """Whether a validator admits a value.

    Parameters
    ----------
    validator : RuntimeValidator
        The predicate to apply.
    value : object
        The value to test.

    Returns
    -------
    bool
        True unless the validator returned False exactly. A validator
        returning None reads as acceptance, so one written for its side
        effect does not reject everything.
    """
    return validator(value) is not False


def _pair_of(
    first: RuntimeValidator,
    second: RuntimeValidator,
) -> RuntimeValidator:
    """A validator for a two-element tuple, component by component.

    Parameters
    ----------
    first : RuntimeValidator
        Validates the first component.
    second : RuntimeValidator
        Validates the second.

    Returns
    -------
    RuntimeValidator
        A validator accepting a pair whose components both pass.
    """

    def validate(value: object) -> bool:
        """Whether a value is a pair of accepted components.

        Parameters
        ----------
        value : object
            The value to test.

        Returns
        -------
        bool
            True for a two-element tuple whose components pass.
        """
        return (
            isinstance(value, tuple)
            and len(value) == 2
            and _accepts(first, value[0])
            and _accepts(second, value[1])
        )

    return validate


def _tuple_of(item: RuntimeValidator) -> RuntimeValidator:
    """A validator for a tuple of uniformly typed elements.

    Parameters
    ----------
    item : RuntimeValidator
        Validates each element.

    Returns
    -------
    RuntimeValidator
        A validator accepting a tuple whose every element passes. An
        empty tuple passes, having no element to fail.
    """

    def validate(value: object) -> bool:
        """Whether a value is a tuple of accepted elements.

        Parameters
        ----------
        value : object
            The value to test.

        Returns
        -------
        bool
            True for a tuple whose elements all pass.
        """
        return isinstance(value, tuple) and all(_accepts(item, part) for part in value)

    return validate


@lru_cache(maxsize=256)
def _handler_def(
    name: str,
    effect: EffectRef,
    clauses: tuple[tuple[OperationId, ResumptionGrade], ...],
    *,
    key: str,
    input_type: TypeExpr = ANSWER,
    output_type: TypeExpr = ANSWER,
    introduced: EffectRow = EffectRow(),
    total: bool = True,
    telescope: tuple[TypeBinder, ...] = (),
) -> HandlerDef:
    """Build one prelude handler's checked signature.

    Parameters
    ----------
    name : str
        The handler's name.
    effect : EffectRef
        The interface it handles.
    clauses : tuple[tuple[OperationId, ResumptionGrade], ...]
        The operations it covers, each with its resumption grade.
    key : str
        Distinguishes handlers sharing a name, entering the derived
        identity so two prelude handlers for one interface stay apart.
    input_type : TypeExpr
        What the handled computation returns.
    output_type : TypeExpr
        What the handler answers with.
    introduced : EffectRow
        Effects the handler itself performs.
    total : bool
        Whether it covers every declared operation.
    telescope : tuple[TypeBinder, ...]
        Static binders it takes.

    Returns
    -------
    HandlerDef
        The signature. Its clauses carry no bodies: a prelude handler's
        behavior is a runtime attachment, so the declaration is foreign.
    """
    return HandlerDef(
        id=HandlerId.derive("prelude", name, key),
        name=name,
        effect=effect,
        clauses=tuple(
            HandlerClauseDef(operation=operation, grade=grade)
            for operation, grade in clauses
        ),
        input_type=input_type,
        output_type=output_type,
        introduced=introduced,
        total=total,
        telescope=telescope,
    )


def _generic_binders(
    *,
    answer_type: TypeExpr | None = None,
    state_type: TypeExpr | None = None,
    error_type: TypeExpr | None = None,
    weight_type: TypeExpr | None = None,
) -> tuple[TypeBinder, ...]:
    """Declare exactly the free prelude parameters used by a handler.

    Parameters
    ----------
    answer_type : TypeExpr or None
        The handler's answer type, when it has one.
    state_type : TypeExpr or None
        Its state type, for a stateful handler.
    error_type : TypeExpr or None
        Its error payload type, for an aborting handler.
    weight_type : TypeExpr or None
        Its weight type, for a weighting handler.

    Returns
    -------
    tuple[TypeBinder, ...]
        Binders for exactly those parameters left generic. A handler
        instantiated at a concrete type binds nothing for it, so its
        telescope stays as small as its genericity requires.
    """
    result: list[TypeBinder] = []
    if answer_type == ANSWER:
        result.append(_ANSWER_BINDER)
    if state_type == STATE:
        result.append(_S_BINDER)
    if error_type == PAYLOAD:
        result.append(_P_BINDER)
    if weight_type == K:
        result.append(_K_BINDER)
    return tuple(result)


def _expect_arguments(
    request: RuntimeRequest, count: int, handler: str
) -> tuple[object, ...]:
    """Require a request to carry the argument count a clause expects.

    Parameters
    ----------
    request : RuntimeRequest
        The request being answered.
    count : int
        How many arguments the clause reads.
    handler : str
        The handler's name, for the diagnostic.

    Returns
    -------
    tuple[object, ...]
        The arguments.

    Raises
    ------
    InvalidHandlerError
        If the count differs. The static check settles this for an
        authored clause, so reaching here means a foreign handler was
        attached to an interface it does not match.
    """
    if len(request.arguments) != count:
        raise InvalidHandlerError(
            f"{handler} expected {count} operation arguments, got "
            f"{len(request.arguments)}"
        )
    return request.arguments


def _require(
    value: object,
    validator: RuntimeValidator,
    type: TypeExpr,
    subject: str,
) -> None:
    """Check a host value against the type a prelude clause expects.

    Parameters
    ----------
    value : object
        The host value.
    validator : RuntimeValidator
        The predicate to apply.
    type : TypeExpr
        The type it should inhabit, named in the diagnostic.
    subject : str
        What is being checked.

    Raises
    ------
    RuntimeTypeMismatch
        If the validator returns False, or raises. A raising validator is
        reported as a mismatch so a caller handles one failure class.
    """
    try:
        accepted = validator(value)
    except Exception as error:
        raise RuntimeTypeMismatch(f"validator raised for {subject}: {error}") from error
    if accepted is False:
        raise RuntimeTypeMismatch(f"{subject} does not inhabit {type!r}: {value!r}")


def _default_draw(sampleable: object, backend: DistributionBackend) -> object:
    """Draw from a sampleable using whichever interface it offers.

    Parameters
    ----------
    sampleable
        The host distribution.
    backend
        The invocation's default distribution backend for structured laws.

    Returns
    -------
    object
        The drawn value. A reparameterised draw is preferred where the
        object offers one, since it keeps a gradient path a plain sample
        would cut.

    Raises
    ------
    InvalidHandlerError
        If the object offers neither drawing interface.
    """
    from quivers.qiec.structured_sampleables import FiniteSampleable

    if isinstance(sampleable, FiniteSampleable):
        return sampleable.sample(backend=backend)
    rsample = getattr(sampleable, "rsample", None)
    if callable(rsample):
        return rsample()
    sample = getattr(sampleable, "sample", None)
    if callable(sample):
        return sample()
    if callable(sampleable):
        return sampleable()
    raise InvalidHandlerError(
        "Random.sample received a nonsampleable runtime attachment"
    )


def draw_handler(
    result_validator: RuntimeValidator,
    *,
    draw: Callable[[object, object, RuntimeRequest], object] | None = None,
    answer_type: TypeExpr = ANSWER,
    duplicable_context: bool = False,
    key: str = "draw",
) -> RuntimeHandler:
    """Interpret ``Random.sample`` by drawing exactly once.

    Parameters
    ----------
    result_validator
        Checks the value a resumption carries inhabits the
        operation's result type.
    draw
        Supplies the drawn value, given the site, the sampleable, and
        the request. None uses the sampleable's own reparameterised or
        plain sampling interface.
    answer_type
        What the handler answers with.
    duplicable_context
        Whether the handler's own state may be copied for a
        multi-shot resumption. Asserted rather than inferred: copying a
        handler owning mutable state would let two shots share it.
    key
        Distinguishes this handler from others of the same name,
        entering its derived identity.

    Returns
    -------
    RuntimeHandler
        The attachment, ready to bind into a runtime environment.
    """
    definition = _handler_def(
        "Random.draw",
        RANDOM,
        ((RANDOM_SAMPLE, ResumptionGrade.LINEAR),),
        key=key,
        input_type=answer_type,
        output_type=answer_type,
        telescope=_generic_binders(answer_type=answer_type),
    )

    def sample(
        request: RuntimeRequest,
        resume: Resumption,
        context: ClauseContext,
    ) -> object:
        """Answer a `Random.sample` request.

        Parameters
        ----------
        request
            The request being answered and its arguments.
        resume
            The continuation, invoked within the clause's declared grade.
        context
            Runtime services providing the invocation's distribution backend.

        Returns
        -------
        object
            What the resumed computation produced.

        Raises
        ------
        InvalidHandlerError
            If the request does not carry a site and a sampleable, or the
            default draw finds no sampling interface on the sampleable.
        """
        site, sampleable = _site_and_sampleable(request, definition.name)
        value = (
            draw(site, sampleable, request)
            if draw is not None
            else _default_draw(sampleable, context.attachments.distributions)
        )
        return TailResume(value=value)

    return RuntimeHandler(
        definition=definition,
        clauses={
            RANDOM_SAMPLE: RuntimeClause(
                invoke=sample, result_validator=result_validator
            )
        },
        duplicable_context=duplicable_context,
    )


def add_weights(left: object, right: object) -> torch.Tensor:
    """Add two log weights, entrywise over tensors of them.

    Parameters
    ----------
    left : object
        A log weight or a tensor of them.
    right : object
        A log weight or a tensor of them; a scalar broadcasts over a
        tensor.

    Returns
    -------
    torch.Tensor
        The entrywise sum, with the gradients of both.

    Raises
    ------
    RuntimeTypeMismatch
        If a weight is not a tensor, or two tensors cannot be broadcast.
    """
    if not isinstance(left, torch.Tensor) or not isinstance(right, torch.Tensor):
        raise RuntimeTypeMismatch("log weights are tensors of the run's numbers")
    try:
        return left + right
    except RuntimeError as error:
        raise RuntimeTypeMismatch(
            f"weights of shapes {tuple(left.shape)} and {tuple(right.shape)} cannot "
            "be added"
        ) from error


def _aggregate(shots: torch.Tensor, reduction: str) -> torch.Tensor:
    """Aggregate the weighted shots of an enumeration along the first axis.

    Parameters
    ----------
    shots : torch.Tensor
        One weighted shot per support value along the first axis.
    reduction : str
        ``"logsumexp"``, ``"sum"``, or ``"mean"``.

    Returns
    -------
    torch.Tensor
        The aggregate at each remaining position. A log-sum-exp of
        impossible shots is negative infinity with zero gradient.
    """
    if reduction == "logsumexp":
        return LOG_PROB.join(shots, 0)
    total = shots.sum(dim=0)
    return total / int(shots.shape[0]) if reduction == "mean" else total


def _support(sampleable: object) -> tuple[object, ...]:
    """The finite support a distribution is enumerated over.

    Parameters
    ----------
    sampleable : object
        A runtime distribution.

    Returns
    -------
    tuple[object, ...]
        The values one draw can take: the family's declared finite
        support, or the class indices of a ``Categorical``, read off
        its probabilities or its logits.

    Raises
    ------
    InvalidHandlerError
        If the value is no runtime distribution or its family has no
        finite support.
    """
    from quivers.qiec.relation_capped_path_law import CappedRelationPathLaw
    from quivers.qiec.relation_path_law import RelationPathLaw

    if isinstance(sampleable, CappedRelationPathLaw):
        raise InvalidHandlerError(
            "capped path support is implicit and cannot be enumerated"
        )
    if isinstance(sampleable, RelationPathLaw) and sampleable.has_productive_cycle:
        raise InvalidHandlerError(
            "a cyclic path law has no finite support to enumerate"
        )
    if not isinstance(sampleable, RuntimeDistribution):
        raise InvalidHandlerError("enumeration needs a runtime distribution")
    record = family(sampleable.family)
    if record.finite_support is not None:
        return tuple(record.finite_support)
    if sampleable.family == "Categorical":
        weights = sampleable.arguments.get("probs", sampleable.arguments.get("logits"))
        classes = tuple(weights.shape) if isinstance(weights, torch.Tensor) else ()
        if not classes:
            raise InvalidHandlerError(
                "Categorical enumeration needs its probabilities or logits"
            )
        return tuple(range(classes[-1]))
    raise InvalidHandlerError(
        f"family {sampleable.family!r} has no finite support to enumerate"
    )


def _weighted_support(sampleable: object) -> Iterable[tuple[object, torch.Tensor]]:
    """Read the live finite support and log probabilities for enumeration.

    Parameters
    ----------
    sampleable
        A machine distribution with finite support or a checked finite law.

    Yields
    ------
    tuple
        A value in the machine's runtime layout and its log probability,
        with the density's batch positions preserved for numeric laws.
    """
    from quivers.qiec.structured_sampleables import FiniteSampleable

    if isinstance(sampleable, FiniteSampleable):
        yield from sampleable.weighted_support()
        return
    support = _support(sampleable)
    distribution = cast(RuntimeDistribution, sampleable)
    shape = (*distribution.batch, *distribution.event)
    element = family(distribution.family).element
    for choice in support:
        point = machine_value(element, choice, distribution.numbers)
        assert isinstance(point, torch.Tensor)
        value = point.expand(shape).clone() if shape else point
        yield value, distribution.log_prob(value, keep_batch=True)


def _impossible(prior: torch.Tensor) -> bool:
    """Whether a support value has probability zero at every position.

    Parameters
    ----------
    prior : torch.Tensor
        The value's log probability, one per position of a plated draw.

    Returns
    -------
    bool
        Whether it has an entry and every entry is negative infinity: the
        value's shots weigh nothing in a log-sum-exp, so they need not run.
        A draw plated over an empty group has no position, so its value
        weighs one and is resumed.
    """
    return prior.numel() > 0 and bool(torch.isneginf(prior).all())


def _enumerate_log_expectation(sampleable: object, resume: Resumption) -> torch.Tensor:
    """Sum the weighted scalar answers of the positive support values.

    Parameters
    ----------
    sampleable
        The scalar finite law at the current request.
    resume
        The continuation with a scalar LogWeight answer.

    Returns
    -------
    torch.Tensor
        The log of the weighted sum of the continuation's scores.

    Raises
    ------
    InvalidHandlerError
        If the support is batched, empty, or the continuation answers a
        non-scalar weight.
    """
    weights = []
    for value, prior in _weighted_support(sampleable):
        if prior.ndim != 0:
            raise InvalidHandlerError(
                "log expectation requires an unbatched finite draw"
            )
        if _impossible(prior):
            continue
        weight = add_weights(prior, resume(value))
        if weight.ndim != 0:
            raise InvalidHandlerError(
                "log expectation requires each shot to answer a scalar"
            )
        weights.append(weight)
    if not weights:
        raise InvalidHandlerError("log expectation requires positive finite support")
    return LOG_PROB.join(torch.stack(weights), dim=0)


def enumerate_handler(
    result_validator: RuntimeValidator,
    *,
    answer_type: TypeExpr = ANSWER,
    weight_type: TypeExpr | None = None,
    reduction: str = "logsumexp",
    key: str = "enumerate",
) -> RuntimeHandler:
    """Interpret ``Random.sample`` by aggregating over a finite support.

    The handled computation must answer with its value paired with the
    log weight it accumulated, as the collecting ``Weight`` handler
    answers. The clause resumes once per support value, adds each shot's
    weight to the prior log probability of its value, and aggregates the
    shots by the reduction: ``logsumexp`` answers the log of the summed
    probabilities, the marginal; ``sum`` the sum of the weighted shots;
    ``mean`` their average. The aggregate is totalled over the plate's
    positions when the latent is plated, or kept one per position when
    a weight type is given, which is what a marginalization nested in a
    grouped one adds to its group's weights. ``table`` aggregates
    nothing: it answers the weighted shots themselves, one per support
    value in support order, which is the row of a marginalized chain's
    transition weights that the forward algorithm reduces.

    A support value whose prior probability is zero at every position is
    not resumed by ``logsumexp`` and ``table``: its weighted shot is
    negative infinity whatever the shot weighs, so ``logsumexp`` leaves it
    out of the sum and ``table`` keeps its prior as its entry. Its
    continuation never runs, so a body defined only on the support cannot
    fail the run there. ``sum`` and ``mean`` average log weights, to which
    such a value contributes negative infinity, so they resume every value.

    For ``log_expectation``, the continuation answers a scalar log
    score. Each nested request and its handler return the same
    ``LogWeight`` type. The clause sums over each draw's positive
    support with the live log probabilities as weights.

    Parameters
    ----------
    result_validator
        Checks the value a resumption carries inhabits the operation's
        result type.
    answer_type
        What the handled computation answers with.
    weight_type
        The type of the per-position weights the clause answers with,
        the collected weights' own tensor type, whose shape the answer
        takes from the shots' weights; ``None`` totals the positions
        into one ``LogWeight``.
    reduction
        How the shots aggregate: ``"logsumexp"``, ``"sum"``, or
        ``"mean"``; or ``"table"``, which keeps them one per support
        value. ``"log_expectation"`` sums scalar log scores.
    key
        Distinguishes this handler from others of the same name.

    Returns
    -------
    RuntimeHandler
        The attachment.

    Raises
    ------
    ValueError
        If the reduction is unsupported or the log expectation handler
        does not have a scalar answer on both sides.
    """
    if reduction not in ("logsumexp", "sum", "mean", "table", "log_expectation"):
        raise ValueError(
            "enumeration reduces by logsumexp, sum, mean, or log_expectation, "
            f"or keeps a table, not {reduction!r}"
        )
    if reduction == "log_expectation" and (
        answer_type != LOG_WEIGHT or weight_type is not None
    ):
        raise ValueError(
            "log expectation enumeration requires a LogWeight -> LogWeight handler"
        )
    definition = _handler_def(
        "Random.enumerate",
        RANDOM,
        ((RANDOM_SAMPLE, ResumptionGrade.UNRESTRICTED),),
        key=key,
        input_type=answer_type,
        output_type=LOG_WEIGHT if weight_type is None else weight_type,
        telescope=_generic_binders(answer_type=answer_type),
    )
    per_position = weight_type is not None

    def sample(
        request: RuntimeRequest,
        resume: Resumption,
        _context: ClauseContext,
    ) -> object:
        """Answer a `Random.sample` request by enumeration.

        Parameters
        ----------
        request
            The request being answered and its arguments.
        resume
            The continuation, resumed once per support value.
        _context
            Runtime services, unused by this clause.

        Returns
        -------
        object
            The log of the marginal likelihood the scope accumulates, or
            the per-position marginals shaped by the weight type.

        Raises
        ------
        InvalidHandlerError
            If the request does not carry a site and a sampleable, the
            family has no finite support, no support value has positive
            probability, a shot answers with something other than a value
            paired with its weight, or the shots' weights do not fill the
            weight type's positions.
        """
        _site, sampleable = _site_and_sampleable(request, definition.name)
        if reduction == "log_expectation":
            return _enumerate_log_expectation(sampleable, resume)
        weights: list[torch.Tensor] = []
        # A value of zero prior keeps its prior, every entry negative
        # infinity, in its place: the reduction then reads the same shots
        # in the same order as when the value is resumed, so the marginal
        # and its gradient are those of the resumed enumeration exactly.
        resumed: list[torch.Tensor] = []
        skips = reduction in ("logsumexp", "table")
        for value, prior in _weighted_support(sampleable):
            if skips and _impossible(prior):
                weights.append(prior)
                continue
            answer = resume(value)
            if not isinstance(answer, tuple) or len(answer) != 2:
                raise InvalidHandlerError(
                    "enumeration expects each shot to answer with a value and "
                    "its accumulated weight"
                )
            resumed.append(add_weights(prior, answer[1]))
            weights.append(resumed[-1])
        if not resumed:
            raise InvalidHandlerError(
                "enumeration found no support value of positive probability"
            )
        if reduction == "table":
            if any(weight.numel() != 1 for weight in weights):
                raise InvalidHandlerError(
                    "enumeration keeps a table of one weight per support value "
                    "only for a single latent whose shots answer one weight"
                )
            return torch.stack([weight.reshape(()) for weight in weights])
        widest = max((tuple(weight.shape) for weight in resumed), key=len)
        if any(tuple(weight.shape) not in ((), widest) for weight in resumed):
            raise InvalidHandlerError(
                "enumeration answers per-position weights only when every "
                "shot's weights share one shape"
            )
        marginals = _aggregate(
            torch.stack([weight.expand(widest) for weight in weights]), reduction
        )
        return marginals if per_position else marginals.sum()

    return RuntimeHandler(
        definition=definition,
        clauses={
            RANDOM_SAMPLE: RuntimeClause(
                invoke=sample, result_validator=result_validator
            )
        },
        duplicable_context=True,
    )


class ScoreAccumulator(QiecModel):
    """Mutable result owned by one installed Score handler.

    The one-element state cell and contribution list retain identity.

    Parameters
    ----------
    contents
        A one-element list holding the running total, starting at the
        handler's identity. The ``total`` property reads its value.
    contributions
        Every contribution in the order it was added.
    """

    contents: list[HeldValue] = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    contributions: list[HeldValue] = dx.field(
        default_factory=list, opaque=True, extras=OPAQUE_BY_IDENTITY
    )

    @dx.model_validator()
    def _validate_cell(self) -> None:
        """Require one stored total.

        Raises
        ------
        ValueError
            If the cell does not hold exactly one value.
        """
        if len(self.contents) != 1:
            raise ValueError("a score accumulator needs exactly one total")

    @property
    def total(self) -> HeldValue:
        """The accumulated total.

        Returns
        -------
        HeldValue
            The current value of the owned state cell.
        """
        return self.contents[0]


def score_handler(
    *,
    identity: object = 0.0,
    combine: Callable[[object, object], object] = _RUNTIME_ADD,
    weight_validator: RuntimeValidator = lambda _value: True,
    answer_validator: RuntimeValidator = lambda _value: True,
    total_validator: RuntimeValidator | None = None,
    expose_total: bool = False,
    answer_type: TypeExpr = ANSWER,
    key: str = "score",
    observer: Callable[[RuntimeRequest, object], None] | None = None,
) -> tuple[RuntimeHandler, ScoreAccumulator]:
    """Accumulate ``Score.add`` contributions in their evaluation order.

    Parameters
    ----------
    identity
        The accumulator's value before any contribution.
    combine
        Folds a contribution into the running total.
    weight_validator
        Checks an individual weight contribution.
    answer_validator
        Checks the handled computation's answer.
    total_validator
        Checks the accumulated total; ``weight_validator`` when omitted.
    expose_total
        Whether the accumulated total is returned alongside the
        answer, rather than kept internal.
    answer_type
        What the handler answers with.
    key
        Distinguishes this handler from others of the same name,
        entering its derived identity.
    observer
        Called with each request and its contribution as it is
        accumulated, so a caller can attribute contributions to the
        sites their provenance names.

    Returns
    -------
    tuple[RuntimeHandler, ScoreAccumulator]
        The attachment, ready to bind into a runtime environment, and
        the accumulator each installation publishes into when its
        computation completes.
    """
    accumulator = ScoreAccumulator(contents=[identity])
    checked_total = total_validator or weight_validator
    output_type = (
        TypeApplication(
            constructor=WEIGHTED_RESULT_CONSTRUCTOR, arguments=(answer_type, LOG_WEIGHT)
        )
        if expose_total
        else answer_type
    )
    definition = _handler_def(
        "Score.accumulate",
        SCORE,
        ((SCORE_ADD, ResumptionGrade.LINEAR),),
        key=key,
        input_type=answer_type,
        output_type=output_type,
        telescope=_generic_binders(answer_type=answer_type),
    )

    def make_context() -> RuntimeHandler:
        """Build a fresh per-installation handler.

        Returns
        -------
        RuntimeHandler
            A handler with its own state, so two installations of this
            declaration do not share it.
        """
        local = ScoreAccumulator(contents=[identity])

        def add(
            request: RuntimeRequest,
            resume: Resumption,
            _context: ClauseContext,
        ) -> object:
            """Answer a `Score.add` request by accumulating the weight.

            Parameters
            ----------
            request
                The request being answered and its arguments.
            resume
                The continuation, invoked within the clause's declared grade.
            _context
                Runtime services, unused by this clause.

            Returns
            -------
            object
                What the resumed computation produced.

            Raises
            ------
            InvalidHandlerError
                If the request does not carry exactly one argument.
            RuntimeTypeMismatch
                If the contribution does not inhabit the weight type.
            """
            (weight,) = _expect_arguments(request, 1, definition.name)
            _require(weight, weight_validator, LOG_WEIGHT, "score contribution")
            local.contributions.append(weight)
            local.contents[0] = combine(local.total, weight)
            if observer is not None:
                observer(request, weight)
            return TailResume(value=None)

        def finish(value: object, _context: ClauseContext) -> object:
            """Answer the handled computation's return.

            Parameters
            ----------
            value
                The value the handled computation returned.
            _context
                Runtime services, unused by this clause.

            Returns
            -------
            object
                The value paired with the accumulated total when
                ``expose_total`` is set, else the value alone.
            """
            return (value, local.total) if expose_total else value

        def publish() -> None:
            """Copy this installation's total and contributions to the accumulator."""
            accumulator.contents[0] = local.total
            accumulator.contributions[:] = local.contributions

        return RuntimeHandler(
            definition=definition,
            clauses={SCORE_ADD: RuntimeClause(invoke=add, result_validator=_unit)},
            return_clause=finish,
            input_validator=answer_validator,
            output_validator=(
                _pair_of(answer_validator, checked_total)
                if expose_total
                else answer_validator
            ),
            mutable_context=True,
            on_exit=publish,
        )

    prototype = make_context()
    prototype = prototype.with_(context_factory=make_context)
    return prototype, accumulator


class MissingValuePolicy(str, Enum):
    """What a condition handler does with a sample site it has no observation for.

    ``FORWARD`` passes the request to an outer handler; ``ERROR`` rejects it.
    """

    FORWARD = "forward"
    ERROR = "error"


class ExtraValuePolicy(str, Enum):
    """What a handler does with a supplied value no sample site consumed.

    ``IGNORE`` discards it; ``ERROR`` rejects the run when the handled
    computation returns.
    """

    IGNORE = "ignore"
    ERROR = "error"


def _site_and_sampleable(
    request: RuntimeRequest, handler: str
) -> tuple[object, object]:
    """Read a sample request's site and sampleable arguments.

    Parameters
    ----------
    request
        The request being answered and its arguments.
    handler
        The handler's name, for any diagnostic.

    Returns
    -------
    tuple[object, object]
        The site and the sampleable.

    Raises
    ------
    InvalidHandlerError
        If the request does not carry exactly those two arguments, or
        if the site is not hashable and so cannot key an observation
        or replay table.
    """
    from quivers.qiec.relation_capped_path_law import CappedRelationPathLaw
    from quivers.qiec.relation_path_law import RelationPathLaw
    from quivers.qiec.structured_sampleables import FiniteSampleable

    site, sampleable = _expect_arguments(request, 2, handler)
    if (
        isinstance(
            sampleable, FiniteSampleable | RelationPathLaw | CappedRelationPathLaw
        )
        and sampleable.element != request.core.result_type
    ):
        raise RuntimeTypeMismatch(
            "the finite sampleable's element type differs from its Random request"
        )
    try:
        hash(site)
    except TypeError as error:
        raise InvalidHandlerError("probabilistic site keys must be hashable") from error
    return site, sampleable


def _log_density(sampleable: object, value: object) -> object:
    """Score a value under a host distribution.

    Parameters
    ----------
    sampleable
        The host distribution.
    value
        The observed or replayed value to score.

    Returns
    -------
    object
        The log density.

    Raises
    ------
    InvalidHandlerError
        If the distribution offers no scoring interface.
    """
    log_prob = getattr(sampleable, "log_prob", None)
    if not callable(log_prob):
        raise InvalidHandlerError(
            "a scored observation/replay needs a runtime sampleable with log_prob"
        )
    return log_prob(value)


def _zero_weight(sampleable: object) -> object:
    """The zero log weight of a site whose density is not evaluated.

    Parameters
    ----------
    sampleable
        The site's distribution.

    Returns
    -------
    object
        Zero in the numbers of the distribution's run.

    Raises
    ------
    InvalidHandlerError
        If the distribution is not one the machine constructed, whose
        numbers are known.
    """
    from quivers.qiec.structured_sampleables import FiniteSampleable

    if not isinstance(sampleable, RuntimeDistribution | FiniteSampleable):
        raise InvalidHandlerError(
            "an unscored observation needs a distribution of the machine's numbers"
        )
    return sampleable.numbers.zero()


def _emit_score(
    context: ClauseContext,
    request: RuntimeRequest,
    score_instance: EffectInstanceId,
    weight: object,
    weight_validator: RuntimeValidator,
    *,
    role: str,
) -> None:
    """Send one log-density contribution to a `Score` instance.

    Parameters
    ----------
    context
        Runtime services available to the clause.
    request
        The request being answered and its arguments.
    score_instance
        The lexical `Score` instance to send the density to.
    weight
        The log density to contribute.
    weight_validator
        Checks the contribution.
    role
        What the contribution is for; it names the attachment and the
        generated request's site, which is recorded as derived from the
        original request's site.

    Raises
    ------
    RuntimeTypeMismatch
        If the contribution does not inhabit the weight type.
    """
    weight_ref = context.attach(
        weight,
        LOG_WEIGHT,
        role=role,
        validator=weight_validator,
    )
    source = request.core.origin.origin
    # A contribution derived from a contribution keeps the site the first
    # one was derived from, and the derived provenance carries the site's
    # full dynamic address, so a transformer between a site's handler and
    # the accumulator does not cut the attribution and the site's frames
    # survive the clause being evaluated outside the call that reached it.
    parents = request.core.origin.parents or (request.core.origin.static_site,)
    if request.core.origin.parents:
        dynamic_path = request.core.origin.dynamic_path
    else:
        dynamic_path = (*request.core.origin.dynamic_path, *request.dynamic_path)
    generated_origin = request.core.origin.with_(
        origin=SourceOrigin(
            module=source.module,
            structural_path=(*source.structural_path, "generated", role),
            role=role,
            source_protocol=source.source_protocol,
            file=source.file,
            line=source.line,
            column=source.column,
        ),
        dynamic_path=dynamic_path,
        relation="duplicate",
        parents=parents,
    )
    context.evaluate(
        Perform(
            request=EffectRequest(
                instance=score_instance,
                effect=SCORE,
                operation=SCORE_ADD,
                static_arguments=(),
                arguments=(weight_ref,),
                result_type=UNIT,
                origin=generated_origin,
            )
        )
    )


class MissingSiteValue(InvalidHandlerError, KeyError):
    """A run reached a site it was required to be given a value for.

    A run that scores given values must be given every site it reaches;
    reaching one it was not given, as a run whose recursion went deeper
    than the values describe does, is a change of the site set, refused
    by name.

    Parameters
    ----------
    site : object
        The site.
    """

    def __init__(self, site: object) -> None:
        super().__init__(f"missing observation for site {site!r}")
        self.site = site

    def __str__(self) -> str:
        """The message, which a key error would otherwise quote.

        Returns
        -------
        str
            The message naming the site.
        """
        return f"missing observation for site {self.site!r}"


class SiteOccurrences:
    """Where each request of a site falls among the site's occurrences.

    A site performed inside traversals or loops is one stacked site, with
    one occurrence axis per enclosing traversal or loop, outermost first.
    Along each axis its occurrences are counted in order: the iterations
    of that level, within one occurrence at the enclosing levels, in
    which the site is performed. A site performed outside every
    traversal and loop but reached more than once, as a recursion
    reaches the sites of its body, has no axis to stack along; each of
    its occurrences is counted from zero instead.
    """

    def __init__(self) -> None:
        self._plain: dict[object, int] = {}
        self._levels: dict[
            tuple[object, tuple[int, ...]], tuple[tuple[int, int], int]
        ] = {}
        self._given_extents: dict[tuple[HeldValue, tuple[int, ...]], int] = {}

    def at(
        self, site: object, iterations: tuple[tuple[int, int], ...], handler: str
    ) -> int | tuple[int, ...]:
        """The occurrence a request of a site is.

        Parameters
        ----------
        site : object
            The site.
        iterations : tuple[tuple[int, int], ...]
            The traversals and loops the request was performed in, as
            `RuntimeRequest.iterations` gives them.
        handler : str
            The handler, for the diagnostic.

        Returns
        -------
        int | tuple[int, ...]
            The stacked site's index, one entry per enclosing traversal
            or loop, for a request performed in one; otherwise how many
            times the run reached the site before.

        Raises
        ------
        InvalidHandlerError
            If a stacked site is performed twice in one iteration of its
            innermost traversal or loop, where both would take one index.
        """
        if not iterations:
            occurrence = self._plain.get(site, 0)
            self._plain[site] = occurrence + 1
            return occurrence
        index: list[int] = []
        innermost = len(iterations) - 1
        for level, iteration in enumerate(iterations):
            key = (site, tuple(index))
            last = self._levels.get(key)
            if last is None:
                count = 0
            elif last[0] == iteration:
                if level == innermost:
                    raise InvalidHandlerError(
                        f"{handler} {site!r}: the site is performed twice in "
                        f"one iteration of a traversal or loop, so two of its "
                        f"occurrences would take one index of its stacked value"
                    )
                count = last[1]
            else:
                count = last[1] + 1
            self._levels[key] = (iteration, count)
            index.append(count)
        return tuple(index)

    def record_extents(
        self,
        site: HeldValue,
        index: tuple[int, ...],
        value: HeldValue,
        sampleable: HeldValue,
    ) -> None:
        """Record the extents a stacked value gives at a reached occurrence.

        Parameters
        ----------
        site : HeldValue
            The stacked site's label.
        index : tuple[int, ...]
            The occurrence read from the value.
        value : HeldValue
            The site's entire given value.
        sampleable : HeldValue
            The sampleable that states the rank and leading rows of one draw.
        """
        if index[-1] != 0:
            return
        layout = _site_layout(sampleable)
        if isinstance(value, torch.Tensor) and layout is not None:
            rank, rows = layout
            first = value.dim() - rank - len(index) + rows
            extents = list(value.shape[first : first + len(index)])
        else:
            extents = []
            for position in index:
                if not isinstance(value, Sequence | torch.Tensor):
                    break
                extents.append(len(value))
                value = value[position]
        for level, extent in enumerate(extents):
            self._given_extents[site, index[:level]] = extent

    def check_extents(self, handler: str) -> None:
        """Check that every occurrence axis agrees with the run.

        Parameters
        ----------
        handler : str
            The handler reporting the error.

        Raises
        ------
        InvalidHandlerError
            If a given value's extent is different from what was reached.
        """
        for (site, prefix), entries in self._given_extents.items():
            _, last = self._levels[site, prefix]
            if entries != last + 1:
                raise InvalidHandlerError(
                    f"{handler} {site!r} gives {entries} occurrences along "
                    f"loop level {len(prefix) + 1} at index {prefix}, "
                    f"and the run reached {last + 1}"
                )


@runtime_checkable
class RankedSampleable(Protocol):
    """A sampleable that states the layout of one draw from it."""

    @property
    def draw_rank(self) -> int:
        """The rank of one draw.

        Returns
        -------
        int
            The number of axes of one draw's value.
        """
        ...

    @property
    def rows(self) -> int:
        """How many of a draw's leading axes are rows a stacked value keeps first.

        Returns
        -------
        int
            The number of leading axes of a draw that a stacked site's
            value keeps before its occurrence axes.
        """
        ...


def _site_layout(sampleable: object) -> tuple[int, int] | None:
    """The rank of one draw of a site and the rows it keeps first.

    Parameters
    ----------
    sampleable : object
        The site's sampleable.

    Returns
    -------
    tuple[int, int] | None
        The rank of one draw and how many of its leading axes a stacked
        value keeps before its occurrence axes, or ``None`` for a
        sampleable that does not state them.
    """
    if isinstance(sampleable, RankedSampleable):
        return sampleable.draw_rank, sampleable.rows
    rank = _site_rank(sampleable)
    return None if rank is None else (rank, 0)


def _site_rank(sampleable: object) -> int | None:
    """The rank of one draw of a site, when its sampleable states it.

    Parameters
    ----------
    sampleable : object
        The site's sampleable.

    Returns
    -------
    int | None
        The rank of the plate's axes and the family's own, or ``None``
        for a sampleable that does not state them.
    """
    if isinstance(sampleable, RuntimeDistribution):
        return len(sampleable.batch) + len(sampleable.event) + len(sampleable.natural)
    return None


def occurrence_value(
    value: object,
    index: tuple[int, ...],
    sampleable: object,
    site: object,
    handler: str,
    *,
    extents: Sequence[int] | None = None,
) -> object:
    """One occurrence's entry of a stacked site's value.

    A stacked tensor has one axis per enclosing traversal or loop, right
    before the axes of one draw, or after a draw's rows when its
    sampleable keeps them first; axes before them (a run axis) are kept.
    A value with no tensor layout is indexed level by level.

    Parameters
    ----------
    value : object
        The stacked value.
    index : tuple[int, ...]
        The occurrence's index, one entry per level.
    sampleable : object
        The site's sampleable, stating the rank of one draw.
    site : object
        The site, for the diagnostic.
    handler : str
        The handler, for the diagnostic.
    extents : Sequence[int] or None
        The enclosing loops' trip counts, when known by the compiler.

    Returns
    -------
    object
        The occurrence's value.

    Raises
    ------
    InvalidHandlerError
        If the value has fewer axes than the site's occurrence axes and
        one draw need, or an occurrence axis disagrees with the run.
    """
    layout = _site_layout(sampleable)
    if isinstance(value, torch.Tensor) and layout is not None:
        rank, rows = layout
        leading = value.dim() - rank - len(index)
        if leading < 0:
            raise InvalidHandlerError(
                f"{handler} {site!r}: the site is performed inside "
                f"{len(index)} traversal or loop level(s), so its value stacks "
                f"one axis per level before the {rank} axes of one draw; got "
                f"shape {tuple(value.shape)}"
            )
        first = leading + rows
        for level, position in enumerate(index):
            entries = int(value.shape[first + level])
            if extents is not None and entries > extents[level]:
                raise InvalidHandlerError(
                    f"{handler} {site!r} gives {entries} occurrences along "
                    f"axis {first + level}, and the run reaches {extents[level]}"
                )
            if position >= entries:
                raise InvalidHandlerError(
                    f"{handler} {site!r}: the run reaches occurrence {position} "
                    f"along axis {first + level}, beyond the value's "
                    f"{entries} entries there"
                )
        return value[(*(slice(None),) * first, *index)]
    entry = value
    for position in index:
        if not isinstance(entry, Sequence | torch.Tensor) or position >= len(entry):
            raise InvalidHandlerError(
                f"{handler} {site!r}: the value gives no occurrence {position}"
            )
        entry = entry[position]
    return entry


def _given(
    site: object,
    occurrence: int | tuple[int, ...],
    values: Mapping[object, object],
    sampleable: object,
    handler: str,
    visit_counts: dict[str, int] | None = None,
) -> tuple[object, object] | None:
    """The key and value given for one occurrence of a site.

    Parameters
    ----------
    site : object
        The site.
    occurrence : int | tuple[int, ...]
        The occurrence, as `SiteOccurrences.at` gives it.
    values : Mapping[object, object]
        The values given, by key.
    sampleable : object
        The site's sampleable.
    handler : str
        The handler, for the diagnostic.
    visit_counts : dict[str, int] or None
        Track explicit string keys for stacked sites when the handler
        accepts them.

    Returns
    -------
    tuple[object, object] | None
        The key the value is given under and the occurrence's value, or
        ``None`` when none is given. A value keyed by the site and the
        occurrence's index together is that occurrence's alone, and is
        read before the site's stacked value.

    Raises
    ------
    InvalidHandlerError
        As `_occurrence_key` and `occurrence_value` do.
    """
    if isinstance(occurrence, int):
        key = _occurrence_key(site, occurrence, values, handler)
        return None if key is None else (key, values[key])
    explicit = None
    if visit_counts is not None and isinstance(site, str):
        ordinal = visit_counts.get(site, 0)
        visit_counts[site] = ordinal + 1
        explicit = f"{site}@{ordinal}"
    own = (site, occurrence)
    if own in values:
        # A value a run computes for one occurrence, as an observation
        # bound by an earlier step of a loop's body is.
        return own, values[own]
    if site in values:
        return site, occurrence_value(
            values[site], occurrence, sampleable, site, handler
        )
    if explicit is not None and explicit in values:
        return explicit, values[explicit]
    return None


def _occurrence_key(
    site: object,
    occurrence: int,
    values: Mapping[object, object],
    handler: str,
) -> object | None:
    """The key a value for one occurrence of a site is given under.

    A site reached more than once outside every traversal and loop, as a
    recursion reaches the sites of its body, takes the value keyed
    ``"<site>@<n>"`` at its ``n``-th occurrence, counted from zero; a
    site performed inside a traversal or loop is stacked instead (see
    `SiteOccurrences`). A value keyed by the site alone
    is for a site reached once; given for a site reached more than once, it
    is refused rather than used at every occurrence.

    Parameters
    ----------
    site : object
        The site.
    occurrence : int
        How many times the run reached it before.
    values : Mapping[object, object]
        The values given, by key.
    handler : str
        The handler, for the diagnostic.

    Returns
    -------
    object | None
        The key, or ``None`` when no value is given for the occurrence.

    Raises
    ------
    InvalidHandlerError
        If one value is keyed by the site alone and the site is reached
        more than once.
    """
    key_at = f"{site}@{occurrence}"
    if key_at in values:
        return key_at
    if site not in values:
        return None
    if occurrence > 0 or any(
        isinstance(key, str) and key.startswith(f"{site}@") for key in values
    ):
        # One value for a site reached more than once would be used at
        # every occurrence, a trajectory the caller never gave.
        raise InvalidHandlerError(
            f"{handler} {site!r}: the site is reached more than once, so each "
            f"occurrence takes its own value under '{site}@<n>', not one value "
            f"under {site!r}"
        )
    return site


def condition_handler(
    observations: Mapping[object, object],
    *,
    score_instance: EffectInstanceId,
    result_validator: RuntimeValidator,
    weight_validator: RuntimeValidator = lambda _value: True,
    missing: MissingValuePolicy = MissingValuePolicy.FORWARD,
    extra: ExtraValuePolicy = ExtraValuePolicy.ERROR,
    answer_type: TypeExpr = ANSWER,
    key: str = "condition",
    at_run: Callable[[object, object], object] | None = None,
    unscored: Collection[object] = (),
    forwarded: Mapping[object, object] | None = None,
    explicit_occurrences: bool = False,
) -> RuntimeHandler:
    """Supply likelihood observations and emit their densities as Score.

    Unobserved sites forward to the next ``Random`` handler.  The explicit
    introduced Score row distinguishes likelihood observation from intervention
    and unscored replay.

    Parameters
    ----------
    observations
        The values to condition on, keyed by site.
    score_instance
        The lexical `Score` instance each observation's log density is
        sent to.
    result_validator
        Checks an observed value inhabits the request's result type.
    weight_validator
        Checks each log-density contribution.
    missing
        Whether a sample request at a site with no observation is
        forwarded outward or rejected.
    extra
        What to do, when the handled computation returns, with an
        observation at a site the computation never sampled.
    answer_type
        What the handler answers with.
    key
        Distinguishes this handler from others of the same name,
        entering its derived identity.
    at_run
        Given an observation and the site's sampleable, the value of the
        run being executed, for observations given once for every run of
        a call; ``None`` takes each observation as it is.
    unscored
        Sites whose observations are supplied without evaluating their
        density: each sends a zero to Score, so the site is still observed.
    forwarded
        Values a handler outside this one answers, keyed as
        ``observations`` are and read when a request arrives: a site with
        no observation here but a value there is forwarded outward even
        when ``missing`` rejects, since it is not missing. ``None`` gives
        none.
    explicit_occurrences
        Read an individual visit to a stacked site from a
        ``"<label>@<n>"`` key.

    Returns
    -------
    RuntimeHandler
        The attachment, ready to bind into a runtime environment.
    """
    silent = frozenset(unscored)
    outer: Mapping[object, object] = {} if forwarded is None else forwarded
    definition = _handler_def(
        "Random.condition",
        RANDOM,
        ((RANDOM_SAMPLE, ResumptionGrade.LINEAR),),
        key=key,
        input_type=answer_type,
        output_type=answer_type,
        introduced=EffectRow(
            entries=(RowEntry(instance=score_instance, effect=SCORE),)
        ),
        total=False,
        telescope=_generic_binders(answer_type=answer_type),
    )

    def make_context() -> RuntimeHandler:
        """Build a fresh per-installation handler.

        Returns
        -------
        RuntimeHandler
            A handler with its own state, so two installations of this
            declaration do not share it.
        """
        seen: set[object] = set()
        occurrences = SiteOccurrences()
        visit_counts: dict[str, int] | None = {} if explicit_occurrences else None

        def sample(
            request: RuntimeRequest,
            resume: Resumption,
            context: ClauseContext,
        ) -> object:
            """Answer a `Random.sample` request.

            Parameters
            ----------
            request
                The request being answered and its arguments.
            resume
                The continuation, invoked within the clause's declared grade.
            context
                Runtime services available to the clause.

            Returns
            -------
            object
                What the resumed computation produced, or a `Forward` when
                the site has no observation and ``missing`` forwards.

            Raises
            ------
            InvalidHandlerError
                If the request's site has no observation and ``missing``
                rejects, or the request does not carry a site and a
                sampleable.
            RuntimeTypeMismatch
                If the observed value does not inhabit the site's type.
            """
            site, sampleable = _site_and_sampleable(request, definition.name)
            occurrence = occurrences.at(site, request.iterations, "observation")
            given = _given(
                site, occurrence, observations, sampleable, "observation", visit_counts
            )
            if given is None:
                given_outside = (
                    _given(site, occurrence, outer, sampleable, "observation")
                    is not None
                )
                if missing is MissingValuePolicy.ERROR and not given_outside:
                    raise MissingSiteValue(
                        site
                        if occurrence == 0 or not isinstance(occurrence, int)
                        else f"{site}@{occurrence}"
                    )
                return Forward()
            key, value = given
            if isinstance(occurrence, tuple) and key == site:
                occurrences.record_extents(
                    site, occurrence, observations[site], sampleable
                )
            if at_run is not None:
                value = at_run(value, sampleable)
            _require(
                value,
                result_validator,
                request.core.result_type,
                f"observation {key!r}",
            )
            seen.add(key)
            weight = (
                _zero_weight(sampleable)
                if site in silent
                else _log_density(sampleable, value)
            )
            _emit_score(
                context,
                request,
                score_instance,
                weight,
                weight_validator,
                role="condition-score",
            )
            return TailResume(value=value)

        def finish(value: object, _context: ClauseContext) -> object:
            """Answer the handled computation's return.

            Parameters
            ----------
            value
                The value the handled computation returned.
            _context
                Runtime services, unused by this clause.

            Returns
            -------
            object
                The value, unchanged.

            Raises
            ------
            UnusedObservationsError
                If observations were supplied for sites the computation never
                sampled. Reported rather than ignored, since an unused
                observation usually means a site was renamed.
            InvalidHandlerError
                If a stacked site's value gives more occurrences along its
                occurrence axis than the run reached.
            """
            if extra is ExtraValuePolicy.ERROR:
                extras = set(observations) - seen
                if extras:
                    raise UnusedObservationsError(tuple(sorted(extras, key=repr)))
            occurrences.check_extents("observation")
            return value

        return RuntimeHandler(
            definition=definition,
            clauses={
                RANDOM_SAMPLE: RuntimeClause(
                    invoke=sample, result_validator=result_validator
                )
            },
            return_clause=finish,
            mutable_context=True,
        )

    prototype = make_context()
    prototype = prototype.with_(context_factory=make_context)
    return prototype


class ReplayPolicy(str, Enum):
    """Whether a replayed value is scored as well as clamped.

    ``CLAMP_AND_SCORE`` sends the replayed value's log density to a `Score`
    instance; ``CLAMP_NO_SCORE`` and ``INTERVENE`` replay it without scoring.
    """

    CLAMP_AND_SCORE = "clamp-and-score"
    CLAMP_NO_SCORE = "clamp-no-score"
    INTERVENE = "intervene"


def replay_handler(
    values: Mapping[object, object],
    *,
    result_validator: RuntimeValidator,
    policy: ReplayPolicy = ReplayPolicy.CLAMP_NO_SCORE,
    score_instance: EffectInstanceId | None = None,
    weight_validator: RuntimeValidator = lambda _value: True,
    extra: ExtraValuePolicy = ExtraValuePolicy.ERROR,
    answer_type: TypeExpr = ANSWER,
    key: str = "replay",
    type_validator: Callable[[TypeExpr], RuntimeValidator | None] = lambda _type: None,
    host_numbers: NumberDomain | None = None,
    at_run: Callable[[object, object], object] | None = None,
) -> RuntimeHandler:
    """Replay selected sites under an explicit scoring/intervention policy.

    A sample request at a site in ``values`` resumes with the recorded
    value; a request at any other site is forwarded to an outer handler.
    A site inside a loop takes its values from leading occurrence axes
    of the stacked value keyed by its label. Replay also accepts a
    value keyed ``"<site>@<n>"`` for the ``n``-th visit to the site,
    counted from zero. Repeated calls outside loops use these explicit
    keys. A value keyed by the site alone outside a loop replays a site
    reached once.

    Parameters
    ----------
    values
        The recorded value for each replayed site, keyed by site, or by
        site and occurrence as ``"<site>@<n>"``.
    result_validator
        Checks a replayed value inhabits the request's result type.
    policy
        Whether a replayed value is also scored: ``CLAMP_AND_SCORE`` sends
        its log density to ``score_instance``, while ``CLAMP_NO_SCORE``
        and ``INTERVENE`` replay it without scoring.
    score_instance
        The lexical `Score` instance replayed densities are sent to;
        required under ``CLAMP_AND_SCORE``.
    weight_validator
        Checks each log-density contribution.
    extra
        What to do, when the handled computation returns, with a recorded
        site the computation never sampled.
    answer_type
        What the handler answers with.
    key
        Distinguishes this handler from others of the same name,
        entering its derived identity.
    type_validator
        The validator for a closed type, or ``None`` where the runtime
        has none: each replayed value is checked against the type the
        request instantiates the site at, so a value of the wrong
        element type is refused where it enters, naming the site.
    host_numbers
        For values a host gives as host data, the run's numbers: each is
        converted by the site's type where it is replayed. ``None`` for
        values that are already the machine's.
    at_run
        Given a value and the site's sampleable, the value of the run being
        executed, for values given once for every run of a call; ``None``
        takes each value as it is.

    Returns
    -------
    RuntimeHandler
        The attachment, ready to bind into a runtime environment.

    Raises
    ------
    ValueError
        If ``policy`` is ``CLAMP_AND_SCORE`` and no ``score_instance`` is
        given.
    """
    if policy is ReplayPolicy.CLAMP_AND_SCORE and score_instance is None:
        raise ValueError("scored replay requires a Score effect instance")
    introduced = (
        EffectRow(entries=(RowEntry(instance=score_instance, effect=SCORE),))
        if score_instance is not None and policy is ReplayPolicy.CLAMP_AND_SCORE
        else EffectRow()
    )
    definition = _handler_def(
        f"Random.replay.{policy.value}",
        RANDOM,
        ((RANDOM_SAMPLE, ResumptionGrade.LINEAR),),
        key=key,
        input_type=answer_type,
        output_type=answer_type,
        introduced=introduced,
        total=False,
        telescope=_generic_binders(answer_type=answer_type),
    )

    def make_context() -> RuntimeHandler:
        """Build a fresh per-installation handler.

        Returns
        -------
        RuntimeHandler
            A handler with its own state, so two installations of this
            declaration do not share it.
        """
        seen: set[object] = set()
        occurrences = SiteOccurrences()
        visit_counts: dict[str, int] = {}

        def sample(
            request: RuntimeRequest,
            resume: Resumption,
            context: ClauseContext,
        ) -> object:
            """Answer a `Random.sample` request.

            Parameters
            ----------
            request
                The request being answered and its arguments.
            resume
                The continuation, invoked within the clause's declared grade.
            context
                Runtime services available to the clause.

            Returns
            -------
            object
                What the resumed computation produced, or a `Forward` when
                the site has no recorded value.

            Raises
            ------
            InvalidHandlerError
                If the request does not carry a site and a sampleable, the
                value is scored and the sampleable has no ``log_prob``, or
                one value keyed by the site alone is given for a site
                reached more than once.
            RuntimeTypeMismatch
                If the recorded value does not inhabit the site's type.
            """
            site, sampleable = _site_and_sampleable(request, definition.name)
            occurrence = occurrences.at(site, request.iterations, "replay")
            given = _given(site, occurrence, values, sampleable, "replay", visit_counts)
            if given is None:
                return Forward()
            site_key, value = given
            if isinstance(occurrence, tuple) and site_key == site:
                occurrences.record_extents(site, occurrence, values[site], sampleable)
            if at_run is not None:
                value = at_run(value, sampleable)
            if host_numbers is not None:
                value = machine_value(request.core.result_type, value, host_numbers)
            _require(
                value,
                result_validator,
                request.core.result_type,
                f"replay {site!r}",
            )
            site_type = request.core.result_type
            site_validator = type_validator(site_type)
            if site_validator is not None and not _accepts(site_validator, value):
                raise RuntimeTypeMismatch(
                    f"the value given for site {site!r}, {value!r}, does not "
                    f"inhabit the site's checked type {render_static(site_type)}"
                )
            seen.add(site_key)
            if policy is ReplayPolicy.CLAMP_AND_SCORE:
                assert score_instance is not None
                _emit_score(
                    context,
                    request,
                    score_instance,
                    _log_density(sampleable, value),
                    weight_validator,
                    role="replay-score",
                )
            return TailResume(value=value)

        def finish(value: object, _context: ClauseContext) -> object:
            """Answer the handled computation's return.

            Parameters
            ----------
            value
                The value the handled computation returned.
            _context
                Runtime services, unused by this clause.

            Returns
            -------
            object
                The value, unchanged.

            Raises
            ------
            InvalidHandlerError
                If recorded values remain unconsumed and the policy forbids it.
            """
            if extra is ExtraValuePolicy.ERROR:
                extras = set(values) - seen
                if extras:
                    rendered = ", ".join(
                        repr(item) for item in sorted(extras, key=repr)
                    )
                    raise InvalidHandlerError(f"unused replay values: {rendered}")
            occurrences.check_extents("replay")
            return value

        return RuntimeHandler(
            definition=definition,
            clauses={
                RANDOM_SAMPLE: RuntimeClause(
                    invoke=sample, result_validator=result_validator
                )
            },
            return_clause=finish,
            mutable_context=True,
        )

    prototype = make_context()
    prototype = prototype.with_(context_factory=make_context)
    return prototype


class TraceEvent(QiecModel):
    """One recorded request and the value produced for it.

    Addresses and identifiers compare by value. Host arguments and the
    result retain identity, including their tensor gradients.

    Parameters
    ----------
    address
        The request's dynamic key: its static site, address frames, and
        resumption path.
    instance
        The effect instance the request was performed on.
    operation
        The operation requested.
    arguments
        The evaluated value arguments.
    result
        The value produced for the request.
    mode
        How the value was produced, such as ``"forwarded"``.
    iterations
        The traversals and loops the request was performed in, as
        `RuntimeRequest.iterations` gives them.
    """

    address: tuple[str, tuple[tuple[str, str | int], ...], tuple[int, ...]] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    instance: EffectInstanceId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    operation: OperationId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    arguments: tuple[HeldValue, ...] = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    result: HeldValue = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    mode: str
    iterations: tuple[tuple[int, int], ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )


class TraceRecorder(QiecModel):
    """Ordered trace; repeated dynamic addresses remain observable as events.

    Parameters
    ----------
    events
        The recorded events, in order; empty to start.
    """

    events: list[TraceEvent] = dx.field(
        default_factory=list, opaque=True, extras=OPAQUE_BY_IDENTITY
    )

    def record(self, request: RuntimeRequest, result: object, *, mode: str) -> object:
        """Record one request and the value produced for it.

        Parameters
        ----------
        request
            The request being answered and its arguments.
        result
            The value produced for the request.
        mode
            How the value was produced.

        Returns
        -------
        object
            The value, unchanged, after recording. Returned so the caller can
            use this in place of the value it passed.
        """
        self.events.append(
            TraceEvent(
                address=request.address,
                instance=request.instance,
                operation=request.operation,
                arguments=request.arguments,
                result=result,
                mode=mode,
                iterations=request.iterations,
            )
        )
        return result


def trace_handler(
    effect: EffectRef,
    operations: Iterable[OperationId],
    recorder: TraceRecorder,
    *,
    validators: Mapping[OperationId, RuntimeValidator],
    answer_type: TypeExpr = ANSWER,
    key: str = "trace",
) -> RuntimeHandler:
    """Observe forwarded operation replies without interpreting the effect.

    Parameters
    ----------
    effect
        The interface whose operations are recorded.
    operations
        Which operations to record.
    recorder
        Receives each recorded request.
    validators
        Per-operation result validators.
    answer_type
        What the handler answers with.
    key
        Distinguishes this handler from others of the same name,
        entering its derived identity.

    Returns
    -------
    RuntimeHandler
        The attachment, ready to bind into a runtime environment.
    """
    operation_tuple = tuple(operations)
    definition = _handler_def(
        f"{effect.name}.trace",
        effect,
        tuple((operation, ResumptionGrade.AFFINE) for operation in operation_tuple),
        key=key,
        input_type=answer_type,
        output_type=answer_type,
        total=False,
        telescope=_generic_binders(answer_type=answer_type),
    )

    def make_clause(operation: OperationId):
        """Build the clause implementing one operation.

        Parameters
        ----------
        operation
            The operation this clause is being built for.

        Returns
        -------
        RuntimeClause
            The clause and its result validator.

        Raises
        ------
        ValueError
            If the operation has no validator among those supplied.
        """

        def clause(
            request: RuntimeRequest,
            _resume: Resumption,
            _context: ClauseContext,
        ) -> object:
            """Answer the request this clause covers.

            Parameters
            ----------
            request
                The request being answered and its arguments.
            _resume
                The continuation, which this clause does not invoke.
            _context
                Runtime services, unused by this clause.

            Returns
            -------
            object
                A `Forward` whose response hook records the outer
                handler's reply.
            """
            return Forward(
                on_response=lambda result: recorder.record(
                    request, result, mode="forwarded"
                )
            )

        try:
            validator = validators[operation]
        except KeyError as error:
            raise ValueError(
                f"trace handler needs a validator for {operation}"
            ) from error

        def checked_clause(
            request: RuntimeRequest,
            resume: Resumption,
            context: ClauseContext,
        ) -> object:
            """Answer the request, validating the resumed value.

            Parameters
            ----------
            request
                The request being answered and its arguments.
            resume
                The continuation, invoked within the clause's declared grade.
            context
                Runtime services available to the clause.

            Returns
            -------
            object
                A `Forward` whose response hook validates the outer
                handler's reply before recording it.
            """
            answer = clause(request, resume, context)
            assert isinstance(answer, Forward)
            hook = answer.on_response

            def validate_and_record(result: object) -> object:
                """Check a produced value and record it.

                Parameters
                ----------
                result
                    The value produced for the request.

                Returns
                -------
                object
                    The value, unchanged, so the caller can use this in
                    place of what it passed.

                Raises
                ------
                RuntimeTypeMismatch
                    If the value does not inhabit the operation's result
                    type.
                """
                _require(
                    result,
                    validator,
                    request.core.result_type,
                    f"traced result of {request.operation}",
                )
                assert hook is not None
                return hook(result)

            return Forward(on_response=validate_and_record)

        return RuntimeClause(invoke=checked_clause, result_validator=validator)

    return RuntimeHandler(
        definition=definition,
        clauses={operation: make_clause(operation) for operation in operation_tuple},
    )


class StateCell(QiecModel):
    """The mutable cell owned by one installed State handler.

    The one-element container retains identity through record updates.

    Parameters
    ----------
    contents
        A one-element list holding the current state. The ``value``
        property reads it.
    """

    contents: list[HeldValue] = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)

    @dx.model_validator()
    def _validate_cell(self) -> None:
        """Require one stored state.

        Raises
        ------
        ValueError
            If the cell does not hold exactly one value.
        """
        if len(self.contents) != 1:
            raise ValueError("a state cell needs exactly one value")

    @property
    def value(self) -> HeldValue:
        """The current state.

        Returns
        -------
        HeldValue
            The value held by this installation.
        """
        return self.contents[0]


def state_handler(
    initial: object,
    state_validator: RuntimeValidator,
    *,
    state_type: TypeExpr = STATE,
    expose_final: bool = False,
    answer_type: TypeExpr = ANSWER,
    answer_validator: RuntimeValidator = lambda _value: True,
    key: str = "state",
) -> tuple[RuntimeHandler, StateCell]:
    """Interpret lexical State.get/put with a nonduplicable mutable cell.

    Parameters
    ----------
    initial
        The state before any operation.
    state_validator
        Checks the initial state, each value put, and each value got.
    state_type
        The type of the handler's state.
    expose_final
        Whether the final state is returned alongside the answer.
    answer_type
        What the handler answers with.
    answer_validator
        Checks the handled computation's answer.
    key
        Distinguishes this handler from others of the same name,
        entering its derived identity.

    Returns
    -------
    tuple[RuntimeHandler, StateCell]
        The attachment, ready to bind into a runtime environment, and
        the cell each installation publishes its final state into when
        its computation completes.

    Raises
    ------
    RuntimeTypeMismatch
        If ``initial`` does not inhabit ``state_type``.
    """
    _require(initial, state_validator, state_type, "initial state")
    cell = StateCell(contents=[initial])
    effect = state_effect(state_type)
    definition = _handler_def(
        "State.run",
        effect,
        (
            (STATE_GET, ResumptionGrade.LINEAR),
            (STATE_PUT, ResumptionGrade.LINEAR),
        ),
        key=key,
        input_type=answer_type,
        output_type=(
            TypeApplication(
                constructor=STATE_RESULT_CONSTRUCTOR,
                arguments=(answer_type, state_type),
            )
            if expose_final
            else answer_type
        ),
        telescope=_generic_binders(
            answer_type=answer_type,
            state_type=state_type,
        ),
    )

    def make_context() -> RuntimeHandler:
        """Build a fresh per-installation handler.

        Returns
        -------
        RuntimeHandler
            A handler with its own state, so two installations of this
            declaration do not share it.
        """
        local = StateCell(contents=[initial])

        def get(
            request: RuntimeRequest,
            resume: Resumption,
            _context: ClauseContext,
        ) -> object:
            """Answer a `State.get` request with the current state.

            Parameters
            ----------
            request
                The request being answered and its arguments.
            resume
                The continuation, invoked within the clause's declared grade.
            _context
                Runtime services, unused by this clause.

            Returns
            -------
            object
                What the resumed computation produced.

            Raises
            ------
            InvalidHandlerError
                If the request carries any argument.
            """
            _expect_arguments(request, 0, definition.name)
            return TailResume(value=local.value)

        def put(
            request: RuntimeRequest,
            resume: Resumption,
            _context: ClauseContext,
        ) -> object:
            """Answer a `State.put` request by replacing the state.

            Parameters
            ----------
            request
                The request being answered and its arguments.
            resume
                The continuation, invoked within the clause's declared grade.
            _context
                Runtime services, unused by this clause.

            Returns
            -------
            object
                What the resumed computation produced.

            Raises
            ------
            InvalidHandlerError
                If the request does not carry exactly one argument.
            RuntimeTypeMismatch
                If the new state does not inhabit ``state_type``.
            """
            (new_value,) = _expect_arguments(request, 1, definition.name)
            _require(new_value, state_validator, state_type, "state update")
            local.contents[0] = new_value
            return TailResume(value=None)

        def finish(value: object, _context: ClauseContext) -> object:
            """Answer the handled computation's return.

            Parameters
            ----------
            value
                The value the handled computation returned.
            _context
                Runtime services, unused by this clause.

            Returns
            -------
            object
                The value paired with the final state when
                ``expose_final`` is set, else the value alone.
            """
            return (value, local.value) if expose_final else value

        def publish() -> None:
            """Copy this installation's final state to the shared cell."""
            cell.contents[0] = local.value

        return RuntimeHandler(
            definition=definition,
            clauses={
                STATE_GET: RuntimeClause(invoke=get, result_validator=state_validator),
                STATE_PUT: RuntimeClause(invoke=put, result_validator=_unit),
            },
            return_clause=finish,
            input_validator=answer_validator,
            output_validator=(
                _pair_of(answer_validator, state_validator)
                if expose_final
                else answer_validator
            ),
            mutable_context=True,
            on_exit=publish,
        )

    prototype = make_context()
    prototype = prototype.with_(context_factory=make_context)
    return prototype, cell


class Aborted(QiecModel):
    """The default answer of an abort handler, wrapping the abort payload.

    The host payload retains its identity.

    Parameters
    ----------
    error
        The payload the computation aborted with.
    """

    error: HeldValue = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)


def abort_handler(
    *,
    on_abort: Callable[[object], object] = lambda error: Aborted(error=error),
    result_validator: RuntimeValidator = lambda _value: True,
    error_type: TypeExpr = PAYLOAD,
    input_type: TypeExpr = ANSWER,
    output_type: TypeExpr = ANSWER,
    output_validator: RuntimeValidator = lambda _value: True,
    duplicable_context: bool = False,
    key: str = "abort",
) -> RuntimeHandler:
    """Handle Abort.abort without resuming the discarded continuation.

    Parameters
    ----------
    on_abort
        Receives the payload when the computation aborts and supplies
        the handler's answer; wraps it in `Aborted` by default.
    result_validator
        The abort operation's result validator; never exercised, since
        the clause does not resume.
    error_type
        The payload type an abort carries.
    input_type
        What the handled computation returns.
    output_type
        What the handler answers with.
    output_validator
        Checks the handler's answer.
    duplicable_context
        Whether the handler's own state may be copied for a
        multi-shot resumption. Asserted rather than inferred: copying a
        handler owning mutable state would let two shots share it.
    key
        Distinguishes this handler from others of the same name,
        entering its derived identity.

    Returns
    -------
    RuntimeHandler
        The attachment, ready to bind into a runtime environment.
    """
    effect = abort_effect(error_type)
    definition = _handler_def(
        "Abort.run",
        effect,
        ((ABORT_ABORT, ResumptionGrade.ZERO),),
        key=key,
        input_type=input_type,
        output_type=output_type,
        telescope=tuple(
            dict.fromkeys(
                (
                    *_generic_binders(answer_type=input_type),
                    *_generic_binders(answer_type=output_type),
                    *_generic_binders(error_type=error_type),
                )
            )
        ),
    )

    def abort(
        request: RuntimeRequest,
        _resume: Resumption,
        _context: ClauseContext,
    ) -> object:
        """Answer an abort request without resuming.

        Parameters
        ----------
        request
            The request being answered and its arguments.
        _resume
            The continuation, which this clause does not invoke.
        _context
            Runtime services, unused by this clause.

        Returns
        -------
        object
            What ``on_abort`` makes of the payload; the continuation is
            discarded.

        Raises
        ------
        InvalidHandlerError
            If the request does not carry exactly one argument.
        """
        (error,) = _expect_arguments(request, 1, definition.name)
        return on_abort(error)

    return RuntimeHandler(
        definition=definition,
        clauses={
            ABORT_ABORT: RuntimeClause(invoke=abort, result_validator=result_validator)
        },
        output_validator=output_validator,
        duplicable_context=duplicable_context,
    )


def choose_handler(
    choice_validator: RuntimeValidator,
    *,
    combine: Callable[[list[object]], object] | None = None,
    combine_validator: RuntimeValidator | None = None,
    answer_type: TypeExpr = ANSWER,
    answer_validator: RuntimeValidator = lambda _value: True,
    key: str = "choose",
) -> RuntimeHandler:
    """Enumerate finite choices using an unrestricted deep resumption.

    Parameters
    ----------
    choice_validator
        Checks each alternative resumed with.
    combine
        Folds the per-alternative results into the handler's answer;
        ``None`` concatenates them, the return clause having wrapped each
        answer in a one-element tuple.
    combine_validator
        Checks the combined answer; required with a custom ``combine``,
        and otherwise a tuple of ``answer_validator`` values.
    answer_type
        What the handled computation returns; the handler answers with
        ``ChoiceResults`` of it.
    answer_validator
        Checks the handled computation's answer.
    key
        Distinguishes this handler from others of the same name,
        entering its derived identity.

    Returns
    -------
    RuntimeHandler
        The attachment, ready to bind into a runtime environment.

    Raises
    ------
    ValueError
        If ``combine`` is given without ``combine_validator``.
    """
    if combine is not None and combine_validator is None:
        raise ValueError("a custom Choose combine needs an output validator")
    definition = _handler_def(
        "Choose.enumerate",
        CHOOSE,
        ((CHOOSE_CHOOSE, ResumptionGrade.UNRESTRICTED),),
        key=key,
        input_type=answer_type,
        output_type=TypeApplication(
            constructor=CHOICE_RESULTS_CONSTRUCTOR, arguments=(answer_type,)
        ),
        telescope=_generic_binders(answer_type=answer_type),
    )

    def choose(
        request: RuntimeRequest,
        resume: Resumption,
        _context: ClauseContext,
    ) -> object:
        """Answer a choice request, resuming once per alternative.

        Parameters
        ----------
        request
            The request being answered and its arguments.
        resume
            The continuation, invoked within the clause's declared grade.
        _context
            Runtime services, unused by this clause.

        Returns
        -------
        object
            The combined result over every alternative.

        Raises
        ------
        InvalidHandlerError
            If the request does not carry exactly one argument, the
            alternatives are a string, bytes, or not iterable, or, under
            the default combination, the return clause's results are not
            tuples.
        """
        (alternatives,) = _expect_arguments(request, 1, definition.name)
        if isinstance(alternatives, (str, bytes)):
            raise InvalidHandlerError("Choose alternatives must be a finite collection")
        try:
            options = tuple(alternatives)  # type: ignore[arg-type]
        except TypeError as error:
            raise InvalidHandlerError("Choose alternatives must be iterable") from error
        results = [resume(option) for option in options]
        if combine is not None:
            return combine(results)
        flattened: list[object] = []
        for result in results:
            if not isinstance(result, tuple):
                raise InvalidHandlerError(
                    "the default Choose handler expects its deep return clause "
                    "to produce tuples"
                )
            flattened.extend(result)
        return tuple(flattened)

    return RuntimeHandler(
        definition=definition,
        clauses={
            CHOOSE_CHOOSE: RuntimeClause(
                invoke=choose, result_validator=choice_validator
            )
        },
        return_clause=lambda value, _context: (value,),
        input_validator=answer_validator,
        output_validator=(
            combine_validator
            if combine_validator is not None
            else _tuple_of(answer_validator)
        ),
        duplicable_context=True,
    )


def search_handler(
    definition: HandlerDef,
    operation: OperationId,
    *,
    semantics: SemiringSum,
    alternative_validator: RuntimeValidator,
) -> RuntimeHandler:
    """Enumerate a tensor of alternatives, summing the shots' weights.

    The handled computation answers with a unit paired with the weight
    a collecting handler inside it accumulated, which the return clause
    reduces to that weight with the count one. The clause resumes once
    per entry of the tensor it is asked to choose from and answers the
    semiring sum of the weights the resumptions answer with the sum of
    their counts, so an empty choice contributes the zero and the count
    zero; a resumption's answer is itself such a pair when the
    continuation chooses again, and both sums are associative and
    commutative, so the nesting does not matter. The answer is the sum
    over the completed derivations and their number.

    Parameters
    ----------
    definition
        The module's declaration of the handler, whose one clause
        handles the choosing operation with an unrestricted resumption.
    operation
        The choosing operation.
    semantics
        The semiring the shots are summed in.
    alternative_validator
        Checks the value each resumption carries.

    Returns
    -------
    RuntimeHandler
        The attachment.

    Raises
    ------
    MissingLaw
        If the semiring does not establish the laws of `SUM_LAWS`.
    """
    semiring = semantics.semiring
    semiring.require(semantics.laws, f"search {definition.name!r}")

    def choose(
        request: RuntimeRequest,
        resume: Resumption,
        context: ClauseContext,
    ) -> object:
        """Answer a choice by resuming once per alternative.

        Parameters
        ----------
        request
            The request being answered and its arguments.
        resume
            The continuation, resumed once per alternative.
        context
            Runtime services, which hold the run's numbers.

        Returns
        -------
        object
            The semiring sum of the shots' weights and the sum of their
            counts.

        Raises
        ------
        InvalidHandlerError
            If the request does not carry one tensor of alternatives, or
            a shot does not answer a weight and a count.
        """
        (alternatives,) = _expect_arguments(request, 1, definition.name)
        if isinstance(alternatives, torch.Tensor) and alternatives.dim() > 0:
            options: tuple[object, ...] = tuple(alternatives.unbind(0))
        elif isinstance(alternatives, tuple):
            options = alternatives
        else:
            raise InvalidHandlerError("a search chooses among the entries of a tensor")
        numbers = context.attachments.numbers
        shots = [resume(alternative) for alternative in options]
        weights: list[torch.Tensor] = []
        count = numbers.number("integer", 0)
        for shot in shots:
            if (
                not isinstance(shot, tuple)
                or len(shot) != 2
                or not isinstance(shot[0], torch.Tensor)
                or not isinstance(shot[1], torch.Tensor)
                or shot[1].dtype != torch.int64
            ):
                raise InvalidHandlerError(
                    "a search's shot answers its weight and its count"
                )
            weights.append(shot[0])
            count = count + shot[1]
        return (semiring.plus(weights, numbers), count)

    def finish(value: object, context: ClauseContext) -> object:
        """Reduce the handled computation's answer to its weight and count.

        Parameters
        ----------
        value
            The value paired with its accumulated weight.
        context
            Runtime services, which hold the run's numbers.

        Returns
        -------
        object
            The weight, with the count one.

        Raises
        ------
        InvalidHandlerError
            If the answer is not a value paired with its weight.
        """
        if not isinstance(value, tuple) or len(value) != 2:
            raise InvalidHandlerError(
                "a search expects the handled computation to answer with a value "
                "and its accumulated weight"
            )
        return (value[1], context.attachments.numbers.number("integer", 1))

    return RuntimeHandler(
        definition=definition,
        clauses={
            operation: RuntimeClause(
                invoke=choose, result_validator=alternative_validator
            )
        },
        return_clause=finish,
        duplicable_context=True,
    )


SETTLED_QUANTITY = "the weight of the goal, the least solution of the rule equations"
"""The quantity a settled deduction's value approximates."""


def settlement_contract(
    semantics: Settlement, on_failure: FailurePolicy
) -> AccuracyContract:
    """The contract a settled value is held to.

    Parameters
    ----------
    semantics
        The settlement, whose semiring fixes the metric.
    on_failure
        What a stop by a control does.

    Returns
    -------
    AccuracyContract
        The exact value of `SETTLED_QUANTITY` in ``float64``, measured
        in log weights for log weights and linearly otherwise.
    """
    log = semantics.semiring.log_weights
    return AccuracyContract(
        numerics=Numerics(dtype="float64", domain="log" if log else "linear"),
        target=Target(
            quantity=SETTLED_QUANTITY,
            metric=AbsoluteLogError() if log else AbsoluteError(),
        ),
        on_failure=on_failure,
    )


def settlement_report(
    contract: AccuracyContract, certified: bool, residual: float
) -> AccuracyReport:
    """The report of one stop of an iteration.

    Parameters
    ----------
    contract
        The contract the value is held to.
    certified
        Whether the stop certifies the value.
    residual
        The largest difference of the last two iterates.

    Returns
    -------
    AccuracyReport
        A completed method's exact value when certified; otherwise a stop
        at the ``tolerance`` control with the residual as its diagnostic,
        which guarantees nothing and so fails the guarantee.
    """
    stop: StopReason = (
        Completed()
        if certified
        else ControlReached(control="tolerance", value=Rational.of(residual))
    )
    attainment = Attainment(
        guarantee=attained_guarantee(stop, Exact(), None),
        metric=contract.target.metric,
    )
    return AccuracyReport(
        attainment=attainment,
        stop=stop,
        unmet=unmet_fields(contract, attainment, ()),
    )


def _settlement_trace(
    definition: HandlerDef,
    request: RuntimeRequest,
    semantics: Settlement,
    contract: AccuracyContract,
    report: AccuracyReport,
    residual: float,
) -> dict[str, object]:
    """Describe the actual settlement before applying its failure policy.

    Parameters
    ----------
    definition, request
        The installed handler and the stop request that reached it.
    semantics
        The checked semiring and carrier of the returned value.
    contract, report
        The requested accuracy and the established or unestablished stop.
    residual
        The reported difference of the last two iterates.

    Returns
    -------
    dict of str to object
        The nominal request, its residual and its portable accuracy report.
    """
    from quivers.qiec.serialization import dumps

    address = request.address
    return {
        "handler": str(definition.id),
        "operation": str(request.operation),
        "instance": str(request.instance),
        "site": address[0],
        "address": address,
        "semiring": dumps(semantics.semiring),
        "certified": isinstance(report.stop, Completed),
        "iterate_residual": residual if isfinite(residual) else str(residual),
        "contract": dumps(contract),
        "report": dumps(report),
    }


def settlement_handler(
    definition: HandlerDef,
    operation: OperationId,
    *,
    semantics: Settlement,
    on_failure: FailurePolicy = FailurePolicy.REFUSE,
    reports: list[AccuracyReport] | None = None,
) -> RuntimeHandler:
    """Answer the stop of an iteration with its value only when certified.

    Parameters
    ----------
    definition
        The module's declaration, whose one clause handles the stopping
        operation and resumes once.
    operation
        The operation, carrying the value, whether the stop certifies
        it, and the residual of the last two iterates.
    semantics
        The settlement.
    on_failure
        `FailurePolicy.REFUSE` raises on a stop by a control;
        `FailurePolicy.RETURN_UNESTABLISHED` records its report in
        ``reports`` and resumes with the value, which the caller then
        holds as unestablished.
    reports
        Where an unestablished stop's report goes; needed for
        `FailurePolicy.RETURN_UNESTABLISHED`.

    Returns
    -------
    RuntimeHandler
        The attachment.

    Raises
    ------
    ValueError
        If the policy returns unestablished values and there is nowhere
        to record their reports.
    """
    if on_failure is FailurePolicy.RETURN_UNESTABLISHED and reports is None:
        raise ValueError(
            f"settlement {definition.name!r} returns unestablished values and "
            "needs a list for their reports"
        )
    contract = settlement_contract(semantics, on_failure)

    def stop(
        request: RuntimeRequest,
        _resume: Resumption,
        context: ClauseContext,
    ) -> object:
        """Answer a stop.

        Parameters
        ----------
        request
            The request, carrying the value, the certificate and the
            residual.
        _resume
            The continuation, resumed through the tail.
        context
            The optional trace observer for the reached stop.

        Returns
        -------
        object
            A tail resumption with the value.

        Raises
        ------
        InvalidHandlerError
            If the request does not carry a value, a truth value and a
            number.
        ContractNotMet
            If the stop is by a control and the policy refuses.
        """
        value, certified, residual = _expect_arguments(request, 3, definition.name)
        if (
            not isinstance(residual, torch.Tensor)
            or residual.dim() != 0
            or not residual.is_floating_point()
        ):
            raise InvalidHandlerError(
                "a stop carries its value, whether it is certified, and its residual"
            )
        try:
            established = decide(certified, "a settlement's certificate")
        except TypeError as error:
            raise InvalidHandlerError(
                "a stop carries its value, whether it is certified, and its residual"
            ) from error
        distance = host_real(residual, "a settlement's residual")
        report = settlement_report(contract, established, distance)
        context.emit_trace(
            "deduction.settlement",
            lambda: _settlement_trace(
                definition, request, semantics, contract, report, distance
            ),
        )
        settled = settle(contract, value, report)
        if isinstance(settled, Unestablished):
            assert reports is not None
            reports.append(report)
        return TailResume(value=value)

    return RuntimeHandler(
        definition=definition,
        clauses={
            operation: RuntimeClause(invoke=stop, result_validator=lambda _: True)
        },
    )


class WeightAccumulator(QiecModel):
    """Mutable result owned by one installed Weight handler.

    The one-element state cell and contribution list retain identity.

    Parameters
    ----------
    contents
        A one-element list holding the running total, starting at the
        handler's identity. The ``total`` property reads its value.
    contributions
        Every contribution in the order it was added.
    """

    contents: list[HeldValue] = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    contributions: list[HeldValue] = dx.field(
        default_factory=list, opaque=True, extras=OPAQUE_BY_IDENTITY
    )

    @dx.model_validator()
    def _validate_cell(self) -> None:
        """Require one stored total.

        Raises
        ------
        ValueError
            If the cell does not hold exactly one value.
        """
        if len(self.contents) != 1:
            raise ValueError("a weight accumulator needs exactly one total")

    @property
    def total(self) -> HeldValue:
        """The accumulated total.

        Returns
        -------
        HeldValue
            The current value of the owned state cell.
        """
        return self.contents[0]


def weight_handler(
    identity: object,
    combine: Callable[[object, object], object],
    weight_validator: RuntimeValidator,
    *,
    weight_type: TypeExpr = K,
    expose_total: bool = True,
    answer_type: TypeExpr = ANSWER,
    answer_validator: RuntimeValidator = lambda _value: True,
    total_validator: RuntimeValidator | None = None,
    forkable: bool = False,
    key: str = "weight",
) -> tuple[RuntimeHandler, WeightAccumulator]:
    """Accumulate values in a caller-supplied semiring multiplication.

    Parameters
    ----------
    identity
        The accumulator's value before any contribution.
    combine
        Folds a contribution into the running total.
    weight_validator
        Checks an individual weight contribution.
    weight_type
        The type of an individual weight.
    expose_total
        Whether the accumulated total is returned alongside the
        answer, rather than kept internal.
    answer_type
        What the handler answers with.
    answer_validator
        Checks the handled computation's answer.
    total_validator
        Checks the accumulated total; ``weight_validator`` when omitted.
    forkable
        Whether an unrestricted resumption may capture an installation:
        each shot then continues from its own copy of the total so far,
        which is what a search inside the scope needs.
    key
        Distinguishes this handler from others of the same name,
        entering its derived identity.

    Returns
    -------
    tuple[RuntimeHandler, WeightAccumulator]
        The attachment, ready to bind into a runtime environment, and
        the accumulator each installation publishes into when its
        computation completes.
    """
    accumulator = WeightAccumulator(contents=[identity])
    checked_total = total_validator or weight_validator
    effect = weight_effect(weight_type)
    definition = _handler_def(
        "Weight.accumulate",
        effect,
        ((WEIGHT_ADD, ResumptionGrade.LINEAR),),
        key=key,
        input_type=answer_type,
        output_type=(
            TypeApplication(
                constructor=WEIGHTED_RESULT_CONSTRUCTOR,
                arguments=(answer_type, weight_type),
            )
            if expose_total
            else answer_type
        ),
        telescope=_generic_binders(
            answer_type=answer_type,
            weight_type=weight_type,
        ),
    )

    def make_context(seed: WeightAccumulator | None = None) -> RuntimeHandler:
        """Build a fresh per-installation handler.

        Parameters
        ----------
        seed : WeightAccumulator | None
            The state a fork continues from; ``None`` starts at the
            identity.

        Returns
        -------
        RuntimeHandler
            A handler with its own state, so two installations of this
            declaration do not share it.
        """
        local = (
            WeightAccumulator(contents=[identity])
            if seed is None
            else WeightAccumulator(
                contents=[seed.total], contributions=list(seed.contributions)
            )
        )

        def add(
            request: RuntimeRequest,
            resume: Resumption,
            _context: ClauseContext,
        ) -> object:
            """Answer a `Score.add` request by accumulating the weight.

            Parameters
            ----------
            request
                The request being answered and its arguments.
            resume
                The continuation, invoked within the clause's declared grade.
            _context
                Runtime services, unused by this clause.

            Returns
            -------
            object
                A tail resumption with the unit answer, so the scope
                continues on the machine's stack and a search inside it
                may resume any number of times.

            Raises
            ------
            InvalidHandlerError
                If the request does not carry exactly one argument.
            RuntimeTypeMismatch
                If the contribution does not inhabit the weight type.
            """
            del resume
            (weight,) = _expect_arguments(request, 1, definition.name)
            _require(weight, weight_validator, weight_type, "semiring weight")
            local.contributions.append(weight)
            local.contents[0] = combine(local.total, weight)
            return TailResume(value=None)

        def finish(value: object, _context: ClauseContext) -> object:
            """Answer the handled computation's return.

            Parameters
            ----------
            value
                The value the handled computation returned.
            _context
                Runtime services, unused by this clause.

            Returns
            -------
            object
                The value paired with the accumulated total when
                ``expose_total`` is set, else the value alone.
            """
            return (value, local.total) if expose_total else value

        def publish() -> None:
            """Copy this installation's total and contributions to the accumulator."""
            accumulator.contents[0] = local.total
            accumulator.contributions[:] = local.contributions

        def fork(_handler: RuntimeHandler) -> RuntimeHandler:
            """Copy this installation for another shot.

            Parameters
            ----------
            _handler : RuntimeHandler
                The installation forked, which is this one.

            Returns
            -------
            RuntimeHandler
                An installation continuing from the same total.
            """
            return make_context(local)

        return RuntimeHandler(
            definition=definition,
            clauses={WEIGHT_ADD: RuntimeClause(invoke=add, result_validator=_unit)},
            return_clause=finish,
            input_validator=answer_validator,
            output_validator=(
                _pair_of(answer_validator, checked_total)
                if expose_total
                else answer_validator
            ),
            mutable_context=True,
            duplicable_context=forkable,
            fork_context=fork if forkable else None,
            on_exit=publish,
        )

    prototype = make_context()
    prototype = prototype.with_(context_factory=make_context)
    return prototype, accumulator


def draw_scoring_handler(
    *,
    score_instance: EffectInstanceId,
    result_validator: RuntimeValidator,
    weight_validator: RuntimeValidator = lambda _value: True,
    draw: Callable[[object, object, RuntimeRequest], object] | None = None,
    answer_type: TypeExpr = ANSWER,
    key: str = "draw-scoring",
) -> RuntimeHandler:
    """Interpret ``Random.sample`` by drawing once and scoring the draw.

    The draw's log density under its own sampleable is sent to a `Score`
    instance, so a run whose latent sites are drawn accumulates the joint
    density of the draw, which is what a trace of the run reports.

    Parameters
    ----------
    score_instance
        The lexical `Score` instance each draw's log density is sent to.
    result_validator
        Checks the value a resumption carries inhabits the operation's
        result type.
    weight_validator
        Checks each log-density contribution.
    draw
        Supplies the drawn value, given the site, the sampleable, and
        the request. None uses the sampleable's own sampling interface.
    answer_type
        What the handler answers with.
    key
        Distinguishes this handler from others of the same name,
        entering its derived identity.

    Returns
    -------
    RuntimeHandler
        The attachment, ready to bind into a runtime environment.
    """
    definition = _handler_def(
        "Random.draw-scoring",
        RANDOM,
        ((RANDOM_SAMPLE, ResumptionGrade.LINEAR),),
        key=key,
        input_type=answer_type,
        output_type=answer_type,
        introduced=EffectRow(
            entries=(RowEntry(instance=score_instance, effect=SCORE),)
        ),
        telescope=_generic_binders(answer_type=answer_type),
    )

    def sample(
        request: RuntimeRequest,
        resume: Resumption,
        context: ClauseContext,
    ) -> object:
        """Answer a `Random.sample` request by drawing and scoring.

        Parameters
        ----------
        request
            The request being answered and its arguments.
        resume
            The continuation, invoked within the clause's declared grade.
        context
            Runtime services available to the clause.

        Returns
        -------
        object
            What the resumed computation produced.

        Raises
        ------
        InvalidHandlerError
            If the request does not carry a site and a sampleable, or the
            sampleable offers no sampling or scoring interface.
        """
        site, sampleable = _site_and_sampleable(request, definition.name)
        value = (
            draw(site, sampleable, request)
            if draw is not None
            else _default_draw(sampleable, context.attachments.distributions)
        )
        _emit_score(
            context,
            request,
            score_instance,
            _log_density(sampleable, value),
            weight_validator,
            role="draw-score",
        )
        return TailResume(value=value)

    return RuntimeHandler(
        definition=definition,
        clauses={
            RANDOM_SAMPLE: RuntimeClause(
                invoke=sample, result_validator=result_validator
            )
        },
    )


def intervene_handler(
    values: Mapping[object, object],
    *,
    result_validator: RuntimeValidator,
    on_intervene: Callable[[RuntimeRequest, object], None] | None = None,
    answer_type: TypeExpr = ANSWER,
    key: str = "intervene",
    at_run: Callable[[object, object], object] | None = None,
) -> RuntimeHandler:
    """Fix selected sites to given values without scoring them.

    An intervened site's distribution is replaced by a point mass, so it
    contributes nothing to the joint; sites without a value forward.

    Parameters
    ----------
    values
        The value for each intervened site, keyed by site, or by site and
        occurrence as ``"<site>@<n>"`` for a site reached more than once.
    result_validator
        Checks an intervened value inhabits the request's result type.
    on_intervene
        Called with the request and the value fixed for it, so a caller
        can mark the site as deterministic.
    answer_type
        What the handler answers with.
    key
        Distinguishes this handler from others of the same name,
        entering its derived identity.
    at_run
        Given a value and the site's sampleable, the value of the run being
        executed, for values given once for every run of a call; ``None``
        takes each value as it is.

    Returns
    -------
    RuntimeHandler
        The attachment, ready to bind into a runtime environment.
    """
    definition = _handler_def(
        "Random.intervene",
        RANDOM,
        ((RANDOM_SAMPLE, ResumptionGrade.LINEAR),),
        key=key,
        input_type=answer_type,
        output_type=answer_type,
        total=False,
        telescope=_generic_binders(answer_type=answer_type),
    )

    def make_context() -> RuntimeHandler:
        """Build a fresh per-installation handler.

        Returns
        -------
        RuntimeHandler
            A handler counting its own occurrences of each site.
        """
        occurrences = SiteOccurrences()

        def sample(
            request: RuntimeRequest,
            resume: Resumption,
            _context: ClauseContext,
        ) -> object:
            """Answer a `Random.sample` request with the intervened value.

            Parameters
            ----------
            request
                The request being answered and its arguments.
            resume
                The continuation, invoked within the clause's declared grade.
            _context
                Runtime services, unused by this clause.

            Returns
            -------
            object
                What the resumed computation produced, or a `Forward` when
                the site is not intervened.

            Raises
            ------
            InvalidHandlerError
                If the request does not carry a site and a sampleable, or
                one value keyed by the site alone is given for a site
                reached more than once.
            RuntimeTypeMismatch
                If the value does not inhabit the site's type.
            """
            site, sampleable = _site_and_sampleable(request, definition.name)
            occurrence = occurrences.at(site, request.iterations, "intervention")
            given = _given(site, occurrence, values, sampleable, "intervention")
            if given is None:
                return Forward()
            key, value = given
            if at_run is not None:
                value = at_run(value, sampleable)
            _require(
                value,
                result_validator,
                request.core.result_type,
                f"intervention {key!r}",
            )
            if on_intervene is not None:
                on_intervene(request, value)
            return TailResume(value=value)

        return RuntimeHandler(
            definition=definition,
            clauses={
                RANDOM_SAMPLE: RuntimeClause(
                    invoke=sample, result_validator=result_validator
                )
            },
            mutable_context=True,
        )

    prototype = make_context()
    return prototype.with_(context_factory=make_context)


def reweight_handler(
    transform: Callable[[object], object],
    *,
    score_instance: EffectInstanceId,
    weight_validator: RuntimeValidator = lambda _value: True,
    answer_type: TypeExpr = ANSWER,
    key: str = "reweight",
) -> RuntimeHandler:
    """Transform every ``Score.add`` contribution before passing it outward.

    Scaling and masking are transformers: each contribution arriving at
    the handler is replaced by its image and sent to the same instance's
    outer handler, with the provenance of the site it came from kept.

    Parameters
    ----------
    transform
        The map applied to each contribution.
    score_instance
        The lexical `Score` instance handled, which the transformed
        contribution is sent on to.
    weight_validator
        Checks each transformed contribution.
    answer_type
        What the handler answers with.
    key
        Distinguishes this handler from others of the same name,
        entering its derived identity.

    Returns
    -------
    RuntimeHandler
        The attachment, ready to bind into a runtime environment.
    """
    definition = _handler_def(
        "Score.reweight",
        SCORE,
        ((SCORE_ADD, ResumptionGrade.LINEAR),),
        key=key,
        input_type=answer_type,
        output_type=answer_type,
        introduced=EffectRow(
            entries=(RowEntry(instance=score_instance, effect=SCORE),)
        ),
        telescope=_generic_binders(answer_type=answer_type),
    )

    def add(
        request: RuntimeRequest,
        resume: Resumption,
        context: ClauseContext,
    ) -> object:
        """Answer a `Score.add` request by re-emitting the transformed weight.

        Parameters
        ----------
        request
            The request being answered and its arguments.
        resume
            The continuation, invoked within the clause's declared grade.
        context
            Runtime services available to the clause.

        Returns
        -------
        object
            What the resumed computation produced.

        Raises
        ------
        InvalidHandlerError
            If the request does not carry exactly one argument.
        RuntimeTypeMismatch
            If the transformed contribution does not inhabit the weight
            type.
        """
        (weight,) = _expect_arguments(request, 1, definition.name)
        # The transformed contribution keeps the role the original was
        # emitted under, so a reader of the accumulator still knows
        # whether the site was drawn, conditioned, or replayed.
        _emit_score(
            context,
            request,
            score_instance,
            transform(weight),
            weight_validator,
            role=request.core.origin.origin.role,
        )
        return TailResume(value=None)

    return RuntimeHandler(
        definition=definition,
        clauses={SCORE_ADD: RuntimeClause(invoke=add, result_validator=_unit)},
    )


def block_handler(
    hidden: Callable[[object], bool],
    *,
    score_instance: EffectInstanceId,
    result_validator: RuntimeValidator,
    weight_validator: RuntimeValidator = lambda _value: True,
    draw: Callable[[object, object, RuntimeRequest], object] | None = None,
    answer_type: TypeExpr = ANSWER,
    key: str = "block",
) -> RuntimeHandler:
    """Answer hidden sites locally so no outer handler sees them.

    A hidden site is drawn and scored here, exactly as the default
    scoring draw would; every other site forwards.

    Parameters
    ----------
    hidden
        Whether a site is hidden from the handlers outside this one.
    score_instance
        The lexical `Score` instance a hidden draw's log density is sent
        to.
    result_validator
        Checks the value a resumption carries inhabits the operation's
        result type.
    weight_validator
        Checks each log-density contribution.
    draw
        Supplies the drawn value for a hidden site, given the site, the
        sampleable, and the request. None uses the sampleable's own
        sampling interface.
    answer_type
        What the handler answers with.
    key
        Distinguishes this handler from others of the same name,
        entering its derived identity.

    Returns
    -------
    RuntimeHandler
        The attachment, ready to bind into a runtime environment.
    """
    definition = _handler_def(
        "Random.block",
        RANDOM,
        ((RANDOM_SAMPLE, ResumptionGrade.LINEAR),),
        key=key,
        input_type=answer_type,
        output_type=answer_type,
        introduced=EffectRow(
            entries=(RowEntry(instance=score_instance, effect=SCORE),)
        ),
        total=False,
        telescope=_generic_binders(answer_type=answer_type),
    )

    def sample(
        request: RuntimeRequest,
        resume: Resumption,
        context: ClauseContext,
    ) -> object:
        """Answer a hidden site's `Random.sample` request locally.

        Parameters
        ----------
        request
            The request being answered and its arguments.
        resume
            The continuation, invoked within the clause's declared grade.
        context
            Runtime services available to the clause.

        Returns
        -------
        object
            What the resumed computation produced, or a `Forward` for a
            site that is not hidden.

        Raises
        ------
        InvalidHandlerError
            If the request does not carry a site and a sampleable, or the
            sampleable offers no sampling or scoring interface.
        """
        site, sampleable = _site_and_sampleable(request, definition.name)
        if not hidden(site):
            return Forward()
        value = (
            draw(site, sampleable, request)
            if draw is not None
            else _default_draw(sampleable, context.attachments.distributions)
        )
        _emit_score(
            context,
            request,
            score_instance,
            _log_density(sampleable, value),
            weight_validator,
            role="block-score",
        )
        return TailResume(value=value)

    return RuntimeHandler(
        definition=definition,
        clauses={
            RANDOM_SAMPLE: RuntimeClause(
                invoke=sample, result_validator=result_validator
            )
        },
    )


def compute_handler(
    function: Callable[[object, ClauseContext], object],
    *,
    effect: EffectRef,
    result_validator: RuntimeValidator,
    introduced: EffectRow = EffectRow(),
    answer_type: TypeExpr = ANSWER,
    key: str = "compute",
) -> RuntimeHandler:
    """Serve a ``Compute`` instance with a host function.

    Parameters
    ----------
    function
        The host function, called with the request's argument and the
        clause context, through which it may perform effects the
        ``introduced`` row names.
    effect
        The applied ``Compute[X, A]`` interface the instance carries.
    result_validator
        Checks the function's result inhabits the operation's result
        type.
    introduced
        Effects the host function performs.
    answer_type
        What the handler answers with.
    key
        Distinguishes this handler from others of the same name,
        entering its derived identity.

    Returns
    -------
    RuntimeHandler
        The attachment, ready to bind into a runtime environment.
    """
    definition = _handler_def(
        "Compute.host",
        effect,
        ((COMPUTE_APPLY, ResumptionGrade.LINEAR),),
        key=key,
        input_type=answer_type,
        output_type=answer_type,
        introduced=introduced,
        telescope=_generic_binders(answer_type=answer_type),
    )

    def apply(
        request: RuntimeRequest,
        resume: Resumption,
        context: ClauseContext,
    ) -> object:
        """Answer a `Compute.apply` request with the host function's result.

        Parameters
        ----------
        request
            The request being answered and its arguments.
        resume
            The continuation, invoked within the clause's declared grade.
        context
            Runtime services available to the clause.

        Returns
        -------
        object
            What the resumed computation produced.

        Raises
        ------
        InvalidHandlerError
            If the request does not carry exactly one argument.
        """
        (argument,) = _expect_arguments(request, 1, definition.name)
        return TailResume(value=function(argument, context))

    return RuntimeHandler(
        definition=definition,
        clauses={
            COMPUTE_APPLY: RuntimeClause(
                invoke=apply, result_validator=result_validator
            )
        },
    )


def param_handler(
    lookup: Callable[[str, RuntimeRequest], object],
    *,
    result_validator: RuntimeValidator,
    total: bool = True,
    answer_type: TypeExpr = ANSWER,
    key: str = "param",
) -> RuntimeHandler:
    """Serve ``Param.get`` from a host parameter store.

    Parameters
    ----------
    lookup
        Returns the value of the named parameter, given the name and the
        request.
    result_validator
        Checks a value inhabits the request's result type.
    total
        Whether the handler discharges the instance; a handler layered
        over a store leaves the instance in the row so the store stays
        required outside it.
    answer_type
        What the handler answers with.
    key
        Distinguishes this handler from others of the same name,
        entering its derived identity.

    Returns
    -------
    RuntimeHandler
        The attachment, ready to bind into a runtime environment.
    """
    definition = _handler_def(
        "Param.store",
        PARAM,
        ((PARAM_GET, ResumptionGrade.LINEAR),),
        key=key,
        input_type=answer_type,
        output_type=answer_type,
        total=total,
        telescope=_generic_binders(answer_type=answer_type),
    )

    def get(
        request: RuntimeRequest,
        resume: Resumption,
        _context: ClauseContext,
    ) -> object:
        """Answer a `Param.get` request with the stored value.

        Parameters
        ----------
        request
            The request being answered and its arguments.
        resume
            The continuation, invoked within the clause's declared grade.
        _context
            Runtime services, unused by this clause.

        Returns
        -------
        object
            What the resumed computation produced.

        Raises
        ------
        InvalidHandlerError
            If the request does not carry exactly one string argument.
        RuntimeTypeMismatch
            If the value does not inhabit the request's result type.
        """
        (name,) = _expect_arguments(request, 1, definition.name)
        if not isinstance(name, str):
            raise InvalidHandlerError("Param.get takes a parameter name")
        value = lookup(name, request)
        _require(
            value, result_validator, request.core.result_type, f"parameter {name!r}"
        )
        return TailResume(value=value)

    return RuntimeHandler(
        definition=definition,
        clauses={
            PARAM_GET: RuntimeClause(invoke=get, result_validator=result_validator)
        },
    )


__all__ = [
    "MissingSiteValue",
    "ABORT",
    "ABORT_ABORT",
    "ABORT_EFFECT",
    "Aborted",
    "BUILTIN_EFFECTS",
    "CHOOSE",
    "CHOOSE_CHOOSE",
    "CHOOSE_EFFECT",
    "COMPUTE",
    "COMPUTE_APPLY",
    "COMPUTE_EFFECT",
    "ExtraValuePolicy",
    "MissingValuePolicy",
    "PARAM",
    "PARAM_EFFECT",
    "PARAM_GET",
    "RANDOM",
    "RANDOM_EFFECT",
    "RANDOM_SAMPLE",
    "RankedSampleable",
    "ReplayPolicy",
    "SCORE",
    "SCORE_ADD",
    "SCORE_EFFECT",
    "SETTLED_QUANTITY",
    "STATE_EFFECT",
    "STATE_EFFECT_REF",
    "STATE_GET",
    "STATE_PUT",
    "ScoreAccumulator",
    "StateCell",
    "SiteOccurrences",
    "occurrence_value",
    "TraceEvent",
    "TraceRecorder",
    "WEIGHT",
    "WEIGHT_ADD",
    "WEIGHT_EFFECT",
    "WeightAccumulator",
    "abort_effect",
    "abort_handler",
    "add_weights",
    "block_handler",
    "choose_handler",
    "compute_handler",
    "condition_handler",
    "draw_handler",
    "draw_scoring_handler",
    "enumerate_handler",
    "intervene_handler",
    "param_handler",
    "replay_handler",
    "reweight_handler",
    "score_handler",
    "search_handler",
    "settlement_contract",
    "settlement_handler",
    "settlement_report",
    "state_effect",
    "state_handler",
    "trace_handler",
    "weight_effect",
    "weight_handler",
]
