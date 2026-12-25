"""Reference-machine provider for serialized fixed-word relation requests."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import partial
from typing import Literal

import torch

from quivers.core.algebras import LOG_PROB, MARKOV, REAL as REAL_ALGEBRA
from quivers.core.relations import FixedStringQuery, PathStatisticRightAction
from quivers.qiec.builtins import COMPUTE, COMPUTE_APPLY, compute_handler
from quivers.qiec.canonical import LOG_WEIGHT
from quivers.qiec.contracts import ParameterId
from quivers.qiec.effects import EMPTY_ROW, HandlerDef, ResumptionGrade
from quivers.qiec.evaluator import ClauseContext, RuntimeAttachments
from quivers.qiec.execution import CoreRuntimeProvider, RuntimeValidator
from quivers.qiec.identifiers import HandlerId
from quivers.qiec.module import QiecModule
from quivers.qiec.relation_backoff import (
    FixedBackoffRelationRequest,
    _BACKOFF_HANDLER_PREFIX,
)
from quivers.qiec.relation_cascades import RelationCascadeSpec
from quivers.qiec.relation_composition import (
    ComposedRelationSpec,
    FixedComposedRelationRequest,
)
from quivers.qiec.relation_feature_moments import (
    FixedComposedArcFeatureMomentRequest,
    FixedCyclicRelationFeatureMomentRequest,
    FixedRelationFeatureMomentRequest,
)
from quivers.qiec.relation_marginal_map import FixedRelationMarginalMapRequest
from quivers.qiec.relation_ranked import (
    FixedRankedOTRelationRequest,
    _RANKED_OT_HANDLER_PREFIX,
)
from quivers.qiec.relation_transforms import (
    BinaryRelationTransformSpec,
    FixedTransformedRelationRequest,
    UnaryRelationTransformSpec,
)
from quivers.qiec.relations import (
    ConditionedRelation,
    RelationWeightBindings,
    RelationWeightComplement,
    FixedMinimizedRelationRequest,
    FixedRelationArcCountsRequest,
    FixedRelationCostRequest,
    FixedRelationRequest,
    RationalRelationSpec,
)
from quivers.qiec.types import REAL, UNIT, TypeExpr
from quivers.qiec.names import declaration_of


_RELATION_SCORE_HANDLER_PREFIX = "__relation_score_"


def _relation_score_handler_id(
    module: str,
    name: str,
    operation: str,
    relation: RationalRelationSpec
    | ComposedRelationSpec
    | UnaryRelationTransformSpec
    | BinaryRelationTransformSpec
    | RelationCascadeSpec
    | None = None,
) -> HandlerId:
    """Derive the checked handler identity of a source score.

    Parameters
    ----------
    module
        The QIEC module name.
    name
        The score's source name.
    operation
        The explicitly declared relation objective.
    relation
        An authored specification when the score binds its topology.

    Returns
    -------
    HandlerId
        The stable identity that includes the declared operation.
    """
    path = ("relation_scores", name, operation)
    if relation is not None:
        from quivers.qiec.serialization import fingerprint

        fingerprint = fingerprint(relation)
        path += ("authored_topology", fingerprint)
    return HandlerId.owned(module, declaration_of(path), *path, "handler")


def _relation_score_handler_name(name: str) -> str:
    """Derive the handler name for a source-declared score.

    Parameters
    ----------
    name
        The score's source name.

    Returns
    -------
    str
        The generated handler's name.
    """
    return f"{_RELATION_SCORE_HANDLER_PREFIX}{name}"


def _expected_path_cost(
    query: FixedStringQuery,
    initial_costs: torch.Tensor | None,
    arc_costs: torch.Tensor | None,
    final_costs: torch.Tensor | None,
) -> torch.Tensor:
    """Evaluate the checked scalar expectation for the bound path costs.

    Parameters
    ----------
    query : FixedStringQuery
        The live fixed-word posterior query.
    initial_costs : torch.Tensor or None
        Costs on initial occurrences.
    arc_costs : torch.Tensor or None
        Costs on arc occurrences.
    final_costs : torch.Tensor or None
        Costs on final occurrences.

    Returns
    -------
    torch.Tensor
        The differentiable signed expected cost.
    """
    value = query.path_statistics(
        initial_costs=initial_costs, arc_costs=arc_costs, final_costs=final_costs
    ).expected_cost
    assert value is not None
    return value


def _selected_arc_counts(
    query: FixedStringQuery, arc_ids: tuple[int, ...]
) -> torch.Tensor:
    """Return expected traversal counts in request order.

    Parameters
    ----------
    query : FixedStringQuery
        The observed path graph with live original weight sources.
    arc_ids : tuple of int
        Original arc occurrence IDs in the requested result order.

    Returns
    -------
    torch.Tensor
        The selected real counts, using zero for absent occurrences.
    """
    result = query.expected_arc_counts()
    positions = {arc_id: row for row, arc_id in enumerate(result.arc_ids)}
    missing = len(result.arc_ids)
    rows = torch.tensor(
        [positions.get(arc_id, missing) for arc_id in arc_ids],
        dtype=torch.long,
        device=result.counts.device,
    )
    with_zero = torch.cat((result.counts, result.counts.new_zeros(1)))
    return with_zero.index_select(0, rows)


def _fixed_compute_definition(
    module: QiecModule, name: str, result: TypeExpr, *, argument: TypeExpr = UNIT
) -> HandlerDef:
    """Require a checked foreign once-resuming Compute handler.

    Parameters
    ----------
    module : QiecModule
        The checked module containing the handler declaration.
    name : str
        The required name, including any request ownership identity.
    result : TypeExpr
        The exact result type of `Compute[X, A]`.
    argument : TypeExpr
        The exact argument type of `Compute[X, A]`.

    Returns
    -------
    HandlerDef
        One compatible checked foreign declaration.

    Raises
    ------
    ValueError
        The module has no unique handler with the required name.
    TypeError
        The handler does not have the required linear compute contract.
    """
    declarations = [handler for handler in module.handlers if handler.name == name]
    if len(declarations) != 1:
        raise ValueError(f"unknown fixed relation handler {name!r}")
    definition = declarations[0]
    clauses = tuple((clause.operation, clause.grade) for clause in definition.clauses)
    if (
        definition.implementation != "foreign"
        or definition.effect != COMPUTE.with_(arguments=(argument, result))
        or definition.input_type != result
        or definition.output_type != result
        or clauses != ((COMPUTE_APPLY, ResumptionGrade.LINEAR),)
        or definition.parameters
        or definition.telescope
        or definition.introduced != EMPTY_ROW
        or not definition.total
        or definition.forwards_unknown
        or definition.return_clause is not None
        or definition.foreign is not None
    ):
        raise TypeError(f"incompatible fixed relation handler {name!r}")
    return definition


class FixedRelationRuntimeProvider:
    """Bind one declared foreign Compute handler to a sparse request.

    The checked handler must have type `Compute[Unit, A]`, where `A`
    is the result type of the request, and resume once. Weight
    identities resolve to the caller's original tensors.

    Parameters
    ----------
    request : FixedRelationRequest or FixedRelationCostRequest or FixedComposedRelationRequest or FixedRelationMarginalMapRequest or FixedRelationArcCountsRequest or FixedTransformedRelationRequest or FixedRelationFeatureMomentRequest or FixedCyclicRelationFeatureMomentRequest or FixedComposedArcFeatureMomentRequest or FixedMinimizedRelationRequest or FixedBackoffRelationRequest or FixedRankedOTRelationRequest
        The checked fixed observation, objective, and resource limits.
    parameters : RelationWeightBindings
        The original scalar tensors supplying the request's weight
        identities. A minimized request snapshots nontrainable values.
    handler_name : str
        The name of the foreign handler to bind in the checked module.
    """

    name = "sparse-relations"

    def __init__(
        self,
        request: FixedRelationRequest
        | FixedRelationCostRequest
        | FixedRelationArcCountsRequest
        | FixedComposedRelationRequest
        | FixedRelationMarginalMapRequest
        | FixedTransformedRelationRequest
        | FixedRelationFeatureMomentRequest
        | FixedCyclicRelationFeatureMomentRequest
        | FixedComposedArcFeatureMomentRequest
        | FixedBackoffRelationRequest
        | FixedRankedOTRelationRequest
        | FixedMinimizedRelationRequest,
        parameters: RelationWeightBindings,
        *,
        handler_name: str,
    ) -> None:
        if not isinstance(handler_name, str) or not handler_name:
            raise ValueError("a fixed relation provider requires a handler name")
        if handler_name.startswith(_BACKOFF_HANDLER_PREFIX) and not isinstance(
            request, FixedBackoffRelationRequest
        ):
            raise ValueError("a checked backoff handler requires its backoff request")
        if handler_name.startswith(_RANKED_OT_HANDLER_PREFIX) and not isinstance(
            request, FixedRankedOTRelationRequest
        ):
            raise ValueError("a checked ranked handler requires its ranked request")
        self._handler_name = handler_name
        self._result_type = request.result_type
        self._result_shape = (
            (len(request.arc_ids),)
            if isinstance(request, FixedRelationArcCountsRequest)
            else ()
        )
        self._score: Callable[[], torch.Tensor]
        self._right_action: (
            Callable[[tuple[float, ...]], PathStatisticRightAction] | None
        ) = None
        self._right_action_parameters: tuple[ParameterId, ...] = ()
        self._right_action_complement = False
        self._feature_size: int | None = None
        self._requires_authored_topology = isinstance(
            request, FixedMinimizedRelationRequest
        )
        if isinstance(request, FixedMinimizedRelationRequest):
            self._operation = request.observation.operation
            self._relation_spec = request.observation.relation
            self._score = request.plan(parameters)[0].weight
            return
        if isinstance(
            request, FixedBackoffRelationRequest | FixedRankedOTRelationRequest
        ):
            if handler_name != request.handler_name:
                raise ValueError(
                    f"{type(request).__name__} requires its exact observation handler"
                )
            self._operation = "pair_weight"
            self._relation_spec = request.relation
            self._score = request.plan(parameters).weight
            return
        if isinstance(
            request,
            FixedRelationFeatureMomentRequest
            | FixedCyclicRelationFeatureMomentRequest
            | FixedComposedArcFeatureMomentRequest,
        ):
            if handler_name != request.handler_name:
                raise ValueError(
                    "fixed feature moments require their exact observation handler"
                )
            self._operation = "feature_moments"
            if isinstance(request, FixedComposedArcFeatureMomentRequest):
                self._feature_size = request.feature_extent + 1
                self._relation_spec = request.request.relation
            else:
                self._feature_size = request.observation.feature_extent + 1
                self._relation_spec = request.observation.relation
            self._score = request.plan(parameters)
            return
        self._operation = request.operation
        self._relation_spec = request.relation
        if isinstance(request, FixedTransformedRelationRequest) and request.has_support:
            self._score = lambda: request.plan(parameters).weight()
            return
        if isinstance(
            request, FixedComposedRelationRequest | FixedTransformedRelationRequest
        ):
            self._score = request.plan(parameters).weight
            return
        relation = request.relation.bind(parameters)
        if isinstance(request, FixedRelationMarginalMapRequest):
            zero = relation._weights().new_full((), -torch.inf)

            def marginal_map_score() -> torch.Tensor:
                """Read the live score of the current winning output.

                Returns
                -------
                torch.Tensor
                    The selected log pair weight or the LogProb zero.
                """
                choice = request._choose(relation)
                return zero if choice is None else choice.log_pair_weight

            self._score = marginal_map_score
            return
        limits = dict(
            max_states=request.max_states,
            max_work=request.max_work,
            max_closure_size=request.max_closure_size,
        )
        if isinstance(request, FixedRelationArcCountsRequest):
            query = relation.query(request.words, **limits)
            self._score = partial(_selected_arc_counts, query, request.arc_ids)
        elif isinstance(request, FixedRelationCostRequest):
            query = relation.query(request.words, **limits)
            anchor = relation._weights()
            initial, arcs, final = (
                None if group is None else anchor.new_tensor(group)
                for group in (
                    request.initial_costs,
                    request.arc_costs,
                    request.final_costs,
                )
            )
            self._score = partial(_expected_path_cost, query, initial, arcs, final)
            self._right_action = partial(
                query.path_statistic_right_action,
                initial_costs=initial,
                arc_costs=arcs,
                final_costs=final,
            )
        elif request.operation == "pair_weight":
            self._score = relation.query(request.words, **limits).weight
        elif request.operation == "best_path_weight":
            self._score = relation.query(request.words, **limits).best_path_weight
        elif request.operation == "path_entropy":
            query = relation.query(request.words, **limits)
            self._score = lambda: query.path_statistics().entropy
            self._right_action = query.path_statistic_right_action
        else:
            split = relation.topology.input_tapes
            conditional = relation.conditional(
                request.words[:split],
                max_states=request.max_states,
                max_work=request.max_work,
                max_closure_size=request.max_closure_size,
            )
            self._score = conditional._fixed_log_prob(request.words[split:])
        if self._right_action is not None:
            self._right_action_parameters = request.relation.weight_parameters
            self._right_action_complement = any(
                isinstance(parameters[identity], RelationWeightComplement)
                for identity in set(self._right_action_parameters)
            )

    @classmethod
    def for_score(
        cls,
        name: str,
        request: FixedRelationRequest
        | FixedRelationCostRequest
        | FixedRelationArcCountsRequest
        | FixedComposedRelationRequest
        | FixedRelationMarginalMapRequest
        | FixedTransformedRelationRequest
        | FixedMinimizedRelationRequest,
        parameters: RelationWeightBindings,
    ) -> FixedRelationRuntimeProvider:
        """Bind a fixed request to a source-declared relation score.

        Parameters
        ----------
        name
            The name used in the source declaration.
        request
            The serialized and validated fixed relation request.
        parameters
            The original scalar parameter objects indexed by identity.
            A minimized request takes a nontrainable snapshot at binding.

        Returns
        -------
        FixedRelationRuntimeProvider
            A provider for the generated checked handler.

        Raises
        ------
        ValueError
            If the source name is empty or the binding is invalid.
        """
        if not isinstance(name, str) or not name:
            raise ValueError("a source-declared relation score requires a name")
        return cls(request, parameters, handler_name=_relation_score_handler_name(name))

    def path_statistic_right_action(
        self, direction: Mapping[ParameterId, float]
    ) -> PathStatisticRightAction:
        """Check an affine right action of this provider's path statistic.

        A direction is indexed by the original parameter identities
        and copied into every tied slot. Omitted identities are held
        fixed. The enabled observations are fixed-word path entropy
        and scalar expected path cost on an acyclic float64 Markov graph.

        Parameters
        ----------
        direction
            One finite coefficient per varied original parameter.

        Returns
        -------
        PathStatisticRightAction
            The same named objective and its explicit finite right action,
            or its defined entropy value and reason for no finite action.

        Raises
        ------
        ValueError
            If the requested statistics route, direction identity or
            affine complement bindings are outside the admitted scope.
        TypeError
            If a coordinate or the numeric carrier is unsupported.
        ProductiveEpsilonCycleError
            If the productive observation is cyclic.
        FloatingPointError
            If the finite action is outside working precision.
        """
        if self._right_action is None:
            raise ValueError(
                "a path right action requires a fixed entropy or cost request"
            )
        if self._right_action_complement:
            raise ValueError("path right action does not accept complement coordinates")
        if not isinstance(direction, Mapping) or not set(direction).issubset(
            self._right_action_parameters
        ):
            raise ValueError("path right action needs original parameter identities")
        return self._right_action(
            tuple(
                direction.get(identity, 0.0)
                for identity in self._right_action_parameters
            )
        )

    def _evaluate(self, argument: object, _context: ClauseContext) -> torch.Tensor:
        """Evaluate the objective with its live values or static snapshot.

        Parameters
        ----------
        argument : object
            The evaluated unit argument to `Compute`.
        _context : ClauseContext
            The clause context supplied by the reference machine.

        Returns
        -------
        torch.Tensor
            The query result in its declared carrier with its gradient path.

        Raises
        ------
        TypeError
            The argument is outside the unit carrier.
        ValueError
            The result is outside its declared carrier.
        """
        if argument is not None:
            raise TypeError("a fixed relation request takes a unit argument")
        score = self._score()
        if self._feature_size is not None:
            if (
                score.shape != (self._feature_size,)
                or not score.is_floating_point()
                or not bool(LOG_PROB.contains(score).all())
            ):
                raise ValueError(
                    "fixed relation feature moments are outside their log carrier"
                )
            return score
        if self._result_type == LOG_WEIGHT:
            result_algebra = LOG_PROB
        elif self._operation in (
            "pair_weight",
            "best_path_weight",
            "expected_arc_counts",
        ):
            result_algebra = MARKOV
        else:
            result_algebra = REAL_ALGEBRA
        if (
            score.shape != self._result_shape
            or not score.is_floating_point()
            or not bool(result_algebra.contains(score).all())
        ):
            raise ValueError("fixed relation score is outside its declared carrier")
        return score

    def attach(self, module: QiecModule, attachments: RuntimeAttachments) -> None:
        """Attach the provider to its exact checked foreign handler.

        Parameters
        ----------
        module : QiecModule
            The checked module declaring the handler.
        attachments : RuntimeAttachments
            The runtime bindings for the invocation.

        Raises
        ------
        ValueError
            The module has no unique handler with the requested name.
        TypeError
            The declaration does not have the required linear compute contract.
        """
        result = self._result_type
        definition = _fixed_compute_definition(module, self._handler_name, result)
        score_name = definition.name.removeprefix(_RELATION_SCORE_HANDLER_PREFIX)
        if self._requires_authored_topology and score_name == definition.name:
            raise TypeError("a minimized relation score requires its authored topology")
        if score_name != definition.name:
            expected_id = _relation_score_handler_id(
                module.module, score_name, self._operation
            )
            if self._requires_authored_topology or definition.id != expected_id:
                bound_id = _relation_score_handler_id(
                    module.module, score_name, self._operation, self._relation_spec
                )
                if definition.id != bound_id:
                    raise TypeError(
                        f"relation score {score_name!r} has a different declared operation "
                        f"or authored topology from the supplied {self._operation!r} request"
                    )
        validation = self.validator_for(result)
        assert validation is not None
        runtime = compute_handler(
            self._evaluate,
            effect=definition.effect,
            result_validator=validation,
            answer_type=result,
            key=self._handler_name,
        )
        attachments.bind_handler(runtime.with_(definition=definition))

    def validator_for(self, type_: TypeExpr) -> RuntimeValidator | None:
        """Validate the request's differentiable result.

        Parameters
        ----------
        type_ : TypeExpr
            The requested checked result type.

        Returns
        -------
        RuntimeValidator or None
            The predicate for this request's result type, or `None` for other types.
        """
        if type_ != self._result_type:
            return None
        core = CoreRuntimeProvider().validator_for(type_)
        if self._feature_size is not None:
            assert core is not None
            return lambda value: (
                isinstance(value, torch.Tensor)
                and core(value)
                and bool(LOG_PROB.contains(value).all())
            )
        if self._result_shape:
            return core
        algebra = LOG_PROB if type_ == LOG_WEIGHT else None

        def validate(value: object) -> bool:
            """Check a value against the declared scalar carrier.

            Parameters
            ----------
            value : object
                The runtime value to check.

            Returns
            -------
            bool
                Whether the value inhabits the requested type.
            """
            if core is not None and core(value):
                return True
            if not (
                isinstance(value, torch.Tensor)
                and value.shape == ()
                and value.is_floating_point()
            ):
                return False
            return bool(
                torch.isfinite(value) if algebra is None else algebra.contains(value)
            )

        return validate


class ConditionedRelationRuntimeProvider:
    """Attach a typed observation to a checked foreign Compute handler.

    The handler must take the observation's weight tensor and return a
    scalar of the chosen operation's type. Each call receives its own
    weights from the running program. The provider keeps only the fixed
    observation, the operation, and its sparse plans.

    Parameters
    ----------
    observation : ConditionedRelation
        The fixed topology, words, and search limits.
    handler_name : str
        The module's checked foreign handler.
    operation : str
        The requested path sum, conditional probability, or expected edit
        count.
    edits : tuple[int, ...] or None
        The original arc edit counts for the expected edit operation.
    """

    name = "conditioned-relation"

    def __init__(
        self,
        observation: ConditionedRelation,
        *,
        handler_name: str,
        operation: Literal["path_sum", "conditional_log_prob", "expected_edit_count"],
        edits: tuple[int, ...] | None = None,
    ) -> None:
        self._observation = observation
        self._handler_name = handler_name
        if operation == "expected_edit_count":
            if edits is None:
                raise ValueError("expected edit count requires arc edit counts")
            observation._validate_edits(edits)
            self._result_type = REAL
            self._operation = partial(observation.expected_edit_count, edits=edits)
        else:
            if edits is not None:
                raise ValueError("arc edit counts require the expected edit operation")
            match operation:
                case "path_sum":
                    self._result_type = observation.path_sum_type
                    self._operation = observation.path_sum
                case "conditional_log_prob":
                    self._result_type = LOG_WEIGHT
                    self._operation = observation.conditional_log_prob
                case _:
                    raise ValueError(
                        f"unknown conditioned relation operation {operation!r}"
                    )

    def _evaluate(self, argument: object, _context: ClauseContext) -> torch.Tensor:
        """Apply the selected operation to the live weight vector.

        Parameters
        ----------
        argument : object
            The checked weight vector.
        _context : ClauseContext
            The current handler context, unused by this operation.

        Returns
        -------
        torch.Tensor
            A differentiable scalar of the operation's result type.

        Raises
        ------
        TypeError
            The argument is not a tensor.
        """
        if not isinstance(argument, torch.Tensor):
            raise TypeError("a conditioned relation expects a weight tensor")
        return self._operation(argument)

    def attach(self, module: QiecModule, attachments: RuntimeAttachments) -> None:
        """Bind a foreign once-resuming handler of the exact argument and result types.

        Parameters
        ----------
        module : QiecModule
            The module declaring the foreign handler.
        attachments : RuntimeAttachments
            The handler bindings for this run.
        """
        result = self._result_type
        definition = _fixed_compute_definition(
            module, self._handler_name, result, argument=self._observation.weights_type
        )
        validator = self.validator_for(result)
        assert validator is not None
        runtime = compute_handler(
            self._evaluate,
            effect=definition.effect,
            result_validator=validator,
            answer_type=result,
            key=self._handler_name,
        )
        attachments.bind_handler(runtime.with_(definition=definition))

    def validator_for(self, type_: TypeExpr) -> RuntimeValidator | None:
        """Check the scalar carrier returned by the chosen operation.

        Parameters
        ----------
        type_ : TypeExpr
            The requested runtime result type.

        Returns
        -------
        RuntimeValidator or None
            The carrier predicate when this provider covers the requested
            type.
        """
        if type_ != self._result_type:
            return None
        algebra = LOG_PROB if type_ == LOG_WEIGHT else REAL_ALGEBRA

        def validate(value: object) -> bool:
            """Check a scalar in the relation's result carrier.

            Parameters
            ----------
            value : object
                The candidate result.

            Returns
            -------
            bool
                Whether the candidate inhabits the result carrier.
            """
            return (
                isinstance(value, torch.Tensor)
                and value.shape == ()
                and value.is_floating_point()
                and bool(algebra.contains(value))
            )

        return validate


__all__ = ["ConditionedRelationRuntimeProvider", "FixedRelationRuntimeProvider"]
