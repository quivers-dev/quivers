"""Compare a fixed scored Bernoulli row replay with scalar source execution."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import ClassVar, Literal, cast

import torch

from quivers._values import HeldValue
from quivers.qiec._random_site_graph import _Address, _check_first_order_graph
from quivers.qiec.bernoulli_estimators import _check_request
from quivers.qiec.bernoulli_tensor_axis import (
    BernoulliTensorResult,
    _BernoulliTensorMachine,
    _axis_replay_columns,
    _check_axis_inputs,
    _check_tensor_terms,
)
from quivers.qiec.builtins import RANDOM, RANDOM_SAMPLE, SCORE, SCORE_ADD
from quivers.qiec.differentiation import JvpLimit, JvpUnsupported
from quivers.qiec.discharge import discharge_module
from quivers.qiec.distributions import RuntimeDistribution
from quivers.qiec.effect_law_schema import _module_digest
from quivers.qiec.effects import EffectRequest, RowEntry
from quivers.qiec.evaluator import (
    Evaluator,
    FuelExhaustedError,
    RuntimeAttachments,
    RuntimeRequest,
    Scope,
    _Continue,
    _Frame,
    _Returned,
)
from quivers.qiec.finite_bernoulli_batch import BernoulliRowReplay
from quivers.qiec.identifiers import ComputationId, EffectInstanceId
from quivers.qiec.laws import _validate_limit
from quivers.qiec.module import NamedComputation, QiecModule, validate_module
from quivers.qiec.numbers import NumberDomain
from quivers.qiec.primitives import PRIMITIVES
from quivers.qiec.terms import Local, PrimitiveApplication
from quivers.qiec.types import REAL, UNIT

type _ScheduleItem = tuple[Literal["draw", "factor"], _Address]
type _AxisAddress = tuple[str, int, _Address]
type _Observed = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


@dataclass(frozen=True, slots=True)
class ScoredBernoulliTensorReplay:
    """The checked fixed-tape value, sample scores, and additive factor scores.

    Parameters
    ----------
    computation : ComputationId
        The original checked source entry.
    source_digest, staged_digest : str
        The canonical digests of the source and actual physical graph.
    replay : BernoulliTensorResult
        The executed physical draws with their original tapes.
    request_order : tuple
        The ordered union of local draw and factor addresses. Each tape adds
        its axis label and row ordinal to these local addresses.
    factor_scores : torch.Tensor
        The additional log contributions, one column per factor represented
        in the request order.
    value_jvp, log_score_jvp, factor_score_jvp : torch.Tensor
        The fixed-outcome directional actions at the requested float64 inputs.
    reference_steps : int
        The total metered work of all independent scalar source replays.
    """

    stage: ClassVar[Literal["scored-bernoulli-tensor-replay"]] = (
        "scored-bernoulli-tensor-replay"
    )
    computation: ComputationId
    source_digest: str
    staged_digest: str
    replay: BernoulliTensorResult
    request_order: tuple[_ScheduleItem, ...]
    factor_scores: torch.Tensor
    value_jvp: torch.Tensor
    log_score_jvp: torch.Tensor
    factor_score_jvp: torch.Tensor
    reference_steps: int

    @property
    def factor_addresses(self) -> tuple[tuple[_AxisAddress, ...], ...]:
        """List the original factor addresses with their row coordinates.

        Returns
        -------
        tuple
            One ordered complete factor address tuple per physical row.
        """
        factors = tuple(
            address for role, address in self.request_order if role == "factor"
        )
        return tuple(
            tuple((tape.axis, tape.ordinal, address) for address in factors)
            for tape in self.replay.tapes
        )


def _check_request_with_score(
    score: RowEntry, request: EffectRequest, random: EffectInstanceId
) -> None:
    """Check one direct nominal Random or Score request.

    Parameters
    ----------
    score, request, random
        The bound Score entry, reached request and selected Random instance.

    Raises
    ------
    JvpUnsupported
        If the request or weight expression leaves the fixed replay fragment.
    """
    if request.effect == SCORE:
        _check_direct_score(score, request)
    else:
        _check_request(request, random)


def _check_direct_score(score: RowEntry, request: EffectRequest) -> None:
    """Require the selected native Score's actual direct log contribution.

    Parameters
    ----------
    score, request
        The exact outward Score entry and nominal request.

    Raises
    ------
    JvpUnsupported
        If the request or its weight leaves the fixed-replay fragment.
    """
    (weight,) = request.arguments
    if (
        request.effect != SCORE
        or request.instance != score.instance
        or request.operation != SCORE_ADD
        or request.result_type != UNIT
        or request.static_arguments
        or not isinstance(weight, PrimitiveApplication)
        or weight.primitive != PRIMITIVES["as_weight"].id
    ):
        raise JvpUnsupported("scored tensor replay needs direct Score.add(weight(x))")


def _checked_owner(
    module: QiecModule, computation: ComputationId
) -> tuple[NamedComputation, RowEntry]:
    """Resolve the exact scalar entry and its one outward Score instance.

    Parameters
    ----------
    module, computation
        The candidate source and independently named owner.

    Returns
    -------
    tuple
        The selected owner and its exact Score row entry.

    Raises
    ------
    JvpUnsupported
        If the named entry has another carrier, telescope or effect row.
    """
    owner = next((item for item in module.computations if item.id == computation), None)
    if (
        owner is None
        or owner.telescope
        or owner.type.result != REAL
        or any(parameter.type != REAL for parameter in owner.parameters)
        or owner.type.effects.tail is not None
        or len(owner.type.effects.entries) != 2
        or {entry.effect for entry in owner.type.effects.entries} != {RANDOM, SCORE}
    ):
        raise JvpUnsupported(
            "scored tensor replay needs scalar Real with one Random and one Score instance"
        )
    return owner, next(
        entry for entry in owner.type.effects.entries if entry.effect == SCORE
    )


class _ScoredTensorMachine(_BernoulliTensorMachine):
    """Keep the existing vector draw path and record each addressed factor.

    Parameters
    ----------
    module, rows, replay, fuel
        The checked physical graph, local tensor rows, fixed draw replay,
        and physical evaluator step bound.
    """

    def __init__(
        self,
        module: QiecModule,
        rows: torch.Tensor,
        replay: tuple[tuple[_Address, ...], torch.Tensor],
        fuel: int,
    ) -> None:
        super().__init__(module, rows, replay, None, fuel)
        self.request_order: list[_ScheduleItem] = []
        self.factors: list[torch.Tensor] = []

    def _dispatch(
        self,
        request: RuntimeRequest,
        environment: Scope[Local, HeldValue],
        stack: list[_Frame],
        search_index: int,
    ) -> _Continue:
        """Return a lane draw or record the lane-local additive contribution.

        Parameters
        ----------
        request, environment, stack, search_index
            The checked request and the current machine state.

        Returns
        -------
        _Continue
            The ordinary continuation receiving the draw or unit result.

        Raises
        ------
        JvpUnsupported
            If a request repeats an address or a draw leaves the numeric scope.
        """
        address = request.address
        if request.operation == SCORE_ADD:
            if address in self.seen:
                raise JvpUnsupported("scored tensor replay repeats a source address")
            self.seen.add(address)
            self.request_order.append(("factor", address))
            (weight,) = request.arguments
            assert isinstance(weight, torch.Tensor)
            self.factors.append(weight.expand(self.count))
            return _Continue(
                current=_Returned(value=None),
                environment=environment,
                resumption_path=request.resumption_path,
            )
        self.request_order.append(("draw", address))
        return super()._dispatch(request, environment, stack, search_index)


class _ScoredScalarReplay(Evaluator):
    """Run original authored handlers and consume one row's outward tape.

    Parameters
    ----------
    module, row, tape, fuel
        The original source, scalar number domain, original row tape,
        and remaining aggregate reference steps.
    """

    def __init__(
        self,
        module: QiecModule,
        row: torch.Tensor,
        tape: BernoulliRowReplay,
        fuel: int,
    ) -> None:
        from quivers.continuous.tensor_backend import TensorBackend

        super().__init__(
            RuntimeAttachments(
                numbers=NumberDomain.of(row), distributions=TensorBackend()
            ),
            module=module,
            fuel=fuel,
        )
        self.tape: BernoulliRowReplay = tape
        self.request_order: list[_ScheduleItem] = []
        self.seen: set[_Address] = set()
        self.scores: list[torch.Tensor] = []
        self.factors: list[torch.Tensor] = []

    def _dispatch(
        self,
        request: RuntimeRequest,
        environment: Scope[Local, HeldValue],
        stack: list[_Frame],
        search_index: int,
    ) -> object:
        """Use normal authored dispatch and independently record outward requests.

        Parameters
        ----------
        request, environment, stack, search_index
            The reached request and reference machine state.

        Returns
        -------
        object
            The reference machine's continuation after the request.

        Raises
        ------
        ValueError
            If a draw differs from the original tape.
        JvpUnsupported
            If the address repeats or a probability is outside the interior.
        """
        operation = request.operation
        if operation not in (RANDOM_SAMPLE, SCORE_ADD):
            return super()._dispatch(request, environment, stack, search_index)

        address = request.address
        if address in self.seen:
            raise JvpUnsupported("scored scalar replay repeats a source address")
        self.seen.add(address)
        answer: torch.Tensor | None = None
        if operation == SCORE_ADD:
            self.request_order.append(("factor", address))
            (weight,) = request.arguments
            assert isinstance(weight, torch.Tensor) and weight.ndim == 0
            self.factors.append(weight)
        else:
            self.request_order.append(("draw", address))
            position = len(self.scores)
            if (
                position >= len(self.tape.choices)
                or self.tape.choices[position][0] != address
            ):
                raise ValueError(
                    "scored scalar replay differs from the original draw order"
                )
            bit = self.tape.choices[position][1]
            sampleable = request.arguments[1]
            assert isinstance(sampleable, RuntimeDistribution)
            probability = sampleable.arguments["probs"]
            assert isinstance(probability, torch.Tensor) and probability.ndim == 0
            if not bool(((probability > 0) & (probability < 1)).detach()):
                raise JvpUnsupported(
                    "scored scalar probabilities must lie strictly inside (0,1)"
                )
            self.scores.append(probability.log() if bit else (-probability).log1p())
            answer = probability.new_tensor(bit, dtype=torch.bool)
        return _Continue(
            current=_Returned(value=answer),
            environment=environment,
            resumption_path=request.resumption_path,
        )


def _channels(
    value: torch.Tensor, scores: list[torch.Tensor], factors: list[torch.Tensor]
) -> _Observed:
    """Stack score channels after preserving their chronological order.

    Parameters
    ----------
    value, scores, factors
        The live returned value and the two kinds of log contribution.

    Returns
    -------
    tuple of torch.Tensor
        The value and row-aligned site and factor arrays.
    """
    return (
        value,
        torch.stack(scores, dim=-1) if scores else value.new_empty((*value.shape, 0)),
        torch.stack(factors, dim=-1) if factors else value.new_empty((*value.shape, 0)),
    )


def check_scored_bernoulli_tensor_replay(
    source: QiecModule,
    computation: ComputationId,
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
) -> ScoredBernoulliTensorReplay:
    """Compare physical scored rows with independent fixed-tape source runs.

    The checked discharge must have a fixed straight-line request shape.
    Both observations preserve the order of distinct outward Bernoulli and
    Score requests. The comparison requires equal zeros and checks nonzero
    coordinates within eight float64 epsilons relative to scalar execution.
    The two score channels distinguish fixed-outcome log probabilities from
    additive factors.

    Parameters
    ----------
    source, computation
        The original executable source and nominal entry.
    axis : str
        The row label used in every supplied original tape.
    shared, rows : torch.Tensor
        The shared prefix and the ordered table of row-local scalar inputs.
    tapes : tuple of BernoulliRowReplay
        One complete original Bernoulli tape per row.
    shared_direction, row_directions : torch.Tensor
        Directions in the matching input domains.
    max_rows, fuel, max_reference_steps : int
        Bounds on rows, physical steps and aggregate scalar reference steps.

    Returns
    -------
    ScoredBernoulliTensorReplay
        The checked physical replay, request order and directional actions.

    Raises
    ------
    ValueError
        If inputs, original addresses or observed values disagree.
    JvpUnsupported
        If a graph or numerical observation leaves the checked fragment.
    JvpLimit
        If physical or reference work reaches its bound.
    """
    for name, bound in (
        ("max_rows", max_rows),
        ("fuel", fuel),
        ("max_reference_steps", max_reference_steps),
    ):
        _validate_limit(name, bound)
    if not isinstance(axis, str) or not axis.strip():
        raise ValueError("a scored tensor replay needs a nonempty axis label")
    owner, score = _checked_owner(source, computation)
    registry = validate_module(source)
    request_check = partial(_check_request_with_score, score)
    _check_first_order_graph(
        source,
        owner,
        "scored scalar replay",
        request_check,
        require_acyclic=True,
        allow_authored_control=True,
        allow_shot_scopes=True,
        score=score,
    )
    selected = discharge_module(source).module
    staged, staged_score = _checked_owner(selected, computation)
    if staged.type != owner.type or staged_score != score:
        raise JvpUnsupported("scored tensor replay changed the nominal source row")
    staged_registry = validate_module(selected)
    _check_first_order_graph(
        selected,
        staged,
        "scored tensor replay",
        request_check,
        require_acyclic=True,
        allow_shot_scopes=True,
        score=score,
    )
    _check_tensor_terms(selected, staged, allow_score=True)
    shared_arity = shared.numel()
    _check_axis_inputs(
        shared, rows, shared_arity, len(owner.parameters) - shared_arity, max_rows
    )
    for value, direction in ((shared, shared_direction), (rows, row_directions)):
        if (
            value.dtype != torch.float64
            or direction.dtype != value.dtype
            or direction.device != value.device
            or direction.shape != value.shape
            or direction.layout != torch.strided
            or not bool(torch.isfinite(direction.detach()).all())
        ):
            raise ValueError(
                "scored tensor replay needs matching finite float64 directions"
            )
    replay = _axis_replay_columns(axis, tapes, rows)
    physical: _ScoredTensorMachine | None = None

    def vector(shared_values: torch.Tensor, row_values: torch.Tensor) -> _Observed:
        """Evaluate the discharged graph on all lanes at once.

        Parameters
        ----------
        shared_values, row_values : torch.Tensor
            The live shared input vector and row table.

        Returns
        -------
        tuple of torch.Tensor
            The values, draw log probabilities and separate factor logs.

        Raises
        ------
        ValueError
            If a supplied draw is unreachable.
        """
        nonlocal physical
        physical = _ScoredTensorMachine(selected, row_values, replay, fuel)
        arguments = (*shared_values.unbind(), *row_values.unbind(dim=1))
        output = physical.evaluate_validated(
            staged.body,
            staged_registry,
            dict(zip(staged.parameters, arguments, strict=True)),
        )
        assert isinstance(output, torch.Tensor)
        if len(physical.addresses) != len(replay[0]):
            raise ValueError("scored tensor replay contains unused draws")
        return _channels(
            output.expand(rows.shape[0]), physical.scores, physical.factors
        )

    try:
        primal, tangent = cast(
            tuple[_Observed, _Observed],
            torch.func.jvp(vector, (shared, rows), (shared_direction, row_directions)),
        )
    except FuelExhaustedError as error:
        raise JvpLimit("scored tensor replay exceeded its physical fuel") from error
    assert physical is not None
    if any(
        not bool(torch.isfinite(item.detach()).all()) for item in (*primal, *tangent)
    ):
        raise JvpUnsupported("scored tensor replay produced a nonfinite observation")

    request_order = tuple(physical.request_order)
    reference_steps = 0
    for ordinal, tape in enumerate(tapes):
        scalar: _ScoredScalarReplay | None = None

        def reference(shared_values: torch.Tensor, row: torch.Tensor) -> _Observed:
            """Execute one original source row with its own replay choices.

            Parameters
            ----------
            shared_values, row : torch.Tensor
                The live shared vector and local scalar input vector.

            Returns
            -------
            tuple of torch.Tensor
                The scalar value, draw log probabilities and factor logs.

            Raises
            ------
            ValueError
                If a supplied draw is unreachable.
            """
            nonlocal scalar
            scalar = _ScoredScalarReplay(
                source, row, tape, max_reference_steps - reference_steps
            )
            arguments = (*shared_values.unbind(), *row.unbind())
            output = scalar.evaluate_validated(
                owner.body,
                registry,
                dict(zip(owner.parameters, arguments, strict=True)),
            )
            assert isinstance(output, torch.Tensor)
            if len(scalar.scores) != len(tape.choices):
                raise ValueError("scored scalar replay contains unused draws")
            return _channels(output, scalar.scores, scalar.factors)

        if reference_steps >= max_reference_steps:
            raise JvpLimit("scored tensor replay exceeded its aggregate scalar fuel")
        try:
            expected, expected_tangent = cast(
                tuple[_Observed, _Observed],
                torch.func.jvp(
                    reference,
                    (shared, rows[ordinal]),
                    (shared_direction, row_directions[ordinal]),
                ),
            )
        except FuelExhaustedError as error:
            raise JvpLimit(
                "scored tensor replay exceeded its aggregate scalar fuel"
            ) from error
        assert scalar is not None
        reference_steps += scalar._steps
        if tuple(scalar.request_order) != request_order:
            raise ValueError(
                "scored tensor replay differs from the scalar request schedule"
            )
        for name, actual, wanted in zip(
            (
                "value",
                "site score",
                "factor score",
                "value JVP",
                "site score JVP",
                "factor score JVP",
            ),
            (*primal, *tangent),
            (*expected, *expected_tangent),
            strict=True,
        ):
            if actual[ordinal].shape != wanted.shape or not torch.allclose(
                actual[ordinal], wanted, rtol=8 * torch.finfo(torch.float64).eps, atol=0
            ):
                raise ValueError(
                    f"scored tensor replay differs from scalar {name} at row {ordinal}"
                )

    values, log_scores, factors = (item.detach().clone() for item in primal)
    value_jvp, log_score_jvp, factor_score_jvp = (
        item.detach().clone() for item in tangent
    )
    return ScoredBernoulliTensorReplay(
        computation,
        _module_digest(source),
        _module_digest(selected),
        BernoulliTensorResult(
            values,
            log_scores,
            tapes,
            1,
            physical._steps,
            rows.shape[0] * physical._steps,
        ),
        request_order,
        factors,
        value_jvp,
        log_score_jvp,
        factor_score_jvp,
        reference_steps,
    )


__all__ = ["ScoredBernoulliTensorReplay", "check_scored_bernoulli_tensor_replay"]
