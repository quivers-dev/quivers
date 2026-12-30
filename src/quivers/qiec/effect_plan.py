"""Report the actual checked handler shapes and nominal law checks for a plan."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from fractions import Fraction
from quivers.qiec.digests import digest_bytes
from typing import TYPE_CHECKING, Literal, cast

import torch

from quivers.qiec.bernoulli_tensor_axis import (
    BernoulliTensorAxis,
    BernoulliTensorResult,
)
from quivers.qiec.bernoulli_estimators import _BernoulliWork
from quivers.qiec.contracts import DerivativeSemantics, Rational, SiteEstimator
from quivers.qiec.derivative_rule_schema import RationalDerivativeDeclaration
from quivers.qiec.derivative_rules import (
    RationalDerivativeDecision,
    check_rational_derivative_rule,
)
from quivers.qiec.differentiation import (
    ExactJvp,
    JvpLimit,
    JvpUnsupported,
    _bound,
    exact_jvp,
)
from quivers.qiec.discharge import (
    DischargeObstacle,
    DischargedModule,
    DischargeRewrite,
    discharge_computation,
    discharge_module,
    installs_handler,
)
from quivers.qiec.effect_law_schema import (
    EffectLawBundle,
    EffectLawEvidence,
    EffectLawObligation,
    _module_digest,
)
from quivers.qiec.effect_theories import decide_local_theory
from quivers.qiec.effect_laws import (
    FiniteEffectLawDecision,
    ScalarEffectLawDecision,
    check_finite_effect_law,
    check_scalar_effect_law,
)
from quivers.qiec.effect_stage_schema import (
    EffectClaimRecord,
    EffectDerivativeRequest,
    EffectHelperStageRecord,
    EffectNativeObservationEvidence,
    EffectRankedObservationRequest,
    EffectStageRecord,
    EffectTargetClaimEvidence,
    EffectTargetDerivativeEvidence,
    EffectTargetEvidence,
    EffectTargetHelperEvidence,
    EffectTargetOutputEvidence,
    EffectTargetOutputRecord,
    EffectTargetRankedEvidence,
    EffectWeightedValueEvidence,
    _ClaimStatus,
    _HELPER_MANIFEST_TARGETS,
    _HelperProjection,
    _NativeJvpOutcome,
    _NativeObservationStage,
    _Stage,
    _TargetProjection,
    _validate_claim_limits,
)
from quivers.qiec.program_runtime import computation_runtime
from quivers.qiec.execution import ExecutionResult, run_named
from quivers.qiec.finite_bernoulli_batch import (
    BernoulliBatchLinearization,
    BernoulliBatchPlan,
    BernoulliRowReplay,
    plan_bernoulli_batch,
)
from quivers.qiec.finite_elimination import (
    FiniteAlgebra,
    RankedWeightedAddressEvidence,
    _ranked_weighted_address_evidence,
)
from quivers.qiec.finite_marginalization import _checked_finite_unit, _prior_histories
from quivers.qiec.handler_carriers import HandlerCarrierShape, classify_handler_carrier
from quivers.qiec.identifiers import ComputationId
from quivers.qiec.handler_interchange import (
    FiniteHandlerInterchange,
    check_finite_handler_interchange,
)
from quivers.qiec.laws import (
    FiniteLawDecision,
    FiniteLawLimit,
    FiniteLawUnsupported,
    FiniteValue,
    _validate_limit,
)
from quivers.qiec.module import (
    QiecModule,
    _execution_reachability,
    installed_handlers,
    program_computations,
    reached_handlers,
    validate_module,
)
from quivers.qiec.normal_piecewise_pathwise import (
    NormalPiecewisePathwisePlan,
    plan_normal_piecewise_pathwise,
)
from quivers.qiec.polynomial_laws import PolynomialLawLimit, PolynomialLawUnsupported
from quivers.qiec.programs import ProgramEntry
from quivers.qiec.ranked_elimination import (
    RankedWeightedEliminationCheck,
    check_ranked_weighted_elimination,
)
from quivers.qiec.rational_laws import RationalLawLimit, RationalLawUnsupported
from quivers.qiec.shared_continuation import (
    SharedForkLimit,
    SharedForkPlan,
    SharedForkUnsupported,
    specialize_shared_fork,
)
from quivers.qiec.pullback_execution import (
    PullbackExecution,
    PullbackRequest,
    PullbackTargetArtifact,
    _select_pullback,
)
from quivers.qiec.terms import LiteralValue, Return, TupleValue
from quivers.qiec.types import BOOL, UNIT, product_type
from quivers.qiec.weighted_value_projection import (
    WeightedValueProjection,
    WeightedValueRequest,
    _select_weighted_value,
)

if TYPE_CHECKING:
    from quivers.dsl.ast_nodes import Module
    from quivers.transpile.ir import IRProgram

type _Decision = FiniteEffectLawDecision | ScalarEffectLawDecision


@dataclass(frozen=True, slots=True)
class EffectLawReport:
    """The result of checking one declared obligation against its source.

    Parameters
    ----------
    obligation : EffectLawObligation
        The exact requested equation, handler, method, and guard conditions.
    decision : FiniteEffectLawDecision or ScalarEffectLawDecision or None
        The freshly checked result, including a witness when the law fails.
    reason : str or None
        Why the checker could not decide the obligation, if it could not.
    declared_evidence : EffectLawEvidence or None
        The test or assumption attached to this exact source.
    """

    obligation: EffectLawObligation
    decision: _Decision | None
    reason: str | None
    declared_evidence: EffectLawEvidence | None = None

    @property
    def status(self) -> _ClaimStatus:
        """The result of the check.

        Returns
        -------
        _ClaimStatus
            Whether the law was checked, refuted, or left unresolved.
        """
        if self.decision is None:
            return "unresolved"
        return "checked" if self.decision.certified else "refuted"


@dataclass(frozen=True, slots=True)
class EffectInterchangeReport:
    """The returned-value observation of one requested finite interchange.

    Parameters
    ----------
    statement : FiniteHandlerInterchange
        The two named computations whose installation orders are compared.
    decision : FiniteLawDecision or None
        The result of the finite comparison when it can be decided.
    reason : str or None
        The obstacle to deciding the interchange, if there is one.
    name : str or None
        The name of an interchange declared in source, if any.
    """

    statement: FiniteHandlerInterchange
    decision: FiniteLawDecision | None
    reason: str | None
    name: str | None = None

    @property
    def status(self) -> _ClaimStatus:
        """The status of the returned-value comparison.

        Returns
        -------
        _ClaimStatus
            Whether the interchange was checked, refuted, or left unresolved.
        """
        if self.decision is None:
            return "unresolved"
        return "checked" if self.decision.counterexample is None else "refuted"


@dataclass(frozen=True, slots=True)
class EffectExecutionStage:
    """One source computation reached in the selected execution graph.

    Parameters
    ----------
    computation : ComputationId
        The original checked identity, preserved by lowering.
    stage : {"direct", "handler-discharge", "recursive-state", "evidence-passing", "reference", "source-handler", "program-plan"}
        `direct` has no local rewrite. Ordinary discharge uses `reference`
        for a retained handler and names its obstacle. A target retaining
        a source handler uses `source-handler` at its original installation.
        A direct caller can reach a computation at another stage.
        `program-plan` is the target's probabilistic statement plan.
    rewrite : DischargeRewrite or None
        The checked transformation and its companions, if one ran.
    obstacle : DischargeObstacle or None
        The reason a handler remains for reference execution.
    """

    computation: ComputationId
    stage: _Stage
    rewrite: DischargeRewrite | None = None
    obstacle: DischargeObstacle | None = None


@dataclass(frozen=True, slots=True)
class EffectJvpCheck:
    """A pointwise comparison of exact source and staged derivatives.

    Parameters
    ----------
    computation : ComputationId
        The checked source identity selected for both evaluations.
    arguments : tuple[int or Fraction, ...]
        The source coordinates in parameter order.
    direction : tuple[int or Fraction, ...]
        The supplied tangent in that order.
    source : ExactJvp or None
        The source machine's result when it admits the calculation.
    staged : ExactJvp or None
        The selected staged graph's result under the same calculation.
    source_obstacle : str or None
        The actual derivative refusal in the source graph, if any.
    staged_obstacle : str or None
        The actual derivative refusal in the staged graph, if any.
    """

    computation: ComputationId
    arguments: tuple[int | Fraction, ...]
    direction: tuple[int | Fraction, ...]
    source: ExactJvp | None
    staged: ExactJvp | None
    source_obstacle: str | None
    staged_obstacle: str | None

    @property
    def status(self) -> _ClaimStatus:
        """Report whether the two actual observations agree.

        Returns
        -------
        _ClaimStatus
            Whether both results agree, differ, or a result is unavailable.
        """
        if self.source is None or self.staged is None:
            return "unresolved"
        return "checked" if self.source == self.staged else "refuted"


@dataclass(frozen=True, slots=True)
class EffectOutputJvpCheck:
    """An output-only scalar comparison and the graph selected for it.

    Parameters
    ----------
    comparison : EffectJvpCheck
        The actual exact source and selected graph observations, or their
        named refusals, at the requested point and direction.
    stage : {"ordinary", "shared-fork"} or None
        The graph used for the staged observation. Ordinary selects the
        graph of the existing plan, including a retained reference graph
        when the older output-only comparison allows it. None means the
        requested staged representation was unavailable before evaluation.
    ordinary_growth : DischargeObstacle or None
        The independently checked growth obstacle of the selected source
        entry, when it triggered an alternate check.
    shared_fork : SharedForkPlan or None
        The freshly checked residual and its nominal fork evidence, when
        that graph was selected.
    """

    comparison: EffectJvpCheck
    stage: Literal["ordinary", "shared-fork"] | None
    ordinary_growth: DischargeObstacle | None
    shared_fork: SharedForkPlan | None


@dataclass(frozen=True, slots=True)
class EffectTargetReport:
    """An actual export outcome with scoped derivative evidence.

    Parameters
    ----------
    target : str
        The requested public target key.
    computation : ComputationId
        The source entry whose execution stages are reported.
    projection : {"source", "discharged", "program-plan"} or None
        The selected standalone QIEC graph or probabilistic program plan.
    stages : tuple[EffectExecutionStage, ...]
        Source entries reached by a standalone graph, or the selected
        program entry carrying the probabilistic statement stage.
    refusals : tuple[str, ...]
        The target's named refusal kinds, if the export failed.
    detail : str or None
        The backend diagnostic including any failed hypothesis.
    laws : tuple[EffectLawReport, ...]
        The plan's source law reports and their existing evidence.
    native_jvp : EffectJvpCheck or None
        Requested exact comparison of source and selected QIEC graph.
    derivative_rule : RationalDerivativeDeclaration or None
        The nominal source derivative formula, if requested.
    rule_decision : RationalDerivativeDecision or None
        The exact recheck of that formula against the actual source.
    rule_obstacle : str or None
        The reason the source formula could not be checked, if any.
    external_derivative : DerivativeSemantics
        The report for the emitted backend's derivative. Emission and
        QIEC checks provide no evidence about that derivative.
    helper_projection : {"source", "discharged"} or None
        Whether the QIEC helper graph has any checked discharge rewrites.
    native_obstacle : str or None
        The named hypothesis blocking a requested comparison when its
        target stage does not emit a comparable scalar QIEC graph.
    _artifact_digest : str or None
        SHA-256 of successfully emitted bytes for a target receipt.
    _helper_stages : tuple of EffectHelperStageRecord
        Emitted helper stages when requested by the portable helper receipt.
    _output_layout : tuple or None
        The emitted locals and result layout when output evidence is requested.
    """

    target: str
    computation: ComputationId
    projection: _TargetProjection | None
    stages: tuple[EffectExecutionStage, ...]
    refusals: tuple[str, ...]
    detail: str | None
    laws: tuple[EffectLawReport, ...]
    native_jvp: EffectJvpCheck | None
    derivative_rule: RationalDerivativeDeclaration | None
    rule_decision: RationalDerivativeDecision | None
    rule_obstacle: str | None
    external_derivative: DerivativeSemantics
    helper_projection: _HelperProjection | None = None
    native_obstacle: str | None = None
    _artifact_digest: str | None = field(default=None, compare=False, repr=False)
    _helper_stages: tuple[EffectHelperStageRecord, ...] = field(
        default=(), compare=False, repr=False
    )
    _output_layout: (
        tuple[tuple[str, ...], Literal["single", "tuple", "array"]] | None
    ) = field(default=None, compare=False, repr=False)


@dataclass(frozen=True, slots=True)
class EffectTargetClassification:
    """The existing checked observations from one target emission.

    The receipts retain their ordinary independent verification methods.
    They name the same artifact or refusal under the same entry and target.

    Parameters
    ----------
    claims
        The source-bound emission and all independently checked law and
        interchange claims, in the plan's request order.
    helpers
        The definitions the actual target selected, when its selector is
        covered by the helper receipt.
    helper_obstacle
        The reason a registered target has no supported helper manifest.
    derivative
        The existing native comparison and source rule receipt when explicitly
        requested for this target.
    diagnostic
        The renderer or emitter's diagnostic when the export was refused.
    outputs
        Coordinates and derivative scope for the checked program's named
        returns, when the source entry declares any.
    """

    claims: EffectTargetClaimEvidence
    helpers: EffectTargetHelperEvidence | None
    helper_obstacle: str | None
    derivative: EffectTargetDerivativeEvidence | None
    diagnostic: str | None
    outputs: EffectTargetOutputEvidence | None = None

    def __post_init__(self) -> None:
        """Check that all present receipts identify the same observation.

        Raises
        ------
        ValueError
            If components name different emissions or omit a helper outcome.
        """
        emission = self.claims.emission
        expected_obstacle = (
            None
            if emission.target in _HELPER_MANIFEST_TARGETS
            else f"qiec:target-helper:manifest-unavailable:{emission.target}"
        )
        if (
            self.helper_obstacle != expected_obstacle
            or (self.helpers is None) != (expected_obstacle is not None)
            or (self.helpers is not None and self.helpers.emission != emission)
            or (self.derivative is not None and self.derivative.emission != emission)
            or (
                self.outputs is not None
                and (
                    self.outputs.emission != emission
                    or self.outputs.derivative != self.derivative
                )
            )
        ):
            raise ValueError("target classification components disagree on emission")

    @property
    def emission(self) -> EffectTargetEvidence:
        """Read the common source, stages, and artifact identity.

        Returns
        -------
        EffectTargetEvidence
            The actual target observation for this entry.
        """
        return self.claims.emission

    @property
    def external_derivative(self) -> DerivativeSemantics:
        """Read the external status established by this emission path.

        Returns
        -------
        DerivativeSemantics
            The record of unverified external derivatives or an export refusal.
        """
        return self.emission.external_derivative


@dataclass(frozen=True, slots=True)
class EffectBernoulliBatchCheck:
    """An executed native finite Bernoulli batch on a checked discharged owner.

    The `finite-bernoulli-batch` stage uses exact scalar basis replays.

    Parameters
    ----------
    source_digest, discharged_digest : str
        The canonical source and actual discharged module digests.
    batch : BernoulliBatchPlan
        The selected computation's exact batch with its addressed row laws
        and measured source work.
    shared_direction, row_directions : tuple
        The exact shared tangent and the local tangents in row order.
    exact : tuple[ExactJvp, ...]
        The expectation and its directional derivative for each row.
    """

    source_digest: str
    discharged_digest: str
    batch: BernoulliBatchPlan
    shared_direction: tuple[int | Fraction, ...]
    row_directions: tuple[tuple[int | Fraction, ...], ...]
    exact: tuple[ExactJvp, ...]
    stage: str = field(default="finite-bernoulli-batch", init=False)


@dataclass(frozen=True, slots=True)
class EffectScalarObservationRequest:
    """Select an exact scalar returned-value and JVP comparison.

    Parameters
    ----------
    arguments, direction : tuple of int or Fraction
        The exact point and tangent in source parameter order.
    allow_shared_fork : bool
        Allow shared suffixes when the selected entry exceeds ordinary
        discharge growth. The observation concerns the scalar output.
    fuel : int
        Evaluator steps per source or staged run.
    max_terms, max_shots : int
        Retained terms and unfolded calls allowed in the shared stage.
    """

    arguments: tuple[int | Fraction, ...]
    direction: tuple[int | Fraction, ...]
    allow_shared_fork: bool = False
    fuel: int = 65_536
    max_terms: int = 2_048
    max_shots: int = 65_534


@dataclass(frozen=True, slots=True)
class EffectBernoulliAxisRequest:
    """Select the addressed law and exact first action of a Bernoulli row axis.

    Parameters
    ----------
    axis : str
        The namespace of the independent row histories.
    shared, rows : tuple
        Exact shared and row-local coordinates in source and row order.
    policies : tuple of SiteEstimator
        The original nominal enumeration policies.
    shared_direction, row_directions : tuple
        Exact tangents in the same order as their coordinates.
    max_rows, max_paths : int
        Row cap and complete history cap per scalar traversal.
    max_work, max_comparison_work : int
        Hard evaluator-step caps for the staged basis schedule and
        the extra source and staged directional replay schedules.
    fuel : int
        Evaluator steps per replay prefix, including partial histories.
    """

    axis: str
    shared: tuple[int | Fraction, ...]
    rows: tuple[tuple[int | Fraction, ...], ...]
    policies: tuple[SiteEstimator, ...]
    shared_direction: tuple[int | Fraction, ...]
    row_directions: tuple[tuple[int | Fraction, ...], ...]
    max_rows: int = 256
    max_paths: int = 256
    max_work: int = 1_000_000
    max_comparison_work: int = 1_000_000
    fuel: int = 50_000


@dataclass(frozen=True, slots=True)
class EffectBernoulliAxisAtom:
    """One complete outward Random history and its exact directional data.

    Parameters
    ----------
    tape : BernoulliRowReplay
        The axis, original ordinal, full Random addresses and outcomes.
    mass : ExactJvp
        The probability and its derivative at the requested input.
    payoff : ExactJvp
        The returned value and its derivative with those choices fixed.
    """

    tape: BernoulliRowReplay
    mass: ExactJvp
    payoff: ExactJvp


@dataclass(frozen=True, slots=True)
class EffectBernoulliAxisObservation:
    """Compare the original Random law to the actual exact discharged axis.

    The source and staged histories concern the selected Random instance.
    The scalar and axis comparisons make no claim about external targets.

    Parameters
    ----------
    axis : EffectBernoulliBatchCheck
        The selected exact staged basis computation and its row JVPs.
    source, staged : tuple of tuple of EffectBernoulliAxisAtom
        Complete ordered atom observations from the two separate executions.
    source_exact, staged_exact : tuple of ExactJvp
        The two scalar schedules' row expectations and directional actions.
    source_steps, staged_steps : int
        Reference ticks counted in the extra directional traversals.
        The staged basis schedule has a separate count in axis.batch.
    difference : str or None
        The first named difference, including the row ordinal.
    """

    axis: EffectBernoulliBatchCheck
    source: tuple[tuple[EffectBernoulliAxisAtom, ...], ...]
    staged: tuple[tuple[EffectBernoulliAxisAtom, ...], ...]
    source_exact: tuple[ExactJvp, ...]
    staged_exact: tuple[ExactJvp, ...]
    source_steps: int
    staged_steps: int
    difference: str | None

    @property
    def status(self) -> Literal["checked", "refuted"]:
        """Give the result of comparing the observed addressed laws.

        Returns
        -------
        {"checked", "refuted"}
            Whether the actual observations agree.
        """
        return "checked" if self.difference is None else "refuted"


@dataclass(frozen=True, slots=True, eq=False)
class EffectBernoulliTensorReplayCheck:
    """One physical tensor replay and its working-precision fixed-tape JVP.

    The native observation has stage `bernoulli-tensor-replay`.

    Parameters
    ----------
    source_digest, discharged_digest : str
        The canonical source and the recomputed discharged module digests.
    computation : ComputationId
        The nominal source entry preserved by discharge.
    shared, rows : torch.Tensor
        Detached copies of the shared and local working-precision inputs.
    shared_direction, row_directions : torch.Tensor
        Detached copies of the matching directional inputs.
    replay : BernoulliTensorResult
        The observed row values, per-occurrence log scores, complete
        addressed tapes and native evaluator counters.
    value_jvp, log_score_jvp : torch.Tensor
        The observed directional derivatives with the tapes held fixed.
    max_rows, fuel : int
        The configured row and physical evaluator step caps.
    allow_disjoint_replay : bool
        Whether the requested replay permits different original addresses
        in the two checked constructor cohorts.
    """

    source_digest: str
    discharged_digest: str
    computation: ComputationId
    shared: torch.Tensor
    rows: torch.Tensor
    shared_direction: torch.Tensor
    row_directions: torch.Tensor
    replay: BernoulliTensorResult
    value_jvp: torch.Tensor
    log_score_jvp: torch.Tensor
    max_rows: int
    fuel: int
    allow_disjoint_replay: bool = False
    stage: str = field(default="bernoulli-tensor-replay", init=False)


@dataclass(frozen=True, slots=True)
class _ProgramTargetSource:
    """A compiler-owned source snapshot bound to its checked program graph.

    Parameters
    ----------
    parsed : Module
        The parsed program that the compiler checked.
    checked_digest : str
        The canonical digest of the checked program module.
    """

    parsed: Module
    checked_digest: str


@dataclass(frozen=True, slots=True)
class _ClaimRequest:
    """The independent inputs to all law and interchange checks of a plan.

    Parameters
    ----------
    bundle : EffectLawBundle
        The checked module and canonical ordered law obligations.
    interchanges : tuple[FiniteHandlerInterchange, ...]
        All requested wrapper pairs in order.
    law_evidence : tuple[EffectLawEvidence, ...]
        Detached test or assumption declarations for those exact obligations.
    max_assignments, max_work, fuel : int
        Finite assignment, scalar work, and interpreter fuel limits.
    interchange_names : tuple[str, ...]
        Source names for the leading block of authored interchanges.
    authored : frozenset[EffectLawObligation]
        The obligations of laws written in the source, which compilation
        has already decided; each is reported from that one judgement.
    """

    bundle: EffectLawBundle
    interchanges: tuple[FiniteHandlerInterchange, ...]
    law_evidence: tuple[EffectLawEvidence, ...]
    max_assignments: int
    max_work: int
    fuel: int
    interchange_names: tuple[str, ...] = ()
    authored: frozenset[EffectLawObligation] = frozenset()


@dataclass(frozen=True, slots=True)
class EffectPlan:
    """A view of the source, carrier analysis, law results, and discharge.

    Parameters
    ----------
    bundle : EffectLawBundle
        The checked source and all the law obligations requested for it.
    computation : ComputationId
        The selected source computation.
    carriers : tuple[HandlerCarrierShape, ...]
        Carrier shapes for handlers in the computation's checked call graph.
    laws : tuple[EffectLawReport, ...]
        One result per requested obligation, regardless of reachability
        from the selected computation.
    discharge : DischargedModule
        The result of ordinary checked discharge, including its obstacles.
        Ordinary discharge applies its own checked rules.
    interchanges : tuple[EffectInterchangeReport, ...]
        Returned-value observations from independently checked finite interchanges.
    stages : tuple[EffectExecutionStage, ...]
        The stages of reachable source computations in the discharged
        graph. Generated computations appear on their originating rewrite.
    _program_source : object or None
        The compiler's parsed program source and the digest of the checked
        QIEC module compiled from it. Direct QIEC plans have neither.
    _claim_request : object or None
        The independent request and bounds for rechecking all recorded claims.
    """

    bundle: EffectLawBundle
    computation: ComputationId
    carriers: tuple[HandlerCarrierShape, ...]
    laws: tuple[EffectLawReport, ...]
    discharge: DischargedModule
    interchanges: tuple[EffectInterchangeReport, ...] = ()
    stages: tuple[EffectExecutionStage, ...] = ()
    _program_source: object | None = field(default=None, compare=False, repr=False)
    _claim_request: object | None = field(default=None, compare=False, repr=False)

    def _with_program_source(self, source: Module) -> EffectPlan:
        """Retain the compiler's source bound to this exact checked graph.

        Parameters
        ----------
        source : Module
            The compiler's own parsed source for the checked module.

        Returns
        -------
        EffectPlan
            The same checked report with a bound public program input.
        """
        return replace(
            self,
            _program_source=_ProgramTargetSource(
                source, _module_digest(self.bundle.module)
            ),
        )

    def check_jvp(
        self,
        arguments: tuple[int | Fraction, ...],
        direction: tuple[int | Fraction, ...],
        *,
        fuel: int = 65_536,
    ) -> EffectJvpCheck:
        """Compare exact scalar JVPs in the source and staged QIEC graphs.

        Both evaluations use the selected source identity. The reported
        equality concerns the exact supplied point and direction in the
        regular scalar fragment.

        Parameters
        ----------
        arguments : tuple[int or Fraction, ...]
            Exact input coordinates in source order.
        direction : tuple[int or Fraction, ...]
            Exact tangent coordinates in the same order.
        fuel : int
            Reference steps allowed independently in each graph.

        Returns
        -------
        EffectJvpCheck
            Both results or the specified refusals at the point.

        Raises
        ------
        ValueError
            If the computation identity, inputs, or fuel are invalid.
        """
        return _compare_jvp(
            self.bundle.module,
            self.discharge.module,
            self.computation,
            arguments,
            direction,
            fuel,
        )

    def check_output_jvp(
        self,
        arguments: tuple[int | Fraction, ...],
        direction: tuple[int | Fraction, ...],
        *,
        fuel: int = 65_536,
        max_terms: int = 2_048,
        max_shots: int = 65_534,
    ) -> EffectOutputJvpCheck:
        """Compare scalar outputs, trying a shared fork after local growth.

        Only the selected source entry's ordinary growth obstacle can
        select a shared fork. The report compares exact values and
        tangents at the requested point. This check leaves the ordinary
        execution stages, trace and target evidence untouched.

        Parameters
        ----------
        arguments : tuple[int or Fraction, ...]
            Exact input coordinates in source order.
        direction : tuple[int or Fraction, ...]
            Exact tangent coordinates in that order.
        fuel : int
            Reference steps independently allowed in each graph.
        max_terms : int
            Bound on the alternative's retained computation nodes.
        max_shots : int
            Bound on the alternative's unfolded calls.

        Returns
        -------
        EffectOutputJvpCheck
            The selected observation and exact results or named refusals.

        Raises
        ------
        ValueError
            If inputs or bounds are invalid, or the plan's recorded
            growth status disagrees with the checked source.
        """
        _validate_limit("fuel", fuel)
        _validate_limit("max_terms", max_terms)
        _validate_limit("max_shots", max_shots)
        source = self.bundle.module
        owner = next(
            (item for item in source.computations if item.id == self.computation), None
        )
        if owner is None:
            raise ValueError("the effect plan does not name a source computation")

        attested = (
            discharge_computation(owner, source) if installs_handler(owner) else None
        )
        growth = (
            attested
            if isinstance(attested, DischargeObstacle) and attested.kind == "growth"
            else None
        )
        recorded = self.discharge.obstacle(owner.name)
        recorded_growth = (
            recorded if recorded is not None and recorded.kind == "growth" else None
        )
        if growth != recorded_growth:
            raise ValueError(
                "the effect plan's growth obstacle differs from checked source"
            )

        if growth is None:
            comparison = self.check_jvp(arguments, direction, fuel=fuel)
            return EffectOutputJvpCheck(comparison, "ordinary", None, None)
        if owner not in self.discharge.module.computations:
            raise ValueError(
                "the effect plan's growth entry differs from checked source"
            )

        try:
            shared = specialize_shared_fork(
                source, self.computation, max_terms=max_terms, max_shots=max_shots
            )
        except SharedForkUnsupported as error:
            reason = "limit" if isinstance(error, SharedForkLimit) else "scope"
            comparison = _compare_jvp(
                source,
                None,
                self.computation,
                arguments,
                direction,
                fuel,
                unavailable=f"qiec:shared-fork:{reason}: {error}",
            )
            return EffectOutputJvpCheck(comparison, None, growth, None)

        comparison = _compare_jvp(
            source, shared.module, self.computation, arguments, direction, fuel
        )
        return EffectOutputJvpCheck(comparison, "shared-fork", growth, shared)

    def check_native_observation(
        self,
        request: EffectScalarObservationRequest | EffectBernoulliAxisRequest,
    ) -> EffectOutputJvpCheck | EffectBernoulliAxisObservation:
        """Execute the native comparison selected by an explicit request.

        A scalar request compares returned values and directional actions.
        A reachable retained reference obstacle leaves the staged scalar
        observation unresolved unless a checked shared fork is selected.
        An addressed axis request compares original and selected
        Random histories through exact scalar and staged basis execution.
        Each request has its own stages, observations and resource bounds.

        Parameters
        ----------
        request : EffectScalarObservationRequest or EffectBernoulliAxisRequest
            The selected observation and its independently chosen inputs.

        Returns
        -------
        EffectOutputJvpCheck or EffectBernoulliAxisObservation
            The executed scope and its exact comparison results.

        Raises
        ------
        ValueError
            If arguments, bounds or the plan's checked discharge are invalid.
        TypeError
            If the observation request has an unsupported type.
        JvpUnsupported
            If an addressed graph, operation or regularity condition is outside
            the finite axis fragment.
        JvpLimit
            If the addressed axis or directional comparison reaches a limit.
        """
        if isinstance(request, EffectBernoulliAxisRequest):
            return self._check_bernoulli_axis_observation(request)
        if not isinstance(request, EffectScalarObservationRequest):
            raise TypeError(
                "a native observation needs a scalar or Bernoulli axis request"
            )
        if type(request.allow_shared_fork) is not bool:
            raise ValueError("shared-fork selection must be Boolean")
        _validate_limit("fuel", request.fuel)
        source = self.bundle.module
        fresh = discharge_module(source)
        if fresh != self.discharge or _module_digest(fresh.module) != _module_digest(
            self.discharge.module
        ):
            raise ValueError("native observation needs the plan's checked discharge")

        retained = tuple(
            (stage.computation, stage.obstacle)
            for stage in _ordinary_stages(source, fresh, self.computation)
            if stage.stage == "reference" and stage.obstacle is not None
        )
        if request.allow_shared_fork:
            _validate_limit("max_terms", request.max_terms)
            _validate_limit("max_shots", request.max_shots)
            if any(
                entry == self.computation and obstacle.kind == "growth"
                for entry, obstacle in retained
            ):
                return self.check_output_jvp(
                    request.arguments,
                    request.direction,
                    fuel=request.fuel,
                    max_terms=request.max_terms,
                    max_shots=request.max_shots,
                )
        if retained:
            _, obstacle = retained[0]
            comparison = _compare_jvp(
                source,
                None,
                self.computation,
                request.arguments,
                request.direction,
                request.fuel,
                unavailable=(
                    "qiec:native-observation:retained-reference:"
                    f"{obstacle.kind}:{obstacle.computation}"
                ),
            )
            return EffectOutputJvpCheck(comparison, None, None, None)
        return EffectOutputJvpCheck(
            self.check_jvp(request.arguments, request.direction, fuel=request.fuel),
            "ordinary",
            None,
            None,
        )

    def _check_bernoulli_axis_observation(
        self, request: EffectBernoulliAxisRequest
    ) -> EffectBernoulliAxisObservation:
        """Execute independent raw and staged directional Bernoulli witnesses.

        Parameters
        ----------
        request : EffectBernoulliAxisRequest
            The exact addressed row request and distinct evaluator bounds.

        Returns
        -------
        EffectBernoulliAxisObservation
            The actual side observations and first disagreement, if any.

        Raises
        ------
        ValueError
            If an input, policy, shape, bound or checked owner is invalid.
        JvpUnsupported
            If either graph or an active operation leaves the checked fragment.
        JvpLimit
            If the axis or one of the separately charged traversals is too large.
        """
        _validate_limit("max_comparison_work", request.max_comparison_work)
        axis = self.check_bernoulli_batch(
            request.axis,
            request.shared,
            request.rows,
            request.policies,
            shared_direction=request.shared_direction,
            row_directions=request.row_directions,
            max_rows=request.max_rows,
            max_paths=request.max_paths,
            max_work=request.max_work,
            fuel=request.fuel,
        )
        source_atoms: list[tuple[EffectBernoulliAxisAtom, ...]] = []
        staged_atoms: list[tuple[EffectBernoulliAxisAtom, ...]] = []
        source_exact: list[ExactJvp] = []
        staged_exact: list[ExactJvp] = []
        work = _BernoulliWork(request.max_comparison_work, "Bernoulli axis comparison")
        source_steps = staged_steps = 0
        difference = None
        for ordinal, (row, direction, support, expected) in enumerate(
            zip(
                axis.batch.row_points,
                axis.row_directions,
                axis.batch.paths,
                axis.exact,
                strict=True,
            )
        ):
            point = (*axis.batch.shared_point, *row)
            seed = (*axis.shared_direction, *direction)
            source = _checked_finite_unit(
                self.bundle.module,
                self.computation,
                point,
                seed,
                request.policies,
                request.max_paths,
                request.fuel,
                work=work,
            )
            source_steps += source.source_steps
            staged = _checked_finite_unit(
                self.discharge.module,
                self.computation,
                point,
                seed,
                request.policies,
                request.max_paths,
                request.fuel,
                work=work,
            )
            staged_steps += staged.source_steps

            before, after = (
                tuple(
                    EffectBernoulliAxisAtom(
                        BernoulliRowReplay(request.axis, ordinal, history), mass, payoff
                    )
                    for history, mass, payoff in _prior_histories(witness.tree)
                )
                for witness in (source, staged)
            )
            source_atoms.append(before)
            staged_atoms.append(after)
            source_exact.append(source.exact)
            staged_exact.append(staged.exact)
            if difference is None:
                fixed = BernoulliBatchLinearization(
                    len(axis.batch.shared_point), tuple(path.action for path in support)
                )
                tangents = fixed.jvp(axis.shared_direction, (direction,) * len(support))
                axis_payoff = tuple(
                    ExactJvp(path.action.value, tangent)
                    for path, tangent in zip(support, tangents, strict=True)
                )
                observations = (
                    (
                        "address",
                        tuple(atom.tape for atom in before),
                        tuple(atom.tape for atom in after),
                    ),
                    (
                        "axis-address",
                        tuple(atom.tape for atom in after),
                        tuple(path.tape for path in support),
                    ),
                    (
                        "mass",
                        tuple(atom.mass.value for atom in before),
                        tuple(atom.mass.value for atom in after),
                    ),
                    (
                        "mass-jvp",
                        tuple(atom.mass.tangent for atom in before),
                        tuple(atom.mass.tangent for atom in after),
                    ),
                    (
                        "axis-mass",
                        tuple(atom.mass.value for atom in after),
                        tuple(path.probability for path in support),
                    ),
                    (
                        "payoff",
                        tuple(atom.payoff.value for atom in before),
                        tuple(atom.payoff.value for atom in after),
                    ),
                    (
                        "payoff-jvp",
                        tuple(atom.payoff.tangent for atom in before),
                        tuple(atom.payoff.tangent for atom in after),
                    ),
                    ("axis-payoff", tuple(atom.payoff for atom in after), axis_payoff),
                    ("expectation", source.exact, staged.exact),
                    ("axis-expectation", staged.exact, expected),
                )
                difference = next(
                    (
                        f"qiec:native-axis:{name}:{ordinal}"
                        for name, left, right in observations
                        if left != right
                    ),
                    None,
                )
        return EffectBernoulliAxisObservation(
            axis,
            tuple(source_atoms),
            tuple(staged_atoms),
            tuple(source_exact),
            tuple(staged_exact),
            source_steps,
            staged_steps,
            difference,
        )

    def native_observation_evidence(
        self, request: EffectScalarObservationRequest | EffectBernoulliAxisRequest
    ) -> EffectNativeObservationEvidence:
        """Record a fresh checked native observation under an exact request.

        Parameters
        ----------
        request : EffectScalarObservationRequest or EffectBernoulliAxisRequest
            The independently selected coordinates, policies and limits.

        Returns
        -------
        EffectNativeObservationEvidence
            The checked owner, actual stage and exact observation binding.

        Raises
        ------
        ValueError
            If the request is noncanonical, the plan is invalid, or the
            observation was refuted or could not be checked.
        TypeError
            If the request has no supported native observation form.
        JvpUnsupported
            If the selected addressed observation is outside its fragment.
        JvpLimit
            If the addressed observation reaches its work limit.
        """
        request_digest = _native_observation_request_digest(request)
        observed = self.check_native_observation(request)
        source_digest = _module_digest(self.bundle.module)
        stage: _NativeObservationStage
        if isinstance(observed, EffectBernoulliAxisObservation):
            if observed.difference is not None:
                raise ValueError(
                    f"native axis observation is refuted: {observed.difference}"
                )
            stage = "finite-bernoulli-batch"
            staged_digest = observed.axis.discharged_digest
            outcome = _native_axis_observation(observed)
        else:
            comparison = observed.comparison
            if comparison.status != "checked" or observed.stage is None:
                reason = (
                    comparison.staged_obstacle
                    or comparison.source_obstacle
                    or "exact results differ"
                )
                raise ValueError(
                    f"native scalar observation is {comparison.status}: {reason}"
                )
            stage = observed.stage
            shared = observed.shared_fork
            staged_digest = _module_digest(
                self.discharge.module if shared is None else shared.module
            )
            outcome = _native_scalar_observation(observed)
        return EffectNativeObservationEvidence(
            source_digest=source_digest,
            computation=self.computation,
            request_digest=request_digest,
            stage=stage,
            staged_digest=staged_digest,
            observation_digest=_native_digest(
                ("native-observation-v1", stage, outcome)
            ),
        )

    def verify_native_observation_evidence(
        self,
        evidence: EffectNativeObservationEvidence,
        *,
        request: EffectScalarObservationRequest | EffectBernoulliAxisRequest,
    ) -> EffectNativeObservationEvidence:
        """Repeat the actual native comparison under an independent request.

        Parameters
        ----------
        evidence : EffectNativeObservationEvidence
            The detached receipt to verify.
        request : EffectScalarObservationRequest or EffectBernoulliAxisRequest
            The verifier's own exact observation selection and bounds.

        Returns
        -------
        EffectNativeObservationEvidence
            The freshly checked matching receipt.

        Raises
        ------
        ValueError
            If the receipt differs, the request is invalid, or the
            comparison cannot be checked.
        TypeError
            If the request has no supported native observation form.
        JvpUnsupported
            If the selected addressed observation is outside its fragment.
        JvpLimit
            If the addressed observation reaches its work limit.
        """
        if evidence.request_digest != _native_observation_request_digest(request):
            raise ValueError("native observation evidence names a different request")
        if (
            evidence.source_digest != _module_digest(self.bundle.module)
            or evidence.computation != self.computation
        ):
            raise ValueError(
                "native observation evidence names a different checked source or entry"
            )
        observed = self.native_observation_evidence(request)
        if observed != evidence:
            raise ValueError(
                "native observation evidence disagrees with checked execution"
            )
        return observed

    def check_normal_piecewise_pathwise(
        self,
        arguments: tuple[int | Fraction, ...],
        direction: tuple[int | Fraction, ...],
        policies: tuple[SiteEstimator, ...],
        *,
        max_work: int = 65_536,
    ) -> NormalPiecewisePathwisePlan:
        """Check the continuous Normal pathwise derivative of the selected source.

        The check uses the original QIEC computation selected by the
        effect plan. It reports the expected return and directional
        derivative for one checked Normal site and affine payoff at the
        given point. The result concerns the source's Normal
        denotation and has the planner's exact fixed-noise action.

        Parameters
        ----------
        arguments, direction : tuple of int or Fraction
            The exact location and scale and their directional tangents,
            in source parameter order.
        policies : tuple of SiteEstimator
            One explicit reparam policy for the actual source site.
        max_work : int
            The exact polynomial work budget for checking both arms.

        Returns
        -------
        NormalPiecewisePathwisePlan
            The freshly checked source boundary, symbolic mean and
            directional derivative, and fixed-noise action.

        Raises
        ------
        ValueError
            If the source owner, exact inputs or bound are invalid.
        JvpUnsupported
            If the source or policy fails the continuous Normal check.
        JvpLimit
            If the exact coefficient or proof budget is exceeded.
        """
        return plan_normal_piecewise_pathwise(
            self.bundle.module,
            self.computation,
            arguments,
            direction,
            policies,
            max_work=max_work,
        )

    def check_bernoulli_batch(
        self,
        axis: str,
        shared: tuple[int | Fraction, ...],
        rows: tuple[tuple[int | Fraction, ...], ...],
        policies: tuple[SiteEstimator, ...],
        *,
        shared_direction: tuple[int | Fraction, ...],
        row_directions: tuple[tuple[int | Fraction, ...], ...],
        max_rows: int = 256,
        max_paths: int = 256,
        max_work: int = 1_000_000,
        fuel: int = 50_000,
    ) -> EffectBernoulliBatchCheck:
        """Execute an explicitly requested exact row axis after checked discharge.

        Parameters
        ----------
        axis : str
            The axis label for the original row and draw identities.
        shared, rows : tuple
            Exact shared inputs and local inputs in row order.
        policies : tuple[SiteEstimator, ...]
            Explicit enumeration policies for the selected source draws.
        shared_direction, row_directions : tuple
            Exact tangents matching the shared and local input shapes.
        max_rows, max_paths, max_work, fuel : int
            Bounds on rows, complete paths per scalar run, total accepted
            reference steps, and steps per source replay.

        Returns
        -------
        EffectBernoulliBatchCheck
            A native stage check with the actual row laws and exact
            expectation JVPs at the requested point and direction.

        Raises
        ------
        ValueError
            If the discharged module disagrees with ordinary discharge
            or an input, tangent, policy or bound is invalid.
        JvpUnsupported
            If the selected graph is outside the checked batch fragment.
        JvpBoundaryError
            If the scalar execution reaches an input equality boundary.
        JvpLimit
            If a bound on row evaluation or exact arithmetic is exceeded.
        """
        source = self.bundle.module
        discharged = discharge_module(source).module
        discharged_digest = _module_digest(discharged)
        if discharged_digest != _module_digest(self.discharge.module):
            raise ValueError("Bernoulli batch requires the plan's checked discharge")
        batch = plan_bernoulli_batch(
            discharged,
            self.computation,
            axis,
            shared,
            rows,
            policies,
            max_rows=max_rows,
            max_paths=max_paths,
            max_work=max_work,
            fuel=fuel,
        )
        tangents = batch.expected.jvp(shared_direction, row_directions)
        return EffectBernoulliBatchCheck(
            _module_digest(source),
            discharged_digest,
            batch,
            tuple(shared_direction),
            tuple(map(tuple, row_directions)),
            tuple(
                ExactJvp(value, tangent)
                for value, tangent in zip(batch.expected.values, tangents, strict=True)
            ),
        )

    def check_bernoulli_tensor_replay(
        self,
        axis: str,
        shared: torch.Tensor,
        rows: torch.Tensor,
        tapes: tuple[BernoulliRowReplay, ...],
        *,
        shared_direction: torch.Tensor,
        row_directions: torch.Tensor,
        max_rows: int = 256,
        fuel: int = 50_000,
        allow_disjoint_replay: bool = False,
    ) -> EffectBernoulliTensorReplayCheck:
        """Observe a fixed-tape JVP produced by native physical replay.

        The transform runs the regular tensor axis on the independently
        checked discharge. It observes finite values and per-request log
        scores and their directional derivatives in the tensor domain.
        Both tapes and dtype stay fixed in this observation. The scalar
        expectation comparison and portable target reports are separate.

        Parameters
        ----------
        axis : str
            The nominal row-axis label held by each tape.
        shared, rows : torch.Tensor
            The shared prefix and rows by local input coordinate.
        tapes : tuple of BernoulliRowReplay
            A complete addressed tape for each input row.
        shared_direction, row_directions : torch.Tensor
            Dense, finite directions in the matching dtype, shape and device.
        max_rows, fuel : int
            The physical maximum row count and aggregate replay step cap.
        allow_disjoint_replay : bool
            Allow the checked two-constructor case to replay different
            original requests in its reached row cohorts.

        Returns
        -------
        EffectBernoulliTensorReplayCheck
            The actual working-precision observation and physical work.

        Raises
        ------
        ValueError
            If the discharge, inputs, working domain or tapes are invalid.
        JvpUnsupported
            If the source is outside the tensor fragment or a directional
            result is nonfinite at working precision.
        JvpLimit
            If physical replay exceeds its row or step limit.
        """
        source = self.bundle.module
        discharged = discharge_module(source).module
        digest = _module_digest(discharged)
        if digest != _module_digest(self.discharge.module):
            raise ValueError(
                "Bernoulli tensor replay requires the plan's checked discharge"
            )

        physical = BernoulliTensorAxis(
            discharged,
            self.computation,
            axis,
            shared.numel(),
            max_rows=max_rows,
            fuel=fuel,
            allow_disjoint_replay=allow_disjoint_replay,
        )
        physical._inputs(shared, rows)
        for value, direction in ((shared, shared_direction), (rows, row_directions)):
            if (
                direction.shape != value.shape
                or direction.dtype != value.dtype
                or direction.device != value.device
                or direction.layout != torch.strided
                or not bool(torch.isfinite(direction.detach()).all())
            ):
                raise ValueError(
                    "Bernoulli tensor replay directions must be finite and match the input domain"
                )

        observed: tuple[tuple[BernoulliRowReplay, ...], int, int, int] | None = None

        def execute(
            shared_input: torch.Tensor, row_input: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            """Return the actual physical primal outputs for forward AD.

            Parameters
            ----------
            shared_input, row_input : torch.Tensor
                The working shared prefix and local inputs of this run.

            Returns
            -------
            tuple of torch.Tensor
                The working value and per-occurrence log score arrays.
            """
            nonlocal observed
            result = physical.replay(shared_input, row_input, tapes)
            observed = (
                result.tapes,
                result.source_passes,
                result.source_steps,
                result.lane_steps,
            )
            return result.values, result.log_scores

        primal, tangent = cast(
            tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
            torch.func.jvp(execute, (shared, rows), (shared_direction, row_directions)),
        )
        if any(not bool(torch.isfinite(item.detach()).all()) for item in primal):
            raise JvpUnsupported(
                "Bernoulli tensor replay output is outside working precision"
            )
        if any(not bool(torch.isfinite(item.detach()).all()) for item in tangent):
            raise JvpUnsupported(
                "Bernoulli tensor replay JVP is outside working precision"
            )
        assert observed is not None
        values, log_scores = (item.detach().clone() for item in primal)
        value_jvp, log_score_jvp = (item.detach().clone() for item in tangent)
        return EffectBernoulliTensorReplayCheck(
            source_digest=_module_digest(source),
            discharged_digest=digest,
            computation=self.computation,
            shared=shared.detach().clone(),
            rows=rows.detach().clone(),
            shared_direction=shared_direction.detach().clone(),
            row_directions=row_directions.detach().clone(),
            replay=BernoulliTensorResult(values, log_scores, *observed),
            value_jvp=value_jvp,
            log_score_jvp=log_score_jvp,
            max_rows=max_rows,
            fuel=fuel,
            allow_disjoint_replay=allow_disjoint_replay,
        )

    def select_pullback(self, request: PullbackRequest) -> PullbackExecution:
        """Select the returned primal and cotangent graph of this source entry.

        Parameters
        ----------
        request : PullbackRequest
            The original named reverse instance, handler and carrier, with an
            explicit returned-value observation and reverse mode.

        Returns
        -------
        PullbackExecution
            The independently checked graph for native or target execution.

        Raises
        ------
        ValueError
            If the request names a different entry or has an unknown mode.
        KernelError
            If the requested observation or source leaves the reverse fragment.
        """
        if (
            not isinstance(request, PullbackRequest)
            or request.computation != self.computation
        ):
            raise ValueError("pullback request must name this checked source entry")
        return _select_pullback(self.bundle.module, request)

    def verify_pullback_target(
        self, request: PullbackRequest, target: str, observed: PullbackTargetArtifact
    ) -> PullbackTargetArtifact:
        """Repeat source selection and emission under the caller's request.

        The artifact must bind the same source and selected graph, and carry
        exactly the emitted bytes.

        Parameters
        ----------
        request : PullbackRequest
            The caller's original source request.
        target : str
            The independently selected target.
        observed : PullbackTargetArtifact
            The artifact to check against that request and target.

        Returns
        -------
        PullbackTargetArtifact
            The independently selected and emitted artifact.

        Raises
        ------
        ValueError
            If the artifact does not match the source, request or output.
        KernelError
            If the request is outside the checked pullback domain.
        UnsupportedConstruct
            If the target cannot emit the checked graph.
        """
        if (
            type(observed) is not PullbackTargetArtifact
            or type(observed.code) is not bytes
        ):
            raise ValueError("an observed pullback artifact must carry emitted bytes")
        expected = self.select_pullback(request).emit_target(target)
        if observed != expected:
            raise ValueError(
                "pullback artifact differs from the checked source, request or bytes"
            )
        return expected

    def select_weighted_value(
        self, request: WeightedValueRequest
    ) -> WeightedValueProjection:
        """Select the isolated ordinary graph of a checked weighted value.

        Parameters
        ----------
        request : WeightedValueRequest
            The original entry, exact clause operators, observation, and limits.

        Returns
        -------
        WeightedValueProjection
            The executable returned-value graph and its preflight counts.

        Raises
        ------
        ValueError
            If the request names another source computation or has invalid limits.
        FiniteLawUnsupported
            If the source or requested observation is outside the fragment.
        FiniteLawLimit
            If either independent construction bound is exceeded.
        """
        if (
            not isinstance(request, WeightedValueRequest)
            or request.computation != self.computation
        ):
            raise ValueError(
                "weighted value request must name this checked source entry"
            )
        return _select_weighted_value(self.bundle.module, request)

    def verify_weighted_value_projection(
        self, request: WeightedValueRequest, observed: WeightedValueProjection
    ) -> WeightedValueProjection:
        """Rebuild a weighted projection against its independently expected request.

        Parameters
        ----------
        request : WeightedValueRequest
            The independently chosen original source and projection options.
        observed : WeightedValueProjection
            The selected graph and receipt to compare.

        Returns
        -------
        WeightedValueProjection
            The freshly checked projection.

        Raises
        ------
        ValueError
            If the receipt, graph, or independently requested selection differs.
        FiniteLawUnsupported
            If the source or observation is outside the fragment.
        FiniteLawLimit
            If the expected request exceeds a checked limit.
        """
        expected = self.select_weighted_value(request)
        if observed != expected or _module_digest(
            observed.executable
        ) != _module_digest(expected.executable):
            raise ValueError(
                "weighted value projection differs from the checked source or request"
            )
        return expected

    def weighted_value_evidence(
        self, request: WeightedValueRequest
    ) -> EffectWeightedValueEvidence:
        """Record the source-bound selection of an isolated weighted stage.

        Parameters
        ----------
        request : WeightedValueRequest
            The nominal source entry, operators, observation and work limits.

        Returns
        -------
        EffectWeightedValueEvidence
            The detached graph identity, source sites and structural counts.

        Raises
        ------
        ValueError
            If the request names another source computation or has invalid limits.
        FiniteLawUnsupported
            If the source or observation is outside the weighted fragment.
        FiniteLawLimit
            If selection exceeds a checked construction or occurrence limit.
        """
        projection = self.select_weighted_value(request)
        cost = projection.cost
        return EffectWeightedValueEvidence(
            source_digest=projection.source_digest,
            staged_digest=_module_digest(projection.executable),
            computation=self.computation,
            request_digest=_weighted_value_request_digest(request),
            stage=projection.stage,
            observation="returned-value",
            request_sites=projection.request_sites,
            resume_sites=projection.resume_sites,
            syntax_nodes=cost.syntax_nodes,
            operand_slots=cost.operand_slots,
            outer_operands=cost.outer_operands,
            requests=cost.requests,
            occurrences=cost.occurrences,
            leaves=cost.leaves,
        )

    def verify_weighted_value_evidence(
        self,
        evidence: EffectWeightedValueEvidence,
        *,
        request: WeightedValueRequest,
        executable: QiecModule | None = None,
    ) -> EffectWeightedValueEvidence:
        """Rebuild a detached weighted receipt under the verifier's request.

        Parameters
        ----------
        evidence : EffectWeightedValueEvidence
            The inert stage receipt.
        request : WeightedValueRequest
            The independently expected entry, operators, scope and limits.
        executable : QiecModule or None
            A separately received graph to compare by canonical encoding.

        Returns
        -------
        EffectWeightedValueEvidence
            The freshly rebuilt matching receipt.

        Raises
        ------
        ValueError
            If the source, request, graph or structural observations differ.
        TypeError
            If the receipt, request or executable has an unsupported type.
        FiniteLawUnsupported
            If the expected source or observation is outside the fragment.
        FiniteLawLimit
            If selection exceeds an independently expected limit.
        """
        if not isinstance(evidence, EffectWeightedValueEvidence) or not isinstance(
            request, WeightedValueRequest
        ):
            raise TypeError("weighted value verification needs a receipt and request")
        if executable is not None and not isinstance(executable, QiecModule):
            raise TypeError("weighted value verification needs a QIEC executable")
        if (
            evidence.source_digest != _module_digest(self.bundle.module)
            or evidence.computation != self.computation
        ):
            raise ValueError(
                "weighted value evidence names a different source or entry"
            )
        if evidence.request_digest != _weighted_value_request_digest(request):
            raise ValueError("weighted value evidence names a different request")
        expected = self.weighted_value_evidence(request)
        if evidence != expected:
            raise ValueError("weighted value evidence disagrees with checked selection")
        if (
            executable is not None
            and _module_digest(executable) != expected.staged_digest
        ):
            raise ValueError("weighted value executable differs from checked selection")
        return expected

    def check_ranked_weighted_addresses(
        self, algebra: FiniteAlgebra
    ) -> RankedWeightedAddressEvidence:
        """Check the static-site and shot-path projection of the source.

        This opt-in check uses the weighted factor recognizer on one
        closed entry without arguments. Its result describes the
        request and shot order of an ordinary native invocation.
        Dynamic frames and derivative evidence have separate contracts.

        Parameters
        ----------
        algebra : FiniteAlgebra
            The named addition and multiplication in the authored clause.
            The address check uses their identities and the pure helper
            graph. Algebra law verification belongs to finite elimination.

        Returns
        -------
        RankedWeightedAddressEvidence
            The verified source digest, nominal owners, sites, and rank.

        Raises
        ------
        FiniteLawUnsupported
            If the entry or its request lies outside the ranked source scope.
        """
        return _ranked_weighted_address_evidence(
            self.bundle.module, self.computation, algebra
        )

    def verify_ranked_weighted_address_evidence(
        self, evidence: RankedWeightedAddressEvidence, algebra: FiniteAlgebra
    ) -> RankedWeightedAddressEvidence:
        """Recompute a host address observation from its checked source owner.

        Parameters
        ----------
        evidence : RankedWeightedAddressEvidence
            The projected address description to verify.
        algebra : FiniteAlgebra
            The ordinary named operators in the source's weighted clause.

        Returns
        -------
        RankedWeightedAddressEvidence
            The freshly checked matching observation.

        Raises
        ------
        ValueError
            If the source, selected entry or recorded address facts differ.
        FiniteLawUnsupported
            If the entry is outside the checked ranked source scope.
        """
        observed = self.check_ranked_weighted_addresses(algebra)
        if (observed.source_digest, observed.computation) != (
            evidence.source_digest,
            evidence.computation,
        ):
            raise ValueError(
                "ranked weighted addresses name a different source or entry"
            )
        if observed != evidence:
            raise ValueError("ranked weighted addresses disagree with checked source")
        return observed

    def check_ranked_weighted_observation(
        self,
        algebra: FiniteAlgebra,
        *,
        observation: Literal["finite-answer", "addressed-trace"],
        formal_base: FiniteAlgebra | None = None,
        max_checks: int = 65_536,
        max_weighted_state_cells: int = 65_536,
        max_formal_checks: int = 65_536,
        fuel: int = 65_536,
    ) -> (
        tuple[
            Literal["ranked-weighted-state-tabulation"], RankedWeightedEliminationCheck
        ]
        | tuple[Literal["reference"], ExecutionResult]
    ):
        """Select and execute the ranked stage for the requested observation.

        A finite answer uses the certified ordered arithmetic of the ranked
        state table. An addressed trace uses the original checked source to
        observe every dynamic event, including calls and resumption paths.

        Parameters
        ----------
        algebra : FiniteAlgebra
            The named operations of the ranked weighted handler. The
            finite-answer query also checks the declared algebra and units.
        observation : {"finite-answer", "addressed-trace"}
            The exact finite answer or the original addressed execution.
        formal_base : FiniteAlgebra or None
            An optional base for a finite-answer query's formal dual proof.
        max_checks, max_weighted_state_cells, max_formal_checks : int
            The operator proof, state-cell and formal dual budgets for a
            finite-answer query.
        fuel : int
            The step limit for the complete reference invocation or for
            each checked call in finite tabulation.

        Returns
        -------
        tuple
            The selected stage and its actual result.

        Raises
        ------
        ValueError
            If the observation, options or a relevant limit is invalid.
        FiniteLawUnsupported
            If the selected source is outside the checked ranked fragment.
        FiniteAlgebraLawError
            If a finite answer requires an algebra equation that fails.
        FiniteLawLimit
            If finite proof or tabulation exceeds its bound.
        ExecutionFailure
            If the addressed reference invocation fails or exhausts its fuel.
        """
        if observation == "finite-answer":
            result = self.check_ranked_weighted_elimination(
                algebra,
                formal_base=formal_base,
                max_checks=max_checks,
                max_weighted_state_cells=max_weighted_state_cells,
                max_formal_checks=max_formal_checks,
                fuel=fuel,
            )
            return result.stage, result
        if observation != "addressed-trace":
            raise ValueError(f"unknown ranked weighted observation {observation!r}")
        if formal_base is not None:
            raise ValueError(
                "formal dual reporting requires the finite-answer observation"
            )

        if not isinstance(algebra, FiniteAlgebra):
            raise FiniteLawUnsupported(
                "ranked observation needs a declared finite algebra"
            )
        _validate_limit("fuel", fuel)
        self.check_ranked_weighted_addresses(algebra)
        source = self.bundle.module
        owner = next(
            item for item in source.computations if item.id == self.computation
        )
        return "reference", run_named(
            source,
            owner.name,
            runtime=computation_runtime(source, owner.name),
            fuel=fuel,
            record_trace=True,
        )

    def emit_ranked_weighted_observation(
        self,
        target: str,
        algebra: FiniteAlgebra,
        *,
        observation: Literal["finite-answer", "addressed-trace"],
        formal_base: FiniteAlgebra | None = None,
        max_checks: int = 65_536,
        max_weighted_state_cells: int = 65_536,
        max_formal_checks: int = 65_536,
        fuel: int = 65_536,
    ) -> tuple[RankedWeightedEliminationCheck, bytes]:
        """Emit the certified finite answer of a selected standalone entry.

        The ranked stage evaluates the closed finite answer before emission.
        The target receives one checked constant definition with the
        original computation identity. This artifact represents the
        returned value. Complete addressed execution belongs to the
        original source machine.

        Parameters
        ----------
        target : str
            The public backend key for the selected answer definition.
        algebra : FiniteAlgebra
            The exact semiring for the source's weighted clause.
        observation : {"finite-answer", "addressed-trace"}
            The artifact can answer a finite-answer observation. An
            addressed-trace request receives a target-stage refusal.
        formal_base : FiniteAlgebra or None
            An optional base for the finite answer's checked formal coefficients.
        max_checks, max_weighted_state_cells, max_formal_checks : int
            The operator proof, state-cell and formal dual bounds.
        fuel : int
            The machine step bound per checked call during tabulation.

        Returns
        -------
        tuple[RankedWeightedEliminationCheck, bytes]
            The selected finite stage and its emitted answer definition.
            Formal coefficients describe the finite algebra observation.

        Raises
        ------
        ValueError
            If the source identity, observation or a bound is invalid.
        UnsupportedConstruct
            If the requested stage or definition cannot be emitted.
        FiniteLawUnsupported
            If the selected factor is outside the supported ranked fragment.
        FiniteAlgebraLawError
            If the requested finite proof has an exact counterexample.
        FiniteLawLimit
            If tabulation or its proof exhausts a bound.
        """
        from panproto import PanprotoError

        from quivers.transpile._api import UnsupportedConstruct
        from quivers.transpile._entry import _emit_target, available_targets
        from quivers.transpile.ir import IRProgram
        from quivers.transpile.qiec_ir import lower_qiec_ir, project_for_target

        source = self.bundle.module
        owner = next(
            (item for item in source.computations if item.id == self.computation), None
        )
        if owner is None:
            raise ValueError("the effect plan does not name a source computation")
        targets = available_targets()
        if target not in targets:
            raise UnsupportedConstruct(
                target, [f"target:unknown:{target}:{','.join(targets)}"]
            )
        if observation == "addressed-trace":
            raise UnsupportedConstruct(
                f"qvr-{target}",
                [f"qiec:target-stage:ranked-addressed-trace:{owner.name}"],
            )
        if observation != "finite-answer":
            raise ValueError(f"unknown ranked weighted observation {observation!r}")
        if source.entries or source.gap:
            raise UnsupportedConstruct(
                f"qvr-{target}",
                [f"qiec:target-stage:ranked-answer-standalone:{owner.name}"],
            )

        proof = self.check_ranked_weighted_elimination(
            algebra,
            formal_base=formal_base,
            max_checks=max_checks,
            max_weighted_state_cells=max_weighted_state_cells,
            max_formal_checks=max_formal_checks,
            fuel=fuel,
        )
        (answer,) = proof.tabulation.result.factor.cells
        returned = owner.with_(body=Return(value=_ranked_answer_value(answer)))
        projected = QiecModule(
            module=source.module,
            source_protocol=source.source_protocol,
            computations=(returned,),
            erasure=source.erasure,
        )
        discharge = discharge_module(projected)
        ir = project_for_target(projected, discharge, target)
        target_plan = IRProgram(
            name=ir.module,
            inputs=(),
            body=(),
            module=ir,
            checked_qiec=lower_qiec_ir(source).to_data(),
        )
        if target not in _HELPER_MANIFEST_TARGETS or tuple(
            row.computation
            for row in _emitted_helper_stages(target_plan, target, projected, discharge)
        ) != (self.computation,):
            raise UnsupportedConstruct(
                f"qvr-{target}",
                [f"qiec:target-stage:ranked-answer-not-defined:{owner.name}"],
            )
        try:
            artifact = _emit_target(target_plan, target)
        except PanprotoError as error:
            raise UnsupportedConstruct(
                f"qvr-{target}", [f"qiec:target-emission:{type(error).__name__}"]
            ) from error
        return proof, artifact

    def target_ranked_weighted_evidence(
        self,
        request: EffectRankedObservationRequest,
        algebra: FiniteAlgebra,
        *,
        formal_base: FiniteAlgebra | None = None,
    ) -> EffectTargetRankedEvidence:
        """Record actual ranked target emission under a finite observation.

        Parameters
        ----------
        request : EffectRankedObservationRequest
            The target, observation and bounds.
        algebra : FiniteAlgebra
            The exact nominal finite operations and units.
        formal_base : FiniteAlgebra or None
            The optional independent algebra of the formal coefficients.

        Returns
        -------
        EffectTargetRankedEvidence
            The checked emission or its named target refusal.

        Raises
        ------
        ValueError
            If the source owner or algebra is invalid.
        FiniteLawUnsupported
            If the selected source leaves the ranked fragment.
        FiniteLawLimit
            If tabulation or its proof exhausts a bound.
        FiniteAlgebraLawError
            If a required algebraic equation fails.
        """
        from quivers.transpile._api import UnsupportedConstruct

        source = self.bundle.module
        validate_module(source)
        algebra_digest = _ranked_algebra_digest(algebra)
        formal_base_digest = (
            _ranked_algebra_digest(formal_base) if formal_base is not None else None
        )
        stage = tabulation_digest = artifact_digest = None
        refusals: tuple[str, ...] = ()
        try:
            proof, artifact = self.emit_ranked_weighted_observation(
                request.target,
                algebra,
                observation=request.observation,
                formal_base=formal_base,
                max_checks=request.max_checks,
                max_weighted_state_cells=request.max_weighted_state_cells,
                max_formal_checks=request.max_formal_checks,
                fuel=request.fuel,
            )
        except UnsupportedConstruct as error:
            refusals = tuple(error.kinds)
        else:
            stage = proof.stage
            tabulation_digest = _ranked_tabulation_digest(proof)
            artifact_digest = digest_bytes(artifact)
        return EffectTargetRankedEvidence(
            source_digest=_module_digest(source),
            computation=self.computation,
            request=request,
            algebra_digest=algebra_digest,
            formal_base_digest=formal_base_digest,
            stage=stage,
            tabulation_digest=tabulation_digest,
            artifact_digest=artifact_digest,
            refusals=refusals,
        )

    def verify_target_ranked_weighted_evidence(
        self,
        evidence: EffectTargetRankedEvidence,
        *,
        request: EffectRankedObservationRequest,
        algebra: FiniteAlgebra,
        formal_base: FiniteAlgebra | None = None,
        artifact: bytes | None = None,
    ) -> EffectTargetRankedEvidence:
        """Repeat ranked observation under the independently expected request.

        Parameters
        ----------
        evidence : EffectTargetRankedEvidence
            The detached receipt to verify.
        request : EffectRankedObservationRequest
            The verifier's expected target, observation and bounds.
        algebra : FiniteAlgebra
            The verifier's expected finite operations and units.
        formal_base : FiniteAlgebra or None
            The verifier's expected formal coefficient algebra, if requested.
        artifact : bytes or None
            The immutable bytes presented for use, if any.

        Returns
        -------
        EffectTargetRankedEvidence
            The freshly checked matching receipt.

        Raises
        ------
        ValueError
            If the request, checked owner, observation, or emitted bytes differ.
        TypeError
            If the artifact is outside the immutable bytes type.
        FiniteLawUnsupported
            If the selected source leaves the ranked fragment.
        FiniteLawLimit
            If tabulation or its proof exhausts a bound.
        FiniteAlgebraLawError
            If a required algebraic equation fails.
        """
        if (
            evidence.request != request
            or evidence.algebra_digest != _ranked_algebra_digest(algebra)
            or evidence.formal_base_digest
            != (
                _ranked_algebra_digest(formal_base) if formal_base is not None else None
            )
        ):
            raise ValueError("ranked target evidence names a different request")
        if (
            evidence.source_digest != _module_digest(self.bundle.module)
            or evidence.computation != self.computation
        ):
            raise ValueError(
                "ranked target evidence names a different checked source or entry"
            )
        observed = self.target_ranked_weighted_evidence(
            request, algebra, formal_base=formal_base
        )
        if observed != evidence:
            raise ValueError("ranked target evidence disagrees with checked emission")
        if artifact is not None:
            _verify_target_artifact(observed, artifact)
        return observed

    def check_ranked_weighted_elimination(
        self,
        algebra: FiniteAlgebra,
        *,
        formal_base: FiniteAlgebra | None = None,
        max_checks: int = 65_536,
        max_weighted_state_cells: int = 65_536,
        max_formal_checks: int = 65_536,
        fuel: int = 65_536,
    ) -> RankedWeightedEliminationCheck:
        """Observe the actual bounded finite tabulation for this ranked owner.

        The source addresses and executed factor refer to the same
        checked computation in the original plan bundle.

        Parameters
        ----------
        algebra : FiniteAlgebra
            The exact named semiring and working units.
        formal_base : FiniteAlgebra or None
            An explicit finite base for checking and projecting a dual value.
        max_checks, max_weighted_state_cells : int
            The finite operator proof and suffix-state caps.
        max_formal_checks : int
            The separate cap for the optional finite dual proof.
        fuel : int
            The machine step limit per individual checked call.

        Returns
        -------
        RankedWeightedEliminationCheck
            The source address scope and actual counted finite result.

        Raises
        ------
        ValueError
            If a limit or declaration is invalid.
        FiniteLawUnsupported
            If the selected source or its operations leave the fragment.
        FiniteLawLimit
            If a proof, weighted table or call exceeds a checked limit.
        FiniteAlgebraLawError
            If an exact operator equation fails.
        RuntimeError
            If the underlying execution is inconsistent with its proof.
        """
        return check_ranked_weighted_elimination(
            self.bundle.module,
            self.computation,
            algebra,
            formal_base=formal_base,
            max_checks=max_checks,
            max_weighted_state_cells=max_weighted_state_cells,
            max_formal_checks=max_formal_checks,
            fuel=fuel,
        )

    def check_target(
        self,
        target: str,
        *,
        arguments: tuple[int | Fraction, ...] | None = None,
        direction: tuple[int | Fraction, ...] | None = None,
        derivative_rule: RationalDerivativeDeclaration | None = None,
        fuel: int = 65_536,
        max_rule_work: int = 65_536,
        _include_helper_stages: bool = False,
        _include_output_layout: bool = False,
    ) -> EffectTargetReport:
        """Report the actual target export stage of the selected entry.

        Standalone computations use the registered QIEC projector. A
        compiler-created probabilistic plan uses its bound parsed source
        and the same program preparation as public transpilation. The
        regular renderer and emitter must accept the result. A reachable
        retained reference stage leaves the staged native derivative
        unresolved. An explicit derivative rule is checked on the
        original QIEC source. Emission does not execute the backend derivative.

        Parameters
        ----------
        target : str
            The public backend key accepted by the transpiler.
        arguments, direction : tuple[int or Fraction, ...] or None
            Optional input coordinates and tangent in source order.
            Supply both for a native pointwise comparison of standalone
            QIEC graphs. Probabilistic statement plans lack such an entry.
        derivative_rule : RationalDerivativeDeclaration or None
            A nominal source formula to certify or refute.
        fuel : int
            The step limit of each native derivative check.
        max_rule_work : int
            The symbolic work limit of the rule check.
        _include_helper_stages : bool
            Collect the opted-in definition manifest after emission.
        _include_output_layout : bool
            Collect model return coordinates when the emitter records them.

        Returns
        -------
        EffectTargetReport
            The selected stage or refusal, with each observation scoped
            to the graph on which it was checked.

        Raises
        ------
        ValueError
            If the source identity, inputs or a requested bound is invalid.
        """
        from panproto import PanprotoError

        from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
        from quivers.transpile._api import UnsupportedConstruct
        from quivers.transpile._entry import (
            _emit_target,
            _emit_target_with_return_layout,
            _prepare_target_with_qiec,
            available_targets,
        )
        from quivers.transpile.ir import IRProgram
        from quivers.transpile.lower import pick_program
        from quivers.transpile.qiec_ir import (
            _target_discharge,
            capabilities_for_target,
            lower_qiec_ir,
            project_for_target,
        )

        source = self.bundle.module
        owner = next(
            (item for item in source.computations if item.id == self.computation), None
        )
        if owner is None:
            raise ValueError("the effect plan does not name a source computation")
        program = next(
            (item for item in source.entries if item.computation == self.computation),
            None,
        )
        if (arguments is None) != (direction is None):
            raise ValueError(
                "supply both arguments and direction for a native comparison"
            )
        rule, rule_obstacle = _declared_rule(
            source, self.computation, derivative_rule, fuel, max_rule_work
        )
        stages: tuple[EffectExecutionStage, ...] = ()
        helper_stages: tuple[EffectHelperStageRecord, ...] = ()
        output_layout = None
        native_jvp = None
        selected: QiecModule | None = None
        program_preparation = None
        projection: _TargetProjection | None = None
        helper_projection: _HelperProjection | None = None
        native_obstacle = None
        detail = None
        artifact_digest = None
        refusals: tuple[str, ...] = ()
        try:
            targets = available_targets()
            if target not in targets:
                raise UnsupportedConstruct(
                    target, [f"target:unknown:{target}:{','.join(targets)}"]
                )
            capabilities = capabilities_for_target(target)
            if program is not None:
                if self._program_source is None:
                    raise UnsupportedConstruct(
                        f"qvr-{target}",
                        [f"qiec:target-stage:program-plan-required:{program.name}"],
                    )
                binding = self._program_source
                if not isinstance(
                    binding, _ProgramTargetSource
                ) or binding.checked_digest != _module_digest(source):
                    raise UnsupportedConstruct(
                        f"qvr-{target}",
                        [f"qiec:target-stage:program-source-mismatch:{program.name}"],
                    )
                exported = pick_program(binding.parsed).name
                if exported != program.name:
                    raise UnsupportedConstruct(
                        f"qvr-{target}",
                        [
                            f"qiec:target-stage:program-not-exported:{program.name}:{exported}"
                        ],
                    )
                target_plan, program_preparation = _prepare_target_with_qiec(
                    binding.parsed, target
                )
                if target_plan.name != program.name:
                    raise UnsupportedConstruct(
                        f"qvr-{target}",
                        [
                            f"qiec:target-stage:program-not-exported:{program.name}:{target_plan.name}"
                        ],
                    )
            else:
                if source.gap:
                    raise UnsupportedConstruct(
                        f"qvr-{target}", [source.gap.partition("; ")[0]]
                    )
                if source.entries or self.computation in program_computations(source):
                    raise UnsupportedConstruct(
                        f"qvr-{target}",
                        [f"qiec:target-stage:program-plan-required:{owner.name}"],
                    )
                ir = project_for_target(
                    source, self.discharge, target, capabilities=capabilities
                )
                if not any(
                    item.id.text == str(self.computation) and item.name == owner.name
                    for item in ir.computations
                ):
                    raise UnsupportedConstruct(
                        f"qvr-{target}",
                        [f"qiec:target-stage:entry-not-projected:{owner.name}"],
                    )
                target_plan = IRProgram(
                    name=ir.module,
                    inputs=(),
                    body=(),
                    module=ir,
                    checked_qiec=lower_qiec_ir(source).to_data(),
                )
            if _include_output_layout and target in ("pyro", "webppl"):
                artifact, returned = _emit_target_with_return_layout(
                    target_plan, target
                )
                if returned is not None:
                    output_layout = (returned.names, returned.kind)
            else:
                artifact = _emit_target(target_plan, target)
        except UnsupportedConstruct as error:
            refusals = tuple(error.kinds)
            detail = str(error)
        except QiecDiagnosticError as error:
            refusals = (f"qiec:target-lowering:{error.code}",)
            detail = str(error)
        except PanprotoError as error:
            refusals = (f"qiec:target-emission:{type(error).__name__}",)
            detail = str(error)
        else:
            artifact_digest = digest_bytes(artifact)
            if program_preparation is None:
                target_source, ordinary_discharge = source, self.discharge
            else:
                target_source = program_preparation.module
                ordinary_discharge = program_preparation.discharged
            target_discharge = _target_discharge(
                target_source, ordinary_discharge, target, capabilities
            )
            if _include_helper_stages:
                helper_stages = _emitted_helper_stages(
                    target_plan, target, target_source, target_discharge
                )
            if program is not None:
                projection = "program-plan"
                helper_projection = "source"
                if not capabilities.supports("handle"):
                    helper_projection = "discharged"
                elif target_discharge is not None and target_plan.module is not None:
                    emitted = {item.id.text for item in target_plan.module.computations}
                    if any(
                        str(companion) in emitted
                        for rewrite in target_discharge.rewrites
                        for companion in rewrite.companions
                    ):
                        helper_projection = "discharged"
                stages = (EffectExecutionStage(self.computation, "program-plan"),)
                if arguments is not None:
                    native_obstacle = "qiec:target-stage:program-jvp-unverified"
            elif target_discharge is None:
                projection, selected = "source", source
                reached, _ = _execution_reachability(source, self.computation)
                stages = tuple(
                    EffectExecutionStage(
                        item.id,
                        "source-handler" if installed_handlers(item.body) else "direct",
                    )
                    for item in source.computations
                    if item.id in reached
                )
            else:
                projection, selected = "discharged", target_discharge.module
                stages = _ordinary_stages(
                    source,
                    target_discharge,
                    self.computation,
                    retain_source_handlers=capabilities.supports("handle"),
                )
            if selected is not None and arguments is not None and direction is not None:
                reached = {stage.computation for stage in stages}
                reached_names = {
                    item.name for item in source.computations if item.id in reached
                }
                retained = next(
                    (
                        obstacle
                        for obstacle in ordinary_discharge.obstacles
                        if obstacle.computation in reached_names
                    ),
                    None,
                )
                native_jvp = _compare_jvp(
                    source,
                    selected if retained is None else None,
                    self.computation,
                    arguments,
                    direction,
                    fuel,
                    unavailable=(
                        None
                        if retained is None
                        else "qiec:target-stage:retained-reference:"
                        f"{retained.kind}:{retained.computation}"
                    ),
                )

        external = DerivativeSemantics.none(
            "target export refused" if refusals else "external derivative unverified"
        )
        return EffectTargetReport(
            target,
            self.computation,
            projection,
            stages,
            refusals,
            detail,
            self.laws,
            native_jvp,
            derivative_rule,
            rule,
            rule_obstacle,
            external,
            helper_projection,
            native_obstacle,
            artifact_digest,
            helper_stages,
            output_layout,
        )

    def classify_targets(
        self, *, derivatives: tuple[EffectDerivativeRequest, ...] = ()
    ) -> tuple[EffectTargetClassification, ...]:
        """Classify this checked source entry on every registered export target.

        The actual registered renderer and emitter decide each outcome. The
        source discharge and the complete independent claim request are
        rechecked once. A law result describes its source observation.
        The renderer's selected stages use their own admission checks.
        Named program returns use the layout observed by the same emitter.
        Secondary program exports follow the public emitter's existing
        primary selection. Emission alone establishes no external derivative.

        Parameters
        ----------
        derivatives
            At most one independently chosen native point or source rule
            request per registered target. Omitted targets run no such check.

        Returns
        -------
        tuple of EffectTargetClassification
            One row in public registry order per target, including refusals.

        Raises
        ------
        ValueError
            If derivative requests repeat a target, name an unregistered
            target, the program's checked return labels are invalid, or
            the plan disagrees with independently checked source.
        """
        from quivers.transpile._entry import available_targets

        targets = available_targets()
        requests = {item.target: item for item in derivatives}
        if len(requests) != len(derivatives) or not requests.keys() <= set(targets):
            raise ValueError(
                "target classification needs distinct registered derivative targets"
            )
        program = self._output_program()
        plan = self._checked_target_plan()
        request = self._checked_claim_request()
        claims = _target_claim_records(request)
        rows = []
        for target in targets:
            derivative_request = requests.get(target)
            include_helpers = target in _HELPER_MANIFEST_TARGETS
            emission, report = plan._observe_target(
                target,
                include_helpers=include_helpers,
                derivative=derivative_request,
                include_output_layout=program is not None,
            )
            derivative = (
                _derivative_evidence(derivative_request, emission, report)
                if derivative_request is not None
                else None
            )
            rows.append(
                EffectTargetClassification(
                    claims=_target_claims(request, emission, claims=claims),
                    helpers=(
                        EffectTargetHelperEvidence(
                            emission=emission, helpers=report._helper_stages
                        )
                        if include_helpers
                        else None
                    ),
                    helper_obstacle=(
                        None
                        if include_helpers
                        else f"qiec:target-helper:manifest-unavailable:{target}"
                    ),
                    derivative=derivative,
                    diagnostic=report.detail,
                    outputs=(
                        _output_evidence(program, emission, report, derivative)
                        if program is not None
                        else None
                    ),
                )
            )
        return tuple(rows)

    def target_evidence(self, target: str) -> EffectTargetEvidence:
        """Record the normal target emission from the checked source.

        Parameters
        ----------
        target : str
            The requested backend key.

        Returns
        -------
        EffectTargetEvidence
            The selected stages and emitted byte digest, or named refusals.
            A probabilistic plan needs the compiler's parsed source.

        Raises
        ------
        ValueError
            If the plan's discharge differs from the independently checked source.
        """
        receipt, _ = self._target_receipt(target)
        return receipt

    def target_helper_evidence(self, target: str) -> EffectTargetHelperEvidence:
        """Record the QIEC definitions selected by actual target emission.

        Parameters
        ----------
        target : str
            A public backend key with a checked helper selector.

        Returns
        -------
        EffectTargetHelperEvidence
            The artifact and its helper selection, or its named export refusal.

        Raises
        ------
        ValueError
            If the target is outside this manifest's scope or the plan is stale.
        """
        if target not in _HELPER_MANIFEST_TARGETS:
            raise ValueError(
                f"effect helper evidence is unavailable for target `{target}`"
            )
        emission, report = self._target_receipt(target, include_helpers=True)
        return EffectTargetHelperEvidence(
            emission=emission, helpers=report._helper_stages
        )

    def verify_target_helper_evidence(
        self, evidence: EffectTargetHelperEvidence
    ) -> EffectTargetHelperEvidence:
        """Repeat emission and compare the entire ordered helper selection.

        Parameters
        ----------
        evidence : EffectTargetHelperEvidence
            The detached artifact and helper receipt to verify.

        Returns
        -------
        EffectTargetHelperEvidence
            The matching observations from this independent checked owner.

        Raises
        ------
        ValueError
            If the owner, emission, or complete helper selection differs.
        """
        observed = self.target_helper_evidence(evidence.emission.target)
        if observed != evidence:
            raise ValueError("target helper evidence disagrees with checked emission")
        return observed

    def target_derivative_evidence(
        self, request: EffectDerivativeRequest
    ) -> EffectTargetDerivativeEvidence:
        """Record the selected artifact and the requested exact observations.

        Parameters
        ----------
        request : EffectDerivativeRequest
            The target, coordinates, nominal rule and check bounds.

        Returns
        -------
        EffectTargetDerivativeEvidence
            The rechecked artifact and its scoped QIEC derivative observations.

        Raises
        ------
        ValueError
            If the checked source is stale or the coordinates are malformed.
        """
        emission, report = self._target_receipt(request.target, derivative=request)
        return _derivative_evidence(request, emission, report)

    def verify_target_derivative_evidence(
        self,
        evidence: EffectTargetDerivativeEvidence,
        *,
        request: EffectDerivativeRequest,
        artifact: bytes | None = None,
    ) -> EffectTargetDerivativeEvidence:
        """Repeat the exact checks under the independently expected request.

        Parameters
        ----------
        evidence : EffectTargetDerivativeEvidence
            The detached receipt to verify.
        request : EffectDerivativeRequest
            The verifier's expected target, checks and bounds.
        artifact : bytes or None
            The immutable target bytes the caller intends to use.
            If provided, check them against the independently emitted artifact.

        Returns
        -------
        EffectTargetDerivativeEvidence
            The newly checked matching receipt.

        Raises
        ------
        ValueError
            If the request, artifact or derivative observation differs, or
            bytes are provided for a refused export.
        TypeError
            If the provided artifact is outside the immutable bytes type.
        """
        if evidence.request != request:
            raise ValueError("target derivative evidence names a different request")
        observed = self.target_derivative_evidence(request)
        if observed != evidence:
            raise ValueError(
                "target derivative evidence disagrees with checked emission or derivatives"
            )
        if artifact is not None:
            _verify_target_artifact(observed.emission, artifact)
        return observed

    def target_output_evidence(
        self, target: str, *, request: EffectDerivativeRequest | None = None
    ) -> EffectTargetOutputEvidence:
        """Bind a checked program's output ordinals to emitted coordinates.

        Pyro and WebPPL expose coordinates for a unique terminal model
        return. Other successful exports report a named coordinate
        obstacle. Any requested native action retains the program's
        existing refusal. The receipt establishes no external derivative.

        Parameters
        ----------
        target : str
            The requested backend key.
        request : EffectDerivativeRequest or None
            Optional exact coordinates, a nominal rule and their bounds.

        Returns
        -------
        EffectTargetOutputEvidence
            Ordered output observations or named coordinate obstacles.

        Raises
        ------
        ValueError
            If the plan has no checked program entry, has duplicate labels,
            or disagrees with its independently checked source.
        """
        if request is not None and request.target != target:
            raise ValueError("target output evidence needs a matching target request")
        program = self._output_program()
        if program is None:
            raise ValueError("qiec:target-output:program-return-required")
        emission, report = self._target_receipt(
            target, derivative=request, include_output_layout=True
        )
        derivative = (
            None if request is None else _derivative_evidence(request, emission, report)
        )
        return _output_evidence(program, emission, report, derivative)

    def _output_program(self) -> ProgramEntry | None:
        """Find this entry's checked return names and validate any return labels.

        Returns
        -------
        ProgramEntry or None
            The selected program with a nonempty checked return.

        Raises
        ------
        ValueError
            If the return labels are incomplete or repeated.
        """
        program = next(
            (
                entry
                for entry in self.bundle.module.entries
                if entry.computation == self.computation
            ),
            None,
        )
        if program is None or not program.return_names:
            return None
        labels = program.return_labels
        if labels is not None:
            if len(labels) != len(program.return_names):
                raise ValueError("qiec:target-output:incomplete-labels")
            if len(set(labels)) != len(labels):
                raise ValueError("qiec:target-output:duplicate-labels")
        return program

    def verify_target_output_evidence(
        self,
        evidence: EffectTargetOutputEvidence,
        *,
        target: str,
        request: EffectDerivativeRequest | None = None,
        artifact: bytes | None = None,
    ) -> EffectTargetOutputEvidence:
        """Repeat program emission and verify the ordered output projection.

        Parameters
        ----------
        evidence : EffectTargetOutputEvidence
            The detached output receipt.
        target : str
            The independently expected backend key.
        request : EffectDerivativeRequest or None
            The independently expected derivative request, if any.
        artifact : bytes or None
            Optional exact artifact bytes intended for use.

        Returns
        -------
        EffectTargetOutputEvidence
            The freshly observed matching receipt.

        Raises
        ------
        ValueError
            If the request, source, coordinates, or artifact differ.
        TypeError
            If the provided artifact is outside the immutable bytes type.
        """
        derivative = evidence.derivative
        observed_request = derivative.request if derivative is not None else None
        if evidence.emission.target != target or observed_request != request:
            raise ValueError("target output evidence names a different request")
        observed = self.target_output_evidence(target, request=request)
        if evidence != observed:
            raise ValueError("target output evidence disagrees with checked emission")
        if artifact is not None:
            _verify_target_artifact(observed.emission, artifact)
        return observed

    def _target_receipt(
        self,
        target: str,
        *,
        include_helpers: bool = False,
        derivative: EffectDerivativeRequest | None = None,
        include_output_layout: bool = False,
    ) -> tuple[EffectTargetEvidence, EffectTargetReport]:
        """Observe the rechecked target and its optional helper selection.

        Parameters
        ----------
        target : str
            The public backend key.
        include_helpers : bool
            Collect the supported renderer's helper manifest.
        derivative : EffectDerivativeRequest or None
            The optional exact derivative request for this target.
        include_output_layout : bool
            Retain the supported renderer's returned result coordinates.

        Returns
        -------
        tuple[EffectTargetEvidence, EffectTargetReport]
            The existing receipt and the report with the requested observations.

        Raises
        ------
        ValueError
            If the plan's discharge differs from independently checked source.
        """
        plan = self._checked_target_plan()
        return plan._observe_target(
            target,
            include_helpers=include_helpers,
            derivative=derivative,
            include_output_layout=include_output_layout,
        )

    def _checked_target_plan(self) -> EffectPlan:
        """Reconstruct discharge from independently validated source.

        Returns
        -------
        EffectPlan
            The plan bound to the fresh checked discharge.

        Raises
        ------
        ValueError
            If the previous discharge differs from the checked one.
        """
        source = self.bundle.module
        validate_module(source)
        discharge = discharge_module(source)
        if discharge != self.discharge or _module_digest(
            discharge.module
        ) != _module_digest(self.discharge.module):
            raise ValueError("the effect plan's discharge differs from checked source")
        return replace(self, discharge=discharge)

    def _observe_target(
        self,
        target: str,
        *,
        include_helpers: bool = False,
        derivative: EffectDerivativeRequest | None = None,
        include_output_layout: bool = False,
    ) -> tuple[EffectTargetEvidence, EffectTargetReport]:
        """Emit one target using a freshly checked plan.

        Parameters
        ----------
        target
            The public backend key.
        include_helpers
            Read the selected renderer's definition manifest.
        derivative
            The independent native checks to perform, if any.
        include_output_layout
            Collect the renderer's model return layout when observed.

        Returns
        -------
        tuple of EffectTargetEvidence and EffectTargetReport
            The portable receipt and its live emission report.
        """
        if derivative is not None:
            report = self.check_target(
                target,
                arguments=None
                if derivative.arguments is None
                else tuple(value.fraction for value in derivative.arguments),
                direction=None
                if derivative.direction is None
                else tuple(value.fraction for value in derivative.direction),
                derivative_rule=derivative.rule,
                fuel=derivative.fuel,
                max_rule_work=derivative.max_rule_work,
                _include_helper_stages=include_helpers,
                _include_output_layout=include_output_layout,
            )
        elif include_helpers or include_output_layout:
            report = self.check_target(
                target,
                _include_helper_stages=include_helpers,
                _include_output_layout=include_output_layout,
            )
        else:
            report = self.check_target(target)
        receipt = EffectTargetEvidence(
            source_digest=_module_digest(self.bundle.module),
            computation=self.computation,
            target=target,
            projection=report.projection,
            helper_projection=report.helper_projection,
            stages=tuple(
                EffectStageRecord(
                    computation=stage.computation,
                    stage=stage.stage,
                    companions=stage.rewrite.companions if stage.rewrite else (),
                    obstacle=stage.obstacle.kind if stage.obstacle else None,
                )
                for stage in report.stages
            ),
            artifact_digest=report._artifact_digest,
            refusals=report.refusals,
        )
        return receipt, report

    def verify_target_evidence(
        self, evidence: EffectTargetEvidence, *, artifact: bytes | None = None
    ) -> EffectTargetEvidence:
        """Verify a receipt against an independently supplied checked owner.

        Parameters
        ----------
        evidence : EffectTargetEvidence
            A receipt to check, for instance after loading it from the wire.
        artifact : bytes or None
            The immutable target bytes the caller intends to use.
            If provided, check their SHA-256 against the fresh emission.

        Returns
        -------
        EffectTargetEvidence
            The freshly observed matching receipt.

        Raises
        ------
        ValueError
            If the source, selected entry, discharge, target outcome or
            artifact differs, or bytes are provided for a refused export.
        TypeError
            If the provided artifact is outside the immutable bytes type.
        """
        if (
            evidence.source_digest != _module_digest(self.bundle.module)
            or evidence.computation != self.computation
        ):
            raise ValueError(
                "effect target evidence names a different checked source or entry"
            )
        observed = self.target_evidence(evidence.target)
        if observed != evidence:
            difference = (
                ", ".join(observed.refusals) or "emitted stages or bytes differ"
            )
            raise ValueError(
                f"effect target evidence disagrees with checked emission ({difference})"
            )
        if artifact is not None:
            _verify_target_artifact(observed, artifact)
        return observed

    def target_claim_evidence(self, target: str) -> EffectTargetClaimEvidence:
        """Record target emission and every independently requested claim check.

        Parameters
        ----------
        target : str
            The public target key.

        Returns
        -------
        EffectTargetClaimEvidence
            The artifact or refusal and all scoped claim statuses under this
            plan's exact check bounds.

        Raises
        ------
        ValueError
            If the checked claim request or the target projection is stale.
        """
        request = self._checked_claim_request()
        return _target_claims(request, self.target_evidence(target))

    def verify_target_claim_evidence(
        self, evidence: EffectTargetClaimEvidence
    ) -> EffectTargetClaimEvidence:
        """Recheck a detached receipt against this plan's entire independent request.

        Parameters
        ----------
        evidence : EffectTargetClaimEvidence
            The portable receipt whose target and claim results are being checked.

        Returns
        -------
        EffectTargetClaimEvidence
            The newly checked matching receipt.

        Raises
        ------
        ValueError
            If the bounds, emission, complete request or check results differ.
        """
        request = self._checked_claim_request()
        if (evidence.max_assignments, evidence.max_work, evidence.fuel) != (
            request.max_assignments,
            request.max_work,
            request.fuel,
        ):
            raise ValueError("target claim evidence names different check bounds")
        checked = _target_claims(
            request, self.verify_target_evidence(evidence.emission)
        )
        if checked != evidence:
            raise ValueError(
                "target claim evidence disagrees with the complete checked request"
            )
        return checked

    def _checked_claim_request(self) -> _ClaimRequest:
        """Read the independent request attached to this checked plan.

        Returns
        -------
        _ClaimRequest
            The plan's original exact source and all requested checks.

        Raises
        ------
        ValueError
            If the checked request is missing or names another bundle.
        """
        request = self._claim_request
        if not isinstance(request, _ClaimRequest) or request.bundle != self.bundle:
            raise ValueError(
                "target claim evidence requires the plan's checked claim request"
            )
        return request


def _verify_target_artifact(
    observed: EffectTargetEvidence | EffectTargetRankedEvidence, artifact: bytes
) -> None:
    """Bind the artifact presented for use to an independently checked emission.

    Parameters
    ----------
    observed : EffectTargetEvidence or EffectTargetRankedEvidence
        The freshly checked target receipt from the actual source owner.
    artifact : bytes
        The immutable bytes presented for use by the caller.

    Raises
    ------
    TypeError
        If the presented artifact has a different type.
    ValueError
        If the target did not emit or the SHA-256 digest differs.
    """
    if not isinstance(artifact, bytes):
        raise TypeError("target artifact must be immutable bytes")
    if observed.artifact_digest is None:
        raise ValueError("a refused target has no emitted artifact to verify")
    if digest_bytes(artifact) != observed.artifact_digest:
        raise ValueError("target artifact bytes differ from checked emission")


def _native_digest(data: object) -> str:
    """Hash a canonical native observation tuple.

    Parameters
    ----------
    data : object
        A tuple of canonical exact values and identities.

    Returns
    -------
    str
        The SHA-256 digest of its canonical QIEC bytes.
    """
    from quivers.qiec.serialization import fingerprint

    return fingerprint(data)


def _weighted_value_request_digest(request: WeightedValueRequest) -> str:
    """Identify the exact weighted stage selection requested by the verifier.

    Parameters
    ----------
    request : WeightedValueRequest
        The nominal entry, operators, observation and work limits.

    Returns
    -------
    str
        The canonical selection digest.

    Raises
    ------
    ValueError
        If either work limit is outside its positive integer carrier.
    """
    _validate_limit("max_syntax_nodes", request.max_syntax_nodes)
    _validate_limit("max_occurrences", request.max_occurrences)
    return _native_digest(
        (
            "weighted-value-request-v1",
            request.computation,
            request.addition,
            request.action,
            request.observation,
            format(request.max_syntax_nodes, "x"),
            format(request.max_occurrences, "x"),
        )
    )


def _native_rationals(
    values: tuple[int | Fraction, ...],
) -> tuple[tuple[str, str], ...]:
    """Convert an ordered exact vector to its unique rational encoding.

    Parameters
    ----------
    values : tuple of int or Fraction
        An exact point, tangent, or coefficient vector.

    Returns
    -------
    tuple of tuple of str
        Reduced numerator and denominator in lowercase hexadecimal.
        This covers the full checked coefficient range independently of
        the JSON encoder's limit on decimal integer conversion.

    Raises
    ------
    ValueError
        If a vector or coordinate leaves the exact input carrier.
    JvpLimit
        If a coordinate exceeds the exact coefficient bound.
    """
    if type(values) is not tuple or any(
        type(value) not in (int, Fraction) for value in values
    ):
        raise ValueError(
            "native evidence coordinates need canonical tuples of integers or Fractions"
        )
    exact = tuple(map(Fraction, values))
    _bound(*exact)
    return tuple(
        (format(value.numerator, "x"), format(value.denominator, "x"))
        for value in exact
    )


def _native_observation_request_digest(
    request: EffectScalarObservationRequest | EffectBernoulliAxisRequest,
) -> str:
    """Bind all independently expected native input and selection data.

    Parameters
    ----------
    request : EffectScalarObservationRequest or EffectBernoulliAxisRequest
        The request whose exact values, scope, and bounds are bound.

    Returns
    -------
    str
        A canonical request digest.

    Raises
    ------
    ValueError
        If the request contains a noncanonical value or bound.
    TypeError
        If the request has no supported native observation form.
    """
    bounds: tuple[tuple[str, int], ...]
    data: tuple[object, ...]
    if isinstance(request, EffectScalarObservationRequest):
        if type(request.allow_shared_fork) is not bool:
            raise ValueError("shared-fork selection must be Boolean")
        bounds = (
            ("fuel", request.fuel),
            ("max_terms", request.max_terms),
            ("max_shots", request.max_shots),
        )
        data = (
            "scalar-output",
            _native_rationals(request.arguments),
            _native_rationals(request.direction),
            request.allow_shared_fork,
        )
    elif isinstance(request, EffectBernoulliAxisRequest):
        if type(request.axis) is not str or not request.axis.strip():
            raise ValueError("native evidence needs a nonempty Bernoulli axis label")
        if any(
            type(rows) is not tuple for rows in (request.rows, request.row_directions)
        ):
            raise ValueError(
                "native evidence axis coordinates need canonical row tuples"
            )
        if type(request.policies) is not tuple or any(
            type(policy) is not SiteEstimator for policy in request.policies
        ):
            raise ValueError(
                "native evidence policies need a canonical tuple of site estimators"
            )
        bounds = (
            ("max_rows", request.max_rows),
            ("max_paths", request.max_paths),
            ("max_work", request.max_work),
            ("max_comparison_work", request.max_comparison_work),
            ("fuel", request.fuel),
        )
        data = (
            "addressed-bernoulli",
            request.axis,
            _native_rationals(request.shared),
            tuple(map(_native_rationals, request.rows)),
            request.policies,
            _native_rationals(request.shared_direction),
            tuple(map(_native_rationals, request.row_directions)),
        )
    else:
        raise TypeError("a native observation needs a scalar or Bernoulli axis request")
    for name, limit in bounds:
        _validate_limit(name, limit)
    limits = tuple((name, format(limit, "x")) for name, limit in bounds)
    return _native_digest(("native-observation-request-v1", data, limits))


def _native_exact_jvp(pair: ExactJvp) -> tuple[tuple[str, str], ...]:
    """Encode a successful exact scalar observation.

    Parameters
    ----------
    pair : ExactJvp
        The computed finite primal and directional action.

    Returns
    -------
    tuple of tuple of str
        Canonical rational encodings of both components.

    Raises
    ------
    JvpLimit
        If a coordinate exceeds the exact coefficient bound.
    """
    return _native_rationals((pair.value, pair.tangent))


def _native_scalar_observation(observed: EffectOutputJvpCheck) -> tuple[object, ...]:
    """Encode scalar actions and any selected shared schedule.

    Parameters
    ----------
    observed : EffectOutputJvpCheck
        The checked returned-value observation.

    Returns
    -------
    tuple
        Canonical exact values and directional actions, with the shared
        schedule and original growth obstacle when selected.
    """
    shared = observed.shared_fork
    growth = observed.ordinary_growth
    comparison = observed.comparison
    assert comparison.source is not None and comparison.staged is not None
    return (
        _native_exact_jvp(comparison.source),
        _native_exact_jvp(comparison.staged),
        None
        if growth is None
        else (growth.kind, growth.computation, growth.reason, growth.origin),
        None
        if shared is None
        else (
            shared.source_digest,
            shared.computation,
            shared.handler,
            shared.instance,
            shared.operation,
            shared.sites,
            shared.companions,
            shared.retained_terms,
            shared.request_count,
            shared.shot_count,
            shared.leaf_count,
        ),
    )


def _native_axis_observation(
    observed: EffectBernoulliAxisObservation,
) -> tuple[object, ...]:
    """Encode complete native atom and basis observations in row order.

    Parameters
    ----------
    observed : EffectBernoulliAxisObservation
        The checked raw, discharged and axis observations.

    Returns
    -------
    tuple
        Canonical exact atoms, actions, addressed basis, and work totals.
    """

    def tape_data(tape: BernoulliRowReplay) -> tuple[object, ...]:
        """Encode an ordered addressed history.

        Parameters
        ----------
        tape : BernoulliRowReplay
            The actual row and its full Random histories.

        Returns
        -------
        tuple
            The axis, ordinal and choices, with complete local addresses.
        """
        return tape.axis, tape.ordinal, tape.choices

    axis = observed.axis
    batch = axis.batch
    return (
        axis.source_digest,
        axis.discharged_digest,
        axis.stage,
        batch.axis,
        batch.computation,
        batch.shape,
        _native_rationals(batch.shared_point),
        tuple(map(_native_rationals, batch.row_points)),
        _native_rationals(axis.shared_direction),
        tuple(map(_native_rationals, axis.row_directions)),
        tuple(
            tuple(
                tuple(
                    (
                        tape_data(atom.tape),
                        _native_exact_jvp(atom.mass),
                        _native_exact_jvp(atom.payoff),
                    )
                    for atom in row
                )
                for row in rows
            )
            for rows in (observed.source, observed.staged)
        ),
        tuple(
            tuple(_native_exact_jvp(pair) for pair in exact)
            for exact in (observed.source_exact, observed.staged_exact, axis.exact)
        ),
        batch.expected.shared_arity,
        tuple(
            _native_rationals((row.value, *row.gradient)) for row in batch.expected.rows
        ),
        tuple(
            tuple(
                (
                    tape_data(path.tape),
                    _native_rationals(
                        (path.probability, path.action.value, *path.action.gradient)
                    ),
                )
                for path in row
            )
            for row in batch.paths
        ),
        tuple(map(_native_rationals, batch.selectors)),
        (observed.source_steps, observed.staged_steps, batch.source_steps),
    )


def _ranked_algebra_digest(algebra: FiniteAlgebra) -> str:
    """Bind a ranked request to its nominal operations and exact units.

    Parameters
    ----------
    algebra : FiniteAlgebra
        The independently declared finite algebra.

    Returns
    -------
    str
        SHA-256 of the canonical ordered operation IDs and values.

    Raises
    ------
    FiniteLawUnsupported
        If the request does not name a finite algebra.
    """
    from quivers.qiec.serialization import fingerprint

    if not isinstance(algebra, FiniteAlgebra):
        raise FiniteLawUnsupported(
            "ranked target evidence needs a declared finite algebra"
        )
    data = (
        "ranked-target-algebra-v1",
        algebra.addition,
        algebra.multiplication,
        algebra.zero,
        algebra.one,
    )
    return fingerprint(data)


def _ranked_tabulation_digest(proof: RankedWeightedEliminationCheck) -> str:
    """Bind actual ranked returned values, source sites and measured work.

    Parameters
    ----------
    proof : RankedWeightedEliminationCheck
        The bounded tabulation used for the actual target emission.

    Returns
    -------
    str
        SHA-256 of the canonical exact answer, proof identities and counts.
    """
    from quivers.qiec.serialization import fingerprint

    addresses = proof.addresses
    tabulation = proof.tabulation
    result = tabulation.result
    dual = proof.formal_dual
    data = (
        "ranked-target-tabulation-v1",
        proof.stage,
        (
            addresses.source_digest,
            addresses.computation,
            addresses.callee,
            addresses.handler,
            addresses.instance,
            addresses.operation,
            addresses.request_site,
            addresses.resume_sites,
            addresses.rank,
        ),
        (result.proof.fingerprint, result.proof.checks, result.factor.cells),
        (
            tabulation.source_evaluations,
            tabulation.weighted_chain_state_cells,
            tabulation.weighted_chain_helper_calls,
            tabulation.weighted_chain_work.additions,
            tabulation.weighted_chain_work.multiplications,
            result.work.additions,
            result.work.multiplications,
        ),
        None
        if dual is None
        else (dual.base.fingerprint, dual.primal, dual.tangent, dual.checks),
    )
    return fingerprint(data)


def _ranked_answer_value(answer: FiniteValue) -> LiteralValue | TupleValue:
    """Reify an exact finite value with its canonical QIEC type.

    Parameters
    ----------
    answer : FiniteValue
        A cell in the checked Boolean, unit or product carrier.

    Returns
    -------
    LiteralValue or TupleValue
        The closed scalar or product value for target projection.
    """
    if isinstance(answer, tuple):
        items = tuple(_ranked_answer_value(item) for item in answer)
        return TupleValue(
            items=items,
            result_type=product_type(
                *(
                    item.type if isinstance(item, LiteralValue) else item.result_type
                    for item in items
                )
            ),
        )
    return LiteralValue(value=answer, type=UNIT if answer is None else BOOL)


def _native_jvp_outcome(
    result: ExactJvp | None, obstacle: str | None
) -> _NativeJvpOutcome:
    """Convert a native graph's result or refusal to its portable representation.

    Parameters
    ----------
    result : ExactJvp or None
        The actual exact primal and tangent, when computed.
    obstacle : str or None
        The reference reason when the graph refused.

    Returns
    -------
    tuple[Rational, Rational] or str
        The exact values or the existing diagnostic.
    """
    if result is None:
        assert obstacle is not None
        return obstacle
    return Rational.of(result.value), Rational.of(result.tangent)


def _emitted_helper_stages(
    ir: IRProgram,
    target: str,
    source: QiecModule,
    discharge: DischargedModule | None,
) -> tuple[EffectHelperStageRecord, ...]:
    """Read local stages from the canonical owner and actual renderer filter.

    Parameters
    ----------
    ir : IRProgram
        The immutable input to the emitter that just succeeded.
    target : str
        The backend whose definition selection is observed.
    source : QiecModule
        The checked source owned by that same target preparation.
    discharge : DischargedModule or None
        The target's selected rewrites, if it applied discharge.

    Returns
    -------
    tuple[EffectHelperStageRecord, ...]
        The selected definitions and each one's exact transformation.

    Raises
    ------
    ValueError
        If the target has no manifest or a definition has no checked origin.
    """
    from quivers.transpile.renderers._qiec import (
        _DYNAMIC_TARGETS,
        _checked_static_computations,
        _runtime_computations,
    )

    if target in _DYNAMIC_TARGETS:
        carried = _runtime_computations(ir.module)
    elif target in {"stan", "bugs", "jags"}:
        # BUGS and JAGS lift deterministic plates before rendering. That
        # lift preserves the checked module and every call the filter reads.
        carried = _checked_static_computations(ir, target)
    else:
        raise ValueError(f"effect helper evidence is unavailable for target `{target}`")
    bodies = {item.id: item.body for item in source.computations}
    rewrites = discharge.rewrites if discharge is not None else ()
    methods = {rewrite.computation: rewrite.method for rewrite in rewrites}
    owners = {
        companion: rewrite.computation
        for rewrite in rewrites
        for companion in rewrite.companions
    }
    records = []
    for item in carried:
        identity = ComputationId.parse(item.id.text)
        if (owner := owners.get(identity)) is not None:
            row = EffectHelperStageRecord(
                computation=identity, stage="recursive-companion", generated_for=owner
            )
        elif (method := methods.get(identity)) is not None:
            row = EffectHelperStageRecord(computation=identity, stage=method)
        elif (body := bodies.get(identity)) is not None:
            row = EffectHelperStageRecord(
                computation=identity,
                stage="source-handler" if installed_handlers(body) else "direct",
            )
        else:
            raise ValueError(f"emitted QIEC helper `{identity}` has no checked origin")
        records.append(row)
    return tuple(records)


def _derivative_evidence(
    request: EffectDerivativeRequest,
    emission: EffectTargetEvidence,
    report: EffectTargetReport,
) -> EffectTargetDerivativeEvidence:
    """Record derivative observations from the same actual target emission.

    Parameters
    ----------
    request
        The independently requested computations and bounds.
    emission
        The checked artifact or refusal.
    report
        The observations made by that same target check.

    Returns
    -------
    EffectTargetDerivativeEvidence
        The ordinary portable receipt for those observations.
    """
    native = report.native_jvp
    source = staged = None
    obstacle = report.native_obstacle
    if native is not None:
        source = _native_jvp_outcome(native.source, native.source_obstacle)
        staged = _native_jvp_outcome(native.staged, native.staged_obstacle)
    elif request.arguments is not None and emission.refusals:
        obstacle = "qiec:target-stage:export-refused"

    decision = report.rule_decision
    status: _ClaimStatus | None = None
    domain = None
    if decision is not None:
        status = "checked" if decision.certified else "refuted"
        domain = tuple(
            (powers, Rational.of(value)) for powers, value in decision.domain_polynomial
        )
    elif request.rule is not None:
        status = "unresolved"
    return EffectTargetDerivativeEvidence(
        emission=emission,
        request=request,
        native_source=source,
        native_staged=staged,
        native_obstacle=obstacle,
        rule_status=status,
        rule_domain=domain,
        rule_obstacle=report.rule_obstacle,
    )


def _output_evidence(
    program: ProgramEntry,
    emission: EffectTargetEvidence,
    report: EffectTargetReport,
    derivative: EffectTargetDerivativeEvidence | None,
) -> EffectTargetOutputEvidence:
    """Bind the named source return to the observed target artifact.

    Parameters
    ----------
    program
        The checked entry with validated return names and labels.
    emission
        The source-bound emission or refusal.
    report
        The observation whose renderer was asked for the return layout.
    derivative
        The optional checked native details for the same target request.

    Returns
    -------
    EffectTargetOutputEvidence
        Ordered source returns with coordinates or their named obstacle.
    """
    labels = program.return_labels
    native_obstacle = None if derivative is None else derivative.native_obstacle
    layout = None
    obstacle = None
    if emission.refusals:
        obstacle = "qiec:target-output:export-refused"
    elif emission.target not in ("pyro", "webppl"):
        obstacle = f"qiec:target-output:coordinates-unavailable:{emission.target}"
    elif (
        report._output_layout is None
        or report._output_layout[0] != program.return_names
    ):
        obstacle = "qiec:target-output:terminal-return-unverified"
    else:
        _, layout = report._output_layout

    (external,) = emission.external_derivative.missing
    outputs = tuple(
        EffectTargetOutputRecord(
            ordinal=ordinal,
            local=name,
            label=None if labels is None else labels[ordinal],
            coordinate=None
            if layout is None
            else (() if layout == "single" else (ordinal,)),
            native_obstacle=native_obstacle,
            external_obstacle=external,
        )
        for ordinal, name in enumerate(program.return_names)
    )
    return EffectTargetOutputEvidence(
        observation=emission if derivative is None else derivative,
        outputs=outputs,
        layout=layout,
        coordinate_obstacle=obstacle,
    )


def _target_claims(
    request: _ClaimRequest,
    emission: EffectTargetEvidence,
    *,
    claims: tuple[EffectClaimRecord, ...] | None = None,
) -> EffectTargetClaimEvidence:
    """Record fresh claim checks beside independently checked target emission.

    Parameters
    ----------
    request : _ClaimRequest
        The complete request owned by the independently checked plan.
    emission : EffectTargetEvidence
        The fresh emission or refusal for that same checked owner.
    claims
        The result of checking this same request once for a target matrix.

    Returns
    -------
    EffectTargetClaimEvidence
        The portable observation under the request's exact bounds.
    """
    return EffectTargetClaimEvidence(
        emission=emission,
        max_assignments=request.max_assignments,
        max_work=request.max_work,
        fuel=request.fuel,
        claims=_target_claim_records(request) if claims is None else claims,
    )


def _target_claim_records(request: _ClaimRequest) -> tuple[EffectClaimRecord, ...]:
    """Check and record exactly the source owner's complete claim request.

    Parameters
    ----------
    request
        The complete request under its original proof limits.

    Returns
    -------
    tuple of EffectClaimRecord
        Nominal law and interchange observations in their request order.
    """
    laws, interchanges = _checked_claims(request)
    return (
        *(
            EffectClaimRecord(
                subject=row.obligation,
                name=row.obligation.equation.name,
                status=row.status,
                reason=row.reason,
                declared_evidence=row.declared_evidence,
            )
            for row in laws
        ),
        *(
            EffectClaimRecord(
                subject=row.statement,
                name=row.name,
                status=row.status,
                reason=row.reason,
            )
            for row in interchanges
        ),
    )


def _declared_rule(
    source: QiecModule,
    computation: ComputationId,
    declaration: RationalDerivativeDeclaration | None,
    fuel: int,
    max_work: int,
) -> tuple[RationalDerivativeDecision | None, str | None]:
    """Check the optional authored rule against the actual named source.

    Parameters
    ----------
    source : QiecModule
        The checked source defining the primal and action.
    computation : ComputationId
        The entry's nominal identity.
    declaration : RationalDerivativeDeclaration or None
        The optional authored rule to check.
    fuel, max_work : int
        The interpretation and symbolic proof limits.

    Returns
    -------
    tuple[RationalDerivativeDecision or None, str or None]
        The exact decision, including any counterexample, or an obstacle.

    Raises
    ------
    ValueError
        If a requested proof bound is invalid.
    """
    if declaration is None:
        return None, None
    if declaration.primal != computation:
        return None, "the declared derivative belongs to another named computation"
    try:
        decision = check_rational_derivative_rule(
            source, declaration, fuel=fuel, max_work=max_work
        )
    except (RationalLawLimit, RationalLawUnsupported) as error:
        return None, str(error)
    return decision, None


def _compare_jvp(
    source: QiecModule,
    staged: QiecModule | None,
    computation: ComputationId,
    arguments: tuple[int | Fraction, ...],
    direction: tuple[int | Fraction, ...],
    fuel: int,
    *,
    unavailable: str | None = None,
) -> EffectJvpCheck:
    """Compare exact observations from two graphs of the same checked entry.

    Parameters
    ----------
    source : QiecModule
        The original source.
    staged : QiecModule or None
        The selected QIEC graph, if one was available.
    computation : ComputationId
        The nominal entry identity that both graphs preserve.
    arguments, direction : tuple[int or Fraction, ...]
        The exact input coordinates and tangent in positional order.
    fuel : int
        Steps permitted in each evaluation.
    unavailable : str or None
        The named refusal when no alternate graph was available.

    Returns
    -------
    EffectJvpCheck
        Both observations or the reference refusals at that point.

    Raises
    ------
    ValueError
        If the identity, exact inputs, bound, or staged refusal is invalid.
    """
    if (staged is None) != (unavailable is not None):
        raise ValueError("an exact comparison needs a staged graph or its refusal")
    owner = next(
        (entry for entry in source.computations if entry.id == computation),
        None,
    )
    if owner is None:
        raise ValueError("the effect plan does not name a source computation")
    if staged is not None and not any(
        entry.id == owner.id and entry.name == owner.name
        for entry in staged.computations
    ):
        raise ValueError("the staged graph does not preserve the source identity")
    observations: list[tuple[ExactJvp | None, str | None]] = []
    for graph in (source, staged):
        if graph is None:
            observations.append((None, unavailable))
            continue
        try:
            answer = exact_jvp(graph, owner.name, arguments, direction, fuel=fuel)
        except (JvpUnsupported, JvpLimit) as error:
            observations.append((None, str(error)))
        else:
            observations.append((answer, None))
    (left, left_obstacle), (right, right_obstacle) = observations
    return EffectJvpCheck(
        computation,
        arguments,
        direction,
        left,
        right,
        left_obstacle,
        right_obstacle,
    )


def _authored_law_report(
    module: QiecModule, obligation: EffectLawObligation
) -> EffectLawReport:
    """Report the judgement compilation made of a law written in the source.

    Parameters
    ----------
    module : QiecModule
        The checked source.
    obligation : EffectLawObligation
        An obligation of a law the source declares.

    Returns
    -------
    EffectLawReport
        The method's decision, or, for a law its author marks ``assumed``
        that the method cannot decide, no decision and the reason.
    """
    decision = decide_local_theory(module, obligation)
    if decision.evidence is None:
        return EffectLawReport(
            obligation, None, f"assumed by its declaration: {decision.reason}"
        )
    return EffectLawReport(obligation, decision.evidence, None)


def _law_report(
    module: QiecModule,
    obligation: EffectLawObligation,
    *,
    max_assignments: int,
    max_work: int,
    fuel: int,
) -> EffectLawReport:
    """Independently decide a supported obligation and keep its refusal.

    Parameters
    ----------
    module : QiecModule
        The source supplying the actual handler and equation.
    obligation : EffectLawObligation
        The requested method and scope.
    max_assignments : int
        The finite check's assignment bound.
    max_work : int
        The scalar check's normalization budget.
    fuel : int
        The exact interpreter's step bound per probe.

    Returns
    -------
    EffectLawReport
        The freshly checked evidence or a specific unresolved reason.
    """
    if obligation.guards:
        names = ", ".join(guard.name for guard in obligation.guards)
        return EffectLawReport(
            obligation, None, f"declared guard conditions remain unproved: {names}"
        )
    try:
        decision: _Decision
        if obligation.method == "finite":
            decision = check_finite_effect_law(
                module,
                obligation.equation,
                obligation.handler,
                max_assignments=max_assignments,
                fuel=fuel,
            )
        else:
            decision = check_scalar_effect_law(
                module,
                obligation.equation,
                obligation.handler,
                method=obligation.method,
                max_work=max_work,
                fuel=fuel,
            )
    except (
        FiniteLawLimit,
        FiniteLawUnsupported,
        PolynomialLawLimit,
        PolynomialLawUnsupported,
        RationalLawLimit,
        RationalLawUnsupported,
    ) as error:
        return EffectLawReport(obligation, None, str(error))
    return EffectLawReport(obligation, decision, None)


def _ordinary_stages(
    module: QiecModule,
    discharge: DischargedModule,
    computation: ComputationId,
    *,
    retain_source_handlers: bool = False,
) -> tuple[EffectExecutionStage, ...]:
    """Read the stages of the source computations reached after discharge.

    Parameters
    ----------
    module : QiecModule
        The source graph with the named roots and their stable identities.
    discharge : DischargedModule
        Its actual discharged graph and the reasons for retained handlers.
    computation : ComputationId
        The checked root of this request.
    retain_source_handlers : bool
        The target may render original handlers outside the selected rewrites.

    Returns
    -------
    tuple[EffectExecutionStage, ...]
        The selected native stages in source order.
    """
    reached, _ = _execution_reachability(discharge.module, computation)
    rewrites = {rewrite.computation: rewrite for rewrite in discharge.rewrites}
    obstacles = {obstacle.computation: obstacle for obstacle in discharge.obstacles}
    stages: list[EffectExecutionStage] = []
    for source in module.computations:
        if source.id not in reached:
            continue
        if (obstacle := obstacles.get(source.name)) is not None:
            stage = EffectExecutionStage(source.id, "reference", obstacle=obstacle)
        elif (rewrite := rewrites.get(source.id)) is not None:
            stage = EffectExecutionStage(source.id, rewrite.method, rewrite=rewrite)
        elif retain_source_handlers and installed_handlers(source.body):
            stage = EffectExecutionStage(source.id, "source-handler")
        else:
            stage = EffectExecutionStage(source.id, "direct")
        stages.append(stage)
    return tuple(stages)


def checked_effect_plan(
    bundle: EffectLawBundle,
    computation: ComputationId,
    *,
    interchanges: tuple[FiniteHandlerInterchange, ...] = (),
    law_evidence: tuple[EffectLawEvidence, ...] = (),
    max_assignments: int = 65_536,
    max_work: int = 65_536,
    fuel: int = 65_536,
    authored: frozenset[EffectLawObligation] = frozenset(),
    interchange_names: tuple[str, ...] = (),
) -> EffectPlan:
    """Report actual carrier shapes, exact law evidence, and ordinary discharge.

    Each law is checked against the source in the bundle. An unsupported
    method or exhausted limit stays visible beside decisions for other
    obligations. A named guard condition is an open hypothesis. Existing
    discharge uses its own checks and does not consume law reports.

    Parameters
    ----------
    bundle : EffectLawBundle
        The source module and the nominal obligations to inspect.
    computation : ComputationId
        The source declaration whose reachable handlers to classify.
    interchanges : tuple[FiniteHandlerInterchange, ...]
        Named finite observations checked independently of discharge.
    law_evidence : tuple[EffectLawEvidence, ...]
        Bound empirical or assumed evidence for requested obligations.
    max_assignments : int
        The maximum number of assignments per finite obligation.
    max_work : int
        The maximum symbolic work per scalar obligation.
    fuel : int
        The interpreter step limit per side and assignment when used by a
        finite or rational check.
    authored : frozenset[EffectLawObligation]
        The obligations of laws written in the source. Compilation decides
        each by `decide_local_theory`, refusing a refuted law and an
        undecidable one not marked ``assumed``; the plan reports the same
        judgement rather than deciding it again under its own limits.
    interchange_names : tuple[str, ...]
        The source names of the leading interchanges, those written in the
        source. Compilation decides each with the finite method's default
        bounds, refusing a refuted one and an undecidable one not marked
        ``assumed``; the plan reports the same judgement, and the bounds
        given here apply to the interchanges after them.

    Returns
    -------
    EffectPlan
        A report over the actual checked source, including every
        independently unresolved obligation.

    Raises
    ------
    ValueError
        If the computation, a bound, or an evidence attachment is invalid.
    """
    _validate_claim_limits(max_assignments, max_work, fuel)
    module = bundle.module
    validate_module(module)
    if not any(item.id == computation for item in module.computations):
        raise ValueError(f"unknown computation for effect plan `{computation}`")
    reach = reached_handlers(module, computation)
    carriers = tuple(
        classify_handler_carrier(module, handler.id)
        for handler in module.handlers
        if handler.id in reach
    )
    request = _ClaimRequest(
        bundle,
        interchanges,
        law_evidence,
        max_assignments,
        max_work,
        fuel,
        authored=authored,
        interchange_names=interchange_names,
    )
    laws, comparisons = _checked_claims(request)
    discharge = discharge_module(module)
    return EffectPlan(
        bundle,
        computation,
        carriers,
        laws,
        discharge,
        comparisons,
        _ordinary_stages(module, discharge, computation),
        _claim_request=request,
    )


def _checked_claims(
    request: _ClaimRequest,
) -> tuple[tuple[EffectLawReport, ...], tuple[EffectInterchangeReport, ...]]:
    """Decide every equation and finite interchange in the independent request.

    Parameters
    ----------
    request : _ClaimRequest
        The checked owner, claim statements and bounds.

    Returns
    -------
    tuple[tuple[EffectLawReport, ...], tuple[EffectInterchangeReport, ...]]
        All actual check results in request order.

    Raises
    ------
    ValueError
        If declared evidence has the wrong source or subject, or is repeated.
    """
    module = request.bundle.module
    by_obligation: dict[EffectLawObligation, EffectLawEvidence] = {}
    if request.law_evidence:
        digest = _module_digest(module)
        obligations = frozenset(request.bundle.obligations)
        for assertion in request.law_evidence:
            if (
                assertion.module_digest != digest
                or assertion.obligation not in obligations
            ):
                raise ValueError(
                    "effect law evidence names a different module or obligation"
                )
            if assertion.obligation in by_obligation:
                raise ValueError(
                    "duplicate declared evidence for an effect law obligation"
                )
            by_obligation[assertion.obligation] = assertion
    laws = tuple(
        replace(
            _authored_law_report(module, obligation)
            if obligation in request.authored
            else _law_report(
                module,
                obligation,
                max_assignments=request.max_assignments,
                max_work=request.max_work,
                fuel=request.fuel,
            ),
            declared_evidence=by_obligation.get(obligation),
        )
        for obligation in request.bundle.obligations
    )
    comparisons: list[EffectInterchangeReport] = []
    for index, statement in enumerate(request.interchanges):
        name = (
            request.interchange_names[index]
            if index < len(request.interchange_names)
            else None
        )
        # An interchange the source declares reports the judgement
        # compilation made of it, at the method's default bounds; the
        # request's bounds apply to the interchanges it asks for besides.
        try:
            decision = (
                check_finite_handler_interchange(module, statement)
                if name is not None
                else check_finite_handler_interchange(
                    module,
                    statement,
                    max_assignments=request.max_assignments,
                    fuel=request.fuel,
                )
            )
        except (FiniteLawLimit, FiniteLawUnsupported) as error:
            reason = (
                f"assumed by its declaration: {error}"
                if name is not None
                else str(error)
            )
            comparisons.append(EffectInterchangeReport(statement, None, reason, name))
        else:
            comparisons.append(EffectInterchangeReport(statement, decision, None, name))
    return laws, tuple(comparisons)


__all__ = [
    "EffectBernoulliAxisAtom",
    "EffectBernoulliAxisObservation",
    "EffectBernoulliAxisRequest",
    "EffectBernoulliBatchCheck",
    "EffectBernoulliTensorReplayCheck",
    "EffectExecutionStage",
    "EffectInterchangeReport",
    "EffectJvpCheck",
    "EffectLawReport",
    "EffectOutputJvpCheck",
    "EffectPlan",
    "EffectScalarObservationRequest",
    "EffectTargetClassification",
    "EffectTargetReport",
    "checked_effect_plan",
]
