"""Portable observations of checked effect target stages."""

from __future__ import annotations

import re
from typing import Literal

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE
from quivers.qiec._models import QiecModel
from quivers.qiec.contracts import DerivativeSemantics, Rational
from quivers.qiec.derivative_rule_schema import RationalDerivativeDeclaration
from quivers.qiec.effect_law_schema import EffectLawEvidence, EffectLawObligation
from quivers.qiec.handler_interchange import FiniteHandlerInterchange
from quivers.qiec.identifiers import (
    ComputationId,
    EffectInstanceId,
    OperationId,
    SiteId,
)

type _Stage = Literal[
    "direct",
    "handler-discharge",
    "recursive-state",
    "evidence-passing",
    "reference",
    "source-handler",
    "program-plan",
]
type _ClaimStatus = Literal["checked", "refuted", "unresolved"]
type _NativeObservationStage = Literal[
    "ordinary", "shared-fork", "finite-bernoulli-batch"
]
type _HelperProjection = Literal["source", "discharged"]
type _EmittedHelperStage = Literal[
    "direct",
    "source-handler",
    "handler-discharge",
    "recursive-state",
    "evidence-passing",
    "recursive-companion",
]
_HELPER_MANIFEST_TARGETS = frozenset(
    (
        "bugs",
        "church",
        "edward2",
        "gen",
        "jags",
        "numpyro",
        "pymc",
        "pyro",
        "stan",
        "turing",
        "webppl",
    )
)
type _TargetProjection = Literal["source", "discharged", "program-plan"]
type _ObstacleKind = Literal[
    "foreign",
    "forwarding",
    "recursion",
    "case",
    "growth",
    "address",
    "resumption-grade",
    "iteration",
    "tunnel",
]


_PROJECTION_STAGES: dict[_TargetProjection, frozenset[_Stage]] = {
    "source": frozenset(("direct", "source-handler")),
    "discharged": frozenset(
        (
            "direct",
            "handler-discharge",
            "recursive-state",
            "evidence-passing",
            "reference",
            "source-handler",
        )
    ),
    "program-plan": frozenset(("program-plan",)),
}


class EffectStageRecord(QiecModel):
    """One named source computation's observed target stage.

    Parameters
    ----------
    computation : ComputationId
        The original computation identity.
    stage : str
        A recognized effect execution stage in the emitted projection.
    companions : tuple of ComputationId
        The generated computations retained by a recursive state rewrite.
    obstacle : str or None
        The named discharge obstacle for a retained reference computation.
    """

    computation: ComputationId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    stage: _Stage
    companions: tuple[ComputationId, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    obstacle: _ObstacleKind | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )

    @dx.model_validator()
    def _validate_record(self) -> None:
        """Check the stage's allowed rewrite and refusal information.

        Raises
        ------
        ValueError
            If the named stage does not match the companions or obstacle.
        """
        self._validate_recursive_fields()
        if (self.stage == "reference") != (self.obstacle is not None):
            raise ValueError("only a reference stage needs a discharge obstacle")
        if self.stage == "recursive-state" and not self.companions:
            raise ValueError("a recursive state stage needs companions")
        if self.companions and self.stage not in (
            "recursive-state",
            "evidence-passing",
        ):
            raise ValueError(
                "only a recursive state or evidence-passing stage has companions"
            )
        if self.computation in self.companions or len(set(self.companions)) != len(
            self.companions
        ):
            raise ValueError(
                "effect stage companions need distinct generated identities"
            )


class EffectTargetEvidence(QiecModel):
    """An inert receipt of target emission or a named refusal.

    Loading checks the shape. The effect plan that owns the checked source
    can independently verify the receipt by repeating target preparation.

    Parameters
    ----------
    source_digest : str
        The SHA-256 digest of the canonical checked QIEC module.
    computation : ComputationId
        The selected source entry.
    target : str
        The requested public backend key.
    projection : str or None
        The observed source, discharged, or program-plan projection, if emitted.
    helper_projection : str or None
        The separate helper projection for an emitted program plan, including
        checked discharge applied to individual helpers.
    stages : tuple of EffectStageRecord
        The emitted graph's source stage records in report order.
    artifact_digest : str or None
        SHA-256 of the exact emitted bytes, if emission succeeded.
    refusals : tuple of str
        The named refusals returned by the target preparation or emitter.
    """

    source_digest: str
    computation: ComputationId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    target: str
    projection: _TargetProjection | None
    helper_projection: _HelperProjection | None
    stages: tuple[EffectStageRecord, ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    artifact_digest: str | None
    refusals: tuple[str, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)

    @dx.model_validator()
    def _validate_record(self) -> None:
        """Require canonical identity and consistent emitted or refused facts.

        Raises
        ------
        ValueError
            If an identity is malformed or the reported stage shape is inconsistent.
        """
        self._validate_recursive_fields()
        if re.fullmatch(r"[0-9a-f]{64}", self.source_digest) is None or (
            self.artifact_digest is not None
            and re.fullmatch(r"[0-9a-f]{64}", self.artifact_digest) is None
        ):
            raise ValueError("effect target evidence needs lowercase SHA-256 digests")
        if not self.target.strip() or any(not kind.strip() for kind in self.refusals):
            raise ValueError(
                "effect target evidence needs nonempty target and refusal names"
            )
        if len(set(self.refusals)) != len(self.refusals):
            raise ValueError("effect target evidence repeats a refusal")
        if self.projection is None:
            if (
                not self.refusals
                or self.artifact_digest is not None
                or self.helper_projection is not None
                or self.stages
            ):
                raise ValueError(
                    "a refused target cannot claim emitted stages or bytes"
                )
            return
        if self.artifact_digest is None or self.refusals:
            raise ValueError(
                "an emitted target needs an artifact digest and no refusals"
            )
        program = self.projection == "program-plan"
        if program != (self.helper_projection is not None) or (
            program and len(self.stages) != 1
        ):
            raise ValueError(
                "a program projection needs its single stage and helper projection"
            )
        computations = {stage.computation for stage in self.stages}
        if (
            len(computations) != len(self.stages)
            or self.computation not in computations
        ):
            raise ValueError(
                "effect target stages need distinct identities and the selected entry"
            )
        if any(
            stage.stage not in _PROJECTION_STAGES[self.projection]
            for stage in self.stages
        ):
            raise ValueError(
                "an effect stage is incompatible with the target projection"
            )

    @property
    def external_derivative(self) -> DerivativeSemantics:
        """Report the derivative scope that target emission establishes.

        Returns
        -------
        DerivativeSemantics
            The existing external-unverified or export-refused observation.
        """
        reason = (
            "target export refused"
            if self.refusals
            else "external derivative unverified"
        )
        return DerivativeSemantics.none(reason)


class EffectHelperStageRecord(QiecModel):
    """The selected stage of one QIEC definition carried by a target.

    Parameters
    ----------
    computation : ComputationId
        The identity in the target's checked QIEC namespace.
    stage : str
        The selected rewrite, retained source handler, direct definition,
        or generated recursive companion.
    generated_for : ComputationId or None
        The originating computation for a generated companion.
    """

    computation: ComputationId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    stage: _EmittedHelperStage
    generated_for: ComputationId | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )

    @dx.model_validator()
    def _validate_record(self) -> None:
        """Check that a generated helper has a distinct originating computation.

        Raises
        ------
        ValueError
            If the stage and origin disagree or a companion names itself.
        """
        self._validate_recursive_fields()
        if (self.stage == "recursive-companion") != (self.generated_for is not None):
            raise ValueError(
                "only an emitted recursive companion has a generated owner"
            )
        if self.computation == self.generated_for:
            raise ValueError("an emitted recursive companion needs a distinct owner")


class EffectTargetHelperEvidence(QiecModel):
    """The QIEC definitions carried by a checked target artifact.

    A receipt reports the compiler's definition selection. The selected
    program plan and runtime support code have their own emission paths.
    Decoding checks structure. The independent effect plan repeats the
    target preparation and emission to verify the recorded selection.

    Parameters
    ----------
    emission : EffectTargetEvidence
        The existing target receipt with the artifact digest or named refusal.
    helpers : tuple of EffectHelperStageRecord
        The selected QIEC definitions in renderer order. A refused export
        has no emitted definitions.
    """

    emission: EffectTargetEvidence = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    helpers: tuple[EffectHelperStageRecord, ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )

    @dx.model_validator()
    def _validate_record(self) -> None:
        """Check target scope, unique identities and recorded companion owners.

        Raises
        ------
        ValueError
            If a target is outside the manifest scope or a row is inconsistent.
        """
        self._validate_recursive_fields()
        if self.emission.target not in _HELPER_MANIFEST_TARGETS:
            raise ValueError(
                "effect helper evidence requires a supported target selector"
            )
        if self.emission.refusals and self.helpers:
            raise ValueError("a refused target cannot claim emitted helper stages")
        stages = {row.computation: row.stage for row in self.helpers}
        if len(stages) != len(self.helpers):
            raise ValueError("emitted helper identities must be distinct")
        if any(
            row.generated_for in stages
            and stages[row.generated_for] not in ("recursive-state", "evidence-passing")
            for row in self.helpers
            if row.generated_for is not None
        ):
            raise ValueError(
                "an emitted companion owner needs the recursive-state or "
                "evidence-passing stage"
            )

    @property
    def external_derivative(self) -> DerivativeSemantics:
        """Report the external derivative status of the underlying emission.

        Returns
        -------
        DerivativeSemantics
            The existing external-unverified or export-refused observation.
        """
        return self.emission.external_derivative


type _NativeJvpOutcome = tuple[Rational, Rational] | str
type _RuleDomain = tuple[tuple[tuple[int, ...], Rational], ...]


class EffectDerivativeRequest(QiecModel):
    """Independently select the target and exact derivative checks to verify.

    Parameters
    ----------
    target : str
        The requested public target key.
    arguments, direction : tuple of Rational or None
        A point and tangent in positional parameter order. An empty tuple
        requests the scalar check for a computation with no parameters.
    rule : RationalDerivativeDeclaration or None
        The nominal source action to check.
    fuel, max_rule_work : int
        Reference steps per evaluation and symbolic work for the rule check.
    """

    target: str
    arguments: tuple[Rational, ...] | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )
    direction: tuple[Rational, ...] | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )
    rule: RationalDerivativeDeclaration | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )
    fuel: int = 65_536
    max_rule_work: int = 65_536

    @dx.model_validator()
    def _validate_record(self) -> None:
        """Check the request's coordinates and exact bounds.

        Raises
        ------
        ValueError
            If the target, bounds or derivative request are missing or malformed.
        """
        self._validate_recursive_fields()
        if not self.target.strip():
            raise ValueError("a derivative request needs a target")
        if (self.arguments is None) != (self.direction is None) or (
            self.arguments is not None
            and self.direction is not None
            and len(self.arguments) != len(self.direction)
        ):
            raise ValueError("derivative point and direction need equal arity")
        if self.arguments is None and self.rule is None:
            raise ValueError("a derivative request needs a point or a source rule")
        if any(
            type(bound) is not int or bound < 1
            for bound in (self.fuel, self.max_rule_work)
        ):
            raise ValueError("derivative check bounds must be positive integers")


class EffectTargetDerivativeEvidence(QiecModel):
    """Exact QIEC derivative observations paired with one target receipt.

    A native comparison evaluates the two QIEC graphs at the requested
    point and tangent. A rational rule decision concerns the original
    source on the nonzero domain of its recorded polynomial. Checking
    either observation leaves the external derivative unverified.

    Parameters
    ----------
    emission : EffectTargetEvidence
        The selected target artifact or named export refusal.
    request : EffectDerivativeRequest
        The exact independently selected checks and bounds.
    native_source, native_staged : tuple of Rational or str or None
        Each result as (value, tangent) or the graph's reference refusal.
    native_obstacle : str or None
        Why the requested comparison lacks a comparable emitted stage.
    rule_status : str or None
        The source rule's checked, refuted or unresolved status.
    rule_domain : tuple or None
        The exact domain polynomial's (exponents, coefficient) terms.
    rule_obstacle : str or None
        The source rule's obstacle when its check is unresolved.
    """

    emission: EffectTargetEvidence = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    request: EffectDerivativeRequest = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    native_source: _NativeJvpOutcome | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )
    native_staged: _NativeJvpOutcome | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )
    native_obstacle: str | None = None
    rule_status: _ClaimStatus | None = None
    rule_domain: _RuleDomain | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )
    rule_obstacle: str | None = None

    @dx.model_validator()
    def _validate_record(self) -> None:
        """Require complete outcomes for the requested checks.

        Raises
        ------
        ValueError
            If a target or check result disagrees with the record's request.
        """
        self._validate_recursive_fields()
        if self.emission.target != self.request.target:
            raise ValueError("derivative evidence names another target")
        native = (self.native_source, self.native_staged)
        blocked = self.emission.projection in (None, "program-plan")
        if self.request.arguments is None:
            valid_native = native == (None, None) and self.native_obstacle is None
        elif blocked:
            valid_native = native == (None, None) and bool(self.native_obstacle)
        else:
            valid_native = (
                all(item is not None for item in native)
                and self.native_obstacle is None
            )
        if not valid_native:
            raise ValueError(
                "derivative evidence needs the requested native observations or stage obstacle"
            )
        if any(
            isinstance(reason, str) and not reason.strip()
            for reason in (*native, self.native_obstacle, self.rule_obstacle)
        ):
            raise ValueError("a derivative obstacle needs a reason")

        if self.request.rule is None:
            valid_rule = (
                self.rule_status is None
                and self.rule_domain is None
                and self.rule_obstacle is None
            )
        elif self.rule_status == "unresolved":
            valid_rule = self.rule_domain is None and self.rule_obstacle is not None
        else:
            valid_rule = (
                self.rule_status is not None
                and self.rule_domain is not None
                and self.rule_obstacle is None
            )
        if not valid_rule:
            raise ValueError(
                "derivative evidence needs the requested rule decision or obstacle"
            )

    @property
    def native_status(self) -> _ClaimStatus | None:
        """Report the result of the exact comparison when requested.

        Returns
        -------
        str or None
            Agreement, disagreement, unresolved comparison or no request.
        """
        if self.request.arguments is None:
            return None
        if not isinstance(self.native_source, tuple) or not isinstance(
            self.native_staged, tuple
        ):
            return "unresolved"
        return "checked" if self.native_source == self.native_staged else "refuted"

    @property
    def external_derivative(self) -> DerivativeSemantics:
        """Read the external scope of the underlying emission.

        Returns
        -------
        DerivativeSemantics
            The existing external-unverified or export-refused observation.
        """
        return self.emission.external_derivative


class EffectTargetOutputRecord(QiecModel):
    """One logical program output and its observed backend coordinates.

    Parameters
    ----------
    ordinal : int
        The zero-based source return ordinal.
    local : str
        The checked local returned at this ordinal.
    label : str or None
        The logical source label when the return pattern is labelled.
    coordinate : tuple of int or None
        The empty path for a single returned value, a one-element positional
        path for an element of a tuple or array, or an unverified path.
    native_obstacle : str or None
        The reason a requested native action is unverified. An absent
        reason means no native action was requested.
    external_obstacle : str
        The reason an external derivative is unavailable.
    """

    ordinal: int
    local: str
    label: str | None
    coordinate: tuple[int, ...] | None = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    native_obstacle: str | None
    external_obstacle: str

    @dx.model_validator()
    def _validate_record(self) -> None:
        """Validate an individual output item structurally.

        Raises
        ------
        ValueError
            If the ordinal, local, label, coordinate or reason is malformed.
        """
        self._validate_recursive_fields()
        if type(self.ordinal) is not int or self.ordinal < 0 or not self.local.strip():
            raise ValueError(
                "an output needs a nonnegative ordinal and a checked local"
            )
        if self.label is not None and not self.label.strip():
            raise ValueError("an output label must be nonempty")
        if self.coordinate is not None and (
            any(type(part) is not int for part in self.coordinate)
            or self.coordinate not in ((), (self.ordinal,))
        ):
            raise ValueError("an output coordinate must select its source ordinal")
        if not self.external_obstacle.strip() or (
            self.native_obstacle is not None and not self.native_obstacle.strip()
        ):
            raise ValueError("an unverified derivative needs a reason")


class EffectTargetOutputEvidence(QiecModel):
    """Bind logical program returns to the target renderer's result layout.

    The existing derivative receipt attests the whole target artifact and
    request. The rows identify separate outputs with their own scope.
    This observation does not establish external differentiation.

    Parameters
    ----------
    observation : EffectTargetEvidence or EffectTargetDerivativeEvidence
        The selected emission with any independently requested derivative checks.
    outputs : tuple of EffectTargetOutputRecord
        The checked program's outputs in source return order.
    layout : {"single", "tuple", "array"} or None
        The actual result layout of an admitted renderer, if verified.
    coordinate_obstacle : str or None
        The reason coordinates cannot be verified, when there is no layout.
    """

    observation: EffectTargetEvidence | EffectTargetDerivativeEvidence = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    outputs: tuple[EffectTargetOutputRecord, ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    layout: Literal["single", "tuple", "array"] | None
    coordinate_obstacle: str | None

    @dx.model_validator()
    def _validate_record(self) -> None:
        """Validate a single ordered program return with its requested scope.

        Raises
        ------
        ValueError
            If outputs, coordinates or derivative scopes disagree.
        """
        self._validate_recursive_fields()
        derivative = self.derivative
        emission = self.emission
        if emission.projection not in ("program-plan", None) or not self.outputs:
            raise ValueError("output evidence needs a checked program return")
        labels = tuple(row.label for row in self.outputs if row.label is not None)
        if labels and (
            len(labels) != len(self.outputs) or len(set(labels)) != len(labels)
        ):
            raise ValueError("program output labels must be complete and distinct")
        if tuple(row.ordinal for row in self.outputs) != tuple(
            range(len(self.outputs))
        ):
            raise ValueError("program outputs must follow consecutive source ordinals")
        if self.layout is None:
            if self.coordinate_obstacle is None or not self.coordinate_obstacle.strip():
                raise ValueError("unverified output coordinates need a reason")
        else:
            shaped = (
                "single"
                if len(self.outputs) == 1
                else {"pyro": "tuple", "webppl": "array"}.get(emission.target)
            )
            if (
                self.coordinate_obstacle is not None
                or emission.projection is None
                or emission.target not in ("pyro", "webppl")
                or self.layout != shaped
            ):
                raise ValueError("output layout disagrees with the emitted program")
        (external,) = emission.external_derivative.missing
        native = derivative.native_obstacle if derivative is not None else None
        for row in self.outputs:
            coordinate = (
                None
                if self.layout is None
                else (() if self.layout == "single" else (row.ordinal,))
            )
            if row.coordinate != coordinate:
                raise ValueError("output coordinate disagrees with the emitted layout")
            if row.native_obstacle != native or (row.external_obstacle != external):
                raise ValueError("output derivative scope disagrees with the artifact")

    @property
    def emission(self) -> EffectTargetEvidence:
        """Read the underlying selected artifact or refusal.

        Returns
        -------
        EffectTargetEvidence
            The original target emission receipt.
        """
        if isinstance(self.observation, EffectTargetDerivativeEvidence):
            return self.observation.emission
        return self.observation

    @property
    def derivative(self) -> EffectTargetDerivativeEvidence | None:
        """Read the whole-program derivative request, when present.

        Returns
        -------
        EffectTargetDerivativeEvidence or None
            The existing scoped derivative report.
        """
        if isinstance(self.observation, EffectTargetDerivativeEvidence):
            return self.observation
        return None


class EffectClaimRecord(QiecModel):
    """One requested returned-value check with its independently observed status.

    Parameters
    ----------
    subject : EffectLawObligation or FiniteHandlerInterchange
        The exact nominal check the owner requested.
    name : str or None
        The equation or authored interchange name. A programmatic interchange
        may be identified only by its two wrapper identities.
    status : {"checked", "refuted", "unresolved"}
        The exact check's outcome.
    reason : str or None
        The diagnostic for an unresolved check.
    declared_evidence : EffectLawEvidence or None
        An explicitly attached test or assumption of an equation. The exact
        check's status remains independent of this declaration.
    """

    subject: EffectLawObligation | FiniteHandlerInterchange = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    name: str | None
    status: _ClaimStatus
    reason: str | None
    declared_evidence: EffectLawEvidence | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )

    @dx.model_validator()
    def _validate_record(self) -> None:
        """Require a consistent nominal check, status and declaration.

        Raises
        ------
        ValueError
            If the name, unresolved reason or declared evidence is inconsistent.
        """
        self._validate_recursive_fields()
        if self.name is not None and not self.name.strip():
            raise ValueError("an effect claim name must be nonempty")
        if (
            isinstance(self.subject, EffectLawObligation)
            and self.name != self.subject.equation.name
        ):
            raise ValueError("an effect claim needs its equation name")
        if (self.status == "unresolved") != (self.reason is not None) or (
            self.reason is not None and not self.reason.strip()
        ):
            raise ValueError("only an unresolved effect claim needs a reason")
        if (
            self.declared_evidence is not None
            and self.declared_evidence.obligation != self.subject
        ):
            raise ValueError("declared evidence names another effect claim")


class EffectTargetClaimEvidence(QiecModel):
    """A target receipt paired with the owner's complete requested claim checks.

    The record is inert when decoded. An independent checked plan rechecks
    the target and every claim under its own request and bounds. The claim
    checks establish scoped returned-value observations.

    Parameters
    ----------
    emission : EffectTargetEvidence
        The normal target-stage receipt or named export refusal.
    max_assignments : int
        Assignment bound per finite check.
    max_work : int
        Exact algebraic work bound per scalar check.
    fuel : int
        Exact interpreter fuel per side and assignment.
    claims : tuple of EffectClaimRecord
        Every law in canonical bundle order, followed by the interchanges in
        requested order. This includes unproved and refuted requests.
    """

    emission: EffectTargetEvidence = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    max_assignments: int
    max_work: int
    fuel: int
    claims: tuple[EffectClaimRecord, ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )

    @dx.model_validator()
    def _validate_record(self) -> None:
        """Check the recorded bounds and the scope of attached declarations.

        Raises
        ------
        ValueError
            If a bound is invalid or a declaration identifies another source.
        """
        self._validate_recursive_fields()
        _validate_claim_limits(self.max_assignments, self.max_work, self.fuel)
        if any(
            row.declared_evidence is not None
            and row.declared_evidence.module_digest != self.emission.source_digest
            for row in self.claims
        ):
            raise ValueError("declared effect claim evidence identifies another source")

    @property
    def external_derivative(self) -> DerivativeSemantics:
        """Report the external derivative status of the underlying emission.

        Returns
        -------
        DerivativeSemantics
            The emission's external-unverified or export-refused observation.
        """
        return self.emission.external_derivative


class EffectRankedObservationRequest(QiecModel):
    """Select the ranked target observation and exact evaluation limits.

    Parameters
    ----------
    target : str
        The public target key.
    observation : {"finite-answer", "addressed-trace"}
        The finite returned value or the original addressed trace.
    max_checks, max_weighted_state_cells, max_formal_checks : int
        The finite algebra, suffix table, and formal coefficient limits.
    fuel : int
        The reference machine step limit per checked call.
    """

    target: str
    observation: Literal["finite-answer", "addressed-trace"]
    max_checks: int = 65_536
    max_weighted_state_cells: int = 65_536
    max_formal_checks: int = 65_536
    fuel: int = 65_536

    @dx.model_validator()
    def _validate_record(self) -> None:
        """Check the observation and bounds.

        Raises
        ------
        ValueError
            If the target is empty or a bound is not a positive integer.
        """
        self._validate_recursive_fields()
        if not self.target.strip():
            raise ValueError("a ranked observation needs a target")
        for name in (
            "max_checks",
            "max_weighted_state_cells",
            "max_formal_checks",
            "fuel",
        ):
            bound = getattr(self, name)
            if type(bound) is not int or bound < 1:
                raise ValueError(f"{name} must be a positive integer")


class EffectTargetRankedEvidence(QiecModel):
    """An inert receipt of a ranked finite answer emission or target refusal.

    Verification repeats the actual observation on its checked owner.
    The artifact observes the finite returned value and any formal
    coefficients represented in that value.

    Parameters
    ----------
    source_digest : str
        The SHA-256 digest of the checked QIEC module.
    computation : ComputationId
        The original nominal source entry.
    request : EffectRankedObservationRequest
        The selected target, observation, and bounds.
    algebra_digest, formal_base_digest : str or None
        Digests of the exact nominal operations and units. The formal
        base digest is absent when there is no formal coefficient request.
    stage : "ranked-weighted-state-tabulation" or None
        The executed stage for an emitted finite answer.
    tabulation_digest : str or None
        The binding to the checked address scope, algebra proofs, exact
        answer, and observed work, including any formal coefficients.
    artifact_digest : str or None
        SHA-256 of the emitted bytes.
    refusals : tuple of str
        The named target refusals if the requested observation cannot emit.
    """

    source_digest: str
    computation: ComputationId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    request: EffectRankedObservationRequest = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    algebra_digest: str
    formal_base_digest: str | None
    stage: Literal["ranked-weighted-state-tabulation"] | None
    tabulation_digest: str | None
    artifact_digest: str | None
    refusals: tuple[str, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)

    @dx.model_validator()
    def _validate_record(self) -> None:
        """Check identity shape and consistency of the reported outcome.

        Raises
        ------
        ValueError
            If digests or emitted and refused observations are inconsistent.
        """
        self._validate_recursive_fields()
        digests = (self.source_digest, self.algebra_digest) + tuple(
            digest
            for digest in (
                self.formal_base_digest,
                self.tabulation_digest,
                self.artifact_digest,
            )
            if digest is not None
        )
        if any(re.fullmatch(r"[0-9a-f]{64}", digest) is None for digest in digests):
            raise ValueError("ranked target evidence needs lowercase SHA-256 digests")
        if any(not kind.strip() for kind in self.refusals) or len(
            set(self.refusals)
        ) != len(self.refusals):
            raise ValueError("ranked target refusals must be nonempty and distinct")
        if self.stage is None:
            if (
                not self.refusals
                or self.artifact_digest is not None
                or self.tabulation_digest is not None
            ):
                raise ValueError(
                    "a ranked target refusal cannot claim bytes or tabulation"
                )
        elif (
            self.request.observation != "finite-answer"
            or self.refusals
            or self.artifact_digest is None
            or self.tabulation_digest is None
        ):
            raise ValueError("a ranked emission needs a finite answer and its digests")

    @property
    def external_derivative(self) -> DerivativeSemantics:
        """Report the derivative scope of ranked emission.

        Returns
        -------
        DerivativeSemantics
            The external-unverified or export-refused observation.
        """
        reason = (
            "target export refused"
            if self.refusals
            else "external derivative unverified"
        )
        return DerivativeSemantics.none(reason)


class EffectNativeObservationEvidence(QiecModel):
    """An inert, portable receipt of a checked native observation.

    An independent owner can rerun the exact request and check these
    digests. A scalar receipt concerns the returned value and directional
    action. An axis receipt concerns the selected outward Random law and
    its exact directional observations.

    Parameters
    ----------
    source_digest : str
        The canonical digest of the original checked QIEC module.
    computation : ComputationId
        The original nominal entry.
    request_digest : str
        The canonical exact inputs, selection rule, and work limits.
    stage : {"ordinary", "shared-fork", "finite-bernoulli-batch"}
        The native stage that was actually observed.
    staged_digest : str
        The canonical digest of the selected native computation module.
    observation_digest : str
        The canonical digest of the exact scoped observations and work.
    """

    source_digest: str
    computation: ComputationId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    request_digest: str
    stage: _NativeObservationStage
    staged_digest: str
    observation_digest: str

    @dx.model_validator()
    def _validate_record(self) -> None:
        """Check the native receipt's closed stage and digest shape.

        Raises
        ------
        ValueError
            If a stage or digest has a noncanonical form.
        """
        self._validate_recursive_fields()
        _validate_native_evidence_digests(
            self.source_digest,
            self.request_digest,
            self.staged_digest,
            self.observation_digest,
        )


class EffectScoredBernoulliTensorEvidence(QiecModel):
    """An inert receipt of a checked float64 score and draw replay.

    The verifier independently repeats physical replay and scalar source
    comparison before comparing the measured bytes. Exact remeasurement
    binds this observation to the execution domain in its request.

    Parameters
    ----------
    source_digest, staged_digest : str
        The canonical digests of the original module and selected graph.
    computation : ComputationId
        The original nominal source entry.
    request_digest : str
        The exact shapes, values, directions, tapes and work limits.
    stage : {"scored-bernoulli-tensor-replay"}
        The checked physical stage.
    observation_digest : str
        The measured values, separate score channels and directional
        actions, chronological addresses and work.
    """

    source_digest: str
    computation: ComputationId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    request_digest: str
    stage: Literal["scored-bernoulli-tensor-replay"]
    staged_digest: str
    observation_digest: str

    @dx.model_validator()
    def _validate_record(self) -> None:
        """Check the detached receipt's stage and digest shape.

        Raises
        ------
        ValueError
            If a stage or digest has a noncanonical form.
        """
        self._validate_recursive_fields()
        _validate_native_evidence_digests(
            self.source_digest,
            self.request_digest,
            self.staged_digest,
            self.observation_digest,
        )


def _validate_native_evidence_digests(*digests: str) -> None:
    """Require canonical digests for a detached native observation.

    Parameters
    ----------
    *digests : str
        The source, request, staged graph and measured observation digests.

    Raises
    ------
    ValueError
        If any digest is outside the lowercase SHA-256 format.
    """
    if any(re.fullmatch(r"[0-9a-f]{64}", digest) is None for digest in digests):
        raise ValueError("native observation evidence needs lowercase SHA-256 digests")


class EffectRowParallelTensorEvidence(QiecModel):
    """An inert exact measurement of a checked nominal row operation replay.

    Parameters
    ----------
    source_digest, staged_digest : str
        The original checked source and selected graph digests.
    computation : ComputationId
        The original entry.
    axis : str
        The original row-axis label.
    operations : tuple
        The ordered exact (instance, operation, implementation) declarations.
    request_digest : str
        The complete independent input, tape, direction and selection digest.
    stage : {"row-parallel-tensor-replay"}
        The actually checked native stage.
    observation_digest : str
        The measured answers, actions, separate score channels, addresses
        and work digest.
    """

    source_digest: str
    computation: ComputationId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    axis: str
    operations: tuple[tuple[EffectInstanceId, OperationId, ComputationId], ...] = (
        dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    )
    request_digest: str
    stage: Literal["row-parallel-tensor-replay"]
    staged_digest: str
    observation_digest: str

    @dx.model_validator()
    def _validate_record(self) -> None:
        """Check the structured identity of the detached measurement.

        Raises
        ------
        ValueError
            If a label, stage, nominal key or digest is invalid.
        """
        self._validate_recursive_fields()
        _validate_native_evidence_digests(
            self.source_digest,
            self.request_digest,
            self.staged_digest,
            self.observation_digest,
        )
        if not self.axis.strip():
            raise ValueError("row-parallel evidence needs a nonempty axis label")
        keys = {(instance, operation) for instance, operation, _ in self.operations}
        if not keys or len(keys) != len(self.operations):
            raise ValueError(
                "row-parallel evidence needs distinct nominal operation keys"
            )


class EffectWeightedValueEvidence(QiecModel):
    """An inert receipt of selecting a checked weighted returned-value graph.

    Verification selects the graph again from the original source under an
    independent request. The receipt makes a structural claim about the graph
    and its complete occurrence schedule. It records no point evaluation.

    Parameters
    ----------
    source_digest, staged_digest : str
        The canonical digests of the checked source and selected graph.
    computation : ComputationId
        The original nominal entry.
    request_digest : str
        The canonical digest of the entry, operators, scope and exact limits.
    stage : {"weighted-shared-value"}
        The checked weighted sharing rule.
    observation : {"returned-value"}
        The observation for which the graph was selected.
    request_sites, resume_sites : tuple of SiteId
        The original written sites in their selected order.
    syntax_nodes, operand_slots, outer_operands : int
        The measured syntax, ordinary call operand slots, and generated slots
        forwarding unchanged outer arguments.
    requests, occurrences, leaves : int
        The complete weighted request, resumption and terminal counts. These
        exclude the internal execution work of named helpers.
    """

    source_digest: str
    staged_digest: str
    computation: ComputationId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    request_digest: str
    stage: Literal["weighted-shared-value"]
    observation: Literal["returned-value"]
    request_sites: tuple[SiteId, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    resume_sites: tuple[SiteId, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    syntax_nodes: int
    operand_slots: int
    outer_operands: int
    requests: int
    occurrences: int
    leaves: int

    @dx.model_validator()
    def _validate_record(self) -> None:
        """Check the detached digest, ordered source sites and count shapes.

        Raises
        ------
        ValueError
            If a digest, set of written sites or count is malformed.
        """
        self._validate_recursive_fields()
        digests = self.source_digest, self.staged_digest, self.request_digest
        if any(re.fullmatch(r"[0-9a-f]{64}", digest) is None for digest in digests):
            raise ValueError("weighted value evidence needs lowercase SHA-256 digests")
        for sites in (self.request_sites, self.resume_sites):
            if not sites or len(set(sites)) != len(sites):
                raise ValueError("weighted value evidence needs distinct written sites")
        positive = self.syntax_nodes, self.requests, self.occurrences, self.leaves
        slots = self.operand_slots, self.outer_operands
        if (
            any(type(count) is not int or count < 1 for count in positive)
            or any(type(count) is not int or count < 0 for count in slots)
            or self.outer_operands > self.operand_slots
        ):
            raise ValueError("weighted value evidence has invalid counts")


def _validate_claim_limits(max_assignments: int, max_work: int, fuel: int) -> None:
    """Check the bounds used by the exact claim checkers.

    Parameters
    ----------
    max_assignments, max_work, fuel : int
        Finite assignment, scalar work, and interpreter fuel limits.

    Raises
    ------
    ValueError
        If a bound is not a positive integer.
    """
    for name, limit in (
        ("max_assignments", max_assignments),
        ("max_work", max_work),
        ("fuel", fuel),
    ):
        if type(limit) is not int or limit < 1:
            raise ValueError(f"{name} must be a positive integer")


__all__ = [
    "EffectClaimRecord",
    "EffectDerivativeRequest",
    "EffectHelperStageRecord",
    "EffectNativeObservationEvidence",
    "EffectScoredBernoulliTensorEvidence",
    "EffectRowParallelTensorEvidence",
    "EffectRankedObservationRequest",
    "EffectStageRecord",
    "EffectTargetClaimEvidence",
    "EffectTargetDerivativeEvidence",
    "EffectTargetEvidence",
    "EffectTargetHelperEvidence",
    "EffectTargetOutputEvidence",
    "EffectTargetOutputRecord",
    "EffectTargetRankedEvidence",
    "EffectWeightedValueEvidence",
]
