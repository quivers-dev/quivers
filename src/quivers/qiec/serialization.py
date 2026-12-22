"""Canonical wire codec for stable QIEC graphs.

The codec is an explicit allowlist, not a generic Python object serializer.
Only frozen kernel records, concrete identifier classes, kernel enums, tuples,
bytes, and JSON scalars cross the boundary.  Runtime attachments, handler
callbacks, modules, mappings, and unknown future node tags are rejected.
"""

from __future__ import annotations

from collections.abc import Callable
from enum import Enum
import json
import math
from typing import cast

import didactic.api as dx

from quivers.qiec._json import JsonValue
from quivers.qiec.digests import digest_text
from quivers.qiec.coverage import (
    BranchPattern,
    BranchRefinement,
    CoverageResult,
    CoverageStatus,
    Reachability,
)
from quivers.qiec._models import field_types, validate_shape
from quivers.core.laws import (
    Assumed,
    Citation,
    ClaimSubject,
    Decided,
    Law,
    LawClaim,
    Proved,
    Requirement,
    Tested,
    TieRule,
)
from quivers.qiec.contracts import (
    AbsoluteError,
    AbsoluteLogError,
    AccuracyContract,
    AccuracyReport,
    Acyclic,
    Argument,
    ArgumentBound,
    Attainment,
    Best,
    BestKnown,
    BiasBound,
    BiasUnknown,
    BooleanProofWeightRows,
    Bounded,
    BudgetExhausted,
    Certified,
    Completed,
    ComplexityBound,
    ComplexityClaim,
    ComplexityParameter,
    ComposedTerm,
    Composition,
    ComputationModel,
    Condition,
    Conditional,
    ContractField,
    Control,
    ControlReached,
    Deficient,
    DerivativeEntry,
    DerivativeReport,
    DerivativeSemantics,
    DualityGap,
    Enclosure,
    Exact,
    FailurePolicy,
    Fold,
    Forest,
    GroupingRecord,
    Heuristic,
    InterpretationId,
    JudgmentPattern,
    KBest,
    KLDivergence,
    LinearCyclic,
    Marginal,
    MonotonePolynomial,
    NoRetention,
    NonlinearFold,
    NormalizedWeightRows,
    Numerics,
    ObjectiveGap,
    OccurrenceId,
    OperationBound,
    Outcome,
    PackedForest,
    ParameterId,
    ParentCounts,
    Phase,
    PhaseInapplicable,
    PresentationId,
    Probabilistic,
    ProvedOptimal,
    ProjectedWeightRows,
    QuerySpec,
    Rational,
    Refusal,
    RefusalCode,
    WorkField,
    RelativeError,
    RequestedEvidence,
    ResourceBudget,
    Sample,
    SiteEstimator,
    Statistic,
    Support,
    Target,
    TotalVariation,
    Unbiased,
    Unresolved,
    Unrolled,
    Weight,
    WeightedProofRows,
    WorkReport,
)
from quivers.qiec.contextual_edit_runtime import (
    FixedContextualEditRequest,
    FixedGlobalContextualEditRequest,
)
from quivers.qiec.declarations import ConstructorDecl, FamilyDecl, FieldDef
from quivers.qiec.effect_law_schema import (
    EffectEquation,
    EffectLawBundle,
    EffectLawEvidence,
    EffectLawObligation,
)
from quivers.qiec.derivative_rule_schema import RationalDerivativeDeclaration
from quivers.qiec.effect_stage_schema import (
    EffectClaimRecord,
    EffectDerivativeRequest,
    EffectHelperStageRecord,
    EffectNativeObservationEvidence,
    EffectScoredBernoulliTensorEvidence,
    EffectRowParallelTensorEvidence,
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
)
from quivers.qiec.handler_interchange import FiniteHandlerInterchange
from quivers.qiec.pruned_string_graph_runtime import PrunedStringGraphRequest
from quivers.qiec.pruned_belief_certificate import CertifiedPrunedStringGraphRequest
from quivers.qiec.alignment_map_runtime import JointAlignmentMapRequest
from quivers.qiec.paired_alignment_map_runtime import PairedAlignmentMapRequest
from quivers.qiec.finite_ep_runtime import (
    FiniteStringEPRequest,
    HigherOrderFiniteStringEPRequest,
)
from quivers.qiec.regular_ep_runtime import RegularStringEPRequest
from quivers.qiec.relation_backoff import FixedBackoffRelationRequest
from quivers.qiec.relation_cascades import RelationCascadeSpec, RelationCascadeStep
from quivers.qiec.relation_composition import (
    ComposedRelationSpec,
    FixedComposedRelationRequest,
)
from quivers.qiec.relation_feature_moments import (
    FixedComposedArcFeatureMomentRequest,
    FixedCyclicRelationFeatureMomentRequest,
    FixedRelationFeatureMomentRequest,
    FixedRelationFeatureObservation,
)
from quivers.qiec.relation_marginal_map import FixedRelationMarginalMapRequest
from quivers.qiec.relation_capped_path_law import (
    FixedCappedCyclicRelationPathSampleRequest,
)
from quivers.qiec.relation_path_law import (
    FixedCyclicRelationPathSampleRequest,
    FixedRelationPathSampleRequest,
)
from quivers.qiec.centered_string_certificate import (
    CenteredCyclicStringLogProbCertificateRequest,
    CenteredStringLogProbCertificateRequest,
)
from quivers.qiec.centered_string_runtime import CenteredStringLogProbRequest
from quivers.qiec.relation_log_path_certificate import (
    FixedCyclicLogProbPathCertificateRequest,
    FixedLogProbPathCertificateRequest,
)
from quivers.qiec.relation_path_certificate import FixedMarkovPathCertificateRequest
from quivers.qiec.relation_path_rank import FixedRelationPathRankRequest
from quivers.qiec.relation_ranked import FixedRankedOTRelationRequest
from quivers.qiec.relation_transforms import (
    BinaryRelationTransformSpec,
    FixedTransformedRelationRequest,
    UnaryRelationTransformSpec,
)
from quivers.qiec.relations import (
    ConditionedRelation,
    FixedMinimizedRelationRequest,
    FixedRelationArcCountsRequest,
    FixedRelationCostRequest,
    FixedRelationRequest,
    RationalRelationSpec,
    RelationTapeWord,
    RelationWeightComplement,
)
from quivers.qiec.string_graphs import StringFactorGraphSpec, TreeStringGraphRequest
from quivers.qiec.string_solvers import (
    JointAlignmentMapConfig,
    JointAlignmentMapDecomposition,
    JointAlignmentMapFeatureBudgetConfig,
    JointAlignmentMapGapConfig,
    PrunedStringBPConfig,
    RegularStringEPConfig,
    RegularStringEPPolicy,
)
from quivers.qiec._scoped_interpretation_binding import ScopedInterpretationBinding
from quivers.qiec._closed_interpretation_binding import ClosedInterpretationBinding
from quivers.qiec._proof_interpretation import (
    PrefoldInterpretationDecl,
    PrefixScopeInterpretationDecl,
)
from quivers.qiec._packed_boolean_interpretation import (
    PackedBooleanInterpretationBinding,
)
from quivers.qiec.structural_laws import (
    StructuralLaw,
    StructuralLaws,
    StructuralOperation,
)
from quivers.qiec.rules import (
    AxiomOccurrence,
    AxiomSlot,
    ComputedRuleWeight,
    ContextStructure,
    Derivation,
    Equation,
    Hole,
    OpenDerivation,
    FamilyComponent,
    InterpretationDecl,
    Item,
    Judgment,
    JudgmentDecl,
    Premise,
    PresentationAnalysis,
    Rule,
    RulePresentation,
    RuleScope,
    SideCondition,
)
from quivers.qiec.chain_messages import (
    FiniteMessages,
    GaussianMessages,
    GaussianSpread,
)
from quivers.qiec.families import DistributionFamily, FamilyParameter
from quivers.qiec.family_shapes import FamilyShapeSignature
from quivers.qiec.bijectors import BijectorContract
from quivers.qiec.declared_families import (
    DeclaredBijector,
    DeclaredFamily,
    DeclaredMember,
)
from quivers.qiec.effects import (
    ArgumentDef,
    ComputationType,
    EffectDef,
    EffectRequest,
    EffectRow,
    HandlerClauseDef,
    HandlerReturnClauseDef,
    HandlerDef,
    OperationDef,
    ResumptionGrade,
    ResumptionInterval,
    RowEntry,
    RowSubstitution,
    RowUnification,
    RowVariable,
)
from quivers.qiec.evidence import BranchGiven, Reflexivity
from quivers.qiec._deduction_guards import _TermGuard
from quivers.qiec._reindexed_deduction_proofs import ReindexedDeductionProofs
from quivers.qiec.foreign import (
    DeductionLinearGoal,
    DeductionBooleanChart,
    DeductionQuotient,
    DeductionWitness,
    TextRelationQuery,
    TapeSymbols,
    StringGraphQuery,
    StringGraphBeliefQuery,
    DeductionBooleanOutcomes,
    DeductionOutcomeGrouping,
    DeductionOutcomeLaw,
    DeductionOutcomes,
    DeductionProofs,
    _NodeBoundedDeductionProofs,
    Enumeration,
    KernelSemiring,
    SemiringProduct,
    SemiringSum,
    Settlement,
)
from quivers.qiec.index_maps import IndexMap, IndexMapClause
from quivers.qiec.identifiers import (
    AttachmentId,
    ConstructorId,
    DynamicAddressFrame,
    EffectId,
    EffectInstanceId,
    EqualityId,
    FamilyId,
    ComputationId,
    HandlerId,
    OperationId,
    QIEC_ABI,
    PrimitiveId,
    DistributionId,
    RowVariableId,
    SiteId,
    SiteProvenance,
    SourceOrigin,
    StableId,
    StaticScopeId,
    StaticVariableId,
    TypeId,
)
from quivers.qiec.kinds import (
    ArrowKind,
    ContextSort,
    EffectBinder,
    EffectKind,
    IndexBinder,
    NatSort,
    RowKind,
    ShapeSort,
    TextSort,
    TypeBinder,
    TypeKind,
    UserIndexSort,
)
from quivers.qiec.module import (
    NamedComputation,
    NamedEffectInstance,
    QiecModule,
    _WeakenedComputation,
)
from quivers.qiec.programs import ProgramEntry, ProgramParameter, ProgramSite
from quivers.qiec.substitution import StaticSubstitution
from quivers.qiec.terms import (
    CallAddress,
    HandlerClauseAddress,
    HandlerReturnAddress,
    InstanceAddress,
    WithTraceAddresses,
    NewInstance,
    Mask,
    Resume,
    AttachmentRef,
    Bind,
    ApplyPure,
    Call,
    Case,
    CaseBranch,
    CaseMotive,
    ConstructorValue,
    DistributionValue,
    BijectorValue,
    EvidenceValue,
    Handle,
    If,
    LiteralValue,
    Local,
    LogDensity,
    LogMass,
    ConditionalValue,
    Perform,
    PrimitiveApplication,
    Projection,
    ParameterName,
    Return,
    SiteValue,
    TensorValue,
    TransportValue,
    TupleValue,
    PlateAxis,
    PlateShape,
    Gather,
    WeightSum,
    SegmentSum,
    KernelMatrix,
    DirectedTreeLogPartition,
    DppLogProb,
    AffineMap,
    TableMap,
    Reduction,
    Rowwise,
    KernelOption,
    TensorKernel,
    Comprehension,
    LetBinding,
    LetValue,
    Var,
)
from quivers.qiec.types import (
    AxisExtent,
    AbstractAxisExtent,
    EffectRef,
    EffectVariable,
    EqualityType,
    FunctionType,
    IndexConstructor,
    IndexInstantiation,
    IndexProduct,
    IndexSum,
    IndexLiteral,
    IndexVariable,
    ShapeIndex,
    TypeApplication,
    TypeConstructorRef,
    TypeVariable,
)
from quivers.stochastic.planning import (
    Alternative,
    MeasureCertificate,
    MeasureComponent,
    PlanRecord,
    RuleJoin,
)

from quivers.qiec.kinds import DataRowKind
from quivers.qiec.rows import RowCombination, RowContainment, RowOptional
from quivers.qiec.holes import HoleError, refuse_holes
from quivers.qiec.terms import (
    Apply,
    Traverse,
    Loop,
    IndexFold,
    IndexScan,
    FieldProjection,
    HoleValue,
    Lambda,
    LetRec,
    RecordConcat,
    RecordDefaults,
    RecordFieldValue,
    RecordRestriction,
    RecordValue,
    RecursiveBinding,
    VariantBranch,
    VariantCase,
    VariantEmbed,
    VariantInjection,
    VariantRest,
    VariantSplit,
)
from quivers.qiec.types import RecordType, RowField, TypeRow, VariantType
from quivers.qiec.structures import (
    StructureDecl,
    StructureId,
    TermBinder,
    TermBool,
    TermEntry,
    TermField,
    TermInt,
    TermMapping,
    TermName,
    TermNode,
    TermNonFinite,
    TermNone,
    TermReal,
    TermRef,
    TermSelf,
    TermSequence,
    TermText,
)


QIEC_WIRE_FORMAT = "qiec-json/v3"
"""The format tag every encoded document carries, checked on decoding."""


class SerializationError(ValueError):
    """A value is not in the stable QIEC wire language."""


def _class_tag(class_: type[object]) -> str:
    """The wire tag naming one allowlisted class.

    Parameters
    ----------
    class_ : type
        The class to name.

    Returns
    -------
    str
        ``<module>.<qualname>`` with the package prefix trimmed, which is
        what a payload carries in its ``$type`` field.
    """
    module = class_.__module__.removeprefix("quivers.qiec.")
    return f"{module}.{class_.__qualname__}"


_ID_CLASSES = (
    TypeId,
    ComputationId,
    FamilyId,
    ConstructorId,
    EffectId,
    OperationId,
    EffectInstanceId,
    HandlerId,
    AttachmentId,
    SiteId,
    EqualityId,
    StaticScopeId,
    StaticVariableId,
    RowVariableId,
    PrimitiveId,
    DistributionId,
    PresentationId,
    InterpretationId,
    OccurrenceId,
    ParameterId,
    StructureId,
)

_ENUM_CLASSES = (
    ResumptionGrade,
    CoverageStatus,
    Reachability,
    FailurePolicy,
    Phase,
    ContractField,
    RefusalCode,
    WorkField,
)

_NODE_CLASSES = (
    DistributionFamily,
    FamilyParameter,
    FiniteMessages,
    GaussianMessages,
    GaussianSpread,
    FamilyShapeSignature,
    BijectorContract,
    DeclaredMember,
    DeclaredFamily,
    DeclaredBijector,
    FixedContextualEditRequest,
    FixedGlobalContextualEditRequest,
    ComposedRelationSpec,
    UnaryRelationTransformSpec,
    BinaryRelationTransformSpec,
    FixedComposedArcFeatureMomentRequest,
    FixedCyclicRelationFeatureMomentRequest,
    FixedRelationFeatureMomentRequest,
    FixedRelationFeatureObservation,
    RelationCascadeSpec,
    RelationCascadeStep,
    FixedTransformedRelationRequest,
    FixedComposedRelationRequest,
    FixedBackoffRelationRequest,
    FixedRankedOTRelationRequest,
    FixedMinimizedRelationRequest,
    FixedRelationArcCountsRequest,
    FixedRelationCostRequest,
    FixedRelationMarginalMapRequest,
    FixedRelationPathSampleRequest,
    FixedCyclicLogProbPathCertificateRequest,
    FixedLogProbPathCertificateRequest,
    FixedMarkovPathCertificateRequest,
    CenteredStringLogProbRequest,
    CenteredStringLogProbCertificateRequest,
    CenteredCyclicStringLogProbCertificateRequest,
    FixedRelationPathRankRequest,
    FixedCappedCyclicRelationPathSampleRequest,
    FixedCyclicRelationPathSampleRequest,
    FixedRelationRequest,
    RationalRelationSpec,
    RelationTapeWord,
    ConditionedRelation,
    RelationWeightComplement,
    StringFactorGraphSpec,
    JointAlignmentMapConfig,
    JointAlignmentMapDecomposition,
    JointAlignmentMapFeatureBudgetConfig,
    JointAlignmentMapGapConfig,
    PrunedStringGraphRequest,
    CertifiedPrunedStringGraphRequest,
    PrunedStringBPConfig,
    RegularStringEPConfig,
    RegularStringEPPolicy,
    TreeStringGraphRequest,
    RegularStringEPRequest,
    FiniteStringEPRequest,
    HigherOrderFiniteStringEPRequest,
    JointAlignmentMapRequest,
    PairedAlignmentMapRequest,
    # source identity and kinds
    SourceOrigin,
    DynamicAddressFrame,
    SiteProvenance,
    TypeKind,
    EffectKind,
    RowKind,
    ArrowKind,
    NatSort,
    TextSort,
    ShapeSort,
    ContextSort,
    UserIndexSort,
    TypeBinder,
    IndexBinder,
    EffectBinder,
    # static terms
    IndexVariable,
    IndexLiteral,
    AxisExtent,
    AbstractAxisExtent,
    IndexConstructor,
    IndexInstantiation,
    IndexSum,
    IndexProduct,
    ShapeIndex,
    TypeVariable,
    TypeConstructorRef,
    TypeApplication,
    FunctionType,
    EqualityType,
    EffectVariable,
    EffectRef,
    # declarations, rows, and signatures
    FieldDef,
    FamilyDecl,
    ConstructorDecl,
    RowVariable,
    RowEntry,
    EffectRow,
    RowSubstitution,
    RowUnification,
    ComputationType,
    ArgumentDef,
    OperationDef,
    EffectDef,
    ResumptionInterval,
    HandlerClauseDef,
    HandlerReturnClauseDef,
    HandlerDef,
    KernelSemiring,
    SemiringSum,
    SemiringProduct,
    Enumeration,
    Settlement,
    DeductionLinearGoal,
    DeductionOutcomes,
    DeductionProofs,
    ReindexedDeductionProofs,
    _NodeBoundedDeductionProofs,
    IndexMap,
    IndexMapClause,
    DeductionBooleanChart,
    DeductionQuotient,
    DeductionWitness,
    TextRelationQuery,
    TapeSymbols,
    StringGraphQuery,
    StringGraphBeliefQuery,
    DeductionBooleanOutcomes,
    _TermGuard,
    DeductionOutcomeGrouping,
    DeductionOutcomeLaw,
    EffectRequest,
    NamedEffectInstance,
    NamedComputation,
    _WeakenedComputation,
    QiecModule,
    EffectEquation,
    EffectLawObligation,
    EffectLawBundle,
    EffectLawEvidence,
    EffectClaimRecord,
    EffectDerivativeRequest,
    EffectHelperStageRecord,
    EffectNativeObservationEvidence,
    EffectScoredBernoulliTensorEvidence,
    EffectRowParallelTensorEvidence,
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
    FiniteHandlerInterchange,
    RationalDerivativeDeclaration,
    ProgramEntry,
    ProgramParameter,
    ProgramSite,
    StaticSubstitution,
    # structure declarations
    TermText,
    TermInt,
    TermReal,
    TermNonFinite,
    TermBool,
    TermNone,
    TermBinder,
    TermName,
    TermRef,
    TermSelf,
    TermSequence,
    TermEntry,
    TermMapping,
    TermField,
    TermNode,
    StructureDecl,
    # equality and coverage results
    Reflexivity,
    BranchGiven,
    BranchPattern,
    BranchRefinement,
    CoverageResult,
    # stable value/computation graph
    Local,
    Var,
    LiteralValue,
    ConstructorValue,
    EvidenceValue,
    AttachmentRef,
    TransportValue,
    PrimitiveApplication,
    TupleValue,
    TensorValue,
    Projection,
    PlateAxis,
    PlateShape,
    DistributionValue,
    BijectorValue,
    Gather,
    WeightSum,
    SegmentSum,
    KernelMatrix,
    AffineMap,
    TableMap,
    Reduction,
    Rowwise,
    KernelOption,
    TensorKernel,
    Comprehension,
    LetBinding,
    LetValue,
    LogDensity,
    SiteValue,
    ParameterName,
    LogMass,
    ConditionalValue,
    Return,
    Bind,
    Perform,
    Handle,
    CaseMotive,
    CaseBranch,
    Case,
    If,
    ApplyPure,
    Call,
    CallAddress,
    HandlerClauseAddress,
    HandlerReturnAddress,
    InstanceAddress,
    WithTraceAddresses,
    Resume,
    NewInstance,
    Mask,
    # rows, records, variants, and functions
    DataRowKind,
    RowField,
    TypeRow,
    RecordType,
    VariantType,
    RowContainment,
    RowCombination,
    RowOptional,
    RecordFieldValue,
    RecordValue,
    FieldProjection,
    RecordRestriction,
    RecordConcat,
    RecordDefaults,
    VariantInjection,
    VariantEmbed,
    Lambda,
    HoleValue,
    Apply,
    VariantBranch,
    VariantRest,
    VariantCase,
    VariantSplit,
    RecursiveBinding,
    LetRec,
    Traverse,
    Loop,
    IndexFold,
    IndexScan,
    # contract records
    Rational,
    Citation,
    Law,
    ClaimSubject,
    Proved,
    Decided,
    Tested,
    Assumed,
    LawClaim,
    Requirement,
    Condition,
    TieRule,
    Unbiased,
    BiasBound,
    BiasUnknown,
    SiteEstimator,
    DerivativeSemantics,
    DerivativeEntry,
    DerivativeReport,
    AbsoluteError,
    AbsoluteLogError,
    RelativeError,
    TotalVariation,
    KLDivergence,
    ObjectiveGap,
    Enclosure,
    DualityGap,
    Argument,
    ComposedTerm,
    Composition,
    Exact,
    Certified,
    Probabilistic,
    Heuristic,
    Numerics,
    Target,
    Control,
    ResourceBudget,
    AccuracyContract,
    Acyclic,
    LinearCyclic,
    MonotonePolynomial,
    Bounded,
    Unrolled,
    NoRetention,
    ParentCounts,
    JudgmentPattern,
    RequestedEvidence,
    PackedForest,
    Support,
    Weight,
    WeightedProofRows,
    Best,
    KBest,
    Outcome,
    Statistic,
    Marginal,
    Sample,
    Fold,
    NonlinearFold,
    NormalizedWeightRows,
    Forest,
    ProjectedWeightRows,
    QuerySpec,
    ComputationModel,
    ComplexityParameter,
    ProvedOptimal,
    Conditional,
    BestKnown,
    Unresolved,
    Deficient,
    ComplexityBound,
    PhaseInapplicable,
    ComplexityClaim,
    WorkReport,
    Attainment,
    ArgumentBound,
    OperationBound,
    Completed,
    BudgetExhausted,
    ControlReached,
    AccuracyReport,
    Refusal,
    # rule presentations
    ComputedRuleWeight,
    JudgmentDecl,
    Judgment,
    Premise,
    SideCondition,
    RuleScope,
    Rule,
    AxiomSlot,
    RulePresentation,
    Item,
    AxiomOccurrence,
    Hole,
    Derivation,
    OpenDerivation,
    Equation,
    ContextStructure,
    StructuralOperation,
    StructuralLaw,
    StructuralLaws,
    FamilyComponent,
    PresentationAnalysis,
    InterpretationDecl,
    PrefixScopeInterpretationDecl,
    PrefoldInterpretationDecl,
    ScopedInterpretationBinding,
    ClosedInterpretationBinding,
    PackedBooleanInterpretationBinding,
    Alternative,
    MeasureCertificate,
    MeasureComponent,
    PlanRecord,
    RuleJoin,
    BooleanProofWeightRows,
    GroupingRecord,
    DppLogProb,
    DirectedTreeLogPartition,
)

_IDS = {_class_tag(class_): class_ for class_ in _ID_CLASSES}
_ENUMS = {_class_tag(class_): class_ for class_ in _ENUM_CLASSES}
_NODES: dict[str, type[dx.Model]] = {
    _class_tag(class_): class_ for class_ in _NODE_CLASSES
}


_OMIT_EMPTY_FIELDS: dict[type[dx.Model], frozenset[str]] = {
    UserIndexSort: frozenset(
        {
            "nat_fields",
            "text_fields",
            "binding_fields",
            "variable_constructors",
            "reference_fields",
        }
    ),
    RationalRelationSpec: frozenset({"constants"}),
    QiecModule: frozenset({"declared_families", "declared_bijectors"}),
    RulePresentation: frozenset({"laws"}),
    Rule: frozenset({"scopes"}),
}
"""Default-empty additions that do not change older records' wire identities."""


def _encode(value: object) -> JsonValue:
    """Encode one stable QIEC value.

    Parameters
    ----------
    value : object
        The value to encode. Only allowlisted identifiers, enums, and
        records may cross the boundary, along with the JSON scalars and
        the tuples that hold them.

    Returns
    -------
    JsonValue
        The encoded value.

    Raises
    ------
    SerializationError
        If the value is of a class not on the allowlist, or is a
        non-finite float. Refusing an unknown class is the point of the
        boundary: a Python callable or a mutable resource must not be
        able to ride across it.
    """
    if isinstance(value, StableId):
        tag = _class_tag(type(value))
        if tag not in _IDS:
            raise SerializationError(f"unregistered QIEC identifier class {tag!r}")
        return {"$id": tag, "value": value.to_data()}
    if isinstance(value, Enum):
        tag = _class_tag(type(value))
        if tag not in _ENUMS:
            raise SerializationError(f"unregistered QIEC enum class {tag!r}")
        return {"$enum": tag, "value": cast(str, value.value)}
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise SerializationError("non-finite floats have no canonical JSON form")
        return value
    if isinstance(value, bytes):
        return {"$bytes": value.hex()}
    if isinstance(value, tuple):
        return {"$tuple": [_encode(item) for item in value]}
    if callable(value):
        raise SerializationError("host callables cannot enter stable QIEC")
    if isinstance(value, HoleValue):
        raise SerializationError(
            f"typed hole ?{value.name} cannot enter stable QIEC; fill it first"
        )
    if isinstance(value, dx.Model):
        # Every record is a didactic model; the allowlist of tags, not the
        # class hierarchy, decides which may cross.
        tag = _class_tag(type(value))
        if tag not in _NODES:
            raise SerializationError(
                f"runtime or unregistered model cannot enter stable QIEC: {tag!r}"
            )
        omitted = _OMIT_EMPTY_FIELDS.get(type(value), ())
        return {
            "$type": tag,
            "fields": [
                {
                    "name": name,
                    "value": _encode(
                        tuple(value.targets.items())
                        if isinstance(value, DistributionFamily) and name == "targets"
                        else getattr(value, name)
                    ),
                }
                for name in type(value).__field_specs__
                if name not in omitted or getattr(value, name)
            ],
        }
    raise SerializationError(
        f"runtime or unregistered value of type {type(value).__module__}.{type(value).__qualname__} "
        "cannot enter stable QIEC"
    )


def _exact_keys(value: dict[str, JsonValue], expected: set[str], subject: str) -> None:
    """Require an object to carry exactly the expected keys.

    Parameters
    ----------
    value : dict[str, JsonValue]
        The decoded object.
    expected : set[str]
        The keys it must have, no more and no fewer.
    subject : str
        What is being checked, named in the diagnostic.

    Raises
    ------
    SerializationError
        If a key is missing or extra. Extra keys are rejected rather than
        ignored, because a payload from a later version carrying a field
        this one does not understand would otherwise decode into a record
        missing information the sender considered essential.
    """
    if set(value) != expected:
        raise SerializationError(
            f"malformed {subject}: expected keys {sorted(expected)!r}, "
            f"got {sorted(value)!r}"
        )


def _decode(value: JsonValue) -> object:
    """Decode one value from the wire form.

    Parameters
    ----------
    value : JsonValue
        The decoded JSON to interpret.

    Returns
    -------
    object
        The reconstructed value.

    Raises
    ------
    SerializationError
        If a tag is unknown, a record's keys do not match its fields, a
        field's contents do not inhabit its declared type, an identifier
        is malformed, or a float is non-finite.
    """
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise SerializationError("non-finite floats have no canonical JSON form")
        return value
    if isinstance(value, list):
        raise SerializationError("bare JSON arrays are not QIEC tuples")
    if not isinstance(value, dict):  # pragma: no cover - closed JsonValue union
        raise SerializationError("invalid QIEC JSON value")

    if "$bytes" in value:
        _exact_keys(value, {"$bytes"}, "bytes value")
        encoded = value["$bytes"]
        if not isinstance(encoded, str):
            raise SerializationError("encoded bytes must be a hexadecimal string")
        try:
            return bytes.fromhex(encoded)
        except ValueError as error:
            raise SerializationError("encoded bytes are not hexadecimal") from error

    if "$tuple" in value:
        _exact_keys(value, {"$tuple"}, "tuple")
        items = value["$tuple"]
        if not isinstance(items, list):
            raise SerializationError("$tuple must contain an array")
        return tuple(_decode(item) for item in items)

    if "$id" in value:
        _exact_keys(value, {"$id", "value"}, "identifier")
        tag = value["$id"]
        encoded = value["value"]
        if not isinstance(tag, str) or tag not in _IDS:
            raise SerializationError(f"unknown QIEC identifier tag {tag!r}")
        if not isinstance(encoded, str):
            raise SerializationError("identifier value must be a string")
        try:
            return _IDS[tag].parse(encoded)
        except ValueError as error:
            raise SerializationError(str(error)) from error

    if "$enum" in value:
        _exact_keys(value, {"$enum", "value"}, "enum")
        tag = value["$enum"]
        encoded = value["value"]
        if not isinstance(tag, str) or tag not in _ENUMS:
            raise SerializationError(f"unknown QIEC enum tag {tag!r}")
        try:
            return _ENUMS[tag](encoded)
        except (TypeError, ValueError) as error:
            raise SerializationError(
                f"invalid value {encoded!r} for QIEC enum {tag!r}"
            ) from error

    if "$type" in value:
        _exact_keys(value, {"$type", "fields"}, "kernel node")
        tag = value["$type"]
        encoded_fields = value["fields"]
        if not isinstance(tag, str) or tag not in _NODES:
            raise SerializationError(f"unknown QIEC node tag {tag!r}")
        if not isinstance(encoded_fields, list):
            raise SerializationError("kernel node fields must be an array")
        class_ = _NODES[tag]
        if class_ is HoleValue:
            raise SerializationError("a typed hole cannot enter stable QIEC")
        class_fields = class_.__field_specs__
        expected_names = list(class_fields)
        actual_names: list[str] = []
        arguments: dict[str, object] = {}
        for encoded_field in encoded_fields:
            if not isinstance(encoded_field, dict):
                raise SerializationError("kernel field entry must be an object")
            _exact_keys(encoded_field, {"name", "value"}, "kernel field")
            name = encoded_field["name"]
            if not isinstance(name, str):
                raise SerializationError("kernel field name must be a string")
            if name in arguments:
                raise SerializationError(f"duplicate kernel field {name!r}")
            actual_names.append(name)
            arguments[name] = _decode(encoded_field["value"])
        omitted = _OMIT_EMPTY_FIELDS.get(class_, ())
        expected_names = [
            name for name in expected_names if name not in omitted or name in arguments
        ]
        if actual_names != expected_names:
            raise SerializationError(
                f"fields for {tag!r} must be {expected_names!r}, got {actual_names!r}"
            )
        if class_ is DistributionFamily:
            targets = arguments.get("targets")
            if not isinstance(targets, tuple) or any(
                not isinstance(pair, tuple)
                or len(pair) != 2
                or not all(isinstance(item, str) for item in pair)
                for pair in targets
            ):
                raise SerializationError("distribution targets must be string pairs")
            arguments["targets"] = dict(targets)
        tag_field = class_fields.get("tag")
        if tag_field is not None and not tag_field.is_required:
            actual_tag = arguments["tag"]
            expected_tag = tag_field.make_default()
            if actual_tag != expected_tag:
                raise SerializationError(
                    f"invalid literal tag for {tag!r}: expected "
                    f"{expected_tag!r}, got {actual_tag!r}"
                )
        annotations = field_types(class_)
        for name, argument in arguments.items():
            try:
                validate_shape(argument, annotations[name], path=f"{tag}.{name}")
            except TypeError as error:
                raise SerializationError(str(error)) from error
        try:
            factory = cast(Callable[..., object], class_)
            return factory(**arguments)
        except Exception as error:
            raise SerializationError(f"invalid {tag!r} node: {error}") from error

    raise SerializationError("unknown object in QIEC wire data")


def to_data(value: object) -> dict[str, JsonValue]:
    """Encode a stable QIEC graph in its versioned wire envelope.

    Parameters
    ----------
    value : object
        The graph to encode.

    Returns
    -------
    dict[str, JsonValue]
        The envelope, carrying the wire format and the ABI alongside the
        graph. Both are recorded because neither can be guessed from the
        payload, and a reader that guessed wrong would misread it.

    Raises
    ------
    SerializationError
        If the graph contains a value that may not cross the boundary, or a
        typed hole: a module with holes has no stable form, and the message
        lists every hole.
    """
    try:
        refuse_holes(value, action="serialization to stable QIEC")
    except HoleError as error:
        raise SerializationError(str(error)) from error
    return {
        "$schema": QIEC_WIRE_FORMAT,
        "abi": QIEC_ABI,
        "root": _encode(value),
    }


def from_data(data: object) -> object:
    """Decode a QIEC graph, rejecting other ABIs and unknown node tags.

    Parameters
    ----------
    data : object
        The decoded envelope.

    Returns
    -------
    object
        The reconstructed graph.

    Raises
    ------
    SerializationError
        If the envelope is malformed, declares another wire format or
        ABI, or holds a graph that fails to decode. An ABI mismatch is
        refused rather than attempted, since a payload from another
        version may use the same tags for different shapes.
    """
    if not isinstance(data, dict) or any(not isinstance(key, str) for key in data):
        raise SerializationError("QIEC wire envelope must be an object")
    typed = cast(dict[str, JsonValue], data)
    _exact_keys(typed, {"$schema", "abi", "root"}, "QIEC wire envelope")
    if typed["$schema"] != QIEC_WIRE_FORMAT:
        raise SerializationError(f"unsupported QIEC wire format {typed['$schema']!r}")
    if typed["abi"] != QIEC_ABI:
        raise SerializationError(
            f"QIEC ABI mismatch: expected {QIEC_ABI!r}, got {typed['abi']!r}"
        )
    return _decode(typed["root"])


def dumps(value: object) -> str:
    """Serialize a QIEC graph as deterministic UTF-8-compatible JSON text.

    Parameters
    ----------
    value : object
        The graph to serialize.

    Returns
    -------
    str
        Compact, key-sorted JSON. Determinism matters because identities
        downstream are content addressed: the same graph must produce the
        same bytes on every run and every platform.

    Raises
    ------
    SerializationError
        If the graph contains a value that may not cross the boundary.
    """
    return json.dumps(
        to_data(value),
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def exported(value: object) -> str:
    """Serialize a QIEC graph that leaves the process, confirming it survives.

    A graph written to a store or a file is read back by another process,
    and identities there are content addressed: a graph that changed under
    serialization would hash differently on the other side. So the text is
    read back here and compared with the graph before it is handed out.

    Parameters
    ----------
    value : object
        The graph to serialize.

    Returns
    -------
    str
        Its canonical text, as `dumps` writes it.

    Raises
    ------
    SerializationError
        If the graph may not cross the boundary, or reading its text back
        does not return an equal graph.
    """
    text = dumps(value)
    if loads(text) != value:
        raise SerializationError("QIEC graph changed during canonical serialization")
    return text


def fingerprint(value: object) -> str:
    """The SHA-256 digest of a value's canonical serialization.

    Parameters
    ----------
    value : object
        A value `dumps` accepts.

    Returns
    -------
    str
        The 64-digit hex digest of ``dumps(value)``, made by
        `quivers.qiec.digests.digest_text` so a recorded module name reaches
        it.

    Raises
    ------
    SerializationError
        If the value may not cross the boundary.
    """
    return digest_text(dumps(value))


def loads(text: str | bytes | bytearray) -> object:
    """Deserialize one canonical QIEC JSON document.

    Parameters
    ----------
    text : str or bytes or bytearray
        The document to read.

    Returns
    -------
    object
        The reconstructed graph.

    Raises
    ------
    SerializationError
        If the text is not valid JSON, repeats an object key at any
        depth, or fails any of the decoding checks.
    """
    try:
        data = json.loads(text, object_pairs_hook=_unique_object)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise SerializationError(f"invalid QIEC JSON: {error}") from error
    return from_data(data)


def _unique_object(pairs: list[tuple[str, JsonValue]]) -> dict[str, JsonValue]:
    """Build a JSON object while rejecting duplicate keys at every depth.

    Parameters
    ----------
    pairs : list[tuple[str, JsonValue]]
        The key and value pairs as the parser found them, in order.

    Returns
    -------
    dict[str, JsonValue]
        The object.

    Raises
    ------
    SerializationError
        If a key repeats. The JSON parser would otherwise keep the last
        occurrence silently, so a payload could carry two values for one
        field and decode to whichever came second.
    """

    result: dict[str, JsonValue] = {}
    for key, value in pairs:
        if key in result:
            raise SerializationError(f"duplicate JSON object key {key!r}")
        result[key] = value
    return result


__all__ = [
    "JsonValue",
    "QIEC_WIRE_FORMAT",
    "SerializationError",
    "dumps",
    "fingerprint",
    "from_data",
    "loads",
    "to_data",
]
