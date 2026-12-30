"""Exact QVR to QIEC lowering.

Quivers owns this adapter. Didactic orders and negotiates its stages and checks
the first-order indexed-family projection. Name resolution, stable identity,
effect elaboration, runtime checking, and the QIEC ABI remain source-language
responsibilities.
"""

from __future__ import annotations

from collections.abc import Callable, Container, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cached_property
from pathlib import Path
from typing import NoReturn, cast

import didactic.api as dx
from didactic.extensions import LoweringRoute, lower_checked
from didactic.gadt import (
    GADT,
    Family as DidacticFamily,
    GADTDeclarationError,
    Operation as DidacticOperation,
    SortExpr as DidacticSortExpr,
    Term as DidacticTerm,
    Var as DidacticVar,
)
from panproto import GatError

from quivers._family_schemas import (
    PARAMETER_ALIASES,
    family_parameterizations,
    _select_parameterization,
)
from quivers._values import (
    OPAQUE_BY_IDENTITY,
    OPAQUE_BY_VALUE,
    HeldValue,
    ValueModel,
)
from quivers.qiec._deduction_witness import CERTIFICATE
from quivers.qiec._models import QiecModel
from quivers.dsl import ast_nodes as surface
from quivers.dsl._fold_cases import fold_case
from quivers.dsl.emit import _emit_object_expr
from quivers.dsl.static_arguments import StaticIndexError, static_as_index
from quivers.dsl._import_scope import ImportScope, ScopedNames, in_own_module
from quivers.dsl.ast_nodes.module import ImportedCode
from quivers.dsl._declared_laws import (
    declare_laws,
    sampler_names,
    with_declared_members,
)
from quivers.qiec.declared_families import DeclaredBijector, DeclaredFamily
from quivers.dsl._bijections import (
    BijectionError,
    BijectorLink,
    ChainLowering,
    lower_bijection_chain,
)
from quivers.dsl._effect_law_declarations import (
    AssumedEffectInterchange,
    AssumedEffectLaw,
    assumed_effect_laws,
    _authored_bernoulli_completions,
    _authored_checkpoint_derivatives,
    _authored_derivative_rules,
    _authored_effect_law_obligations,
    _check_effect_interchanges,
    _check_effect_laws,
    _authored_implicit_derivatives,
)
from quivers.dsl._symbol_families import (
    declare_index_sort_family,
    expected_symbol,
    index_sort_named,
    infinite_index_sort,
    symbol_family,
    unknown_symbol,
)
from quivers.dsl._site_estimator_declarations import _authored_site_estimators
from quivers.dsl.compiler._deduction_presentation import (
    deduction_guard_names,
    deduction_view_names,
)
from quivers.qiec._deduction_guards import (
    GuardCarriers,
    _check_guard_body,
    check_total_callees,
    inline_guard_calls,
    reached_callees,
    reached_declarations,
)
from quivers.qiec.rules import RuleError
from quivers.qiec.canonical import (
    BUILTIN_TYPE_CONSTRUCTORS,
    LOG_WEIGHT,
    SITE_CONSTRUCTOR,
    sampleable_type,
    sampled_element,
    tensor_shape,
    tensor_type,
)
from quivers.qiec.builtins import BUILTIN_EFFECTS
from quivers.qiec.bijectors import find_bijector
from quivers.qiec.families import FAMILIES, DistributionFamily, FamilyParameter
from quivers.dsl.static_parameters import refused_argument, refused_arguments
from quivers.family_catalog import FamilyCatalog
from quivers.qiec._closed_interpretation_binding import ClosedInterpretationBinding
from quivers.qiec._packed_boolean_interpretation import (
    PackedBooleanInterpretationBinding,
    check_packed_boolean_bindings,
)
from quivers.qiec._proof_interpretation import bind_operands
from quivers.qiec.axes import (
    FiniteAxisError,
    axis_dimension,
    dimension_size,
    permuted_axes_note,
    registration_order,
)
from quivers.qiec.checking import _plated_sample_type
from quivers.qiec.programs import ProgramEntry
from quivers.qiec.effects import EMPTY_ROW
from quivers.qiec.scoped_elaboration import (
    ScopedHandlerElaboration,
    ScopedOperation,
    _elaborate_static_scope,
    _validate_static_scope_signature,
)
from quivers.qiec.types import (
    AbstractAxisExtent,
    IndexProduct,
    is_type,
    multiply_indices,
    sum_type,
)
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec.abstract_families import concrete_use
from quivers.qiec.phrases import (
    Mention,
    Phrase,
    joined,
    mention_name,
    mention_row,
    mention_size,
    mention_static,
    mention_type,
    phrase,
)
from quivers.qiec.digests import NameRecord
from quivers.qiec.module_names import renamed
import quivers.dsl.meta.phase as meta_phase
from quivers.dsl.meta.provenance import GeneratedDeclaration, canonical_syntax
from quivers.dsl.ast_nodes.notation import NameSpelling
from quivers.dsl.notation.elaborate import expand_notation, name_spellings
from quivers.transpile._pure_calls import (
    replace_locals as _replace_locals,
)
from quivers.dsl._list_resumptions import list_resume
from quivers.dsl.let_expr_traversal import (
    let_expr_children,
    scoped_names,
    substitute_let_expr,
)
from quivers.dsl.pure_builtins import (
    BUILTIN_REGISTRY,
    HOST_ONLY_BUILTINS,
    LAYER_NORM_EPS,
    KERNEL_BUILTINS,
    OPTION_BUILTINS,
    NEGATIONS,
    NUMERIC_PROMOTIONS,
    promoted_overload,
    RMS_NORM_EPS,
    SHAPE_BUILTINS,
    _BINARY_PRIMITIVES,
    _BUILTIN_PRIMITIVES,
    _COLLECTION_BUILTINS,
    _REDUCTIONS,
    _ROWWISE,
)
from quivers.dsl.deduction_elaboration import _DeductionElaboration
from quivers.dsl._deduction_interpretations import (
    check_prefold_interpretations,
    declare_interpretations,
)
from quivers.dsl._scoped_interpretations import declare_scoped_types
from quivers.dsl._relation_scores import declare_relation_scores, lower_relation_scores
from quivers.dsl._string_graph_members import (
    declare_string_graph_queries,
    declare_string_graph_words,
    refuse_ambiguous_word_text,
)
from quivers.dsl._text_relation_scores import (
    check_relation_contracts,
    declare_text_relation_queries,
    declare_text_relation_words,
    refuse_ambiguous_tape_text,
)
from quivers.dsl._packed_boolean_outcomes import (
    check_packed_boolean_bodies,
    declare_packed_boolean_computations,
)
from quivers.dsl._deduction_outcomes import (
    check_outcome_key_bodies,
    declare_outcome_key_computations,
)
from quivers.dsl.structural_elaboration import (
    _StructuralElaboration,
    _declare_term_operations,
)
from quivers.structural.families import SignatureFamilies, VariableKey
from quivers.dsl.patterns.elaboration import _PatternElaboration
from quivers.dsl.patterns.unification import _StaticInference, unsolved
from quivers.dsl._axis_matching import note_written_object
from quivers.dsl._axis_elaboration import (
    OBSERVED_KERNELS,
    _AxisElaboration,
    observe_kernel_call,
    observe_selection,
)
from quivers.dsl._row_elaboration import _RowElaboration
from quivers.dsl._hole_elaboration import _HoleElaboration, qualify_holes
from quivers.dsl.ast_nodes.holes import LetExprHole, QiecTypeHole
from quivers.dsl.modules.sites import SiteTies
from quivers.dsl.ast_nodes.rows import QiecRecordDecl, QiecRowKind, QiecRowPredicate
from quivers.qiec.kernel_application import (
    check_kernel_arity,
    checked_options,
    kernel_result_type,
    normalize_options,
)
from quivers.qiec.kernels import TENSOR_KERNELS
from quivers.dsl.kernel_options import literal_option
from quivers.qiec.kernels.axis import AXIS_FORMS, joined_dimension
from quivers.qiec.kinds import DATA_ROW
from quivers.qiec.tensor_kernels import (
    KernelTypeError,
    KernelTyping,
    broadcast_batch,
    dimension_type,
)
from quivers.qiec.index_sort_types import finite_index_sort, static_element
from quivers.qiec.invariants import InternalInvariantError
from quivers.qiec.terms import (
    Apply,
    ApplyPure,
    FieldProjection,
    FromOrdinal,
    StaticElement,
    KernelOptionValue,
    Lambda,
    Ordinal,
    RecordFieldValue,
    RecordValue,
)
from quivers.qiec.module import (
    _strict_closed_subrow,
    _WeakenedComputation,
    called_computations,
    row_theory,
)
from quivers.qiec.hefty import (
    HigherOrderElaboration,
    elaborate_higher_order,
    elaborator_obstacle,
)
from quivers.qiec.tunneling import tunnel_body
from quivers.qiec.elimination import (
    EliminationError,
    annotated_type,
    eliminate,
    higher_order_computations,
    rewrite,
)
from quivers.qiec.types import (
    COMPLEX,
    SCALAR_TYPES,
    RecordType,
    RowField,
    TypeRow,
    VariantType,
    fin_extent,
)
from quivers.qiec.names import member_name
from quivers.dsl._postulates import with_rules_postulated
from quivers.dsl.deduction_composition import CompositionError, compose_deductions
import quivers.dsl.lexical.expand as lexical_expansion
from quivers.dsl.lexical.errors import LexicalError
from quivers.dsl.latent_weights import LatentWeightsError, expand_latent_weights
from quivers.dsl.structure_terms import (
    StructureEncodingError,
    StructureLayer,
    structure_layer,
)
from quivers.qiec.structures import StructureDecl
from quivers.dsl.program_elaboration import (
    GAP_CODE,
    LEARNED_KERNEL_FAMILIES,
    ObjectInfo,
    _ArrowOperation,
    _extent,
    _fixed_extent,
    _object_expr_info,
    _object_table,
    _ProgramElaboration,
    _ProgramState,
)
from quivers.qiec import (
    ComputationSignature,
    ResumptionType,
    DistributionValue,
    DirectedTreeLogPartition,
    DppLogProb,
    PlateAxis,
    PlateShape,
    LogDensity,
    LogMass,
    SiteValue,
    If,
    PrimitiveApplication,
    Projection,
    TensorValue,
    TupleValue,
    Value,
    Gather,
    Reduction,
    ReductionOperator,
    Rowwise,
    TensorKernel,
    ConditionalValue,
    Comprehension,
    Traverse,
    Loop,
    IndexFold,
    IndexScan,
    LetBinding,
    LetValue,
    primitive,
    substitute_row,
    Call,
    NewInstance,
    Resume,
    HandlerReturnClauseDef,
    ComputationId,
    BOOL,
    EFFECT,
    INT,
    NAT,
    QIEC_ABI,
    REAL,
    STRING,
    TYPE,
    UNIT,
    ArgumentDef,
    Bind,
    CheckContext,
    Computation,
    ComputationType,
    computation_type_conforms,
    ConstructorDecl,
    ConstructorId,
    ContextSort,
    EffectBinder,
    EffectDef,
    EffectId,
    EffectInstanceId,
    StableId,
    TypeId,
    EffectRef,
    EffectRequest,
    EffectRow,
    EffectVariable,
    EqualityType,
    FamilyDecl,
    FamilyId,
    FieldDef,
    FunctionType,
    Handle,
    HandlerClauseDef,
    HandlerDef,
    HandlerId,
    IndexBinder,
    IndexConstructor,
    IndexSum,
    add_indices,
    AxisExtent,
    IndexLiteral,
    IndexTerm,
    IndexSort,
    IndexVariable,
    Kind,
    KernelError,
    KernelRegistry,
    LiteralValue,
    Local,
    NamedComputation,
    NamedEffectInstance,
    IntSort,
    NatSort,
    TextSort,
    OperationDef,
    OperationId,
    Perform,
    QiecModule,
    ResumptionGrade,
    ResumptionInterval,
    Return,
    RowEntry,
    RowVariable,
    RowVariableId,
    ShapeIndex,
    ShapeSort,
    SiteProvenance,
    SourceOrigin,
    StaticArgument,
    Telescope,
    TelescopeBinder,
    TypeApplication,
    TypeConstructorRef,
    TypeBinder,
    TypeExpr,
    TypeVariable,
    UserIndexSort,
    Var,
    infer_computation,
    infer_value,
    index_sort,
    instantiate_effect,
    instantiate_operation,
    instantiate_telescope,
    product_type,
    substitute_type,
    validate_module,
)
from quivers.dsl._imported_bodies import (
    GeneratedFamily,
    ImportedBodies,
    LoweredBody,
    held_bodies,
)
from quivers.qiec.holes import holes_in
from quivers.qiec.names import (
    MEMBER_SEPARATOR,
    PRELUDE,
    source_spelling,
    split_member,
    split_module,
    value_reading,
    declaration_of,
)


QVR_SOURCE_VERSION = "qvr-source/v0.22"
"""The source protocol a `QvrQiecLowerer` route accepts.

`lower_qvr_to_qiec` checks its ``source_version`` argument against this
identifier, which names the QVR surface the elaboration reads.
"""

QIEC_STATEMENT_TYPES = (
    surface.QiecDistributionDecl,
    surface.DistributionSpec,
    surface.QiecBijectorDecl,
    surface.QiecIndexDecl,
    surface.QiecIndexMapDecl,
    surface.QiecFamilyDecl,
    surface.QiecPatternSynonymDecl,
    surface.QiecEffectDecl,
    surface.QiecEffectInstanceDecl,
    surface.QiecEffectLawDecl,
    surface.QiecBernoulliCompletionDecl,
    surface.QiecCheckpointDerivativeDecl,
    surface.QiecImplicitDerivativeDecl,
    surface.QiecRationalDerivativeDecl,
    surface.QiecSiteEstimatorsDecl,
    surface.QiecScopedOperationDecl,
    surface.QiecHandlerInterchangeDecl,
    surface.QiecHandlerDecl,
    surface.QiecComputationDecl,
    QiecRecordDecl,
    surface.QiecInterpretationDecl,
    surface.QiecRelationDecl,
    surface.RelationSpec,
    surface.QiecRelationComposeDecl,
    surface.QiecRelationTransformDecl,
    surface.QiecRelationScoreDecl,
    surface.QiecStringGraphDecl,
    surface.QiecStringGraphScoreDecl,
    *surface.META_STATEMENT_TYPES,
    *surface.NOTATION_STATEMENT_TYPES,
)
"""The declaration classes that make up the QIEC surface of a module.

`qiec_projection` keeps these statements and `non_qiec_projection`
drops them, so the tuple fixes where the two routes divide a module.
"""

#: Declarations the program elaboration reads beside the QIEC statements:
#: the programs and deductions themselves and the objects, morphisms, and
#: let aliases their steps refer to, the ``share`` statements that tie
#: their sites and parameters, and the semiring instances deductions run in. They stay in the ordinary compiler's
#: projection as well, since it builds the runtime program from them. The
#: judgments over a module's syntaxes are here so that both routes check
#: them by one function.
PROGRAM_CONTEXT_TYPES = (
    surface.ProgramDecl,
    surface.DeductionDecl,
    surface.ObjectDecl,
    surface.CompositionDecl,
    surface.MorphismDecl,
    surface.DefineDecl,
    surface.SchemaDecl,
    surface.BundleDecl,
    surface.SyntaxDecl,
    surface.JudgmentDecl,
    surface.EncoderDecl,
    surface.DecoderDecl,
    surface.LossDecl,
    surface.ShareDecl,
    *surface.SEMIRING_STATEMENT_TYPES,
)


class QvrQiecSource(ValueModel):
    """A parsed QVR projection plus the identity absent from the AST root.

    Parameters
    ----------
    syntax
        The projected module.
    module_name
        The name every stable identity derives from.
    file_path
        The path recorded on diagnostics.
    elaborate_programs
        Whether ``program`` declarations become computations. A caller
        that has found a program using a construct the elaboration does
        not yet cover lowers the rest of the module without it.
    prechecked
        A module already checked from declarations of this syntax under
        the same module name, such as a library shared by many modules and
        checked from its own file. A computation declaration whose name and
        origin, apart from the file, match one of its computations is not
        lowered again: that computation is reused, with the families its
        lowering generated. The module's independent recheck still checks
        it.
    structures
        The module's structure declarations, which the checked module
        records beside its computations.
    spellings
        How the program's root module writes the names other modules
        declare, which generated printers write them as.
    members
        Generated members asked for from outside ``syntax``: an entry a
        caller runs, and the dotted names the module's other statements
        write. A relation or string-graph member is declared and checked
        when its name is written in ``syntax`` or listed here, and not
        otherwise.
    imported
        For the flat program of a module graph, the imported modules' code:
        a builtin it names is read without the root module's declarations,
        so it is the builtin even when the root declares that name.
    derived_instances
        The instance computations a deriving clause of the module requests,
        by name, when ``syntax`` holds the declarations before they are
        generated. A syntax with a constant counts them as instances of the
        constant's type.
    phase_one
        Whether ``syntax`` is the meta phase's module, checked before any
        instance is derived. A syntax there has the operations its
        constants' types already support, and the run-time module decides
        whether a constant's equality is decidable.
    """

    syntax: surface.Module
    module_name: str
    file_path: str = "<source>"
    elaborate_programs: bool = True
    distribution_families: tuple[DistributionFamily, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    prechecked: QiecModule | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )
    structures: tuple[StructureDecl, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    spellings: tuple[NameSpelling, ...] = ()
    members: tuple[str, ...] = ()
    imported: ImportedCode | None = None
    derived_instances: frozenset[str] = dx.field(
        default=frozenset(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    phase_one: bool = False


class CheckedQvrQiec(QiecModel):
    """The checked result passed between Didactic's ordered stages.

    Parameters
    ----------
    module : QiecModule
        The kernel module the stages produced.
    closed_interpretations : tuple of ClosedInterpretationBinding
        Source companions retained through checked model schema extraction.
    packed_interpretations : tuple of PackedBooleanInterpretationBinding
        Each verified invocation of a closed interpretation's packed form.
    generated_declarations : tuple of GeneratedDeclaration
        Source declarations and their provenance from the checked meta expansion.
    local_arrow_programs : tuple of str
        Programs that require a checked runtime: their local arrow
        operations do, or a selection whose indices read the axes of a
        tensor out of their order.
    assumed_effect_laws : tuple of AssumedEffectLaw
        The effect laws their author marks ``assumed`` that the method
        cannot decide, one per law and installed handler, each recorded
        and never checked.
    assumed_effect_interchanges : tuple of AssumedEffectInterchange
        The handler interchanges their author marks ``assumed`` that the
        finite method cannot decide, each recorded and never checked.
    """

    module: QiecModule = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    closed_interpretations: tuple[ClosedInterpretationBinding, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    packed_interpretations: tuple[PackedBooleanInterpretationBinding, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    generated_declarations: tuple[GeneratedDeclaration, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    local_arrow_programs: tuple[str, ...] = ()
    assumed_effect_laws: tuple[AssumedEffectLaw, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    assumed_effect_interchanges: tuple[AssumedEffectInterchange, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )


def has_qiec_surface(module: surface.Module) -> bool:
    """Return whether a parsed module has anything to elaborate through QIEC.

    Parameters
    ----------
    module : surface.Module
        The parsed module to inspect.

    Returns
    -------
    bool
        True when at least one statement belongs to the QIEC surface or
        is a program or deduction the elaboration turns into
        computations. Callers
        use this to decide whether the QIEC route runs at all, so a
        module of other declarations pays nothing for it.
    """

    return any(
        isinstance(
            statement,
            (
                *QIEC_STATEMENT_TYPES,
                surface.DeductionDecl,
                surface.SyntaxDecl,
                surface.EncoderDecl,
                surface.DecoderDecl,
                surface.LossDecl,
            ),
        )
        or (
            isinstance(statement, surface.DefineDecl)
            and isinstance(statement.expr, surface.ExprParser)
        )
        or (
            isinstance(statement, surface.ProgramDecl)
            and (
                statement.type_params is None
                or all(
                    isinstance(parameter, surface.ScalarParam | surface.ObjectParam)
                    for parameter in statement.type_params
                )
            )
        )
        for statement in module.statements
    )


def qiec_projection(module: surface.Module) -> surface.Module:
    """Project QIEC declarations from a module with multiple neighborhoods.

    Parameters
    ----------
    module : surface.Module
        The parsed module to project.

    Returns
    -------
    surface.Module
        A module of the QIEC statements alone, in source order, a checking
        program when the input is, with the abstract computations it
        states, or a run program with the computations that specialize
        generic code. The complement is `non_qiec_projection`, and the two
        partition the input, so nothing is dropped between the two routes.
    """

    return surface.Module(
        statements=tuple(
            statement
            for statement in module.statements
            if isinstance(statement, (*QIEC_STATEMENT_TYPES, *PROGRAM_CONTEXT_TYPES))
        ),
        checking=module.checking,
        abstract=module.abstract,
        specialized=module.specialized,
        bounds=module.bounds,
    )


def non_qiec_projection(module: surface.Module) -> surface.Module:
    """Project declarations consumed by the categorical/probabilistic compiler.

    Parameters
    ----------
    module : surface.Module
        The parsed module to project.

    Returns
    -------
    surface.Module
        A module of everything outside the QIEC surface, in source
        order, a checking program when the input is. Abstract
        computations are QIEC declarations, so it states none.
    """

    return surface.Module(
        statements=tuple(
            statement
            for statement in module.statements
            if not isinstance(statement, QIEC_STATEMENT_TYPES)
        ),
        checking=module.checking,
    )


#: The prelude's effect interfaces, resolvable from any module by name.
RESUME = "resume"
"""The name a traversal's lambda invokes a clause's continuation by."""

_PRELUDE_EFFECTS: Mapping[str, EffectDef] = {
    effect.ref.name: effect for effect in BUILTIN_EFFECTS
}


def written_names(module: surface.Module) -> frozenset[str]:
    """The dotted names a module writes anywhere in its statements.

    Parameters
    ----------
    module : surface.Module
        The module.

    Returns
    -------
    frozenset of str
        Every string of the syntax tree that holds a dot. A generated
        member's name always does (`member_name`), so this covers every
        member the module refers to; a string that happens to equal a
        member's name generates that member too.
    """
    found: set[str] = set()
    # each visited value is kept alive, so a later value cannot reuse its id
    seen: dict[int, object] = {}
    pending: list[object] = [module]
    while pending:
        value = pending.pop()
        if type(value) is str:
            if "." in value:
                found.add(value)
            continue
        if id(value) in seen:
            continue
        seen[id(value)] = value
        if isinstance(value, dx.Model):
            pending.extend(getattr(value, name) for name in type(value).__field_specs__)
        elif isinstance(value, tuple | list | frozenset):
            pending.extend(value)
        elif isinstance(value, dict):
            pending.extend(value.keys())
            pending.extend(value.values())
    return frozenset(found)


def names_beside(module: surface.Module) -> frozenset[str]:
    """The dotted names a module writes outside its QIEC statements.

    A member generated on demand is asked for by its name wherever an
    expression may stand: in the other statements, and in what a module holds
    beside its statements, such as its tests. Everything the module holds is
    read but the record of where its names and its imported code come from.

    Parameters
    ----------
    module : surface.Module
        The module.

    Returns
    -------
    frozenset of str
        The names, as `written_names` reads them.
    """
    return written_names(
        module.with_(
            statements=non_qiec_projection(module).statements,
            imported=None,
            spellings=None,
        )
    )


def written_callees(declaration: surface.QiecComputationDecl) -> frozenset[str]:
    """The computations a declaration may call, as it writes their names.

    A computation passed as a function is written as a value, so a name
    written as a value is given as a callee is. A name that a parameter, a
    step, a pattern or a function binds denotes that binding wherever it is
    in scope, whatever computation of the module has the same name, and a
    path of fields ``x.l`` denotes a part of ``x``. A name the declaration
    defines locally names that definition in its body and in every other one.

    Parameters
    ----------
    declaration : surface.QiecComputationDecl
        A computation's declaration.

    Returns
    -------
    frozenset of str
        The callee of every call step and the name of every value that is
        free in its body or in one of its local definitions.
    """
    found: set[str] = set()
    # each visited node is kept alive, so a later node cannot reuse its id
    seen: dict[tuple[int, frozenset[str]], dx.Model] = {}
    pending: list[tuple[_SyntaxField, frozenset[str]]] = [(declaration, frozenset())]
    while pending:
        value, bound = pending.pop()
        if isinstance(value, tuple | list | frozenset):
            pending.extend((item, bound) for item in value)
            continue
        if isinstance(value, dict):
            pending.extend((item, bound) for item in value.values())
            continue
        if not isinstance(value, dx.Model) or (id(value), bound) in seen:
            continue
        seen[id(value), bound] = value
        if isinstance(value, surface.QiecComputationDecl):
            bound = bound | {local.name for local in value.locals}
        elif isinstance(value, surface.QiecCallComputation):
            if value.callee not in bound:
                found.add(value.callee)
        elif isinstance(value, surface.LetExprVar):
            if not bound.intersection((value.name, value.name.partition(".")[0])):
                found.add(value.name)
        scopes = scoped_names(value)
        pending.extend(
            (getattr(value, name), bound.union(scopes.get(name, ())))
            for name in type(value).__field_specs__
        )
    return frozenset(found)


class _GuardClosure(ValueModel):
    """The guards of a module's deductions and the computations they reach.

    Parameters
    ----------
    guards : frozenset of str
        The names the deductions' rules give as guards.
    reached : frozenset of str
        The declared guards and every computation they reach by calls.
    declarations : dict of str to QiecComputationDecl
        The declaration of each reached computation.
    """

    guards: frozenset[str]
    reached: frozenset[str]
    declarations: dict[str, surface.QiecComputationDecl] = dx.field(
        opaque=True, extras=OPAQUE_BY_IDENTITY
    )


_Handled = (
    surface.JudgmentDecl
    | surface.EncoderDecl
    | surface.DecoderDecl
    | surface.LossDecl
    | surface.DeductionDecl
    | surface.ProgramDecl
    | surface.QiecRelationDecl
    | surface.QiecStringGraphDecl
)
"""The declarations whose computations a handler answers."""

_HANDLED_DECLARATIONS: Mapping[type[_Handled], str] = {
    surface.JudgmentDecl: "judgment",
    surface.EncoderDecl: "encoder",
    surface.DecoderDecl: "decoder",
    surface.LossDecl: "loss",
    surface.DeductionDecl: "deduction",
    surface.ProgramDecl: "program",
    surface.QiecRelationDecl: "relation",
    surface.QiecStringGraphDecl: "string graph",
}
"""What source calls each declaration whose computations a handler answers."""


def _handled_kind(statement: surface.Statement) -> str | None:
    """What source calls a declaration whose computations a handler answers.

    Parameters
    ----------
    statement : Statement
        A declaration.

    Returns
    -------
    str or None
        Its kind, or None when a handler answers none of its computations. A
        definition that builds a parser is a parser.
    """
    if isinstance(statement, surface.DefineDecl):
        return "parser" if isinstance(statement.expr, surface.ExprParser) else None
    if isinstance(statement, _Handled):
        return _HANDLED_DECLARATIONS[type(statement)]
    return None


RULE_FORM_MEMBER = "rule_form"
"""The member of a computation that is its first-order copy for rules."""


class _RuleBodies(ValueModel):
    """The computations a module's rules evaluate.

    Parameters
    ----------
    bodies : tuple of NamedComputation
        The guards and views, and every computation they reach.
    sources : dict of str to str
        For each computation made in place of one the source declares, its
        name and the name the source gives what it came from.
    abstract : frozenset of ComputationId
        Those a checking program states and does not define.
    """

    bodies: tuple[NamedComputation, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    sources: dict[str, str] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_VALUE
    )
    abstract: frozenset[ComputationId] = dx.field(
        default=frozenset(), opaque=True, extras=OPAQUE_BY_VALUE
    )


def written_type_names(module: surface.Module) -> frozenset[str]:
    """The names a module writes where a type is read.

    Parameters
    ----------
    module : surface.Module
        The module.

    Returns
    -------
    frozenset of str
        The name of every type name and the head of every type
        application of the syntax tree. A generated family written only
        here is read as a type even when a value below the same declaration
        has its name, as an atom of a deduction may.
    """
    found: set[str] = set()
    # each visited node is kept alive, so a later node cannot reuse its id
    seen: dict[int, dx.Model] = {}
    pending: list[_SyntaxField] = [module]
    while pending:
        value = pending.pop()
        if isinstance(value, tuple | list | frozenset):
            pending.extend(value)
            continue
        if isinstance(value, dict):
            pending.extend(value.values())
            continue
        if not isinstance(value, dx.Model) or id(value) in seen:
            continue
        seen[id(value)] = value
        if isinstance(value, surface.QiecTypeName):
            found.add(value.name)
        elif isinstance(value, surface.QiecTypeApplication):
            found.add(value.constructor)
        pending.extend(getattr(value, name) for name in type(value).__field_specs__)
    return frozenset(found)


type _SyntaxField = (
    dx.Model
    | tuple[_SyntaxField, ...]
    | list[_SyntaxField]
    | frozenset[_SyntaxField]
    | dict[str, _SyntaxField]
    | str
    | int
    | float
    | bool
    | None
)
"""A value a syntax tree's field may hold."""


def _total(value: Value) -> bool:
    """Whether a value is built only from steps that cannot fail.

    Reading a local, a literal, a field or a component, building a record
    or a tuple, the position of an element, and the element of a finite
    type at a position its type keeps in range (an element of ``Fin s``,
    which the checker admits only for ``s`` the type's size) all have a
    value whenever their parts do.

    Parameters
    ----------
    value : Value
        A checked value.

    Returns
    -------
    bool
        Whether its evaluation cannot fail.
    """
    if isinstance(value, Var | LiteralValue | StaticElement):
        return True
    if isinstance(value, FieldProjection):
        return _total(value.record)
    if isinstance(value, Projection | Ordinal):
        return _total(value.value)
    if isinstance(value, RecordValue):
        return all(_total(field.value) for field in value.fields)
    if isinstance(value, TupleValue):
        return all(_total(item) for item in value.items)
    if isinstance(value, FromOrdinal):
        held = value.value
        position = (
            held.local.type
            if isinstance(held, Var)
            else held.result_type
            if isinstance(held, FieldProjection | Projection)
            else None
        )
        if position is None:
            return False
        shape = tensor_shape(position)
        element = position if shape is None else shape[0]
        return fin_extent(element) is not None and _total(value.value)
    return False


def _shared_reading(value: Value) -> tuple[LetBinding, Value] | None:
    """A value that computes one term and reads it through total steps.

    Parameters
    ----------
    value : Value
        A lowered value.

    Returns
    -------
    tuple[LetBinding, Value] or None
        The binding of the shared term and the total term over it, for a
        ``LetValue`` of one binding whose body cannot fail and is more
        than the bound local, or for the element of a finite type at a
        computed position of ``Fin s``, whose position is the shared term;
        ``None`` otherwise.
    """
    if (
        isinstance(value, LetValue)
        and len(value.bindings) == 1
        and not isinstance(value.body, Var)
        and _total(value.body)
    ):
        return value.bindings[0], value.body
    if isinstance(value, FromOrdinal) and not isinstance(value.value, Var):
        position_type = annotated_type(value.value)
        if position_type is None:
            return None
        shared = Local(name="__position", type=position_type)
        reading = value.with_(value=Var(local=shared))
        if _total(reading):
            return LetBinding(binder=shared, value=value.value), reading
    return None


def _positions_of(type_: TypeExpr) -> TypeExpr:
    """The type of the positions of an element, or entrywise of a tensor.

    Parameters
    ----------
    type_ : TypeExpr
        An element type or a tensor type.

    Returns
    -------
    TypeExpr
        ``Int``, or the tensor of ``Int`` of the tensor's axes.
    """
    split = tensor_shape(type_)
    return INT if split is None else tensor_type(INT, tuple(split[1]))


def _substitute_let(
    expr: surface.LetExprNode, substitution: Mapping[str, surface.LetExprNode]
) -> surface.LetExprNode:
    """Replace variables in a let expression.

    Parameters
    ----------
    expr : surface.LetExprNode
        The expression.
    substitution : Mapping[str, surface.LetExprNode]
        Variable names to the expressions replacing them.

    Returns
    -------
    surface.LetExprNode
        The expression with every free occurrence replaced; a lambda or
        factor binder shadows the substitution inside its body.
    """
    return substitute_let_expr(expr, substitution)


#: The let expressions a substitution may copy freely: reading one costs
#: nothing, so duplicating it neither grows a term nor repeats work.
_ATOMIC_LET_EXPRESSIONS = (
    surface.LetExprVar,
    surface.LetExprLiteral,
    surface.LetExprImaginary,
    surface.LetExprBool,
    surface.LetExprUnit,
    surface.LetExprString,
)

_WEIGHTED_TOTAL_LIMIT = 32
_SEQUENCE_GROUP = 32
"""The most calls an expanded traversal binds in one chain (`_sequenced_calls`)."""
_SIZE_OPERATIONS: Mapping[str, Callable[..., IndexTerm]] = {
    "nat_add": add_indices,
    "nat_mul": multiply_indices,
}
"""The size operations a Nat index is written with, by name."""
_CONTEXTUAL_LIFTS = frozenset({"lift_first", "lift_second"})
# Operations only a computation statement performs: a call of one is a
# step, never a value.
_STATEMENT_OPERATIONS = frozenset({"traverse", *_CONTEXTUAL_LIFTS})


def _static_index(argument: surface.LetExprNode) -> surface.QiecIndexExpr | None:
    """The Nat index an expression writes, if it writes one.

    A static binder, a natural-number literal, and a size operation of
    such indices (``nat_add(m, 1)``, ``nat_mul(n, m)``) are indices; any
    other expression is not.

    Parameters
    ----------
    argument : surface.LetExprNode
        The authored expression.

    Returns
    -------
    surface.QiecIndexExpr or None
        The index it writes, or ``None``.
    """
    if isinstance(argument, surface.LetExprVar):
        return surface.QiecIndexName(
            name=argument.name, line=argument.line, col=argument.col
        )
    if (
        isinstance(argument, surface.LetExprLiteral)
        and argument.integral
        and argument.value >= 0
    ):
        return surface.QiecIndexLiteral(
            value=int(argument.value), line=argument.line, col=argument.col
        )
    if (
        isinstance(argument, surface.LetExprCall)
        and argument.func in _SIZE_OPERATIONS
        and not any(argument.arg_names)
    ):
        operands = tuple(_static_index(operand) for operand in argument.args)
        if any(operand is None for operand in operands):
            return None
        return surface.QiecIndexApplication(
            constructor=argument.func,
            arguments=tuple(operand for operand in operands if operand is not None),
            line=argument.line,
            col=argument.col,
        )
    return None


def _contextual_rule_call(
    authored: surface.QiecCallComputation,
) -> tuple[surface.QiecCallComputation, surface.QiecValue, bool] | None:
    """Read the named operation, its unmodified operands, and the saved frame."""
    if (
        authored.callee not in _CONTEXTUAL_LIFTS
        or len(authored.arguments) < 2
        or not isinstance(rule := authored.arguments[0], surface.LetExprVar)
    ):
        return None
    first = authored.callee == "lift_first"
    operands = authored.arguments[1:]
    values, frame = (
        (operands[:-1], operands[-1]) if first else (operands[1:], operands[0])
    )
    return (
        surface.QiecCallComputation(
            callee=rule.name,
            static_arguments=authored.static_arguments,
            arguments=values,
            line=rule.line,
            col=rule.col,
        ),
        frame,
        first,
    )


def _call_operand(
    value: surface.QiecValue,
    computations: Container[str],
    constructors: Callable[[str], bool],
    distributions: Container[str],
    macros: Container[str] = (),
    *,
    context: CheckContext | None = None,
) -> surface.LetExprCall | None:
    """Resolve a direct operand while preserving the value namespace.

    The operand's head is read as a value (`value_reading`): a local
    binder, then a constructor, then a computation.

    Parameters
    ----------
    value
        An argument in computation-call position.
    computations, distributions, macros
        The checked computation, distribution family and lexical macro
        names in scope.
    constructors
        Whether a name denotes a constructor.
    context
        The checked value bindings when a typing context is available.

    Returns
    -------
    LetExprCall or None
        The application when it calls a computation. Other expressions use
        the existing value lowering.
    """
    if not isinstance(value, surface.LetExprCall) or value.arg_names:
        return None
    name = value.func
    reading = value_reading(
        local=context is not None and context.local_type(name) is not None,
        constructor=constructors(name),
        computation=name in computations,
    )
    if reading == "computation" and name not in distributions and name not in macros:
        return value
    return None


def _is_loop_statement(
    authored: surface.QiecCallComputation,
    computations: Container[str],
    context: CheckContext,
) -> bool:
    """Whether a call statement is the computation form of ``fold`` or ``scan``.

    Parameters
    ----------
    authored : surface.QiecCallComputation
        The call statement.
    computations : Container[str]
        The computation names in scope, which shadow the operations.
    context : CheckContext
        Value bindings in scope, whose names shadow the operations too.

    Returns
    -------
    bool
        True when the callee is ``fold`` or ``scan`` and names no
        computation or local in scope.
    """
    return (
        authored.callee in ("fold", "scan")
        and authored.callee not in computations
        and context.local_type(authored.callee) is None
    )


def _stacked_result_type(element: TypeExpr, extent: IndexTerm) -> TypeExpr:
    """The type of a tensor of ``element`` values along a new leading axis.

    Parameters
    ----------
    element : TypeExpr
        The type of one entry.
    extent : IndexTerm
        The new axis's extent.

    Returns
    -------
    TypeExpr
        ``element[Fin extent]``, or, when ``element`` is itself a tensor,
        that tensor with ``extent`` prepended to its axes.
    """
    inner = tensor_shape(element)
    if inner is None:
        return tensor_type(element, (extent,))
    return tensor_type(inner[0], (extent, *inner[1]))


def _atomic(expr: surface.LetExprNode) -> bool:
    """Whether substituting ``expr`` for a variable can copy it freely.

    Parameters
    ----------
    expr : surface.LetExprNode
        The expression a binder would be replaced by.

    Returns
    -------
    bool
        ``True`` for a variable or a scalar literal.
    """
    return isinstance(expr, _ATOMIC_LET_EXPRESSIONS)


def _reads_repeatedly(name: str, body: surface.LetExprNode) -> bool:
    """Whether ``body`` would evaluate a value substituted for ``name`` twice.

    A substituted expression is copied once per free occurrence, and an
    occurrence under a lambda or ``factor`` binder sits in a body that
    is evaluated once per item. Either way a substitution would repeat
    the expression's work, so the value must be bound once and shared.

    Parameters
    ----------
    name : str
        The variable a value would replace.
    body : surface.LetExprNode
        The expression ``name`` is free in.

    Returns
    -------
    bool
        ``True`` if ``name`` occurs free more than once, or once under
        a lambda or ``factor`` binder.
    """
    reads = 0

    def visit(node: surface.LetExprNode, nested: bool) -> bool:
        """Whether the name is read more than once, or under a binder.

        Parameters
        ----------
        node : surface.LetExprNode
            The expression.
        nested : bool
            Whether the expression sits under a binder.

        Returns
        -------
        bool
            Whether a read found so far needs the value shared.
        """
        nonlocal reads
        if isinstance(node, surface.LetExprVar):
            if node.name == name:
                reads += 1
                return nested or reads > 1
            return False
        if isinstance(node, surface.LetExprLambda):
            return node.param != name and visit(node.body, True)
        if isinstance(node, surface.LetExprFactor):
            if any(binder.var == name for binder in node.binders):
                return False
            return any(visit(child, True) for child in let_expr_children(node))
        return any(visit(child, nested) for child in let_expr_children(node))

    return visit(body, False)


_EXPRESSION_FORMS = {
    "LetExprList": "a list literal",
    "LetExprLambda": "a lambda",
    "LetExprFactor": "a `factor` expression",
    "LetExprMethodCall": "a method call",
}


def _position_hint(
    operator: str, elements: tuple[TypeExpr, ...]
) -> tuple[str | Mention, ...]:
    """The hint for an operator applied to an element of ``Fin e``.

    Parameters
    ----------
    operator : str
        The operator.
    elements : tuple[TypeExpr, ...]
        The operands' element types.

    Returns
    -------
    tuple[str | Mention, ...]
        Phrase pieces naming ``int`` and ``from_int`` for the first operand
        of type ``Fin e`` (``int`` alone for an equality, whose operands
        are elements of two types), or nothing when there is none.
    """
    for element in elements:
        if fin_extent(element) is not None and operator in ("==", "!="):
            return (
                "; elements of different finite types never compare, and "
                "positions compare as `int(i) == int(j)`",
            )
        if fin_extent(element) is not None:
            return (
                "; an element of ",
                mention_type(element),
                " is not a number, and the positions are not closed under "
                f"`{operator}`: write `int(i)` for its position, and `from_int[",
                mention_type(element),
                "](...)` to return to the type",
            )
    return ()


class QvrQiecLowerer:
    """Quivers-owned implementation of Didactic's extension-lowering protocol."""

    route = LoweringRoute(QVR_SOURCE_VERSION, QIEC_ABI)

    def check(self, source: QvrQiecSource, /) -> CheckedQvrQiec:
        """Elaborate a source module and recheck the result.

        The recheck is deliberate rather than redundant: it rebuilds a
        registry from the lowered module alone, so a bug in elaboration
        surfaces here instead of reaching a backend.

        Parameters
        ----------
        source : QvrQiecSource
            The QIEC projection, its module name, and its file path.

        Returns
        -------
        CheckedQvrQiec
            The checked module.

        Raises
        ------
        QiecDiagnosticError
            If elaboration rejects the source, carrying a stable code and
            a source position.
        KernelError
            If the lowered module fails its independent recheck.
        """
        _check_named_law_calls(
            source.syntax,
            FAMILIES.keys() | {family.name for family in source.distribution_families},
            source.file_path,
        )
        elaborator = _Elaborator(source)
        module = elaborator.elaborate()
        registry = validate_module(module)
        check_prefold_interpretations(elaborator, module, registry)
        _authored_effect_law_obligations(source.syntax, module, source.file_path)
        theories = _check_effect_laws(source.syntax, module, source.file_path)
        interchanges = _check_effect_interchanges(
            source.syntax, module, source.file_path
        )
        _authored_derivative_rules(source.syntax, module, source.file_path)
        _authored_bernoulli_completions(source.syntax, module, source.file_path)
        _authored_checkpoint_derivatives(source.syntax, module, source.file_path)
        _authored_implicit_derivatives(source.syntax, module, source.file_path)
        _authored_site_estimators(source.syntax, module, source.file_path)
        closed = tuple(elaborator.closed_interpretations)
        packed = tuple(elaborator.packed_interpretations)
        check_packed_boolean_bindings(module, registry, closed, packed)
        return CheckedQvrQiec(
            module=module,
            closed_interpretations=closed,
            packed_interpretations=packed,
            local_arrow_programs=tuple(sorted(elaborator.local_arrow_programs)),
            assumed_effect_laws=assumed_effect_laws(
                source.syntax, theories, source.file_path
            ),
            assumed_effect_interchanges=interchanges,
        )

    def lower(self, checked: CheckedQvrQiec, /) -> QiecModule:
        """Return the checked module.

        Checking and lowering are one step here, because the elaborator
        produces the kernel module directly, so this unwraps rather than
        transforms.

        Parameters
        ----------
        checked : CheckedQvrQiec
            The result of `check`.

        Returns
        -------
        QiecModule
            The lowered module.
        """
        return checked.module

    def validate(self, target: QiecModule, /) -> None:
        """Recheck a module.

        That the module survives serialization is a property of what leaves
        the process: every writer of a module serializes it with
        `quivers.qiec.serialization.exported`, which confirms it.

        Parameters
        ----------
        target : QiecModule
            The module to validate.

        Raises
        ------
        KernelError
            If the module fails its recheck.
        """
        validate_module(target)


def _last_axis_reduction(
    operator: ReductionOperator,
    value: Value,
    shape: tuple[TypeExpr, tuple[IndexTerm, ...]],
    path: tuple[str | int, ...],
    occupied: frozenset[str],
) -> Value:
    """Reduce a tensor along its last axis.

    A reduction builtin summarizes each row of its argument, as the
    torch runtime reduces along ``dim=-1``: a vector reduces to one
    number, and a tensor of higher rank to a tensor of the leading
    axes, each entry the reduction of one row.

    Parameters
    ----------
    operator : ReductionOperator
        The reduction.
    value : Value
        The tensor reduced.
    shape : tuple[TypeExpr, tuple[IndexTerm, ...]]
        The tensor's element type and dimensions.
    path : tuple[str | int, ...]
        The structural path of the reduction, positions included, which
        names the comprehension binders: a reduction nested in another's
        argument sits at a longer path, so the two never share a binder.
    occupied : frozenset[str]
        The names of the locals in scope, which no binder repeats.

    Returns
    -------
    Value
        The reduction, under one comprehension per leading axis.
    """
    element, dimensions = shape
    if len(dimensions) <= 1:
        return Reduction(operator=operator, value=value, result_type=element)
    stem = "_".join(str(item) for item in path)
    name = f"__{stem}_row{len(dimensions)}"
    suffix = 0
    while name in occupied:
        suffix += 1
        name = f"__{stem}_row{len(dimensions)}_{suffix}"
    binder = Local(name=name, type=INT)
    row = Gather(
        value=value,
        index=Var(local=binder),
        result_type=tensor_type(element, dimensions[1:]),
    )
    inner = _last_axis_reduction(
        operator, row, (element, dimensions[1:]), path, occupied | {name}
    )
    inner_shape = tensor_shape(_reduced_type(element, dimensions[1:]))
    result = (
        tensor_type(element, (dimensions[0],))
        if inner_shape is None
        else tensor_type(inner_shape[0], (dimensions[0], *inner_shape[1]))
    )
    return Comprehension(
        binder=binder, extent=dimensions[0], body=inner, result_type=result
    )


def _rebuild_last_axis(
    tensors: tuple[Value, ...],
    lasts: tuple[IndexTerm, ...],
    width: IndexTerm,
    element: TypeExpr,
    leading: tuple[IndexTerm, ...],
    picks: tuple[tuple[int, int], ...],
    path: tuple[str | int, ...],
    occupied: frozenset[str],
) -> Value:
    """A tensor whose last axis lists chosen entries of other tensors' last axes.

    Parameters
    ----------
    tensors : tuple[Value, ...]
        The tensors read, each of shape ``leading`` followed by its own
        last extent.
    lasts : tuple[IndexTerm, ...]
        Each tensor's last dimension.
    width : IndexTerm
        The new last dimension, of as many positions as there are picks.
    element : TypeExpr
        Their element type.
    leading : tuple[IndexTerm, ...]
        The axes before the last, which every tensor shares.
    picks : tuple[tuple[int, int], ...]
        The new last axis, in order: each entry names a tensor by its
        position and an entry of that tensor's last axis.
    path : tuple[str | int, ...]
        Structural path of the call, which names the binders.
    occupied : frozenset[str]
        The names of the locals in scope, which no binder repeats.

    Returns
    -------
    Value
        A tensor literal of the picked entries, under one comprehension
        per leading axis.
    """
    stem = "_".join(str(item) for item in path)
    binders: list[Local] = []
    taken = set(occupied)
    for axis in range(len(leading)):
        name = f"__{stem}_lead{axis}"
        suffix = 0
        while name in taken:
            suffix += 1
            name = f"__{stem}_lead{axis}_{suffix}"
        taken.add(name)
        binders.append(Local(name=name, type=INT))
    rows: list[Value] = []
    for tensor, last in zip(tensors, lasts, strict=True):
        row = tensor
        for axis, binder in enumerate(binders):
            remaining = (*leading[axis + 1 :], last)
            row = Gather(
                value=row,
                index=Var(local=binder),
                result_type=tensor_type(element, remaining),
            )
        rows.append(row)
    body: Value = TensorValue(
        items=tuple(_entry(rows[operand], entry, element) for operand, entry in picks),
        result_type=tensor_type(element, (width,)),
    )
    for axis in reversed(range(len(leading))):
        body = Comprehension(
            binder=binders[axis],
            extent=leading[axis],
            body=body,
            result_type=tensor_type(element, (*leading[axis:], width)),
        )
    return body


def _rows_of(
    value: Value, rows: tuple[Var, ...], dimensions: tuple[IndexTerm, ...]
) -> Value:
    """One row of a tensor, its leading axes fixed by row binders.

    Parameters
    ----------
    value : Value
        The tensor.
    rows : tuple[Var, ...]
        One binder per leading axis.
    dimensions : tuple[IndexTerm, ...]
        The tensor's dimensions.

    Returns
    -------
    Value
        The row, a vector over the last axis.
    """
    row = value
    for axis, binder in enumerate(rows):
        row = Gather(
            value=row,
            index=binder,
            result_type=tensor_type(REAL, dimensions[axis + 1 :]),
        )
    return row


def _entry(row: Value, position: int, element: TypeExpr) -> Value:
    """One entry of a vector at a literal position.

    Parameters
    ----------
    row : Value
        The vector.
    position : int
        The position.
    element : TypeExpr
        The vector's element type.

    Returns
    -------
    Value
        The literal's own entry for a tensor literal, else a gather.
    """
    if isinstance(row, TensorValue):
        return row.items[position]
    return Gather(
        value=row, index=LiteralValue(value=position, type=INT), result_type=element
    )


class _PointwiseGatherError(ValueError):
    """A subscript with index tensors that does not fit the tensor it reads."""


def _pointwise_selection(
    source: Value,
    source_type: TypeExpr,
    indices: tuple[Value, ...],
    index_types: tuple[TypeExpr, ...],
    path: tuple[str | int, ...],
    occupied: frozenset[str],
) -> Value:
    """Select one entry per position of a subscript's index tensors.

    ``t[e_1, ..., e_k]`` with two or more indices, at least one of them
    an ``Int`` tensor, reads the indices together, as advanced indexing
    does in NumPy and ``t[r[n], c[n]]`` does in a Stan loop: every index
    tensor has one shape ``S``, an ``Int`` index stands for the same
    value at every position, and the result has shape ``S`` followed by
    the axes of ``t`` after the ``k`` indexed ones, its entry at a
    position ``n`` being ``t[e_1[n], ..., e_k[n]]``. The selection is a
    comprehension over each axis of ``S`` whose body gathers ``t`` one
    axis at a time.

    Parameters
    ----------
    source : Value
        The tensor selected from.
    source_type : TypeExpr
        Its type.
    indices : tuple[Value, ...]
        The indices, outermost axis first.
    index_types : tuple[TypeExpr, ...]
        Their types: ``Int`` or ``Int`` tensor.
    path : tuple[str | int, ...]
        Structural path of the subscript, which names the binders.
    occupied : frozenset[str]
        The names of the locals in scope, which no binder repeats.

    Returns
    -------
    Value
        The selection.

    Raises
    ------
    _PointwiseGatherError
        If the tensor has fewer axes than indices, an index is neither
        an ``Int`` nor an ``Int`` tensor, or the index tensors differ in
        shape.
    """
    split = tensor_shape(source_type)
    if split is None or len(split[1]) < len(indices):
        raise _PointwiseGatherError(
            f"a subscript of {len(indices)} indices selects from a value with "
            f"fewer axes"
        )
    element, dimensions = split
    shape: tuple[IndexTerm, ...] | None = None
    for position, index_type in enumerate(index_types):
        if index_type == INT:
            continue
        index_shape = tensor_shape(index_type)
        if index_shape is None or index_shape[0] != INT:
            raise _PointwiseGatherError(
                f"index {position} of the subscript is neither an Int nor an Int tensor"
            )
        if shape is None:
            shape = index_shape[1]
        elif index_shape[1] != shape:
            raise _PointwiseGatherError(
                "the index tensors of one subscript select one entry per "
                "position, so they share one shape; index "
                f"{position} has another shape than the first index tensor"
            )
    assert shape is not None
    stem = "_".join(str(item) for item in path)
    binders: list[Local] = []
    taken = set(occupied)
    for axis in range(len(shape)):
        name = f"__{stem}_pick{axis}"
        suffix = 0
        while name in taken:
            suffix += 1
            name = f"__{stem}_pick{axis}_{suffix}"
        taken.add(name)
        binders.append(Local(name=name, type=INT))
    entries: list[Value] = []
    for index, index_type in zip(indices, index_types, strict=True):
        if index_type == INT:
            entries.append(index)
            continue
        entry = index
        for axis, binder in enumerate(binders):
            remaining = shape[axis + 1 :]
            entry = Gather(
                value=entry,
                index=Var(local=binder),
                result_type=INT if not remaining else tensor_type(INT, remaining),
            )
        entries.append(entry)
    body: Value = source
    for axis, entry in enumerate(entries):
        rest = dimensions[axis + 1 :]
        body = Gather(
            value=body,
            index=entry,
            result_type=element if not rest else tensor_type(element, rest),
        )
    rest = dimensions[len(indices) :]
    for axis in reversed(range(len(shape))):
        outer = (*shape[axis:], *rest)
        body = Comprehension(
            binder=binders[axis],
            extent=shape[axis],
            body=body,
            result_type=tensor_type(element, outer),
        )
    return body


def _reduced_type(element: TypeExpr, dimensions: tuple[IndexTerm, ...]) -> TypeExpr:
    """The type a last-axis reduction of a tensor has.

    Parameters
    ----------
    element : TypeExpr
        The tensor's element type.
    dimensions : tuple[IndexTerm, ...]
        The tensor's dimensions.

    Returns
    -------
    TypeExpr
        The element for a vector, else the tensor of the leading axes.
    """
    if len(dimensions) <= 1:
        return element
    return tensor_type(element, dimensions[:-1])


def _refuse_module_statements(module: surface.Module, file_path: str) -> None:
    """Refuse a module whose module-system statements are uninterpreted.

    An ``import``, ``open``, ``hole``, or ``link`` names modules that only
    the module graph can supply; lowering the bare parse would drop them.

    Parameters
    ----------
    module : surface.Module
        The module about to be lowered.
    file_path : str
        Path recorded on the diagnostic.

    Raises
    ------
    QiecDiagnosticError
        With code ``qiec-module-graph`` if the module holds such a
        statement.
    """
    for statement in module.statements:
        if isinstance(statement, surface.MODULE_STATEMENT_TYPES):
            raise QiecDiagnosticError(
                "this source uses the module system; interpret its module "
                "graph with quivers.dsl.modules and lower the flat program "
                "(quivers.dsl.lower_flat_to_qiec does both)",
                code="qiec-module-graph",
                file=file_path,
                line=statement.line,
                column=statement.col,
            )


def lower_qvr_to_qiec(
    module: surface.Module,
    *,
    module_name: str | None = None,
    file_path: str = "<source>",
    source_version: str = QVR_SOURCE_VERSION,
    target_version: str = QIEC_ABI,
    elaborate_programs: bool = True,
    families: FamilyCatalog | None = None,
    members: Iterable[str] = (),
) -> QiecModule:
    """Check and lower the QIEC projection of one parsed QVR module.

    Parameters
    ----------
    module : surface.Module
        The parsed module, which may mix QIEC and ordinary declarations.
    module_name : str or None
        Name the stable identities derive from. None takes it from
        `file_path`, so two files of the same stem produce the same
        identities and a rename is a deliberate act.
    file_path : str
        Path recorded on diagnostics.
    source_version : str
        The source protocol the module is written against.
    target_version : str
        The kernel ABI to lower to.
    elaborate_programs : bool
        Whether ``program`` declarations become computations.
    families : FamilyCatalog or None
        Compilation-local custom distribution contracts and native bindings.
        Only the semantic contracts are retained in the checked module.
    members : Iterable[str]
        Generated relation and string-graph members to declare although
        the module does not write their names, such as an entry a caller
        runs.

    Returns
    -------
    QiecModule
        The checked, lowered module.

    Raises
    ------
    QiecDiagnosticError
        If the source is rejected, with a stable code and a position. The
        code ``qiec-program-gap`` names a program construct, such as a
        parsing chart or a network-parameterized morphism, whose
        elaboration is not yet defined; a caller may lower the module
        again without its programs. The code ``qiec-module-graph`` names
        an ``import``, ``open``, ``hole``, or ``link``: a module that
        uses the module system is lowered through its module graph
        (`quivers.dsl.lower_flat_to_qiec`).
    KernelError
        If the lowered module fails its independent recheck.
    """

    return _lower_qvr_with_companions(
        module,
        module_name=module_name,
        file_path=file_path,
        source_version=source_version,
        target_version=target_version,
        elaborate_programs=elaborate_programs,
        families=families,
        members=members,
    ).module


class DeclaredFamilies(QiecModel):
    """The families a module declares and generates, before any body is read.

    Parameters
    ----------
    families : tuple[FamilyDecl, ...]
        Every family: declared in source, or generated by a declaration.
    constructors : tuple[ConstructorDecl, ...]
        Every constructor of those families.
    deduction_items : Mapping[str, str]
        Each deduction's name mapped to the name of the item family it
        generates.
    computations : tuple[str, ...]
        The computations the declarations generate, such as a signature
        sort's ``Sig.S.show``, by name.
    """

    families: tuple[FamilyDecl, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    constructors: tuple[ConstructorDecl, ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    deduction_items: Mapping[str, str] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_VALUE
    )
    computations: tuple[str, ...] = ()


def declared_families(
    module: surface.Module,
    *,
    module_name: str | None = None,
    file_path: str = "<source>",
    derived_instances: frozenset[str] = frozenset(),
    members: tuple[str, ...] = (),
) -> DeclaredFamilies:
    """Declare a module's families without checking any computation body.

    What a rule evaluates is held at its type (`with_rules_postulated`).

    Parameters
    ----------
    module : surface.Module
        The parsed module.
    module_name : str or None
        The name identities derive from; None takes it from `file_path`.
    file_path : str
        The path recorded on diagnostics.
    derived_instances : frozenset[str]
        The instance computations the module's deriving clauses request,
        which `module` does not hold yet.
    members : tuple[str, ...]
        The families the module's deriving clauses name. A family a
        deduction declares only for a program that names it is declared for
        the clause, whether or not a declaration names it too.

    Returns
    -------
    DeclaredFamilies
        The declared and generated families and their constructors.

    Raises
    ------
    QiecDiagnosticError
        If a declaration is rejected, or with code ``qiec-module-graph`` if
        the module uses the module system uninterpreted.
    """
    _refuse_module_statements(module, file_path)
    source = QvrQiecSource(
        syntax=qiec_projection(with_rules_postulated(module)),
        module_name=module_name if module_name is not None else _module_name(file_path),
        file_path=file_path,
        elaborate_programs=False,
        derived_instances=derived_instances,
        members=members,
    )
    elaborator = _Elaborator(source)
    elaborator.declare_data_layer()
    return DeclaredFamilies(
        families=tuple(elaborator.families.values()),
        constructors=tuple(elaborator.constructors.values()),
        deduction_items=dict(elaborator.deduction_item_families()),
        computations=tuple(sorted(elaborator.computation_signatures)),
    )


def declared_payloads(
    prefix: surface.Module,
    subject: surface.QiecComputationDecl,
    interface: str,
    *,
    module_name: str,
    file_path: str,
) -> tuple[tuple[str, TypeExpr], ...]:
    """Project the concrete arguments of a local, closed, unary effect row.

    The row names instances of the module, so the record of their payloads
    is the same at every instance of the header's static binders and module
    parameters, which no payload can mention.

    Parameters
    ----------
    prefix : surface.Module
        Resolved run-time declarations preceding the splice.
    subject : surface.QiecComputationDecl
        The selected declaration in the prefix.
    interface : str
        Resolved effect name, including its module when imported.
    module_name : str
        The module whose lexical instances the elaborator allocates.
    file_path : str
        Diagnostic source.

    Returns
    -------
    tuple[tuple[str, TypeExpr], ...]
        Local field labels and checked types, in authored row order.

    Raises
    ------
    QiecDiagnosticError
        If the header is invalid, has an open row, or names an instance
        that is not a local instance of the selected interface.
    """
    _refuse_module_statements(prefix, file_path)
    source = QvrQiecSource(
        syntax=qiec_projection(with_rules_postulated(prefix)),
        module_name=module_name,
        file_path=file_path,
        elaborate_programs=False,
    )
    elab = _Elaborator(source)
    elab.declare_data_layer()
    # The row's instances are the module's, so no payload mentions a binder
    # or a module parameter of the header: the record is the same at every
    # instance of them. An open row has no fixed set of fields.
    if subject.effects.tail is not None:
        elab._fail(
            subject,
            "declared_payloads requires a closed effect row: an open row has "
            "no fixed set of fields",
            code="qiec-splice",
        )
    elab._declare_computation_signatures(only=frozenset({subject.name}))
    effect = elab._effect(interface)
    if (
        effect is None
        or len(effect.telescope) != 1
        or not isinstance(effect.telescope[0], TypeBinder)
    ):
        elab._fail(
            subject,
            "declared_payloads requires an interface with one type argument",
            code="qiec-splice",
        )
    # The signature checker has resolved each occurrence and refused duplicates.
    # Only local labels are reified. A name stripped of its module cannot
    # identify an imported instance, even when the applied types coincide.
    declared = {
        decl.name
        for decl in prefix.statements
        if isinstance(decl, surface.QiecEffectInstanceDecl)
    }
    fields: list[tuple[str, TypeExpr]] = []
    scope, _ = split_module(subject.name)
    for item in subject.effects.entries:
        owner, label = split_module(item.instance)
        applied = elab.instances[item.instance].entry.effect
        if (
            item.instance not in declared
            or scope != owner
            or applied.id != effect.ref.id
        ):
            elab._fail(
                item,
                "expected a local instance of the selected interface",
                code="qiec-splice",
            )
        payload = applied.arguments[0]
        if not isinstance(payload, TypeExpr.__value__):
            elab._fail(item, "expected a type payload", code="qiec-splice")
        fields.append((label, payload))
    return tuple(fields)


class _QvrQiecCompanionLowerer(QvrQiecLowerer):
    """Keep the checked source companions through the existing versioned route."""

    def lower(self, checked: CheckedQvrQiec, /) -> QiecModule:
        self.result = checked
        return checked.module


def prepared_source(
    module: surface.Module,
    *,
    module_name: str,
    file_path: str,
    elaborate_programs: bool = True,
    families: FamilyCatalog | None = None,
    members: Iterable[str] = (),
) -> tuple[QvrQiecSource, meta_phase.MetaExpansion]:
    """Expand a parsed module into the source the checked lowering reads.

    The expansion runs the module's notations, composes its deductions,
    expands its lexicons and its meta phase, qualifies its holes and
    expands its latent weights, in that order, and projects the result.

    Parameters
    ----------
    module : surface.Module
        The parsed module.
    module_name : str
        The name identities derive from.
    file_path : str
        The path recorded on diagnostics.
    elaborate_programs : bool
        Whether ``program`` declarations become computations.
    families : FamilyCatalog or None
        Compilation-local distribution contracts and native bindings.
    members : Iterable[str]
        Generated members to declare although the module does not write
        their names.

    Returns
    -------
    tuple[QvrQiecSource, meta_phase.MetaExpansion]
        The source, and the meta expansion that locates diagnostics in
        generated declarations.

    Raises
    ------
    QiecDiagnosticError
        If an expansion rejects the source.
    """
    _refuse_module_statements(module, file_path)
    spellings = name_spellings(module)
    imported = module.imported
    module = expand_notation(module, file_path=file_path)
    try:
        module = compose_deductions(module, file_path=file_path)
    except CompositionError as error:
        raise QiecDiagnosticError(
            str(error),
            code="qiec-deduction",
            file=file_path,
            line=error.line,
            column=error.col,
        ) from error
    try:
        module = lexical_expansion.expand_lexical(
            module, module_name=module_name, file_path=file_path
        ).module
    except LexicalError as error:
        raise QiecDiagnosticError(
            error.message,
            code=LexicalError.code,
            file=file_path,
            line=error.line,
            column=error.col,
        ) from error
    structures = _checked_structure_layer(module, module_name, file_path)
    expansion = meta_phase.expand_meta(
        module, module_name=module_name, file_path=file_path
    )
    module = qualify_holes(expansion.module)
    try:
        module = expand_latent_weights(module, LEARNED_KERNEL_FAMILIES)
    except LatentWeightsError as error:
        raise QiecDiagnosticError(
            str(error),
            code="qiec-program",
            file=file_path,
            line=error.line,
            column=error.col,
        ) from error
    source = QvrQiecSource(
        syntax=qiec_projection(module),
        module_name=module_name,
        file_path=file_path,
        elaborate_programs=elaborate_programs,
        distribution_families=families.definitions if families is not None else (),
        structures=structures.structures,
        spellings=spellings,
        members=tuple(sorted({*members, *names_beside(module)})),
        imported=imported,
    )
    return source, expansion


type _PreparedKey = tuple[int, str, str, bool, tuple[str, ...]]

type PreparedSources = dict[
    _PreparedKey, tuple[surface.Module, QvrQiecSource, meta_phase.MetaExpansion]
]
"""Prepared sources by the module object and the arguments they were made of.

Each entry holds its module, so the identity in its key stays that module's.
"""

_PREPARED: ContextVar[PreparedSources | None] = ContextVar(
    "prepared_sources", default=None
)
"""Where the enclosing scope keeps the sources its lowerings prepare."""


@contextmanager
def keeping_prepared_sources(kept: PreparedSources) -> Iterator[None]:
    """Keep the sources the lowerings of the scope prepare.

    A lowering prepares its source itself whether or not one is kept, so
    what observes a check sees all of it; a reader of the source alone
    takes the kept one (`kept_or_prepared_source`).

    Parameters
    ----------
    kept : PreparedSources
        Where the sources are kept; the caller's, and as long-lived.

    Yields
    ------
    None
        Control, with the sources kept.
    """
    token = _PREPARED.set(kept)
    try:
        yield
    finally:
        _PREPARED.reset(token)


def _prepared_key(
    module: surface.Module,
    module_name: str,
    file_path: str,
    elaborate_programs: bool,
    members: Iterable[str],
) -> _PreparedKey:
    """The key of a prepared source with no compilation-local families.

    Parameters
    ----------
    module : surface.Module
        The parsed module, keyed by its object.
    module_name : str
        The name identities derive from.
    file_path : str
        The path recorded on diagnostics.
    elaborate_programs : bool
        Whether ``program`` declarations become computations.
    members : Iterable[str]
        The generated members declared beyond those written.

    Returns
    -------
    _PreparedKey
        The key.
    """
    return (
        id(module),
        module_name,
        file_path,
        elaborate_programs,
        tuple(sorted(set(members))),
    )


def kept_or_prepared_source(
    module: surface.Module, *, module_name: str, file_path: str
) -> QvrQiecSource:
    """The source a module's lowering reads, as its lowering prepared it.

    Parameters
    ----------
    module : surface.Module
        The parsed module.
    module_name : str
        The name identities derive from.
    file_path : str
        The path recorded on diagnostics.

    Returns
    -------
    QvrQiecSource
        The source a lowering of this module object prepared in the
        enclosing `keeping_prepared_sources` scope, under the same names;
        prepared here when there is none.

    Raises
    ------
    QiecDiagnosticError
        If an expansion rejects the source.
    """
    kept = _PREPARED.get()
    if kept is not None:
        found = kept.get(_prepared_key(module, module_name, file_path, True, ()))
        if found is not None:
            return found[1]
    return prepared_source(module, module_name=module_name, file_path=file_path)[0]


def _lower_qvr_with_companions(
    module: surface.Module,
    *,
    module_name: str | None = None,
    file_path: str = "<source>",
    source_version: str = QVR_SOURCE_VERSION,
    target_version: str = QIEC_ABI,
    elaborate_programs: bool = True,
    families: FamilyCatalog | None = None,
    members: Iterable[str] = (),
) -> CheckedQvrQiec:
    """Run the checked lowering route once, retaining its source companions.

    Parameters
    ----------
    module : surface.Module
        The parsed module.
    module_name : str or None
        The name identities derive from; None takes it from `file_path`.
    file_path : str
        The path recorded on diagnostics.
    source_version : str
        The source protocol the module is written against.
    target_version : str
        The kernel ABI to lower to.
    elaborate_programs : bool
        Whether ``program`` declarations become computations.
    families : FamilyCatalog or None
        Compilation-local distribution contracts and native bindings.
    members : Iterable[str]
        Generated members to declare although the module does not write
        their names.

    Returns
    -------
    CheckedQvrQiec
        The checked module with its source companions.

    Raises
    ------
    QiecDiagnosticError
        If the source is rejected.
    """
    if module_name is None:
        module_name = _module_name(file_path)
    members = tuple(members)
    source, expansion = prepared_source(
        module,
        module_name=module_name,
        file_path=file_path,
        elaborate_programs=elaborate_programs,
        families=families,
        members=members,
    )
    kept = _PREPARED.get()
    if kept is not None and families is None:
        key = _prepared_key(module, module_name, file_path, elaborate_programs, members)
        kept[key] = (module, source, expansion)
    lowerer = _QvrQiecCompanionLowerer()
    try:
        lower_checked(
            source,
            lowerer,
            source_version=source_version,
            target_version=target_version,
        )
    except QiecDiagnosticError as error:
        located = expansion.locate(error)
        if located is error:
            raise
        raise located from error
    return lowerer.result.with_(generated_declarations=expansion.generated)


class LoweringGap(dx.Model):
    """A program the checked lowering could not elaborate.

    Parameters
    ----------
    message : str
        The diagnostic's message.
    file : str
        The file it names.
    line : int
        Its line, or 0.
    column : int
        Its column.
    program : str or None
        The program, when the diagnostic names one.
    """

    message: str
    file: str
    line: int
    column: int
    program: str | None

    def error(self) -> QiecDiagnosticError:
        """The diagnostic the lowering raised.

        Returns
        -------
        QiecDiagnosticError
            The program gap, as the lowering reported it.
        """
        return QiecDiagnosticError(
            self.message,
            code=GAP_CODE,
            file=self.file,
            line=self.line,
            column=self.column,
            program=self.program,
        )


class PlaceholderLowering(QiecModel):
    """A module lowered once, under a placeholder name, for every name.

    Parameters
    ----------
    key : str
        The hex digest the placeholder name was made from; a kept lowering
        is stored under it.
    program : str
        The digest of the program source the lowering was made from.
    checked : CheckedQvrQiec
        The lowering under ``record.placeholder``; when ``gap`` is set, the
        lowering of the declarations other than programs.
    record : NameRecord
        The digests that depend on the placeholder.
    gap : LoweringGap or None
        The program gap that stopped the full lowering, or None.
    """

    key: str
    program: str
    checked: CheckedQvrQiec = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    record: NameRecord
    gap: LoweringGap | None = None

    def named(self, module_name: str) -> tuple[CheckedQvrQiec, LoweringGap | None]:
        """The lowering a module of this name makes.

        Parameters
        ----------
        module_name : str
            The module's name.

        Returns
        -------
        tuple of CheckedQvrQiec and LoweringGap or None
            The checked result, equal to lowering the module under that name,
            and the program gap under that name, or None.

        Raises
        ------
        ValueError
            If the record missed a derivation, so that the placeholder still
            shows in the renamed result.
        """
        renaming = self.record.renaming(module_name)
        checked = renamed(self.checked, renaming)
        gap = None if self.gap is None else renamed(self.gap, renaming)
        return checked, gap


def placeholder_name(key: str, serial: int) -> str:
    """The module name a lowering keyed by ``key`` runs under.

    Parameters
    ----------
    key : str
        The lowering's key, a hex digest of everything it reads.
    serial : int
        The lowering's place among the lowerings of this process. A memo
        keyed by a placeholder answers a later lowering under the same
        placeholder without deriving its digests again, so each lowering
        takes a placeholder of its own.

    Returns
    -------
    str
        ``unnamed_``, the key, ``_``, and the serial in hexadecimal, with
        the sixteen hex digits spelled by the letters ``g`` to ``v``, so
        the placeholder holds no run of hex digits and no input can spell
        it without spelling a hash of itself.
    """
    return (
        f"unnamed_{key.translate(_LETTERS)}_{format(serial, 'x').translate(_LETTERS)}"
    )


_LETTERS = str.maketrans("0123456789abcdef", "ghijklmnopqrstuv")


def _checked_structure_layer(
    module: surface.Module, module_name: str, file_path: str
) -> StructureLayer:
    """Encode a module's structure statements for its checked core.

    The layer is read from the module as written, before the meta phase,
    with its latent-weight heads expanded, which is the module the
    ordinary compiler builds the runtime from.

    Parameters
    ----------
    module : surface.Module
        The parsed module.
    module_name : str
        The name identities derive from.
    file_path : str
        The path recorded on diagnostics.

    Returns
    -------
    StructureLayer
        The module's structure declarations.

    Raises
    ------
    QiecDiagnosticError
        With code ``qiec-structure`` if a statement holds a value no
        structure term represents, or code ``qiec-program`` if a latent
        weight head does not expand.
    """
    try:
        expanded = expand_latent_weights(module, LEARNED_KERNEL_FAMILIES)
    except LatentWeightsError as error:
        raise QiecDiagnosticError(
            str(error),
            code="qiec-program",
            file=file_path,
            line=error.line,
            column=error.col,
        ) from error
    try:
        return structure_layer(expanded, module_name=module_name)
    except StructureEncodingError as error:
        raise QiecDiagnosticError(
            str(error), code="qiec-structure", file=file_path, line=1, column=1
        ) from error


def _open_last_extent(argument_type: TypeExpr) -> bool:
    """Whether a tensor's last extent is not an integer literal.

    Parameters
    ----------
    argument_type : TypeExpr
        An argument's type.

    Returns
    -------
    bool
        True for a tensor whose last extent is a static binder, a size
        term over binders, or another non-literal dimension; False for a
        literal extent and for a type that is no tensor.
    """
    split = tensor_shape(argument_type)
    if split is None or not split[1]:
        return False
    final = split[1][-1]
    return not (isinstance(final, IndexLiteral) and isinstance(final.value, int))


def _shape_kernel(
    authored: surface.LetExprCall,
) -> tuple[str, surface.LetExprCall] | None:
    """The kernel a ``concat`` or ``slice`` call applies, when it applies one.

    ``concat`` with an ``axis`` joins along that axis (the kernel
    ``concat_axis``), and ``slice`` with an ``axis``, or with a start that
    is not a literal, keeps a window read at a run-time start
    (the kernel ``window``, whose static ``length`` is the slice's third
    argument). Without either, each keeps its elaboration into selections
    along the last axis.

    Parameters
    ----------
    authored : surface.LetExprCall
        The call.

    Returns
    -------
    tuple[str, surface.LetExprCall] or None
        The kernel and the call with its arguments named as the kernel
        reads them, or ``None``.
    """
    named = any(authored.arg_names)
    if authored.func == "concat" and named:
        return "concat_axis", authored
    if authored.func != "slice":
        return None
    names = authored.arg_names or ("",) * len(authored.args)
    positional = sum(not name for name in names)
    start = authored.args[1] if positional >= 2 else None
    literal = isinstance(start, surface.LetExprLiteral)
    if positional != 3 or (literal and not named):
        return None
    return "window", authored.with_(arg_names=("", "", "length", *names[3:]))


def _check_named_law_calls(
    syntax: surface.Module, families: Container[str], file_path: str
) -> None:
    """Refuse named arguments outside family and tensor-kernel calls.

    Only the module's code is checked: in a test body a call with named
    arguments runs a computation of the module, which is not a law call.
    Builtins that take static options take them by name.

    Parameters
    ----------
    syntax : surface.Module
        The parsed module.
    families : Container[str]
        The distribution families in scope; the module's own
        ``distribution`` and ``bijector`` declarations are read from
        ``syntax``.
    file_path : str
        The path recorded on diagnostics.

    Raises
    ------
    QiecDiagnosticError
        With code ``qiec-distribution`` for a call with named arguments
        whose head is neither a family nor a builtin that takes options.
    """
    declared = {
        statement.name
        for statement in syntax.statements
        if isinstance(
            statement, surface.QiecDistributionDecl | surface.QiecBijectorDecl
        )
    }
    pending: list[HeldValue] = list(syntax.statements)
    while pending:
        node = pending.pop()
        if isinstance(node, surface.LetExprCall) and node.arg_names:
            if (
                node.func not in families
                and node.func not in declared
                and node.func not in OPTION_BUILTINS
                and find_bijector(node.func) is None
            ):
                raise QiecDiagnosticError(
                    "named arguments require a distribution family, a bijector, "
                    f"or a builtin that takes options, got {node.func!r}",
                    code="qiec-distribution",
                    file=file_path,
                    line=node.line,
                    column=node.col,
                )
        if isinstance(node, dx.Model):
            pending.extend(
                getattr(node, name)
                for name in reversed(tuple(type(node).__field_specs__))
            )
        elif isinstance(node, tuple):
            pending.extend(reversed(node))


def _authored_strings(
    syntax: surface.Module | surface.QiecComputationDecl,
) -> frozenset[str]:
    """Reserve source strings when choosing generated local names.

    Parameters
    ----------
    syntax : surface.Module or surface.QiecComputationDecl
        The complete source projection or one computation of it, including
        later bindings.

    Returns
    -------
    frozenset[str]
        All string leaves of the syntax, including every authored name.
    """
    strings: set[str] = set()
    pending: list[HeldValue] = [syntax]
    while pending:
        value = pending.pop()
        if isinstance(value, str):
            strings.add(value)
        elif isinstance(value, tuple):
            pending.extend(value)
        elif isinstance(value, dx.Model):
            pending.extend(
                getattr(value, name)
                for name in type(value).__field_specs__
                if not (isinstance(value, surface.LetExprCall) and name == "arg_names")
            )
    return frozenset(strings)


def _module_name(file_path: str) -> str:
    """Derive a module name from a source path.

    Parameters
    ----------
    file_path : str
        The path, or the placeholder used for input with no file.

    Returns
    -------
    str
        The path's stem, or ``"source"`` when there is no usable one.
        The name enters every derived identity, so it depends on the path
        alone and not on how the path was spelled.
    """
    if file_path == "<source>":
        return "source"
    return Path(file_path).stem or "source"


def _didactic_name(category: str, identity: object) -> str:
    """Return an injective identifier for Didactic's global GAT namespace.

    Parameters
    ----------
    category : str
        What kind of declaration is being named.
    identity : object
        Its stable identity.

    Returns
    -------
    str
        A name unique to that category and identity. The identity is hex
        encoded rather than interpolated, so two identities differing
        only by a character the namespace treats specially cannot collide.
    """

    encoded = str(identity).encode().hex()
    return f"qiec_{category}_{encoded}"


class _DidacticGadtProjection:
    """Project QIEC indexed declarations into Didactic's checked GADT API.

    Didactic and Panproto use a first-order GAT signature, while QIEC admits
    static parameters of kind ``Type``.  The projection therefore uses the
    standard Tarski encoding: type parameters inhabit a code sort and values
    of a coded type inhabit an indexed carrier.  QIEC indexed families remain
    genuine Didactic families, so constructor result refinements and dependent
    field telescopes are checked without flattening their indices.

    Parameters
    ----------
    module_name : str
        The module the declarations come from; it prefixes Didactic names.
    index_sorts : tuple[UserIndexSort, ...]
        The module's user index sorts.
    families : tuple[FamilyDecl, ...]
        The indexed families to project.
    constructors : tuple[ConstructorDecl, ...]
        The constructors of those families.
    """

    def __init__(
        self,
        module_name: str,
        index_sorts: tuple[UserIndexSort, ...],
        families: tuple[FamilyDecl, ...],
        constructors: tuple[ConstructorDecl, ...],
    ) -> None:
        self.language = GADT(_didactic_name("module", module_name))
        self.type_codes = self.language.sort(_didactic_name("sort", "Type"))
        self.effect_codes = self.language.sort(_didactic_name("sort", "Effect"))
        self.values = self.language.family(
            _didactic_name("family", "El"),
            **{_didactic_name("parameter", "code"): self.type_codes()},
        )
        self._sorts: dict[IndexSort, DidacticFamily] = {}
        self._families: dict[FamilyId, DidacticFamily] = {}
        self._qiec_families = {family.id: family for family in families}
        self._family_by_type_id = {
            family.type_constructor.id: family for family in families
        }
        self._index_constructors: dict[
            tuple[UserIndexSort, str], DidacticOperation
        ] = {}
        self._code_operations: dict[tuple[str, str], DidacticOperation] = {}

        for sort in index_sorts:
            self._sort_for(sort)
        for family in families:
            self._declare_family(family)
        for constructor in constructors:
            self._declare_constructor(constructor)

    def compile(self) -> object:
        """Compile and check the indexed signature with Panproto.

        Returns
        -------
        object
            The compiled signature. Panproto checks the projection here,
            so a family or constructor this route cannot express is
            rejected before the QIEC checker sees it.
        """

        return self.language.compile()

    def _declare_family(self, family: FamilyDecl) -> None:
        """Project one indexed family into the Didactic signature.

        Parameters
        ----------
        family : FamilyDecl
            The family to project.

        Raises
        ------
        GADTDeclarationError
            If a binder uses a kind the projection cannot express.
        """
        parameters = {
            _didactic_name(
                "family_parameter", f"{position}:{binder.name}"
            ): self._binder_sort(binder)
            for position, binder in enumerate((*family.parameters, *family.indices))
        }
        self._families[family.id] = self.language.family(
            _didactic_name("indexed_family", family.id),
            closed=family.closed,
            **parameters,
        )

    def _declare_constructor(self, constructor: ConstructorDecl) -> None:
        """Project one constructor into the Didactic signature.

        Parameters
        ----------
        constructor : ConstructorDecl
            The constructor to project.

        Raises
        ------
        GADTDeclarationError
            If a field type or result index cannot be expressed.
        """
        family = self._families[constructor.family]
        qiec_family = self._qiec_families[constructor.family]
        scope: dict[str, DidacticTerm] = {}
        inputs: dict[str, DidacticSortExpr] = {}
        for position, binder in enumerate(qiec_family.parameters):
            name = _didactic_name("constructor_parameter", f"{position}:{binder.name}")
            inputs[name] = self._binder_sort(binder)
            scope[binder.name] = DidacticVar(name)
        for position, binder in enumerate(constructor.telescope):
            name = _didactic_name("constructor_static", f"{position}:{binder.name}")
            inputs[name] = self._binder_sort(binder)
            scope[binder.name] = DidacticVar(name)
        for position, field in enumerate(constructor.fields):
            inputs[_didactic_name("constructor_field", position)] = self._value_sort(
                field.type, scope
            )
        result_arguments = (
            *(scope[binder.name] for binder in qiec_family.parameters),
            *(self._static_term(index, scope) for index in constructor.result_indices),
        )
        self.language.constructor(
            _didactic_name("constructor", constructor.id),
            returns=family(*result_arguments),
            **inputs,
        )

    def _binder_sort(self, binder: TelescopeBinder) -> DidacticSortExpr:
        """The Didactic sort a telescope binder ranges over.

        Parameters
        ----------
        binder : TelescopeBinder
            The binder to classify.

        Returns
        -------
        DidacticSortExpr
            The sort expression for the binder's namespace and kind.

        Raises
        ------
        GADTDeclarationError
            If the binder's kind has no projection.
        """
        if isinstance(binder, TypeBinder):
            if binder.kind == TYPE:
                return self.type_codes()
            if binder.kind == EFFECT:
                return self.effect_codes()
            raise GADTDeclarationError(
                f"unsupported QIEC binder kind in GADT projection: {binder.kind!r}"
            )
        if isinstance(binder, EffectBinder):
            return self.effect_codes()
        return self._sort_for(binder.sort)()

    def _sort_for(self, sort: IndexSort) -> DidacticFamily:
        """The Didactic family standing for one index sort, memoised.

        Parameters
        ----------
        sort : IndexSort
            The index sort to project.

        Returns
        -------
        DidacticFamily
            The family, created on first request and reused after, so one sort projects to one family.
            Every shape sort projects to the one rank-polymorphic shape family:
            a shape's rank is a refinement QIEC checks itself (a binder of any
            rank admits a shape of rank ``k``), which a first-order signature
            has no subsorting to express.
        """
        if isinstance(sort, ShapeSort):
            sort = ShapeSort(rank=None)
        existing = self._sorts.get(sort)
        if existing is not None:
            return existing
        family = self.language.sort(
            _didactic_name("index_sort", sort),
            closed=isinstance(sort, UserIndexSort),
        )
        self._sorts[sort] = family
        if isinstance(sort, UserIndexSort):
            for constructor_name, arity in zip(
                sort.constructors, sort.arities, strict=True
            ):
                # A natural-number field takes the naturals' family and any
                # other field the sort's own.
                operation = self.language.constructor(
                    _didactic_name(
                        "index_constructor", f"{sort.name}:{constructor_name}"
                    ),
                    returns=family(),
                    **{
                        _didactic_name("index_argument", position): (
                            family() if field == sort else self._sort_for(field)()
                        )
                        for position, field in enumerate(
                            sort.argument_sorts(constructor_name, arity)
                        )
                    },
                )
                self._index_constructors[(sort, constructor_name)] = operation
        return family

    def _value_sort(
        self, type_: TypeExpr, scope: Mapping[str, DidacticTerm]
    ) -> DidacticSortExpr:
        """The Didactic sort of the values one type ranges over.

        Parameters
        ----------
        type_ : TypeExpr
            The type whose value space is wanted.
        scope : Mapping[str, DidacticTerm]
            Terms already projected for the binders in scope.

        Returns
        -------
        DidacticSortExpr
            The sort expression for those values.
        """
        if isinstance(type_, TypeApplication):
            family = self._family_by_type_id.get(type_.constructor.id)
            if family is not None:
                target = self._families[family.id]
                return target(
                    *(
                        self._static_term(argument, scope)
                        for argument in type_.arguments
                    )
                )
        return self.values(self._type_term(type_, scope))

    def _type_term(
        self, type_: TypeExpr, scope: Mapping[str, DidacticTerm]
    ) -> DidacticTerm:
        """Project a QIEC type into a Didactic term.

        Parameters
        ----------
        type_ : TypeExpr
            The type to project.

        Returns
        -------
        DidacticTerm
            The projected term.

        Raises
        ------
        GADTDeclarationError
            If the type uses a construct the projection cannot express.
        """
        if isinstance(type_, TypeVariable):
            return scope[type_.name]
        if isinstance(type_, TypeApplication):
            operation = self._code_operation(
                "type_constructor",
                type_.constructor.id,
                tuple(
                    self._binder_sort(binder) for binder in type_.constructor.telescope
                ),
                self.type_codes(),
            )
            return operation(
                *(self._static_term(argument, scope) for argument in type_.arguments)
            )
        if isinstance(type_, FunctionType):
            operation = self._code_operation(
                "function_type",
                "function",
                (self.type_codes(), self.type_codes()),
                self.type_codes(),
            )
            return operation(
                self._type_term(type_.parameter, scope),
                self._type_term(type_.result, scope),
            )
        if isinstance(type_, EqualityType):
            operand_sort = self._static_sort(type_.kind)
            operation = self._code_operation(
                "equality_type",
                type_.kind,
                (operand_sort, operand_sort),
                self.type_codes(),
            )
            return operation(
                self._static_term(type_.left, scope),
                self._static_term(type_.right, scope),
            )
        if isinstance(type_, RecordType | VariantType):
            category = (
                "record_type" if isinstance(type_, RecordType) else "variant_type"
            )
            fields = type_.row.fields
            inputs = tuple(self.type_codes() for _ in fields)
            arguments = tuple(self._type_term(field.type, scope) for field in fields)
            if type_.row.tail is not None:
                inputs = (*inputs, self.type_codes())
                arguments = (*arguments, scope[type_.row.tail.name])
            operation = self._code_operation(
                category,
                (tuple(field.label for field in fields), type_.row.tail is not None),
                inputs,
                self.type_codes(),
            )
            return operation(*arguments)
        raise GADTDeclarationError(f"unsupported QIEC type projection: {type_!r}")

    def _static_sort(self, kind: Kind | IndexSort) -> DidacticSortExpr:
        """The Didactic sort of a static argument.

        Parameters
        ----------
        kind : Kind
            The kind to classify.

        Returns
        -------
        DidacticSortExpr
            The sort expression for that kind's namespace.

        Raises
        ------
        GADTDeclarationError
            If the argument is of a class with no projection.
        """
        if kind == TYPE:
            return self.type_codes()
        if kind == EFFECT:
            return self.effect_codes()
        if isinstance(
            kind, (NatSort, TextSort, IntSort, ShapeSort, ContextSort, UserIndexSort)
        ):
            return self._sort_for(kind)()
        raise GADTDeclarationError(f"unsupported QIEC static sort: {kind!r}")

    def _static_term(
        self, term: StaticArgument, scope: Mapping[str, DidacticTerm]
    ) -> DidacticTerm:
        """Project a static argument into a Didactic term.

        Parameters
        ----------
        term : StaticArgument
            The static argument to project.

        Returns
        -------
        DidacticTerm
            The projected term.

        Raises
        ------
        GADTDeclarationError
            If the argument cannot be expressed.
        """
        if is_type(term):
            return self._type_term(term, scope)
        if isinstance(term, IndexVariable):
            return scope[term.name]
        if isinstance(term, IndexLiteral):
            if isinstance(term.sort, UserIndexSort):
                return self._index_constructors[(term.sort, str(term.value))]()
            operation = self._code_operation(
                "index_literal",
                f"{term.sort}:{term.value}",
                (),
                self._sort_for(term.sort)(),
            )
            return operation()
        if isinstance(term, IndexProduct):
            operation = self._code_operation(
                "nat_product",
                len(term.factors),
                tuple(self._sort_for(NAT)() for _ in term.factors),
                self._sort_for(NAT)(),
            )
            return operation(
                *(self._static_term(factor, scope) for factor in term.factors)
            )
        if isinstance(term, IndexSum):
            arguments = (*term.terms, IndexLiteral(value=term.constant, sort=NAT))
            operation = self._code_operation(
                "nat_sum",
                len(arguments),
                tuple(self._sort_for(NAT)() for _ in arguments),
                self._sort_for(NAT)(),
            )
            return operation(
                *(self._static_term(argument, scope) for argument in arguments)
            )
        if isinstance(term, IndexConstructor):
            constructor_sort = cast(UserIndexSort, term.sort)
            operation = self._index_constructors[(constructor_sort, term.name)]
            return operation(
                *(self._static_term(argument, scope) for argument in term.arguments)
            )
        if isinstance(term, ShapeIndex):
            sort = index_sort(term)
            operation = self._code_operation(
                "shape_index",
                len(term.dimensions),
                tuple(self._sort_for(NAT)() for _ in term.dimensions),
                self._sort_for(sort)(),
            )
            return operation(
                *(self._static_term(dimension, scope) for dimension in term.dimensions)
            )
        if isinstance(term, EffectVariable):
            return scope[term.name]
        if isinstance(term, EffectRef):
            operation = self._code_operation(
                "effect_interface",
                term.id,
                tuple(self._term_sort(argument) for argument in term.arguments),
                self.effect_codes(),
            )
            return operation(
                *(self._static_term(argument, scope) for argument in term.arguments)
            )
        raise GADTDeclarationError(f"unsupported QIEC static projection: {term!r}")

    def _term_sort(self, term: StaticArgument) -> DidacticSortExpr:
        """The Didactic sort of an index term.

        Parameters
        ----------
        term : IndexTerm
            The index term to classify.

        Returns
        -------
        DidacticSortExpr
            The sort expression for the term's own sort.
        """
        if is_type(term):
            return self.type_codes()
        if isinstance(term, (EffectVariable, EffectRef)):
            return self.effect_codes()
        return self._sort_for(index_sort(term))()

    def _code_operation(
        self,
        category: str,
        identity: object,
        inputs: tuple[DidacticSortExpr, ...],
        output: DidacticSortExpr,
    ) -> DidacticOperation:
        """Declare or reuse a Didactic operation encoding one QIEC construct.

        Parameters
        ----------
        category : str
            What kind of construct is being encoded, which enters the
            operation's derived name.
        identity : object
            The construct's stable identity, which also enters the name,
            so two constructs never share one operation.
        inputs : tuple[DidacticSortExpr, ...]
            The sorts the operation takes.
        output : DidacticSortExpr
            The sort it produces.

        Returns
        -------
        DidacticOperation
            The operation, created once per name and reused after.
        """
        key = (category, str(identity))
        operation = self._code_operations.get(key)
        if operation is not None:
            return operation
        operation = self.language.operation(
            _didactic_name(category, identity),
            returns=output,
            **{
                _didactic_name("code_argument", position): sort
                for position, sort in enumerate(inputs)
            },
        )
        self._code_operations[key] = operation
        return operation


def _source_order_nodes(value: object) -> Iterator[dx.Model]:
    """Every syntax node under a value, in source (preorder) order.

    Parameters
    ----------
    value : object
        A syntax node, a tuple of them, or anything else (which holds no
        nodes).

    Yields
    ------
    dx.Model
        Each node, before the nodes inside it, children in field order.
    """
    pending: list[object] = [value]
    while pending:
        node = pending.pop()
        if isinstance(node, dx.Model):
            yield node
            model: dx.Model = node
            fields = [getattr(model, name) for name in type(model).__field_specs__]
            pending.extend(reversed(fields))
        elif isinstance(node, tuple):
            pending.extend(reversed(node))


_BODY_LOCAL_STATE = frozenset(
    {
        # held with the body, and registered again with it
        "families",
        "constructors",
        "registry",
        "_generated_families",
        # where the row being lowered is, set before each use
        "_arrow_row_path",
        # memo tables of the program's syntax
        "_enumerated_roots",
        "_object_shapes",
        "_imported_bodies",
        "_prelude_instances",
        "_synonym_table",
    }
)
"""The elaborator's attributes a body's lowering may change with no effect on others."""


class _Elaborator(
    _ProgramElaboration,
    _DeductionElaboration,
    _StructuralElaboration,
    _PatternElaboration,
    _AxisElaboration,
    _RowElaboration,
    _HoleElaboration,
):
    """Lower one parsed source to a checked kernel module.

    The elaborator keeps the declarations it has processed in dictionaries
    keyed by source name and lowers bodies against them, so every pass of
    :meth:`elaborate` sees the results of the passes before it. The program
    and deduction passes it inherits from :class:`_ProgramElaboration` and
    :class:`_DeductionElaboration` share the same state.

    Parameters
    ----------
    source : QvrQiecSource
        The parsed source with its projection and options.
    """

    def __init__(self, source: QvrQiecSource) -> None:
        self.source = source
        self.statements = with_declared_members(source.syntax.statements)
        # the computations whose declared row bounds what the body performs
        self._row_bounded = sampler_names(self.statements)
        # the distribution families and bijectors the module declares, in
        # source order, recorded once their members' signatures are known
        self.declared_families: list[DeclaredFamily] = []
        self.declared_bijectors: list[DeclaredBijector] = []
        self._enumerated_roots: dict[str, str | None] = {}
        self._object_shapes: dict[str, ObjectInfo] | None = None
        # the generated members to declare: the ones the syntax names and
        # the ones asked for from outside it
        self.demanded_members = written_names(source.syntax) | frozenset(source.members)
        self.demanded_types = written_type_names(source.syntax)
        # Which module's code is being lowered: the module-level tables
        # below hide the root module's declarations from imported code.
        self.import_scope = ImportScope(source.imported, source.syntax.statements)
        self.index_sorts: dict[str, UserIndexSort] = {}
        self.families: ScopedNames[FamilyDecl] = ScopedNames(self.import_scope)
        self.constructors: dict[str, ConstructorDecl] = {}
        # generated constructors refused where they are applied, with the
        # declared property that refuses them
        self.refused_constructors: dict[ConstructorId, str] = {}
        # generated computations refused where they are called, with the
        # reason the declaration gives none
        self.refused_computations: dict[str, str] = {}
        # Each family's lowered constructors with their written names, and
        # the families whose constructors are being lowered.
        self._family_constructors: dict[
            str, tuple[tuple[str, ConstructorDecl], ...]
        ] = {}
        self._declaring_families: set[str] = set()
        # The types read before the deductions are declared that name a
        # family one of them generates, by name, each with the first node
        # that names it; and whether the deductions are declared.
        self._forward_types: dict[
            str, tuple[TypeConstructorRef, surface.QiecTypeName]
        ] = {}
        self._deductions_declared = False
        # For each constructor whose fields bind variables, what builds the
        # variables each field binds, read by binder patterns.
        self.constructor_bindings: dict[
            ConstructorId, tuple[tuple[VariableKey, ...], ...]
        ] = {}
        # For each syntax constructor with a field a vocabulary closes, the
        # families that refuse a literal outside it where it is applied.
        self.vocabulary_checks: dict[ConstructorId, SignatureFamilies] = {}
        self._synonym_table: dict[str, surface.QiecPatternSynonymDecl] | None = None
        self.effects: ScopedNames[EffectDef] = ScopedNames(self.import_scope)
        self.instances: dict[str, NamedEffectInstance] = {}
        self.handlers: dict[str, HandlerDef] = {}
        self.scoped_operations: dict[
            str, tuple[ScopedOperation, ScopedHandlerElaboration]
        ] = {}
        self.higher_order: list[
            tuple[surface.QiecScopedOperationDecl, HigherOrderElaboration]
        ] = []
        self.computation_signatures: ScopedNames[ComputationSignature] = ScopedNames(
            self.import_scope
        )
        self._explicit_judgments: dict[tuple[str, int], str] = {}
        self._term_operations_declared = False
        self._lowering_rules = False
        self._deduction_guard_bodies: dict[str, NamedComputation] = {}
        # The computations a guard calls, lowered with the guards before the
        # module's other computations and kept as they were lowered.
        self._guard_callee_bodies: dict[str, NamedComputation] = {}
        # The computations the bodies of the guards call, by identity, in the
        # form the rules evaluate.
        self._rule_callees: dict[ComputationId, NamedComputation] = {}
        # The first-order copies rules call of computations that pass, take or
        # return functions, which no declaration names, and the abstract ones.
        self._rule_forms: tuple[NamedComputation, ...] = ()
        self._abstract_rule_forms: tuple[ComputationId, ...] = ()
        # The abstract computations of a checking program that guards call,
        # by identity: members of module parameters, stated and not defined.
        self._abstract_guard_callees: dict[ComputationId, NamedComputation] = {}
        self._prechecked: dict[str, NamedComputation] = (
            {
                computation.name: computation
                for computation in source.prechecked.computations
            }
            if source.prechecked is not None
            else {}
        )
        self.entries: list[ProgramEntry] = []
        self.local_arrow_programs: set[str] = set()
        self.closed_interpretations: list[ClosedInterpretationBinding] = []
        self.packed_interpretations: list[PackedBooleanInterpretationBinding] = []
        self._lambda_macros: dict[str, surface.LetExprLambda] = {}
        # Whether the computation being lowered is a function value's body.
        self._in_function_body = False
        # The lambda environment and number of value bindings at each definition.
        self._lambda_macro_scopes: dict[
            int, tuple[dict[str, surface.LetExprLambda], int]
        ] = {}
        # Numbers the locals a lowering introduces to share a value; each
        # declared computation numbers its own (`_own_names`).
        self._shared_serial = 0
        # The term each binder that holds a shared value is read as.
        self._readings: dict[Local, Value] = {}
        # Each family a lowering generates, whenever it asks for one.
        self._generated_families: list[GeneratedFamily] = []
        # The imported bodies lowered here, by their modules' closures.
        self._lowered_bodies: dict[str, dict[str, LoweredBody]] = {}
        self._authored_names = _authored_strings(source.syntax)
        self._program_state: _ProgramState | None = None
        self._program_objects: dict[str, ObjectInfo] = {}
        # The size argument that each object name introduced for a size stands for.
        self._introduced_sizes: dict[str, surface.QiecStaticArgument] = {}
        # What each object declared as another one's name stands for, and the
        # factors of each product an annotation writes out.
        self._object_aliases: dict[str, str] = {}
        self._product_objects: dict[str, str] = {}
        # The object a comprehension's binder, or a kernel's static axis, is
        # written over, by the identity of the term, which is kept with it.
        self._written_objects: dict[int, tuple[Comprehension | TensorKernel, str]] = {}
        self._type_objects: dict[str, ObjectInfo] = {}
        self._declared_object_table: dict[str, ObjectInfo] | None = None
        self._program_morphisms: dict[str, surface.MorphismDecl] = {}
        self._program_lets: dict[str, surface.Expr] = {}
        self._program_declarations: dict[str, surface.ProgramDecl] = {}
        self._site_ties: SiteTies | None = None
        # The marginalized latents of the program being elaborated whose
        # blocks sum over the whole vector's joint values.
        self._joint_latents: frozenset[tuple[str, int, int]] = frozenset()
        # Types fixed for input labels of the program being elaborated: a
        # scan cell specialized to its scanning program reads each label
        # its apply step binds to one of that program's bindings at that
        # binding's type.
        self._pinned_types: dict[str, TypeExpr] = {}
        # Sizes fixed for static binders of the program being elaborated: a
        # chain's cell whose entry or state is an element of a binder runs
        # at the entries and the states of its scanning program.
        self._pinned_sizes: dict[str, IndexTerm] = {}
        # The axes each program reads by a class-valued name, by program
        # name: the name read and the axis, with the index and its object,
        # so a caller passing that name at another extent can say why.
        self._index_reads: dict[str, dict[tuple[str, int], tuple[str, TypeExpr]]] = {}
        # The rows of marginalized chains' cells being elaborated, by
        # program name: the latent each row binds to its block's weighted
        # shots, and the parameter holding one position's entry.
        self._markov_rows: dict[str, tuple[str, str]] = {}
        self.distribution_families: ScopedNames[DistributionFamily] = ScopedNames(
            self.import_scope, prelude=FAMILIES
        )
        for item in source.distribution_families:
            self.distribution_families[item.name] = item
        self.registry = KernelRegistry(
            distribution_families=source.distribution_families
        )
        # The type a `return` in the body being lowered should produce. It
        # is a hint for positions that cannot state their type, such as a
        # site literal or an integral literal standing for a real; the
        # kernel still checks the body against its declared type.
        self._expected_result: TypeExpr | None = None
        # Whether the body being lowered specializes generic code, whose case
        # analyses the checking program judged against the bound
        # (`surface.Module.specialized`); coverage and redundancy are then
        # not judged again.
        self._cases_decided = False
        # The handler clause whose body is being lowered, as it is written
        # (``each.pick resumes 1``), and its grade: a traversal over a
        # symbolic extent resumes a number of times only the data fixes,
        # which only ``resumes omega`` allows.
        self._resuming_clause: str | None = None
        self._resuming_grade: ResumptionGrade | ResumptionInterval | None = None
        self._weighted_totals: list[
            tuple[surface.QiecWeightedTotal, tuple[ComputationId, ComputationId]]
        ] = []
        self._init_rows()
        self._init_axes()

    def _lower_value(
        self,
        authored: surface.QiecValue,
        scope: Telescope,
        context: CheckContext,
        static_bindings: Mapping[str, StaticArgument] | None = None,
        path: tuple[str | int, ...] = (),
        expected: TypeExpr | None = None,
    ) -> Value:
        """Lower a value through the axis pass, which hands on to the row pass.

        The axis and row passes both lower values. The axis pass owns
        tabulations, reductions and axis selection and passes every other
        form to the row pass, which owns the forms it adds and passes the
        rest to `_lower_value_head`.

        Parameters
        ----------
        authored : surface.QiecValue
            The authored value.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.
        path : tuple[str | int, ...]
            Structural path of the position.
        expected : TypeExpr or None
            The type the position calls for, when known.

        Returns
        -------
        Value
            The lowered value.
        """
        return _AxisElaboration._lower_value(
            self, authored, scope, context, static_bindings, path, expected
        )

    def declare_data_layer(self) -> None:
        """Declare every family, constructor, effect, and instance of the source.

        This is the declaration prefix of `elaborate`: index sorts,
        families and their constructors, effects and instances, and the
        families declarations generate, such as a deduction's item family
        and a signature's sort families. No computation body is read, so
        the meta phase can describe generated families before the
        declarations it generates exist.

        Raises
        ------
        QiecDiagnosticError
            If a declaration is rejected.
        """
        self._declare_index_sorts()
        self._declare_family_headers()
        self._declare_type_holes()
        self._declare_effect_headers()
        # Instances need only their interface's header, and an operation of
        # a higher-order interface may take a computation that performs on
        # one, so instances come before operations.
        self._declare_instances()
        self._declare_effect_operations()
        # A signature's sort families are ordinary families: a user family's
        # constructor may take a field of a sort, so they are declared first.
        self._declare_structural_declarations()
        # Some constructor telescopes range over a sort the deduction
        # declares, such as the term sort of a proof row. Its family header
        # is available now, but the fields need the actual indexed proof
        # family and its sorts. Keep the ordinary declaration order otherwise.
        deferred = self._declare_constructors()
        if not deferred:
            self._validate_indexed_language()
        self._declare_program_instances()
        self._build_registry()
        self._declare_registered_normalizers()
        term_guards = self._uses_deduction_term_guards()
        if not term_guards:
            self._declare_deduction_guard_operations()
        self._declare_deduction_declarations(defer_guards=term_guards)
        if deferred:
            for declaration, keys in deferred:
                self._declare_family_constructors(declaration)
                constructors = self._family_constructors[declaration.name]
                for key, (_, constructor) in zip(keys, constructors, strict=True):
                    if key in self.constructors:
                        self._fail(
                            declaration,
                            f"duplicate constructor {key!r}",
                            code="qiec-duplicate",
                        )
                    self.constructors[key] = constructor
            self._validate_indexed_language()
            self._build_registry()
            self._declare_registered_normalizers()
        self._check_forward_types()
        self._declare_structural_signatures()

    def _forward_type(self, authored: surface.QiecTypeName) -> TypeApplication | None:
        """The type of a family a deduction generates later.

        The fields of the module's own families are read before its
        deductions, since an item of a deduction may hold values of those
        families. A field may name a family the deduction generates in
        turn, as ``D.Item``. The identity of a generated family follows
        from its name, so the type is formed here and
        `_check_forward_types` checks that the family exists.

        Parameters
        ----------
        authored : surface.QiecTypeName
            A type name no declared family has.

        Returns
        -------
        TypeApplication or None
            The type, or None when the name lies below no deduction of the
            module or the deductions are declared already.
        """
        if self._deductions_declared or not any(
            isinstance(statement, surface.DeductionDecl)
            and authored.name.startswith(statement.name + MEMBER_SEPARATOR)
            for statement in self.source.syntax.statements
        ):
            return None
        found = self._forward_types.get(authored.name)
        if found is None:
            family = FamilyDecl(
                id=FamilyId.owned(
                    self.source.module_name, authored.name, "family", authored.name
                ),
                name=authored.name,
                parameters=(),
                indices=(),
                constructors=(),
            )
            found = (family.type_constructor, authored)
            self._forward_types[authored.name] = found
        return TypeApplication(constructor=found[0])

    def _check_forward_types(self) -> None:
        """Check that the deductions declared every family named before them.

        Raises
        ------
        QiecDiagnosticError
            If a name `_forward_type` read is not a declared family, or is
            one that takes arguments; the diagnostic is at the name.
        """
        self._deductions_declared = True
        for name, (constructor, authored) in self._forward_types.items():
            family = self.families.get(name)
            if family is None or family.type_constructor != constructor:
                self._fail(
                    authored,
                    f"unknown or unsaturated type {name!r}",
                    code="qiec-unbound",
                )

    def elaborate(self) -> QiecModule:
        """Run every pass and return the checked kernel module.

        Returns
        -------
        QiecModule
            The lowered module.

        Notes
        -----
        The order is load bearing. Declarations come first, then the
        registry, then computation signatures, then handler bodies, then
        computation bodies. A body may call a computation declared after
        it, so every signature has to exist before the first body is
        read.

        Raises
        ------
        QiecDiagnosticError
            If any pass rejects the source.
        """
        self.declare_data_layer()
        scoped_interpretations = declare_scoped_types(self)
        self._declare_records()
        check_relation_contracts(self)
        declare_text_relation_words(self)
        declare_string_graph_words(self)
        refuse_ambiguous_tape_text(self)
        refuse_ambiguous_word_text(self)
        self._declare_computation_signatures()
        declare_laws(self)
        interpretations = declare_interpretations(self, scoped_interpretations)
        relation_routes = declare_relation_scores(self)
        self._declare_handlers()
        self._register_handlers()
        self._declare_scoped_operations()
        deductions = self._declare_deductions()
        outcome_keys = declare_outcome_key_computations(self)
        boolean_outcomes, boolean_operations = declare_packed_boolean_computations(self)
        structural = self._declare_structural_computations()
        relation_scores = lower_relation_scores(self, relation_routes)
        text_relation_queries = declare_text_relation_queries(self)
        string_graph_queries = declare_string_graph_queries(self)
        programs = self._declare_programs()
        computations = (*self._declare_computations(), *self._rule_forms)
        bodies = (
            *deductions,
            *outcome_keys,
            *boolean_outcomes,
            *structural,
            *relation_scores,
            *text_relation_queries,
            *string_graph_queries,
            *interpretations,
            *programs,
            *computations,
        )
        check_outcome_key_bodies(self, bodies)
        check_packed_boolean_bodies(self, bodies, boolean_operations)
        self._check_computed_rule_weight_bodies(bodies)
        self._check_weighted_total_operators(bodies)
        return self._elaborate_higher_order(
            QiecModule(
                module=self.source.module_name,
                source_protocol=QVR_SOURCE_VERSION,
                distribution_families=self.source.distribution_families,
                index_sorts=tuple(self.index_sorts.values()),
                families=tuple(self.families.values()),
                constructors=tuple(self.constructors.values()),
                effects=tuple(self.effects.values()),
                instances=tuple(self.instances.values()),
                handlers=tuple(self.handlers.values()),
                computations=bodies,
                entries=tuple(self.entries),
                structures=self.source.structures,
                declared_families=tuple(self.declared_families),
                declared_bijectors=tuple(self.declared_bijectors),
                checking=self.source.syntax.checking,
                abstract=(
                    *(
                        body.id
                        for body in bodies
                        if body.name in frozenset(self.source.syntax.abstract)
                    ),
                    *self._abstract_rule_forms,
                ),
            )
        )

    def _elaborated_later(
        self, actual: ComputationType, declared: ComputationType
    ) -> bool:
        """Whether a body's row is checked only once higher-order requests are elaborated.

        An elaboration introduces effects at each request it replaces, and a
        handler the body installs may answer them; so when either row names
        an elaborated instance, the body is held to its declared row in the
        elaborated module rather than here.

        Parameters
        ----------
        actual : ComputationType
            The body's inferred type.
        declared : ComputationType
            The declared type.

        Returns
        -------
        bool
            True when either row names an instance with a higher-order
            elaborator.
        """
        elaborated = {elaboration.instance for _, elaboration in self.higher_order}
        return any(
            row.contains(instance)
            for row in (actual.effects, declared.effects)
            for instance in elaborated
        )

    def _elaborate_higher_order(self, module: QiecModule) -> QiecModule:
        """Elaborate the requests to every instance with a higher-order elaborator.

        Parameters
        ----------
        module : QiecModule
            The lowered module, whose bodies may request higher-order
            operations.

        Returns
        -------
        QiecModule
            The module with each such request replaced by its elaboration.

        Raises
        ------
        QiecDiagnosticError
            If the elaboration fails, located at the elaborating
            declaration.
        """
        if not self.higher_order:
            return module
        try:
            return elaborate_higher_order(
                module, tuple(elaboration for _, elaboration in self.higher_order)
            )
        except KernelError as error:
            self._fail_kernel(self.higher_order[0][0], error)

    def _validate_indexed_language(self) -> None:
        """Check the QVR GADT projection through Didactic's public language API."""

        if not self.index_sorts and not self.families:
            return
        try:
            _DidacticGadtProjection(
                self.source.module_name,
                tuple(self.index_sorts.values()),
                tuple(self.families.values()),
                tuple(self.constructors.values()),
            ).compile()
        except (
            GADTDeclarationError,
            GatError,
            TypeError,
            ValueError,
            dx.ValidationError,
        ) as error:
            declarations = self._items(surface.QiecFamilyDecl) or self._items(
                surface.QiecIndexDecl
            )
            self._fail(
                declarations[0],
                f"Didactic rejected the indexed-family declaration: {error}",
                code="qiec-index",
            )

    def _items(self, type_: type[object]) -> tuple[object, ...]:
        """Every statement of one class, in source order.

        Parameters
        ----------
        type_ : type
            The statement class to select.

        Returns
        -------
        tuple
            The matching statements, in source order.
        """
        return tuple(item for item in self.statements if isinstance(item, type_))

    def _declare_index_sorts(self) -> None:
        """Collect every user index sort declared in the module.

        Raises
        ------
        QiecDiagnosticError
            If two sorts share a name, or a sort is malformed. A sort's constructors are part of its identity, so a duplicate name with different constructors would make coverage answer against the wrong datatype.
        """
        declarations = cast(
            tuple[surface.QiecIndexDecl, ...], self._items(surface.QiecIndexDecl)
        )
        for declaration in declarations:
            if declaration.name in self.index_sorts:
                self._fail(
                    declaration,
                    f"duplicate index sort {declaration.name!r}",
                    code="qiec-duplicate",
                )
            constructor_names: set[str] = set()
            for constructor in declaration.constructors:
                if constructor.name in constructor_names:
                    self._fail(
                        constructor,
                        f"duplicate constructor {constructor.name!r} in index sort "
                        f"{declaration.name!r}",
                        code="qiec-index",
                    )
                constructor_names.add(constructor.name)
            try:
                self.index_sorts[declaration.name] = UserIndexSort(
                    name=declaration.name,
                    constructors=tuple(item.name for item in declaration.constructors),
                    arities=tuple(
                        len(item.arguments) for item in declaration.constructors
                    ),
                )
            except (TypeError, ValueError, dx.ValidationError) as error:
                self._fail_kernel(declaration, error, fallback="qiec-index")
        for declaration in declarations:
            current = self.index_sorts[declaration.name]
            for constructor in declaration.constructors:
                for argument in constructor.arguments:
                    actual = self._lower_sort(argument)
                    if actual != current:
                        self._fail(
                            constructor,
                            "QIEC index constructors must be self-recursive: "
                            f"each argument is of sort {current.name!r}",
                            code="qiec-index",
                        )

    def _declare_family_headers(self) -> None:
        """Collect each indexed family's header, before its constructors.

        Raises
        ------
        QiecDiagnosticError
            If two families share a name, or a header's binders are malformed. Headers come first because a constructor's result indices mention the family's own binders.
        """
        declarations = cast(
            tuple[surface.QiecFamilyDecl, ...], self._items(surface.QiecFamilyDecl)
        )
        for declaration in declarations:
            if declaration.name in self.families:
                self._fail(
                    declaration,
                    f"duplicate family {declaration.name!r}",
                    code="qiec-duplicate",
                )
            if not isinstance(declaration.result_kind, surface.QiecTypeKind):
                self._fail(
                    declaration.result_kind,
                    "indexed families must return Type",
                    code="qiec-kind",
                )
            parameters = self._lower_telescope(declaration.parameters)
            indices = self._lower_telescope(declaration.indices, refinable=True)
            parameter_names = tuple(binder.name for binder in declaration.parameters)
            for binder in declaration.indices:
                if binder.name in parameter_names:
                    self._fail(
                        binder,
                        f"duplicate binder {binder.name!r} in family "
                        f"{declaration.name!r}",
                        code="qiec-duplicate",
                    )
            family_id = FamilyId.owned(
                self.source.module_name, declaration.name, "family", declaration.name
            )
            constructor_ids = tuple(
                ConstructorId.declared(family_id, item.name)
                for item in declaration.constructors
            )
            self.families[declaration.name] = FamilyDecl(
                id=family_id,
                name=declaration.name,
                parameters=parameters,
                indices=indices,
                constructors=constructor_ids,
            )

    def _declare_constructors(
        self,
    ) -> tuple[tuple[surface.QiecFamilyDecl, tuple[str, ...]], ...]:
        """Lower every constructor against the family that declares it.

        A family's constructors are lowered when a tensor axis first ranges
        over the family, or else in source order, so a field may index a
        tensor by a finite family or record declared anywhere in the
        source. Constructors keep their source-order names either way: the
        first constructor of a name is known by it, a later one by its
        family's name and its own.

        Returns
        -------
        tuple of pairs
            Families whose constructors need a deduction's index sort
            and the constructor names reserved in source order.

        Raises
        ------
        QiecDiagnosticError
            If a constructor is duplicated, names an unknown family, returns the wrong number of indices, or shadows a family binder.
        """
        declarations = cast(
            tuple[surface.QiecFamilyDecl, ...], self._items(surface.QiecFamilyDecl)
        )
        deductions = tuple(
            item.name + MEMBER_SEPARATOR
            for item in self.source.syntax.statements
            if isinstance(item, surface.DeductionDecl)
        )
        postponed: set[str] = set()
        for declaration in declarations:
            if deductions and any(
                isinstance(binder, surface.QiecIndexBinder)
                and isinstance(binder.sort, surface.QiecUserIndexSort)
                and binder.sort.name not in self.index_sorts
                and binder.sort.name.startswith(deductions)
                for constructor in declaration.constructors
                for binder in constructor.binders
            ):
                postponed.add(declaration.name)
            else:
                self._declare_family_constructors(declaration)
        reserved: set[str] = set()
        deferred = []
        for declaration in declarations:
            late = declaration.name in postponed
            keys = []
            for position, authored in enumerate(declaration.constructors):
                key = authored.name
                if key in self.constructors or key in reserved:
                    key = f"{declaration.name}.{key}"
                if late:
                    keys.append(key)
                    reserved.add(key)
                else:
                    self.constructors[key] = self._family_constructors[
                        declaration.name
                    ][position][1]
            if late:
                deferred.append((declaration, tuple(keys)))
        return tuple(deferred)

    def _declare_family_constructors(self, declaration: surface.QiecFamilyDecl) -> None:
        """Lower one family's constructors, once.

        Parameters
        ----------
        declaration : surface.QiecFamilyDecl
            The family.

        Raises
        ------
        QiecDiagnosticError
            If a constructor is duplicated, does not return its family,
            or shadows a family binder.
        """
        if declaration.name in self._family_constructors:
            return
        self._declaring_families.add(declaration.name)
        declared: list[tuple[str, ConstructorDecl]] = []
        family = self.families[declaration.name]
        family_scope = family.parameters
        family_binder_names = {
            binder.name for binder in (*family.parameters, *family.indices)
        }
        seen: set[str] = set()
        for position, authored in enumerate(declaration.constructors):
            if authored.name in seen:
                self._fail(
                    authored,
                    f"duplicate constructor name {authored.name!r} in family "
                    f"{declaration.name!r}",
                    code="qiec-index",
                )
            seen.add(authored.name)
            for binder in authored.binders:
                if binder.name in family_binder_names:
                    self._fail(
                        binder,
                        f"constructor {authored.name!r} shadows family binder "
                        f"{binder.name!r}",
                        code="qiec-index",
                    )
            telescope = self._lower_telescope(authored.binders)
            scope = (*family_scope, *telescope)
            fields = tuple(
                FieldDef(
                    name=f"arg{field_position}", type=self._lower_type(item, scope)
                )
                for field_position, item in enumerate(authored.arguments)
            )
            result = self._lower_type(authored.result, scope)
            if not isinstance(result, TypeApplication) or (
                result.constructor != family.type_constructor
            ):
                self._fail(
                    authored.result,
                    f"constructor {authored.name!r} must return {family.name!r}",
                    code="qiec-index",
                )
            parameter_count = len(family.parameters)
            expected_parameters = tuple(
                self._binder_variable(binder) for binder in family.parameters
            )
            if result.arguments[:parameter_count] != expected_parameters:
                self._fail(
                    authored.result,
                    "GADT constructor results must preserve family parameters",
                    code="qiec-index",
                )
            constructor = ConstructorDecl(
                id=family.constructors[position],
                family=family.id,
                name=authored.name,
                telescope=telescope,
                fields=fields,
                result_indices=result.arguments[parameter_count:],
            )
            declared.append((authored.name, constructor))
        self._family_constructors[declaration.name] = tuple(declared)
        self._declaring_families.discard(declaration.name)

    def _declare_effect_headers(self) -> None:
        """Collect each effect's name and static telescope.

        Raises
        ------
        QiecDiagnosticError
            If two effects share a name, or a telescope is malformed.
        """
        declarations = cast(
            tuple[surface.QiecEffectDecl, ...], self._items(surface.QiecEffectDecl)
        )
        for declaration in declarations:
            if declaration.name in self.effects:
                self._fail(
                    declaration,
                    f"duplicate effect {declaration.name!r}",
                    code="qiec-duplicate",
                )
            effect_id = EffectId.owned(
                self.source.module_name,
                declaration.name,
                "effect",
                declaration.name,
            )
            telescope = self._lower_telescope(declaration.binders)
            ref = EffectRef(id=effect_id, name=declaration.name)
            try:
                self.effects[declaration.name] = EffectDef(
                    ref=ref, telescope=telescope, operations=()
                )
            except (TypeError, ValueError, dx.ValidationError) as error:
                self._fail_kernel(declaration, error, fallback="qiec-handler")

    def _declare_effect_operations(self) -> None:
        """Lower each effect's operations into its declaration.

        Raises
        ------
        QiecDiagnosticError
            If an operation is duplicated within its effect, shadows an interface binder, or has an ill-formed signature.
        """
        declarations = cast(
            tuple[surface.QiecEffectDecl, ...], self._items(surface.QiecEffectDecl)
        )
        for declaration in declarations:
            header = self.effects[declaration.name]
            effect_id = header.ref.id
            telescope = header.telescope
            lowered_operations: list[OperationDef] = []
            for operation in declaration.operations:
                operation_telescope = self._lower_telescope(operation.binders)
                operation_scope = (*telescope, *operation_telescope)
                authored_arguments = operation.arguments
                # ``Unit -> A`` is the conventional nullary-operation surface.
                if (
                    len(authored_arguments) == 1
                    and isinstance(authored_arguments[0], surface.QiecTypeName)
                    and authored_arguments[0].name == "Unit"
                ):
                    authored_arguments = ()
                lowered_operations.append(
                    OperationDef(
                        id=OperationId.derive(
                            str(effect_id),
                            operation.name,
                        ),
                        name=operation.name,
                        telescope=operation_telescope,
                        arguments=tuple(
                            ArgumentDef(
                                name=f"arg{position}",
                                type=self._lower_type(argument, operation_scope),
                            )
                            for position, argument in enumerate(authored_arguments)
                        ),
                        result_type=self._lower_type(operation.result, operation_scope),
                    )
                )
            operations = tuple(lowered_operations)
            try:
                self.effects[declaration.name] = EffectDef(
                    ref=header.ref,
                    telescope=telescope,
                    operations=operations,
                )
            except (TypeError, ValueError, dx.ValidationError) as error:
                self._fail_kernel(declaration, error, fallback="qiec-handler")

    def _declare_instances(self) -> None:
        """Allocate the module-level lexical effect instances.

        Raises
        ------
        QiecDiagnosticError
            If two instances share a name, or an instance names an unknown or wrongly applied interface.
        """
        declarations = cast(
            tuple[surface.QiecEffectInstanceDecl, ...],
            self._items(surface.QiecEffectInstanceDecl),
        )
        for declaration in declarations:
            if declaration.name in self.instances:
                self._fail(
                    declaration,
                    f"duplicate instance {declaration.name!r}",
                    code="qiec-duplicate",
                )
            effect = self._lower_effect_ref(declaration.effect, ())
            entry = instantiate_effect(
                effect,
                module=self.source.module_name,
                lexical_path=("instances", declaration.name),
            )
            self.instances[declaration.name] = NamedEffectInstance(
                name=declaration.name,
                entry=entry,
                origin=self._origin(
                    declaration,
                    ("instances", declaration.name),
                    "effect-instance",
                ),
            )
            self.registry.instance_names[entry.instance] = declaration.name

    def _declare_handlers(self) -> None:
        """Lower every handler, including its authored clause bodies.

        Raises
        ------
        QiecDiagnosticError
            If a handler is duplicated, claims both totality and forwarding, covers an unknown operation, binds the wrong number of arguments in a clause, or fails the kernel's own validation.
        """
        declarations = cast(
            tuple[surface.QiecHandlerDecl, ...], self._items(surface.QiecHandlerDecl)
        )
        for declaration in declarations:
            if declaration.name in self.handlers:
                self._fail(
                    declaration,
                    f"duplicate handler {declaration.name!r}",
                    code="qiec-duplicate",
                )
            if declaration.duplicate_options:
                self._fail(
                    declaration,
                    "duplicate handler option(s): "
                    f"{', '.join(declaration.duplicate_options)}",
                    code="qiec-handler",
                )
            if declaration.coverage == "total" and declaration.forwards_unknown:
                self._fail(
                    declaration,
                    "a handler cannot be both total and forwarding",
                    code="qiec-handler",
                )
            telescope = self._lower_telescope(declaration.binders)
            effect = self._lower_effect_ref(declaration.effect, telescope)
            definition = self.registry.effects[effect.id]
            operations = {
                operation.name: operation for operation in definition.operations
            }
            input_type = self._lower_type(declaration.input_type, telescope)
            output_type = self._lower_type(declaration.output_type, telescope)
            introduced = self._lower_row(
                declaration.introduced,
                ("handlers", declaration.name, "introduced"),
            )
            # The interface's own binders are instantiated at the
            # application this handler names, so an operation signature
            # mentioning them reads at the right types inside a clause.
            try:
                interface_substitution = instantiate_telescope(
                    definition.telescope, effect.arguments
                )
            except (TypeError, ValueError, dx.ValidationError) as error:
                self._fail_kernel(declaration, error, fallback="qiec-handler")
            handler_parameters = tuple(
                Local(
                    name=authored.name,
                    type=self._lower_type(authored.type_expr, telescope),
                )
                for authored in declaration.parameters
            )
            scope_context = self._bound(declaration, CheckContext(), handler_parameters)
            clauses: list[HandlerClauseDef] = []
            return_clause: HandlerReturnClauseDef | None = None
            seen_clauses: set[str] = set()
            for position, clause in enumerate(declaration.clauses):
                base = ("handlers", declaration.name, "clauses", position)
                if isinstance(clause, surface.QiecHandlerReturnClause):
                    if return_clause is not None:
                        self._fail(
                            clause,
                            f"handler {declaration.name!r} has more than one "
                            f"return clause",
                            code="qiec-handler",
                        )
                    binder = Local(name=clause.binder.name, type=input_type)
                    self._expected_result = output_type
                    return_clause = HandlerReturnClauseDef(
                        binder=binder,
                        body=self._lower_computation(
                            clause.body,
                            telescope,
                            self._bound(clause, scope_context, (binder,)),
                            (*base, "body"),
                        ),
                    )
                    self._expected_result = None
                    continue
                assert isinstance(clause, surface.QiecHandlerOperationClause)
                if clause.operation in seen_clauses:
                    self._fail(
                        clause,
                        f"duplicate clause {clause.operation!r} in handler "
                        f"{declaration.name!r}",
                        code="qiec-handler",
                    )
                seen_clauses.add(clause.operation)
                operation = operations.get(clause.operation)
                if operation is None:
                    self._fail(
                        clause,
                        f"effect {effect.name!r} has no operation {clause.operation!r}",
                        code="qiec-handler",
                    )
                clause_binders = self._lower_telescope(clause.binders)
                # A signature-only clause has no body for a static binder
                # to be in scope of, so it need not name the operation's
                # telescope; an authored clause has to bind all of it.
                if clause.body is None and not clause_binders:
                    clause_binders = operation.telescope
                if len(clause_binders) != len(operation.telescope):
                    self._fail(
                        clause,
                        f"clause {clause.operation!r} binds "
                        f"{len(clause_binders)} static argument(s); the "
                        f"operation declares {len(operation.telescope)}",
                        code="qiec-handler",
                    )
                clause_scope = (*telescope, *clause_binders)
                try:
                    parameter_types, resumed = instantiate_operation(
                        operation,
                        tuple(
                            self._binder_variable(binder) for binder in clause_binders
                        ),
                        interface_substitution,
                    )
                except (TypeError, ValueError, dx.ValidationError) as error:
                    self._fail_kernel(clause, error, fallback="qiec-handler")
                # A signature-only clause binds nothing, because it has
                # no body for a binder to be in scope of. Only an
                # authored clause has to name every argument.
                if clause.body is not None and len(clause.parameters) != len(
                    parameter_types
                ):
                    self._fail(
                        clause,
                        f"clause {clause.operation!r} binds "
                        f"{len(clause.parameters)} argument(s); the operation "
                        f"takes {len(parameter_types)}",
                        code="qiec-handler",
                    )
                parameters = tuple(
                    Local(name=authored.name, type=declared)
                    for authored, declared in zip(
                        clause.parameters, parameter_types, strict=False
                    )
                )
                grade: ResumptionGrade | ResumptionInterval
                if clause.grade == "interval":
                    minimum, maximum = clause.bounds
                    try:
                        grade = ResumptionInterval(minimum=minimum, maximum=maximum)
                    except (ValueError, dx.ValidationError) as error:
                        self._fail_kernel(clause, error, fallback="qiec-resumption")
                else:
                    grade = ResumptionGrade(clause.grade)
                written = (
                    f"[{grade.minimum}, {grade.maximum}]"
                    if isinstance(grade, ResumptionInterval)
                    else grade.value
                )
                self._resuming_clause = (
                    f"{declaration.name}.{clause.operation} resumes {written}"
                )
                self._resuming_grade = grade
                # Inside the body, ``resume`` carries what the operation
                # supplies and answers the handler's output, performing the
                # handler's introduced row; the context has to know all
                # three before a bound ``resume`` can be typed.
                self._expected_result = output_type
                body = None
                if clause.body is not None:
                    context = self._bound(
                        clause, scope_context, parameters
                    ).with_resumption(
                        ResumptionType(
                            result=resumed,
                            answer=output_type,
                            effects=introduced,
                            parameters=handler_parameters,
                        )
                    )
                    path = (*base, "body")
                    if isinstance(clause.body, surface.QiecWeightedTotal):
                        if grade is not ResumptionGrade.UNRESTRICTED:
                            self._fail(
                                clause.body,
                                "weighted total requires resumes omega",
                                code="qiec-weighted-total",
                            )
                        body = self._lower_weighted_total(
                            clause.body, clause_scope, context, parameters, path
                        )
                    else:
                        body = self._lower_computation(
                            clause.body, clause_scope, context, path
                        )
                self._expected_result = None
                self._resuming_clause = None
                self._resuming_grade = None
                clauses.append(
                    HandlerClauseDef(
                        operation=operation.id,
                        grade=grade,
                        parameters=parameters,
                        body=body,
                    )
                )
            try:
                handler = HandlerDef(
                    id=HandlerId.owned(
                        self.source.module_name,
                        declaration.name,
                        "handler",
                        declaration.name,
                    ),
                    name=declaration.name,
                    effect=effect,
                    clauses=tuple(clauses),
                    input_type=input_type,
                    output_type=output_type,
                    introduced=introduced,
                    total=declaration.coverage == "total",
                    forwards_unknown=declaration.forwards_unknown,
                    telescope=telescope,
                    return_clause=return_clause,
                    implementation=declaration.implementation,
                    parameters=handler_parameters,
                )
            except (TypeError, ValueError, dx.ValidationError) as error:
                self._fail_kernel(declaration, error, fallback="qiec-handler")
            self.handlers[declaration.name] = handler

    def _bound(
        self,
        authored: surface.QiecHandlerDecl | surface.QiecHandlerClause,
        context: CheckContext,
        binders: tuple[Local, ...],
    ) -> CheckContext:
        """A context extended by a handler's parameters or a clause's binders.

        Parameters
        ----------
        authored : surface.QiecHandlerDecl | surface.QiecHandlerClause
            The declaration binding them, for the diagnostic.
        context : CheckContext
            The context extended.
        binders : tuple[Local, ...]
            The binders.

        Returns
        -------
        CheckContext
            The extended context.

        Raises
        ------
        QiecDiagnosticError
            If a binder reuses a name in scope, so that the name would
            denote two values in a body.
        """
        for binder in binders:
            try:
                context = context.extend(binder)
            except KernelError as error:
                self._fail_kernel(authored, error, fallback="qiec-handler")
        return context

    def _build_registry(self) -> None:
        """Register the families, constructors, and effects with the kernel.

        Raises
        ------
        QiecDiagnosticError
            If any declaration fails the kernel's validation, reported at the declaration's own source position.
        """
        family_nodes = {
            item.name: item
            for item in cast(
                tuple[surface.QiecFamilyDecl, ...],
                self._items(surface.QiecFamilyDecl),
            )
        }
        effect_nodes = {
            item.name: item
            for item in cast(
                tuple[surface.QiecEffectDecl, ...],
                self._items(surface.QiecEffectDecl),
            )
        }
        # An enumerated object's family registers itself, with its symbol
        # constructors, when a type first names the object, which a family
        # or constructor header may do before this pass.
        for family in self.families.values():
            if self.registry.families.get(family.id) == family:
                continue
            try:
                self.registry.register_family(family)
            except (KernelError, TypeError, ValueError, dx.ValidationError) as error:
                self._fail_kernel(
                    family_nodes[family.name], error, fallback="qiec-index"
                )
        # A field indexing a tensor by a finite family is checked against
        # that family's constructors, so they are registered first; a
        # family whose fields index tensors by itself was refused when its
        # constructors were lowered.
        for constructor in registration_order(
            self.families.values(), self.constructors.values()
        ):
            if self.registry.constructors.get(constructor.id) == constructor:
                continue
            try:
                self.registry.register_constructor(constructor)
            except (KernelError, TypeError, ValueError, dx.ValidationError) as error:
                self._fail_kernel(
                    family_nodes[self.registry.families[constructor.family].name],
                    error,
                    fallback="qiec-index",
                )
        for effect in self.effects.values():
            if effect.ref.id in self.registry.effects:
                # A prelude interface resolved by an earlier pass is already
                # registered; the registry rejects a second registration.
                continue
            try:
                self.registry.register_effect(effect)
            except (KernelError, TypeError, ValueError, dx.ValidationError) as error:
                self._fail_kernel(
                    effect_nodes[effect.ref.name], error, fallback="qiec-kind"
                )

    def _lower_weighted_total(
        self,
        authored: surface.QiecWeightedTotal,
        scope: Telescope,
        context: CheckContext,
        parameters: tuple[Local, ...],
        path: tuple[str | int, ...],
    ) -> Computation:
        """Expand literal occurrences in the canonical ordered weighted form."""
        from quivers.qiec.laws import FiniteLawUnsupported, _shape

        code = "qiec-weighted-total"
        if not 2 <= authored.count <= _WEIGHTED_TOTAL_LIMIT:
            self._fail(
                authored,
                f"weighted total width must be between 2 and {_WEIGHTED_TOTAL_LIMIT}",
                code=code,
            )
        if any(
            authored.count != size
            for size in (
                len(parameters),
                len(authored.weights),
                len(authored.responses),
            )
        ):
            self._fail(
                authored,
                "weighted total width must match both bundles and the operation arity",
                code=code,
            )
        if authored.weights != tuple(parameter.name for parameter in parameters):
            self._fail(
                authored,
                "weighted total needs the operation weights in declaration order",
                code=code,
            )
        if (
            authored.weight_index != authored.index
            or authored.response_index != authored.index
            or authored.index in authored.weights
        ):
            self._fail(
                authored,
                "both bundles must select the same fresh weighted total index",
                code=code,
            )

        available = context.resumption
        assert available is not None
        if available.parameters or available.effects != EMPTY_ROW or scope:
            self._fail(
                authored,
                "weighted total requires a monomorphic stateless clause with an empty introduced row",
                code=code,
            )
        weight_type = parameters[0].type
        answer_type = available.answer
        if any(parameter.type != weight_type for parameter in parameters):
            self._fail(
                authored, "weighted total requires a single weight type", code=code
            )
        try:
            for type_ in (weight_type, answer_type, available.result):
                _shape(type_)
        except FiniteLawUnsupported as error:
            self._fail(authored, str(error), code=code)

        def operator(
            name: str, operands: tuple[TypeExpr, TypeExpr]
        ) -> ComputationSignature:
            signature = self.computation_signatures.get(name)
            if (
                signature is None
                or signature.telescope
                or signature.parameters != operands
                or signature.result != answer_type
                or signature.effects != EMPTY_ROW
            ):
                self._fail(
                    authored,
                    f"weighted total operator {name!r} needs its exact closed pure signature",
                    code=code,
                )
            return signature

        addition = operator(authored.addition, (answer_type, answer_type))
        action = operator(authored.action, (weight_type, answer_type))
        self._weighted_totals.append((authored, (addition.id, action.id)))

        def is_literal(value: Value) -> bool:
            return isinstance(value, LiteralValue) or (
                isinstance(value, TupleValue)
                and all(is_literal(item) for item in value.items)
            )

        def call(
            signature: ComputationSignature,
            left: Local,
            right: Local,
            role: str,
            index: int,
        ) -> Call:
            return Call(
                callee=signature.id,
                name=signature.name,
                static_arguments=(),
                arguments=(Var(local=left), Var(local=right)),
                result_type=answer_type,
                effects=EMPTY_ROW,
                origin=self._origin(authored, (*path, "total", role, index), "call"),
            )

        bindings: list[tuple[Local, Computation]] = []
        branches: list[Local] = []
        for position, response in enumerate(authored.responses):
            origin_path = (*path, "total", "resume", position)
            value = self._lower_value(
                response,
                scope,
                context,
                None,
                (*origin_path, "value"),
                available.result,
            )
            if (
                not is_literal(value)
                or self._value_type(value, context, response) != available.result
            ):
                self._fail(
                    response,
                    "weighted total responses must be closed literals of the operation result type",
                    code=code,
                )
            branch = self._shared_local("total_resume", answer_type, context)
            branches.append(branch)
            bindings.append(
                (
                    branch,
                    Resume(
                        value=value,
                        origin=self._origin(authored, origin_path, "resume"),
                    ),
                )
            )
        weighted: list[Local] = []
        for position, (weight, branch) in enumerate(
            zip(parameters, branches, strict=True)
        ):
            term = self._shared_local("total_weighted", answer_type, context)
            weighted.append(term)
            bindings.append((term, call(action, weight, branch, "action", position)))
        subtotal = weighted[0]
        for position, term in enumerate(weighted[1:-1], 1):
            next_total = self._shared_local("total_sum", answer_type, context)
            bindings.append(
                (next_total, call(addition, subtotal, term, "sum", position))
            )
            subtotal = next_total
        result: Computation = call(
            addition, subtotal, weighted[-1], "sum", authored.count - 1
        )
        for local, first in reversed(bindings):
            result = Bind(binder=local, first=first, then=result)
        return result

    def _check_weighted_total_operators(
        self, bodies: tuple[NamedComputation, ...]
    ) -> None:
        """Verify transitive purity and acyclicity of the selected helpers."""
        if not self._weighted_totals:
            return
        from quivers.qiec.finite_elimination import _require_pure_factors
        from quivers.qiec.laws import FiniteLawUnsupported

        owners = {body.id: body for body in bodies}
        seen: set[tuple[ComputationId, ComputationId]] = set()
        for authored, identities in self._weighted_totals:
            if identities in seen:
                continue
            seen.add(identities)
            if any(identity not in owners for identity in identities):
                self._fail(
                    authored,
                    "weighted total operators need checked bodies",
                    code="qiec-weighted-total",
                )
            try:
                _require_pure_factors(
                    tuple(owners[identity] for identity in identities),
                    owners,
                    require_acyclic=True,
                )
            except FiniteLawUnsupported as error:
                self._fail(authored, str(error), code="qiec-weighted-total")

    def _register_handlers(self) -> None:
        """Register built handlers, after their bodies have been lowered.

        Separate from the rest of the registry build because a clause
        body may call a computation or perform an effect, so it can only
        be lowered once the families, effects, and computation
        signatures are all present.

        Raises
        ------
        QiecDiagnosticError
            If a handler fails the kernel's own validation, reported at
            the declaration's source position.
        """
        handler_nodes = {
            item.name: item
            for item in cast(
                tuple[surface.QiecHandlerDecl, ...],
                self._items(surface.QiecHandlerDecl),
            )
        }
        for handler in self.handlers.values():
            try:
                self.registry.register_handler(handler)
            except (KernelError, TypeError, ValueError, dx.ValidationError) as error:
                node = handler_nodes.get(handler.name)
                if node is None:
                    node = next(
                        (
                            component.declaration
                            for component in getattr(
                                self, "_structural_components", {}
                            ).values()
                            if component.handler.id == handler.id
                        ),
                        None,
                    )
                if node is None:
                    raise
                self._fail_kernel(node, error, fallback="qiec-handler")

    def _declare_scoped_operations(self) -> None:
        """Resolve each portable scope against the checked nominal declarations."""
        code = "qiec-scoped-operation"
        for declaration in self._items(surface.QiecScopedOperationDecl):
            assert isinstance(declaration, surface.QiecScopedOperationDecl)
            name = declaration.name
            if name in self.scoped_operations or name in self.handlers:
                self._fail(
                    declaration,
                    f"scoped operation {name!r} already names a scope or handler",
                    code=code,
                )
            selected = self.instances.get(declaration.instance)
            if selected is None:
                self._fail(
                    declaration,
                    f"unknown effect instance {declaration.instance!r}",
                    code=code,
                )
            handler = self.handlers.get(declaration.elaborator)
            if handler is None:
                self._fail(
                    declaration,
                    f"unknown scoped elaborator {declaration.elaborator!r}",
                    code=code,
                )
            if handler.effect != selected.entry.effect:
                self._fail(
                    declaration,
                    "scoped elaborator has a different nominal effect application",
                    code=code,
                )
            if not declaration.body_effects:
                reason = elaborator_obstacle(handler)
                if reason is not None:
                    self._fail(declaration, reason, code="qiec-elaboration")
                self.higher_order.append(
                    (
                        declaration,
                        HigherOrderElaboration(
                            instance=selected.entry.instance, handler=handler.id
                        ),
                    )
                )
                self.registry.elaborated[selected.entry.instance] = handler.introduced
                continue
            entries: list[RowEntry] = []
            for instance_name in declaration.body_effects:
                instance = self.instances.get(instance_name)
                if instance is None:
                    self._fail(
                        declaration,
                        f"unknown body effect instance {instance_name!r}",
                        code=code,
                    )
                entries.append(instance.entry)
            elaboration = ScopedHandlerElaboration(selected.entry.instance, handler.id)
            try:
                row = EffectRow(entries=tuple(entries))
                if not row.contains(selected.entry.instance):
                    raise KernelError(
                        "scoped operation body row omits its selected instance",
                        "qiec-scoped-operation",
                    )
                operation = ScopedOperation(
                    name,
                    ComputationType(effects=row, result=handler.input_type),
                    ComputationType(
                        effects=row.without(selected.entry.instance),
                        result=handler.output_type,
                    ),
                    tuple(parameter.type for parameter in handler.parameters),
                )
                _validate_static_scope_signature(operation, elaboration, handler)
            except (KernelError, TypeError, ValueError, dx.ValidationError) as error:
                self._fail_kernel(declaration, error, fallback=code)
            self.scoped_operations[name] = (operation, elaboration)

    def _uses_deduction_term_guards(self) -> bool:
        """Whether some guard needs its deduction's declarations to be checked.

        A guard all of whose parameters are ``Int`` and that calls no
        computation reads matched coordinates and is checked before the
        deductions are declared. A guard that takes a string, an item or a
        data value, or that calls a computation, whose signature may name
        a deduction's types, is checked once the deductions' item families
        and data types are declared.

        Returns
        -------
        bool
            True when some guard takes a parameter that is not ``Int`` or
            reaches another computation.
        """
        if any(
            deduction_view_names(deduction)
            for deduction in self._items(surface.DeductionDecl)
            if isinstance(deduction, surface.DeductionDecl)
        ):
            return True
        guards = self._deduction_guard_closure()
        return any(
            name not in guards.guards
            or not (
                isinstance(parameter.type_expr, surface.QiecTypeName)
                and parameter.type_expr.name == "Int"
            )
            for name in guards.reached
            for parameter in guards.declarations[name].parameters
        )

    def _deduction_guard_closure(self) -> _GuardClosure:
        """The guards and views of the module's deductions, and what they reach.

        Returns
        -------
        _GuardClosure
            The names of the guards and of the computations the rules match
            views through, every computation one reaches through its calls
            (themselves included), and the declarations by name.
        """
        guards = frozenset(
            name
            for deduction in self._items(surface.DeductionDecl)
            if isinstance(deduction, surface.DeductionDecl)
            for name in deduction_guard_names(deduction)
            | deduction_view_names(deduction)
        )
        reached, declarations = self._written_closure(guards)
        return _GuardClosure(guards=guards, reached=reached, declarations=declarations)

    def _written_closure(
        self, roots: frozenset[str]
    ) -> tuple[frozenset[str], dict[str, surface.QiecComputationDecl]]:
        """The declared computations some names reach by the calls their source writes.

        Parameters
        ----------
        roots : frozenset of str
            The names; one the module declares no computation for reaches none.

        Returns
        -------
        tuple of frozenset of str and dict of str to QiecComputationDecl
            The computations reached, the roots included, and their
            declarations.
        """
        declarations = {
            item.name: item
            for item in self._items(surface.QiecComputationDecl)
            if isinstance(item, surface.QiecComputationDecl)
        }
        reached = set(roots & declarations.keys())
        pending = list(reached)
        while pending:
            for callee in written_callees(declarations[pending.pop()]):
                if callee in declarations and callee not in reached:
                    reached.add(callee)
                    pending.append(callee)
        return frozenset(reached), {name: declarations[name] for name in reached}

    def _declare_deduction_guard_operations(self) -> None:
        """Prepare the closed guard bodies before declaring guarded rules.

        Each guard's calls of non-recursive computations are inlined
        (`inline_guard_calls`), a call of a recursive computation stays when
        the size-change check proves it total, and the presentation carries
        the computations such a call reaches; the result is checked as a guard
        against the families declared so far, which include every
        deduction's item family when a guard reads one or calls a
        computation. In a checking program, a call of an abstract
        computation (a member of a module parameter) stays, and the guard
        is checked relative to it. A guard returns ``Bool``, and a
        computation a rule matches a view through returns any carrier.
        """
        closure = self._deduction_guard_closure()
        if not closure.guards:
            return
        views = {
            view.computation: ""
            if view.expression is None
            else f"rule {rule.name!r} computes `{_emit_object_expr(view.expression)}`: "
            for deduction in self._items(surface.DeductionDecl)
            if isinstance(deduction, surface.DeductionDecl)
            for rule in deduction.rules
            for view in rule.views
        }
        lowered = self._lower_guard_closure(closure)
        read = self._without_functions(lowered, closure)
        bodies = read.bodies
        by_id = {body.id: body for body in bodies}
        self._rule_callees = {
            body.id: body for body in bodies if body.name not in closure.guards
        }
        # A refusal names a computation as the source does.
        named = {
            identity: body.with_(name=read.sources.get(body.name, body.name))
            for identity, body in by_id.items()
        }
        self._abstract_guard_callees = {
            body.id: body for body in bodies if body.id in read.abstract
        }
        # Lowering a body may generate families (the selector of a `case`
        # without a motive), so the carriers are read after it.
        carriers = GuardCarriers.of(
            self.registry.families.values(), self.registry.constructors.values()
        )
        for body in bodies:
            if body.name not in closure.guards:
                continue
            try:
                guard = inline_guard_calls(body, named, self._abstract_guard_callees)
                total = {
                    item.id: item
                    for item in reached_callees(
                        guard, by_id, self._abstract_guard_callees
                    )
                }
                _check_guard_body(
                    guard,
                    carriers,
                    self._abstract_guard_callees,
                    total,
                    result=None if body.name in views else BOOL,
                )
                check_total_callees(
                    guard, total, carriers, self._abstract_guard_callees
                )
            except RuleError as error:
                self._fail(
                    closure.declarations[body.name],
                    f"{views.get(body.name, '')}{error}",
                    code=error.code or "qiec-deduction-rule-guard",
                )
            self._deduction_guard_bodies[body.name] = guard

    def _lower_guard_closure(
        self, closure: _GuardClosure
    ) -> tuple[NamedComputation, ...]:
        """Lower the guards and every computation they reach.

        A call may name a computation the source declares or an operation
        generated for a `syntax`, whose body may in turn call the declared
        class instances of the signature's constants.

        Parameters
        ----------
        closure : _GuardClosure
            The guards and the declared computations their source reaches.

        Returns
        -------
        tuple of NamedComputation
            The declared computations and then the generated ones, each once.

        Raises
        ------
        QiecDiagnosticError
            If a body is rejected.
        """
        _declare_term_operations(self)
        generated = {
            signature.id: structural.operations
            for structural in self._structural_signatures.values()
            if structural.operations is not None
            for signature in structural.operations.signatures.values()
        }
        bodies: dict[ComputationId, NamedComputation] = {}
        lowered: set[str] = set()

        def lower(names: frozenset[str]) -> tuple[NamedComputation, ...]:
            """Lower declared computations that are not lowered yet."""
            wanted = names - lowered
            if not wanted:
                return ()
            lowered.update(wanted)
            self._declare_computation_signatures(only=wanted)
            found = tuple(
                body
                for body in self._declare_computations(only=wanted)
                if body.id not in bodies
            )
            bodies.update((body.id, body) for body in found)
            for body in found:
                if body.name not in closure.guards:
                    self._guard_callee_bodies[body.name] = body
            return found

        self._lowering_rules = True
        try:
            roots = tuple(
                body for body in lower(closure.reached) if body.name in closure.guards
            )
            pending = list(bodies.values())
            while pending:
                for callee in sorted(called_computations(pending.pop().body), key=str):
                    operations = generated.get(callee)
                    if operations is None or callee in bodies:
                        continue
                    instances, _ = self._written_closure(operations.called_instances)
                    pending.extend(lower(instances))
                    bodies[callee] = operations.body(callee)
                    pending.append(bodies[callee])
        finally:
            self._lowering_rules = False
        # an operation reads some of the instances declared for its types, and a
        # name written as a value may be a local's
        reached = {body.id for body in roots}
        pending = list(roots)
        while pending:
            for callee in called_computations(pending.pop().body):
                if callee in bodies and callee not in reached:
                    reached.add(callee)
                    pending.append(bodies[callee])
        return tuple(body for body in bodies.values() if body.id in reached)

    def _without_functions(
        self, bodies: tuple[NamedComputation, ...], closure: _GuardClosure
    ) -> _RuleBodies:
        """The computations guards reach, with no function value left in them.

        A guard is decided on first-order values by readers that hold no
        closure, and its totality is proved from the calls its computations
        make. Of each computation a guard reaches that passes, takes or
        returns a function, the rules therefore call a copy of their own in
        first-order form (`quivers.qiec.elimination.eliminate`), where a call
        that passes a function calls its callee specialized to it, and each
        call an application would make is a call the proof reads. The
        computation itself stays as it is for the module's other callers.

        Parameters
        ----------
        bodies : tuple of NamedComputation
            The guards and every computation they reach, as lowered.
        closure : _GuardClosure
            Their declarations.

        Returns
        -------
        _RuleBodies
            What the rules evaluate. A computation that performs effects is
            left as it is, since no guard may reach one.

        Raises
        ------
        QiecDiagnosticError
            With code ``qiec-deduction-rule-guard`` if a computation has no
            first-order form.
        """
        stated = frozenset(self.source.syntax.abstract)
        abstract = frozenset(body.id for body in bodies if body.name in stated)
        higher = higher_order_computations(bodies)
        if not higher or any(body.type.effects.entries for body in bodies):
            return _RuleBodies(bodies=bodies, abstract=abstract)
        registry = self.registry
        copies: dict[ComputationId, tuple[ComputationId, str]] = {}
        written: dict[str, str] = {}
        for body in bodies:
            if body.id in higher and body.name not in closure.guards:
                name = member_name(body.name, RULE_FORM_MEMBER)
                copies[body.id] = (ComputationId.derive("rule-form", body.id), name)
                written[name] = body.name

        def redirected(original: object, node: object) -> object:
            """Call a copy where its original is called.

            Parameters
            ----------
            original : object
                The node before its children were rewritten.
            node : object
                The node after its children were rewritten.

            Returns
            -------
            object
                The call of the copy, or the incoming node.
            """
            if isinstance(node, Call) and node.callee in copies:
                callee, name = copies[node.callee]
                return node.with_(callee=callee, name=name)
            if isinstance(node, ApplyPure) and node.callee in copies:
                return node.with_(callee=copies[node.callee][0])
            return node

        read = tuple(
            rewrite(body, redirected)
            if body.id not in copies
            else rewrite(body, redirected).with_(
                id=copies[body.id][0], name=copies[body.id][1]
            )
            for body in bodies
        )
        families, constructors = reached_declarations(
            read[0],
            {item.type_constructor: item for item in registry.families.values()},
            registry.constructors,
            bodies=read[1:],
        )
        module = QiecModule(
            module=self.source.module_name,
            source_protocol=QVR_SOURCE_VERSION,
            index_sorts=tuple(self.index_sorts.values()),
            families=families,
            constructors=constructors,
            computations=read,
            checking=self.source.syntax.checking,
            abstract=tuple(
                copies[identity][0] if identity in copies else identity
                for identity in sorted(abstract)
            ),
        )
        try:
            translated = eliminate(module)
        except EliminationError as error:
            name = written.get(error.computation, error.computation)
            self._fail(
                closure.declarations.get(name, self.source.syntax),
                f"computation {name!r}, which a rule evaluates, {error.reason}",
                code="qiec-deduction-rule-guard",
            )
        blamed = closure.declarations[bodies[0].name]
        declared = {family.id for family in families}
        for family in translated.module.families:
            if family.id not in declared:
                self._register_generated(
                    family,
                    tuple(
                        constructor
                        for constructor in translated.module.constructors
                        if constructor.family == family.id
                    ),
                    blamed,
                )
        present = {body.id for body in bodies}
        made = tuple(
            body for body in translated.module.computations if body.id not in present
        )
        for body in made:
            signature = ComputationSignature(
                id=body.id,
                name=body.name,
                telescope=body.telescope,
                parameters=tuple(parameter.type for parameter in body.parameters),
                result=body.type.result,
                effects=body.type.effects,
            )
            self.registry.register_computation(signature)
            self.computation_signatures[body.name] = signature
        self._rule_forms = made
        self._abstract_rule_forms = tuple(
            identity
            for identity in translated.module.abstract
            if identity not in present
        )
        return _RuleBodies(
            bodies=translated.module.computations,
            sources={
                body.name: written.get(source, source)
                for body in made
                for source in (translated.source_name(body.name),)
            },
            abstract=frozenset(translated.module.abstract),
        )

    def _computation_id(self, name: str) -> ComputationId:
        """The identity of a computation of the program.

        A class instance at a builtin type, such as the ``String.eq`` a
        derived equality calls, is generated by the meta-phase library with
        the first declaration that needs it. No module declares it, so it
        belongs to the prelude and is one computation whichever module it is
        generated with. The declaration itself says so (`of_prelude`), so
        every program that holds it gives it this identity, however the
        program was put together.

        Parameters
        ----------
        name : str
            The computation's flat name.

        Returns
        -------
        ComputationId
            The identity in the module that declares the computation.
        """
        if name in self._prelude_instances:
            return self._prelude_instances[name]
        return ComputationId.owned(self.source.module_name, name, "computation", name)

    @cached_property
    def _prelude_instances(self) -> dict[str, ComputationId]:
        """The program's class instances at builtin types, with their identities."""
        return {
            statement.name: ComputationId.derive(PRELUDE, "computation", statement.name)
            for statement in self.source.syntax.statements
            if isinstance(statement, surface.QiecComputationDecl)
            and statement.of_prelude
        }

    def _law_result(
        self,
        declaration: surface.QiecComputationDecl,
        parameters: tuple[TypeExpr, ...],
        result: TypeExpr,
    ) -> TypeExpr:
        """Resolve the implicit plate of a directly returned law.

        Parameters
        ----------
        declaration, parameters, result
            The source and its declared input and output types.

        Returns
        -------
        TypeExpr
            For a family applied directly to tensor parameters, the
            declared scalar law under the leading batch axes. Register
            the full type before checking callers, including forward calls.
            A signature without a body or a more complex computation can
            state the same type explicitly as ``(Sampleable[A])[Fin n]``.
        """
        body = declaration.body
        if sampled_element(result) is None or not isinstance(
            body, surface.QiecReturnComputation
        ):
            return result
        call = body.value
        if not isinstance(call, surface.LetExprCall):
            return result
        family = self.distribution_families.get(call.func)
        if family is None or family.compositional:
            return result
        actual = {
            p.name: t for p, t in zip(declaration.parameters, parameters, strict=True)
        }
        axes: tuple[IndexTerm, ...] = ()
        for spec, arg in zip(
            self._family_application_parameters(call, family), call.args, strict=True
        ):
            if not isinstance(arg, surface.LetExprVar) or arg.name not in actual:
                continue
            shape = tensor_shape(actual[arg.name])
            if shape is None or spec.constraint in ("structured", "numeric"):
                continue
            count = len(shape[1]) - spec.rank
            if count > len(axes):
                axes = tuple(shape[1][:count])
        return tensor_type(result, axes) if axes else result

    def _declare_computation_signatures(
        self, *, only: frozenset[str] | None = None
    ) -> None:
        """Collect every computation signature before any body is lowered.

        This is what makes a forward call ordinary. A body may call a
        computation declared below it, and two computations may call each
        other, because the table is complete before the first body is
        read.

        Raises
        ------
        QiecDiagnosticError
            If two computations share a name, if a parameter name
            repeats, or if a declared type or row is ill-formed.
        """
        seen: set[str] = set()
        for declaration in cast(
            tuple[surface.QiecComputationDecl, ...],
            self._items(surface.QiecComputationDecl),
        ):
            if declaration.name in seen:
                self._fail(
                    declaration,
                    f"duplicate computation {declaration.name!r}",
                    code="qiec-duplicate",
                )
            seen.add(declaration.name)
            if only is not None and declaration.name not in only:
                continue
            if (
                declaration.name in self._deduction_guard_bodies
                or declaration.name in self._guard_callee_bodies
            ):
                continue
            telescope = self._computation_telescope(declaration)
            self._arrow_row_path = ("computations", declaration.name, "effects")
            parameters = tuple(
                self._lower_type(parameter.type_expr, telescope)
                for parameter in declaration.parameters
            )
            signature = ComputationSignature(
                id=self._computation_id(declaration.name),
                name=declaration.name,
                telescope=telescope,
                parameters=parameters,
                result=self._law_result(
                    declaration,
                    parameters,
                    self._lower_type(declaration.result_type, telescope),
                ),
                effects=self._lower_row(
                    declaration.effects,
                    ("computations", declaration.name, "effects"),
                ),
                predicates=self._lower_row_predicates(declaration.binders, telescope),
            )
            try:
                self.registry.register_computation(signature)
            except (KernelError, TypeError, ValueError, dx.ValidationError) as error:
                self._fail_kernel(declaration, error, fallback="qiec-route")
            self.computation_signatures[declaration.name] = signature

    def _adopt_generated_families(
        self, computation: NamedComputation, declaration: surface.QiecComputationDecl
    ) -> None:
        """Declare the generated families a reused prechecked body refers to.

        Lowering a body may generate families, such as the selector of a
        match. A body reused from the prechecked module was not lowered
        here, so the families it refers to that this module has not
        declared are taken from the prechecked module.

        Parameters
        ----------
        computation : NamedComputation
            The reused computation.
        declaration : surface.QiecComputationDecl
            Its declaration, blamed if the kernel rejects a family.
        """
        source = self.source.prechecked
        if source is None:
            return
        constructors = {item.id: item for item in source.constructors}
        families = {item.id: item for item in source.families}
        pending: list[object] = [computation.body]
        while pending:
            node = pending.pop()
            if isinstance(node, ConstructorId):
                constructor = constructors.get(node)
                if constructor is None or constructor.family in self.registry.families:
                    continue
                family = families[constructor.family]
                self._register_generated(
                    family,
                    tuple(constructors[identity] for identity in family.constructors),
                    declaration,
                )
            elif isinstance(node, tuple):
                pending.extend(node)
            elif isinstance(node, QiecModel):
                pending.extend(
                    getattr(node, name) for name in type(node).__field_specs__
                )

    def _declare_computations(
        self, *, only: frozenset[str] | None = None
    ) -> tuple[NamedComputation, ...]:
        """Lower every computation body against its declared signature.

        Returns
        -------
        tuple[NamedComputation, ...]
            The lowered computations, in source order. Their signatures
            were registered in an earlier pass, so a body calling one
            declared later resolves here.

        Raises
        ------
        QiecDiagnosticError
            If a body fails to check, or its inferred type does not
            conform to the declared one.
        """
        declarations = cast(
            tuple[surface.QiecComputationDecl, ...],
            self._items(surface.QiecComputationDecl),
        )
        seen: set[str] = set()
        computations: list[NamedComputation] = []
        for declaration in declarations:
            if declaration.name in seen:
                self._fail(
                    declaration,
                    f"duplicate computation {declaration.name!r}",
                    code="qiec-duplicate",
                )
            seen.add(declaration.name)
            if only is not None and declaration.name not in only:
                continue
            cached = self._deduction_guard_bodies.get(
                declaration.name
            ) or self._guard_callee_bodies.get(declaration.name)
            if cached is not None:
                computations.append(cached)
                continue
            prechecked = self._prechecked.get(declaration.name)
            if prechecked is not None and prechecked.origin.with_(
                file=self.source.file_path
            ) == self._origin(
                declaration, ("computations", declaration.name), "computation"
            ):
                self._adopt_generated_families(prechecked, declaration)
                computations.append(prechecked)
                continue
            if self._is_generic(declaration):
                continue
            computations.append(self._declared_or_imported_computation(declaration))
        for closure, bodies in self._lowered_bodies.items():
            held_bodies().keep(closure, bodies)
        self._lowered_bodies.clear()
        return (*computations, *self._generic_computations())

    @cached_property
    def _imported_bodies(self) -> ImportedBodies:
        """The keys of the program's imported computations.

        The context is what the lowering of a body reads of the program besides
        its statements. Whether the program is a checking program is not among
        it: that decides what is asked of the finished module. So a checking
        program and the program that runs share the bodies of a module that
        neither abstracts, specializes, nor bounds anything for.
        """
        syntax = self.source.syntax
        return ImportedBodies(
            self.source.imported,
            syntax.statements,
            root=self.source.module_name,
            file=self.source.file_path,
            context={
                "protocol": QVR_SOURCE_VERSION,
                "abstract": list(syntax.abstract),
                "specialized": list(syntax.specialized),
                "bounds": canonical_syntax(syntax.bounds),
                "programs": self.source.elaborate_programs,
            },
        )

    def _declared_or_imported_computation(
        self, declaration: surface.QiecComputationDecl
    ) -> NamedComputation:
        """One declared computation, lowered here or for an earlier program.

        An imported computation whose module and all it can reach are as
        they were when another program lowered it has the body it had there
        (`quivers.dsl._imported_bodies`), with this program's source
        positions. A body is held for other programs only when its source
        positions are all in those modules and its lowering left nothing in
        the elaborator but the families it generated, which are held with it. The module's independent recheck checks a held body as it checks any.

        Parameters
        ----------
        declaration : surface.QiecComputationDecl
            The declaration.

        Returns
        -------
        NamedComputation
            The checked computation.

        Raises
        ------
        QiecDiagnosticError
            If the body fails to check, or its inferred type does not
            conform to the declared one.
        """
        name = declaration.name
        telescope = self._computation_telescope(declaration)
        # A compilation's own distribution contracts are in no module's digest.
        found = (
            None
            if self.source.distribution_families
            else self._imported_bodies.find(name)
        )
        if found is None:
            return self._lower_declared_computation(declaration, name, telescope)
        closure, place = found
        held = held_bodies().bodies(closure).get(name)
        placed = (
            None
            if held is None or not all(map(self._declares, held.references))
            else held.at(place)
        )
        if held is not None and placed is not None:
            for family, constructors in held.families:
                self._register_generated(family, constructors, declaration)
            return placed
        before = self._lowering_state()
        generated = len(self._generated_families)
        computation = self._lower_declared_computation(declaration, name, telescope)
        if self._lowering_state() == before and not holes_in(computation.body):
            families = {
                family.id: (family, constructors)
                for family, constructors in self._generated_families[generated:]
            }
            body = LoweredBody.lowered(
                computation,
                tuple(families.values()),
                place,
                self._declares,
            )
            if body is not None:
                self._lowered_bodies.setdefault(closure, {})[name] = body
        return computation

    def _declares(self, identity: StableId) -> bool:
        """Whether the program has a declaration of an identity.

        Parameters
        ----------
        identity : StableId
            The identity.

        Returns
        -------
        bool
            True for one of a table of the registry, of an effect instance
            of the module, or of a family's type. The registry's table of
            types holds those met so far, so it does not say which the
            program declares.
        """
        if isinstance(identity, EffectInstanceId):
            return any(
                instance.entry.instance == identity
                for instance in self.instances.values()
            )
        registry = self.registry
        if isinstance(identity, TypeId):
            return any(
                family.type_constructor.id == identity
                for family in registry.families.values()
            )
        return any(
            identity in table
            for table in (
                registry.computations,
                registry.families,
                registry.constructors,
                registry.operations,
                registry.effects,
                registry.handlers,
            )
        )

    def _lowering_state(self) -> dict[str, HeldValue | int]:
        """What a body's lowering can leave behind for the rest of the program.

        Returns
        -------
        dict[str, HeldValue or int]
            Every attribute of the elaborator but those of `_BODY_LOCAL_STATE`,
            a table by its size, since a lowering only ever adds to one.
        """
        return {
            name: len(value)
            if isinstance(value, dict | list | set | ScopedNames)
            else value
            for name, value in vars(self).items()
            if name not in _BODY_LOCAL_STATE
        }

    def _lower_declared_computation(
        self,
        declaration: surface.QiecComputationDecl,
        name: str,
        telescope: Telescope,
    ) -> NamedComputation:
        """Lower one declared computation against its signature.

        Parameters
        ----------
        declaration : surface.QiecComputationDecl
            The declaration.
        name : str
            The computation's name: the declared one, or the name of an
            instance of a computation generic over the labels of its rows.
        telescope : Telescope
            The static binders the computation keeps.

        Returns
        -------
        NamedComputation
            The checked computation.

        Raises
        ------
        QiecDiagnosticError
            If the body fails to check, or its inferred type does not
            conform to the declared one.
        """
        parameter_names: set[str] = set()
        static_names = {binder.name for binder in telescope}
        for parameter in declaration.parameters:
            if parameter.name in parameter_names:
                self._fail(
                    parameter,
                    f"duplicate parameter {parameter.name!r} in computation "
                    f"{declaration.name!r}",
                    code="qiec-duplicate",
                )
            if parameter.name in static_names:
                self._fail(
                    parameter,
                    f"computation {declaration.name!r} reuses static name "
                    f"{parameter.name!r} as a parameter",
                    code="qiec-duplicate",
                )
            parameter_names.add(parameter.name)
        self._arrow_row_path = ("computations", name, "effects")
        parameters = tuple(
            Local(
                name=parameter.name,
                type=self._lower_type(parameter.type_expr, telescope),
            )
            for parameter in declaration.parameters
        )
        predicates = self._lower_row_predicates(declaration.binders, telescope)
        signature = self.computation_signatures.get(name)
        result_type = (
            signature.result
            if signature is not None
            else self._lower_type(declaration.result_type, telescope)
        )
        context = CheckContext(locals=parameters).with_rows(
            row_theory(
                (*(parameter.type for parameter in parameters), result_type),
                predicates,
            )
        )
        path = ("computations", name, "body")
        enclosing = self._expected_result
        judged = self._cases_decided
        self._expected_result = result_type
        self._cases_decided = declaration.name in self.source.syntax.specialized
        try:
            with self._own_names(declaration):
                body = self._lower_computation_body(
                    declaration, telescope, context, path
                )
        finally:
            self._expected_result = enclosing
            self._cases_decided = judged
        computation = NamedComputation(
            id=self._computation_id(name),
            name=name,
            telescope=telescope,
            parameters=parameters,
            body=body,
            type=ComputationType(
                effects=self._lower_row(
                    declaration.effects,
                    ("computations", name, "effects"),
                ),
                result=result_type,
            ),
            origin=self._origin(
                declaration,
                ("computations", name),
                "computation",
            ),
            predicates=predicates,
        )
        try:
            body = tunnel_body(computation.type, parameters, body)
        except KernelError as error:
            self._fail_kernel(declaration.body, error, fallback="qiec-tunnel")
        computation = computation.with_(body=body)
        try:
            actual = infer_computation(body, self.registry, context)
        except (KernelError, TypeError, ValueError, dx.ValidationError) as error:
            self._fail_kernel(declaration.body, error, fallback="qiec-kind")
        if actual.result != computation.type.result:
            self._fail(
                declaration,
                phrase(
                    "computation body returns ",
                    mention_type(actual.result),
                    ", expected ",
                    mention_type(computation.type.result),
                    *permuted_axes_note(actual.result, computation.type.result),
                ),
                code="qiec-type",
                expected=computation.type.result,
                actual=actual.result,
            )
        if name in self._row_bounded and _strict_closed_subrow(
            actual.effects, computation.type.effects
        ):
            return _WeakenedComputation(
                id=computation.id,
                name=computation.name,
                telescope=computation.telescope,
                parameters=computation.parameters,
                body=computation.body,
                type=computation.type,
                origin=computation.origin,
                predicates=computation.predicates,
                body_effects=actual.effects,
            )
        if not computation_type_conforms(
            actual, computation.type
        ) and not self._elaborated_later(actual, computation.type):
            self._fail(
                declaration,
                phrase(
                    "computation body has effect row ",
                    mention_row(actual.effects, self.registry.instance_names),
                    ", not declared row ",
                    mention_row(computation.type.effects, self.registry.instance_names),
                ),
                code="qiec-row",
            )
        return computation

    def _lower_telescope(
        self,
        binders: tuple[surface.QiecBinder, ...],
        *,
        refinable: bool = False,
    ) -> Telescope:
        """Lower a source telescope into kernel binders.

        Parameters
        ----------
        binders : tuple
            The authored binders.

        Returns
        -------
        Telescope
            The lowered binders, in order.

        Raises
        ------
        QiecDiagnosticError
            If a binder is malformed or its sort is unknown.
        """
        lowered: list[TelescopeBinder] = []
        seen: set[str] = set()
        for binder in binders:
            if isinstance(binder, QiecRowPredicate):
                continue
            name = cast(str, binder.name)
            if name in seen:
                self._fail(
                    binder,
                    f"duplicate telescope binder {name!r}",
                    code="qiec-duplicate",
                )
            seen.add(name)
            if isinstance(binder, surface.QiecTypeBinder):
                kind = (
                    TYPE
                    if isinstance(binder.binder_kind, surface.QiecTypeKind)
                    else DATA_ROW
                    if isinstance(binder.binder_kind, QiecRowKind)
                    else EFFECT
                )
                lowered.append(TypeBinder(name=name, kind=kind, refinable=refinable))
            elif isinstance(binder, surface.QiecIndexBinder):
                lowered.append(
                    IndexBinder(
                        name=name,
                        sort=self._lower_sort(binder.sort),
                        refinable=refinable,
                    )
                )
            elif isinstance(binder, surface.QiecEffectBinder):
                lowered.append(EffectBinder(name=name, refinable=refinable))
            else:  # pragma: no cover - closed source union
                raise InternalInvariantError("unknown telescope binder")
        return tuple(lowered)

    def _declared_objects(self) -> dict[str, ObjectInfo]:
        """The size of every object the module declares, read once.

        Returns
        -------
        dict[str, ObjectInfo]
            Each object's shape by name: a finite object's size is a
            number, or, for ``FinSet _``, the index variable of its name.
        """
        if self._declared_object_table is None:
            self._declared_object_table = _object_table(self.source.syntax.statements)
        return self._declared_object_table

    def _computation_telescope(
        self, declaration: surface.QiecComputationDecl
    ) -> Telescope:
        """A define's static binders, with one per open object it names.

        An object declared ``FinSet _`` has no size of its own; a define
        whose parameter, result, or effect types name it as an extent
        (``Fin Message``) is generic in that size, so the object's name
        becomes a ``Nat`` binder of the define, after the declared ones
        and in the order of first use. A call infers it from its
        operands' shapes and a run reads it off its arguments, as any
        static extent; a declared binder of the same name shadows the
        object.

        Parameters
        ----------
        declaration : surface.QiecComputationDecl
            The define.

        Returns
        -------
        Telescope
            The declared binders, then the open objects' binders.
        """
        telescope = self._lower_telescope(declaration.binders)
        bound = {binder.name for binder in telescope}
        objects = self._declared_objects()
        opened: list[str] = []
        signature = (
            *(parameter.type_expr for parameter in declaration.parameters),
            declaration.result_type,
            declaration.effects,
        )
        for node in _source_order_nodes(signature):
            if not isinstance(node, surface.QiecIndexName):
                continue
            name = node.name
            info = objects.get(name)
            if (
                name in bound
                or name in opened
                or info is None
                or not info.finite
                or not isinstance(info.extent, IndexVariable)
            ):
                continue
            opened.append(name)
        return (*telescope, *(IndexBinder(name=name, sort=NAT) for name in opened))

    def _lower_sort(self, sort: surface.QiecIndexSort) -> IndexSort:
        """Lower an authored index sort.

        Parameters
        ----------
        sort : object
            The authored sort.

        Returns
        -------
        IndexSort
            The lowered sort.

        Raises
        ------
        QiecDiagnosticError
            If the sort is unknown, or bounds the free variables of a term
            outside a deduction rule.
        """
        if isinstance(sort, surface.QiecNatSort):
            return self.index_sorts.get("Nat", NAT)
        if isinstance(sort, surface.QiecShapeSort):
            return ShapeSort(rank=sort.rank)
        if isinstance(sort, surface.QiecContextSort):
            return ContextSort(signature=sort.signature)
        if isinstance(sort, surface.QiecUserIndexSort):
            if sort.scopes:
                self._fail(
                    sort,
                    f"the sort {sort.name}[{', '.join(sort.scopes)}] bounds the free variables "
                    "of a term, which only a binder of a deduction rule does",
                    code="qiec-index",
                )
            resolved = self.index_sorts.get(sort.name)
            if resolved is None:
                self._fail(sort, f"unknown index sort {sort.name!r}", code="qiec-index")
            return resolved
        self._fail(sort, "unknown index sort", code="qiec-index")

    @in_own_module
    def _lower_type(
        self,
        authored: surface.QiecTypeExpr,
        scope: Telescope,
        static_bindings: Mapping[str, StaticArgument] | None = None,
    ) -> TypeExpr:
        """Lower an authored type expression.

        Parameters
        ----------
        authored : object
            The authored type expression.
        scope : Telescope
            Static binders in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.

        Returns
        -------
        TypeExpr
            The lowered type.

        Raises
        ------
        QiecDiagnosticError
            If the type is malformed, or names an unknown constructor or an unbound variable.
        """
        static_bindings = self._with_instance(static_bindings)
        if isinstance(authored, QiecTypeHole):
            return self._lower_type_hole(authored, scope, static_bindings)
        tensor = self._lower_axis_type(authored, scope, static_bindings)
        if tensor is not None:
            return tensor
        rows = self._lower_row_type(authored, scope, static_bindings)
        if rows is not None:
            return rows
        if isinstance(authored, surface.QiecTypeName):
            bound = (static_bindings or {}).get(authored.name)
            if bound is not None:
                if isinstance(
                    bound,
                    TypeVariable
                    | TypeApplication
                    | FunctionType
                    | EqualityType
                    | RecordType
                    | VariantType,
                ):
                    return bound
                # an enumerated object whose size is bound as an extent is
                # still the type of its symbols
                if not self._types_its_elements(authored.name):
                    self._fail(
                        authored,
                        f"static binder {authored.name!r} is not a type",
                        code="qiec-kind",
                    )
            binder = next(
                (
                    item
                    for item in reversed(scope)
                    if isinstance(item, TypeBinder) and item.name == authored.name
                ),
                None,
            )
            if binder is not None:
                return TypeVariable(name=binder.name, kind=binder.kind)
            primitive = (
                LOG_WEIGHT
                if authored.name == "LogWeight"
                else SCALAR_TYPES.get(authored.name)
            )
            if primitive is not None:
                return primitive
            elements = self._product_elements(authored.name)
            if elements is not None:
                return self._compound_axis_type(elements, scope, static_bindings)
            family = self.families.get(authored.name) or symbol_family(
                self, authored.name
            )
            if family is not None and not (*family.parameters, *family.indices):
                return TypeApplication(constructor=family.type_constructor)
            if authored.name in BUILTIN_TYPE_CONSTRUCTORS:
                self._fail(
                    authored,
                    f"builtin type {authored.name!r} takes arguments",
                    code="qiec-kind",
                )
            infinite = infinite_index_sort(self, authored.name)
            if infinite is not None:
                self._fail(authored, infinite, code="qiec-kind")
            forward = self._forward_type(authored)
            if forward is not None:
                return forward
            self._fail(
                authored,
                f"unknown or unsaturated type {authored.name!r}",
                code="qiec-unbound",
            )
        if isinstance(authored, surface.QiecTypeApplication):
            builtin = BUILTIN_TYPE_CONSTRUCTORS.get(authored.constructor)
            if builtin is not None and authored.constructor not in self.families:
                return self._lower_builtin_type(
                    authored, builtin, scope, static_bindings
                )
            family = self.families.get(authored.constructor)
            if family is None:
                self._fail(
                    authored,
                    f"unknown indexed family {authored.constructor!r}",
                    code="qiec-unbound",
                )
            static_indices = tuple(
                binder for binder in family.indices if isinstance(binder, TypeBinder)
            )
            index_binders = tuple(
                binder for binder in family.indices if isinstance(binder, IndexBinder)
            )
            if len(static_indices) + len(index_binders) != len(family.indices):
                self._fail(
                    authored,
                    "family indices must use type or index binders",
                    code="qiec-index",
                )
            static_binders = (*family.parameters, *static_indices)
            if len(authored.static_arguments) != len(static_binders):
                description = (
                    "static arguments" if static_indices else "static parameters"
                )
                self._fail(
                    authored,
                    f"family {family.name!r} expects {len(static_binders)} {description}",
                    code="qiec-kind",
                )
            if len(authored.indices) != len(index_binders):
                self._fail(
                    authored,
                    f"family {family.name!r} expects {len(index_binders)} indices",
                    code="qiec-index",
                )
            statics = tuple(
                self._lower_static_argument(argument, binder, scope, static_bindings)
                for argument, binder in zip(
                    authored.static_arguments, static_binders, strict=True
                )
            )
            parameters = statics[: len(family.parameters)]
            type_arguments = iter(statics[len(family.parameters) :])
            index_arguments = iter(authored.indices)
            indices = tuple(
                self._lower_index(
                    next(index_arguments), binder.sort, scope, static_bindings
                )
                if isinstance(binder, IndexBinder)
                else next(type_arguments)
                for binder in family.indices
            )
            return TypeApplication(
                constructor=family.type_constructor, arguments=(*parameters, *indices)
            )
        if isinstance(authored, surface.QiecProductType):
            return product_type(
                *(
                    self._lower_type(item, scope, static_bindings)
                    for item in authored.components
                )
            )
        if isinstance(authored, surface.QiecSumType):
            summands: list[TypeExpr] = []
            for item in authored.summands:
                if isinstance(item, surface.QiecIndexLiteral):
                    self._fail(
                        item,
                        f"the size {item.value} is not a type; a summand of "
                        f"{item.value} positions is written `Fin {item.value}`",
                        code="qiec-kind",
                    )
                summands.append(self._lower_type(item, scope, static_bindings))
            return sum_type(*summands)
        raise InternalInvariantError("unknown type expression")

    def _effect(self, name: str) -> EffectDef | None:
        """Resolve an effect interface by name, admitting the prelude's.

        A module refers to ``Random``, ``Score``, ``State``, ``Abort``,
        ``Choose``, or ``Weight`` without declaring it; the prelude's
        interface then joins the module's effects under the prelude's own
        identity, which is what lets the prelude handlers serve it. A
        module declaration of the same name takes precedence.

        Parameters
        ----------
        name : str
            The interface's source name.

        Returns
        -------
        EffectDef or None
            The module's or the prelude's interface, or ``None`` when
            neither declares the name.
        """
        definition = self.effects.get(name)
        if definition is not None:
            return definition
        if name not in _PRELUDE_EFFECTS:
            return None
        return self._prelude_effect(name)

    def _prelude_effect(self, name: str) -> EffectDef:
        """The prelude's interface of a name, joined to the module's effects.

        The compiler names a prelude interface this way where it means the
        prelude's, such as the ``Random`` and ``Score`` of a program's
        canonical instances or an interface imported code names, whatever
        the root module declares.

        Parameters
        ----------
        name : str
            The prelude interface's name.

        Returns
        -------
        EffectDef
            The prelude's interface, registered with the kernel.

        Raises
        ------
        KeyError
            If the prelude has no interface of the name.
        QiecDiagnosticError
            If the module declares an interface of the same name: a
            checked module holds one interface per name, so the two cannot
            both be used.
        """
        prelude = _PRELUDE_EFFECTS[name]
        declared = self.effects.declared(name)
        if declared is None:
            self.effects[name] = prelude
        elif declared.ref.id != prelude.ref.id:
            declaration = next(
                item
                for item in cast(
                    tuple[surface.QiecEffectDecl, ...],
                    self._items(surface.QiecEffectDecl),
                )
                if item.name == name
            )
            self._fail(
                declaration,
                f"effect {name!r} shares its name with the prelude interface, "
                "which an imported module or a program uses; a module holds "
                "one interface per name, so rename this one",
                code="qiec-duplicate",
            )
        if prelude.ref.id not in self.registry.effects:
            self.registry.register_effect(prelude)
        return prelude

    def _lower_builtin_type(
        self,
        authored: surface.QiecTypeApplication,
        constructor: TypeConstructorRef,
        scope: Telescope,
        static_bindings: Mapping[str, StaticArgument] | None,
    ) -> TypeApplication:
        """Lower an application of a canonical builtin type constructor.

        Parameters
        ----------
        authored : surface.QiecTypeApplication
            The application, such as ``Sampleable[Real]`` or
            ``Real[Fin 3]``.
        constructor : TypeConstructorRef
            The builtin constructor named.
        scope : Telescope
            Static binders in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.

        Returns
        -------
        TypeApplication
            The application at the constructor's telescope.

        Raises
        ------
        QiecDiagnosticError
            If the argument counts do not match the constructor's
            telescope.
        """
        type_binders = tuple(
            binder for binder in constructor.telescope if isinstance(binder, TypeBinder)
        )
        index_binders = tuple(
            binder
            for binder in constructor.telescope
            if isinstance(binder, IndexBinder)
        )
        if len(authored.static_arguments) != len(type_binders):
            self._fail(
                authored,
                f"builtin type {constructor.name!r} expects {len(type_binders)} "
                "static arguments",
                code="qiec-kind",
            )
        if len(authored.indices) != len(index_binders):
            self._fail(
                authored,
                f"builtin type {constructor.name!r} expects {len(index_binders)} "
                "indices",
                code="qiec-index",
            )
        parameters = tuple(
            self._lower_static_argument(argument, binder, scope, static_bindings)
            for argument, binder in zip(
                authored.static_arguments, type_binders, strict=True
            )
        )
        indices = tuple(
            self._lower_index(argument, binder.sort, scope, static_bindings)
            for argument, binder in zip(authored.indices, index_binders, strict=True)
        )
        return TypeApplication(
            constructor=constructor, arguments=(*parameters, *indices)
        )

    def _lower_static_argument(
        self,
        authored: surface.QiecStaticArgument,
        binder: TelescopeBinder,
        scope: Telescope,
        static_bindings: Mapping[str, StaticArgument] | None = None,
    ) -> StaticArgument:
        """Lower one static argument against the binder it instantiates.

        Parameters
        ----------
        authored : surface.QiecStaticArgument
            The authored argument: type syntax, or an index literal.
        binder : TelescopeBinder
            The binder it instantiates, which fixes the namespace expected.
        scope : Telescope
            Static binders in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.

        Returns
        -------
        StaticArgument
            The lowered argument.

        Raises
        ------
        QiecDiagnosticError
            If the argument is of the wrong namespace for the binder, or is itself malformed.
        """
        static_bindings = self._with_instance(static_bindings)
        if isinstance(authored, surface.QiecIndexLiteral):
            if not isinstance(binder, IndexBinder):
                self._fail(
                    authored,
                    f"index literal {authored.value} fills the {binder.name!r} "
                    "binder, which takes a type or an effect",
                    code="qiec-kind",
                )
            return self._lower_index(authored, binder.sort, scope, static_bindings)
        if isinstance(binder, TypeBinder) and binder.kind == DATA_ROW:
            return self._lower_row_argument(authored, scope, static_bindings)
        if isinstance(binder, TypeBinder):
            return self._lower_type(authored, scope, static_bindings)
        if isinstance(binder, IndexBinder):
            return self._lower_index(
                self._type_syntax_as_index(authored),
                binder.sort,
                scope,
                static_bindings,
            )
        if isinstance(authored, surface.QiecTypeApplication):
            if authored.indices:
                self._fail(
                    authored,
                    "effect applications cannot carry family indices",
                    code="qiec-kind",
                )
            return self._lower_effect_ref(
                surface.QiecEffectRef(
                    name=authored.constructor,
                    arguments=authored.static_arguments,
                    line=authored.line,
                    col=authored.col,
                ),
                scope,
                static_bindings,
            )
        if isinstance(authored, surface.QiecTypeName):
            bound = (static_bindings or {}).get(authored.name)
            if bound is not None:
                if isinstance(bound, EffectVariable | EffectRef):
                    return bound
                self._fail(
                    authored,
                    f"static binder {authored.name!r} is not an effect",
                    code="qiec-kind",
                )
            if any(
                isinstance(item, EffectBinder) and item.name == authored.name
                for item in scope
            ):
                return EffectVariable(name=authored.name)
            definition = self._effect(authored.name)
            if definition is not None and not definition.telescope:
                return definition.ref
        self._fail(
            authored,
            f"argument for effect binder {binder.name!r} is not an effect",
            code="qiec-kind",
        )

    def _type_syntax_as_index(
        self, authored: surface.QiecStaticArgument
    ) -> surface.QiecIndexExpr:
        """Read a static argument in an index position.

        The surface writes a type application and an index application
        alike, so a name in an index position arrives as type syntax and
        is reinterpreted here rather than being rejected. A sum or product
        of sizes is the ``nat_add`` or ``nat_mul`` of its operands, nested
        as written, and a literal stays a literal.

        Parameters
        ----------
        authored : surface.QiecStaticArgument
            The argument to reinterpret.

        Returns
        -------
        surface.QiecIndexExpr
            The index.

        Raises
        ------
        QiecDiagnosticError
            If the argument is type syntax with no reading as a size.
        """
        if isinstance(
            authored,
            surface.QiecIndexLiteral | surface.QiecSumType | surface.QiecProductType,
        ):
            try:
                return static_as_index(authored)
            except StaticIndexError as error:
                self._fail(authored, str(error), code="qiec-index")
        if isinstance(authored, surface.QiecTypeName):
            return surface.QiecIndexName(
                name=authored.name, line=authored.line, col=authored.col
            )
        if isinstance(authored, surface.QiecTypeApplication):
            arguments = tuple(
                self._type_syntax_as_index(argument)
                for argument in authored.static_arguments
            )
            return surface.QiecIndexApplication(
                constructor=authored.constructor,
                arguments=(*arguments, *authored.indices),
                line=authored.line,
                col=authored.col,
            )
        self._fail(
            authored,
            "this static argument is not valid index syntax",
            code="qiec-index",
        )

    def _lower_index(
        self,
        authored: surface.QiecIndexExpr,
        expected: IndexSort,
        scope: Telescope,
        static_bindings: Mapping[str, StaticArgument] | None = None,
    ) -> IndexTerm:
        """Lower an authored index term.

        Parameters
        ----------
        authored : object
            The authored index.
        expected : IndexSort
            The sort the position requires.
        scope : Telescope
            Static binders in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.

        Returns
        -------
        IndexTerm
            The lowered index.

        Raises
        ------
        QiecDiagnosticError
            If the index is malformed, of the wrong sort, or names a constructor the sort does not declare.
        """
        if isinstance(authored, surface.QiecIndexName):
            bound = (static_bindings or {}).get(authored.name)
            if bound is not None:
                if isinstance(
                    bound,
                    IndexVariable
                    | IndexLiteral
                    | IndexConstructor
                    | IndexSum
                    | IndexProduct
                    | ShapeIndex,
                ):
                    if index_sort(bound) != expected:
                        self._fail(
                            authored,
                            f"index {authored.name!r} has the wrong sort",
                            code="qiec-index",
                        )
                    return bound
                self._fail(
                    authored,
                    f"static binder {authored.name!r} is not an index",
                    code="qiec-index",
                )
            binder = next(
                (
                    item
                    for item in reversed(scope)
                    if isinstance(item, IndexBinder) and item.name == authored.name
                ),
                None,
            )
            if binder is not None:
                if binder.sort != expected:
                    self._fail(
                        authored,
                        f"index {authored.name!r} has the wrong sort",
                        code="qiec-index",
                    )
                return IndexVariable(name=authored.name, sort=expected)
            if isinstance(expected, UserIndexSort):
                # a nullary constructor is written bare, or qualified by its
                # sort as the value it is in the sort's type is written
                member = split_member(authored.name)
                spelled = authored.name
                if member is not None and index_sort_named(self, member[0]) == expected:
                    spelled = member[1]
                try:
                    if expected.constructor_arity(spelled) == 0:
                        return IndexLiteral(value=spelled, sort=expected)
                except ValueError:
                    pass
            info = self._declared_objects().get(authored.name)
            if info is not None and info.finite and isinstance(expected, NatSort):
                # an object is an extent by its size
                if isinstance(info.extent, int):
                    return IndexLiteral(value=info.extent, sort=expected)
                if isinstance(info.extent, IndexVariable):
                    self._fail(
                        authored,
                        f"object {authored.name!r} is declared `FinSet _`, so its "
                        f"size is a static extent, which only a define's "
                        f"signature or a program binds; give the object a size "
                        f"or name it in the signature of the define using it",
                        code="qiec-index",
                    )
            self._fail(authored, f"unknown index {authored.name!r}", code="qiec-index")
        if isinstance(authored, surface.QiecIndexLiteral):
            try:
                return IndexLiteral(value=authored.value, sort=expected)
            except (TypeError, ValueError, dx.ValidationError) as error:
                self._fail_kernel(authored, error, fallback="qiec-index")
        if isinstance(authored, surface.QiecIndexApplication):
            size_operation = _SIZE_OPERATIONS.get(authored.constructor)
            if size_operation is not None and expected == NAT:
                if len(authored.arguments) != 2:
                    self._fail(
                        authored,
                        f"{authored.constructor} expects two Nat indices",
                        code="qiec-index",
                    )
                return size_operation(
                    *(
                        self._lower_index(argument, NAT, scope, static_bindings)
                        for argument in authored.arguments
                    )
                )
            if not isinstance(expected, UserIndexSort):
                self._fail(
                    authored,
                    "named index constructors require a user-defined index sort",
                    code="qiec-index",
                )
            try:
                fields = expected.argument_sorts(
                    authored.constructor, len(authored.arguments)
                )
            except ValueError as error:
                self._fail_kernel(authored, error, fallback="qiec-index")
            arguments = tuple(
                self._lower_index(argument, field, scope, static_bindings)
                for argument, field in zip(authored.arguments, fields, strict=True)
            )
            try:
                return IndexConstructor(
                    name=authored.constructor,
                    arguments=arguments,
                    sort=expected,
                )
            except (TypeError, ValueError, dx.ValidationError) as error:
                self._fail_kernel(authored, error, fallback="qiec-index")
        if isinstance(authored, surface.QiecShapeIndex):
            return ShapeIndex(
                dimensions=tuple(
                    self._lower_index(item, NAT, scope, static_bindings)
                    for item in authored.dimensions
                )
            )
        self._fail(authored, "unknown index expression", code="qiec-index")

    @in_own_module
    def _lower_effect_ref(
        self,
        authored: surface.QiecEffectRef,
        scope: Telescope,
        static_bindings: Mapping[str, StaticArgument] | None = None,
    ) -> EffectRef:
        """Lower an authored effect interface application.

        Parameters
        ----------
        authored : object
            The authored interface application.
        scope : Telescope
            Static binders in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.

        Returns
        -------
        EffectRef
            The lowered application.

        Raises
        ------
        QiecDiagnosticError
            If the interface is unknown, or its arguments do not saturate the telescope.
        """
        bound = (static_bindings or {}).get(authored.name)
        if isinstance(bound, EffectRef) and not authored.arguments:
            return bound
        definition = self._effect(authored.name)
        if definition is None:
            self._fail(
                authored,
                f"unknown effect interface {authored.name!r}",
                code="qiec-unbound",
            )
        if len(authored.arguments) != len(definition.telescope):
            self._fail(
                authored,
                f"effect {authored.name!r} expects {len(definition.telescope)} arguments",
                code="qiec-kind",
            )
        arguments = tuple(
            self._lower_static_argument(argument, binder, scope, static_bindings)
            for argument, binder in zip(
                authored.arguments, definition.telescope, strict=True
            )
        )
        try:
            return definition.apply(arguments)
        except (KernelError, TypeError, ValueError, dx.ValidationError) as error:
            self._fail_kernel(authored, error, fallback="qiec-kind")

    @in_own_module
    def _lower_row(
        self,
        authored: surface.QiecEffectRow,
        path: tuple[str | int, ...],
    ) -> EffectRow:
        """Lower an authored effect row.

        Parameters
        ----------
        authored : object
            The authored row.
        path : tuple[str | int, ...]
            Structural path, for the row variable's derived identity.

        Returns
        -------
        EffectRow
            The lowered row, with its open tail when it has one.

        Raises
        ------
        QiecDiagnosticError
            If an entry names an unknown instance, or the row repeats one.
        """
        entries: list[RowEntry] = []
        for item in authored.entries:
            instance = self.instances.get(item.instance)
            if instance is None:
                self._fail(
                    item,
                    f"unknown effect instance {item.instance!r}",
                    code="qiec-row",
                )
            entries.append(instance.entry)
        tail: RowVariable | None = None
        if authored.tail is not None:
            if len(set(authored.lacks)) != len(authored.lacks):
                self._fail(
                    authored,
                    "a row lacks constraint cannot repeat an instance",
                    code="qiec-row",
                )
            lacks_names = set(authored.lacks)
            explicit_names = {item.instance for item in authored.entries}
            missing = explicit_names - lacks_names
            if missing:
                self._fail(
                    authored,
                    "an open row tail must explicitly lack its entries: "
                    f"{sorted(missing)!r}",
                    code="qiec-row",
                )
            lacks: list[EffectInstanceId] = []
            for name in authored.lacks:
                instance = self.instances.get(name)
                if instance is None:
                    self._fail(
                        authored,
                        f"row lacks unknown instance {name!r}",
                        code="qiec-row",
                    )
                lacks.append(instance.entry.instance)
            try:
                tail = RowVariable(
                    name=authored.tail,
                    identity=RowVariableId.owned(
                        self.source.module_name,
                        declaration_of(path),
                        path,
                        authored.tail,
                    ),
                    lacks=tuple(lacks),
                )
            except (ValueError, dx.ValidationError) as error:
                self._fail(authored, str(error), code="qiec-row")
        try:
            return EffectRow(entries=tuple(entries), tail=tail)
        except (ValueError, dx.ValidationError) as error:
            self._fail(authored, str(error), code="qiec-row")

    def _lower_value_head(
        self,
        authored: surface.QiecValue,
        scope: Telescope,
        context: CheckContext,
        static_bindings: Mapping[str, StaticArgument] | None = None,
        path: tuple[str | int, ...] = (),
        expected: TypeExpr | None = None,
    ) -> Value:
        """Lower an authored value term.

        Parameters
        ----------
        authored : surface.QiecValue
            The authored value: a constructor application or a node of
            the shared pure-expression tree.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.
        path : tuple[str | int, ...]
            Structural path of the position, entering the provenance of
            primitive applications.
        expected : TypeExpr or None
            The type the position calls for, when the surrounding term
            fixes one. It types a ``site`` literal, whose element type
            is not written at the site, and lets an integral literal
            stand where a ``Real`` is expected.

        Returns
        -------
        Value
            The lowered value.

        Raises
        ------
        QiecDiagnosticError
            If the value names an unbound local, applies a constructor
            wrongly, applies an operator or builtin to operands of the
            wrong types, projects from a non-tuple, or uses an expression
            form QIEC values do not admit.
        """
        if isinstance(authored, surface.QiecConstructorValue):
            candidates = self._constructor_candidates(authored.constructor)
            kernel = TENSOR_KERNELS.get(authored.constructor)
            if kernel is not None and kernel.surface:
                declared = (
                    "constructor"
                    if candidates
                    else "computation"
                    if authored.constructor in self.computation_signatures
                    else "local"
                    if context.local_type(authored.constructor) is not None
                    else None
                )
                if declared is not None:
                    self._fail(
                        authored,
                        f"{authored.constructor!r} names both a declared {declared} "
                        f"and the tensor kernel {authored.constructor}, and a call "
                        f"with static arguments could be either; rename the "
                        f"{declared}",
                        code="qiec-index",
                    )
                return self._lower_kernel_application(
                    surface.LetExprCall(
                        func=authored.constructor,
                        args=authored.fields,
                        arg_names=authored.field_names,
                        line=authored.line,
                        col=authored.col,
                    ),
                    scope,
                    context,
                    static_bindings,
                    path,
                    statics=authored.static_arguments,
                )
            if not candidates and self._binds_statics(authored.constructor):
                family = self.distribution_families[authored.constructor]
                binders = family.effective_shape_signature.telescope
                if len(authored.static_arguments) != len(binders):
                    self._fail(
                        authored,
                        f"distribution {family.name!r} takes {len(binders)} static arguments",
                        code="qiec-distribution",
                    )
                sizes = tuple(
                    self._lower_index(
                        arg
                        if isinstance(arg, surface.QiecIndexLiteral)
                        else self._type_syntax_as_index(arg),
                        binder.sort,
                        scope,
                        static_bindings,
                    )
                    for arg, binder in zip(
                        authored.static_arguments, binders, strict=True
                    )
                )
                return self._lower_family_application(
                    surface.LetExprCall(
                        func=authored.constructor,
                        args=authored.fields,
                        arg_names=authored.field_names,
                        line=authored.line,
                        col=authored.col,
                    ),
                    scope,
                    context,
                    static_bindings,
                    path,
                    expected,
                    sizes=sizes,
                )
            if not candidates:
                self._fail(
                    authored,
                    f"unknown constructor {authored.constructor!r}",
                    code="qiec-index",
                )
            return self._lower_constructor_application(
                authored,
                authored.constructor,
                candidates,
                authored.static_arguments,
                authored.fields,
                scope,
                context,
                static_bindings,
                path,
                expected,
            )
        if isinstance(authored, surface.QiecAnnotatedValue):
            arrow = self._arrow_annotation(authored.type_expr)
            if arrow is not None:
                self._arrow_orientation(authored, context)
                value = self._lower_value(
                    authored.value, scope, context, static_bindings, path, arrow.tensor
                )
                actual = self._value_type(value, context, authored.value)
                if actual != arrow.tensor:
                    self._fail(
                        authored,
                        phrase(
                            f"Mor[{arrow.domain.name}, {arrow.codomain.name}] "
                            "expects a row-by-column table of type ",
                            mention_type(arrow.tensor),
                            ", got ",
                            mention_type(actual),
                        ),
                        code="qiec-arrow",
                        expected=arrow.tensor,
                        actual=actual,
                    )
                return value
            return self._lower_annotated_value(
                authored, scope, context, static_bindings, path, expected
            )
        if isinstance(authored, LetExprHole):
            return self._lower_hole_value(
                authored, scope, context, static_bindings, path, expected
            )
        if isinstance(authored, surface.LetExprVar):
            local = next(
                (
                    item
                    for item in reversed(context.locals)
                    if item.name == authored.name
                ),
                None,
            )
            if local is not None and local in self._readings:
                return self._readings[local]
            if local is None and self._names_static_size(
                authored.name, scope, static_bindings
            ):
                return self._extent_value(
                    self._lower_index(
                        surface.QiecIndexName(
                            name=authored.name, line=authored.line, col=authored.col
                        ),
                        NAT,
                        scope,
                        static_bindings,
                    ),
                    context,
                    (*path, authored.name),
                )
            sort = (
                None
                if local is not None
                else self._static_element_sort(authored.name, scope, static_bindings)
            )
            if sort is not None and not finite_index_sort(sort):
                self._fail(
                    authored,
                    f"the static {authored.name!r} is read as a value, and "
                    + str(infinite_index_sort(self, sort.name)),
                    code="qiec-kind",
                )
            if sort is not None and declare_index_sort_family(self, sort) is None:
                self._fail(
                    authored,
                    f"the static {authored.name!r} is read as a value, and the "
                    f"family {sort.name} declared here takes the name of the type "
                    f"of the elements of the index sort {sort.name}; rename one of "
                    "the two",
                    code="qiec-kind",
                )
            if sort is not None:
                return static_element(
                    self._lower_index(
                        surface.QiecIndexName(
                            name=authored.name, line=authored.line, col=authored.col
                        ),
                        sort,
                        scope,
                        static_bindings,
                    )
                )
            if local is None:
                candidates, synonym = self._value_name_candidates(authored.name)
                if candidates and synonym is not None:
                    self._fail(
                        authored,
                        f"{authored.name!r} is both a constructor and a pattern "
                        "synonym; rename the synonym",
                        code="qiec-ambiguous",
                    )
                if candidates:
                    return self._lower_constructor_application(
                        authored,
                        authored.name,
                        candidates,
                        None,
                        (),
                        scope,
                        context,
                        static_bindings,
                        path,
                        expected,
                    )
                if synonym is not None:
                    return self._lower_synonym_value(
                        authored,
                        synonym,
                        (),
                        scope,
                        context,
                        static_bindings,
                        path,
                        expected,
                    )
                symbol = expected_symbol(self, authored.name, expected)
                if symbol is not None:
                    return self._lower_constructor_application(
                        authored,
                        symbol.name,
                        (symbol,),
                        None,
                        (),
                        scope,
                        context,
                        static_bindings,
                        path,
                        expected,
                    )
                missing = unknown_symbol(self, authored.name)
                if missing is not None:
                    self._fail(authored, missing, code="qiec-unbound")
                self._fail(
                    authored, f"unbound local {authored.name!r}", code="qiec-unbound"
                )
            return Var(local=local)
        if isinstance(authored, surface.LetExprLiteral):
            if authored.integral and expected != REAL:
                return LiteralValue(value=int(authored.value), type=INT)
            return LiteralValue(value=authored.value, type=REAL)
        if isinstance(authored, surface.LetExprImaginary):
            return self._primitive(
                "complex",
                (
                    LiteralValue(value=0.0, type=REAL),
                    LiteralValue(value=authored.value, type=REAL),
                ),
                authored,
                path,
            )
        if isinstance(authored, surface.LetExprBool):
            return LiteralValue(value=authored.value, type=BOOL)
        if isinstance(authored, surface.LetExprUnit):
            return LiteralValue(value=None, type=UNIT)
        if isinstance(authored, surface.LetExprString):
            return LiteralValue(value=authored.value, type=STRING)
        if isinstance(authored, surface.LetExprUnaryOp):
            operand = self._lower_value(
                authored.operand, scope, context, static_bindings, (*path, "operand")
            )
            if authored.op == "-" and isinstance(operand, LiteralValue):
                if operand.type == INT:
                    return LiteralValue(value=-cast(int, operand.value), type=INT)
                if operand.type == REAL:
                    return LiteralValue(value=-cast(float, operand.value), type=REAL)
            operand_type = self._value_type(operand, context, authored)
            element, shape = self._broadcast_element(
                authored, authored.op, (operand_type,)
            )
            if authored.op == "-":
                name = self._numeric_primitive(authored, "-", element, NEGATIONS)
            else:
                if element != BOOL:
                    self._fail(
                        authored,
                        phrase(
                            "operand of `not` has type ",
                            mention_type(operand_type),
                            "; `not` takes Bool",
                        ),
                        code="qiec-primitive",
                        operand=operand_type,
                    )
                name = "not"
            return self._primitive(name, (operand,), authored, path, shape)
        if isinstance(authored, surface.LetExprBinOp):
            left = self._lower_value(
                authored.left, scope, context, static_bindings, (*path, "left")
            )
            right = self._lower_value(
                authored.right, scope, context, static_bindings, (*path, "right")
            )
            left_type = self._value_type(left, context, authored.left)
            right_type = self._value_type(right, context, authored.right)
            if authored.op in ("==", "!="):
                left, left_type = self._literal_at_position_type(
                    authored.left, left, left_type, right_type, context
                )
                right, right_type = self._literal_at_position_type(
                    authored.right, right, right_type, left_type, context
                )
            left, left_type = self._promoted(
                left, left_type, right_type, authored, (*path, "left")
            )
            right, right_type = self._promoted(
                right, right_type, left_type, authored, (*path, "right")
            )
            element, shape = self._broadcast_element(
                authored, authored.op, (left_type, right_type)
            )
            if (
                authored.op in ("==", "!=")
                and context.converts(left_type, UNIT)
                and context.converts(right_type, UNIT)
            ):
                # Unit has one value, so its two operands, which are pure,
                # are always equal.
                return LiteralValue(value=authored.op == "==", type=BOOL)
            if (
                authored.op in ("==", "!=")
                and context.converts(left_type, right_type)
                and fin_extent(element) is not None
            ):
                # Elements of Fin e are equal exactly when their positions
                # are, as for every finite type.
                return self._primitive(
                    "eq_int" if authored.op == "==" else "ne_int",
                    (
                        Ordinal(
                            value=left,
                            axis=element,
                            result_type=_positions_of(left_type),
                        ),
                        Ordinal(
                            value=right,
                            axis=element,
                            result_type=_positions_of(right_type),
                        ),
                    ),
                    authored,
                    path,
                    shape,
                )
            if (
                authored.op in ("==", "!=")
                and context.converts(left_type, right_type)
                and isinstance(element, TypeApplication)
                and shape is None
                and element not in _BINARY_PRIMITIVES[authored.op]
                and any(
                    family.type_constructor == element.constructor
                    for family in self.registry.families.values()
                )
            ):
                equal = self._primitive(
                    "structural_equal", (left, right), authored, path
                )
                self._inspection_sites[id(equal)] = authored
                if authored.op == "==":
                    return equal
                return self._primitive("not", (equal,), authored, path)
            table = _BINARY_PRIMITIVES.get(authored.op)
            if table is None:
                self._fail(
                    authored,
                    f"unknown operator `{authored.op}`",
                    code="qiec-primitive",
                )
            name = self._numeric_primitive(authored, authored.op, element, table)
            return self._primitive(name, (left, right), authored, path, shape)
        if isinstance(authored, surface.LetExprTuple):
            items = tuple(
                self._lower_value(
                    item, scope, context, static_bindings, (*path, position)
                )
                for position, item in enumerate(authored.items)
            )
            types = tuple(
                self._value_type(item, context, source)
                for item, source in zip(items, authored.items, strict=True)
            )
            return TupleValue(items=items, result_type=product_type(*types))
        if isinstance(authored, surface.LetExprIndex):
            applied = self._constructor_at_statics(
                authored, scope, context, static_bindings
            )
            if applied is not None:
                return self._lower_value(
                    applied, scope, context, static_bindings, path, expected
                )
            source = self._lower_value(
                authored.array, scope, context, static_bindings, (*path, "array")
            )
            source_type = self._value_type(source, context, authored.array)
            if tensor_shape(source_type) is not None:
                return self._lower_gather(
                    source, source_type, authored, scope, context, static_bindings, path
                )
            if not (
                isinstance(source_type, TypeApplication)
                and source_type.constructor.name.startswith("Product")
            ):
                self._fail(
                    authored,
                    phrase(
                        "indexing in a QIEC value selects a tuple component or a "
                        "tensor slice, but the value has type ",
                        mention_type(source_type),
                    ),
                    code="qiec-primitive",
                    operand=source_type,
                )
            if len(authored.indices) != 1 or not (
                isinstance(authored.indices[0], surface.LetExprLiteral)
                and authored.indices[0].integral
            ):
                self._fail(
                    authored,
                    "a tuple component is selected by one integer literal, as "
                    "in `pair[0]`",
                    code="qiec-primitive",
                )
            position = int(authored.indices[0].value)
            components = source_type.arguments
            if not 0 <= position < len(components):
                self._fail(
                    authored,
                    f"tuple component {position} is outside a product of "
                    f"{len(components)} components",
                    code="qiec-primitive",
                )
            return Projection(
                value=source,
                position=position,
                result_type=cast(TypeExpr, components[position]),
            )
        if isinstance(authored, surface.LetExprCall):
            candidates, synonym = self._value_name_candidates(authored.func)
            if candidates or synonym is not None:
                return self._lower_named_application(
                    authored,
                    candidates,
                    synonym,
                    scope,
                    context,
                    static_bindings,
                    path,
                    expected,
                )
            if (
                authored.func in self.distribution_families
                and authored.func not in _BUILTIN_PRIMITIVES
            ):
                return self._lower_family_application(
                    authored, scope, context, static_bindings, path, expected
                )
            # A local function shadows every builtin of its name.
            macro = self._lambda_macros.get(authored.func)
            if macro is not None:
                if authored.arg_names:
                    self._fail(
                        authored,
                        "named arguments are only admitted for distribution "
                        "families and tensor kernels",
                        code="qiec-distribution",
                    )
                return self._lower_macro_application(
                    macro, authored, scope, context, static_bindings, path, expected
                )
            if authored.func in self.computation_signatures:
                self._fail(
                    authored,
                    self._computation_as_value(authored.func),
                    code="qiec-primitive",
                )
            if authored.func in KERNEL_BUILTINS:
                return self._lower_kernel_application(
                    authored, scope, context, static_bindings, path
                )
            if authored.func == "filter" and any(authored.arg_names):
                return self._lower_bounded_filter(
                    authored, scope, context, static_bindings, path
                )
            shape_kernel = _shape_kernel(authored)
            if shape_kernel is not None:
                kernel, call = shape_kernel
                return self._lower_kernel_application(
                    call, scope, context, static_bindings, path, kernel=kernel
                )
            if authored.func in AXIS_FORMS and any(authored.arg_names):
                return self._lower_kernel_application(
                    authored,
                    scope,
                    context,
                    static_bindings,
                    path,
                    kernel=AXIS_FORMS[authored.func],
                )
            if authored.arg_names:
                self._fail(
                    authored,
                    "named arguments are only admitted for distribution families "
                    "and tensor kernels",
                    code="qiec-distribution",
                )
            if authored.func == "site":
                return self._lower_site(authored, expected)
            if authored.func == "log_prob":
                return self._lower_log_density(
                    authored, scope, context, static_bindings, path
                )
            if authored.func == "log_mass":
                return self._lower_log_mass(
                    authored, scope, context, static_bindings, path
                )
            if authored.func in _COLLECTION_BUILTINS:
                return self._lower_collection_value(
                    authored,
                    scope,
                    context,
                    static_bindings,
                    path,
                    expected,
                )
            arguments = tuple(
                self._lower_value(
                    argument, scope, context, static_bindings, (*path, position)
                )
                for position, argument in enumerate(authored.args)
            )
            types = tuple(
                self._value_type(argument, context, source)
                for argument, source in zip(arguments, authored.args, strict=True)
            )
            if authored.func in SHAPE_BUILTINS:
                return self._lower_shape_builtin(
                    authored, arguments, types, context, path
                )
            if authored.func == "directed_tree_log_partition":
                if len(arguments) != 3:
                    self._fail(
                        authored,
                        "directed_tree_log_partition takes scores, a root, and a mask",
                        code="qiec-primitive",
                    )
                tree = DirectedTreeLogPartition(
                    scores=arguments[0],
                    root=arguments[1],
                    mask=arguments[2],
                    origin=self._origin(authored, path, "directed-tree-log-partition"),
                )
                self._value_type(tree, context, authored)
                return tree
            if authored.func == "dpp_log_prob":
                if len(arguments) != 2:
                    self._fail(
                        authored,
                        "dpp_log_prob takes a feature matrix and a membership vector",
                        code="qiec-primitive",
                    )
                query = DppLogProb(
                    features=arguments[0],
                    membership=arguments[1],
                    origin=self._origin(authored, path, "dpp-log-prob"),
                )
                self._value_type(query, context, authored)
                return query
            if authored.func == "projective_tree_partition":
                if len(arguments) != 1:
                    self._fail(
                        authored,
                        "projective_tree_partition takes one score matrix",
                        code="qiec-primitive",
                    )
                reduced = Reduction(
                    operator="projective_tree_partition",
                    value=arguments[0],
                    result_type=REAL,
                )
                self._value_type(reduced, context, authored)
                return reduced
            if authored.func in _REDUCTIONS and len(arguments) == 1:
                shape = tensor_shape(types[0])
                if shape is not None:
                    return _last_axis_reduction(
                        _REDUCTIONS[authored.func],
                        arguments[0],
                        shape,
                        path,
                        frozenset(local.name for local in context.locals),
                    )
            if authored.func in _ROWWISE:
                if len(arguments) != 1 or tensor_shape(types[0]) is None:
                    self._fail(
                        authored,
                        f"builtin {authored.func!r} takes one Real tensor",
                        code="qiec-primitive",
                    )
                return Rowwise(
                    operator=_ROWWISE[authored.func],
                    value=arguments[0],
                    result_type=types[0],
                )
            elements: list[TypeExpr] = []
            shape = None
            for item_type in types:
                split = tensor_shape(item_type)
                if split is None:
                    elements.append(item_type)
                    continue
                elements.append(split[0])
                if shape is not None and tuple(split[1]) != shape:
                    self._fail(
                        authored,
                        f"builtin {authored.func!r} is applied to tensors of "
                        "differing shapes",
                        code="qiec-primitive",
                    )
                shape = tuple(split[1])
            name = self._builtin_primitive(authored, tuple(elements))
            arguments = tuple(
                self._converted(
                    argument, type_, parameter, authored, (*path, position)
                )[0]
                for position, (argument, type_, parameter) in enumerate(
                    zip(arguments, types, primitive(name).parameters, strict=True)
                )
            )
            return self._primitive(name, arguments, authored, path, shape)
        if isinstance(authored, surface.LetExprList):
            return self._lower_tensor_literal(
                authored, scope, context, static_bindings, path, expected
            )
        if isinstance(authored, surface.LetExprFactor):
            return self._lower_factor(authored, scope, context, static_bindings, path)
        if isinstance(authored, surface.LetExprMethodCall):
            if authored.method == "trace" and not authored.args:
                receiver = self._lower_value(
                    authored.receiver,
                    scope,
                    context,
                    static_bindings,
                    (*path, "matrix"),
                )
                return self._lower_tensor_trace(receiver, authored, context, path)
            goal = self._goal_weight_value(authored, context, path)
            if goal is not None:
                return goal
        if isinstance(
            authored,
            surface.LetExprLambda | surface.LetExprMethodCall,
        ):
            self._fail(
                authored,
                f"{_EXPRESSION_FORMS[type(authored).__name__]} is not a QIEC "
                "value; QIEC values are literals, locals, operators, tuples, "
                "builtin applications, and constructor applications",
                code="qiec-primitive",
            )
        raise InternalInvariantError("unknown QIEC value")

    def _collection_lambda(
        self,
        authored: surface.LetExprCall,
        position: int,
        parameters: int = 1,
    ) -> surface.LetExprLambda:
        """Resolve one inline or locally named lambda argument.

        A constructor, or a constructor applied to some of its fields,
        stands for the lambda applying it to the rest.

        Parameters
        ----------
        authored : surface.LetExprCall
            Source application, retained for diagnostics.
        position : int
            Zero-based argument position containing the lambda.
        parameters : int
            How many curried parameters the lambda takes.

        Returns
        -------
        surface.LetExprLambda
            Inline lambda, the body of a resolved local lambda binding, or
            the eta-expansion of a constructor.
        """
        if position >= len(authored.args):
            self._fail(
                authored,
                f"{authored.func} expects a lambda at argument {position + 1}",
                code="qiec-primitive",
            )
        argument = authored.args[position]
        if isinstance(argument, surface.LetExprLambda):
            return argument
        if isinstance(argument, surface.LetExprVar):
            macro = self._lambda_macros.get(argument.name)
            if macro is not None:
                return macro
        expanded = self._constructor_lambda(argument, parameters)
        if expanded is not None:
            return expanded
        self._fail(
            argument,
            f"argument {position + 1} of {authored.func!r} must be a lambda",
            code="qiec-primitive",
        )

    def _names_static_size(
        self,
        name: str,
        scope: Telescope,
        static_bindings: Mapping[str, StaticArgument] | None,
    ) -> bool:
        """Whether a name is a static ``Nat`` binder, a size read as a value.

        Parameters
        ----------
        name : str
            The name.
        scope : Telescope
            Static binders in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.

        Returns
        -------
        bool
            ``True`` when the innermost static binder of the name is a
            ``Nat`` index, so the value it denotes is the ``Int`` it counts.
        """
        bound = (static_bindings or {}).get(name)
        if bound is not None:
            return (
                isinstance(
                    bound,
                    IndexVariable
                    | IndexLiteral
                    | IndexConstructor
                    | IndexSum
                    | IndexProduct
                    | ShapeIndex,
                )
                and index_sort(bound) == NAT
            )
        binder = next((item for item in reversed(scope) if item.name == name), None)
        return isinstance(binder, IndexBinder) and isinstance(binder.sort, NatSort)

    def _unknown_computation(self, name: str) -> str:
        """Why a call names no computation of the module.

        Parameters
        ----------
        name : str
            The callee, as the call names it.

        Returns
        -------
        str
            The reason recorded for a member the module cannot have, or
            that the computation is unknown. An operation of an effect
            instance is answered with the form that performs it, and a name
            under a family, whose members the classes derived for the family
            generate, with the clause that derives the class of that name.
        """
        refused = self.refused_computations.get(name)
        if refused is not None:
            return refused
        family, separator, member = name.rpartition(".")
        handled = self._handled_owner(name) if self._lowering_rules else None
        if handled is not None:
            return (
                f"unknown computation {name!r} where a rule evaluates it: "
                f"{handled} runs under a handler, and a computation a rule "
                "evaluates performs and handles no effect"
            )
        instance = self.instances.get(family)
        if instance is not None and any(
            operation.name == member
            for operation in self.registry.effects[instance.entry.effect.id].operations
        ):
            return (
                f"{name!r} is an operation of the effect instance {family!r}, not "
                f"a computation; a function performs it, as in `perform {name}(...)`"
            )
        if not separator or family not in self.families:
            return f"unknown computation {name!r}"
        if member in ("shift", "occurs"):
            prefix = name + "."
            choices = sorted(
                source_spelling(key)
                for key in self.computation_signatures
                if key.startswith(prefix)
            )
            if choices:
                operations = ", ".join(f"`{key}`" for key in choices)
                return (
                    f"unknown computation {name!r}: name the variable sort "
                    f"after {member!r}. Available operations: {operations}"
                )
            return f"unknown computation {name!r}"
        derived = "".join(part.capitalize() for part in member.split("_"))
        return (
            f"unknown computation {name!r}: the family {family} has no member "
            f"{member!r}; a class generates it for the family where one is "
            f"derived, as `deriving ({derived}) for {family}`"
        )

    def _handled_owner(self, name: str) -> str | None:
        """The declaration a computation belongs to that runs under a handler.

        Parameters
        ----------
        name : str
            The computation, as a call names it.

        Returns
        -------
        str or None
            The declaration's kind and name, or None when the name is of no
            such declaration, or of a member of one of its families that a
            class generates.
        """
        parts = name.split(".")
        owners = {
            statement.name: kind
            for statement in self.statements
            if (kind := _handled_kind(statement)) is not None
        }
        for length in range(len(parts), 0, -1):
            owner = ".".join(parts[:length])
            if owner not in owners:
                continue
            family = ".".join(parts[:-1])
            if family in self.families and family != member_name(owner, CERTIFICATE):
                return None
            return f"{owners[owner]} {owner!r}"
        return None

    def _static_element_sort(
        self,
        name: str,
        scope: Telescope,
        static_bindings: Mapping[str, StaticArgument] | None,
    ) -> UserIndexSort | None:
        """The index sort of a static binder read as a value.

        Parameters
        ----------
        name : str
            The name.
        scope : Telescope
            Static binders in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.

        Returns
        -------
        UserIndexSort or None
            The sort, when the innermost static binding of the name is a
            term of an index sort; a finite sort's element of the sort's
            type is then what the name denotes (`static_element`). None
            otherwise.
        """
        bound = (static_bindings or {}).get(name)
        if bound is not None:
            sort = (
                index_sort(bound)
                if isinstance(bound, IndexVariable | IndexLiteral | IndexConstructor)
                else None
            )
        else:
            binder = next((item for item in reversed(scope) if item.name == name), None)
            sort = binder.sort if isinstance(binder, IndexBinder) else None
        return sort if isinstance(sort, UserIndexSort) else None

    def _extent_value(
        self,
        extent: IndexTerm,
        context: CheckContext,
        path: tuple[str | int, ...],
    ) -> Value:
        """The number an extent counts, as an ``Int`` value.

        A literal extent is its number. Any other extent counts its own
        axis, the sum of one per position, which is the extent once the
        static arguments fix it.

        Parameters
        ----------
        extent : IndexTerm
            A ``Nat`` index term or the dimension of an axis.
        context : CheckContext
            Value typing context.
        path : tuple[str | int, ...]
            Structural path naming the counting binder.

        Returns
        -------
        Value
            The ``Int`` the extent counts.
        """
        if isinstance(extent, IndexLiteral):
            return LiteralValue(value=int(extent.value), type=INT)
        index = Local(name=self._fresh_collection_index(context, path), type=INT)
        ones = Comprehension(
            binder=index,
            extent=extent,
            body=LiteralValue(value=1, type=INT),
            result_type=tensor_type(INT, (extent,)),
        )
        return Reduction(operator="sum", value=ones, result_type=INT)

    def _fresh_collection_index(
        self,
        context: CheckContext,
        path: tuple[str | int, ...],
    ) -> str:
        """Choose a deterministic comprehension index absent from ``context``.

        Parameters
        ----------
        context : CheckContext
            Value typing context.
        path : tuple[str | int, ...]
            Structural declaration path used to name local binders.

        Returns
        -------
        str
            Deterministic index name absent from the current value context.
        """
        stem = "_".join(str(item) for item in path if isinstance(item, str))
        base = f"__{stem or 'collection'}_index"
        occupied = {local.name for local in context.locals}
        name = base
        suffix = 0
        while name in occupied:
            suffix += 1
            name = f"{base}_{suffix}"
        return name

    @contextmanager
    def _own_readings(self) -> Iterator[None]:
        """Read the binders of the enclosed body alone.

        A binder's name and type say which binder it is within one body and
        no further: another body may bind the same name at the same type and
        read it as itself.

        Yields
        ------
        None
            Control, with no binder read as anything but itself; the
            enclosing body's readings return on exit.
        """
        enclosing = self._readings
        self._readings = {}
        try:
            yield
        finally:
            self._readings = enclosing

    @contextmanager
    def _own_names(self, declaration: surface.QiecComputationDecl) -> Iterator[None]:
        """Name the generated locals of one computation from its own code.

        The locals a lowering introduces are numbered from one in every
        computation and avoid the names that computation writes, so they do
        not depend on what else the program holds.

        Parameters
        ----------
        declaration : surface.QiecComputationDecl
            The computation about to be lowered.

        Yields
        ------
        None
            Control, with the computation's own numbering and readings; the
            enclosing one's return on exit.
        """
        enclosing = (self._shared_serial, self._anf_serial, self._authored_names)
        self._shared_serial = self._anf_serial = 0
        self._authored_names = _authored_strings(declaration)
        try:
            with self._own_readings():
                yield
        finally:
            self._shared_serial, self._anf_serial, self._authored_names = enclosing

    def _shared_local(self, stem: str, type_: TypeExpr, context: CheckContext) -> Local:
        """A fresh local that shares one lowered value by name.

        Parameters
        ----------
        stem : str
            What the local holds, as part of its name.
        type_ : TypeExpr
            The type of the value it binds.
        context : CheckContext
            Value bindings in scope, none of which the name may repeat.

        Returns
        -------
        Local
            A local named ``__<stem>_<n>``, unique in the computation being
            lowered and distinct from every name it writes, including later
            bindings.
        """
        occupied = {local.name for local in context.locals}
        while True:
            self._shared_serial += 1
            name = f"__{stem}_{self._shared_serial}"
            if name not in occupied and name not in self._authored_names:
                return Local(name=name, type=type_)

    def _read_through_binder(
        self, name: str, type_: TypeExpr, value: Value, inferred: TypeExpr
    ) -> tuple[Local, Value]:
        """Bind a name to a value, holding only its shared term when it has one.

        A value that computes one term and reads it through steps that
        cannot fail (`_shared_reading`) is bound by its shared term, and
        the name is read as the total term over the binder: each read
        computes only what it reads, and a part of the value that no read
        takes is never computed. The value read is the same, so the name
        keeps its type at every read.

        Parameters
        ----------
        name : str
            The name.
        type_ : TypeExpr
            Its declared or inferred type.
        value : Value
            The lowered value.
        inferred : TypeExpr
            The value's inferred type.

        Returns
        -------
        tuple[Local, Value]
            The binder and the value it holds: the shared term, with the
            name's reading recorded, when the value has one and its type is
            the declared type; else the binder of ``type_`` and the value.
        """
        held, held_type, reading = self._held_part(value, type_, inferred)
        binder = Local(name=name, type=held_type)
        self._read_as(binder, reading)
        return binder, held

    def _held_part(
        self, value: Value, type_: TypeExpr, inferred: TypeExpr
    ) -> tuple[Value, TypeExpr, tuple[Local, Value] | None]:
        """The part of a bound value a binder holds, and how the name reads it.

        Parameters
        ----------
        value : Value
            The lowered value.
        type_ : TypeExpr
            The name's declared or inferred type.
        inferred : TypeExpr
            The value's inferred type.

        Returns
        -------
        tuple[Value, TypeExpr, tuple[Local, Value] | None]
            The held term, its type, and the shared local with the total
            term over it, for a value with a shared term (`_shared_reading`)
            whose type is the declared one; else the value, ``type_`` and
            ``None``.
        """
        reading = _shared_reading(value)
        if reading is None or type_ != inferred:
            return value, type_, None
        shared, body = reading
        return shared.value, shared.binder.type, (shared.binder, body)

    def _read_as(self, binder: Local, reading: tuple[Local, Value] | None) -> None:
        """Record what reading a binder's name denotes.

        Parameters
        ----------
        binder : Local
            The binder of a held part.
        reading : tuple[Local, Value] or None
            The shared local and the total term over it, or ``None`` for a
            binder read as itself.
        """
        if reading is not None:
            shared, body = reading
            self._readings[binder] = _replace_locals(body, {shared: Var(local=binder)})

    def _let(
        self,
        bindings: Sequence[LetBinding],
        body: Value,
        context: CheckContext,
        authored: object,
    ) -> Value:
        """Wrap a lowered body in the bindings it reads.

        Parameters
        ----------
        bindings : Sequence[LetBinding]
            The bindings in evaluation order, each in scope in the later
            ones and in ``body``.
        body : Value
            The lowered body.
        context : CheckContext
            Value bindings in scope around the whole term.
        authored : object
            The source node to blame.

        Returns
        -------
        Value
            ``body`` itself when there are no bindings, else one
            :class:`LetValue` holding these bindings followed by those
            of a body that is itself a ``LetValue``.

        Raises
        ------
        QiecDiagnosticError
            If the kernel rejects the bound term.
        """
        if not bindings:
            return body
        collected = tuple(bindings)
        if isinstance(body, LetValue):
            collected = (*collected, *body.bindings)
            body = body.body
        inner = context
        for binding in collected:
            inner = inner.extend(binding.binder)
        return LetValue(
            bindings=collected,
            body=body,
            result_type=self._value_type(body, inner, authored),
        )

    def _lower_map(
        self,
        authored: surface.LetExprCall,
        scope: Telescope,
        context: CheckContext,
        static_bindings: Mapping[str, StaticArgument] | None,
        path: tuple[str | int, ...],
    ) -> Value:
        """Lower a pure leading-axis ``map`` to a QIEC comprehension.

        The body reads its item as the source at the comprehension's
        index. A source other than a variable or literal is lowered once
        and shared through a :class:`LetValue`, so the comprehension body
        indexes a binding instead of holding, and evaluating once per
        item, a copy of the source for every read of the item.

        Parameters
        ----------
        authored : surface.LetExprCall
            The ``map(xs, x -> body)`` application.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.
        path : tuple[str | int, ...]
            Structural path of the application.

        Returns
        -------
        Value
            The comprehension, wrapped in the source's binding when the
            source is shared.

        Raises
        ------
        QiecDiagnosticError
            If the application does not take a non-scalar tensor and a
            lambda.
        """
        if len(authored.args) != 2:
            self._fail(
                authored,
                f"map takes 2 arguments, got {len(authored.args)}",
                code="qiec-primitive",
            )
        source_expr = authored.args[0]
        source = self._lower_value(
            source_expr, scope, context, static_bindings, (*path, "source")
        )
        source_type = self._value_type(source, context, source_expr)
        source_shape = tensor_shape(source_type)
        if source_shape is None or not source_shape[1]:
            self._fail(
                source_expr,
                phrase(
                    "map expects a non-scalar tensor, got ", mention_type(source_type)
                ),
                code="qiec-primitive",
                operand=source_type,
            )
        function = self._collection_lambda(authored, 1)
        bindings: list[LetBinding] = []
        outer = context
        if not _atomic(source_expr):
            shared = self._shared_local("map_source", source_type, context)
            bindings.append(LetBinding(binder=shared, value=source))
            outer = context.extend(shared)
            source_expr = surface.LetExprVar(
                name=shared.name, line=authored.line, col=authored.col
            )
        index = Local(name=self._fresh_collection_index(outer, path), type=INT)
        indexed = self._collection_item(
            source_expr,
            source_type,
            surface.LetExprVar(
                name=index.name,
                line=authored.line,
                col=authored.col,
            ),
            Var(local=index),
            outer,
        )
        body_expr = substitute_let_expr(function.body, {function.param: indexed})
        body_context = outer.extend(index)
        body = self._lower_value(
            body_expr,
            scope,
            body_context,
            static_bindings,
            (*path, "body"),
        )
        body_type = self._value_type(body, body_context, body_expr)
        inner = tensor_shape(body_type)
        result = (
            tensor_type(body_type, (source_shape[1][0],))
            if inner is None
            else tensor_type(inner[0], (source_shape[1][0], *inner[1]))
        )
        return self._let(
            bindings,
            Comprehension(
                binder=index, extent=source_shape[1][0], body=body, result_type=result
            ),
            context,
            authored,
        )

    def _lower_bounded_filter(
        self,
        authored: surface.LetExprCall,
        scope: Telescope,
        context: CheckContext,
        static_bindings: Mapping[str, StaticArgument] | None,
        path: tuple[str | int, ...],
    ) -> Value:
        """Lower ``filter(xs, p, capacity=c)`` to a compaction at a capacity.

        The call is ``compact(map(xs, p), xs, capacity=c)``: the items of
        ``xs`` along its leading axis that ``p`` keeps, in order, in a
        record of the kept ``values`` padded to ``c``, their ``count``, and
        the ``valid`` slots. A run that keeps more than ``c`` items aborts
        with the code ``tensor-compact:capacity``. A source other than a
        variable or literal is lowered once and shared.

        Parameters
        ----------
        authored : surface.LetExprCall
            The call.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Locals in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.
        path : tuple[str | int, ...]
            Structural path of the call.

        Returns
        -------
        Value
            The compaction, wrapped in the source's binding when shared.

        Raises
        ------
        QiecDiagnosticError
            If the call is not two positional arguments and a ``capacity``,
            the predicate does not return one Bool per item, or the
            capacity is not static.
        """
        names = authored.arg_names
        if names[:2] != ("", "") or names[2:] != ("capacity",):
            self._fail(
                authored,
                "filter with a capacity takes a source, a predicate, and the "
                "capacity: filter(xs, x -> p, capacity=c)",
                code="qiec-collection:filter:arguments",
            )
        source_expr, predicate, capacity = authored.args
        bindings: list[LetBinding] = []
        outer = context
        if not _atomic(source_expr):
            source = self._lower_value(
                source_expr, scope, context, static_bindings, (*path, "source")
            )
            source_type = self._value_type(source, context, source_expr)
            shared = self._shared_local("filter_source", source_type, context)
            bindings.append(LetBinding(binder=shared, value=source))
            outer = context.extend(shared)
            source_expr = surface.LetExprVar(
                name=shared.name, line=authored.line, col=authored.col
            )
        mask = surface.LetExprCall(
            func="map",
            args=(source_expr, predicate),
            line=authored.line,
            col=authored.col,
        )
        call = authored.with_(
            args=(mask, source_expr, capacity),
            arg_names=("", "", "capacity"),
        )
        compaction = self._lower_kernel_application(
            call, scope, outer, static_bindings, path, kernel="compact"
        )
        return self._let(bindings, compaction, context, authored)

    def _lower_index_iteration(
        self,
        authored: surface.LetExprCall,
        scope: Telescope,
        context: CheckContext,
        static_bindings: Mapping[str, StaticArgument] | None,
        path: tuple[str | int, ...],
        expected: TypeExpr | None,
    ) -> Value:
        """Lower ``fold`` or ``scan`` with a pure lambda to an index loop.

        ``fold(xs, init, acc -> x -> body)`` and ``scan(...)`` run the
        body along the source's leading axis in order, the accumulator
        reading the previous step's result. The body is lowered once per
        accumulator type, over a local for the accumulator and an ``Int``
        local for the position, and the steps run under one
        :class:`IndexFold` (or :class:`IndexScan`) over the extent, so the
        term does not grow with the extent, literal or symbolic.

        A ``fold`` whose accumulator changes type in its first steps (an
        ``Int`` initial value and a ``Real`` step) applies those steps
        before the loop, at literal positions, until the type is stable,
        and then loops over the remaining positions. When the position's
        expected type refines the body at the type the loop keeps, the
        last step is applied after the loop at that type. A ``scan``
        stacks every accumulator, so it keeps the initial value's type
        throughout and refuses a step of another type.

        Parameters
        ----------
        authored : surface.LetExprCall
            The ``fold`` or ``scan`` application.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.
        path : tuple[str | int, ...]
            Structural path of the application.
        expected : TypeExpr or None
            The type the position calls for.

        Returns
        -------
        Value
            The loop, wrapped in the bindings it reads.

        Raises
        ------
        QiecDiagnosticError
            If the application is not the operation of a non-scalar
            tensor, an initial value, and a curried lambda, or the
            accumulator's type does not settle where it must.
        """
        name = authored.func
        collect = name == "scan"
        if len(authored.args) != 3:
            self._fail(
                authored,
                f"{name} takes 3 arguments, got {len(authored.args)}",
                code="qiec-primitive",
            )
        source_expr, initial_expr, _function = authored.args
        source = self._lower_value(
            source_expr, scope, context, static_bindings, (*path, "source")
        )
        source_type = self._value_type(source, context, source_expr)
        shape = tensor_shape(source_type)
        if shape is None or not shape[1]:
            self._fail(
                source_expr,
                phrase(
                    f"{name} expects a non-scalar tensor, got ",
                    mention_type(source_type),
                ),
                code="qiec-primitive",
                operand=source_type,
            )
        extent = shape[1][0]
        count = int(extent.value) if isinstance(extent, IndexLiteral) else None
        accumulator = self._collection_lambda(authored, 2, parameters=2)
        if not isinstance(accumulator.body, surface.LetExprLambda):
            self._fail(
                accumulator.body,
                f"{name}'s lambda is curried as `acc -> item -> body`",
                code="qiec-primitive",
            )
        item_lambda = accumulator.body
        if count == 0 and not collect:
            return self._lower_value(
                initial_expr, scope, context, static_bindings, (*path, "init"), expected
            )
        bindings: list[LetBinding] = []
        base = context
        if not _atomic(source_expr):
            shared = self._shared_local(f"{name}_source", source_type, base)
            bindings.append(LetBinding(binder=shared, value=source))
            base = base.extend(shared)
            source_expr = surface.LetExprVar(
                name=shared.name, line=authored.line, col=authored.col
            )
        initial = self._lower_value(
            initial_expr, scope, context, static_bindings, (*path, "init")
        )
        state_type = self._value_type(initial, context, initial_expr)

        def share(value: Value, value_type: TypeExpr) -> Var:
            """Bind a value to a fresh local and read it through that local.

            Parameters
            ----------
            value : Value
                The value.
            value_type : TypeExpr
                Its type.

            Returns
            -------
            Var
                The reference to the new local.
            """
            nonlocal base
            local = self._shared_local(f"{name}_acc", value_type, base)
            bindings.append(LetBinding(binder=local, value=value))
            base = base.extend(local)
            return Var(local=local)

        def step(
            accumulator_type: TypeExpr, refined: TypeExpr | None
        ) -> tuple[Local, Local, Value, TypeExpr]:
            """The body lowered over an accumulator and a position local.

            Parameters
            ----------
            accumulator_type : TypeExpr
                The accumulator's type.
            refined : TypeExpr or None
                The type the body's position calls for, if any.

            Returns
            -------
            tuple[Local, Local, Value, TypeExpr]
                The accumulator local, the ``Int`` position local, the
                lowered body, and its type.
            """
            state = self._shared_local(f"{name}_state", accumulator_type, base)
            position = self._shared_local(f"{name}_position", INT, base.extend(state))
            body_context = base.extend(state).extend(position)
            item = self._collection_item(
                source_expr,
                source_type,
                surface.LetExprVar(
                    name=position.name, line=authored.line, col=authored.col
                ),
                Var(local=position),
                body_context,
            )
            body_expr = substitute_let_expr(
                item_lambda.body,
                {
                    accumulator.param: surface.LetExprVar(
                        name=state.name, line=authored.line, col=authored.col
                    ),
                    item_lambda.param: item,
                },
            )
            body = self._lower_value(
                body_expr,
                scope,
                body_context,
                static_bindings,
                (*path, "body"),
                refined,
            )
            return (
                state,
                position,
                body,
                self._value_type(body, body_context, body_expr),
            )

        current: Value = initial
        peeled = 0
        state, position, body, body_type = step(state_type, None)
        while not context.converts(body_type, state_type):
            if collect or count is None or peeled == count:
                self._fail(
                    authored,
                    phrase(
                        f"{name}{' over a symbolic extent' if count is None else ''} "
                        "keeps one accumulator type; the initial value is ",
                        mention_type(state_type),
                        " and a step gives ",
                        mention_type(body_type),
                        "; write the initial value at the step's type"
                        if collect
                        else "",
                    ),
                    code="qiec-primitive",
                    expected=state_type,
                    actual=body_type,
                )
            if not isinstance(current, Var | LiteralValue):
                current = share(current, state_type)
            current = share(
                _replace_locals(
                    body,
                    {state: current, position: LiteralValue(value=peeled, type=INT)},
                ),
                body_type,
            )
            peeled += 1
            state_type = body_type
            state, position, body, body_type = step(state_type, None)
        remaining = None if count is None else count - peeled
        # The last step of a literal fold is lowered at the position's type,
        # which may refine it beyond the type the loop keeps.
        last: tuple[Local, Local, Value, TypeExpr] | None = None
        if (
            not collect
            and remaining is not None
            and remaining > 0
            and expected is not None
            and expected != state_type
        ):
            candidate = step(state_type, expected)
            if candidate[3] != state_type:
                last = candidate
                remaining -= 1
        if remaining == 0 and last is None:
            if collect:
                self._fail(
                    authored,
                    "scan over an empty axis has no accumulator to stack",
                    code="qiec-primitive",
                )
            return self._let(bindings, current, context, authored)
        if remaining is not None and remaining > 0:
            loop_extent: IndexTerm = IndexLiteral(value=remaining, sort=NAT)
        elif remaining is None:
            loop_extent = extent
        else:
            loop_extent = IndexLiteral(value=0, sort=NAT)
        result: Value = current
        if remaining is None or remaining > 0:
            index = Local(
                name=self._fresh_collection_index(
                    base.extend(state).extend(position), (*path, name)
                ),
                type=INT,
            )
            loop_body = body
            if peeled:
                offset = self._lower_value(
                    surface.LetExprBinOp(
                        op="+",
                        left=surface.LetExprVar(
                            name=index.name, line=authored.line, col=authored.col
                        ),
                        right=surface.LetExprLiteral(
                            value=float(peeled),
                            integral=True,
                            line=authored.line,
                            col=authored.col,
                        ),
                        line=authored.line,
                        col=authored.col,
                    ),
                    scope,
                    base.extend(state).extend(index),
                )
                loop_body = LetValue(
                    bindings=(LetBinding(binder=position, value=offset),),
                    body=loop_body,
                    result_type=state_type,
                )
            else:
                loop_body = _replace_locals(loop_body, {position: Var(local=index)})
            node = IndexScan if collect else IndexFold
            result = node(
                binders=(state, index),
                extent=loop_extent,
                initial=current,
                body=loop_body,
                result_type=(
                    _stacked_result_type(state_type, loop_extent)
                    if collect
                    else state_type
                ),
            )
        if last is not None:
            assert count is not None
            accumulator_value = (
                result
                if isinstance(result, Var | LiteralValue)
                else share(result, state_type)
            )
            last_state, last_position, last_body, _last_type = last
            result = _replace_locals(
                last_body,
                {
                    last_state: accumulator_value,
                    last_position: LiteralValue(value=count - 1, type=INT),
                },
            )
        return self._let(bindings, result, context, authored)

    def _lower_collection_value(
        self,
        authored: surface.LetExprCall,
        scope: Telescope,
        context: CheckContext,
        static_bindings: Mapping[str, StaticArgument] | None,
        path: tuple[str | int, ...],
        expected: TypeExpr | None,
    ) -> Value:
        """Lower the checked pure collection operations.

        Parameters
        ----------
        authored : surface.LetExprCall
            Source application, retained for diagnostics.
        scope : Telescope
            Static telescope in scope.
        context : CheckContext
            Value typing context.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing static refinement.
        path : tuple[str | int, ...]
            Structural declaration path used to name local binders.
        expected : TypeExpr or None
            Optional expected result type.

        Returns
        -------
        Value
            Checked collection value expressed in existing QIEC terms.
        """
        if authored.func == "map":
            return self._lower_map(authored, scope, context, static_bindings, path)
        if authored.func == "length":
            if len(authored.args) != 1:
                self._fail(
                    authored,
                    f"length takes 1 argument, got {len(authored.args)}",
                    code="qiec-primitive",
                )
            source = self._lower_value(
                authored.args[0],
                scope,
                context,
                static_bindings,
                (*path, "source"),
            )
            source_type = self._value_type(source, context, authored.args[0])
            shape = tensor_shape(source_type)
            if shape is None or not shape[1]:
                self._fail(
                    authored.args[0],
                    phrase(
                        "length expects a non-scalar tensor, got ",
                        mention_type(source_type),
                    ),
                    code="qiec-primitive",
                    operand=source_type,
                )
            return self._extent_value(shape[1][0], context, (*path, "length"))
        if authored.func in ("fold", "scan"):
            return self._lower_index_iteration(
                authored, scope, context, static_bindings, path, expected
            )
        if authored.func == "logsumexp_over":
            if len(authored.args) != 2:
                self._fail(
                    authored,
                    f"logsumexp_over takes 2 arguments, got {len(authored.args)}",
                    code="qiec-primitive",
                )
            mapped = self._lower_map(
                authored.with_(func="map"),
                scope,
                context,
                static_bindings,
                (*path, "map"),
            )
            mapped_type = self._value_type(mapped, context, authored)
            shape = tensor_shape(mapped_type)
            if shape is None or len(shape[1]) != 1 or shape[0] != REAL:
                self._fail(
                    authored,
                    "logsumexp_over's lambda must return one Real per item",
                    code="qiec-primitive",
                )
            return Reduction(operator="logsumexp", value=mapped, result_type=REAL)
        if authored.func == "filter":
            self._fail(
                authored,
                "filter has data-dependent output length, which fixed-shape QIEC "
                "tensors cannot represent; declare the most items it keeps, "
                "filter(xs, x -> p, capacity=c), or use a Boolean mask and a "
                "reduction",
                code="qiec-collection:filter:dynamic-shape",
            )
        self._fail(
            authored,
            f"unknown collection builtin {authored.func!r}",
            code="qiec-unbound",
        )

    def _lower_tensor_trace(
        self,
        matrix: Value,
        authored: surface.LetExprMethodCall,
        context: CheckContext,
        path: tuple[str | int, ...],
    ) -> Value:
        """Sum the main diagonal of a Real or Int matrix.

        The diagonal ends at the shorter axis. Equal or closed extents fix
        its length at elaboration. For distinct open extents, a conditional
        guards the second gather with the column count.

        Parameters
        ----------
        matrix : Value
            The matrix, lowered in the surrounding context.
        authored : surface.LetExprMethodCall
            The call, for diagnostics.
        context : CheckContext
            The value bindings in scope.
        path : tuple[str | int, ...]
            The structural path of the call.

        Returns
        -------
        Value
            The sum of the diagonal entries in the matrix's element type.

        Raises
        ------
        QiecDiagnosticError
            If the receiver is not a rank-two Int or Real tensor.
        """
        matrix_type = self._value_type(matrix, context, authored.receiver)
        shape = tensor_shape(matrix_type)
        if shape is None or shape[0] not in (REAL, INT) or len(shape[1]) != 2:
            self._fail(
                authored,
                phrase(
                    "tensor trace() requires a rank-two Int or Real tensor, got ",
                    mention_type(matrix_type),
                ),
                code="qiec-primitive",
                operand=matrix_type,
            )

        element, (rows, columns) = shape
        bindings: list[LetBinding] = []
        if not isinstance(matrix, Var):
            local = self._shared_local("trace_matrix", matrix_type, context)
            bindings.append(LetBinding(binder=local, value=matrix))
            matrix = Var(local=local)

        index = self._shared_local("trace_index", INT, context)
        row = Gather(
            value=matrix,
            index=Var(local=index),
            result_type=tensor_type(element, (columns,)),
        )
        diagonal: Value = Gather(value=row, index=Var(local=index), result_type=element)
        row_count, column_count = _fixed_extent(rows), _fixed_extent(columns)
        extent = rows
        if row_count is not None and column_count is not None:
            extent = _extent(min(row_count, column_count))
        elif rows != columns:
            count: Value
            if column_count is not None:
                count = LiteralValue(value=column_count, type=INT)
            else:
                unit = LiteralValue(value=1, type=INT)
                col = self._shared_local("trace_column", INT, context)
                count = Reduction(
                    operator="sum",
                    value=Comprehension(
                        binder=col,
                        extent=columns,
                        body=unit,
                        result_type=tensor_type(INT, (columns,)),
                    ),
                    result_type=INT,
                )

            count_local = self._shared_local("trace_column_count", INT, context)
            bindings.append(LetBinding(binder=count_local, value=count))
            condition = self._primitive(
                "lt_int",
                (Var(local=index), Var(local=count_local)),
                authored,
                (*path, "in_columns"),
            )
            diagonal = ConditionalValue(
                condition=condition,
                then=diagonal,
                otherwise=LiteralValue(
                    value=0 if element == INT else 0.0, type=element
                ),
                result_type=element,
            )

        result = Reduction(
            operator="sum",
            value=Comprehension(
                binder=index,
                extent=extent,
                body=diagonal,
                result_type=tensor_type(element, (extent,)),
            ),
            result_type=element,
        )
        return self._let(bindings, result, context, authored)

    def _goal_weight_value(
        self,
        authored: surface.LetExprMethodCall,
        context: CheckContext,
        path: tuple[str | int, ...],
    ) -> Value | None:
        """Read ``chart.goal_weight()`` on a deduction's answer as a real.

        Parameters
        ----------
        authored : surface.LetExprMethodCall
            The method call.
        context : CheckContext
            The bindings in scope, where the chart's answer is a local.
        path : tuple[str | int, ...]
            The structural path of the value.

        Returns
        -------
        Value | None
            The answer as a ``Real`` when the call is ``goal_weight()``
            on a bound deduction answer: a log weight's value, or a
            count's; ``None`` for any other method call.

        Raises
        ------
        QiecDiagnosticError
            If the answer is a Boolean, which has no real value.
        """
        if (
            authored.method != "goal_weight"
            or authored.args
            or not isinstance(authored.receiver, surface.LetExprVar)
        ):
            return None
        name = authored.receiver.name
        local = next(
            (item for item in reversed(context.locals) if item.name == name), None
        )
        if local is None or local.type not in (LOG_WEIGHT, INT, BOOL):
            return None
        if local.type == BOOL:
            self._fail(
                authored,
                f"{name!r} is the answer of a Boolean deduction, which has no "
                "real value to score",
                code="qiec-program",
            )
        conversion = "weight_value" if local.type == LOG_WEIGHT else "int_to_real"
        return self._primitive(
            conversion, (Var(local=local),), authored, (*path, "goal_weight", name)
        )

    def _lower_tensor_literal(
        self,
        authored: surface.LetExprList,
        scope: Telescope,
        context: CheckContext,
        static_bindings: Mapping[str, StaticArgument] | None,
        path: tuple[str | int, ...],
        expected: TypeExpr | None,
        element_hint: TypeExpr | None = None,
    ) -> TensorValue:
        """Lower a list literal to a tensor whose leading dimension it fixes.

        Parameters
        ----------
        authored : surface.LetExprList
            The literal.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.
        path : tuple[str | int, ...]
            Structural path of the literal.
        expected : TypeExpr or None
            The ``Tensor`` type the position calls for, when fixed. Its
            element type and inner dimensions type the entries.
        element_hint : TypeExpr or None
            The element type the entries should take when no type is
            expected, so integral literals lower as ``Real`` where a
            family parameter is real.

        Returns
        -------
        TensorValue
            The tensor, typed ``E[Fin n, Fin ...]`` with ``n`` the
            entry count.

        Raises
        ------
        QiecDiagnosticError
            If the literal is empty with no expected type to fix its
            element, the entries do not all have one type, or the
            expected type is not a tensor.
        """
        expected_leading: IndexTerm | None = None
        if expected is not None:
            expected_split = tensor_shape(expected)
            if expected_split is None:
                self._fail(
                    authored,
                    phrase(
                        "a list literal is a Tensor, but ",
                        mention_type(expected),
                        " is expected here",
                    ),
                    code="qiec-primitive",
                    operand=expected,
                )
            element, dimensions = expected_split
            expected_leading = leading = dimensions[0]
            if isinstance(leading, IndexLiteral) and leading.value != len(
                authored.items
            ):
                self._fail(
                    authored,
                    phrase(
                        f"list literal has {len(authored.items)} entries where ",
                        mention_type(expected),
                        " is expected",
                    ),
                    code="qiec-primitive",
                )
            entry_hint: TypeExpr = (
                element
                if len(dimensions) == 1
                else tensor_type(element, dimensions[1:])
            )
        elif element_hint is not None:
            entry_hint = element_hint
        elif not authored.items:
            self._fail(
                authored,
                "an empty list literal needs an annotation or a position fixing "
                "its Tensor type",
                code="qiec-primitive",
            )
        else:
            entry_hint = self._tensor_entry_hint(
                authored, scope, context, static_bindings
            )
        items = tuple(
            self._lower_tensor_literal(
                item,
                scope,
                context,
                static_bindings,
                (*path, position),
                None,
                entry_hint,
            )
            if isinstance(item, surface.LetExprList)
            and tensor_shape(entry_hint) is None
            else self._lower_value(
                item, scope, context, static_bindings, (*path, position), entry_hint
            )
            for position, item in enumerate(authored.items)
        )
        types = tuple(
            self._value_type(item, context, source)
            for item, source in zip(items, authored.items, strict=True)
        )
        differing = next(
            (item for item in types[1:] if not context.converts(item, types[0])), None
        )
        if differing is not None:
            self._fail(
                authored,
                phrase(
                    "list literal entries have types ",
                    *joined([mention_type(item) for item in types], ", "),
                    "; a Tensor's entries share one type",
                ),
                code="qiec-primitive",
                expected=types[0],
                actual=differing,
            )
        entry_type = types[0] if types else entry_hint
        inner = tensor_shape(entry_type)
        if expected is not None and isinstance(expected_leading, AxisExtent):
            # a literal over a finite type lists its entries in the type's
            # element order, and has the expected type
            result_type = expected
        elif inner is None:
            result_type = tensor_type(
                entry_type, (IndexLiteral(value=len(items), sort=NAT),)
            )
        else:
            result_type = tensor_type(
                inner[0], (IndexLiteral(value=len(items), sort=NAT), *inner[1])
            )
        value = TensorValue(items=items, result_type=result_type)
        self._value_type(value, context, authored)
        return value

    def _tensor_entry_hint(
        self,
        authored: surface.LetExprList,
        scope: Telescope,
        context: CheckContext,
        static_bindings: Mapping[str, StaticArgument] | None,
    ) -> TypeExpr:
        """Choose the entry type of an unannotated list literal.

        Parameters
        ----------
        authored : surface.LetExprList
            The literal, with at least one entry.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.

        Returns
        -------
        TypeExpr
            ``Real`` when the entries are numeric literals of which any
            is fractional, so ``[1, 2.5]`` is a real vector; otherwise
            the type of the first entry lowered on its own.
        """
        literals = [
            item for item in authored.items if isinstance(item, surface.LetExprLiteral)
        ]
        if literals and any(not item.integral for item in literals):
            return REAL
        first = authored.items[0]
        if isinstance(first, surface.LetExprList):
            return self._lower_tensor_literal(
                first, scope, context, static_bindings, (), None
            ).result_type
        return self._value_type(
            self._lower_value(first, scope, context, static_bindings), context, first
        )

    def _family_application_parameters(
        self, authored: surface.LetExprCall, record: DistributionFamily
    ) -> tuple[FamilyParameter, ...]:
        """Check a complete schema and return its fields in evaluation order."""
        try:
            names = authored.arg_names
            if (authored.args and not names) or "" in names:
                raise TypeError(
                    f"family {record.name!r} requires one complete schema of named arguments"
                )
            if len(names) != len(authored.args):
                raise TypeError("each family argument must have one source name")
            schemas = family_parameterizations(authored.func, record.parameter_names)
            _select_parameterization(authored.func, names, schemas)
            aliases = PARAMETER_ALIASES.get(authored.func, {})
            return tuple(record.parameter(aliases.get(name, name)) for name in names)
        except (KeyError, TypeError) as error:
            self._fail(authored, str(error), code="qiec-distribution")

    def _lower_family_application(
        self,
        authored: surface.LetExprCall,
        scope: Telescope,
        context: CheckContext,
        static_bindings: Mapping[str, StaticArgument] | None,
        path: tuple[str | int, ...],
        expected: TypeExpr | None = None,
        reserved_batch_ndims: int | None = None,
        sizes: tuple[IndexTerm, ...] = (),
    ) -> Value:
        """Lower ``Family(args...)`` to a distribution construction.

        Named arguments select one complete family schema. A checked
        distribution records semantic names in evaluation order.

        Parameters
        ----------
        authored : surface.LetExprCall
            The application.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.
        path : tuple[str | int, ...]
            Structural path of the application.
        expected : TypeExpr or None
            The ``Sampleable`` type the position calls for, when fixed;
            it supplies the event shape of a family no parameter fixes.
        reserved_batch_ndims : int or None
            Intrinsic base batch axes retained by an enclosing Independent.
        sizes : tuple[IndexTerm, ...]
            Static sizes written at a declared family application.

        Returns
        -------
        Value
            A single construction or a tensor of constructions.

        Raises
        ------
        QiecDiagnosticError
            If the arguments do not match one complete named schema or
            the construction fails to check.
        """
        record = self.distribution_families[authored.func]
        parameters = self._family_application_parameters(authored, record)
        target = tensor_shape(expected) if expected is not None else None
        axes: tuple[IndexTerm, ...] = ()
        if target is not None and sampled_element(target[0]) is not None:
            expected, axes = target
        reserve = reserved_batch_ndims
        if record.name == "Independent":
            from quivers._independent import independent_ndims

            count_argument = next(
                argument
                for parameter, argument in zip(parameters, authored.args, strict=True)
                if parameter.name == "reinterpreted_batch_ndims"
            )
            count = self._lower_value(count_argument, scope, context, static_bindings)
            if not isinstance(count, LiteralValue):
                self._fail(
                    authored,
                    "Independent requires a static integer reinterpreted_batch_ndims",
                    code="qiec-distribution",
                )
            try:
                reserve = independent_ndims(count.value) + (reserve or 0)
            except (TypeError, ValueError) as error:
                self._fail(authored, str(error), code="qiec-distribution")
        arguments: list[tuple[str, Value]] = []
        intrinsic_batch: tuple[IndexTerm, ...] = ()
        bijections: list[tuple[int, FamilyParameter, surface.LetExprNode]] = []
        for position, (parameter, argument) in enumerate(
            zip(parameters, authored.args, strict=True)
        ):
            if parameter.constraint == "bijection":
                # The law a bijection pushes fixes the shapes it maps, so
                # bijections are lowered once every law argument is.
                bijections.append((position, parameter, argument))
                continue
            numeric = (
                parameter.constraint
                not in ("boolean", "sampleable", "bijection", "numeric", "structured")
                and "integer" not in parameter.constraint
            )
            if (
                parameter.constraint == "sampleable"
                and isinstance(argument, surface.LetExprList)
                and reserve is not None
            ):
                items = tuple(
                    self._lower_family_application(
                        item,
                        scope,
                        context,
                        static_bindings,
                        (*path, position, index),
                        reserved_batch_ndims=reserve,
                    )
                    if isinstance(item, surface.LetExprCall)
                    and item.func in self.distribution_families
                    else self._lower_value(item, scope, context, static_bindings)
                    for index, item in enumerate(argument.items)
                )
                if not items:
                    self._fail(
                        argument,
                        "a mixture needs at least one component",
                        code="qiec-distribution",
                    )
                value = TensorValue(
                    items=items,
                    result_type=tensor_type(
                        self._value_type(items[0], context, argument),
                        (_extent(len(items)),),
                    ),
                )
            elif (
                parameter.constraint == "sampleable"
                and isinstance(argument, surface.LetExprCall)
                and argument.func in self.distribution_families
            ):
                value = self._lower_family_application(
                    argument,
                    scope,
                    context,
                    static_bindings,
                    (*path, position),
                    reserved_batch_ndims=reserve,
                )
            elif (
                parameter.rank > 0 or (reserve is not None or axes) and numeric
            ) and isinstance(argument, surface.LetExprList):
                value: Value = self._lower_tensor_literal(
                    argument,
                    scope,
                    context,
                    static_bindings,
                    (*path, position),
                    None,
                    REAL if numeric else None,
                )
            else:
                value = self._lower_value(
                    argument,
                    scope,
                    context,
                    static_bindings,
                    (*path, position),
                    REAL
                    if numeric
                    and parameter.rank == 0
                    and not (
                        reserve is not None
                        and isinstance(argument, surface.LetExprVar)
                        or axes
                        and not isinstance(argument, surface.LetExprLiteral)
                    )
                    else None,
                )
            refusal = refused_argument(
                authored.func, authored.arg_names[position], parameter, value
            )
            if refusal is not None:
                self._fail(argument, refusal.message, code=refusal.code)
            arguments.append((parameter.name, value))
            if reserve is not None and not record.compositional:
                shape = tensor_shape(self._value_type(value, context, argument))
                batch = (
                    tuple(shape[1][: -parameter.rank] if parameter.rank else shape[1])
                    if shape is not None
                    else ()
                )
                if batch:
                    shorter, longer = sorted((intrinsic_batch, batch), key=len)
                    if shorter and longer[-len(shorter) :] != shorter:
                        self._fail(
                            authored,
                            "Independent base parameters have incompatible batch axes",
                            code="qiec-distribution",
                        )
                    intrinsic_batch = longer
        for position, parameter, argument in bijections:
            arguments.insert(
                position,
                (
                    parameter.name,
                    self._lower_bijection(
                        argument,
                        self._applied_law(record, arguments, context, authored),
                        scope,
                        context,
                        static_bindings,
                        (*path, position),
                    ),
                ),
            )
        refusal = refused_arguments(authored.func, record.conditions, dict(arguments))
        if refusal is not None:
            place = next(
                argument
                for parameter, argument in zip(parameters, authored.args, strict=True)
                if parameter.name == refusal.parameter
            )
            self._fail(place, refusal.message, code=refusal.code)
        # A tensor of laws retains its batch indices outside Sampleable.
        # Keep the family's native event and parameter axes intact.
        positions: list[tuple[PlateAxis, Local]] = []
        inner = context
        if axes:
            for size in axes:
                index = self._shared_local("law_index", INT, inner)
                positions.append((PlateAxis(name=index.name, size=size), index))
                inner = inner.extend(index)
            arguments = [
                (
                    name,
                    self._at_positions(
                        arg,
                        param.rank,
                        tuple(positions),
                        reserve,
                        inner,
                        authored,
                        f"parameter {name!r} of {record.name!r}",
                    ),
                )
                for param, (name, arg) in zip(parameters, arguments, strict=True)
            ]
        # Use the same sample-carrier and dependent-shape rules as the kernel.
        value = DistributionValue(
            family=record.id,
            name=record.name,
            arguments=tuple(arguments),
            result_type=expected or sampleable_type(record.element),
            static_arguments=sizes,
            origin=self._origin(authored, path, "distribution"),
            plate=PlateShape(
                batch=tuple(
                    PlateAxis(name=f"__independent_batch_{i}", size=extent)
                    for i, extent in enumerate(intrinsic_batch)
                )
            ),
        )
        argument_types = {
            name: self._value_type(argument, inner, authored)
            for name, argument in arguments
        }
        try:
            result_type = _plated_sample_type(
                value, record, argument_types, families=self.distribution_families
            )
        except KernelError as error:
            if not record.event_sources and expected is None and record.event_rank:
                self._fail(
                    authored,
                    f"family {record.name!r} samples a rank-{record.event_rank} tensor "
                    "whose shape no parameter carries; annotate the position with its "
                    "Sampleable[Tensor[...]] type",
                    code=error.code,
                )
            self._fail_kernel(authored, error)
        result: Value = value.with_(result_type=result_type)
        for i in reversed(range(len(positions))):
            result = Comprehension(
                binder=positions[i][1],
                extent=axes[i],
                body=result,
                result_type=tensor_type(result_type, axes[i:]),
            )
        self._value_type(result, context, authored)
        return result

    def _applied_law(
        self,
        record: DistributionFamily,
        arguments: Sequence[tuple[str, Value]],
        context: CheckContext,
        authored: surface.LetExprCall,
    ) -> TypeExpr:
        """The type of one value of the law a family pushes through bijections.

        Parameters
        ----------
        record : DistributionFamily
            The family.
        arguments : Sequence[tuple[str, Value]]
            The law arguments lowered, by parameter name.
        context : CheckContext
            Value bindings in scope.
        authored : surface.LetExprCall
            The application, for diagnostics.

        Returns
        -------
        TypeExpr
            The sample type of the family's first law argument.

        Raises
        ------
        QiecDiagnosticError
            If the family takes no law to push.
        """
        for name, value in arguments:
            if record.parameter(name).constraint != "sampleable":
                continue
            law = sampled_element(self._value_type(value, context, authored))
            if law is not None:
                return law
        self._fail(
            authored,
            f"family {record.name!r} pushes no law through its bijections",
            code="qiec-distribution",
        )

    def _lower_bijection(
        self,
        authored: surface.LetExprNode,
        law: TypeExpr,
        scope: Telescope,
        context: CheckContext,
        static_bindings: Mapping[str, StaticArgument] | None,
        path: tuple[str | int, ...],
    ) -> Value:
        """Lower the bijections a pushforward applies to a law's values.

        Parameters
        ----------
        authored : surface.LetExprNode
            A bijector's name, its application to parameters, or a list of
            them applied first to last.
        law : TypeExpr
            The type of one value of the law pushed.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.
        path : tuple[str | int, ...]
            Structural path of the argument.

        Returns
        -------
        Value
            The bijection, or a tuple of them.

        Raises
        ------
        QiecDiagnosticError
            If the argument is not a bijection, or a link names no
            registered bijector, misapplies one, or does not take the
            shape the law or the link before it gives.
        """

        def links(item: surface.LetExprNode) -> list[BijectorLink]:
            if isinstance(item, surface.LetExprList):
                return [link for entry in item.items for link in links(entry)]
            if isinstance(item, surface.LetExprVar):
                return [BijectorLink(name=item.name)]
            if isinstance(item, surface.LetExprCall):
                names = item.arg_names or ("",) * len(item.args)
                return [
                    BijectorLink(
                        name=item.func,
                        arguments=tuple(
                            (name or None, argument)
                            for name, argument in zip(names, item.args, strict=True)
                        ),
                    )
                ]
            self._fail(
                item,
                "a pushforward's transforms are a bijector, its application to "
                "parameters, or a list of them",
                code="qiec-distribution",
            )

        split = tensor_shape(law)
        element, domain = (
            (split[0], tuple(split[1])) if split is not None else (law, ())
        )
        lowering = ChainLowering(
            lower=lambda raw, parameter: self._lower_value(
                cast(surface.LetExprNode, raw),
                scope,
                context,
                static_bindings,
                path,
                REAL
                if parameter.rank == 0 and "integer" not in parameter.constraint
                else None,
            ),
            value_type=lambda value: self._value_type(value, context, authored),
            bijectors=self.registry.bijectors,
        )
        try:
            return lower_bijection_chain(links(authored), element, domain, lowering)
        except BijectionError as error:
            self._fail(authored, str(error), code="qiec-distribution")

    def _lower_site(
        self, authored: surface.LetExprCall, expected: TypeExpr | None
    ) -> SiteValue:
        """Lower ``site("label")`` at the type its position calls for.

        Parameters
        ----------
        authored : surface.LetExprCall
            The application.
        expected : TypeExpr or None
            The ``Site`` type the surrounding term expects.

        Returns
        -------
        SiteValue
            The site.

        Raises
        ------
        QiecDiagnosticError
            If the argument is not one string literal, or the position
            fixes no ``Site`` type to give the site.
        """
        if len(authored.args) != 1 or not isinstance(
            authored.args[0], surface.LetExprString
        ):
            self._fail(
                authored,
                'site takes one string literal, as in site("x")',
                code="qiec-distribution",
            )
        if not (
            isinstance(expected, TypeApplication)
            and expected.constructor == SITE_CONSTRUCTOR
        ):
            self._fail(
                authored,
                "site needs a position that fixes its type, such as a request "
                "argument or a binding annotated `: Site[T]`",
                code="qiec-distribution",
            )
        return SiteValue(label=authored.args[0].value, result_type=expected)

    def _lower_log_density(
        self,
        authored: surface.LetExprCall,
        scope: Telescope,
        context: CheckContext,
        static_bindings: Mapping[str, StaticArgument] | None,
        path: tuple[str | int, ...],
    ) -> LogDensity:
        """Lower ``log_prob(d, x)`` to a log-density evaluation.

        Parameters
        ----------
        authored : surface.LetExprCall
            The application.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.
        path : tuple[str | int, ...]
            Structural path of the application.

        Returns
        -------
        LogDensity
            The evaluation, of type ``LogWeight``.

        Raises
        ------
        QiecDiagnosticError
            If the arity is wrong or the evaluation fails to check.
        """
        if len(authored.args) != 2:
            self._fail(
                authored,
                "log_prob takes a distribution and a value",
                code="qiec-distribution",
            )
        sampleable = self._lower_value(
            authored.args[0], scope, context, static_bindings, (*path, 0)
        )
        element = sampled_element(
            self._value_type(sampleable, context, authored.args[0])
        )
        point = self._lower_value(
            authored.args[1], scope, context, static_bindings, (*path, 1), element
        )
        value = LogDensity(
            sampleable=sampleable,
            value=point,
            origin=self._origin(authored, path, "log-density"),
        )
        self._value_type(value, context, authored)
        return value

    def _lower_log_mass(
        self,
        authored: surface.LetExprCall,
        scope: Telescope,
        context: CheckContext,
        static_bindings: Mapping[str, StaticArgument] | None,
        path: tuple[str | int, ...],
    ) -> LogMass:
        """Lower a pure measure-mass query using the existing family values.

        Parameters
        ----------
        authored : surface.LetExprCall
            The source log_mass application.
        scope : Telescope
            Static declarations in scope.
        context : CheckContext
            Value bindings in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Enclosing static refinements.
        path : tuple[str or int, ...]
            Structural source path.

        Returns
        -------
        LogMass
            A total log weight over the supplied measure.

        Raises
        ------
        QiecDiagnosticError
            If arity, family construction, or sampleable type is invalid.
        """
        if len(authored.args) != 1:
            self._fail(
                authored, "log_mass takes one distribution", code="qiec-distribution"
            )
        sampleable = self._lower_value(
            authored.args[0], scope, context, static_bindings, (*path, 0)
        )
        value = LogMass(
            sampleable=sampleable, origin=self._origin(authored, path, "log-mass")
        )
        self._value_type(value, context, authored)
        return value

    def _value_type(
        self,
        value: Value,
        context: CheckContext,
        authored: object,
    ) -> TypeExpr:
        """Infer a lowered value's type, blaming its source on failure.

        Parameters
        ----------
        value : Value
            The lowered value.
        context : CheckContext
            Value bindings in scope.
        authored : object
            The source node to blame.

        Returns
        -------
        TypeExpr
            The kernel's inferred type.

        Raises
        ------
        QiecDiagnosticError
            If the kernel rejects the value.
        """
        try:
            return infer_value(value, self.registry, context)
        except (KernelError, TypeError, ValueError, dx.ValidationError) as error:
            self._fail_kernel(authored, error, fallback="qiec-primitive")

    def _numeric_primitive(
        self,
        authored: object,
        operator: str,
        type_: TypeExpr,
        table: Mapping[TypeExpr, str],
    ) -> str:
        """Choose the primitive an operator denotes at an operand type.

        Parameters
        ----------
        authored : object
            The source node to blame.
        operator : str
            The operator, for the diagnostic.
        type_ : TypeExpr
            The operand type both sides share.
        table : Mapping[TypeExpr, str]
            Operand type to primitive name.

        Returns
        -------
        str
            The primitive's nominal name.

        Raises
        ------
        QiecDiagnosticError
            If the operator is not defined at the type.
        """
        name = table.get(type_)
        if name is None:
            self._fail(
                authored,
                phrase(
                    f"`{operator}` is not defined at ",
                    mention_type(type_),
                    "; it takes ",
                    *joined([mention_type(item) for item in table], ", "),
                    *_position_hint(operator, (type_,)),
                ),
                code="qiec-primitive",
                operand=type_,
            )
        return name

    def _element_hint(self, types: tuple[TypeExpr, ...]) -> tuple[str | Mention, ...]:
        """The hint for a builtin on numbers given an element of a finite type.

        Parameters
        ----------
        types : tuple[TypeExpr, ...]
            The argument types.

        Returns
        -------
        tuple[str | Mention, ...]
            Phrase pieces naming ``int`` for the first argument whose
            entries are elements of a finite type, or nothing when there is
            none.
        """
        for type_ in types:
            split = tensor_shape(type_)
            element = type_ if split is None else split[0]
            if element != BOOL and self._element_count(element) is not None:
                return (
                    "; an element of ",
                    mention_type(element),
                    " is not a number, and its position is written `int(...)`",
                )
        return ()

    def _builtin_primitive(
        self,
        authored: surface.LetExprCall,
        types: tuple[TypeExpr, ...],
    ) -> str:
        """Resolve a builtin application to a primitive by its argument types.

        Parameters
        ----------
        authored : surface.LetExprCall
            The application, read for its name and blamed on failure.
        types : tuple[TypeExpr, ...]
            The argument types, in order.

        Returns
        -------
        str
            The primitive's nominal name.

        Raises
        ------
        QiecDiagnosticError
            If the name is a computation rather than a builtin, is no
            builtin at all, or is applied to the wrong number or types of
            arguments.
        """
        overloads = _BUILTIN_PRIMITIVES.get(authored.func)
        if overloads is None:
            if authored.func in HOST_ONLY_BUILTINS:
                self._fail(
                    authored,
                    f"builtin {authored.func!r} is available only to native eager "
                    "execution and has no checked QIEC lowering",
                    code="qiec-builtin:host-only",
                )
            self._fail(
                authored,
                f"unknown builtin {authored.func!r}",
                code="qiec-primitive",
            )
        name = overloads.get(types) or promoted_overload(overloads, types)
        if name is None:
            self._fail(
                authored,
                phrase(
                    f"builtin {authored.func!r} is not defined at (",
                    *joined([mention_type(item) for item in types], ", "),
                    ")",
                    *self._element_hint(types),
                ),
                code="qiec-primitive",
                operand=product_type(*types),
            )
        return name

    def _primitive(
        self,
        name: str,
        arguments: tuple[Value, ...],
        authored: object,
        path: tuple[str | int, ...],
        shape: tuple[IndexTerm, ...] | None = None,
    ) -> PrimitiveApplication:
        """Build a primitive application from the registry's signature.

        Parameters
        ----------
        name : str
            The primitive's nominal name.
        arguments : tuple[Value, ...]
            The lowered arguments.
        authored : object
            The source node, for provenance.
        path : tuple[str | int, ...]
            Structural path of the application.
        shape : tuple[IndexTerm, ...] or None
            The shape the application broadcasts over, when an argument
            is a tensor.

        Returns
        -------
        PrimitiveApplication
            The application at the registry's result type, under the
            broadcast shape when there is one.
        """
        signature = primitive(name)
        result: TypeExpr = (
            signature.result if shape is None else tensor_type(signature.result, shape)
        )
        return PrimitiveApplication(
            primitive=signature.id,
            name=name,
            arguments=arguments,
            result_type=result,
            origin=self._origin(authored, path, "primitive"),
        )

    def _promoted(
        self,
        value: Value,
        type_: TypeExpr,
        other: TypeExpr,
        authored: object,
        path: tuple[str | int, ...],
    ) -> tuple[Value, TypeExpr]:
        """Convert an operand up the numeric tower beside a wider operand.

        The numeric scalars are ordered ``Int < Real < Complex``. An
        operator over two of them applies at the wider one, the narrower
        operand converted first; each conversion is explicit in the
        kernel term (``int_to_real``, ``real_to_complex``), applied over
        the operand's shape when it is a tensor.

        Parameters
        ----------
        value : Value
            The operand.
        type_ : TypeExpr
            Its type.
        other : TypeExpr
            The other operand's type.
        authored : object
            The source node.
        path : tuple[str | int, ...]
            The operand's path.

        Returns
        -------
        tuple[Value, TypeExpr]
            The operand and its type, converted when the other operand's
            element type is wider in the numeric tower.
        """
        other_split = tensor_shape(other)
        other_element = other_split[0] if other_split is not None else other
        return self._converted(value, type_, other_element, authored, path)

    def _converted(
        self,
        value: Value,
        type_: TypeExpr,
        target: TypeExpr,
        authored: object,
        path: tuple[str | int, ...],
    ) -> tuple[Value, TypeExpr]:
        """Convert a value's numeric elements up the tower to a target type.

        Parameters
        ----------
        value : Value
            The operand.
        type_ : TypeExpr
            Its type, a numeric scalar or a tensor of one.
        target : TypeExpr
            The element type to convert to.
        authored : object
            The source node.
        path : tuple[str | int, ...]
            The operand's path.

        Returns
        -------
        tuple[Value, TypeExpr]
            The converted operand and its type; the operand unchanged when
            its element is not strictly below ``target`` in the tower.
        """
        own = tensor_shape(type_)
        own_element = own[0] if own is not None else type_
        steps = NUMERIC_PROMOTIONS.get((own_element, target))
        if steps is None:
            return value, type_
        shape = tuple(own[1]) if own is not None else None
        for step in steps:
            value = self._primitive(step, (value,), authored, path, shape)
        return value, (target if shape is None else tensor_type(target, shape))

    def _broadcast_element(
        self,
        authored: object,
        operator: str,
        types: tuple[TypeExpr, ...],
    ) -> tuple[TypeExpr, tuple[IndexTerm, ...] | None]:
        """The element type an operator applies at, over a shared shape.

        Parameters
        ----------
        authored : object
            The source node to blame.
        operator : str
            The operator, for the diagnostic.
        types : tuple[TypeExpr, ...]
            The operand types, scalars or tensors.

        Returns
        -------
        tuple[TypeExpr, tuple[IndexTerm, ...] | None]
            The element type every operand shares, and the shape of the
            tensor operands, ``None`` when all are scalars.

        Raises
        ------
        QiecDiagnosticError
            If the operands' element types or tensor shapes disagree.
        """
        elements: list[TypeExpr] = []
        shape: tuple[IndexTerm, ...] | None = None
        for item in types:
            split = tensor_shape(item)
            if split is None:
                elements.append(item)
                continue
            elements.append(split[0])
            if shape is not None and tuple(split[1]) != shape:
                self._fail(
                    authored,
                    f"operands of `{operator}` are tensors of differing shapes",
                    code="qiec-primitive",
                )
            shape = tuple(split[1])
        differing = next(
            (
                item
                for item, element in zip(types[1:], elements[1:], strict=True)
                if element != elements[0]
            ),
            None,
        )
        if differing is not None:
            self._fail(
                authored,
                phrase(
                    f"operands of `{operator}` have types ",
                    *joined([mention_type(item) for item in types], " and "),
                    "; both sides must agree",
                    *_position_hint(operator, tuple(elements)),
                ),
                code="qiec-primitive",
                expected=types[0],
                actual=differing,
            )
        return elements[0], shape

    def _literal_at_position_type(
        self,
        authored: surface.LetExprNode,
        value: Value,
        type_: TypeExpr,
        other: TypeExpr,
        context: CheckContext,
    ) -> tuple[Value, TypeExpr]:
        """Read an integer literal compared with an element of ``Fin e`` at ``Fin e``.

        A literal is checked at the type its position calls for, and the
        other operand of an equality fixes that type: ``i == 2`` with
        ``i : Fin 3`` compares ``i`` with the element ``2`` of ``Fin 3``.

        Parameters
        ----------
        authored : surface.LetExprNode
            The operand as written.
        value : Value
            The operand lowered on its own.
        type_ : TypeExpr
            Its type.
        other : TypeExpr
            The other operand's type.
        context : CheckContext
            Value bindings in scope.

        Returns
        -------
        tuple[Value, TypeExpr]
            The literal at the element type of ``other`` when it is
            ``Fin e`` or a tensor of it, otherwise the operand unchanged.

        Raises
        ------
        QiecDiagnosticError
            If the literal is not a position below ``e``.
        """
        split = tensor_shape(other)
        element = other if split is None else split[0]
        if (
            fin_extent(element) is None
            or not isinstance(authored, surface.LetExprLiteral)
            or not authored.integral
        ):
            return value, type_
        literal = LiteralValue(value=int(authored.value), type=element)
        return literal, self._value_type(literal, context, authored)

    def _element_count(self, type_: TypeExpr) -> IndexTerm | None:
        """The number of elements of a finite type.

        Parameters
        ----------
        type_ : TypeExpr
            A type.

        Returns
        -------
        IndexTerm | None
            ``n`` for ``Fin n``, the size of the axis any other finite type
            names, and ``None`` for a type that is not finite.
        """
        try:
            axis = axis_dimension(type_, self._declaration_tables())
        except FiniteAxisError:
            return None
        return (
            dimension_size(axis)
            if isinstance(axis, AxisExtent | AbstractAxisExtent)
            else axis
        )

    def _lower_gather(
        self,
        source: Value,
        source_type: TypeExpr,
        authored: surface.LetExprIndex,
        scope: Telescope,
        context: CheckContext,
        static_bindings: Mapping[str, StaticArgument] | None,
        path: tuple[str | int, ...],
    ) -> Value:
        """Lower ``t[i][j]`` on a tensor to nested selections.

        Parameters
        ----------
        source : Value
            The tensor.
        source_type : TypeExpr
            Its type.
        authored : surface.LetExprIndex
            The indexing expression.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.
        path : tuple[str | int, ...]
            Structural path of the expression.

        Returns
        -------
        Value
            The selection, one gather per index.

        Raises
        ------
        QiecDiagnosticError
            If an index is not an ``Int`` or a tensor of them, or more
            indices are given than the tensor has axes.
        """
        indices = tuple(
            self._lower_value(
                index, scope, context, static_bindings, (*path, "index", position), INT
            )
            for position, index in enumerate(authored.indices)
        )
        split = tensor_shape(source_type)
        assert split is not None, "a gather selects from a tensor"
        index_types = tuple(
            self._value_type(index_value, context, index)
            for index_value, index in zip(indices, authored.indices, strict=True)
        )
        if any(
            fin_extent(item if shape is None else shape[0]) is not None
            for item in index_types
            for shape in (tensor_shape(item),)
        ):
            indices, assembled = self._select_by_position_type(
                authored, source, source_type, indices, index_types, context, path
            )
            if assembled is not None:
                return assembled
        else:
            observe_selection(
                authored,
                tuple(split[1]),
                tuple(range(len(indices))),
                self._fin_binder_axes(),
            )
        return self._gather_positions(
            source, source_type, indices, authored, context, path
        )

    def _gather_positions(
        self,
        source: Value,
        source_type: TypeExpr,
        indices: tuple[Value, ...],
        authored: surface.LetExprIndex,
        context: CheckContext,
        path: tuple[str | int, ...],
    ) -> Value:
        """Gather a tensor at positions along its axes in their order.

        Parameters
        ----------
        source : Value
            The tensor.
        source_type : TypeExpr
            Its type.
        indices : tuple[Value, ...]
            The positions, an ``Int`` or a tensor of them per leading axis.
        authored : surface.LetExprIndex
            The selection.
        context : CheckContext
            Value bindings in scope.
        path : tuple[str | int, ...]
            Structural path of the selection.

        Returns
        -------
        Value
            One gather per index, or one entry per position of the index
            tensors when several indices are given.

        Raises
        ------
        QiecDiagnosticError
            If an index is not an ``Int`` or a tensor of them, or more
            indices are given than the tensor has axes.
        """
        index_types = tuple(
            self._value_type(value, context, index)
            for value, index in zip(indices, authored.indices, strict=True)
        )
        if len(indices) > 1 and any(item != INT for item in index_types):
            return self._pointwise_gather(
                source,
                source_type,
                indices,
                index_types,
                authored,
                path,
                frozenset(local.name for local in context.locals),
            )
        value = source
        value_type = source_type
        for position, index in enumerate(authored.indices):
            split = tensor_shape(value_type)
            if split is None:
                self._fail(
                    authored,
                    f"index {position} selects from a value that is not a Tensor",
                    code="qiec-primitive",
                )
            element, dimensions = split
            index_value = indices[position]
            index_type = index_types[position]
            rest = dimensions[1:]
            if index_type == INT:
                result: TypeExpr = element if not rest else tensor_type(element, rest)
            else:
                index_shape = tensor_shape(index_type)
                if index_shape is None or index_shape[0] != INT:
                    self._fail(
                        index,
                        phrase(
                            "a tensor is indexed by an Int or an Int tensor, not ",
                            mention_type(index_type),
                            *(
                                ()
                                if self._element_count(index_type) is None
                                else (
                                    "; the position of an element of a finite type "
                                    "is written `int(x)`",
                                )
                            ),
                        ),
                        code="qiec-primitive",
                        operand=index_type,
                    )
                result = tensor_type(element, (*index_shape[1], *rest))
            value = Gather(value=value, index=index_value, result_type=result)
            value_type = result
        return value

    def _lower_kernel_application(
        self,
        authored: surface.LetExprCall,
        scope: Telescope,
        context: CheckContext,
        static_bindings: Mapping[str, StaticArgument] | None,
        path: tuple[str | int, ...],
        *,
        kernel: str | None = None,
        statics: tuple[surface.QiecStaticArgument, ...] = (),
    ) -> Value:
        """Lower a call of a registered tensor kernel.

        Positional arguments are the kernel's operands in declared order.
        A named argument is an operand when it names one, and otherwise a
        static option: a literal, or for an ``index`` option an integer
        literal or a static ``Nat`` binder in scope. Static arguments in
        brackets fill the options the kernel declares for them
        (`TensorKernelSpec.statics`), each written as an axis and read as
        that axis's dimension, so ``reindex_axis[W](x)`` moves the axis to
        ``W`` itself. A builtin whose call with options is another kernel
        (``sum(x, axis=0)`` is the kernel ``sum_axis``) names that kernel
        in ``kernel``; diagnostics name the builtin as written.

        Parameters
        ----------
        authored : surface.LetExprCall
            The call.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Locals in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.
        path : tuple[str | int, ...]
            Structural path of the call.
        kernel : str or None
            The kernel applied, when it is not the called builtin.
        statics : tuple[surface.QiecStaticArgument, ...]
            The static arguments written in brackets.

        Returns
        -------
        Value
            The checked application; for a kernel whose result holds
            positions along an axis named by a type, the elements of the
            type at those positions.

        Raises
        ------
        QiecDiagnosticError
            If an argument is repeated, the operand count is invalid, an
            option is not static, a static argument has no option to fill
            or is not an axis, or the kernel's rule refuses the call.
        """
        applied = authored.func if kernel is None else kernel
        spec = TENSOR_KERNELS[applied]
        names = authored.arg_names or ("",) * len(authored.args)
        operand_names = tuple(operand.name for operand in spec.operands)
        operands: dict[int, surface.LetExprNode] = {}
        given: dict[str, KernelOptionValue] = {}
        position = 0
        for name, argument in zip(names, authored.args, strict=True):
            if not name:
                if given or len(operands) != position:
                    self._fail(
                        authored,
                        f"{authored.func}'s positional operands precede its named "
                        "arguments",
                        code=f"kernel:{authored.func}:arguments",
                    )
                operands[position] = argument
                position += 1
                continue
            if name in operand_names:
                index = operand_names.index(name)
                if index in operands:
                    self._fail(
                        authored,
                        f"{authored.func}'s operand {name!r} is given twice",
                        code=f"kernel:{authored.func}:arguments",
                    )
                operands[index] = argument
                continue
            if name in given:
                self._fail(
                    authored,
                    f"{authored.func}'s option {name!r} is given twice",
                    code=f"kernel:{authored.func}:arguments",
                )
            given[name] = self._kernel_option(
                authored, name, argument, scope, static_bindings
            )
        if statics and len(statics) != len(spec.statics):
            wanted = (
                "no static arguments"
                if not spec.statics
                else f"{len(spec.statics)} static argument"
                f"{'s' if len(spec.statics) > 1 else ''} in brackets, its "
                + ", ".join(repr(name) for name in spec.statics)
            )
            self._fail(
                statics[min(len(spec.statics), len(statics) - 1)],
                f"{authored.func} takes {wanted}, not {len(statics)}",
                code=f"kernel:{authored.func}:arguments",
            )
        for name, static in zip(spec.statics if statics else (), statics, strict=True):
            if name in given:
                self._fail(
                    static,
                    f"{authored.func}'s option {name!r} is given both in brackets "
                    "and by name",
                    code=f"kernel:{authored.func}:arguments",
                )
            if isinstance(static, surface.QiecIndexLiteral):
                self._fail(
                    static,
                    f"{authored.func}'s static argument is an axis: write "
                    f"`Fin {static.value}`",
                    code=f"kernel:{authored.func}:option",
                )
            given[name] = self._axis_dimension(static, scope, static_bindings)
        if sorted(operands) != list(range(len(operands))):
            missing = operand_names[min(set(range(len(operand_names))) - set(operands))]
            self._fail(
                authored,
                f"{authored.func} is missing its operand {missing!r}",
                code=f"kernel:{authored.func}:arity",
            )
        try:
            check_kernel_arity(spec, len(operands))
        except KernelTypeError as error:
            self._fail_kernel(authored, error)
        # Every other operand is lowered first: a function operand is then
        # elaborated at the type its declaration derives from their types.
        lowered: dict[int, Value] = {}
        known: dict[int, TypeExpr] = {}
        for index in range(len(operands)):
            if spec.operands[index].kind == "function":
                continue
            lowered[index] = self._lower_value(
                operands[index], scope, context, static_bindings, (*path, index)
            )
            known[index] = self._value_type(lowered[index], context, operands[index])
        for index in range(len(operands)):
            declared = spec.operands[index]
            if declared.kind != "function":
                continue
            expected: TypeExpr | None = None
            if declared.expects is not None:
                try:
                    defaults = normalize_options(spec, given)
                    expected = declared.expects(
                        KernelTyping(
                            operands=tuple(
                                known.get(position)
                                for position in range(len(spec.operands))
                            ),
                            options={option.name: option.value for option in defaults},
                        )
                    )
                except KernelTypeError as error:
                    self._fail_kernel(authored, error)
            function = self._lower_value(
                operands[index],
                scope,
                context,
                static_bindings,
                (*path, index),
                expected,
            )
            lowered[index] = self._kernel_function(
                function,
                context,
                authored,
                (*path, index),
                f"{applied}_{declared.name}",
            )
            known[index] = self._value_type(lowered[index], context, operands[index])
        arguments = tuple(lowered[index] for index in range(len(operands)))
        types = tuple(known[index] for index in range(len(operands)))
        try:
            options = checked_options(applied, types, given)
            result = kernel_result_type(applied, types, options)
        except KernelTypeError as error:
            self._fail_kernel(authored, error)
        if applied in OBSERVED_KERNELS:
            observe_kernel_call(authored, applied, types, given)
        call = TensorKernel(
            kernel=applied,
            arguments=arguments,
            options=options,
            result_type=result,
        )
        if statics:
            note_written_object(self, call, statics[0])
        if spec.positions is None:
            return call
        along = spec.positions(
            KernelTyping(
                operands=types,
                options={option.name: option.value for option in options},
            )
        )
        return self._kernel_elements(call, applied, along, context, authored)

    def _kernel_elements(
        self,
        call: TensorKernel,
        kernel: str,
        along: Mapping[str, IndexTerm],
        context: CheckContext,
        authored: surface.LetExprCall,
    ) -> Value:
        """A kernel call whose positions denote elements of their axes' types.

        A kernel's positions along an axis of size ``s`` are elements of
        ``Fin s``, held as ``Int`` whatever the axis's kind. Along a
        positional axis of extent ``s`` they are the elements themselves;
        along an axis named by a finite type ``T`` each is projected onto
        the element of ``T`` at it, a projection in range by its type.

        Parameters
        ----------
        call : TensorKernel
            The checked call.
        kernel : str
            The kernel applied.
        along : Mapping[str, IndexTerm]
            Each output holding positions, the empty label for a tensor
            result, and the axis they run along.
        context : CheckContext
            Value bindings in scope.
        authored : surface.LetExprCall
            The call, the diagnostics' location.

        Returns
        -------
        Value
            The call, or the call with its positions projected onto
            elements.
        """

        def elements(positions: TypeExpr, axis: IndexTerm) -> TypeExpr | None:
            element = dimension_type(kernel, axis)
            split = tensor_shape(positions)
            if split is None:
                return None if element == positions else element
            if element == split[0]:
                return None
            return tensor_type(element, tuple(split[1])) if split[1] else element

        if not isinstance(call.result_type, RecordType):
            projected = elements(call.result_type, along[""])
            if projected is None:
                return call
            return FromOrdinal(value=call, result_type=projected)
        shared = self._shared_local(f"{kernel}_result", call.result_type, context)
        fields: list[RecordFieldValue] = []
        row: list[RowField] = []
        for field in call.result_type.row.fields:
            read: Value = FieldProjection(
                record=Var(local=shared), label=field.label, result_type=field.type
            )
            projected = (
                elements(field.type, along[field.label])
                if field.label in along
                else None
            )
            if projected is not None:
                read = FromOrdinal(value=read, result_type=projected)
            fields.append(RecordFieldValue(label=field.label, value=read))
            row.append(RowField(label=field.label, type=projected or field.type))
        body = RecordValue(
            fields=tuple(fields),
            result_type=RecordType(row=TypeRow(fields=tuple(row))),
        )
        return self._let(
            (LetBinding(binder=shared, value=call),), body, context, authored
        )

    def _kernel_function(
        self,
        function: Value,
        context: CheckContext,
        authored: surface.LetExprCall,
        path: tuple[str | int, ...],
        stem: str,
    ) -> Value:
        """A kernel's function operand as a function written in place.

        A kernel's function operand is the body the kernel runs, not a
        value that flows, so it is always a lambda: a function local or
        any other function value is written as the lambda applying it.
        Elimination then keeps the lambda in its slot, converting only the
        functions its body builds and applies.

        Parameters
        ----------
        function : Value
            The lowered operand.
        context : CheckContext
            Locals in scope.
        authored : surface.LetExprCall
            The call, for origins and diagnostics.
        path : tuple[str | int, ...]
            The operand's structural path.
        stem : str
            The name stem of the generated parameter.

        Returns
        -------
        Value
            The operand itself when it is a lambda, otherwise the lambda
            applying it.

        Raises
        ------
        QiecDiagnosticError
            If the operand is not a function.
        """
        if isinstance(function, Lambda):
            return function
        function_type = self._value_type(function, context, authored)
        if not isinstance(function_type, FunctionType):
            self._fail(
                authored,
                phrase(
                    f"{authored.func}'s operand at {path[-1]} is a function, not ",
                    mention_type(function_type),
                ),
                code=f"kernel:{authored.func}:function",
                operand=function_type,
            )
        parameter = self._shared_local(
            f"{stem}_argument", function_type.parameter, context
        )
        return Lambda(
            code=ComputationId.owned(
                self.source.module_name, declaration_of(path), "function", *path
            ),
            name=f"__{stem}",
            parameter=parameter,
            body=Apply(
                function=function,
                argument=Var(local=parameter),
                result_type=function_type.result,
                effects=function_type.effects,
                origin=self._origin(authored, path, "call"),
            ),
            result_type=function_type,
            origin=self._origin(authored, path, "function"),
        )

    def _kernel_option(
        self,
        authored: surface.LetExprCall,
        name: str,
        argument: surface.LetExprNode,
        scope: Telescope,
        static_bindings: Mapping[str, StaticArgument] | None,
    ) -> KernelOptionValue:
        """Read a static option of a tensor-kernel call.

        Parameters
        ----------
        authored : surface.LetExprCall
            The call, blamed on failure.
        name : str
            The option's name.
        argument : surface.LetExprNode
            Its authored value.
        scope : Telescope
            Static binders in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.

        Returns
        -------
        KernelOptionValue
            The literal, or the index term a static binder names.

        Raises
        ------
        QiecDiagnosticError
            If the value is not a literal or a static index.
        """
        literal = literal_option(argument)
        if literal is not None:
            return literal
        index = _static_index(argument)
        if index is not None:
            return self._lower_index(index, NAT, scope, static_bindings)
        self._fail(
            authored,
            f"{authored.func}'s option {name!r} is static: write a literal, "
            "a static Nat binder, or a size of them",
            code=f"kernel:{authored.func}:option",
        )

    def _lower_shape_builtin(
        self,
        authored: surface.LetExprCall,
        arguments: tuple[Value, ...],
        types: tuple[TypeExpr, ...],
        context: CheckContext,
        path: tuple[str | int, ...],
    ) -> Value:
        """Lower ``concat`` or ``slice`` to selections along the last axis.

        ``concat(a, b, ...)`` joins two or more tensors of one element
        type along their last axis: every leading axis agrees and the
        last extents add. ``slice(v, start, length)`` keeps the entries
        ``start`` to ``start + length - 1`` of the last axis, both bounds
        integer literals inside the axis. Each is written as one tensor of
        entries selected at literal positions, under a comprehension per
        leading axis, so every path that reads selections and tensor
        literals runs it unchanged. A ``concat`` whose last extents are
        not all literals has no fixed positions to select at, and is the
        kernel ``concat_axis`` along the last axis, whose result extent is
        the size sum of the parts' extents.

        Parameters
        ----------
        authored : surface.LetExprCall
            The call.
        arguments : tuple[Value, ...]
            The lowered arguments.
        types : tuple[TypeExpr, ...]
            Their types.
        context : CheckContext
            Value bindings in scope.
        path : tuple[str | int, ...]
            Structural path of the call, which names the binders.

        Returns
        -------
        Value
            The joined or sliced tensor.

        Raises
        ------
        QiecDiagnosticError
            If the arity is wrong, an operand is not a tensor, a slice's
            operand has no fixed last extent, the operands disagree in
            element type or leading axes, the extents of a join do not
            form a size, or a slice bound is not an integer literal
            inside the axis.
        """
        name = authored.func
        if name == "matmul":
            return self._lower_matmul(authored, arguments, types, context, path)
        if name in ("layer_norm", "rms_norm"):
            return self._lower_norm(authored, arguments, types, context, path)
        if name == "concat":
            if len(arguments) < 2:
                self._fail(
                    authored,
                    "concat joins two or more tensors along their last axis",
                    code="qiec-primitive",
                )
            joined = any(_open_last_extent(argument_type) for argument_type in types)
            observe_kernel_call(authored, "concat_axis" if joined else None, types, {})
            if joined:
                return self._concat_kernel(authored, arguments, types)
            tensors = arguments
            tensor_types = types
        else:
            if len(arguments) != 3:
                self._fail(
                    authored,
                    "slice takes a tensor, a start, and a length: slice(v, start, length)",
                    code="qiec-primitive",
                )
            tensors = arguments[:1]
            tensor_types = types[:1]
        shapes: list[tuple[TypeExpr, tuple[IndexTerm, ...], int]] = []
        lasts: list[IndexTerm] = []
        for position, (argument_type, source) in enumerate(
            zip(tensor_types, authored.args, strict=False)
        ):
            split = tensor_shape(argument_type)
            if split is None:
                hint = (
                    "; a number x joins as the one-entry vector [x]"
                    if name == "concat"
                    else ""
                )
                self._fail(
                    source,
                    phrase(
                        f"{name} acts on the last axis of a tensor, but argument "
                        f"{position + 1} is a ",
                        mention_type(argument_type),
                        hint,
                    ),
                    code="qiec-primitive",
                    operand=argument_type,
                )
            element, dimensions = split
            final = dimensions[-1]
            last = (
                final.value
                if isinstance(final, IndexLiteral) and isinstance(final.value, int)
                else None
            )
            if last is None:
                self._fail(
                    source,
                    phrase(
                        f"{name} reads the last axis of argument {position + 1} at "
                        "fixed positions, but its extent ",
                        mention_size(dimensions[-1]),
                        " is open",
                    ),
                    code="qiec-primitive",
                )
            shapes.append((element, tuple(dimensions[:-1]), last))
            lasts.append(final)
        element, leading, _ = shapes[0]
        for position, (other, other_leading, _) in enumerate(shapes[1:], start=2):
            if other != element:
                self._fail(
                    authored,
                    phrase(
                        f"concat joins tensors of one element type; argument "
                        f"{position} holds ",
                        mention_type(other),
                        ", not ",
                        mention_type(element),
                    ),
                    code="qiec-primitive",
                    expected=element,
                    actual=other,
                )
            if other_leading != leading:
                self._fail(
                    authored,
                    f"concat joins tensors whose axes before the last agree; "
                    f"argument {position} has other leading axes than the first",
                    code="qiec-primitive",
                )
        if name == "concat":
            picks: list[tuple[int, int]] = [
                (operand, entry)
                for operand, (_, _, extent) in enumerate(shapes)
                for entry in range(extent)
            ]
            try:
                width = joined_dimension("concat", tuple(lasts))
            except KernelTypeError as error:
                self._fail_kernel(authored, error)
        else:
            start = self._static_slice_bound(authored, 1, "start")
            length = self._static_slice_bound(authored, 2, "length")
            extent = shapes[0][2]
            if length < 1:
                self._fail(
                    authored.args[2],
                    f"a slice keeps at least one entry, not {length}",
                    code="qiec-primitive",
                )
            if start + length > extent:
                self._fail(
                    authored,
                    f"slice(v, {start}, {length}) reads entries {start} to "
                    f"{start + length - 1}, past the last entry of an axis of "
                    f"{extent}",
                    code="qiec-primitive",
                )
            picks = [(0, start + offset) for offset in range(length)]
            width = IndexLiteral(value=length, sort=NAT)
        # An operand that is no name is bound once, so each selection
        # reads it by name rather than repeating its construction; a
        # list literal of numbers is read entry by entry in place.
        bindings: list[LetBinding] = []
        shared: list[Value] = []
        for tensor, tensor_type_ in zip(tensors, tensor_types, strict=True):
            if isinstance(tensor, Var) or (
                isinstance(tensor, TensorValue) and not leading
            ):
                shared.append(tensor)
                continue
            local = self._shared_local(f"{name}_operand", tensor_type_, context)
            bindings.append(LetBinding(binder=local, value=tensor))
            shared.append(Var(local=local))
        body = _rebuild_last_axis(
            tuple(shared),
            tuple(lasts),
            width,
            element,
            leading,
            tuple(picks),
            path,
            frozenset(
                {
                    *(local.name for local in context.locals),
                    *(binding.binder.name for binding in bindings),
                }
            ),
        )
        return self._let(bindings, body, context, authored)

    def _computation_as_value(self, name: str) -> str:
        """The refusal of a computation's call written where a value is.

        A computation of a module shadows a builtin of its name in that
        module, so a call meant for the builtin names the computation;
        the refusal says so, and where the computation is declared.

        Parameters
        ----------
        name : str
            The computation's flat name.

        Returns
        -------
        str
            The message.
        """
        local = split_module(name)[1].rsplit(".", 1)[-1]
        binding = (
            f"bind its result with `let x <- {name}(...)` before using it as a value"
        )
        if local not in BUILTIN_REGISTRY:
            return f"{name!r} is a computation; {binding}"
        declared = [
            statement.line
            for statement in self.source.syntax.statements
            if isinstance(statement, surface.QiecComputationDecl)
            and statement.name == name
        ]
        place = f", declared at line {declared[0]}," if declared else ""
        spelled = source_spelling(name)
        return (
            f"{local!r} here names the computation {spelled!r}{place} which "
            f"shadows the builtin {local!r} in its module; rename the computation "
            "to call the builtin, or, to call the computation, bind its result "
            f"with `let x <- {spelled}(...)` before using it as a value"
        )

    def _concat_kernel(
        self,
        authored: surface.LetExprCall,
        arguments: tuple[Value, ...],
        types: tuple[TypeExpr, ...],
    ) -> TensorKernel:
        """A ``concat`` along the last axis as the kernel ``concat_axis``.

        Parameters
        ----------
        authored : surface.LetExprCall
            The call.
        arguments : tuple[Value, ...]
            The lowered parts.
        types : tuple[TypeExpr, ...]
            Their types.

        Returns
        -------
        TensorKernel
            The join, typed by the kernel's rule.

        Raises
        ------
        QiecDiagnosticError
            If the kernel's rule refuses the parts.
        """
        try:
            options = checked_options("concat_axis", types, {"axis": -1})
            result = kernel_result_type("concat_axis", types, options)
        except KernelTypeError as error:
            self._fail_kernel(authored, error)
        return TensorKernel(
            kernel="concat_axis",
            arguments=arguments,
            options=options,
            result_type=result,
        )

    def _real_tensor(
        self,
        authored: surface.LetExprCall,
        position: int,
        argument_type: TypeExpr,
        ranks: tuple[int, ...] | None = None,
    ) -> tuple[IndexTerm, ...]:
        """The dimensions of a ``Real`` tensor argument of a tensor builtin.

        Parameters
        ----------
        authored : surface.LetExprCall
            The call.
        position : int
            The argument's position.
        argument_type : TypeExpr
            Its type.
        ranks : tuple[int, ...] or None
            The ranks the argument may have, or ``None`` for any rank of
            one or more.

        Returns
        -------
        tuple[IndexTerm, ...]
            Its dimensions.

        Raises
        ------
        QiecDiagnosticError
            If the argument is not a tensor of reals of an admitted rank.
        """
        source = authored.args[position]
        split = tensor_shape(argument_type)
        if split is None or split[0] != REAL:
            self._fail(
                source,
                phrase(
                    f"{authored.func} takes a Real tensor at argument "
                    f"{position + 1}, not ",
                    mention_type(argument_type),
                ),
                code="qiec-primitive",
                operand=argument_type,
            )
        dimensions = tuple(split[1])
        if ranks is not None and len(dimensions) not in ranks:
            admitted = " or ".join(str(rank) for rank in ranks)
            self._fail(
                source,
                f"{authored.func} takes a tensor of rank {admitted} at argument "
                f"{position + 1}, not one of rank {len(dimensions)}",
                code="qiec-primitive",
            )
        return dimensions

    def _field_tensor(
        self,
        authored: surface.LetExprCall,
        position: int,
        argument_type: TypeExpr,
        ranks: tuple[int, ...] | None = None,
    ) -> tuple[TypeExpr, tuple[IndexTerm, ...]]:
        """The field and dimensions of a ``Real`` or ``Complex`` tensor argument.

        Parameters
        ----------
        authored : surface.LetExprCall
            The call.
        position : int
            The argument's position.
        argument_type : TypeExpr
            Its type.
        ranks : tuple[int, ...] or None
            The ranks the argument may have, or ``None`` for any rank of
            one or more.

        Returns
        -------
        tuple[TypeExpr, tuple[IndexTerm, ...]]
            Its element type, ``Real`` or ``Complex``, and its dimensions.

        Raises
        ------
        QiecDiagnosticError
            If the argument is not a tensor of reals or complex numbers of
            an admitted rank.
        """
        split = tensor_shape(argument_type)
        if split is not None and split[0] == COMPLEX:
            return COMPLEX, self._real_tensor(
                authored, position, tensor_type(REAL, tuple(split[1])), ranks
            )
        return REAL, self._real_tensor(authored, position, argument_type, ranks)

    def _bound_operand(
        self,
        stem: str,
        value: Value,
        type_: TypeExpr,
        context: CheckContext,
        bindings: list[LetBinding],
    ) -> Value:
        """An operand read by name, bound once when it is no name already.

        Parameters
        ----------
        stem : str
            What the local holds, as part of its name.
        value : Value
            The operand.
        type_ : TypeExpr
            Its type.
        context : CheckContext
            Value bindings in scope.
        bindings : list[LetBinding]
            The bindings the caller wraps its result in, extended in place.

        Returns
        -------
        Value
            ``value`` for a name, else a local bound to it.
        """
        if isinstance(value, Var):
            return value
        local = self._shared_local(stem, type_, context)
        bindings.append(LetBinding(binder=local, value=value))
        return Var(local=local)

    def _lower_matmul(
        self,
        authored: surface.LetExprCall,
        arguments: tuple[Value, ...],
        types: tuple[TypeExpr, ...],
        context: CheckContext,
        path: tuple[str | int, ...],
    ) -> Value:
        """Lower ``matmul(a, b)`` to sums of products over the shared axis.

        The last axis of ``a`` is summed against the row axis of
        ``b``, or its only axis when it is a vector. A right operand
        with batch axes joins the operands' batch prefixes from the
        right. A vector or matrix on the right instead acts on every
        row of ``a``.

        Parameters
        ----------
        authored : surface.LetExprCall
            The call.
        arguments : tuple[Value, ...]
            The lowered arguments.
        types : tuple[TypeExpr, ...]
            Their types.
        context : CheckContext
            Value bindings in scope.
        path : tuple[str | int, ...]
            Structural path of the call, which names the binders.

        Returns
        -------
        Value
            The product.

        Raises
        ------
        QiecDiagnosticError
            If the arity is wrong, an operand is not a tensor of numbers,
            or the contracted or shared batch axes differ.
        """
        if len(arguments) != 2:
            self._fail(
                authored,
                "matmul takes two tensors: matmul(a, b)",
                code="qiec-primitive",
            )
        left_field, left = self._field_tensor(authored, 0, types[0])
        right_field, right = self._field_tensor(authored, 1, types[1])
        field = COMPLEX if COMPLEX in (left_field, right_field) else REAL
        arguments = tuple(
            self._converted(
                argument, type_, field, authored.args[index], (*path, index)
            )[0]
            for index, (argument, type_) in enumerate(
                zip(arguments, types, strict=True)
            )
        )
        right_batch = right[:-2]
        left_batch = left[:-2] if right_batch else ()
        contracted = right[len(right_batch)]
        if left[-1] != contracted:
            self._fail(
                authored,
                phrase(
                    "matmul sums the last axis of its first argument, of extent ",
                    mention_size(left[-1]),
                    ", against its second argument's contracted axis, of extent ",
                    mention_size(contracted),
                    "; they differ",
                ),
                code="qiec-primitive",
            )
        try:
            batch = broadcast_batch("matmul", left_batch, right_batch)
        except KernelTypeError as error:
            self._fail_kernel(authored, error)
        return self._finite_contraction(
            authored, arguments, left, right, context, path, field=field, batch=batch
        )

    def _lower_arrow_operation(
        self,
        authored: surface.LetExprNode,
        operation: _ArrowOperation,
        scope: Telescope,
        context: CheckContext,
        static_bindings: Mapping[str, StaticArgument] | None,
        path: tuple[str | int, ...],
    ) -> Value:
        """Apply a checked operation to already evaluated rank-two tables."""
        assert self._program_state is not None
        self._mark_checked_program()
        noisy_or = self._arrow_uses_noisy_or(authored, operation)
        operands: list[tuple[Value, tuple[IndexTerm, IndexTerm]]] = []
        for position, (operand, arrow) in enumerate(operation.operands):
            side = (
                ("left", "right")[position] if operation.kind == "compose" else position
            )
            value = self._lower_value(
                operand, scope, context, static_bindings, (*path, side)
            )
            actual = self._value_type(value, context, operand)
            if actual != arrow.tensor:
                self._fail(
                    operand,
                    phrase(
                        "finite arrow has type ",
                        mention_type(actual),
                        "; its endpoints require ",
                        mention_type(arrow.tensor),
                    ),
                    code="qiec-arrow",
                    expected=arrow.tensor,
                    actual=actual,
                )
            operands.append((value, (arrow.domain.size, arrow.codomain.size)))
        if operation.kind == "compose":
            assert isinstance(authored, surface.LetExprBinOp)
            (first, left), (second, right) = (
                operands if authored.op == ">>" else operands[::-1]
            )
            return self._finite_contraction(
                authored, (first, second), left, right, context, path, noisy_or=noisy_or
            )
        if operation.kind == "fan" and len(operands) == 1:
            return operands[0][0]

        bindings: list[LetBinding] = []
        tables = tuple(
            self._bound_operand(
                "arrow_table", value, tensor_type(REAL, dimensions), context, bindings
            )
            for value, dimensions in operands
        )
        rows, columns = operation.arrow.domain.size, operation.arrow.codomain.size
        row = self._shared_local("arrow_row", INT, context)
        column = self._shared_local("arrow_column", INT, context)
        i, j = Var(local=row), Var(local=column)

        def entry(position: int, source: Value, target: Value) -> Value:
            table = tables[position]
            width = operands[position][1][1]
            line = Gather(
                value=table, index=source, result_type=tensor_type(REAL, (width,))
            )
            return Gather(value=line, index=target, result_type=REAL)

        if operation.kind == "dagger":
            body = entry(0, j, i)
        elif operation.kind == "trace":
            assert operation.feedback is not None
            row_count, column_count = _fixed_extent(rows), _fixed_extent(columns)
            assert row_count is not None and column_count is not None
            diagonal = self._shared_local("arrow_diagonal", INT, context)
            feedback = Var(local=diagonal)

            def offset(index: Value, width: int, side: str) -> Value:
                start = self._primitive(
                    "mul_int",
                    (feedback, self._int(width)),
                    authored,
                    (*path, side, "offset"),
                )
                return self._primitive(
                    "add_int", (start, index), authored, (*path, side, "index")
                )

            body = self._finite_join(
                entry(
                    0, offset(i, row_count, "row"), offset(j, column_count, "column")
                ),
                diagonal,
                operation.feedback.size,
                authored,
                path,
                noisy_or=noisy_or,
            )
        else:
            row_extents = tuple(dimensions[0] for _, dimensions in operands)
            column_extents = tuple(dimensions[1] for _, dimensions in operands)
            inputs = (
                (i,) * len(operands)
                if operation.kind == "fan"
                else self._arrow_digits(i, row_extents, authored, (*path, "rows"))
            )
            outputs = self._arrow_digits(
                j, column_extents, authored, (*path, "columns")
            )
            entries = tuple(
                entry(k, a, b)
                for k, (a, b) in enumerate(zip(inputs, outputs, strict=True))
            )
            body = entries[0]
            for position, item in enumerate(entries[1:], 1):
                body = self._primitive(
                    "mul_real", (body, item), authored, (*path, "product", position)
                )
        return self._let(
            bindings,
            Comprehension(
                binder=row,
                extent=rows,
                body=Comprehension(
                    binder=column,
                    extent=columns,
                    body=body,
                    result_type=tensor_type(REAL, (columns,)),
                ),
                result_type=operation.arrow.tensor,
            ),
            context,
            authored,
        )

    def _arrow_digits(
        self,
        index: Value,
        extents: tuple[IndexTerm, ...],
        authored: object,
        path: tuple[str | int, ...],
    ) -> tuple[Value, ...]:
        """Split a row-major product index into the indices of its operands."""
        digits: list[Value] = []
        for position in reversed(range(1, len(extents))):
            extent = _fixed_extent(extents[position])
            assert extent is not None
            # A zero factor makes the result empty. A nonzero divisor keeps
            # the generated expression defined on backends that stage it.
            divisor = self._int(max(1, extent))
            digits.append(
                self._primitive(
                    "mod_int",
                    (index, divisor),
                    authored,
                    (*path, position, "remainder"),
                )
            )
            index = self._primitive(
                "div_int", (index, divisor), authored, (*path, position, "quotient")
            )
        return (index, *reversed(digits))

    def _finite_contraction(
        self,
        authored: surface.LetExprNode,
        arguments: tuple[Value, ...],
        left: tuple[IndexTerm, ...],
        right: tuple[IndexTerm, ...],
        context: CheckContext,
        path: tuple[str | int, ...],
        *,
        noisy_or: bool = False,
        field: TypeExpr = REAL,
        batch: tuple[IndexTerm, ...] = (),
    ) -> Value:
        """Contract compatible tensors of one field over one positional axis.

        Parameters
        ----------
        authored : surface.LetExprNode
            The source node.
        arguments : tuple[Value, ...]
            The two operands, both of the field.
        left, right : tuple[IndexTerm, ...]
            Their axes; the last of ``left`` is summed against the row
            axis of ``right``, after any right batch prefix.
        context : CheckContext
            Value bindings in scope.
        path : tuple[str | int, ...]
            Structural path of the operation, which names the binders.
        noisy_or : bool
            Whether the join is the noisy-or of a fuzzy rule (``Real`` only).
        field : TypeExpr
            The operands' element type, ``Real`` or ``Complex``.
        batch : tuple[IndexTerm, ...]
            The checked, right-aligned batch prefix when the right operand
            is batched.

        Returns
        -------
        Value
            The contraction.
        """
        bindings: list[LetBinding] = []
        a = self._bound_operand(
            "matmul_left", arguments[0], tensor_type(field, left), context, bindings
        )
        b = self._bound_operand(
            "matmul_right", arguments[1], tensor_type(field, right), context, bindings
        )
        stem = "_".join(str(item) for item in path)
        taken = {local.name for local in context.locals} | {
            binding.binder.name for binding in bindings
        }

        def fresh(role: str) -> Local:
            """Allocate a fresh integer binder for one local comprehension.

            Parameters
            ----------
            role : str
                Binder role within the enclosing operation.

            Returns
            -------
            Local
                Fresh integer local absent from the occupied names.
            """
            name = f"__{stem}_{role}"
            suffix = 0
            while name in taken:
                suffix += 1
                name = f"__{stem}_{role}_{suffix}"
            taken.add(name)
            return Local(name=name, type=INT)

        left_batch = max(0, len(left) - 2) if batch else 0
        right_batch = max(0, len(right) - 2)
        leading = (*batch, *left[left_batch:-1])
        lead_binders = [fresh(f"row{axis}") for axis in range(len(leading))]
        row: Value = a
        for axis, binder in enumerate(lead_binders[len(batch) - left_batch :]):
            row = Gather(
                value=row,
                index=Var(local=binder),
                result_type=tensor_type(field, left[axis + 1 :]),
            )
        for axis, binder in enumerate(
            lead_binders[len(batch) - right_batch : len(batch)]
        ):
            b = Gather(
                value=b,
                index=Var(local=binder),
                result_type=tensor_type(field, right[axis + 1 :]),
            )
        inner = fresh("inner")
        column = fresh("column") if len(right) >= 2 else None
        right_entry: Value = Gather(
            value=b,
            index=Var(local=inner),
            result_type=field if column is None else tensor_type(field, right[-1:]),
        )
        if column is not None:
            right_entry = Gather(
                value=right_entry, index=Var(local=column), result_type=field
            )
        product = self._primitive(
            "mul_complex" if field == COMPLEX else "mul_real",
            (Gather(value=row, index=Var(local=inner), result_type=field), right_entry),
            authored,
            (*path, "product"),
        )
        body = self._finite_join(
            product, inner, left[-1], authored, path, noisy_or=noisy_or, field=field
        )
        trailing: tuple[IndexTerm, ...] = ()
        if column is not None:
            trailing = (right[-1],)
            body = Comprehension(
                binder=column,
                extent=right[-1],
                body=body,
                result_type=tensor_type(field, trailing),
            )
        for axis in reversed(range(len(leading))):
            body = Comprehension(
                binder=lead_binders[axis],
                extent=leading[axis],
                body=body,
                result_type=tensor_type(field, (*leading[axis:], *trailing)),
            )
        return self._let(bindings, body, context, authored)

    def _finite_join(
        self,
        entry: Value,
        binder: Local,
        extent: IndexTerm,
        authored: object,
        path: tuple[str | int, ...],
        *,
        noisy_or: bool,
        field: TypeExpr = REAL,
    ) -> Value:
        """Join one finite axis with the numerical convention of its rule.

        Parameters
        ----------
        entry : Value
            The entry at the binder.
        binder : Local
            The axis's binder.
        extent : IndexTerm
            The axis.
        authored : object
            The source node.
        path : tuple[str | int, ...]
            Structural path, which names the primitives.
        noisy_or : bool
            Whether the join is the noisy-or of a fuzzy rule (``Real`` only).
        field : TypeExpr
            The entries' element type.

        Returns
        -------
        Value
            The sum over the axis, or the noisy-or of the entries.
        """
        if noisy_or:
            from quivers.core._util import EPS

            # Match ProductFuzzy's clamp and log-complement calculation,
            # keeping every join's sum in its own comprehension.
            lower = LiteralValue(value=0.0, type=REAL)
            upper = LiteralValue(value=1.0 - EPS, type=REAL)
            entry = self._primitive(
                "max_real", (entry, lower), authored, (*path, "lower")
            )
            entry = self._primitive(
                "min_real", (entry, upper), authored, (*path, "upper")
            )
            entry = self._primitive("neg_real", (entry,), authored, (*path, "negative"))
            entry = self._primitive("log1p", (entry,), authored, (*path, "complement"))
        body: Value = Reduction(
            operator="sum",
            value=Comprehension(
                binder=binder,
                extent=extent,
                body=entry,
                result_type=tensor_type(field, (extent,)),
            ),
            result_type=field,
        )
        if noisy_or:
            body = self._primitive("expm1", (body,), authored, (*path, "join"))
            body = self._primitive("neg_real", (body,), authored, (*path, "result"))
        return body

    def _lower_norm(
        self,
        authored: surface.LetExprCall,
        arguments: tuple[Value, ...],
        types: tuple[TypeExpr, ...],
        context: CheckContext,
        path: tuple[str | int, ...],
    ) -> Value:
        """Lower ``layer_norm`` or ``rms_norm`` to row statistics and a quotient.

        Each row along the last axis is normalized: ``layer_norm(v)`` is
        ``(v - mean(v)) / sqrt(mean((v - mean(v))^2) + eps)``, the biased
        variance as ``torch.nn.functional.layer_norm`` computes it, and
        ``rms_norm(v)`` is ``v / sqrt(mean(v^2) + eps)``. ``eps`` is a real
        literal, ``1e-5`` and ``1e-6`` when omitted. The row statistics
        are bound once, as tensors over the leading axes.

        Parameters
        ----------
        authored : surface.LetExprCall
            The call.
        arguments : tuple[Value, ...]
            The lowered arguments.
        types : tuple[TypeExpr, ...]
            Their types.
        context : CheckContext
            Value bindings in scope.
        path : tuple[str | int, ...]
            Structural path of the call, which names the binders.

        Returns
        -------
        Value
            The normalized tensor, of the argument's shape.

        Raises
        ------
        QiecDiagnosticError
            If the arity is wrong, the argument is not a tensor of reals,
            or ``eps`` is not a positive real literal.
        """
        name = authored.func
        if len(arguments) not in (1, 2):
            self._fail(
                authored,
                f"{name} takes a tensor and an optional eps: {name}(v) or "
                f"{name}(v, 0.00001)",
                code="qiec-primitive",
            )
        dimensions = self._real_tensor(authored, 0, types[0])
        eps = LAYER_NORM_EPS if name == "layer_norm" else RMS_NORM_EPS
        if len(arguments) == 2:
            given = authored.args[1]
            if (
                not isinstance(given, surface.LetExprLiteral)
                or given.integral
                or given.value <= 0.0
            ):
                self._fail(
                    given,
                    f"the eps of {name} is a positive real literal, such as 0.00001",
                    code="qiec-primitive",
                )
            eps = float(given.value)
        leading = dimensions[:-1]
        width = dimensions[-1]
        bindings: list[LetBinding] = []
        source = self._bound_operand(
            f"{name}_input", arguments[0], types[0], context, bindings
        )
        stem = "_".join(str(item) for item in path)
        taken = {local.name for local in context.locals} | {
            binding.binder.name for binding in bindings
        }

        def fresh(role: str) -> Local:
            """Allocate a fresh integer binder for one local comprehension.

            Parameters
            ----------
            role : str
                Binder role within the enclosing operation.

            Returns
            -------
            Local
                Fresh integer local absent from the occupied names.
            """
            local_name = f"__{stem}_{role}"
            suffix = 0
            while local_name in taken:
                suffix += 1
                local_name = f"__{stem}_{role}_{suffix}"
            taken.add(local_name)
            return Local(name=local_name, type=INT)

        def entrywise(
            role: str, entry: Callable[[Value, tuple[Var, ...], Var], Value]
        ) -> Value:
            # A tensor of the argument's shape whose entry at a row and
            # position is `entry(row, row binders, position)`.
            """Build a tensor from an entry expression over rows and positions.

            Parameters
            ----------
            role : str
                Local naming role.
            entry : Callable[[Value, tuple[Var, ...], Var], Value]
                Entry builder receiving the row, row indices, and final-axis position.

            Returns
            -------
            Value
                Comprehension with the original tensor shape.
            """
            lead = [fresh(f"{role}_row{axis}") for axis in range(len(leading))]
            position = fresh(f"{role}_entry")
            row: Value = source
            for axis, binder in enumerate(lead):
                row = Gather(
                    value=row,
                    index=Var(local=binder),
                    result_type=tensor_type(REAL, dimensions[axis + 1 :]),
                )
            body: Value = Comprehension(
                binder=position,
                extent=width,
                body=entry(
                    row,
                    tuple(Var(local=binder) for binder in lead),
                    Var(local=position),
                ),
                result_type=tensor_type(REAL, (width,)),
            )
            for axis in reversed(range(len(leading))):
                body = Comprehension(
                    binder=lead[axis],
                    extent=leading[axis],
                    body=body,
                    result_type=tensor_type(REAL, dimensions[axis:]),
                )
            return body

        def at_row(statistic: Value, rows: tuple[Var, ...]) -> Value:
            # The statistic of one row: a number for a vector argument,
            # else an entry of the tensor over the leading axes.
            """Select the statistic at one tuple of row indices.

            Parameters
            ----------
            statistic : Value
                Scalar or leading-axis statistic tensor.
            rows : tuple[Var, ...]
                Indices selecting one row.

            Returns
            -------
            Value
                Scalar statistic of that row.
            """
            value = statistic
            for axis, row in enumerate(rows):
                rest = leading[axis + 1 :]
                value = Gather(
                    value=value,
                    index=row,
                    result_type=REAL if not rest else tensor_type(REAL, rest),
                )
            return value

        def mul(left: Value, right: Value, role: str) -> Value:
            """Lower one checked scalar multiplication.

            Parameters
            ----------
            left, right : Value
                Real scalar operands.
            role : str
                Structural path role for this multiplication.

            Returns
            -------
            Value
                Checked multiplication value.
            """
            return self._primitive("mul_real", (left, right), authored, (*path, role))

        def statistic(role: str, rows_of: Value) -> Local:
            # The mean of each row of `rows_of`, bound once.
            """Bind each row mean once for subsequent normalization.

            Parameters
            ----------
            role : str
                Local statistic naming role.
            rows_of : Value
                Tensor whose final axis is averaged.

            Returns
            -------
            Local
                Bound row-statistic local.
            """
            local = self._shared_local(
                f"{name}_{role}",
                REAL if not leading else tensor_type(REAL, leading),
                context,
            )
            bindings.append(
                LetBinding(
                    binder=local,
                    value=_last_axis_reduction(
                        "mean",
                        rows_of,
                        (REAL, dimensions),
                        (*path, role),
                        frozenset(taken),
                    ),
                )
            )
            taken.add(local.name)
            return local

        offset = LiteralValue(value=eps, type=REAL)
        if name == "layer_norm":
            mean = statistic("mean", source)
            centered_local = self._shared_local(f"{name}_centered", types[0], context)
            bindings.append(
                LetBinding(
                    binder=centered_local,
                    value=entrywise(
                        "center",
                        lambda row, rows, position: self._primitive(
                            "sub_real",
                            (
                                Gather(value=row, index=position, result_type=REAL),
                                at_row(Var(local=mean), rows),
                            ),
                            authored,
                            (*path, "center"),
                        ),
                    ),
                )
            )
            taken.add(centered_local.name)
            centered: Value = Var(local=centered_local)
        else:
            centered = source
        squares = entrywise(
            "square",
            lambda row, rows, position: mul(
                Gather(
                    value=_rows_of(centered, rows, dimensions),
                    index=position,
                    result_type=REAL,
                ),
                Gather(
                    value=_rows_of(centered, rows, dimensions),
                    index=position,
                    result_type=REAL,
                ),
                "square",
            ),
        )
        spread = statistic("spread", squares)
        return self._let(
            bindings,
            entrywise(
                "normalized",
                lambda row, rows, position: self._primitive(
                    "div_real",
                    (
                        Gather(
                            value=_rows_of(centered, rows, dimensions),
                            index=position,
                            result_type=REAL,
                        ),
                        self._primitive(
                            "sqrt",
                            (
                                self._primitive(
                                    "add_real",
                                    (at_row(Var(local=spread), rows), offset),
                                    authored,
                                    (*path, "offset"),
                                ),
                            ),
                            authored,
                            (*path, "root"),
                        ),
                    ),
                    authored,
                    (*path, "quotient"),
                ),
            ),
            context,
            authored,
        )

    def _static_slice_bound(
        self, authored: surface.LetExprCall, position: int, role: str
    ) -> int:
        """Read a slice bound, which is an integer literal.

        Parameters
        ----------
        authored : surface.LetExprCall
            The ``slice`` call.
        position : int
            The argument's position.
        role : str
            ``"start"`` or ``"length"``, for the message.

        Returns
        -------
        int
            The bound.

        Raises
        ------
        QiecDiagnosticError
            If the argument is not an integer literal.
        """
        argument = authored.args[position]
        if isinstance(argument, surface.LetExprLiteral) and argument.integral:
            return int(argument.value)
        self._fail(
            argument,
            f"the {role} of a slice is a non-negative integer literal"
            + (
                " or an Int computed at run time"
                if role == "start"
                else ", so the slice's extent is known where it is checked"
            ),
            code="qiec-primitive",
        )

    def _pointwise_gather(
        self,
        source: Value,
        source_type: TypeExpr,
        indices: tuple[Value, ...],
        index_types: tuple[TypeExpr, ...],
        authored: surface.LetExprIndex,
        path: tuple[str | int, ...],
        occupied: frozenset[str],
    ) -> Value:
        """Lower ``t[e_1, ..., e_k]`` with index tensors to one entry per position.

        The subscript reads its indices together, one entry per position
        of the index tensors, as `_pointwise_selection` describes; this
        method reports a misfit at the subscript.

        Parameters
        ----------
        source : Value
            The tensor selected from.
        source_type : TypeExpr
            Its type.
        indices : tuple[Value, ...]
            The lowered indices, outermost axis first.
        index_types : tuple[TypeExpr, ...]
            Their types.
        authored : surface.LetExprIndex
            The subscript, for diagnostics.
        path : tuple[str | int, ...]
            Structural path of the subscript, which names the binders.
        occupied : frozenset[str]
            The names of the locals in scope.

        Returns
        -------
        Value
            The selection.

        Raises
        ------
        QiecDiagnosticError
            If the tensor has fewer axes than indices, an index is
            neither an ``Int`` nor an ``Int`` tensor, or the index
            tensors differ in shape.
        """
        try:
            return _pointwise_selection(
                source, source_type, indices, index_types, path, occupied
            )
        except _PointwiseGatherError as error:
            self._fail(authored, str(error), code="qiec-primitive")

    def _lower_factor(
        self,
        authored: surface.LetExprFactor,
        scope: Telescope,
        context: CheckContext,
        static_bindings: Mapping[str, StaticArgument] | None,
        path: tuple[str | int, ...],
    ) -> Value:
        """Lower a ``factor`` expression to nested comprehensions.

        Parameters
        ----------
        authored : surface.LetExprFactor
            The expression.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.
        path : tuple[str | int, ...]
            Structural path of the expression.

        Returns
        -------
        Value
            A comprehension per binder, innermost last. The case form
            stacks the branches in index order, binding each branch's
            index to its label.

        Raises
        ------
        QiecDiagnosticError
            If a binder's axis has no static extent, or the case labels
            do not cover the axis exactly.
        """
        binders = list(authored.binders)
        if not binders:
            self._fail(
                authored, "a factor names at least one binder", code="qiec-primitive"
            )
        if authored.cases:
            if len(binders) != 1:
                self._fail(
                    authored,
                    "a case-structured factor has one binder",
                    code="qiec-primitive",
                )
            binder = binders[0]
            extent = _fixed_extent(self._factor_extent(binder, authored))
            if extent is None:
                self._fail(
                    authored,
                    f"a case-structured factor needs a fixed extent, but binder "
                    f"{binder.var!r} ranges over the object parameter "
                    f"{getattr(binder.index, 'name', binder.index.kind)!r}",
                    code="qiec-primitive",
                )
            labels = sorted(case.label for case in authored.cases)
            if labels != list(range(extent)):
                self._fail(
                    authored,
                    f"factor cases label {labels}, not every index below {extent}",
                    code="qiec-primitive",
                )
            local = Local(name=binder.var, type=INT)
            inner = context.extend(local)
            ordered = sorted(authored.cases, key=lambda case: case.label)
            entries = tuple(
                _replace_locals(
                    self._lower_value(
                        case.value,
                        scope,
                        inner,
                        static_bindings,
                        (*path, "cases", case.label),
                    ),
                    {local: LiteralValue(value=case.label, type=INT)},
                )
                for case in ordered
            )
            types = [
                self._value_type(entry, context, case.value)
                for entry, case in zip(entries, ordered, strict=True)
            ]
            if any(item != types[0] for item in types[1:]):
                self._fail(
                    authored, "factor cases differ in type", code="qiec-primitive"
                )
            inner_shape = tensor_shape(types[0])
            result = (
                tensor_type(types[0], (IndexLiteral(value=extent, sort=NAT),))
                if inner_shape is None
                else tensor_type(
                    inner_shape[0],
                    (IndexLiteral(value=extent, sort=NAT), *inner_shape[1]),
                )
            )
            return TensorValue(items=entries, result_type=result)
        body_context = context
        locals_: list[Local] = []
        for binder in binders:
            local = Local(name=binder.var, type=INT)
            locals_.append(local)
            body_context = body_context.extend(local)
        assert authored.body is not None
        value = self._lower_value(
            authored.body, scope, body_context, static_bindings, (*path, "body")
        )
        value_type = self._value_type(value, body_context, authored.body)
        for binder, local in reversed(list(zip(binders, locals_, strict=True))):
            extent = _extent(self._factor_extent(binder, authored))
            inner_shape = tensor_shape(value_type)
            result = (
                tensor_type(value_type, (extent,))
                if inner_shape is None
                else tensor_type(inner_shape[0], (extent, *inner_shape[1]))
            )
            value = Comprehension(
                binder=local, extent=extent, body=value, result_type=result
            )
            note_written_object(self, value, binder.index)
            value_type = result
        return value

    def _factor_extent(
        self, binder: surface.LetFactorBinder, authored: object
    ) -> int | IndexVariable:
        """The extent of a factor binder's axis.

        Parameters
        ----------
        binder : surface.LetFactorBinder
            The binder.
        authored : object
            The source node to blame.

        Returns
        -------
        int | IndexVariable
            The axis's cardinality, or the index variable a program
            template binds for an object parameter's size.

        Raises
        ------
        QiecDiagnosticError
            If the axis names no object with a known extent.
        """
        index = binder.index
        if isinstance(index, surface.TypeName) and index.name.isdigit():
            return int(index.name)
        info = _object_expr_info(index, self._program_objects)
        if info is None or info.extent is None:
            self._fail(
                authored,
                f"factor binder {binder.var!r} ranges over {getattr(index, 'name', index.kind)!r}, "
                "which has no static extent",
                code="qiec-primitive",
            )
        return info.extent

    def _lower_macro_application(
        self,
        macro: surface.LetExprLambda,
        authored: surface.LetExprCall,
        scope: Telescope,
        context: CheckContext,
        static_bindings: Mapping[str, StaticArgument] | None,
        path: tuple[str | int, ...],
        expected: TypeExpr | None,
    ) -> Value:
        """Lower the application of a lambda-bound name to its argument.

        An argument that is a variable or a literal, or one the body
        reads once outside any lambda or ``factor``, is substituted for
        the parameter. Any other argument is lowered once and bound by a
        :class:`LetValue` that every read of the parameter refers to, so
        nested applications of a body that reads its parameter several
        times lower to a term linear in the nesting depth.

        Parameters
        ----------
        macro : surface.LetExprLambda
            The lambda a `let` bound.
        authored : surface.LetExprCall
            The application.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.
        path : tuple[str | int, ...]
            Structural path of the application.
        expected : TypeExpr or None
            The type the position calls for, passed to the body.

        Returns
        -------
        Value
            The lowered body at the argument.

        Raises
        ------
        QiecDiagnosticError
            If the argument count differs from the parameter count.
        """
        if len(authored.args) != 1:
            self._fail(
                authored,
                f"{authored.func!r} takes 1 argument, got {len(authored.args)}",
                code="qiec-primitive",
            )
        argument = authored.args[0]
        if _atomic(argument) or not _reads_repeatedly(macro.param, macro.body):
            return self._lower_value(
                _substitute_let(macro.body, {macro.param: argument}),
                scope,
                context,
                static_bindings,
                path,
                expected,
            )
        value = self._lower_value(
            argument, scope, context, static_bindings, (*path, "argument")
        )
        shared = self._shared_local(
            "argument", self._value_type(value, context, argument), context
        )
        body = self._lower_value(
            _substitute_let(
                macro.body,
                {
                    macro.param: surface.LetExprVar(
                        name=shared.name, line=authored.line, col=authored.col
                    )
                },
            ),
            scope,
            context.extend(shared),
            static_bindings,
            path,
            expected,
        )
        return self._let(
            (LetBinding(binder=shared, value=value),), body, context, authored
        )

    def _lower_computation_head(
        self,
        authored: surface.QiecComputation,
        scope: Telescope,
        context: CheckContext,
        path: tuple[str | int, ...],
        static_bindings: Mapping[str, StaticArgument] | None = None,
    ) -> Computation:
        """Lower an authored computation.

        Parameters
        ----------
        authored : surface.QiecComputation
            The authored computation.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        path : tuple[str | int, ...]
            Structural path, entering derived identities and provenance.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.

        Returns
        -------
        Computation
            The lowered computation.

        Raises
        ------
        QiecDiagnosticError
            If the computation is malformed, names something undeclared, or fails to check as it is built.
        """
        if isinstance(authored, surface.QiecReturnComputation):
            return Return(
                value=self._lower_value(
                    authored.value,
                    scope,
                    context,
                    static_bindings,
                    (*path, "value"),
                    self._expected_result,
                )
            )
        if isinstance(authored, surface.QiecBindComputation):
            annotation = (
                None
                if authored.binder.type_expr is None
                else self._lower_type(authored.binder.type_expr, scope, static_bindings)
            )
            with self._expect_result(annotation):
                first = self._lower_computation(
                    authored.first, scope, context, (*path, "first"), static_bindings
                )
            try:
                inferred = infer_computation(first, self.registry, context)
            except (KernelError, TypeError, ValueError, dx.ValidationError) as error:
                self._fail_kernel(authored.first, error)
            binder_type = inferred.result if annotation is None else annotation
            binder = Local(name=authored.binder.name, type=binder_type)
            then_context = context.extend(binder)
            return Bind(
                binder=binder,
                first=first,
                then=self._lower_computation(
                    authored.then,
                    scope,
                    then_context,
                    (*path, "then"),
                    static_bindings,
                ),
            )
        if isinstance(authored, surface.QiecSequenceComputation):
            with self._expect_result(None):
                first = self._lower_computation(
                    authored.first, scope, context, (*path, "first"), static_bindings
                )
            try:
                inferred = infer_computation(first, self.registry, context)
            except (KernelError, TypeError, ValueError, dx.ValidationError) as error:
                self._fail_kernel(authored.first, error)
            name = self._fresh_sequence_name(context, path)
            binder = Local(name=name, type=inferred.result)
            return Bind(
                binder=binder,
                first=first,
                then=self._lower_computation(
                    authored.then,
                    scope,
                    context.extend(binder),
                    (*path, "then"),
                    static_bindings,
                ),
            )
        if isinstance(authored, surface.QiecPerformComputation):
            request = authored.request
            instance = self.instances.get(request.instance)
            if instance is None:
                self._fail(
                    request,
                    f"unknown effect instance {request.instance!r}",
                    code="qiec-unhandled-effect",
                )
            definition = self.registry.effects[instance.entry.effect.id]
            operation = next(
                (
                    item
                    for item in definition.operations
                    if item.name == request.operation
                ),
                None,
            )
            if operation is None:
                self._fail(
                    request,
                    f"effect {definition.ref.name!r} has no operation "
                    f"{request.operation!r}",
                    code="qiec-handler",
                )
            if len(request.arguments) != len(operation.arguments):
                self._fail(
                    request,
                    f"operation {operation.name!r} takes {len(operation.arguments)} "
                    f"argument(s), got {len(request.arguments)}",
                    code="qiec-call-arity",
                )
            if operation.telescope and not request.static_arguments:
                local_names = {binder.name for binder in operation.telescope}
                in_scope = tuple(
                    (binder, argument)
                    for binder, argument in zip(
                        definition.telescope,
                        instance.entry.effect.arguments,
                        strict=True,
                    )
                    if binder.name not in local_names
                )
                outside = instantiate_telescope(
                    tuple(binder for binder, _ in in_scope),
                    tuple(argument for _, argument in in_scope),
                )
                expected = self._expected_result
                static_arguments = self._infer_application_statics(
                    request,
                    operation.telescope,
                    request.arguments,
                    tuple(
                        substitute_type(parameter.type, outside)
                        for parameter in operation.arguments
                    ),
                    scope,
                    context,
                    static_bindings,
                    path,
                    subject=f"operation {operation.name!r}",
                    evidence=(
                        (substitute_type(operation.result_type, outside), expected),
                    )
                    if expected is not None
                    else (),
                )
            elif len(request.static_arguments) != len(operation.telescope):
                self._fail(
                    request,
                    f"operation {operation.name!r} expects "
                    f"{len(operation.telescope)} static arguments",
                    code="qiec-call-arity",
                )
            else:
                static_arguments = tuple(
                    self._lower_static_argument(
                        argument, binder, scope, static_bindings
                    )
                    for argument, binder in zip(
                        request.static_arguments, operation.telescope, strict=True
                    )
                )
            outer = instantiate_telescope(
                definition.telescope, instance.entry.effect.arguments
            )
            parameter_types, result_type = instantiate_operation(
                operation, static_arguments, outer
            )
            return Perform(
                request=EffectRequest(
                    instance=instance.entry.instance,
                    effect=instance.entry.effect,
                    operation=operation.id,
                    static_arguments=static_arguments,
                    arguments=tuple(
                        self._lower_value(
                            value,
                            scope,
                            context,
                            static_bindings,
                            (*path, position),
                            parameter_type,
                        )
                        for position, (value, parameter_type) in enumerate(
                            zip(request.arguments, parameter_types, strict=True)
                        )
                    ),
                    result_type=result_type,
                    origin=SiteProvenance(
                        origin=self._origin(request, path, "effect-request")
                    ),
                )
            )
        if isinstance(authored, surface.QiecHandleComputation):
            instance = self.instances.get(authored.instance)
            if instance is None:
                self._fail(
                    authored,
                    f"unknown effect instance {authored.instance!r}",
                    code="qiec-handler",
                )
            portable = self.scoped_operations.get(authored.handler.name)
            handler = (
                self.handlers.get(authored.handler.name)
                if portable is None
                else self.registry.handler(portable[1].handler)
            )
            if handler is None:
                self._fail(
                    authored.handler,
                    f"unknown handler {authored.handler.name!r}",
                    code="qiec-handler",
                )
            captures: tuple[Local, ...] = ()
            if portable is not None:
                if instance.entry.instance != portable[1].instance:
                    self._fail(
                        authored,
                        "scoped operation uses a different named instance",
                        code="qiec-scoped-operation",
                    )
                captures = self._static_scope_captures(authored.handler, context)
                static_arguments = ()
            elif handler.telescope and not authored.handler.static_arguments:
                parameters = tuple(parameter.type for parameter in handler.parameters)
                if len(authored.handler.values) != len(parameters):
                    self._fail(
                        authored.handler,
                        f"handler {handler.name!r} takes {len(parameters)} value(s)",
                        code="qiec-handler",
                    )
                evidence: tuple[tuple[StaticArgument, StaticArgument], ...] = (
                    (handler.effect, instance.entry.effect),
                )
                if self._expected_result is not None:
                    evidence += ((handler.output_type, self._expected_result),)
                static_arguments = self._infer_application_statics(
                    authored.handler,
                    handler.telescope,
                    authored.handler.values,
                    parameters,
                    scope,
                    context,
                    static_bindings,
                    (*path, "arguments"),
                    subject=f"handler {handler.name!r}",
                    evidence=evidence,
                )
            elif len(authored.handler.static_arguments) != len(handler.telescope):
                self._fail(
                    authored.handler,
                    f"handler {handler.name!r} expects {len(handler.telescope)} "
                    "static arguments",
                    code="qiec-call-arity",
                )
            else:
                static_arguments = tuple(
                    self._lower_static_argument(
                        argument, binder, scope, static_bindings
                    )
                    for argument, binder in zip(
                        authored.handler.static_arguments,
                        handler.telescope,
                        strict=True,
                    )
                )
            statics = instantiate_telescope(handler.telescope, static_arguments)
            arguments = self._lower_handler_arguments(
                authored.handler,
                authored.handler.values,
                tuple(
                    substitute_type(parameter.type, statics)
                    for parameter in handler.parameters
                ),
                scope,
                context,
                (*path, "arguments"),
                static_bindings,
                subject=f"handler {handler.name!r}",
                code="qiec-handler",
            )
            with self._expect_result(substitute_type(handler.input_type, statics)):
                handled = self._lower_computation(
                    authored.body, scope, context, (*path, "handled"), static_bindings
                )
            if portable is not None:
                try:
                    return _elaborate_static_scope(
                        self.registry,
                        *portable,
                        handled,
                        arguments,
                        captures=captures,
                        context=context,
                    )
                except (
                    KernelError,
                    TypeError,
                    ValueError,
                    dx.ValidationError,
                ) as error:
                    self._fail_kernel(authored, error, fallback="qiec-scoped-operation")
            return Handle(
                instance=instance.entry.instance,
                handler=handler.id,
                computation=handled,
                static_arguments=static_arguments,
                arguments=arguments,
            )
        if isinstance(authored, surface.QiecCaseComputation):
            return self._lower_case(authored, scope, context, path, static_bindings)
        if isinstance(authored, surface.QiecPatternBinding | surface.QiecPatternBind):
            return self._lower_pattern_let(
                authored, scope, context, path, static_bindings
            )
        if isinstance(authored, surface.QiecIfComputation):
            condition = self._lower_value(
                authored.condition,
                scope,
                context,
                static_bindings,
                (*path, "condition"),
            )
            condition_type = self._value_type(condition, context, authored.condition)
            if not context.converts(condition_type, BOOL):
                self._fail(
                    authored.condition,
                    phrase(
                        "if condition has type ",
                        mention_type(condition_type),
                        "; it must be Bool",
                    ),
                    code="qiec-primitive",
                    expected=BOOL,
                    actual=condition_type,
                )
            then = self._lower_computation(
                authored.then, scope, context, (*path, "then"), static_bindings
            )
            otherwise = self._lower_computation(
                authored.otherwise,
                scope,
                context,
                (*path, "otherwise"),
                static_bindings,
            )
            try:
                then_type = infer_computation(then, self.registry, context)
                otherwise_type = infer_computation(otherwise, self.registry, context)
            except (KernelError, TypeError, ValueError, dx.ValidationError) as error:
                self._fail_kernel(authored, error)
            if not context.converts(otherwise_type.result, then_type.result):
                self._fail(
                    authored,
                    phrase(
                        "if branches return ",
                        mention_type(then_type.result),
                        " and ",
                        mention_type(otherwise_type.result),
                        "; both must agree",
                    ),
                    code="qiec-primitive",
                    expected=then_type.result,
                    actual=otherwise_type.result,
                )
            return If(condition=condition, then=then, otherwise=otherwise)
        if isinstance(authored, surface.QiecPureBinding):
            binding_value = authored.value
            if isinstance(binding_value, surface.LetExprLambda):
                if authored.binder.type_expr is not None:
                    self._fail(
                        authored.binder,
                        "a lambda macro cannot carry a first-order value type",
                        code="qiec-primitive",
                    )
                previous = self._lambda_macros
                key = id(binding_value)
                self._lambda_macro_scopes[key] = (previous, len(context.locals))
                self._lambda_macros = {**previous, authored.binder.name: binding_value}
                try:
                    return self._lower_computation(
                        authored.then,
                        scope,
                        context,
                        (*path, "then"),
                        static_bindings,
                    )
                finally:
                    self._lambda_macros = previous
                    del self._lambda_macro_scopes[key]
            # A pure binding is a bind of a returned value. The core has
            # one sequencing form, and keeping it that way means every
            # later pass sees one shape rather than two that behave the
            # same.
            annotated = (
                None
                if authored.binder.type_expr is None
                else self._lower_type(authored.binder.type_expr, scope, static_bindings)
            )
            value = self._lower_value(
                authored.value,
                scope,
                context,
                static_bindings,
                (*path, "value"),
                annotated,
            )
            try:
                inferred = infer_value(value, self.registry, context)
            except (KernelError, TypeError, ValueError, dx.ValidationError) as error:
                self._fail_kernel(authored.value, error)
            binder_type = (
                inferred
                if authored.binder.type_expr is None
                else self._lower_type(authored.binder.type_expr, scope, static_bindings)
            )
            binder, value = self._read_through_binder(
                authored.binder.name, binder_type, value, inferred
            )
            return Bind(
                binder=binder,
                first=Return(value=value),
                then=self._lower_computation(
                    authored.then,
                    scope,
                    context.extend(binder),
                    (*path, "then"),
                    static_bindings,
                ),
            )
        if isinstance(authored, surface.QiecResumeComputation):
            available = context.resumption
            if available is None:
                self._fail(
                    authored,
                    "resume outside a handler clause body: there is no "
                    "continuation to invoke here",
                    code="qiec-resumption",
                )
            return Resume(
                value=(
                    LiteralValue(value=None, type=UNIT)
                    if authored.value is None
                    else self._lower_value(
                        authored.value,
                        scope,
                        context,
                        static_bindings,
                        (*path, "value"),
                    )
                ),
                origin=self._origin(authored, path, "resume"),
                arguments=(
                    tuple(Var(local=local) for local in available.parameters)
                    if not authored.parameters
                    else self._lower_handler_arguments(
                        authored,
                        authored.parameters,
                        tuple(local.type for local in available.parameters),
                        scope,
                        context,
                        (*path, "parameters"),
                        static_bindings,
                        subject="the enclosing handler",
                        code="qiec-resumption",
                    )
                ),
            )
        if isinstance(authored, surface.QiecInstanceComputation):
            return self._lower_local_instance(
                authored, scope, context, path, static_bindings
            )
        if isinstance(authored, surface.QiecCallComputation):
            return self._lower_call(authored, scope, context, path, static_bindings)
        raise InternalInvariantError("unknown QIEC computation")

    def _static_scope_captures(
        self, authored: surface.QiecHandlerApplication, context: CheckContext
    ) -> tuple[Local, ...]:
        """Resolve the explicitly named scalar locals of a portable body."""
        captures: list[Local] = []
        for item in authored.static_arguments:
            if not isinstance(item, surface.QiecTypeName):
                self._fail(
                    item,
                    "scoped operation captures must be local names",
                    code="qiec-scoped-operation",
                )
            type_ = context.local_type(item.name)
            if type_ is None:
                self._fail(
                    item,
                    f"scope capture {item.name!r} is unavailable",
                    code="qiec-scoped-operation",
                )
            captures.append(Local(name=item.name, type=type_))
        return tuple(captures)

    def _lower_handler_arguments(
        self,
        authored: surface.QiecHandlerApplication | surface.QiecResumeComputation,
        values: tuple[surface.QiecValue, ...],
        types: tuple[TypeExpr, ...],
        scope: Telescope,
        context: CheckContext,
        path: tuple[str | int, ...],
        static_bindings: Mapping[str, StaticArgument] | None,
        *,
        subject: str,
        code: str,
    ) -> tuple[Value, ...]:
        """Lower the values a handler's parameters are given.

        Parameters
        ----------
        authored : QiecHandlerApplication | QiecResumeComputation
            The installation or resumption giving them, for the diagnostic.
        values : tuple[QiecValue, ...]
            The authored values, in order.
        types : tuple[TypeExpr, ...]
            The parameters' types.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        path : tuple[str | int, ...]
            Structural path of the values.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.
        subject : str
            The handler, as the diagnostic names it.
        code : str
            The diagnostic code of a mismatch.

        Returns
        -------
        tuple[Value, ...]
            One value per parameter.

        Raises
        ------
        QiecDiagnosticError
            If the number of values is not the number of parameters, or a
            value has another type than its parameter.
        """
        if len(values) != len(types):
            self._fail(
                authored,
                f"{subject} declares {len(types)} parameter(s), got {len(values)} "
                f"value(s)",
                code=code,
            )
        lowered: list[Value] = []
        for position, (value, type_) in enumerate(zip(values, types, strict=True)):
            argument = self._lower_value(
                value, scope, context, static_bindings, (*path, position), type_
            )
            actual = self._value_type(argument, context, value)
            if actual != type_:
                self._fail(
                    authored,
                    phrase(
                        f"parameter {position} of {subject} has type ",
                        mention_type(type_),
                        ", got ",
                        mention_type(actual),
                    ),
                    code=code,
                    expected=type_,
                    actual=actual,
                )
            lowered.append(argument)
        return tuple(lowered)

    def _lower_local_instance(
        self,
        authored: surface.QiecInstanceComputation,
        scope: Telescope,
        context: CheckContext,
        path: tuple[str | int, ...],
        static_bindings: Mapping[str, StaticArgument] | None,
    ) -> NewInstance:
        """Lower a scoped allocation and its body.

        The instance identity is derived from the module and the lexical
        path, so the same allocation site yields the same instance on
        every run while two sites of one interface stay distinct. The
        binder is registered only while the body is lowered, which is
        what keeps a reference outside the body from resolving.

        Parameters
        ----------
        authored : surface.QiecInstanceComputation
            The source allocation.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        path : tuple[str | int, ...]
            Structural path of this allocation, entering its identity.
        static_bindings : Mapping[str, StaticArgument] or None
            Static bindings from an enclosing case refinement.

        Returns
        -------
        NewInstance
            The lowered allocation.

        Raises
        ------
        QiecDiagnosticError
            If the interface is unknown, wrongly applied, or the binder
            shadows an instance already in scope. Shadowing is rejected
            because a qualified operation would otherwise resolve to
            whichever instance happened to be innermost.
        """
        effect = self._lower_effect_ref(authored.effect, scope, static_bindings)
        if authored.name in self.instances:
            self._fail(
                authored,
                f"local instance {authored.name!r} shadows an instance already "
                f"in scope",
                code="qiec-handler",
            )
        entry = instantiate_effect(
            effect,
            module=self.source.module_name,
            lexical_path=path,
        )
        self.instances[authored.name] = NamedEffectInstance(
            name=authored.name,
            entry=entry,
            origin=self._origin(authored, path, "effect-instance"),
        )
        self.registry.instance_names[entry.instance] = authored.name
        try:
            body = self._lower_computation(
                authored.body,
                scope,
                context,
                (*path, "body"),
                static_bindings,
            )
        finally:
            # The binder is lexical, so it leaves scope with the body
            # whether lowering succeeded or failed.
            del self.instances[authored.name]
        return NewInstance(
            instance=entry.instance,
            effect=effect,
            body=body,
            origin=self._origin(authored, path, "local-instance"),
        )

    def _lower_call_operand(
        self,
        argument: surface.LetExprCall,
        expected: TypeExpr | None,
        scope: Telescope,
        context: CheckContext,
        static_bindings: Mapping[str, StaticArgument] | None,
        path: tuple[str | int, ...],
    ) -> tuple[Computation, TypeExpr]:
        call = surface.QiecCallComputation(
            callee=argument.func,
            arguments=argument.args,
            line=argument.line,
            col=argument.col,
        )
        with self._expect_result(expected):
            operand = self._lower_call(call, scope, context, path, static_bindings)
        try:
            return operand, infer_computation(operand, self.registry, context).result
        except (KernelError, dx.ValidationError) as error:
            self._fail_kernel(call, error, fallback="qiec-call")

    @contextmanager
    def _expect_result(self, expected: TypeExpr | None) -> Iterator[None]:
        enclosing = self._expected_result
        self._expected_result = expected
        try:
            yield
        finally:
            self._expected_result = enclosing

    def _infer_application_statics(
        self,
        authored: dx.Model,
        telescope: Telescope,
        arguments: tuple[surface.LetExprNode, ...],
        parameter_types: tuple[TypeExpr, ...],
        scope: Telescope,
        context: CheckContext,
        static_bindings: Mapping[str, StaticArgument] | None,
        path: tuple[str | int, ...],
        *,
        subject: str,
        evidence: tuple[tuple[StaticArgument, StaticArgument], ...] = (),
    ) -> tuple[StaticArgument, ...]:
        """Infer an application from its expected result and operands.

        The equations the expected result and the operands give are one
        system, solved in no particular order: an equation that cannot be
        solved yet, such as ``nat_add(?n, ?m) = 5``, waits until the others
        have fixed enough of its unknowns.

        Parameters
        ----------
        authored : dx.Model
            The application, blamed on failure.
        telescope : Telescope
            The callee's static binders.
        arguments : tuple[surface.LetExprNode, ...]
            The written operands.
        parameter_types : tuple[TypeExpr, ...]
            The callee's parameter types over its binders.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case refinement.
        path : tuple[str | int, ...]
            Structural path of the application.
        subject : str
            How the diagnostics name the application.
        evidence : tuple[tuple[StaticArgument, StaticArgument], ...]
            Further equations, each a pattern over the binders and the
            static it must equal, such as the result and the type the
            context expects.

        Returns
        -------
        tuple[StaticArgument, ...]
            The static arguments.

        Raises
        ------
        QiecDiagnosticError
            If an equation contradicts the others, or a binder stays
            unsolved.
        """
        inference = _StaticInference(telescope)
        pending: list[tuple[StaticArgument, StaticArgument]] = []

        def constrain(pattern: StaticArgument, actual: StaticArgument) -> bool:
            wanted = inference.instantiate(pattern)
            return not unsolved(wanted) or inference.constrain(wanted, actual)

        for formal, actual in evidence:
            if not constrain(formal, actual):
                pending.append((formal, actual))
        for position, (argument, parameter) in enumerate(
            zip(arguments, parameter_types, strict=True)
        ):
            if not unsolved(inference.instantiate(parameter)):
                continue
            try:
                application = _call_operand(
                    argument,
                    self.computation_signatures,
                    self._names_constructor,
                    self.distribution_families,
                    self._lambda_macros,
                    context=context,
                )
                argument_path = (*path, position)
                if application is None:
                    operand = self._lower_value(
                        argument, scope, context, static_bindings, argument_path
                    )
                    actual = self._value_type(operand, context, argument)
                else:
                    _, actual = self._lower_call_operand(
                        application,
                        None,
                        scope,
                        context,
                        static_bindings,
                        argument_path,
                    )
            except QiecDiagnosticError:
                # The operand may need a type fixed by another operand.
                continue
            if not constrain(parameter, actual):
                pending.append((parameter, actual))
        while pending:
            waiting = [
                (formal, actual)
                for formal, actual in pending
                if not constrain(formal, actual)
            ]
            if len(waiting) == len(pending):
                formal, actual = waiting[0]
                wanted = inference.instantiate(formal)
                self._fail(
                    authored,
                    phrase(
                        f"{subject} gives incompatible static types ",
                        mention_static(wanted),
                        " and ",
                        mention_static(actual),
                        *permuted_axes_note(actual, wanted),
                    ),
                    code="qiec-type",
                    expected=wanted if is_type(wanted) and is_type(actual) else None,
                    actual=actual if is_type(wanted) and is_type(actual) else None,
                )
            pending = waiting
        resolved = inference.resolved()
        missing = [
            binder.name
            for binder, value in zip(telescope, resolved, strict=True)
            if unsolved(value)
        ]
        if missing:
            self._fail(
                authored,
                f"{subject} cannot infer static argument(s) {', '.join(missing)}; "
                "give their values explicitly",
                code="qiec-ambiguous",
            )
        return resolved

    def _lower_call(
        self,
        authored: surface.QiecCallComputation,
        scope: Telescope,
        context: CheckContext,
        path: tuple[str | int, ...],
        static_bindings: Mapping[str, StaticArgument] | None,
    ) -> Computation:
        """Lower an application of a named computation.

        The callee is resolved against the signature table, which is
        complete before any body is lowered, so a call to a computation
        declared later in the module resolves like any other. An operand
        that calls a named computation is evaluated before the outer
        call. All operands are evaluated once, in their written order.
        An explicit static argument can fix the expected type of a
        function operand passed to a generic parameter.

        Parameters
        ----------
        authored : surface.QiecCallComputation
            The source call.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        path : tuple[str | int, ...]
            Structural path of this call site.
        static_bindings : Mapping[str, StaticArgument] or None
            Static bindings from an enclosing case refinement.

        Returns
        -------
        Computation
            The lowered call and any operand bindings. The call carries
            the instantiated result type and effect row for kernel checking.

        Raises
        ------
        QiecDiagnosticError
            If the callee is undeclared, or the static arguments do not
            instantiate its telescope.
        """
        if target := self._explicit_judgments.get(
            (authored.callee, len(authored.arguments))
        ):
            authored = authored.with_(callee=target)
        signature = self.computation_signatures.get(authored.callee)
        traversal = list_resume(self, authored, scope, context, path, static_bindings)
        if traversal is not None:
            return traversal
        if (
            signature is None
            and authored.callee == "traverse"
            and context.local_type(authored.callee) is None
        ):
            return self._lower_traverse(authored, scope, context, path, static_bindings)
        if _is_loop_statement(authored, self.computation_signatures, context):
            return self._lower_loop(authored, scope, context, path, static_bindings)
        owned = self._lower_call_with_functions(
            authored, scope, context, path, static_bindings
        )
        if owned is not None:
            return owned
        if signature is None and authored.callee in _CONTEXTUAL_LIFTS:
            return self._lower_contextual_rule(
                authored, scope, context, path, static_bindings
            )
        if (
            signature is not None
            and value_reading(
                local=False,
                constructor=self._names_constructor(authored.callee),
                computation=True,
            )
            == "constructor"
        ):
            self._fail(
                authored,
                f"{authored.callee!r} names a constructor, which a value reads "
                "before a computation of that name; a constructor builds a value, "
                f"as in `let x = {authored.callee}(...)`",
                code="qiec-route",
            )
        if (
            signature is None
            and authored.callee == "inj"
            and not self._constructor_candidates(authored.callee)
            and context.local_type(authored.callee) is None
        ):
            self._fail(
                authored,
                "inj builds an element of a sum, a value, which `<-` does not "
                "bind; write `let y : A + B = inj[k](x)`",
                code="qiec-route",
            )
        if signature is None:
            self._fail(
                authored,
                self._unknown_computation(authored.callee),
                code="qiec-route",
            )
        if len(authored.arguments) != len(signature.parameters):
            self._fail(
                authored,
                f"call to {authored.callee!r} passes {len(authored.arguments)} "
                f"argument(s); the declaration takes {len(signature.parameters)}",
                code="qiec-call-arity",
            )
        if signature.telescope and not authored.static_arguments:
            expected = self._expected_result
            static_arguments = self._infer_application_statics(
                authored,
                signature.telescope,
                authored.arguments,
                signature.parameters,
                scope,
                context,
                static_bindings,
                path,
                subject=f"call to {authored.callee!r}",
                evidence=((signature.result, expected),)
                if expected is not None
                else (),
            )
        elif len(authored.static_arguments) != len(signature.telescope):
            self._fail(
                authored,
                f"call to {authored.callee!r} supplies "
                f"{len(authored.static_arguments)} static argument(s); the "
                f"declaration binds {len(signature.telescope)}",
                code="qiec-call-arity",
            )
        else:
            static_arguments = tuple(
                self._lower_static_argument(argument, binder, scope, static_bindings)
                for argument, binder in zip(
                    authored.static_arguments, signature.telescope, strict=True
                )
            )
        try:
            substitution = instantiate_telescope(signature.telescope, static_arguments)
        except (TypeError, ValueError, dx.ValidationError) as error:
            self._fail_kernel(authored, error, fallback="qiec-kind")
        applications = tuple(
            _call_operand(
                value,
                self.computation_signatures,
                self._names_constructor,
                self.distribution_families,
                self._lambda_macros,
                context=context,
            )
            for value in authored.arguments
        )
        bind_arguments = any(application is not None for application in applications)
        operands: list[tuple[Local, Computation]] = []
        arguments: list[Value] = []
        for position, (value, application) in enumerate(
            zip(authored.arguments, applications, strict=True)
        ):
            argument_path = (*path, position)
            if application is not None:
                expected = substitute_type(signature.parameters[position], substitution)
                operand, type_ = self._lower_call_operand(
                    application,
                    expected,
                    scope,
                    context,
                    static_bindings,
                    argument_path,
                )
            else:
                # each argument is checked against its declared parameter
                # type, under the call's static arguments
                lowered = self._lower_value(
                    value,
                    scope,
                    context,
                    static_bindings,
                    argument_path,
                    substitute_type(signature.parameters[position], substitution),
                )
                if not bind_arguments:
                    arguments.append(lowered)
                    continue
                type_ = self._value_type(lowered, context, value)
                operand = Return(value=lowered)
            local = self._shared_local("call_operand", type_, context)
            operands.append((local, operand))
            arguments.append(Var(local=local))
        return bind_operands(
            operands,
            Call(
                callee=signature.id,
                name=authored.callee,
                static_arguments=static_arguments,
                arguments=tuple(arguments),
                result_type=substitute_type(signature.result, substitution),
                effects=substitute_row(signature.effects, substitution),
                origin=self._origin(authored, path, "call"),
            ),
        )

    def _lower_contextual_rule(
        self,
        authored: surface.QiecCallComputation,
        scope: Telescope,
        context: CheckContext,
        path: tuple[str | int, ...],
        static_bindings: Mapping[str, StaticArgument] | None,
    ) -> Computation:
        """Call one checked operation while retaining an already evaluated frame."""
        parts = _contextual_rule_call(authored)
        if parts is None:
            self._fail(
                authored,
                f"{authored.callee} requires a named operation and an untouched frame",
                code="qiec-call",
            )
        call, saved, first = parts
        if call.callee not in self.computation_signatures:
            self._fail(
                call,
                self._unknown_computation(call.callee),
                code="qiec-route",
            )
        if not isinstance(saved, _ATOMIC_LET_EXPRESSIONS):
            self._fail(
                saved,
                f"{authored.callee} requires an already evaluated frame value. "
                "Bind the frame to a name first",
                code="qiec-call",
            )
        frame = self._lower_value(
            saved, scope, context, static_bindings, (*path, "frame")
        )
        frame_type = self._value_type(frame, context, saved)
        expected = self._expected_result
        rule_result = None
        if (
            isinstance(expected, TypeApplication)
            and expected.constructor == product_type(frame_type, frame_type).constructor
        ):
            rule_result = cast(TypeExpr, expected.arguments[0 if first else 1])
        with self._expect_result(rule_result):
            invocation = self._lower_call(
                call, scope, context, (*path, "rule"), static_bindings
            )
        try:
            output = infer_computation(invocation, self.registry, context).result
        except (KernelError, dx.ValidationError) as error:
            self._fail_kernel(call, error, fallback="qiec-call")
        answer = self._shared_local("rule_result", output, context)
        result = Var(local=answer)
        values = (result, frame) if first else (frame, result)
        components = (output, frame_type) if first else (frame_type, output)
        return Bind(
            binder=answer,
            first=invocation,
            then=Return(
                value=TupleValue(items=values, result_type=product_type(*components))
            ),
        )

    @contextmanager
    def _lambda_definition_scope(
        self, function: surface.LetExprLambda
    ) -> Iterator[None]:
        """Resolve a macro body in the lambda environment of its definition."""
        previous = self._lambda_macros
        captured = self._lambda_macro_scopes.get(id(function))
        if captured is not None:
            self._lambda_macros = captured[0]
        try:
            yield
        finally:
            self._lambda_macros = previous

    def _lower_loop(
        self,
        authored: surface.QiecCallComputation,
        scope: Telescope,
        context: CheckContext,
        path: tuple[str | int, ...],
        static_bindings: Mapping[str, StaticArgument] | None,
    ) -> Computation:
        """Lower ``fold`` or ``scan`` in computation position to a loop.

        ``let y <- fold(xs, init, acc -> x -> step(acc, x, ...))`` runs a
        computation at each item of ``xs`` in order, threading the
        accumulator; ``scan`` returns every accumulator. The step is a
        call of a named computation or of a function value, whose effects
        join the enclosing row and are performed item by item, or any
        expression, whose applications of function values are bound
        before it. The step is lowered once, at a symbolic position, under
        a :class:`Loop` over the source's leading extent, so the term does
        not grow with the extent. A step that is a pure value without
        applications lowers to :class:`IndexFold` (or :class:`IndexScan`)
        as the pure form does.

        A ``fold`` whose accumulator changes type in its first steps runs
        those steps before the loop, at literal positions, until the type
        is stable; a ``scan`` keeps the initial value's type.

        Parameters
        ----------
        authored : surface.QiecCallComputation
            The ``fold`` or ``scan`` statement.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        path : tuple[str | int, ...]
            Structural path of the statement.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing static refinement.

        Returns
        -------
        Computation
            The loop, after the bindings it reads.

        Raises
        ------
        QiecDiagnosticError
            If the arguments are not a non-scalar tensor, an initial value,
            and a function of the accumulator and the item, or the
            accumulator's type does not settle where it must.
        """
        name = authored.callee
        collect = name == "scan"
        if authored.static_arguments:
            self._fail(
                authored, f"{name} takes no static arguments", code="qiec-call-arity"
            )
        if len(authored.arguments) != 3:
            self._fail(
                authored,
                f"{name} takes 3 arguments, got {len(authored.arguments)}",
                code="qiec-primitive",
            )
        source_expr, initial_expr, function_arg = authored.arguments
        if isinstance(function_arg, surface.LetExprVar) and (
            function_arg.name not in self._lambda_macros
        ):
            if (
                self._function_value(function_arg.name, context) is None
                and self._value_computation(function_arg.name, context) is None
            ):
                self._fail(
                    function_arg,
                    f"{function_arg.name!r} is neither a lambda nor a function",
                    code="qiec-primitive",
                )
            signature = self._value_computation(function_arg.name, context)
            if (
                signature is not None
                and self._function_value(function_arg.name, context) is None
                and len(signature.parameters) != 2
            ):
                self._fail(
                    function_arg,
                    f"`{function_arg.name}` takes {len(signature.parameters)} "
                    f"parameter(s); {name} applies it to the accumulator and "
                    "the item",
                    code="qiec-primitive",
                )
            accumulator_name = self._fresh_anf_name("acc", context)
            item_name = self._fresh_anf_name("item", context)
            line, col = function_arg.line, function_arg.col
            function_arg = surface.LetExprLambda(
                param=accumulator_name,
                body=surface.LetExprLambda(
                    param=item_name,
                    body=surface.LetExprCall(
                        func=function_arg.name,
                        args=(
                            surface.LetExprVar(
                                name=accumulator_name, line=line, col=col
                            ),
                            surface.LetExprVar(name=item_name, line=line, col=col),
                        ),
                        line=line,
                        col=col,
                    ),
                    line=line,
                    col=col,
                ),
                line=line,
                col=col,
            )
        lambdas = surface.LetExprCall(
            func=name,
            args=(source_expr, initial_expr, function_arg),
            line=authored.line,
            col=authored.col,
        )
        accumulator = self._collection_lambda(lambdas, 2, parameters=2)
        if not isinstance(accumulator.body, surface.LetExprLambda):
            self._fail(
                accumulator.body,
                f"{name}'s function is curried as `acc -> item -> step`",
                code="qiec-primitive",
            )
        item_lambda = accumulator.body
        source = self._lower_value(
            source_expr, scope, context, static_bindings, (*path, "source")
        )
        source_type = self._value_type(source, context, source_expr)
        shape = tensor_shape(source_type)
        if shape is None or not shape[1]:
            self._fail(
                source_expr,
                phrase(
                    f"{name} expects a non-scalar tensor, got ",
                    mention_type(source_type),
                ),
                code="qiec-primitive",
                operand=source_type,
            )
        extent = shape[1][0]
        count = int(extent.value) if isinstance(extent, IndexLiteral) else None
        prefix: list[tuple[Local, Computation]] = []
        base = context
        if not _atomic(source_expr):
            shared = self._shared_local(f"{name}_source", source_type, base)
            prefix.append((shared, Return(value=source)))
            base = base.extend(shared)
            source_expr = surface.LetExprVar(
                name=shared.name, line=authored.line, col=authored.col
            )
        initial = self._lower_value(
            initial_expr, scope, context, static_bindings, (*path, "init")
        )
        state_type = self._value_type(initial, context, initial_expr)
        if not isinstance(initial, Var | LiteralValue):
            first = self._shared_local(f"{name}_init", state_type, base)
            prefix.append((first, Return(value=initial)))
            base = base.extend(first)
            initial = Var(local=first)

        def step(
            accumulator_type: TypeExpr, position: Local | int
        ) -> tuple[Local, Computation, TypeExpr]:
            """The step lowered at an accumulator type and a position.

            Parameters
            ----------
            accumulator_type : TypeExpr
                The accumulator's type.
            position : Local or int
                The ``Int`` local the item is read at, or a literal one.

            Returns
            -------
            tuple[Local, Computation, TypeExpr]
                The accumulator local, the step, and the step's result.
            """
            state = self._shared_local(f"{name}_state", accumulator_type, base)
            body_context = base.extend(state)
            if isinstance(position, Local):
                body_context = body_context.extend(position)
                index_expr: surface.LetExprNode = surface.LetExprVar(
                    name=position.name, line=authored.line, col=authored.col
                )
                lowered_position: Var | LiteralValue = Var(local=position)
            else:
                index_expr = surface.LetExprLiteral(
                    value=float(position),
                    integral=True,
                    line=authored.line,
                    col=authored.col,
                )
                lowered_position = LiteralValue(value=position, type=INT)
            item = self._collection_item(
                source_expr, source_type, index_expr, lowered_position, body_context
            )
            body_expr = substitute_let_expr(
                item_lambda.body,
                {
                    accumulator.param: surface.LetExprVar(
                        name=state.name, line=authored.line, col=authored.col
                    ),
                    item_lambda.param: item,
                },
            )
            with (
                self._lambda_definition_scope(accumulator),
                self._function_body_scope(),
            ):
                statement = self._function_body_step(body_expr, body_context)
                lowered = self._lower_computation(
                    statement, scope, body_context, (*path, "step"), static_bindings
                )
            try:
                inferred = infer_computation(lowered, self.registry, body_context)
            except (KernelError, TypeError, ValueError, dx.ValidationError) as error:
                self._fail_kernel(authored, error)
            return state, lowered, inferred.result

        current: Value = initial
        peeled = 0
        position = self._shared_local(f"{name}_position", INT, base)
        state, body, body_type = step(state_type, position)
        while not context.converts(body_type, state_type):
            if collect or count is None or peeled == count:
                self._fail(
                    authored,
                    phrase(
                        f"{name}{' over a symbolic extent' if count is None else ''} "
                        "keeps one accumulator type; the initial value is ",
                        mention_type(state_type),
                        " and a step gives ",
                        mention_type(body_type),
                        "; write the initial value at the step's type"
                        if collect
                        else "",
                    ),
                    code="qiec-primitive",
                    expected=state_type,
                    actual=body_type,
                )
            peeled_state, peeled_body, _ = step(state_type, peeled)
            result_local = self._shared_local(f"{name}_acc", body_type, base)
            prefix.append(
                (
                    result_local,
                    Bind(
                        binder=peeled_state,
                        first=Return(value=current),
                        then=peeled_body,
                    ),
                )
            )
            base = base.extend(result_local)
            current = Var(local=result_local)
            peeled += 1
            state_type = body_type
            position = self._shared_local(f"{name}_position", INT, base)
            state, body, body_type = step(state_type, position)
        remaining = None if count is None else count - peeled
        result: Computation
        if remaining == 0:
            if collect:
                self._fail(
                    authored,
                    "scan over an empty axis has no accumulator to stack",
                    code="qiec-primitive",
                )
            result = Return(value=current)
        else:
            loop_extent: IndexTerm = (
                extent if remaining is None else IndexLiteral(value=remaining, sort=NAT)
            )
            index = Local(
                name=self._fresh_collection_index(
                    base.extend(state).extend(position), (*path, name)
                ),
                type=INT,
            )
            result_type = (
                _stacked_result_type(state_type, loop_extent) if collect else state_type
            )
            offset: Value = Var(local=index)
            if peeled:
                offset = self._lower_value(
                    surface.LetExprBinOp(
                        op="+",
                        left=surface.LetExprVar(
                            name=index.name, line=authored.line, col=authored.col
                        ),
                        right=surface.LetExprLiteral(
                            value=float(peeled),
                            integral=True,
                            line=authored.line,
                            col=authored.col,
                        ),
                        line=authored.line,
                        col=authored.col,
                    ),
                    scope,
                    base.extend(state).extend(index),
                )
            if isinstance(body, Return):
                pure_body = (
                    body.value
                    if not peeled
                    else LetValue(
                        bindings=(LetBinding(binder=position, value=offset),),
                        body=body.value,
                        result_type=state_type,
                    )
                )
                if not peeled:
                    pure_body = _replace_locals(pure_body, {position: Var(local=index)})
                node = IndexScan if collect else IndexFold
                result = Return(
                    value=node(
                        binders=(state, index),
                        extent=loop_extent,
                        initial=current,
                        body=pure_body,
                        result_type=result_type,
                    )
                )
            else:
                result = Loop(
                    binders=(state, index),
                    extent=loop_extent,
                    initial=current,
                    body=Bind(binder=position, first=Return(value=offset), then=body),
                    collect=collect,
                    result_type=result_type,
                )
        for local, computation in reversed(prefix):
            result = Bind(binder=local, first=computation, then=result)
        return result

    def _sequenced_calls(
        self,
        calls: tuple[tuple[Local, Computation], ...],
        finish: Callable[[tuple[Value, ...], tuple[Local, ...]], Value],
        context: CheckContext,
    ) -> Computation:
        """Run calls in order and return a value built from their results.

        Up to `_SEQUENCE_GROUP` calls are one chain of binds. More are
        split into at most that many consecutive groups, each sequenced
        the same way and returning its results as a tuple, and the groups
        are one chain of binds. The calls run in the same order either
        way, and each keeps its own structural path, but the term's depth
        grows with the logarithm of the number of calls rather than with
        the number: every pass over a checked term (checking,
        serialization, hashing, evaluation) recurses through it, so a
        chain one bind per call would put the size of a literal extent
        into the depth of that recursion.

        Parameters
        ----------
        calls : tuple[tuple[Local, Computation], ...]
            Each call with the local its result is bound to, in order.
        finish : Callable[[tuple[Value, ...], tuple[Local, ...]], Value]
            Builds the returned value from one value per call, in order,
            given the locals in scope at the return (beyond ``context``).
        context : CheckContext
            Value bindings in scope, which no fresh group local repeats.

        Returns
        -------
        Computation
            The sequenced calls, returning ``finish``'s value.
        """
        if len(calls) <= _SEQUENCE_GROUP:
            bound = tuple(local for local, _call in calls)
            body: Computation = Return(
                value=finish(tuple(Var(local=local) for local in bound), bound)
            )
            for local, call in reversed(calls):
                body = Bind(binder=local, first=call, then=body)
            return body
        size = -(-len(calls) // _SEQUENCE_GROUP)
        groups: list[tuple[Local, Computation, tuple[TypeExpr, ...]]] = []
        for start in range(0, len(calls), size):
            chunk = calls[start : start + size]
            types = tuple(local.type for local, _call in chunk)
            group_type = product_type(*types)

            def grouped(
                items: tuple[Value, ...],
                _bound: tuple[Local, ...],
                group_type: TypeExpr = group_type,
            ) -> Value:
                """A group's results as one tuple.

                Parameters
                ----------
                items : tuple[Value, ...]
                    The group's results, in order.
                _bound : tuple[Local, ...]
                    The locals they read, which a tuple needs no scope for.
                group_type : TypeExpr
                    The tuple's type.

                Returns
                -------
                Value
                    The tuple.
                """
                return TupleValue(items=items, result_type=group_type)

            groups.append(
                (
                    self._shared_local("traverse_group", group_type, context),
                    self._sequenced_calls(chunk, grouped, context),
                    types,
                )
            )
        bound = tuple(local for local, _group, _types in groups)
        body = Return(
            value=finish(
                tuple(
                    Projection(value=Var(local=local), position=position, result_type=t)
                    for local, _group, types in groups
                    for position, t in enumerate(types)
                ),
                bound,
            )
        )
        for local, group, _types in reversed(groups):
            body = Bind(binder=local, first=group, then=body)
        return body

    def _lower_traverse(
        self,
        authored: surface.QiecCallComputation,
        scope: Telescope,
        context: CheckContext,
        path: tuple[str | int, ...],
        static_bindings: Mapping[str, StaticArgument] | None,
    ) -> Computation:
        """Sequence one computation call per item of a fixed tensor.

        ``traverse(xs, x -> f(x, ...))`` is computation syntax, unlike
        pure ``map``.  Its finite leading extent is expanded into ordinary
        QIEC calls and binds, so effect rows, site provenance, interpreters,
        and every transpiler continue to consume the existing checked core.
        The binds are grouped (`_sequenced_calls`), so the term's depth
        grows with the logarithm of the extent. A source other than a variable or literal is bound once ahead of
        the calls, and each call reads its item from that binding. In a
        handler clause ``traverse(xs, x -> resume(x))`` resumes the
        clause's continuation once per item.

        Parameters
        ----------
        authored : surface.QiecCallComputation
            Source traversal computation.
        scope : Telescope
            Static telescope in scope.
        context : CheckContext
            Value typing context.
        path : tuple[str | int, ...]
            Structural declaration path used to name local binders.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing static refinement.

        Returns
        -------
        Computation
            Sequenced checked calls preserving effects and source provenance.
        """
        if authored.static_arguments:
            self._fail(
                authored,
                "traverse takes no static arguments",
                code="qiec-call-arity",
            )
        if len(authored.arguments) != 2:
            self._fail(
                authored,
                f"traverse takes 2 arguments, got {len(authored.arguments)}",
                code="qiec-primitive",
            )
        source_expr = authored.arguments[0]
        source = self._lower_value(
            source_expr, scope, context, static_bindings, (*path, "source")
        )
        source_type = self._value_type(source, context, source_expr)
        shape = tensor_shape(source_type)
        if shape is None or not shape[1]:
            self._fail(
                source_expr,
                phrase(
                    "traverse expects a non-scalar tensor, got ",
                    mention_type(source_type),
                ),
                code="qiec-primitive",
                operand=source_type,
            )
        extent = shape[1][0]
        symbolic = not isinstance(extent, IndexLiteral)
        item_type = None
        if self._expected_result is not None:
            expected = tensor_shape(self._expected_result)
            if expected is not None and extent in expected[1]:
                element, axes = expected
                position = axes.index(extent)
                item_axes = (*axes[:position], *axes[position + 1 :])
                item_type = tensor_type(element, item_axes) if item_axes else element
        count = 0 if symbolic else int(cast(IndexLiteral, extent).value)
        if not symbolic and count == 0:
            self._fail(
                authored,
                "traverse cannot infer the result type of an empty tensor",
                code="qiec-primitive",
            )
        function_arg = authored.arguments[1]
        if isinstance(function_arg, surface.LetExprLambda):
            function = function_arg
        elif isinstance(function_arg, surface.LetExprVar):
            function = self._lambda_macros.get(function_arg.name)
            if function is None and (
                self._function_value(function_arg.name, context) is not None
                or self._value_computation(function_arg.name, context) is not None
            ):
                item = self._fresh_anf_name("item", context)
                function = surface.LetExprLambda(
                    param=item,
                    body=surface.LetExprCall(
                        func=function_arg.name,
                        args=(
                            surface.LetExprVar(
                                name=item, line=function_arg.line, col=function_arg.col
                            ),
                        ),
                        line=function_arg.line,
                        col=function_arg.col,
                    ),
                    line=function_arg.line,
                    col=function_arg.col,
                )
            if function is None:
                self._fail(
                    function_arg,
                    f"{function_arg.name!r} is neither a lambda nor a function",
                    code="qiec-primitive",
                )
        else:
            self._fail(
                function_arg,
                "traverse's second argument must be a lambda",
                code="qiec-primitive",
            )
        calls: list[tuple[Local, Computation]] = []
        result_type: TypeExpr | None = None
        # A source other than a variable is bound once by the computation,
        # so each call reads an item of the binding rather than a copy of
        # the source.
        shared: Local | None = None
        if not _atomic(source_expr):
            shared = self._shared_local("traverse_source", source_type, context)
            context = context.extend(shared)
            source_expr = surface.LetExprVar(
                name=shared.name, line=authored.line, col=authored.col
            )
        if symbolic:
            with self._expect_result(item_type):
                return self._lower_symbolic_traverse(
                    authored,
                    function,
                    source_expr,
                    source_type,
                    extent,
                    shared,
                    source,
                    scope,
                    context,
                    path,
                    static_bindings,
                )
        for position in range(count):
            item = self._collection_item(
                source_expr,
                source_type,
                surface.LetExprLiteral(
                    value=float(position),
                    integral=True,
                    line=authored.line,
                    col=authored.col,
                ),
                LiteralValue(value=position, type=INT),
                context,
            )
            applied = substitute_let_expr(function.body, {function.param: item})
            with (
                self._lambda_definition_scope(function),
                self._expect_result(item_type),
                self._function_body_scope(),
            ):
                call_surface = self._traversal_step(applied, context)
                call = self._lower_computation(
                    call_surface,
                    scope,
                    context,
                    (*path, "items", position),
                    static_bindings,
                )
            try:
                inferred = infer_computation(call, self.registry, context)
            except (KernelError, TypeError, ValueError, dx.ValidationError) as error:
                self._fail_kernel(applied, error)
            if result_type is None:
                result_type = inferred.result
            elif not context.converts(inferred.result, result_type):
                self._fail(
                    applied,
                    "traverse calls return inconsistent types",
                    code="qiec-primitive",
                )
            # a name unique across the module: an item's call may itself
            # traverse, binding its own locals while this traversal's
            # earlier items are in scope
            calls.append(
                (self._shared_local("traverse", inferred.result, context), call)
            )

        assert result_type is not None
        inner = tensor_shape(result_type)
        tensor_result = (
            tensor_type(result_type, (extent,))
            if inner is None
            else tensor_type(inner[0], (extent, *inner[1]))
        )

        def collected(items: tuple[Value, ...], bound: tuple[Local, ...]) -> Value:
            """The tensor of the traversal's results.

            Parameters
            ----------
            items : tuple[Value, ...]
                The results, in source order.
            bound : tuple[Local, ...]
                The locals the results read, in binding order.

            Returns
            -------
            Value
                The tensor, the traversal's axis first and then the axes
                of each result.
            """
            del bound
            return TensorValue(items=items, result_type=tensor_result)

        body = self._sequenced_calls(tuple(calls), collected, context)
        if shared is not None:
            body = Bind(binder=shared, first=Return(value=source), then=body)
        return body

    def _traversal_step(
        self, applied: surface.LetExprNode, context: CheckContext
    ) -> surface.QiecComputation:
        """The computation a traversal runs for one item.

        A body ``resume(x)`` resumes the enclosing handler clause; any
        other body is a function value's body (`_function_body_step`).

        Parameters
        ----------
        applied : surface.LetExprNode
            The function's body with the item substituted for its
            parameter.
        context : CheckContext
            Value bindings in scope at the item.

        Returns
        -------
        surface.QiecComputation
            The resumption, call, or return.

        Raises
        ------
        QiecDiagnosticError
            If a resumption takes other than one argument.
        """
        if (
            isinstance(applied, surface.LetExprCall)
            and applied.func == RESUME
            and not applied.arg_names
        ):
            if len(applied.args) != 1:
                self._fail(
                    applied,
                    f"resume takes 1 argument here, got {len(applied.args)}",
                    code="qiec-resumption",
                )
            return surface.QiecResumeComputation(
                value=applied.args[0], line=applied.line, col=applied.col
            )
        return self._function_body_step(applied, context)

    def _function_body_step(
        self, applied: surface.LetExprNode, context: CheckContext
    ) -> surface.QiecComputation:
        """The computation a function value's body is at one application.

        A body that calls a computation, written ``f(x, ...)`` or with
        static arguments ``f[n](x, ...)``, or a function value in scope,
        is that call, whose effects the application performs. Any other
        body is a value returned, whose applications are bound before it
        (`_function_body_scope`). The step is a call statement, so its head
        names what a call statement's callee names: a computation, though a
        distribution family has the same name. It is read in the scope the
        function is defined in, where a name the function is bound to is
        not yet bound.

        Parameters
        ----------
        applied : surface.LetExprNode
            The body with the arguments substituted for its parameters.
        context : CheckContext
            Value bindings in scope at the application.
        statement : bool
            Whether the expression is the whole body, the call statement an
            application runs, rather than a value within it. A family and a
            computation may share a name; the name is the computation at a
            statement and the family at a value.

        Returns
        -------
        surface.QiecComputation
            The call, or the return of the body's value.
        """
        call = self._function_body_call(applied, context, statement=True)
        if call is not None:
            return call
        return surface.QiecReturnComputation(
            value=applied,
            line=getattr(applied, "line", 0),
            col=getattr(applied, "col", 0),
        )

    def _function_body_call(
        self,
        applied: surface.LetExprNode,
        context: CheckContext,
        *,
        statement: bool = False,
    ) -> surface.QiecCallComputation | None:
        """The call a function value's body makes, when it is one call.

        ``f[n](x, ...)`` reads as a constructor value where a value is
        written; as a call, its head is read by `value_reading`, so it is
        a call when the name denotes a computation.

        Parameters
        ----------
        applied : surface.LetExprNode
            The body with the arguments substituted for its parameters.
        context : CheckContext
            Value bindings in scope at the application.

        Returns
        -------
        surface.QiecCallComputation or None
            The positional call of a computation, of a function value in
            scope, or of an operation only a statement performs, such as
            ``traverse``, with its static arguments; ``None`` for any other
            body.
        """
        if isinstance(applied, surface.QiecConstructorValue):
            name = applied.constructor
            reading = value_reading(
                local=context.local_type(name) is not None,
                constructor=self._names_constructor(name),
                computation=name in self.computation_signatures,
            )
            if reading != "computation":
                return None
            return surface.QiecCallComputation(
                callee=name,
                static_arguments=applied.static_arguments,
                arguments=applied.fields,
                line=applied.line,
                col=applied.col,
            )
        if not isinstance(applied, surface.LetExprCall) or applied.arg_names:
            return None
        call = _call_operand(
            applied,
            self.computation_signatures,
            self._names_constructor,
            () if statement else self.distribution_families,
            self._lambda_macros,
            context=context,
        )
        operation = (
            applied.func in _STATEMENT_OPERATIONS
            and applied.func not in self.computation_signatures
            and context.local_type(applied.func) is None
        )
        if (
            call is None
            and not operation
            and self._function_value(applied.func, context) is None
        ):
            return None
        return surface.QiecCallComputation(
            callee=applied.func,
            arguments=applied.args,
            line=applied.line,
            col=applied.col,
        )

    @contextmanager
    def _function_body_scope(self) -> Iterator[None]:
        """Lower the step of a function value's application.

        In a function value's body a call of a named computation is an
        application, as a call of a function value is: the A-normal form
        binds each before the value that reads it. Elsewhere such a call
        in value position is refused, naming the binding it needs.

        Returns
        -------
        Iterator[None]
            The scope, for a ``with`` block.
        """
        previous = self._in_function_body
        self._in_function_body = True
        try:
            yield
        finally:
            self._in_function_body = previous

    def _lower_symbolic_traverse(
        self,
        authored: surface.QiecCallComputation,
        function: surface.LetExprLambda,
        source_expr: surface.LetExprNode,
        source_type: TypeExpr,
        extent: IndexTerm,
        shared: Local | None,
        source: Value,
        scope: Telescope,
        context: CheckContext,
        path: tuple[str | int, ...],
        static_bindings: Mapping[str, StaticArgument] | None,
    ) -> Computation:
        """Lower a traversal whose leading extent is an index term.

        The lambda's call is lowered once, its item the source at a fresh
        ``Int`` index, under a :class:`Traverse` over the extent, so the
        checked term has one call whatever the extent: a computation over
        ``[n : Nat]`` items or an open finite object is checked once and
        its size does not depend on the data it is run on. A body that
        resumes a handler clause's continuation resumes it once per item,
        a number only the data fixes, so the clause must be declared
        ``resumes omega``.

        Parameters
        ----------
        authored : surface.QiecCallComputation
            The traversal, for diagnostics.
        function : surface.LetExprLambda
            The lambda applied to each item.
        source_expr : surface.LetExprNode
            The source, a variable or literal (a shared binding otherwise).
        source_type : TypeExpr
            Its type.
        extent : IndexTerm
            Its leading extent.
        shared : Local or None
            The binding of a source that is not atomic.
        source : Value
            The lowered source, bound to ``shared`` when it is given.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope, ``shared`` included.
        path : tuple[str | int, ...]
            Structural path of the traversal.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing static refinement.

        Returns
        -------
        Computation
            The traversal, after the source's binding when it is shared.
        """
        index = Local(
            name=self._fresh_collection_index(context, (*path, "traverse")), type=INT
        )
        body_context = context.extend(index)
        item = self._collection_item(
            source_expr,
            source_type,
            surface.LetExprVar(name=index.name, line=authored.line, col=authored.col),
            Var(local=index),
            body_context,
        )
        applied = substitute_let_expr(function.body, {function.param: item})
        with self._lambda_definition_scope(function):
            call_surface = self._traversal_step(applied, body_context)
        # Outside a clause body there is no grade, and a resume is refused
        # as having no continuation.
        if (
            isinstance(call_surface, surface.QiecResumeComputation)
            and self._resuming_grade is not None
            and self._resuming_grade is not ResumptionGrade.UNRESTRICTED
        ):
            self._fail(
                applied,
                f"traverse over a symbolic extent resumes once per item, "
                f"a number the data fixes, and the clause "
                f"{self._resuming_clause!r} does not allow it; declare the "
                f"clause 'resumes omega'",
                code="qiec-resumption",
            )
        with self._lambda_definition_scope(function), self._function_body_scope():
            call = self._lower_computation(
                call_surface,
                scope,
                body_context,
                (*path, "items", "index"),
                static_bindings,
            )
        try:
            inferred = infer_computation(call, self.registry, body_context)
        except (KernelError, TypeError, ValueError, dx.ValidationError) as error:
            self._fail_kernel(applied, error)
        inner = tensor_shape(inferred.result)
        result_type = (
            tensor_type(inferred.result, (extent,))
            if inner is None
            else tensor_type(inner[0], (extent, *inner[1]))
        )
        body: Computation = Traverse(
            binder=index, extent=extent, body=call, result_type=result_type
        )
        if shared is not None:
            body = Bind(binder=shared, first=Return(value=source), then=body)
        return body

    def _rename_binder(
        self,
        binder: TelescopeBinder,
        name: str,
    ) -> TelescopeBinder:
        """Give an authored branch name the constructor binder's exact kind.

        A case branch names the constructor's static binders itself, so
        the authored name is substituted into the declared binder rather
        than a new binder being invented. That keeps the kind or sort the
        constructor declared, which is what the branch body is checked
        against.

        Parameters
        ----------
        binder : TelescopeBinder
            The constructor's own binder, supplying the kind or sort.
        name : str
            The name the branch gives it.

        Returns
        -------
        TelescopeBinder
            A binder of the same class and classifier, under the new
            name.
        """

        if isinstance(binder, TypeBinder):
            return TypeBinder(name=name, kind=binder.kind, refinable=binder.refinable)
        if isinstance(binder, IndexBinder):
            return IndexBinder(name=name, sort=binder.sort, refinable=binder.refinable)
        return EffectBinder(name=name, refinable=binder.refinable)

    def _binder_variable(self, binder: TelescopeBinder) -> StaticArgument:
        """The variable a binder introduces.

        Parameters
        ----------
        binder : TelescopeBinder
            The binder to reflect.

        Returns
        -------
        StaticArgument
            A variable of the binder's own name and namespace, carrying no identity, so substitution can reach it.
        """
        if isinstance(binder, TypeBinder):
            return TypeVariable(name=binder.name, kind=binder.kind)
        if isinstance(binder, IndexBinder):
            return IndexVariable(name=binder.name, sort=binder.sort)
        return EffectVariable(name=binder.name)

    def _fresh_sequence_name(
        self, context: CheckContext, path: tuple[str | int, ...]
    ) -> str:
        """A local name for a sequenced computation's discarded result.

        A sequence binds nothing in the source, but the core has one
        sequencing form, so a name is needed. It is chosen not to collide
        with anything the user wrote.

        Parameters
        ----------
        context : CheckContext
            Bindings already in scope, which the new name must avoid.
        path : tuple[str | int, ...]
            Structural path, making the stem readable in a diagnostic.

        Returns
        -------
        str
            The fresh name.
        """
        stem = "__qiec_sequence_" + "_".join(str(item) for item in path[-3:])
        name = stem
        suffix = 0
        existing = {local.name for local in context.locals}
        while name in existing:
            suffix += 1
            name = f"{stem}_{suffix}"
        return name

    def _checked_computation(
        self,
        signature: ComputationSignature,
        parameters: tuple[Local, ...],
        body: Computation,
        node: object,
        path: tuple[str | int, ...],
    ) -> NamedComputation:
        """Check a synthesized body against its registered signature.

        The body is checked under the signature's row predicates, which
        the computation records.

        Parameters
        ----------
        signature : ComputationSignature
            The signature, already registered.
        parameters : tuple[Local, ...]
            The parameter locals, in the signature's order.
        body : Computation
            The body.
        node : object
            The source node diagnostics are reported at.
        path : tuple[str | int, ...]
            The computation's structural path.

        Returns
        -------
        NamedComputation
            The computation.

        Raises
        ------
        QiecDiagnosticError
            If the body fails to check, or its result or row differs
            from the signature's.
        """
        context = CheckContext(locals=parameters)
        if signature.predicates:
            context = context.with_rows(
                row_theory(
                    (*(parameter.type for parameter in parameters), signature.result),
                    signature.predicates,
                )
            )
        try:
            actual = infer_computation(body, self.registry, context)
        except (KernelError, TypeError, ValueError, dx.ValidationError) as error:
            self._fail_kernel(node, error, fallback="qiec-program")
        if actual.result != signature.result:
            self._fail(
                node,
                phrase(
                    f"computation {signature.name!r} produces ",
                    mention_type(actual.result),
                    ", not ",
                    mention_type(signature.result),
                ),
                code="qiec-program",
                expected=signature.result,
                actual=actual.result,
            )
        declared = {entry.instance for entry in signature.effects.entries}
        performed = {entry.instance for entry in actual.effects.entries}
        if not performed <= declared:
            self._fail(
                node,
                f"computation {signature.name!r} performs on instances its "
                "signature does not declare",
                code="qiec-program",
            )
        return self._declared_computation(
            signature, parameters, body, self._origin(node, path, "computation")
        )

    def _declared_computation(
        self,
        signature: ComputationSignature,
        parameters: tuple[Local, ...],
        body: Computation,
        origin: SourceOrigin,
    ) -> NamedComputation:
        """Wrap a generated body as a computation of its registered signature.

        The body is not inferred here. The kernel recheck of the lowered
        module (`validate_module`) infers every body from the term alone
        and refuses one whose type does not conform to its signature, so
        a body the compiler generates is checked once, by the kernel.

        Parameters
        ----------
        signature : ComputationSignature
            The signature, already registered.
        parameters : tuple[Local, ...]
            The parameter locals, in the signature's order.
        body : Computation
            The body.
        origin : SourceOrigin
            Where the computation comes from in the source.

        Returns
        -------
        NamedComputation
            The computation.
        """
        return NamedComputation(
            id=signature.id,
            name=signature.name,
            telescope=signature.telescope,
            parameters=parameters,
            body=body,
            type=ComputationType(effects=signature.effects, result=signature.result),
            origin=origin,
            predicates=signature.predicates,
        )

    def _origin(
        self,
        node: object,
        path: tuple[str | int, ...],
        role: str,
    ) -> SourceOrigin:
        """The source origin for one lowered construct.

        Parameters
        ----------
        node : object
            The source node, read for its line and column.
        path : tuple[str | int, ...]
            Structural path, which is what the identity derives from.
        role : str
            What this position is.

        Returns
        -------
        SourceOrigin
            The origin. Line and column are diagnostic only: the identity
            comes from the path, so reformatting a file does not change
            what the sites in it are.
        """
        return SourceOrigin(
            module=self.source.module_name,
            structural_path=path,
            role=role,
            source_protocol=QVR_SOURCE_VERSION,
            file=self.source.file_path,
            line=getattr(node, "line", None),
            column=getattr(node, "col", None),
        )

    def _parameter_note(
        self, callee: ComputationId, position: int
    ) -> tuple[str | Mention, ...]:
        """What a refused argument of a call is for, as its reader wrote it.

        Parameters
        ----------
        callee : ComputationId
            The computation.
        position : int
            The parameter's position, counted from zero.

        Returns
        -------
        tuple[str | Mention, ...]
            The constructor a derived fold takes the argument for, or the
            parameter's name in the computation's declaration; nothing for
            a computation no declaration of the program states, such as one
            of a deduction.
        """
        case = fold_case(callee, position, self.registry)
        if case is not None:
            return (
                ", for the case of constructor ",
                mention_name(case.name, quoted=True),
            )
        name = self.registry.computation(callee).name
        for statement in self.statements:
            if isinstance(statement, surface.QiecComputationDecl) and (
                statement.name == name
            ):
                return (f", for its parameter {statement.parameters[position].name!r}",)
        return ()

    def _fail_kernel(
        self,
        node: object,
        error: Exception,
        *,
        fallback: str | None = None,
    ) -> NoReturn:
        """Re-raise a kernel rejection at a source position.

        The kernel classifies its own rejections, so its code is kept
        rather than replaced. Overriding it would collapse a precise
        condition, such as a call arity mismatch, into whichever code the
        surrounding lowering pass happens to use.

        Parameters
        ----------
        node : object
            The source node to blame.
        error : Exception
            The rejection to report: a checker's `KernelError` or a tensor
            kernel rule's `KernelTypeError`, whose phrase and refused types
            are reported with it, another error that carries a published
            code, or a plain `TypeError` or `ValueError`.
        fallback : str | None
            The code of the condition a plain error reports here, where the
            source can cause one. None where it cannot: the checker's
            refusals all carry their codes, so a plain error from it is a
            defect of the compiler.

        Raises
        ------
        QiecDiagnosticError
            For a coded rejection, or a plain error with a fallback.
        InternalInvariantError
            For a plain error with no fallback.
        """
        if isinstance(error, KernelError | KernelTypeError):
            message = error.message if error.phrase is None else error.phrase
            if isinstance(error, KernelError) and error.argument is not None:
                message = phrase(message, *self._parameter_note(*error.argument))
            self._fail(
                node,
                message,
                code=error.code,
                expected=error.expected,
                actual=error.actual,
                operand=error.operand,
            )
        code = getattr(error, "code", None) or fallback
        if code is None:
            raise InternalInvariantError(
                f"the checker raised {type(error).__name__}: {error}"
            ) from error
        self._fail(node, str(error), code=code)

    def _fail(
        self,
        node: object,
        message: str | Phrase,
        *,
        code: str,
        expected: TypeExpr | None = None,
        actual: TypeExpr | None = None,
        operand: TypeExpr | None = None,
    ) -> NoReturn:
        """Raise a source-located diagnostic and stop lowering.

        Every refusal of lowering is raised here, so this is where a
        refusal that carries the types it compared is read for whether it
        uses a hidden family as a concrete type
        (`quivers.qiec.abstract_families.concrete_use`), and where a phrase
        takes the source names of the effect instances its rows mention.

        Parameters
        ----------
        node : object
            The source node to blame, read for its line and column.
        message : str | Phrase
            What went wrong, in prose, or as a phrase that keeps the names
            and types it mentions.
        code : str
            The stable diagnostic code.
        expected : TypeExpr or None
            For a rejected type, the type the position requires.
        actual : TypeExpr or None
            For a rejected type, the type the position was given.
        operand : TypeExpr or None
            For a rejected operand, at a position that needs its values or
            operations known, its type.

        Raises
        ------
        QiecDiagnosticError
            Always. The return type is `NoReturn` so callers need no
            unreachable branch after calling it.
        """
        raise QiecDiagnosticError(
            message
            if isinstance(message, str)
            else message.naming(self.registry.instance_names),
            code=code,
            file=self.source.file_path,
            line=getattr(node, "line", 0),
            column=getattr(node, "col", 0),
            expected=expected,
            actual=actual,
            operand=operand,
            concrete_use=concrete_use(
                self.registry.families.values(),
                expected=expected,
                actual=actual,
                operand=operand,
            ),
        )


__all__ = [
    "CheckedQvrQiec",
    "LoweringGap",
    "PlaceholderLowering",
    "QIEC_STATEMENT_TYPES",
    "QVR_SOURCE_VERSION",
    "QvrQiecLowerer",
    "QvrQiecSource",
    "has_qiec_surface",
    "lower_qvr_to_qiec",
    "non_qiec_projection",
    "names_beside",
    "written_names",
    "placeholder_name",
    "qiec_projection",
]
