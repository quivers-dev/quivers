"""Elaboration of ``program`` declarations into QIEC computations.

A program is domain-specific notation for a named computation: its data,
observations, and index maps are the computation's typed parameters, its
``sample`` steps perform ``Random.sample`` on the module's canonical
``random`` instance, its ``observe`` and ``score`` steps perform
``Score.add`` on the canonical ``score`` instance, its ``let`` steps bind
pure expressions, its ``marginalize`` blocks call a helper computation
that enumerates a finite latent under the prelude's enumeration handler,
and its ``return`` builds the result tuple. The elaboration is a mixin
over the QIEC elaborator, since it shares the value lowering, the
registry, and the diagnostics of every other declaration.

Plates are typed data. A step's ``over`` and ``iid_over`` axes, its
``: Axis`` annotation, and a morphism's ``Real N`` codomain fix a
``PlateShape`` on the step's distribution, whose sample type is the
tensor over those axes; a ``via`` index map re-indexes a grouped latent's
arguments to the observation rows and segments the observation's weights
back to the groups.
"""

from __future__ import annotations

import didactic.api as dx

import itertools
import math
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from math import prod
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, NoReturn, cast

from quivers._independent import reserved_parameter_axes
from quivers._observation import EVENT_OPTIONS
from quivers._simplex import SIMPLEX_SETS
from quivers._values import OPAQUE_BY_IDENTITY, OPAQUE_BY_VALUE, ValueModel
from quivers.qiec._models import QiecModel
from quivers.dsl._row_elaboration import match_static
from quivers.dsl._axis_objects import (
    AxisObjectConflict,
    AxisObjects,
    join_objects,
    joinable,
)
from quivers.dsl._axis_matching import (
    align_arguments,
    align_base,
    canonical_object,
    draw_axes,
    joined_batch,
    law_objects,
    match_positions,
    object_aliases,
    parameter_objects,
    plate_objects,
    read_objects,
    variate_objects,
    written_object,
)
from quivers.dsl._grouping_plates import (
    grouping_factors,
    identity_refusal,
    nominal_factors,
    object_text,
    reads_by_identity,
)
from quivers.dsl._deduction_outcomes import (
    LINEAR_CODE,
    LINEAR_PARSE,
    NATIVE_DEDUCTION_CALLS,
    NORMALIZED_BOOLEAN_PARSE,
    OUTCOME_CALLS,
    OUTCOME_CODE,
    PACKED_BOOLEAN_CALLS,
    PROOF_CALLS,
    PROOF_KEY_CALLS,
    elaborate_outcome_law,
)
from quivers.qiec.foreign import DEDUCTION_OUTCOME_KEYS
from quivers.dsl.ast_nodes.program_steps import ApplyBinding
from quivers.dsl.static_arguments import StaticIndexError, static_as_index
from quivers.dsl.ast_nodes import (
    CallStep,
    CompositionDecl,
    ContinuousConstructor,
    DiscreteConstructor,
    DrawArg,
    DrawArgDist,
    DrawArgIndex,
    DrawArgList,
    DrawArgName,
    DrawArgNamed,
    DrawArgScalar,
    DrawArgValue,
    ExprIdent,
    LetExprBinOp,
    LetExprCall,
    LetExprFactor,
    LetExprIndex,
    LetExprLambda,
    LetExprList,
    LetExprLiteral,
    LetExprMethodCall,
    LetExprNode,
    LetExprProjection,
    LetExprString,
    LetExprTuple,
    LetExprUnaryOp,
    LetExprVar,
    LetStep,
    MarginalizeStep,
    MorphismDecl,
    ObjectDecl,
    ObjectExpr,
    ObjectProduct,
    ObserveStep,
    OptionCall,
    OptionEntry,
    OptionList,
    OptionName,
    OptionNumber,
    OptionString,
    OptionValue,
    ProgramDecl,
    ProgramStep,
    ReportStep,
    ReturnStep,
    RunAxes,
    QiecAnnotatedValue,
    QiecCallComputation,
    QiecConstructorValue,
    QiecComputation,
    QiecTypeApplication,
    QiecTypeExpr,
    QiecFinType,
    QiecProductType,
    QiecTypeName,
    QiecValueParameter,
    QiecIndexApplication,
    QiecIndexExpr,
    QiecIndexLiteral,
    QiecIndexName,
    QiecStaticArgument,
    QiecIndexBinder,
    QiecNatSort,
    QiecTypeBinder,
    QiecEffectBinder,
    SampleStep,
    ObjectParam,
    MorphismParam,
    ScalarParam,
    ScoreStep,
    TypeAbstractAlphabet,
    TypeEnumSet,
    TypeFromExpr,
    TypeName,
    ObjectOfType,
    TypeOfValues,
)
from quivers.qiec.axes import axis_dimension, dimension_size, product_components
from quivers.dsl.ast_nodes.declarations import RETURNED_VALUE
from quivers.qiec.chain_messages import GaussianMessages
from quivers.qiec.kernel_application import (
    kernel_result_type,
    kernel_spec,
    normalize_options,
)
from quivers.qiec.canonical import (
    ABORT,
    LOG_WEIGHT,
    sampleable_type,
    sampled_element,
    site_type,
    tensor_shape,
    tensor_type,
)
from quivers.qiec.checking import (
    _parameter_expectation,
    _plated_sample_type,
    CheckContext,
    ComputationSignature,
    KernelError,
    class_reading as class_sample_type,
    infer_computation,
)
from quivers.core.algebras import LOG_PROB
from quivers.qiec.foreign import (
    Enumeration,
    EnumerationReduction,
    KernelSemiring,
    SemiringProduct,
)
from quivers.qiec.elimination import free_locals, instantiate_locals
from quivers.qiec.effects import (
    ComputationType,
    EffectRef,
    EffectRequest,
    EffectRow,
    HandlerClauseDef,
    HandlerDef,
    ResumptionGrade,
    RowEntry,
    instantiate_effect,
)
from quivers.qiec.discharge import clause_requests
from quivers.qiec.families import FAMILIES, DistributionFamily, FamilyParameter
from quivers.qiec.family_shapes import (
    SCALAR_FILLABLE_CONSTRAINTS,
    family_shape_equations,
    instantiate_family_shapes,
    match_family_shapes,
    static_argument_conflict,
    unsolved_extent,
)
from quivers.qiec.identifiers import (
    ComputationId,
    HandlerId,
    SiteProvenance,
    SourceOrigin,
    TypeId,
)
from quivers.qiec.kinds import NAT, IndexBinder, TypeBinder, TelescopeBinder
from quivers.qiec.module import NamedComputation, NamedEffectInstance
from quivers.qiec.numbers import _holds_structured_values
from quivers.qiec.programs import (
    ParameterRole,
    ProgramEntry,
    ProgramParameter,
    ProgramSite,
    SiteKind,
)
from quivers.qiec.substitution import (
    StaticSubstitution,
    instantiate_operation,
    instantiate_telescope,
    substitute_computation,
    substitute_index,
    substitute_plate,
    substitute_row,
    substitute_type,
    substitute_value,
)
from quivers.qiec.kernels import TENSOR_KERNELS
from quivers.qiec.terms import (
    ConditionalValue,
    FieldProjection,
    KernelOptionValue,
    Projection,
    TensorKernel,
    AffineMap,
    Bind,
    Call,
    Comprehension,
    Computation,
    DistributionValue,
    FromOrdinal,
    Gather,
    Handle,
    If,
    LetBinding,
    LetValue,
    LiteralValue,
    Local,
    LogDensity,
    Loop,
    NewInstance,
    Ordinal,
    Perform,
    PlateAxis,
    PlateShape,
    RecordFieldValue,
    RecordValue,
    Reduction,
    Return,
    SegmentSum,
    SiteValue,
    TableMap,
    TensorValue,
    Traverse,
    TupleValue,
    Value,
    Var,
    WeightSum,
)
from quivers.qiec.index_arithmetic import infer_index_extents, solve_extent
from quivers.qiec.types import (
    axis_name,
    AbstractAxisExtent,
    AxisType,
    BOOL,
    add_indices,
    multiply_indices,
    COMPLEX,
    INT,
    REAL,
    AxisExtent,
    STRING,
    UNIT,
    IndexLiteral,
    IndexTerm,
    IndexVariable,
    IndexProduct,
    IndexSum,
    RecordType,
    RowField,
    ShapeIndex,
    StaticArgument,
    TypeApplication,
    TypeConstructorRef,
    TypeExpr,
    TypeRow,
    TypeVariable,
    fin_extent,
    fin_type,
    product_type,
    render_static,
)
from quivers.dsl.composite_lets import (
    ModelBindError,
    expand_composite_lets,
    ScanCall,
    is_learned_scan_init,
    positions_let_call,
    refuse_program_cell_calls,
    scan_let_call,
)
from quivers.dsl.family_schemas import PARAMETER_ALIASES
from quivers.dsl.let_expr_traversal import (
    GatherIndex,
    call_binding_name,
    positional_application,
    free_gathers,
    gather_index,
    free_let_callees,
    free_let_names,
    let_expr_children,
    map_let_expr,
    walk_let_expr,
)
from quivers.dsl.deduction_elaboration import PARAMS_INSTANCE
from quivers.continuous.deterministic import learned_function_draw_message
from quivers.continuous.param_source import attention_draw_message
from quivers.structural.decoder import decoder_draw_message
from quivers.structural.encoder import encoder_draw_message
from quivers.dsl.draw_args import (
    bind_family_arguments,
    kernel_argument_refusal,
)
from quivers.dsl.static_parameters import (
    SIMPLEX_CODE,
    StaticRefusal,
    refused_argument,
    refused_arguments,
    written_value,
)
from quivers.continuous.family_spec import FAMILY_REGISTRY, KernelTransform
from quivers.core._util import EPS
from quivers.dsl.kernel_heads import (
    HeadLayout,
    KernelLayout,
    KernelLayoutError,
    kernel_layout,
    kernel_refusal,
    learned_kernel_families,
)
from quivers.dsl.latent_weights import (
    LATENT_WEIGHT_ROLES,
    LatentWeightsError,
    latent_weight_layout,
    refuse_malformed_weight_options,
)
from quivers.dsl.modules.sites import ShareError, SiteTies, site_ties
from quivers.dsl.modules.type_objects import type_object
from quivers.dsl._bijections import (
    BijectionError,
    BijectorLink,
    ChainLowering,
    lower_bijection_chain,
)
from quivers.dsl.program_templates import (
    INLINED_SEPARATOR,
    inlined_member_name,
    TemplateError,
    TemplateBindings,
    draw_argument_expression,
    instantiate_header,
    instantiate_program,
    instantiate_tied,
    names_static_parameter,
    program_locals,
    reads_name,
    runtime_program_parameters,
    shared_sites,
    static_program_parameters,
    template_bindings,
    template_renaming,
    terminal_at_statics,
    written_statics,
)
from quivers.dsl._symbol_families import enumerated_object, finite_element_type
from quivers.dsl.emit import static_argument_to_source
from quivers.dsl._codomain_readings import (
    ORDERED_VALUES,
    DrawReading,
    draw_reading,
    indicator_weight,
    observed_point,
    class_reading,
    read_drawn,
    with_element,
)
from quivers.dsl.pure_builtins import (
    _REDUCTIONS,
    _ROWWISE,
    BUILTIN_REGISTRY,
    HOST_ONLY_BUILTINS,
    KERNEL_BUILTINS,
    PURE_BUILTINS,
    SHAPE_BUILTINS,
)
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.ast_nodes.program_steps import plain_indices
from quivers.dsl.draw_value_calls import (
    NotAValue,
    applied_argument,
    argument_expression,
    is_value_call,
)
from quivers.dsl.markov_chains import (
    MarkovCell,
    affine_functions,
    chain_cells,
    chain_messages,
    CHAIN_NAMESPACE,
    chain_helper,
    chain_row_program,
    gaussian_row,
    gaussian_chain,
    markov_cell,
    module_computations,
)
from quivers.dsl.sequence_functions import (
    _SequenceFunctionElaboration,
    sequence_source_kind,
)
from quivers.dsl.spaces import VALUE_TYPES, coordinate_width, space_spec
from quivers.dsl.step_resolution import (
    ResolvedDist,
    SourceLocated,
    StepResolutionError,
    _step_value_names,
    build_let_table,
    latent_prior,
    morphism_table,
    prior_draw_refusal,
    resolve_step_dist,
)
from quivers.dsl.deduction_interface import deduction_member_name
from quivers.qiec.names import PRELUDE, member_name, module_qualified
from quivers.qiec.phrases import (
    Mention,
    Phrase,
    joined,
    mention_row,
    mention_size,
    mention_name,
    mention_entry,
    mention_static,
    mention_type,
    phrase,
)

if TYPE_CHECKING:
    from quivers.dsl.qiec_lowering import _Elaborator


#: The name of the handler enumerating a marginalized latent.
ENUMERATE_HANDLER = "enumerate_marginal"
#: The name of the handler enumerating a latent nested in a grouped
#: marginalization, which answers one weight per group position.
ENUMERATE_GROUPED_HANDLER = "enumerate_grouped_marginal"
#: The reductions a marginalization aggregates its latent's values by.
MARGINAL_REDUCTIONS: tuple[EnumerationReduction, ...] = ("logsumexp", "sum", "mean")
#: The enumeration handler by whether it answers per group position and
#: by reduction: the plain names reduce by ``logsumexp``, the others carry
#: the reduction as a suffix.
MARGINAL_HANDLERS: dict[tuple[bool, EnumerationReduction], str] = {
    (grouped, reduction): (ENUMERATE_GROUPED_HANDLER if grouped else ENUMERATE_HANDLER)
    + ("" if reduction == "logsumexp" else f"_{reduction}")
    for grouped in (False, True)
    for reduction in MARGINAL_REDUCTIONS
}
#: The name of the handler enumerating a marginalized chain's next state,
#: which answers the weighted shots one per support value.
ENUMERATE_TABLE_HANDLER = f"{ENUMERATE_HANDLER}_table"
#: The name of the handler enumerating a latent vector one element at a time,
#: whose answer is the scope's weight at the values the later elements take.
ENUMERATE_JOINT_HANDLER = "enumerate_joint_marginal"
#: The name of the handler collecting a marginalization scope's weights.
COLLECT_HANDLER = "collect_marginal"
#: The canonical instance names a program's requests address.
RANDOM_INSTANCE = "random"
SCORE_INSTANCE = "score"

#: Operator-algebra spellings that name a registry family under another
#: name: a truncation is a restriction, a pushforward a transformed
#: distribution.
OPERATOR_ALIASES: Mapping[str, str] = MappingProxyType(
    {"Truncate": "Restrict", "Pushforward": "Transformed"}
)

#: The diagnostic code of a program construct whose elaboration is not yet
#: defined: a parsing chart, a chart method, or a morphism parameterized by
#: a network. Such a program is reported rather than approximated, and a
#: caller may lower the module without its programs meanwhile.
GAP_CODE = "qiec-program-gap"

#: Let-expression builtins that build or read a deduction chart.
_CHART_BUILTINS = frozenset({"parse", "chart", "chart_fold", "op_apply"})

#: The lift a ``softplus`` head adds, so the parameter stays positive; the
#: shift of the registered ``softplus`` bijector.
SOFTPLUS_LIFT = EPS

#: The shift a ``softplus_shifted`` head adds; the shift of the registered
#: ``softplus_shifted`` bijector.
SOFTPLUS_SHIFT = 0.1

#: Every family whose bare ``~ Family`` kernel morphism learns its
#: parameters, which a latent-weight network may supply.
LEARNED_KERNEL_FAMILIES: frozenset[str] = learned_kernel_families()

#: The transforms a kernel's parameter map carries itself; any other
#: applies after the map.
_MAP_TRANSFORMS: Mapping[KernelTransform, Literal["identity", "exp", "exp_floor"]] = (
    MappingProxyType({"id": "identity", "exp": "exp", "exp_floor": "exp_floor"})
)

#: The reader of one row block of a learned kernel's parameter map: its
#: first row, its height, the transform the map applies, and its type.
type _HeadReader = Callable[
    [int, int, Literal["identity", "exp", "exp_floor"], TypeExpr], Value
]

_MATRIX_CONSTRAINTS: frozenset[str] = frozenset({"lower_cholesky", "positive_definite"})
"""Parameter constraints a matrix meets only as a whole: a broadcast scalar
is no Cholesky factor or covariance, so a free name filling such a
parameter is a matrix even beside a plate's event axes."""


def _scalar_literal(argument: DrawArg | str | float | _Spread) -> int | float | None:
    """The number a draw argument writes, when it is one literal.

    Parameters
    ----------
    argument : DrawArg | str | float | _Spread
        The argument.

    Returns
    -------
    int | float | None
        The literal, or ``None`` for any other argument.
    """
    if isinstance(argument, DrawArgNamed):
        return _scalar_literal(argument.value)
    if isinstance(argument, bool):
        return None
    if isinstance(argument, int | float):
        return argument
    if isinstance(argument, DrawArgScalar):
        return argument.value
    if isinstance(argument, str) and _is_number_text(argument):
        return float(argument) if any(c in argument for c in ".eE") else int(argument)
    return None


def _spread_literal(
    record: DistributionFamily,
    parameter: FamilyParameter,
    argument: DrawArg | str | float | _Spread,
) -> bool:
    """Whether one number fills a tensor parameter at every entry.

    The rule is one for a step's family and for a family nested in
    another's argument, such as a mixture component or a restriction's
    base.

    Parameters
    ----------
    record : DistributionFamily
        The family.
    parameter : FamilyParameter
        The parameter the argument fills.
    argument : DrawArg | str | float | _Spread
        The argument.

    Returns
    -------
    bool
        True for a literal filling a parameter of positive rank whose
        constraint admits constant tensors. It is lowered once the draw fixes the
        parameter's extents.

    Raises
    ------
    ValueError
        If a literal fills a tensor parameter whose constraint holds only of
        the tensor as a whole, with the message the caller reports at its
        step.
    """
    if (
        not parameter.rank
        or parameter.constraint in ("sampleable", "bijection")
        or _scalar_literal(argument) is None
    ):
        return False
    if parameter.constraint not in SCALAR_FILLABLE_CONSTRAINTS:
        raise ValueError(
            f"family {record.name!r} takes its {parameter.name!r} as a "
            f"tensor of {parameter.rank} axis(es) under the constraint "
            f"{parameter.constraint!r}, which holds of the tensor as a "
            f"whole, so no single number written for every entry meets "
            f"it; write the {parameter.name} as a tensor"
        )
    return True


def marginal_helper_name(program: str, latent: str) -> str:
    """The name of the helper a ``marginalize`` step generates.

    Parameters
    ----------
    program : str
        The program holding the step.
    latent : str
        The marginalized latent's name, ``x$z`` for the latent ``z`` of a
        program the binder ``x`` inlines.

    Returns
    -------
    str
        The member ``program.latent_marginal``, or ``program.x.z_marginal``
        for an inlined latent, one member per inlining.
    """
    return inlined_member_name(program, latent, "marginal")


class ObjectInfo(QiecModel):
    """What the elaborator reads off one ``object`` declaration.

    Parameters
    ----------
    extent
        The object's size as an axis: its cardinality when finite, its
        coordinate count when continuous. An object parameter of a
        program template has an index variable for its size, bound by
        the template's telescope.
    width
        The number of coordinates of a coordinate space (``Real N``,
        ``Complex N``), whose values are vectors of that many numbers.
    coordinates
        The number type of a coordinate space's coordinates, ``Real`` or
        ``Complex``, read from the space's row of the
        [space catalogue][quivers.dsl.spaces.SPACES].
    finite
        Whether the object is a finite set.
    arrow_factors
        Ordered nominal factors when this object is an explicit finite product.
    declared_type
        For an object declared by a declared type of values
        (``object Proofs : Meaning.Proofs``), or for a type named where an
        object stands, the type as written; the elaborator resolves it to
        the object's value type.
    elements
        For a finite set of named symbols, or a finite type passed for a
        program's object parameter, the type of its elements as written.
        ``None`` for a finite set given by its size, whose elements are
        the positions ``Fin extent``.
    in_header
        Whether ``declared_type`` is written in a program's header, where
        the program's static binders are in scope.
    """

    extent: int | IndexTerm | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )
    width: int | IndexVariable | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )
    coordinates: TypeExpr | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )
    finite: bool = False
    arrow_factors: tuple[PlateAxis, ...] | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )
    declared_type: QiecTypeExpr | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )
    elements: QiecTypeExpr | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )

    in_header: bool = False

    @property
    def real_width(self) -> int | IndexVariable | None:
        """The width of a ``Real N`` object, whose values are real vectors.

        Returns
        -------
        int | IndexVariable | None
            The coordinate width when the coordinates are real; ``None``
            for every other object, a ``Complex N`` one included.
        """
        return self.width if self.coordinates == REAL else None


class DeclaredTypeName(QiecModel):
    """A declared type by name, at arguments.

    Parameters
    ----------
    name
        The declaration's name in the flat program.
    arguments
        The static arguments that give the type, in order. An argument that
        reaches a record type is given by name, since a record type written
        out is no argument of a type in a program's header.
    """

    name: str
    arguments: tuple[StaticArgument | DeclaredTypeName, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )


class CodomainElement(QiecModel):
    """One node of a returned component's element type, in pre-order.

    Parameters
    ----------
    kind
        A builtin's name (``"Real"``, ``"Int"``, ``"String"``, ...),
        ``"declared"`` for a declared type, or ``"product"`` for a product
        type, whose components follow as the next ``parts`` subtrees.
    written
        A declared type as the root module writes it, when the root can
        name it; for ``Fin K``, the size ``K`` when it is a numeral or a
        static parameter of the program; else ``None``.
    names
        What a source may write for a declared type: the type itself at its
        arguments, or every ``record`` that names a record type.
    data_sized
        Whether the node is ``Fin K`` for a ``K`` only the input data fix.
    parts
        The number of component subtrees following a product node; zero
        for every other node.
    """

    kind: str
    written: str | None = None
    parts: int = 0
    names: tuple[DeclaredTypeName, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    data_sized: bool = False


class CodomainFactor(QiecModel):
    """One codomain factor a program declaration compares, as observed.

    Parameters
    ----------
    program
        The program's flat name.
    program_line
        The program declaration's line in the elaborated program.
    program_col
        Its column.
    position
        The factor's position in the codomain, from zero.
    factor_line
        The factor's line as written.
    factor_col
        Its column.
    object_name
        The object the factor names, or ``None`` for a factor written
        otherwise.
    returned
        The name the factor receives its value from; several names, joined
        by ``", "``, when their count does not match the factors'.
    returned_type
        The returned value's type, rendered with its flat names.
    returned_type_written
        The returned value's element type as the root module writes it,
        when its element is a declared type the root can name, else
        ``None``.
    element
        Each returned component's element kind, in order: a builtin's
        name (``"Real"``, ``"Int"``, ``"Bool"``, ``"LogWeight"``,
        ``"Complex"``), or ``"declared"`` for a declared type. A single
        value has one entry; a product, one per component.
    element_tree
        Each returned component's element type in pre-order, components
        in order: a product element's node is followed by its components'
        subtrees, so a table of tuples is described down to its builtin
        and declared leaves.
    coordinate
        The factor's coordinate type, ``"Real"`` or ``"Complex"``, for a
        coordinate space, else ``None``.
    number
        The width of a coordinate space when static, else ``None``.
    fits
        Whether the returned value is a table of the factor's values.
    counted
        Whether the value's elements are the positions of a finite set
        whose size is known and is not the factor's.
    finite
        Whether the factor is a finite set, whose values are its elements.
    unpaired
        Whether the program returns another number of values than its
        codomain has factors, so that ``returned`` and its types are of all
        the values together.
    open_axes
        At a space of single numbers, the axis of a returned vector, or the
        one both axes of a returned square matrix have, by the name of
        its extent, when only the input data fix it; empty otherwise.
    """

    program: str
    program_line: int
    program_col: int
    position: int
    factor_line: int
    factor_col: int
    object_name: str | None
    returned: str
    returned_type: str
    returned_type_written: str | None
    element: tuple[str, ...]
    element_tree: tuple[CodomainElement, ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    coordinate: str | None
    number: int | None
    fits: bool
    counted: bool = False
    finite: bool = False
    unpaired: bool = False
    open_axes: tuple[str, ...] = ()


CodomainObserver = Callable[[CodomainFactor], None]
"""Called with each codomain factor a program declaration compares."""

CODOMAIN_OBSERVER: ContextVar[CodomainObserver | None] = ContextVar(
    "CODOMAIN_OBSERVER", default=None
)
"""The observer of every codomain factor compared in this context, if any.

A program declaration's comparison calls it once per compared factor,
before any refusal. A value whose type mentions a
``Type`` binder is compared where the program is instantiated and is not
reported."""


class CodomainRefusal(ValueModel):
    """A program refused because its returned values do not fit its codomain.

    Parameters
    ----------
    factors
        The factors that do not hold the values they receive: one, or all
        the compared factors when their number is not the values'.
    error
        The diagnostic.
    """

    factors: tuple[CodomainFactor, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    error: QiecDiagnosticError = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)


_CODOMAIN_REFUSALS: ContextVar[list[CodomainRefusal] | None] = ContextVar(
    "_CODOMAIN_REFUSALS", default=None
)
"""The refusals `codomain_refusals_last` holds until its block ends."""


@contextmanager
def codomain_refusals_last(
    refusals: list[CodomainRefusal],
    locate: Callable[[QiecDiagnosticError], QiecDiagnosticError],
) -> Iterator[None]:
    """Check on past a value that does not fit its codomain, then refuse.

    The codomain of a program is compared once its body is elaborated, so
    the rest of the module can be checked whatever the comparison finds.
    Every such refusal in the block is kept, and the first is raised when
    the block ends: a program that is refused outside the block is refused
    in it. Another error in the block is raised where it occurs.

    Parameters
    ----------
    refusals : list[CodomainRefusal]
        An empty list, filled with the refusals in the order found.
    locate : Callable[[QiecDiagnosticError], QiecDiagnosticError]
        Gives the diagnostic as the checked files locate it.

    Yields
    ------
    None
        Control, while the refusals are kept.

    Raises
    ------
    QiecDiagnosticError
        The first refusal, when the block ends with one.
    """
    token = _CODOMAIN_REFUSALS.set(refusals)
    try:
        yield
    finally:
        _CODOMAIN_REFUSALS.reset(token)
        refusals[:] = [item.with_(error=locate(item.error)) for item in refusals]
    if refusals:
        raise refusals[0].error


_SINGLE_NUMBER_LENGTHS: ContextVar[bool] = ContextVar(
    "_SINGLE_NUMBER_LENGTHS", default=False
)
"""Whether a space of single numbers sizes the vector returned there."""


@contextmanager
def single_number_lengths() -> Iterator[None]:
    """Read a vector returned at a space of single numbers at one entry.

    A returned table leads with its plates, so ``Real 1`` holds a vector of
    any length and an axis only the input data size stays open. In the block
    such an axis has one entry, as one returned at ``Real 3`` has three.

    Yields
    ------
    None
        Control, while the axes are read so.
    """
    token = _SINGLE_NUMBER_LENGTHS.set(True)
    try:
        yield
    finally:
        _SINGLE_NUMBER_LENGTHS.reset(token)


class CodomainDraw(ValueModel):
    """A draw whose name is bound at another type than its family's samples.

    A family's samples have an element type of its own: ``Int`` for a class
    position or a count, ``Bool`` for a truth value. A step that draws a
    class binds an element of the finite type naming the classes, and a
    kernel's draw is an element of its codomain: of ``Fin K`` at a finite
    set, a number at a coordinate space.

    Parameters
    ----------
    program
        The program's name in the elaborated program.
    binder
        The name the step binds.
    step_line
        The step's line in the elaborated program, from one.
    step_col
        Its column, from zero.
    binder_line
        The bound name's line, when the step records it, else ``None``.
    binder_col
        Its column, when the step records it, else ``None``.
    kind
        Whether the step samples, observes, or marginalizes.
    morphism
        The family or kernel drawn through.
    element
        The family's own element type.
    read
        The element type the name is bound at.
    extent
        The number of elements of ``read``, when it is finite and the
        number static, else ``None``.
    """

    program: str
    binder: str
    step_line: int
    step_col: int
    binder_line: int | None
    binder_col: int | None
    kind: Literal["sample", "observe", "marginalize"]
    morphism: str
    element: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    read: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    extent: int | None


class DrawBundle(ValueModel):
    """A name bound to a list of values the program names.

    A composite whose last part runs branches side by side binds the list of
    the branches' values, so its entries are read as the branches' draws are.

    Parameters
    ----------
    program
        The program's name in the elaborated program.
    binder
        The name bound to the list.
    items
        The names of the entries, in order.
    step_line
        The step's line in the elaborated program, from one. The list a
        composite binds stands at the step that draws the composite.
    step_col
        Its column, from zero.
    """

    program: str
    binder: str
    items: tuple[str, ...]
    step_line: int
    step_col: int


class ElementParameter(ValueModel):
    """A program's domain parameter that is an element of a finite object.

    Parameters
    ----------
    program
        The program's name in the elaborated program.
    name
        The parameter.
    type
        The type of the element: ``Fin K``, or the object's own type when
        it names its elements. A parameter that a chain scans holds one
        such element per step.
    line
        The program declaration's line in the elaborated program, from one.
    col
        Its column, from zero.
    """

    program: str
    name: str
    type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    line: int
    col: int


DrawBundleObserver = Callable[[DrawBundle], None]
"""Called with each name bound to a list of named values."""

DRAW_BUNDLE_OBSERVER: ContextVar[DrawBundleObserver | None] = ContextVar(
    "DRAW_BUNDLE_OBSERVER", default=None
)
"""The observer of every name bound to a list of named values, if any."""


class DataInput(ValueModel):
    """A name a program reads from its input data and does not declare.

    Parameters
    ----------
    name
        The name.
    element
        The element type of its value.
    extents
        The axes of its value, outermost first.
    open_axes
        Those of them only the data fix, by the names of their extents.
    """

    name: str
    element: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    extents: tuple[IndexTerm, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    open_axes: tuple[str, ...]


class ReportedDraw(ValueModel):
    """One draw, observation or marginalization of an elaborated program.

    Parameters
    ----------
    program
        The program's name in the elaborated program.
    site
        The site's label.
    kind
        Whether the step samples, observes, or marginalizes.
    family
        The distribution family.
    step_line
        The step's line in the elaborated program, from one; a program
        drawn in place keeps the lines of its own steps.
    step_col
        Its column, from zero.
    element
        The element type of the value.
    extents
        The value's axes, outermost first, plates before the event.
    event_rank
        How many of the axes, from the last, are one event's.
    codomain_length
        The length the program's codomain gave the draw's event, where the
        step states none, else ``None``.
    length_fixed
        Whether the program returns the draw at a row of that length.
    fixed_event
        Whether the compiled runtime builds the law only at an event of known
        length. It builds a law of points of a simplex at any length.
    inputs
        The program's undeclared inputs that share an open axis with the
        draw's event.
    """

    program: str
    site: str
    kind: str
    family: str
    step_line: int
    step_col: int
    element: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    extents: tuple[IndexTerm, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    event_rank: int
    codomain_length: int | None
    length_fixed: bool = True
    fixed_event: bool = False
    inputs: tuple[DataInput, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )


DrawObserver = Callable[[ReportedDraw], None]
"""Called with each draw of a program."""

DRAW_OBSERVER: ContextVar[DrawObserver | None] = ContextVar(
    "DRAW_OBSERVER", default=None
)
"""The observer of every program's draws in this context, if any.

A program reports its draws before its codomain is compared, so a refused
program has reported them, and again once every extent the comparison fixes
is read, so the last report of a site is its final type."""


CodomainDrawObserver = Callable[[CodomainDraw], None]
"""Called with each draw bound at another type than its family's samples."""

CODOMAIN_DRAW_OBSERVER: ContextVar[CodomainDrawObserver | None] = ContextVar(
    "CODOMAIN_DRAW_OBSERVER", default=None
)
"""The observer of every draw bound at another type in this context, if any.

The draw typing calls it once per step that draws a class, and once per step
through a kernel whose codomain reads the family's values by a conversion
(`draw_reading`). A draw that
keeps its family's own type is not reported."""

ElementParameterObserver = Callable[[ElementParameter], None]
"""Called with each domain parameter that is an element of a finite object."""

ELEMENT_PARAMETER_OBSERVER: ContextVar[ElementParameterObserver | None] = ContextVar(
    "ELEMENT_PARAMETER_OBSERVER", default=None
)
"""The observer of every program's finite domain parameters in this context.

A program reports each parameter once, where it is declared."""

_STEP_KINDS: Mapping[
    type[SampleStep | ObserveStep | MarginalizeStep],
    Literal["sample", "observe", "marginalize"],
] = {SampleStep: "sample", ObserveStep: "observe", MarginalizeStep: "marginalize"}
"""What each step that draws does with its draw."""

_CALL_LABEL_ROLES: frozenset[ParameterRole] = frozenset(
    {"domain", "scalar", "data", "index_map"}
)
"""The roles of a called program's inputs that are its input labels.

A call binds each such input that its arguments leave unsupplied, in its
bracket block. The other inputs are named by what they are, not by a
spelling of the program: an observation by its site, the numbers of a
parameter map by the module, a kernel's input locations by the kernel."""


class _InputBarrier(QiecModel):
    """The names a program's steps, run in place in a caller, may read there.

    A draw from a program runs the program's steps in the caller's scope
    under the draw's substitution: each parameter becomes its argument,
    each input label the name or number the draw binds it to, and each
    local a name of the caller's own. Every other name the steps read is
    a name the program reads without binding it, and must not resolve to
    a binding of the caller by its spelling. The barrier sits on the
    caller's scope while the steps elaborate: a lookup that finds one of
    the caller's names the substitution did not introduce, or a new data
    input it did not name, is an input label the draw leaves unbound.

    Parameters
    ----------
    caller_names
        The names visible in the caller where the draw is written.
    allowed
        The names the substitution introduces (the names its arguments
        and bindings read, and the aliases of computed arguments) and the
        names of learned parameters, which the module and not the
        caller names.
    refuse
        Refuses an input label the draw leaves unbound, located at the
        draw.
    """

    caller_names: frozenset[str] = frozenset()
    allowed: frozenset[str] = frozenset()
    refuse: Callable[[str], NoReturn] = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)

    def admits(self, name: str) -> bool:
        """Whether the steps behind the barrier may read a caller's name.

        Parameters
        ----------
        name : str
            The name a lookup found among the caller's bindings.

        Returns
        -------
        bool
            ``True`` unless the name is the caller's and the draw's
            substitution did not introduce it.
        """
        return name not in self.caller_names or name in self.allowed


class _Scope(QiecModel):
    """Bindings of one program body or marginalization scope.

    Parameters
    ----------
    locals
        Every bound name and its local, in binding order.
    steps
        The binds accumulated so far, each a binder and the computation
        it binds.
    referenced
        Names of enclosing bindings the scope has read, which a helper
        computation takes as parameters.
    group
        The grouping axis of a grouped marginalization scope, else
        ``None``.
    factors
        The axes a product grouping axis flattens, in order; the group
        itself for a single axis.
    grouping
        The grouping object's nominal factors, which an observation with
        no index map has to be plated over; ``None`` when the grouping
        axis names no object.
    grouping_text
        The grouping object as written.
    latent
        The latent and the place of the step whose marginalization scope
        this is, for a block not grouped by an ``over`` clause.
    weight_instance_cell
        Owned one-element cell.
        The local ``Weight`` instance a marginalization scope adds its
        weights to, else ``None`` for the program body.
    weight_type_cell
        Owned one-element cell.
        The type that instance accumulates.
    weights_added_cell
        Owned one-element cell.
        Whether a step of the scope has added to its ``Weight`` instance.
    outer
        The enclosing scope, else ``None``.
    barriers
        The input barriers of programs whose steps run in place in this
        scope, innermost last.
    """

    locals: dict[str, Local] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    steps: list[tuple[Local, Computation]] = dx.field(
        default_factory=list, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    referenced: set[str] = dx.field(
        default_factory=set, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    group: PlateAxis | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )
    factors: tuple[PlateAxis, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    grouping: tuple[str, ...] | None = None
    grouping_text: str = ""
    latent: tuple[str, int, int] | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )
    weight_instance_cell: list[NamedEffectInstance | None] = dx.field(
        default_factory=lambda: [None], opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    weight_type_cell: list[TypeExpr | None] = dx.field(
        default_factory=lambda: [None], opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    weights_added_cell: list[bool] = dx.field(
        default_factory=lambda: [False], opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    outer: _Scope | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    barriers: list[_InputBarrier] = dx.field(
        default_factory=list, opaque=True, extras=OPAQUE_BY_IDENTITY
    )

    def lookup(self, name: str) -> Local | None:
        """Find a binding in this scope or an enclosing one.

        Parameters
        ----------
        name : str
            The name.

        Returns
        -------
        Local | None
            The innermost binding, or ``None``.

        Raises
        ------
        QiecDiagnosticError
            If the binding is a caller's that a program's steps, run in
            place behind an input barrier, would read by its spelling.
        """
        scope: _Scope | None = self
        crossed: list[_InputBarrier] = []
        while scope is not None:
            crossed.extend(scope.barriers)
            local = scope.locals.get(name)
            if local is not None:
                for barrier in crossed:
                    if not barrier.admits(name):
                        barrier.refuse(name)
                if scope is not self:
                    self.referenced.add(name)
                return local
            scope = scope.outer
        return None

    def reads(self, name: str) -> Local | None:
        """The binding a name in an expression reads.

        A name is a local itself, or a path of fields ``p.l.m`` of the
        record local ``p``, which a define resolves the same way. A name
        whose head is not bound reads nothing here.

        Parameters
        ----------
        name : str
            The name, dotted or not.

        Returns
        -------
        Local | None
            The local itself, the record local the path starts at, or
            ``None``.

        Raises
        ------
        QiecDiagnosticError
            If the binding is a caller's behind an input barrier, as for
            `lookup`.
        """
        local = self.lookup(name)
        if local is not None or "." not in name:
            return local
        return self.lookup(name.partition(".")[0])

    def input_barriers(self) -> list[_InputBarrier]:
        """Every input barrier on this scope and the scopes enclosing it.

        Returns
        -------
        list[_InputBarrier]
            The barriers, innermost scope first.
        """
        found: list[_InputBarrier] = []
        scope: _Scope | None = self
        while scope is not None:
            found.extend(scope.barriers)
            scope = scope.outer
        return found

    def context(self) -> CheckContext:
        """The kernel context of every binding visible here.

        Returns
        -------
        CheckContext
            Outer bindings first, then this scope's.
        """
        chain: list[_Scope] = []
        scope: _Scope | None = self
        while scope is not None:
            chain.append(scope)
            scope = scope.outer
        locals_: list[Local] = []
        for item in reversed(chain):
            locals_.extend(item.locals.values())
        return CheckContext(locals=tuple(locals_))


@dataclass(frozen=True)
class _ArrowEndpoint:
    """A flat axis with the ordered factors that give its nominal identity."""

    factors: tuple[PlateAxis, ...]
    size: IndexTerm
    label: str | None = field(default=None, compare=False)

    @property
    def name(self) -> str:
        return self.label or " * ".join(factor.name for factor in self.factors)


@dataclass(frozen=True)
class _FiniteArrow:
    """An oriented table over two nominal finite objects."""

    domain: _ArrowEndpoint
    codomain: _ArrowEndpoint

    @property
    def tensor(self) -> TypeExpr:
        """The positional row-by-column representation used by QIEC."""
        return tensor_type(REAL, (self.domain.size, self.codomain.size))


@dataclass(frozen=True)
class _ArrowOperation:
    """A checked local arrow operation and its operand and result orientations."""

    kind: Literal["compose", "tensor", "fan", "dagger", "trace"]
    operands: tuple[tuple[LetExprNode, _FiniteArrow], ...]
    arrow: _FiniteArrow
    feedback: PlateAxis | None = None


def _scanned_names(steps: tuple[ProgramStep, ...]) -> frozenset[str]:
    """The names a program's let steps scan over.

    Parameters
    ----------
    steps : tuple[ProgramStep, ...]
        The steps, searched through marginalization scopes.

    Returns
    -------
    frozenset[str]
        The sequence names of every ``scan(step, xs)`` let.
    """
    found: set[str] = set()
    for step in steps:
        if isinstance(step, MarginalizeStep):
            found |= _scanned_names(step.scope)
        elif isinstance(step, LetStep):
            scan = scan_let_call(step.value)
            if scan is not None:
                found.add(scan.sequence)
    return frozenset(found)


def _bound_names(step: ProgramStep) -> frozenset[str]:
    """The names a step binds, with those its scope binds.

    Parameters
    ----------
    step : ProgramStep
        The step.

    Returns
    -------
    frozenset[str]
        The variables of a draw or observation, the name of a let, call,
        or score, and a block's latent with every name its scope binds.
    """
    if isinstance(step, SampleStep | ObserveStep):
        return frozenset(step.vars)
    if isinstance(step, LetStep | CallStep | ScoreStep):
        return frozenset({step.name})
    if isinstance(step, MarginalizeStep):
        found = {step.var}
        for inner in step.scope:
            found |= _bound_names(inner)
        return frozenset(found)
    return frozenset()


def _own_site_labels(steps: tuple[ProgramStep, ...]) -> frozenset[str]:
    """The labels of the sites a program body draws or observes itself.

    Parameters
    ----------
    steps : tuple[ProgramStep, ...]
        The steps, searched through marginalization scopes but not
        into the programs they call or scan with.

    Returns
    -------
    frozenset[str]
        The label of every ``sample`` and ``observe`` step and of every
        marginalized latent.
    """
    found: set[str] = set()
    for step in steps:
        if isinstance(step, SampleStep | ObserveStep):
            found.add(",".join(step.vars))
        elif isinstance(step, MarginalizeStep):
            found.add(step.var)
            found |= _own_site_labels(step.scope)
    return frozenset(found)


def reached_site_labels(
    name: str, declarations: Mapping[str, ProgramDecl]
) -> frozenset[str]:
    """The labels of every site a program reaches when it runs.

    A program reaches its own sites, the sites of the programs it calls
    with ``let y <- p(...)``, which keep their labels, and the sites of
    the step programs it scans with, which it reaches once per position
    under the same labels.

    Parameters
    ----------
    name : str
        The program's name.
    declarations : Mapping[str, ProgramDecl]
        The module's program declarations, step programs included.

    Returns
    -------
    frozenset[str]
        The labels; empty for a name that is not a program.
    """
    found: set[str] = set()
    pending = [name]
    visited: set[str] = set()
    while pending:
        current = pending.pop()
        if current in visited:
            continue
        visited.add(current)
        declaration = declarations.get(current)
        if declaration is None:
            continue
        found |= _own_site_labels(declaration.draws)
        pending.extend(_callees(declaration.draws))
    return frozenset(found)


def _callees(steps: tuple[ProgramStep, ...]) -> tuple[str, ...]:
    """The programs a body calls in place or scans with.

    Parameters
    ----------
    steps : tuple[ProgramStep, ...]
        The steps, searched through marginalization scopes.

    Returns
    -------
    tuple[str, ...]
        The callee of every ``let y <- p(...)`` and the step program
        of every ``let h = scan(step, xs)``.
    """
    found: list[str] = []
    for step in steps:
        if isinstance(step, CallStep):
            found.append(step.call.callee)
        elif isinstance(step, MarginalizeStep):
            found.extend(_callees(step.scope))
        elif isinstance(step, LetStep):
            scan = scan_let_call(step.value)
            if scan is not None:
                found.append(scan.step)
    return tuple(found)


def _zero_of(type_: TypeExpr) -> Value:
    """The zero of a state type.

    Parameters
    ----------
    type_ : TypeExpr
        ``Real``, ``Int``, or a tensor of either with literal extents.

    Returns
    -------
    Value
        The literal zero, or a tensor of zeros.

    Raises
    ------
    ValueError
        If the type has no zero.
    """
    if type_ == REAL:
        return LiteralValue(value=0.0, type=REAL)
    if type_ == INT:
        return LiteralValue(value=0, type=INT)
    shape = tensor_shape(type_)
    if shape is None or not shape[1] or not isinstance(shape[1][0], IndexLiteral):
        raise ValueError(f"{render_static(type_)} has no zero")
    inner: TypeExpr = (
        shape[0] if len(shape[1]) == 1 else tensor_type(shape[0], shape[1][1:])
    )
    return TensorValue(
        items=tuple(_zero_of(inner) for _ in range(int(shape[1][0].value))),
        result_type=type_,
    )


def _rows_axis(
    plate: PlateShape, step: SampleStep | ObserveStep | MarginalizeStep
) -> PlateAxis | None:
    """The plate axis a kernel's parameters vary along, if any.

    Parameters
    ----------
    plate : PlateShape
        The distribution's plate.
    step : SampleStep | ObserveStep | MarginalizeStep
        The step.

    Returns
    -------
    PlateAxis | None
        The leading batch axis when the step's ``: Axis`` annotation
        names it, else ``None``.
    """
    if (
        plate.batch
        and isinstance(step.index, TypeName)
        and plate.batch[0].name == step.index.name
    ):
        return plate.batch[0]
    return None


def _per_row(value: Value, head: HeadLayout, row: Local, rows_axis: PlateAxis) -> Value:
    """A learned kernel's head evaluated at every row of a plate.

    A per-coordinate head keeps the codomain's axis even at width one, as
    the plate's trailing axis is the codomain's width; any other head
    gains the rows as its leading axis.

    Parameters
    ----------
    value : Value
        The head at one row, reading the row through ``row``.
    head : HeadLayout
        The head's layout.
    row : Local
        The ``Int`` local the head reads the row through.
    rows_axis : PlateAxis
        The plate axis of the rows.

    Returns
    -------
    Value
        A comprehension over the rows.
    """
    if head.per_coordinate:
        (width,) = head.shape
        if width == 1:
            value = TensorValue(
                items=(value,), result_type=tensor_type(REAL, (_extent(1),))
            )
        dimensions: tuple[IndexTerm, ...] = (rows_axis.size, _extent(width))
    else:
        dimensions = (rows_axis.size, *(_extent(n) for n in head.shape))
    return Comprehension(
        binder=row,
        extent=rows_axis.size,
        body=value,
        result_type=tensor_type(REAL, dimensions),
    )


def _names_support(record: DistributionFamily, axis: PlateAxis) -> bool:
    """Whether a marginalization's annotated axis names the family's support.

    Parameters
    ----------
    record : DistributionFamily
        The family.
    axis : PlateAxis
        The annotated axis.

    Returns
    -------
    bool
        ``True`` for a class-index family, whose classes the axis
        names; a family with a fixed set of atoms has nothing for the
        axis to name, so the axis replicates the latent.
    """
    del axis
    return bool(record.class_count)


def _fixed_event(record: DistributionFamily) -> bool:
    """Whether a family's declaration fixes the extents of its event.

    A declared family whose value type is ``Real[Fin 2]`` draws a variate
    of that shape whatever its arguments, so an axis annotation on its
    step names the plate the variate repeats over; a family whose event
    extents its parameters set (``Dirichlet``, a declared family over a
    binder) has its event named by the annotation.

    Parameters
    ----------
    record : DistributionFamily
        The family.

    Returns
    -------
    bool
        Whether the family has an event and every event extent is a
        literal.
    """
    shape = record.effective_shape_signature.event_shape
    return bool(shape) and all(isinstance(extent, IndexLiteral) for extent in shape)


JOINT_VALUES = 1 << 16
"""The most joint values of a latent vector a marginalization enumerates."""


class _JointWeight(Exception):
    """A weight of a per-element block reads its whole latent vector."""

    def __init__(self, latent: tuple[str, int, int]) -> None:
        """Name the block.

        Parameters
        ----------
        latent : tuple[str, int, int]
            The block's latent and the place of its step.
        """
        super().__init__(latent[0])
        self.latent = latent


def _support_count(
    record: DistributionFamily, distribution: DistributionValue
) -> int | None:
    """How many values one element of an enumerated latent takes.

    Parameters
    ----------
    record : DistributionFamily
        The family.
    distribution : DistributionValue
        The latent's distribution.

    Returns
    -------
    int | None
        The size of the family's support, or the extent of the class axis of
        a class-index family; ``None`` when that is not a number.
    """
    if record.finite_support is not None:
        return len(record.finite_support)
    if distribution.plate.event:
        return _fixed_extent(distribution.plate.event[-1].size)
    return None


def _enumerable(record: DistributionFamily) -> bool:
    """Whether a marginalization over a family sums a finite support.

    Parameters
    ----------
    record : DistributionFamily
        The family.

    Returns
    -------
    bool
        ``True`` for a family with a finite support or a class-index
        family. A continuous family, a relaxation of a discrete one
        included, has no atoms to sum: its marginal is an integral.
    """
    return record.finite_support is not None or bool(record.class_count)


def _bare_init_family(morphism: MorphismDecl) -> str | None:
    """The family a morphism's bare ``~ Family`` initializer names.

    Parameters
    ----------
    morphism : MorphismDecl
        The morphism.

    Returns
    -------
    str | None
        The family's name when the initializer is a family with no
        arguments, written as a call or as a bare identifier; ``None``
        otherwise.
    """
    init = morphism.init_family
    if init is not None:
        return init.family if not init.args else None
    if isinstance(morphism.init_expr, ExprIdent):
        return morphism.init_expr.name
    return None


def _option_entry(options: tuple[OptionEntry, ...], key: str) -> OptionValue | None:
    """Read an option's value off an option block.

    Parameters
    ----------
    options : tuple[OptionEntry, ...]
        The block.
    key : str
        The option's key.

    Returns
    -------
    OptionValue | None
        The value of the first entry under the key, or ``None`` when
        absent.
    """
    for entry in options:
        if entry.key == key:
            return entry.value
    return None


def _source_kind(morphism: MorphismDecl) -> str:
    """The network kind a morphism's ``param_source`` option names.

    Parameters
    ----------
    morphism : MorphismDecl
        The morphism.

    Returns
    -------
    str
        The kind (``linear``, ``mlp``, ``identity``, ...), ``linear``
        when the option is absent.
    """
    source = _option_entry(morphism.options, "param_source")
    if isinstance(source, OptionCall):
        return source.func
    if isinstance(source, OptionName):
        return source.value
    return "linear"


def _option_value(options: tuple[OptionEntry, ...], key: str) -> str | float | None:
    """Read a scalar option off an option block.

    Parameters
    ----------
    options : tuple[OptionEntry, ...]
        The block.
    key : str
        The option's key.

    Returns
    -------
    str | float | None
        A name, a string, or a number, or ``None`` when absent or not
        scalar.
    """
    for entry in options:
        if entry.key != key:
            continue
        value = entry.value
        if isinstance(value, OptionName | OptionString):
            return value.value
        if isinstance(value, OptionNumber):
            return value.value
    return None


def _option_axes(options: tuple[OptionEntry, ...], key: str) -> tuple[str, ...]:
    """Read an axis list off an option block.

    Parameters
    ----------
    options : tuple[OptionEntry, ...]
        The block.
    key : str
        The option's key, ``over`` or ``iid_over``.

    Returns
    -------
    tuple[str, ...]
        The axis names; one name for a bare identifier.
    """
    for entry in options:
        if entry.key != key:
            continue
        value = entry.value
        if isinstance(value, OptionName):
            return (value.value,)
        if isinstance(value, OptionList):
            return tuple(
                item.value
                for item in value.items
                if isinstance(item, OptionName | OptionString)
            )
    return ()


def _step_over(step: SampleStep | ObserveStep | MarginalizeStep) -> tuple[str, ...]:
    """The axes a step's ``over`` clause names.

    Parameters
    ----------
    step : SampleStep | ObserveStep | MarginalizeStep
        The step.

    Returns
    -------
    tuple[str, ...]
        The axis names, from the axis-role clause or the option block;
        empty when the step names none.
    """
    if isinstance(step, SampleStep | ObserveStep) and step.axes is not None:
        return tuple(step.axes.over)
    return _option_axes(step.options, "over")


def _step_iid_over(
    step: SampleStep | ObserveStep | MarginalizeStep,
) -> tuple[str, ...]:
    """The axes a step's ``iid_over`` clause names.

    Parameters
    ----------
    step : SampleStep | ObserveStep | MarginalizeStep
        The step.

    Returns
    -------
    tuple[str, ...]
        The axis names, from the axis-role clause or the option block;
        empty when the step names none.
    """
    if isinstance(step, SampleStep | ObserveStep) and step.axes is not None:
        return tuple(step.axes.iid_over)
    return _option_axes(step.options, "iid_over")


def _annotation_is_iid(step: SampleStep | ObserveStep | MarginalizeStep) -> bool:
    """Whether a step's annotation names one of its ``iid_over`` axes.

    Such an annotation restates the axis: it is the plate the draws
    repeat over, never the variate's own axis.

    Parameters
    ----------
    step : SampleStep | ObserveStep | MarginalizeStep
        The step.

    Returns
    -------
    bool
        Whether the annotation is a type name among the ``iid_over`` axes.
    """
    return isinstance(step.index, TypeName) and step.index.name in _step_iid_over(step)


def _draw_value_expression(argument: DrawArg) -> LetExprNode:
    """A step argument as the value expression a call passes.

    A family construction is the call of the family with its arguments
    by name; any other argument is the value it spells.

    Parameters
    ----------
    argument : DrawArg
        The argument.

    Returns
    -------
    LetExprNode
        The expression.
    """
    if isinstance(argument, DrawArgDist):
        names = tuple(
            item.parameter if isinstance(item, DrawArgNamed) else ""
            for item in argument.args
        )
        return LetExprCall(
            func=argument.family,
            args=tuple(
                _draw_value_expression(
                    item.value if isinstance(item, DrawArgNamed) else item
                )
                for item in argument.args
            ),
            arg_names=names if any(names) else (),
            line=argument.line,
            col=argument.col,
        )
    if isinstance(argument, DrawArgList):
        return LetExprList(
            items=tuple(_draw_value_expression(item) for item in argument.items)
        )
    return draw_argument_expression(argument)


def _factors(expr: ObjectExpr) -> tuple[ObjectExpr, ...]:
    """Flatten a product object expression into its factors.

    Parameters
    ----------
    expr : ObjectExpr
        The expression.

    Returns
    -------
    tuple[ObjectExpr, ...]
        The factors in source order; a non-product is its own factor.
    """
    if isinstance(expr, ObjectProduct):
        return tuple(
            item for component in expr.components for item in _factors(component)
        )
    return (expr,)


def _free_let_names(
    expr: LetExprNode, bound: frozenset[str] = frozenset()
) -> list[str]:
    """The variables a let expression reads, in first-use order.

    Parameters
    ----------
    expr : LetExprNode
        The expression.
    bound : frozenset[str]
        Names bound inside the expression.

    Returns
    -------
    list[str]
        Free variable names, without repeats.
    """
    return list(free_let_names(expr, bound=bound))


def _is_gap(kinds: Sequence[str]) -> bool:
    """Whether a resolution failure names a construct outside the calculus.

    Parameters
    ----------
    kinds : Sequence[str]
        The failure's structured kinds.

    Returns
    -------
    bool
        ``True`` for a network-parameterized morphism the elaboration
        has no form for, or a ``scan`` recurrence outside the shapes
        it elaborates.
    """
    return any(kind.startswith(("param-source:", "scan:")) for kind in kinds)


def _refusal_site(error: StepResolutionError, node: SourceLocated) -> SourceLocated:
    """Where a resolution failure is reported.

    Parameters
    ----------
    error : StepResolutionError
        The failure.
    node : SourceLocated
        The step whose elaboration ran the resolution.

    Returns
    -------
    SourceLocated
        The construct the failure refuses, when the failure locates it;
        otherwise the step.
    """
    return error if error.line else node


def _unknown_call(
    expr: LetExprNode,
    macros: Mapping[str, object],
    families: Mapping[str, DistributionFamily] = FAMILIES,
    *,
    known: Callable[[LetExprCall], bool] | None = None,
) -> str | None:
    """Name the first call to something the pure layer does not define.

    Parameters
    ----------
    expr : LetExprNode
        The expression.
    macros : Mapping[str, object]
        The lambda-bound names in scope.

    Returns
    -------
    str | None
        The called name, or ``None`` when every call is a builtin, a
        reduction, a last-axis operation, a family, or a macro.
    """
    for node in walk_let_expr(expr):
        if isinstance(node, LetExprCall) and not _pure_layer_call(
            node, macros, families, known=known
        ):
            return node.func
    return None


def _pure_layer_call(
    call: LetExprCall,
    macros: Mapping[str, object],
    families: Mapping[str, DistributionFamily] = FAMILIES,
    *,
    known: Callable[[LetExprCall], bool] | None = None,
) -> bool:
    """Whether the pure layer defines what a call names.

    Parameters
    ----------
    call : LetExprCall
        The call.
    macros : Mapping[str, object]
        The lambda-bound names in scope.
    families : Mapping[str, DistributionFamily]
        The distribution families in scope.
    known : Callable[[LetExprCall], bool] or None
        Further calls the caller defines, such as constructor calls.

    Returns
    -------
    bool
        Whether the call is a builtin, a reduction, a last-axis
        operation, a family, a macro, a site, or one ``known`` accepts.
    """
    return (
        call.func in PURE_BUILTINS
        or call.func in families
        or call.func in macros
        or call.func in _CHART_BUILTINS
        or call.func == "site"
        or (known is not None and known(call))
    )


def _chart_construct(
    expr: LetExprNode, *, checked: Callable[[LetExprMethodCall], bool]
) -> str | None:
    """Name a chart construct inside a let expression, if any.

    Parameters
    ----------
    expr : LetExprNode
        The expression.

    Returns
    -------
    str | None
        A description of the first method call or chart builtin found,
        or ``None``.
    """
    for node in walk_let_expr(expr):
        if (
            isinstance(node, LetExprMethodCall)
            and node.method != "goal_weight"
            and not checked(node)
        ):
            return f"the method call `.{node.method}(...)`"
        if (
            isinstance(node, LetExprCall)
            and not node.arg_names
            and node.func in _CHART_BUILTINS
        ):
            return f"the builtin `{node.func}(...)`"
    return None


def _index_names(expr: LetExprNode) -> list[str]:
    """The variables an expression uses as tensor indices.

    Parameters
    ----------
    expr : LetExprNode
        The expression.

    Returns
    -------
    list[str]
        Names whose elements serve as an index, in order: a name
        written as an index (``E[tokens]``), and a name gathered from in
        an index position (``E[tokens[q], k]``), whose gathered entries
        are the index values.
    """
    found: list[str] = []
    for node in walk_let_expr(expr):
        if not isinstance(node, LetExprIndex):
            continue
        for index in node.indices:
            source = index
            while isinstance(source, LetExprIndex):
                source = source.array
            if isinstance(source, LetExprVar) and source.name not in found:
                found.append(source.name)
    return found


def _row_operand(value: LetExprNode | DrawArg) -> LetExprNode | None:
    """Unwrap operations that preserve every axis of a table row.

    Parameters
    ----------
    value : LetExprNode or DrawArg
        A let binding's expression or a family argument.

    Returns
    -------
    LetExprNode or None
        The operand before any rowwise operations, or None for a
        draw argument that does not compute a value expression.
    """
    if isinstance(value, DrawArgNamed):
        value = value.value
    if isinstance(value, DrawArg):
        if not is_value_call(value):
            return None
        try:
            value = argument_expression(value)
        except NotAValue:
            return None
    while (
        isinstance(value, LetExprCall)
        and value.func in _ROWWISE
        and len(value.args) == 1
    ):
        value = value.args[0]
    return value


def _gathered_tables(steps: Sequence[ProgramStep]) -> dict[str, int]:
    """The names let expressions only gather from, with the axes they index.

    A name subscripted as ``table[i]`` or ``table[i, j]``, and read no
    other way, is a lookup table: its extents are those of whatever it
    tabulates, not of the plate the gather's result ranges over. A name
    also read whole, as an operand or a draw argument, keeps the type
    that use gives it.

    Parameters
    ----------
    steps : Sequence[ProgramStep]
        The program's steps, marginalization scopes included.

    Returns
    -------
    dict[str, int]
        Each gathered name and how many axes one gather indexes; the
        largest such count when it is gathered more than once.
    """
    tables: dict[str, int] = {}
    whole: set[str] = set()

    def visit(body: Sequence[ProgramStep]) -> None:
        """Record the gathers and whole reads of a body's steps.

        Parameters
        ----------
        body : Sequence[ProgramStep]
            The steps.
        """
        for step in body:
            if isinstance(step, MarginalizeStep):
                visit(step.scope)
            expressions: list[LetExprNode] = []
            if isinstance(step, SampleStep | ObserveStep | MarginalizeStep):
                for argument in step.args or ():
                    if isinstance(row := _row_operand(argument), LetExprIndex):
                        # A computed index or a rowwise call on a gather
                        # reads the table as the corresponding let does.
                        expressions.append(row)
                    else:
                        whole.update(_argument_names(argument))
            elif isinstance(step, LetStep | ScoreStep):
                expressions.append(step.value)
            gathered: dict[str, int] = {}
            reads: dict[str, int] = {}
            for node in (
                node for expression in expressions for node in walk_let_expr(expression)
            ):
                if isinstance(node, LetExprVar):
                    reads[node.name] = reads.get(node.name, 0) + 1
                if not isinstance(node, LetExprIndex):
                    continue
                if isinstance(node.array, LetExprVar):
                    # The innermost subscript of a chain holds the name.
                    name = node.array.name
                    gathered[name] = gathered.get(name, 0) + 1
                rank = len(node.indices)
                array = node.array
                while isinstance(array, LetExprIndex):
                    rank += len(array.indices)
                    array = array.array
                if isinstance(array, LetExprVar):
                    tables[array.name] = max(rank, tables.get(array.name, 0))
            whole.update(
                name for name, count in reads.items() if count > gathered.get(name, 0)
            )

    visit(steps)
    return {name: rank for name, rank in tables.items() if name not in whole}


type _Shape = tuple[IndexTerm, ...]
"""The dimensions of a value, outermost first; empty for a scalar."""


def _leading_axes_over(held: AxisObjects, plate: AxisObjects) -> int:
    """How many leading axes of a value range over the axes of a plate.

    Parameters
    ----------
    held : AxisObjects
        The objects of the value's axes.
    plate : AxisObjects
        The objects of the plate's axes.

    Returns
    -------
    int
        The number of leading axes over declared objects of the plate, each
        axis of the plate counted once.
    """
    free = [item for item in plate if item is not None]
    count = 0
    for item in held:
        if item not in free:
            break
        free.remove(item)
        count += 1
    return count


def _tie_extents(
    parameter: TypeExpr, bound: TypeExpr, extents: dict[str, IndexTerm]
) -> None:
    """Tie a callee's open extents to the extents of a value passed to it.

    Parameters
    ----------
    parameter : TypeExpr
        The callee's parameter type, which may mention its index
        variables.
    bound : TypeExpr
        The type of the value the caller passes.
    extents : dict[str, IndexTerm]
        The callee's index variables tied so far, extended in place with
        each variable that is the size of one of the parameter's axes, or
        of the ``Fin`` its entries are elements of, taken from the passed
        value's type at the same place.
    """
    expected = tensor_shape(parameter) or (parameter, ())
    actual = tensor_shape(bound) or (bound, ())
    if len(expected[1]) != len(actual[1]):
        return
    counted = (fin_extent(expected[0]), fin_extent(actual[0]))
    elements = () if None in counted else (cast(tuple[IndexTerm, IndexTerm], counted),)
    for wanted, given in (*zip(expected[1], actual[1], strict=True), *elements):
        if isinstance(wanted, IndexVariable) and wanted.name not in extents:
            extents[wanted.name] = given


def _specialized_scan_step(
    elaborator: _Elaborator,
    step_name: str,
    scan: ScanCall,
    scope: _Scope,
    state: _ProgramState,
    node: LetStep,
) -> str:
    """The scan step specialized to the bindings its cell reads.

    A program cell is elaborated on its own, so a free data name it
    reads is typed from its uses there, as host data: a scalar for a
    bare use, a table of open extents for a subscripted one. The apply
    step binds each such label to a name resolved in the scanning
    program's scope; when that name is a binding of the program, the
    cell reads the binding, so it is elaborated again with each such
    label at its binding's type, under a name of its own, and the step
    program calls that specialization.

    Parameters
    ----------
    elaborator : _Elaborator
        The module's elaborator.
    step_name : str
        The step program the scan runs.
    scan : ScanCall
        The scan, whose bindings name what each label reads.
    scope : _Scope
        The scanning program's scope at the scan.
    state : _ProgramState
        The scanning program's state, whose helpers gain the
        specialized step and cell.
    node : LetStep
        The scan's step.

    Returns
    -------
    str
        The specialized step program's name, or ``step_name`` when no
        binding of the scanning program differs from the type the
        cell reads its name at.
    """
    step_decl = elaborator._program_declarations.get(step_name)
    if step_decl is None:
        return step_name
    suffix = f"__in_{state.declaration.name}_{node.name}"
    draws = list(step_decl.draws)
    changed = False
    for index, draw in enumerate(step_decl.draws):
        if not isinstance(draw, CallStep):
            continue
        cell_decl = elaborator._program_declarations.get(draw.call.callee)
        cell_entry = next(
            (item for item in elaborator.entries if item.name == draw.call.callee), None
        )
        if cell_decl is None or cell_entry is None:
            continue
        pins: dict[str, TypeExpr] = {}
        for parameter in cell_entry.parameters:
            if parameter.role != "data":
                continue
            bound = scan.bound(parameter.name)
            binding = scope.lookup(bound) if bound is not None else None
            if binding is not None and binding.type != parameter.type:
                pins[parameter.name] = binding.type
        if not pins:
            continue
        cell_name = f"{cell_decl.name}{suffix}"
        state.helpers.extend(
            _elaborate_nested_program(elaborator, cell_decl.with_(name=cell_name), pins)
        )
        draws[index] = draw.with_(call=draw.call.with_(callee=cell_name))
        changed = True
    if not changed:
        return step_name
    specialized = step_decl.with_(name=f"{step_name}{suffix}", draws=tuple(draws))
    state.helpers.extend(_elaborate_nested_program(elaborator, specialized, {}))
    return specialized.name


def _fed_binders(
    declaration: ProgramDecl, feeds: Sequence[TypeExpr]
) -> dict[str, IndexTerm]:
    """The static binders of a program that the values it is run at fix.

    Parameters
    ----------
    declaration : ProgramDecl
        The program, a scan's cell.
    feeds : Sequence[TypeExpr]
        The type of the value fed to each leading factor of its domain.

    Returns
    -------
    dict[str, IndexTerm]
        The size of each static binder that is itself a factor fed the
        elements of a ``Fin``, by name.
    """
    sizes = {
        binder.name
        for binder in declaration.binders
        if isinstance(binder, QiecIndexBinder) and isinstance(binder.sort, QiecNatSort)
    }
    sizes |= {
        parameter.name
        for parameter in declaration.type_params or ()
        if isinstance(parameter, ObjectParam) and parameter.universe == "FinSet"
    }
    fed: dict[str, IndexTerm] = {}
    for factor, feed in zip(_factors(declaration.domain), feeds, strict=False):
        extent = fin_extent(feed)
        if isinstance(factor, TypeName) and factor.name in sizes and extent is not None:
            fed.setdefault(factor.name, extent)
    return fed


def _elaborate_nested_program(
    elaborator: _Elaborator,
    declaration: ProgramDecl,
    pins: Mapping[str, TypeExpr],
    sizes: Mapping[str, IndexTerm] | None = None,
) -> tuple[NamedComputation, ...]:
    """Elaborate a program while another program is being elaborated.

    Parameters
    ----------
    elaborator : _Elaborator
        The module's elaborator.
    declaration : ProgramDecl
        The program.
    pins : Mapping[str, TypeExpr]
        Types fixed for free names the program reads, written in the
        enclosing program's extents.
    sizes : Mapping[str, IndexTerm] or None
        Sizes fixed for the program's static binders, in the same extents;
        its telescope binds the others.

    Returns
    -------
    tuple[NamedComputation, ...]
        The program's computation and its helpers.
    """
    saved_state = elaborator._program_state
    saved_macros = elaborator._lambda_macros
    saved_pins = elaborator._pinned_types
    saved_sizes = elaborator._pinned_sizes
    # The enclosing program's static binders are its own: the nested
    # program is a computation of its own telescope, whose binders may
    # take the same names. A pinned type keeps its element and its
    # axes, and an axis the enclosing program's extents size is open in
    # the nested program, under a name none of its binders can take,
    # so its uses fix it and the caller ties it to the enclosing extent.
    enclosing = (
        elaborator._release_program_objects(saved_state.template_objects)
        if saved_state is not None
        else {}
    )
    foreign = StaticSubstitution(
        indices=tuple(
            (
                name,
                IndexVariable(name=_helper_name(_ENCLOSING, name), sort=binder.sort),
            )
            for name, binder in (
                saved_state.extents.items() if saved_state is not None else ()
            )
        )
    )
    elaborator._lambda_macros = {}
    elaborator._pinned_types = {
        name: substitute_type(type_, foreign) for name, type_ in pins.items()
    }
    elaborator._pinned_sizes = {
        name: substitute_index(size, foreign) for name, size in (sizes or {}).items()
    }
    elaborator._program_declarations[declaration.name] = declaration
    try:
        computations = elaborator._elaborate_program(declaration)
        if (
            saved_state is not None
            and declaration.name in elaborator.local_arrow_programs
        ):
            elaborator.local_arrow_programs.add(saved_state.declaration.name)
        return computations
    finally:
        elaborator._program_state = saved_state
        elaborator._lambda_macros = saved_macros
        elaborator._pinned_types = saved_pins
        elaborator._pinned_sizes = saved_sizes
        elaborator._program_objects.update(enclosing)


def _scan_step_inputs(
    elaborator: _Elaborator,
    step_name: str,
    step_entry: ProgramEntry,
    signature: ComputationSignature,
    extent: IndexTerm,
    scan: ScanCall,
    scope: _Scope,
    state: _ProgramState,
    node: LetStep,
    tied: Mapping[str, IndexTerm],
    *,
    chain_entry: str | None = None,
) -> tuple[list[Local], list[bool], tuple[StaticArgument, ...], StaticSubstitution]:
    """The inputs a scan passes its step after the entry and the state.

    Parameters
    ----------
    elaborator : _Elaborator
        The module's elaborator.
    step_name : str
        The step program the scan runs at every position.
    step_entry : ProgramEntry
        Its entry, whose parameters after the first two are passed.
    signature : ComputationSignature
        Its signature, whose telescope the passed inputs fix.
    extent : IndexTerm
        The number of positions the scan runs over.
    scan : ScanCall
        The scan, whose bindings name what each free data label of the
        step reads.
    scope : _Scope
        The scanning program's scope at the scan, which gains the
        inputs it declares.
    state : _ProgramState
        The scanning program's state.
    node : LetStep
        The scan's step.
    tied : Mapping[str, IndexTerm]
        Extents of the step the scan fixes apart from its inputs, as a
        marginalized chain fixes the number of states by the first
        state's distribution.
    chain_entry
        The cell's entry binder for a marginalized chain. Reading a table
        by that binder constrains the scanning program's domain.

    Returns
    -------
    tuple[list[Local], list[bool], tuple[StaticArgument, ...], StaticSubstitution]
        The scanning program's local passed for each parameter; for
        each, whether it is a sequence of observations read at the
        position; the step's static arguments; and the substitution
        fixing the step's open extents.

    Raises
    ------
    QiecDiagnosticError
        If the apply step leaves a free data label of the step unbound,
        the scanning program binds a name the step observes at every
        position, a learned parameter of the step is also a binding of
        the scanning program, or no input fixes one of the step's open
        extents.
    """
    # The step's remaining inputs pass through the recurrence from
    # the scanning program. A free data label the step reads is what
    # the apply step binds it to: a name resolved in the scanning
    # program's scope, its binding before the scan, else an input of
    # the scanning program. A learned parameter of the step is the
    # scanning program's parameter of that name. An observation the
    # step scores is one observation per position: the scanning
    # program takes the sequence of them, and position ``t`` reads
    # its ``t``-th entry.
    # The step's own open extents (a table it reads as host data) are
    # tied to extents of the scanning program, from the binding the
    # scanning program passes or from a fresh input of its own.
    # A literal a table the step reads gives one of its binders fixes the
    # binder, as the passed tables do.
    module_extents = elaborator._module_extents(state)
    extents: dict[str, IndexTerm] = {
        **{
            binder.name: IndexVariable(name=binder.name, sort=binder.sort)
            for binder in signature.telescope
            if binder.name in module_extents
        },
        **tied,
    }
    passed: list[Local] = []
    positional: list[bool] = []
    declared = {name for name, _ in state.parameters}
    for parameter in step_entry.parameters[2:]:
        source = parameter.name
        if parameter.role == "data":
            bound = scan.bound(parameter.name)
            if bound is None:
                _refuse_unbound_scan_label(elaborator, scan, parameter.name, node)
            _mark_scan_label_read(state, node, parameter.name)
            source = bound
            existing = scope.lookup(source)
        elif parameter.role == "observation":
            existing = scope.lookup(source)
        else:
            existing = scope.lookup(source) if source in declared else None
        if existing is not None:
            _tie_extents(parameter.type, existing.type, extents)
        if parameter.role == "observation":
            if scope.lookup(parameter.name) is not None:
                elaborator._fail(
                    node,
                    f"the scan step {step_name!r} observes "
                    f"{parameter.name!r} at every position, so the "
                    f"scanning program cannot also bind {parameter.name!r}",
                    code="qiec-program",
                )
            observed = elaborator._passed_input_type(
                parameter.name, parameter.type, state, extents
            )
            observed_shape = tensor_shape(observed)
            sequence_type: TypeExpr = (
                tensor_type(observed, (extent,))
                if observed_shape is None
                else tensor_type(observed_shape[0], (extent, *observed_shape[1]))
            )
            passed.append(
                elaborator._declare_parameter(
                    parameter.name,
                    sequence_type,
                    parameter.role,
                    scope,
                    state,
                    node,
                )
            )
            positional.append(True)
            continue
        if existing is None:
            existing = elaborator._declare_parameter(
                source,
                elaborator._passed_input_type(source, parameter.type, state, extents),
                parameter.role,
                scope,
                state,
                node,
            )
        passed.append(existing)
        positional.append(False)
    # A passed value whose extent differs from the one the step reads it
    # at is refused here, naming the index the step reads it by.
    reads = elaborator._index_reads.get(step_name, {})
    binders = {binder.name for binder in signature.telescope}
    tying = StaticSubstitution(indices=tuple(extents.items()))
    for parameter, local in zip(step_entry.parameters[2:], passed, strict=True):
        wanted = tensor_shape(substitute_type(parameter.type, tying))
        given = tensor_shape(local.type)
        if wanted is None or given is None or len(wanted[1]) != len(given[1]):
            continue
        for position, (expected, actual) in enumerate(
            zip(wanted[1], given[1], strict=True)
        ):
            if expected == actual or _index_variables_in((expected,)) & binders:
                continue
            read = reads.get((parameter.name, position))
            reason_pieces = (
                (
                    f"reads it by {read[0]!r}, an index of '",
                    mention_static(read[1]),
                    "', whose extent is ",
                    mention_static(expected),
                )
                if read is not None
                else ("reads it at extent ", mention_static(expected))
            )
            elaborator._fail(
                node,
                phrase(
                    f"the scan passes {local.name!r} with extent ",
                    mention_static(actual),
                    f" at axis {position}, but the cell {scan.step!r} ",
                    *reason_pieces,
                ),
                code=(
                    "qiec-chain-entry"
                    if read is not None and read[0] == chain_entry
                    else "qiec-program"
                ),
            )
    unresolved = [
        binder.name for binder in signature.telescope if binder.name not in extents
    ]
    if unresolved:
        elaborator._fail(
            node,
            f"scan steps with {step_name!r}, whose open extents "
            f"{', '.join(unresolved)} no input of the scanning program fixes",
            code="qiec-program",
        )
    step_statics: tuple[StaticArgument, ...] = tuple(
        extents[binder.name] for binder in signature.telescope
    )
    substitution = StaticSubstitution(
        indices=tuple(
            (binder.name, extents[binder.name]) for binder in signature.telescope
        )
    )
    return passed, positional, step_statics, substitution


def _report_bundle(
    step: LetStep, paired: tuple[str, ...] | None, state: _ProgramState
) -> None:
    """Tell the observer, if any, about a name bound to a list of names.

    Parameters
    ----------
    step : LetStep
        The step.
    paired : tuple[str, ...] | None
        The names the step pairs position by position, if it does.
    state : _ProgramState
        The program's accumulating state.
    """
    observer = DRAW_BUNDLE_OBSERVER.get()
    if observer is None:
        return
    items = paired
    if isinstance(step.value, LetExprList):
        items = tuple(
            item.name for item in step.value.items if isinstance(item, LetExprVar)
        )
        if len(items) != len(step.value.items):
            return
    if items:
        observer(
            DrawBundle(
                program=state.declaration.name,
                binder=step.name,
                items=items,
                step_line=step.line,
                step_col=step.col,
            )
        )


def _record_scan_bindings(scan: ScanCall, state: _ProgramState, node: LetStep) -> None:
    """Note the labels an apply step binds and those its scan reads.

    Every scan an apply step expands to carries the step's line and
    column and all of its bindings; each scan marks the labels its
    initial state and its step read, and `_refuse_unread_scan_bindings`
    refuses a label no scan of the step read.

    Parameters
    ----------
    scan : ScanCall
        The scan.
    state : _ProgramState
        The scanning program's state.
    node : LetStep
        The scan's step, at the apply step's position.
    """
    key = (node.line, node.col)
    _, read = state.scan_bindings.setdefault(
        key, (tuple(binding.label for binding in scan.bindings), set())
    )
    if scan.init_label is not None:
        read.add(scan.init_label)


def _refuse_unbound_scan_label(
    elaborator: _Elaborator, scan: ScanCall, label: str, node: LetStep
) -> NoReturn:
    """Refuse a free data label of a scan that the apply step leaves unbound.

    Parameters
    ----------
    elaborator : _Elaborator
        The module's elaborator.
    scan : ScanCall
        The scan.
    label : str
        The label its step reads.
    node : LetStep
        The scan's step, at the apply step's position.

    Raises
    ------
    QiecDiagnosticError
        Always, naming the label and the apply step.
    """
    elaborator._fail(
        node,
        f"a scan of the apply step at line {node.line} reads the input label "
        f"{label!r}, which the step does not bind; write `[{label} = <name>]` "
        f"on that step, or `[{label}]` for the program's name spelled like it",
        code="qiec-program",
    )


def _mark_scan_label_read(state: _ProgramState, node: LetStep, label: str) -> None:
    """Note that a scan of an apply step read one of its labels.

    Parameters
    ----------
    state : _ProgramState
        The scanning program's state.
    node : LetStep
        The scan's step, at the apply step's position.
    label : str
        The label.
    """
    entry = state.scan_bindings.get((node.line, node.col))
    if entry is not None:
        entry[1].add(label)


def _refuse_unread_scan_bindings(elaborator: _Elaborator, state: _ProgramState) -> None:
    """Refuse an apply step's binding that none of its scans reads.

    Parameters
    ----------
    elaborator : _Elaborator
        The module's elaborator.
    state : _ProgramState
        The program's state after its steps.

    Raises
    ------
    QiecDiagnosticError
        If a label bound at an apply step is neither a free data label of
        one of its scans nor the label of a scan's initial state.
    """
    for (line, col), (labels, read) in state.scan_bindings.items():
        unread = [label for label in labels if label not in read]
        if unread:
            elaborator._fail(
                state.declaration,
                f"the apply step at line {line}, column {col + 1} binds "
                f"{', '.join(repr(label) for label in unread)}, which none of "
                f"its scans reads",
                code="qiec-program",
            )


_CHAIN = CHAIN_NAMESPACE
"""The namespace of the names a marginalized chain's elaboration generates."""

_SCAN = "$scan"
"""The namespace of the names a scan's elaboration generates."""

_ENCLOSING = "$enclosing"
"""The namespace a nested program reads its enclosing program's extents in."""


def _helper_name(helper: str, role: str) -> str:
    """A name a generated helper binds, apart from every authored name.

    The name is ``helper$role``, and both namespaces start with ``$``.
    ``$`` is no identifier character, and a program draw renames a local
    ``z`` under its binder ``x`` to ``x$z``, which starts with the
    binder's first character, so no authored or draw-renamed name starts
    with ``$``. Every passed input is named by `_helper_input` under
    ``helper$input$``; a role holds no ``$``, so the helper's own names
    stay apart from its inputs whatever the inputs are named.

    Parameters
    ----------
    helper : str
        The helper's namespace, `_CHAIN` or `_SCAN`.
    role : str
        What the name holds in the helper, such as ``"t"`` or
        ``"row_0"``.

    Returns
    -------
    str
        The name ``helper$role``.

    Raises
    ------
    ValueError
        If the role holds ``$``, which would let it share a name with a
        passed input.
    """
    if "$" in role:
        raise ValueError(f"the helper role {role!r} holds the reserved '$'")
    return f"{helper}${role}"


def _helper_local(helper: str, role: str, type_: TypeExpr) -> Local:
    """A local of a generated helper that no input it passes can share.

    Parameters
    ----------
    helper : str
        The helper's namespace, `_CHAIN` or `_SCAN`.
    role : str
        What the local holds in the helper, such as ``"t"`` or
        ``"row_0"``.
    type_ : TypeExpr
        The local's type.

    Returns
    -------
    Local
        The local named by `_helper_name`.

    Raises
    ------
    ValueError
        If the role holds ``$``.
    """
    return Local(name=_helper_name(helper, role), type=type_)


def _helper_input(helper: str, item: Local) -> Local:
    """The local a generated helper binds one passed input to.

    Parameters
    ----------
    helper : str
        The helper's namespace, as given to `_helper_local`.
    item : Local
        The scanning program's local the helper is passed.

    Returns
    -------
    Local
        A local of the item's type named ``helper$input$<name>``, distinct
        from every local `_helper_local` names and, since the scanning
        program's locals have distinct names, from every other input.
    """
    return Local(name=f"{helper}$input${item.name}", type=item.type)


def _chain_sequence(
    elaborator: _Elaborator, scan: ScanCall, scope: _Scope, node: LetStep
) -> tuple[Local, IndexTerm, TypeExpr]:
    """The sequence a marginalized chain runs over.

    Parameters
    ----------
    elaborator : _Elaborator
        The module's elaborator.
    scan : ScanCall
        The marginalized scan.
    scope : _Scope
        The scanning program's scope at the scan.
    node : LetStep
        The scan's step.

    Returns
    -------
    tuple[Local, IndexTerm, TypeExpr]
        The sequence's binding, the number of its positions, and the type
        of the entry at each.

    Raises
    ------
    QiecDiagnosticError
        If the name is not bound, or its value has no axis.
    """
    local = scope.lookup(scan.sequence)
    if local is None:
        elaborator._fail(
            node,
            f"the marginalized chain runs over {scan.sequence!r}, which is "
            "neither bound nor a program input",
            code="qiec-program",
        )
    shape = tensor_shape(local.type)
    if shape is None or not shape[1]:
        elaborator._fail(
            node,
            f"the marginalized chain runs over {scan.sequence!r}, which is "
            "not a sequence",
            code="qiec-program",
        )
    return (
        local,
        shape[1][0],
        shape[0] if len(shape[1]) == 1 else tensor_type(shape[0], shape[1][1:]),
    )


def _relate_chain_shapes(
    elaborator: _Elaborator,
    node: LetStep,
    cell: MarkovCell,
    related: Sequence[tuple[str, StaticArgument, str, StaticArgument]],
    code: str = "qiec-program",
) -> None:
    """Refuse a chain two of whose parts have shapes the chain sets equal.

    Parameters
    ----------
    elaborator : _Elaborator
        The module's elaborator.
    node : LetStep
        The scan's step, the refusal's location.
    cell : MarkovCell
        The chain's cell.
    related : Sequence[tuple[str, StaticArgument, str, StaticArgument]]
        Each pair of parts: what the first is, its count or type, what the
        second is, and its count or type.
    code : str
        The refusal's code.

    Raises
    ------
    QiecDiagnosticError
        If a pair is of two shapes.
    """
    for given, shape, required, other in related:
        if shape != other:
            elaborator._fail(
                node,
                phrase(
                    f"in the marginalized chain over {cell.name!r}, {given} is ",
                    mention_static(shape),
                    f" and {required} is ",
                    mention_static(other),
                    ", which the chain sets equal",
                ),
                code=code,
            )


def _elaborate_marginal_chain(
    elaborator: _Elaborator,
    scan: ScanCall,
    scope: _Scope,
    state: _ProgramState,
    node: LetStep,
) -> None:
    """Elaborate a marginalized chain to its log marginal likelihood.

    The scan's cell returns the latent it marginalizes, so the chain
    ``z_0 ~ init``, ``z_t ~ cell's transition from z_{t-1}``, with
    each position's observations scored at ``z_t``, has every state
    summed out. The cell elaborates to a row: the program that, at
    an entry and a previous state, binds its block's latent to the
    block's weighted shots, ``log p(z_t = j | z_{t-1}) + log p(obs_t
    | z_t = j)`` for every state ``j``, enumerated under the table
    handler. A recursion over the positions carries the log filtering
    distribution ``log p(z_t | obs_{1..t})`` and adds each position's
    evidence, which is the forward algorithm in log space::

        table_t[j] = logsumexp_i(carried[i] + row(x_t, i)[j])
        evidence_t = logsumexp_j(table_t[j])
        carried'   = table_t - evidence_t

    starting from ``log init``, and the sum of the evidences is the
    log marginal likelihood, bound to the step's name and scored.

    Parameters
    ----------
    elaborator : _Elaborator
        The module's elaborator.
    scan : ScanCall
        The marginalized scan: its cell, its sequence, and the name
        of the first state's distribution.
    scope : _Scope
        The scanning program's scope at the scan.
    state : _ProgramState
        The scanning program's accumulating state.
    node : LetStep
        The scan's step.

    Raises
    ------
    QiecDiagnosticError
        If the cell is not a chain step the forward algorithm sums
        out, the sequence or
        the first state's distribution is not bound, or the entries
        are not what the cell reads.
    """
    cell_decl = elaborator._program_declarations.get(scan.step)
    if cell_decl is None:
        elaborator._fail(
            node,
            f"the marginalized chain runs {scan.step!r}, which is not a program",
            code="qiec-program",
        )
    try:
        cell = markov_cell(cell_decl)
        messages = chain_messages(
            cell,
            elaborator.distribution_families,
            "zero"
            if scan.init is None
            else ("given" if scan.init_label is not None else "learned"),
            affine_functions(elaborator.source.syntax),
            module_computations(elaborator.source.syntax),
        )
    except StepResolutionError as error:
        elaborator._fail(
            _refusal_site(error, node),
            error.detail,
            code=GAP_CODE if _is_gap(error.kinds) else "qiec-program",
        )
    if isinstance(messages, GaussianMessages):
        _elaborate_gaussian_chain(elaborator, scan, scope, state, node, cell, cell_decl)
        return
    if scan.init is None or scope.lookup(scan.init) is None:
        elaborator._fail(
            node,
            f"the marginalized chain over {cell.name!r} starts from "
            f"{scan.init!r}, which the program does not bind before the scan",
            code="qiec-program",
        )
    chained, extent, per_position = _chain_sequence(elaborator, scan, scope, node)
    # The states are those the first state's distribution weighs, so its
    # probabilities fix the number of states the row weighs.
    first = scope.lookup(scan.init)
    assert first is not None
    first_shape = tensor_shape(first.type)
    if first_shape is None or len(first_shape[1]) != 1:
        elaborator._fail(
            node,
            f"the marginalized chain over {cell.name!r} starts from "
            f"{scan.init!r}, which is not a vector of state probabilities",
            code="qiec-program",
        )
    weighed_states = first_shape[1][0]
    fed = _fed_binders(cell_decl, (per_position, fin_type(_size_of(weighed_states))))
    # The cell reads the scanning program's bindings at their types.
    own = {cell.entry, cell.previous, cell.latent}
    for step in cell_decl.draws:
        own |= _bound_names(step)
    reads: set[str] = set()
    for step in cell_decl.draws:
        reads |= _step_value_names(step)
    _record_scan_bindings(scan, state, node)
    pins = {
        name: local.type
        for name in sorted(reads - own)
        if (bound := scan.bound(name)) is not None
        and (local := scope.lookup(bound)) is not None
    }
    row_name = chain_row_program(state.declaration.name, node.name)
    elaborator._markov_rows[row_name] = (cell.latent, cell.entry)
    try:
        state.helpers.extend(
            _elaborate_nested_program(
                elaborator, cell_decl.with_(name=row_name), pins, fed
            )
        )
    finally:
        del elaborator._markov_rows[row_name]
    signature = elaborator.computation_signatures[row_name]
    row_entry = next(item for item in elaborator.entries if item.name == row_name)
    weighed = tensor_shape(signature.result)
    if (
        len(signature.parameters) < 2
        or elaborator._element_count(signature.parameters[1]) is None
        or weighed is None
        or weighed[0] != LOG_WEIGHT
        or len(weighed[1]) != 1
    ):
        elaborator._fail(
            node,
            f"the cell {cell.name!r} of a marginalized chain does not take "
            "an entry and a state and weigh each next state",
            code="qiec-program",
        )
    tied: dict[str, IndexTerm] = {}
    _tie_extents(signature.parameters[0], per_position, tied)
    _tie_extents(signature.result, tensor_type(LOG_WEIGHT, first_shape[1]), tied)
    counted = elaborator._element_count(signature.parameters[1])
    assert counted is not None
    _tie_extents(fin_type(counted), fin_type(_size_of(weighed_states)), tied)
    # The cell reads the sequence's entries: its static binders are the
    # sequence's sizes, and any other difference is refused here.
    entry_type = substitute_type(
        signature.parameters[0], StaticSubstitution(indices=tuple(tied.items()))
    )
    _relate_chain_shapes(
        elaborator,
        node,
        cell,
        (
            (
                "the type of an entry of the sequence",
                per_position,
                f"the type of {cell.entry!r}",
                entry_type,
            ),
        ),
        "qiec-chain-entry",
    )
    passed, positional, row_statics, substitution = _scan_step_inputs(
        elaborator,
        row_name,
        row_entry,
        signature,
        extent,
        scan,
        scope,
        state,
        node,
        tied,
        chain_entry=cell.entry,
    )
    table_type = substitute_type(signature.result, substitution)
    table_shape = tensor_shape(table_type)
    assert table_shape is not None
    # The number of states, a literal or an extent of the scanning program.
    states = table_shape[1][0]
    # Unification binds static sizes, but cannot make unequal literals agree.
    initial_count = _size_of(weighed_states)
    previous_count = substitute_index(counted, substitution)
    next_count = _size_of(states)
    entries = f"the number of entries of {scan.init!r}"
    _relate_chain_shapes(
        elaborator,
        node,
        cell,
        tuple(
            (entries, initial_count, f"the number of states of {name!r}", count)
            for name, count in (
                (cell.previous, previous_count),
                (cell.latent, next_count),
            )
        ),
    )
    name = chain_helper(state.declaration.name, node.name)
    if name in elaborator.computation_signatures:
        elaborator._fail(
            node,
            f"chain helper {name!r} is declared twice",
            code="qiec-program",
        )
    filter_type = tensor_type(REAL, (states,))
    weights_type = tensor_type(LOG_WEIGHT, (states, states))
    mentioned = _index_variables_in(
        (chained.type, filter_type, *row_statics, *(item.type for item in passed))
    )
    telescope = tuple(
        binder for name_, binder in state.extents.items() if name_ in mentioned
    )
    statics: tuple[StaticArgument, ...] = tuple(
        IndexVariable(name=binder.name, sort=binder.sort) for binder in telescope
    )
    visited = _helper_local(_CHAIN, "t", INT)
    sequence = _helper_local(_CHAIN, "xs", chained.type)
    carried = _helper_local(_CHAIN, "log_filter", filter_type)
    passed_locals = tuple(_helper_input(_CHAIN, item) for item in passed)
    identity = ComputationId.owned(
        elaborator.source.module_name, name, "computation", name
    )
    helper = ComputationSignature(
        id=identity,
        name=name,
        telescope=telescope,
        parameters=(
            INT,
            chained.type,
            filter_type,
            *(item.type for item in passed_locals),
        ),
        result=REAL,
        effects=signature.effects,
    )
    try:
        elaborator.registry.register_computation(helper)
    except (KernelError, TypeError, ValueError, dx.ValidationError) as error:
        elaborator._fail_kernel(node, error, fallback="qiec-program")
    elaborator.computation_signatures[name] = helper
    path = ("programs", state.declaration.name, "chains", node.name)
    counter = _helper_local(_CHAIN, "k", INT)
    length: Value = Reduction(
        operator="sum",
        value=Comprehension(
            binder=counter,
            extent=extent,
            body=LiteralValue(value=1, type=INT),
            result_type=tensor_type(INT, (extent,)),
        ),
        result_type=INT,
    )
    position = _helper_local(_CHAIN, "p", INT)
    position_value: Value = (
        elaborator._primitive(
            "sub_int",
            (
                elaborator._primitive(
                    "sub_int",
                    (length, LiteralValue(value=1, type=INT)),
                    node,
                    (*path, "last"),
                ),
                Var(local=visited),
            ),
            node,
            (*path, "position"),
        )
        if scan.reverse
        else Var(local=visited)
    )
    entry = _helper_local(_CHAIN, "x", entry_type)
    rows = _helper_local(_CHAIN, "rows", weights_type)
    table = _helper_local(_CHAIN, "table", filter_type)
    evidence = _helper_local(_CHAIN, "evidence", REAL)
    following = _helper_local(_CHAIN, "next", filter_type)
    rest = _helper_local(_CHAIN, "rest", REAL)
    source = _helper_local(_CHAIN, "i", INT)
    column = _helper_local(_CHAIN, "j", INT)
    # The weight of moving from state i to state j and scoring j's
    # observations, after the filtered weight of i, for every i.
    moves = Comprehension(
        binder=source,
        extent=states,
        body=elaborator._primitive(
            "add_real",
            (
                Gather(
                    value=Var(local=carried),
                    index=Var(local=source),
                    result_type=REAL,
                ),
                elaborator._primitive(
                    "weight_value",
                    (
                        Gather(
                            value=Gather(
                                value=Var(local=rows),
                                index=Var(local=source),
                                result_type=table_type,
                            ),
                            index=Var(local=column),
                            result_type=LOG_WEIGHT,
                        ),
                    ),
                    node,
                    (*path, "rows", "weight"),
                ),
            ),
            node,
            (*path, "rows", "move"),
        ),
        result_type=filter_type,
    )
    recur = Call(
        callee=identity,
        name=name,
        static_arguments=statics,
        arguments=(
            elaborator._primitive(
                "add_int",
                (Var(local=visited), LiteralValue(value=1, type=INT)),
                node,
                (*path, "successor"),
            ),
            Var(local=sequence),
            Var(local=following),
            *(Var(local=item) for item in passed_locals),
        ),
        result_type=REAL,
        effects=signature.effects,
        origin=_origin_at(elaborator, path, "call", node),
    )
    continuation: Computation = Bind(
        binder=table,
        first=Return(
            value=Comprehension(
                binder=column,
                extent=states,
                body=Reduction(operator="logsumexp", value=moves, result_type=REAL),
                result_type=filter_type,
            )
        ),
        then=Bind(
            binder=evidence,
            first=Return(
                value=Reduction(
                    operator="logsumexp", value=Var(local=table), result_type=REAL
                )
            ),
            # A position no state can produce makes the record impossible:
            # its evidence is minus infinity and so is the total, whatever
            # follows, and normalizing by it would make the filter NaN.
            then=If(
                condition=elaborator._primitive(
                    "finite", (Var(local=evidence),), node, (*path, "possible")
                ),
                then=Bind(
                    binder=following,
                    first=Return(
                        value=Comprehension(
                            binder=column,
                            extent=states,
                            body=elaborator._primitive(
                                "sub_real",
                                (
                                    Gather(
                                        value=Var(local=table),
                                        index=Var(local=column),
                                        result_type=REAL,
                                    ),
                                    Var(local=evidence),
                                ),
                                node,
                                (*path, "normalize"),
                            ),
                            result_type=filter_type,
                        )
                    ),
                    then=Bind(
                        binder=rest,
                        first=recur,
                        then=Return(
                            value=elaborator._primitive(
                                "add_real",
                                (Var(local=evidence), Var(local=rest)),
                                node,
                                (*path, "accumulate"),
                            )
                        ),
                    ),
                ),
                otherwise=Return(value=Var(local=evidence)),
            ),
        ),
    )
    passed_arguments = tuple(
        Gather(
            value=Var(local=item),
            index=Var(local=position),
            result_type=substitute_type(parameter.type, substitution),
        )
        if per_step
        else Var(local=item)
        for item, per_step, parameter in zip(
            passed_locals, positional, row_entry.parameters[2:], strict=True
        )
    )
    # The row at every previous state, one run of the cell per state.
    continuation = Bind(
        binder=rows,
        first=Traverse(
            binder=source,
            extent=states,
            body=Call(
                callee=signature.id,
                name=signature.name,
                static_arguments=row_statics,
                arguments=(
                    Var(local=entry),
                    FromOrdinal(
                        value=Var(local=source),
                        result_type=substitute_type(
                            signature.parameters[1], substitution
                        ),
                    ),
                    *passed_arguments,
                ),
                result_type=table_type,
                effects=signature.effects,
                origin=_origin_at(elaborator, (*path, "rows"), "call", node),
            ),
            result_type=weights_type,
        ),
        then=continuation,
    )
    body: Computation = If(
        condition=elaborator._primitive(
            "eq_int", (Var(local=visited), length), node, (*path, "finished")
        ),
        then=Return(value=LiteralValue(value=0.0, type=REAL)),
        otherwise=Bind(
            binder=position,
            first=Return(value=position_value),
            then=Bind(
                binder=entry,
                first=Return(
                    value=Gather(
                        value=Var(local=sequence),
                        index=Var(local=position),
                        result_type=entry_type,
                    )
                ),
                then=continuation,
            ),
        ),
    )
    state.helpers.append(
        elaborator._checked_computation(
            helper, (visited, sequence, carried, *passed_locals), body, node, path
        )
    )
    # The log filtering distribution before the first position is the
    # log of the first state's distribution, minus infinity where it
    # puts no mass.
    start = elaborator._step_distribution(
        SampleStep(
            vars=(f"{node.name}$start",),
            morphism="Categorical",
            args=(DrawArgNamed(parameter="probs", value=DrawArgName(text=scan.init)),),
            line=node.line,
            col=node.col,
        ),
        scope,
        state,
        f"{node.name}$start",
    )
    initial = Comprehension(
        binder=column,
        extent=states,
        body=elaborator._primitive(
            "weight_value",
            (
                LogDensity(
                    sampleable=start,
                    value=FromOrdinal(
                        value=Var(local=column),
                        result_type=elaborator._sampled_type(start),
                    ),
                    origin=_origin_at(
                        elaborator, (*path, "start"), "log-density", node
                    ),
                ),
            ),
            node,
            (*path, "start"),
        ),
        result_type=filter_type,
    )
    marginal = Call(
        callee=identity,
        name=name,
        static_arguments=statics,
        arguments=(
            LiteralValue(value=0, type=INT),
            Var(local=chained),
            initial,
            *(Var(local=item) for item in passed),
        ),
        result_type=REAL,
        effects=signature.effects,
        origin=_origin_at(elaborator, path, "call", node),
    )
    binder = elaborator._bind_step(scope, node.name, REAL, marginal, node)
    weight = elaborator._primitive(
        "as_weight", (Var(local=binder),), node, (*path, "weight")
    )
    assert state.score is not None
    elaborator._add_score(state.score, weight, scope, state, node)


def _elaborate_gaussian_chain(
    elaborator: _Elaborator,
    scan: ScanCall,
    scope: _Scope,
    state: _ProgramState,
    node: LetStep,
    cell: MarkovCell,
    cell_decl: ProgramDecl,
) -> None:
    """Elaborate a chain with Gaussian messages to its log marginal likelihood.

    The cell's transition is Gaussian with a location affine in the
    previous state, and each observation of its block is Gaussian with a
    location affine in the next state
    ([`gaussian_chain`][quivers.dsl.markov_chains.gaussian_chain] checks
    both from the syntax). The cell elaborates to a row: the program that,
    at an entry and a state ``s``, returns the transition's location and
    spread with ``s`` as the previous state, and each observation's
    location, spread and weight with ``s`` as the next state. An affine map
    is determined by its values at zero and at the unit vectors, so at
    each position the recursion calls the row at ``0`` and at ``e_d`` for
    every coordinate ``d`` and reads ``F``, ``c``, ``Q``, ``H``, ``d`` and
    ``R`` off the results. The dimension ``D`` is an index term, a literal
    or an extent the cell's inputs fix, so one elaboration serves every
    dimension. It
    carries the filtering mean and covariance from the state before the
    first position (the ``init=`` binding, or zero, with covariance zero)
    through the ``kalman_predict`` and ``kalman_update`` kernels, and the
    sum of the log evidences is the log marginal likelihood, bound to the
    step's name and scored.

    Parameters
    ----------
    elaborator : _Elaborator
        The module's elaborator.
    scan : ScanCall
        The marginalized scan.
    scope : _Scope
        The scanning program's scope at the scan.
    state : _ProgramState
        The scanning program's accumulating state.
    node : LetStep
        The scan's step.
    cell : MarkovCell
        The chain's cell.
    cell_decl : ProgramDecl
        The cell's declaration.

    Raises
    ------
    QiecDiagnosticError
        If the cell is not linear-Gaussian, the state is not a real space,
        the sequence is not bound, an observation is also bound by the
        scanning program, no input fixes the state's dimension, or the row
        does not have the expected types.
    """
    try:
        chain = gaussian_chain(
            cell,
            elaborator.distribution_families,
            affine_functions(elaborator.source.syntax),
            module_computations(elaborator.source.syntax),
        )
    except StepResolutionError as error:
        elaborator._fail(
            _refusal_site(error, node),
            error.detail,
            code=GAP_CODE if _is_gap(error.kinds) else "qiec-program",
        )
    not_real = (
        f"the marginalized chain over {cell.name!r} carries Gaussian messages "
        "over an object whose elements are not real vectors"
    )
    # An object given as a type, and one the cell's own static binder sizes,
    # is checked by the type of the row's state.
    info = _object_expr_info(cell.state_object, elaborator._program_objects)
    if (
        info is not None
        and info.real_width is None
        and (info.finite or info.declared_type is None)
    ):
        elaborator._fail(node, not_real, code="qiec-program")
    # The row's state and quantities are named apart from every name the
    # cell binds or reads.
    state_name = _helper_name(_CHAIN, "state")
    # The row evaluates every quantity the filter needs at one state,
    # read as the previous state by the transition and as the next state
    # by the observations; the checks ensure each quantity reads one.
    steps = gaussian_row(cell, chain)
    for step in (*cell.prefix, *cell.block.scope):
        if (
            isinstance(step, CallStep)
            and step.call.callee != "traverse"
            and step.call.callee not in elaborator.computation_signatures
        ):
            elaborator._fail(
                step.call,
                f"the cell {cell.name!r} of a marginalized chain calls "
                f"{step.call.callee!r}, which is not a computation",
                code="qiec-program",
            )
    line, col = cell.block.line, cell.block.col
    draws: tuple[ProgramStep, ...] = (
        *(
            LetStep(
                name=alias,
                value=LetExprVar(name=state_name, line=line, col=col),
                line=line,
                col=col,
            )
            for alias in (cell.previous, cell.latent)
        ),
        *steps.prefix,
        *steps.scope,
    )
    row_name = chain_row_program(state.declaration.name, node.name)
    # The row returns one value per quantity: the transition's location is
    # a state, and every other quantity is a table of reals, a value of
    # `Real 1` over its plates.
    reals = ContinuousConstructor(constructor="Real", args=("1",), line=line, col=col)
    # The row keeps the cell's static binders, which the tables the
    # scanning program passes fix, as they fix a finite chain's.
    row_decl = ProgramDecl(
        name=row_name,
        params=(cell.entry, state_name),
        type_params=cell_decl.type_params,
        binders=cell_decl.binders,
        domain=ObjectProduct(components=(cell.entry_object, cell.state_object)),
        codomain=ObjectProduct(
            components=(cell.state_object, *(reals for _ in steps.quantities[1:]))
        ),
        draws=draws,
        return_vars=steps.quantities,
        line=cell_decl.line,
        col=cell_decl.col,
    )
    own = {cell.entry, state_name}
    reads: set[str] = set()
    for step in row_decl.draws:
        own |= _bound_names(step)
        reads |= _step_value_names(step)
    _record_scan_bindings(scan, state, node)
    pins = {
        name: local.type
        for name in sorted(reads - own)
        if (bound := scan.bound(name)) is not None
        and (local := scope.lookup(bound)) is not None
    }
    chained, extent, per_position = _chain_sequence(elaborator, scan, scope, node)
    state.helpers.extend(
        _elaborate_nested_program(
            elaborator, row_decl, pins, _fed_binders(row_decl, (per_position,))
        )
    )
    signature = elaborator.computation_signatures[row_name]
    row_entry = next(item for item in elaborator.entries if item.name == row_name)
    components = (
        product_components(signature.result)
        if len(steps.quantities) > 1
        else (signature.result,)
    )
    if len(signature.parameters) > 1 and not _is_real_vector(signature.parameters[1]):
        elaborator._fail(node, not_real, code="qiec-program")
    if (
        len(signature.parameters) < 2
        or components is None
        or len(components) != len(steps.quantities)
    ):
        elaborator._fail(
            node,
            f"the cell {cell.name!r} of a marginalized chain does not take an "
            "entry and a state and give the Gaussian quantities of a position",
            code="qiec-program",
        )
    # The state before the first position fixes the state's dimension, as
    # an entry and the tables the scan passes fix the cell's other binders.
    start = None if scan.init is None else scope.lookup(scan.init)
    tied: dict[str, IndexTerm] = {}
    _tie_extents(signature.parameters[0], per_position, tied)
    if start is not None:
        _tie_extents(signature.parameters[1], start.type, tied)
    passed, positional, row_statics, substitution = _scan_step_inputs(
        elaborator,
        row_name,
        row_entry,
        signature,
        extent,
        scan,
        scope,
        state,
        node,
        tied,
        chain_entry=cell.entry,
    )
    # The row's types are the cell's; the scanning program reads them with
    # the cell's static binders fixed by what it passes.
    entry_type = substitute_type(signature.parameters[0], substitution)
    state_type = substitute_type(signature.parameters[1], substitution)
    row_type = substitute_type(signature.result, substitution)
    component_types = {
        name: substitute_type(component, substitution)
        for name, component in zip(steps.quantities, components, strict=True)
    }
    _relate_chain_shapes(
        elaborator,
        node,
        cell,
        (
            (
                "the type of an entry of the sequence",
                per_position,
                f"the type of {cell.entry!r}",
                entry_type,
            ),
        ),
        "qiec-chain-entry",
    )
    located = [
        ("transition", f"the state {cell.latent!r}", state_type),
        *(
            (
                f"observation_{index}",
                f"{observation.response!r}",
                entry_type
                if observation.response == cell.entry
                else component_types[
                    _helper_name(_CHAIN, f"observation_{index}_location")
                ],
            )
            for index, observation in enumerate(chain.observations)
        ),
    ]
    for role, drawn, drawn_type in located:
        location = component_types[_helper_name(_CHAIN, f"{role}_location")]
        spread_shape = tensor_shape(
            component_types[_helper_name(_CHAIN, f"{role}_spread")]
        )
        _relate_chain_shapes(
            elaborator,
            node,
            cell,
            (
                (
                    f"the number of coordinates of the location of {drawn}",
                    _vector_axis(location),
                    f"the number of coordinates of {drawn}",
                    _vector_axis(drawn_type),
                ),
                *(
                    (
                        f"the number of coordinates of the spread of {drawn}",
                        axis,
                        f"the number of coordinates of {drawn}",
                        _vector_axis(drawn_type),
                    )
                    for axis in (() if spread_shape is None else spread_shape[1])
                ),
            ),
        )
    width_axis = _vector_axis(state_type)
    vector_type = tensor_type(REAL, (width_axis,))
    matrix_type = tensor_type(REAL, (width_axis, width_axis))
    # Each observation other than of the entry is one value per position,
    # which the scanning program takes as a sequence.
    observed: list[Local | None] = []
    for index, observation in enumerate(chain.observations):
        if observation.response == cell.entry:
            observed.append(None)
            continue
        if scope.lookup(observation.response) is not None:
            elaborator._fail(
                node,
                f"the cell {cell.name!r} observes {observation.response!r} at "
                f"every position, so the scanning program cannot also bind "
                f"{observation.response!r}",
                code="qiec-program",
            )
        value_type = component_types[
            _helper_name(_CHAIN, f"observation_{index}_location")
        ]
        value_shape = tensor_shape(value_type)
        sequence_type: TypeExpr = (
            tensor_type(value_type, (extent,))
            if value_shape is None
            else tensor_type(value_shape[0], (extent, *value_shape[1]))
        )
        observed.append(
            elaborator._declare_parameter(
                observation.response, sequence_type, "observation", scope, state, node
            )
        )
    initial_mean: Value
    if scan.init is None:
        initial_mean = _zeros((width_axis,))
    else:
        if start is None:
            start = elaborator._declare_parameter(
                scan.init, state_type, "data", scope, state, node
            )
        _relate_chain_shapes(
            elaborator,
            node,
            cell,
            (
                (
                    f"the type of {scan.init!r}",
                    start.type,
                    f"the type of the state {cell.previous!r}",
                    state_type,
                ),
            ),
        )
        initial_mean = _as_vector(Var(local=start), start.type)
    name = chain_helper(state.declaration.name, node.name)
    if name in elaborator.computation_signatures:
        elaborator._fail(
            node, f"chain helper {name!r} is declared twice", code="qiec-program"
        )
    observed_locals = tuple(item for item in observed if item is not None)
    mentioned = _index_variables_in(
        (
            chained.type,
            vector_type,
            *row_statics,
            *(item.type for item in (*passed, *observed_locals)),
        )
    )
    telescope = tuple(
        binder for name_, binder in state.extents.items() if name_ in mentioned
    )
    statics: tuple[StaticArgument, ...] = tuple(
        IndexVariable(name=binder.name, sort=binder.sort) for binder in telescope
    )
    visited = _helper_local(_CHAIN, "t", INT)
    sequence = _helper_local(_CHAIN, "xs", chained.type)
    mean = _helper_local(_CHAIN, "mean", vector_type)
    covariance = _helper_local(_CHAIN, "covariance", matrix_type)
    observed_params = tuple(_helper_input(_CHAIN, item) for item in observed_locals)
    passed_locals = tuple(_helper_input(_CHAIN, item) for item in passed)
    identity = ComputationId.owned(
        elaborator.source.module_name, name, "computation", name
    )
    helper = ComputationSignature(
        id=identity,
        name=name,
        telescope=telescope,
        parameters=(
            INT,
            chained.type,
            vector_type,
            matrix_type,
            *(item.type for item in observed_params),
            *(item.type for item in passed_locals),
        ),
        result=REAL,
        effects=signature.effects,
    )
    try:
        elaborator.registry.register_computation(helper)
    except (KernelError, TypeError, ValueError, dx.ValidationError) as error:
        elaborator._fail_kernel(node, error, fallback="qiec-program")
    elaborator.computation_signatures[name] = helper
    path = ("programs", state.declaration.name, "chains", node.name)

    def primitive(operator: str, operands: tuple[Value, ...], *where: str) -> Value:
        return elaborator._primitive(operator, operands, node, (*path, *where))

    counter = _helper_local(_CHAIN, "k", INT)
    length: Value = Reduction(
        operator="sum",
        value=Comprehension(
            binder=counter,
            extent=extent,
            body=LiteralValue(value=1, type=INT),
            result_type=tensor_type(INT, (extent,)),
        ),
        result_type=INT,
    )
    position = _helper_local(_CHAIN, "p", INT)
    position_value: Value = (
        primitive(
            "sub_int",
            (
                primitive("sub_int", (length, LiteralValue(value=1, type=INT)), "last"),
                Var(local=visited),
            ),
            "position",
        )
        if scan.reverse
        else Var(local=visited)
    )
    entry = _helper_local(_CHAIN, "x", entry_type)
    passed_arguments = tuple(
        Gather(
            value=Var(local=item),
            index=Var(local=position),
            result_type=substitute_type(parameter.type, substitution),
        )
        if per_step
        else Var(local=item)
        for item, per_step, parameter in zip(
            passed_locals, positional, row_entry.parameters[2:], strict=True
        )
    )
    # The row at the zero state, and at the unit vector along every
    # coordinate, one run of the cell per coordinate.
    origin_row = _helper_local(_CHAIN, "origin", row_type)
    unit_rows = _helper_local(_CHAIN, "units", tensor_type(row_type, (width_axis,)))
    coordinate = _helper_local(_CHAIN, "d", INT)
    along = _helper_local(_CHAIN, "e", INT)
    scalar_state = tensor_shape(state_type) is None
    unit: Value = (
        LiteralValue(value=1.0, type=REAL)
        if scalar_state
        else Comprehension(
            binder=along,
            extent=width_axis,
            body=ConditionalValue(
                condition=primitive(
                    "eq_int", (Var(local=along), Var(local=coordinate)), "unit"
                ),
                then=LiteralValue(value=1.0, type=REAL),
                otherwise=LiteralValue(value=0.0, type=REAL),
                result_type=REAL,
            ),
            result_type=vector_type,
        )
    )

    def read(row: Value, role: str) -> tuple[Value, TypeExpr]:
        """One quantity of a row, with its type."""
        quantity = _helper_name(_CHAIN, role)
        type_ = component_types[quantity]
        if len(steps.quantities) == 1:
            return row, type_
        return (
            Projection(
                value=row, position=steps.quantities.index(quantity), result_type=type_
            ),
            type_,
        )

    def coefficients(role: str) -> tuple[Value, Value, IndexTerm]:
        """The matrix and offset of an affine quantity, and its rows."""
        origin, type_ = read(Var(local=origin_row), role)
        offset = _as_vector(origin, type_)
        rows_axis = _vector_axis(type_)
        entry_row = _helper_local(_CHAIN, f"{role}_row", INT)
        column = _helper_local(_CHAIN, f"{role}_column", INT)
        moved = read(
            Gather(
                value=Var(local=unit_rows),
                index=Var(local=column),
                result_type=row_type,
            ),
            role,
        )[0]
        matrix = Comprehension(
            binder=entry_row,
            extent=rows_axis,
            body=Comprehension(
                binder=column,
                extent=width_axis,
                body=primitive(
                    "sub_real",
                    (
                        Gather(
                            value=_as_vector(moved, type_),
                            index=Var(local=entry_row),
                            result_type=REAL,
                        ),
                        Gather(
                            value=offset, index=Var(local=entry_row), result_type=REAL
                        ),
                    ),
                    role,
                    "column",
                ),
                result_type=vector_type,
            ),
            result_type=tensor_type(REAL, (rows_axis, width_axis)),
        )
        return matrix, offset, rows_axis

    def spread(role: str, form: str, axis: IndexTerm) -> Value:
        value, type_ = read(Var(local=origin_row), role)
        return _kernel_value(
            "gaussian_covariance", ((value, type_),), {"form": form, "width": axis}
        )[0]

    transition, offset, _ = coefficients("transition_location")
    predict_value, predicted_type = _kernel_value(
        "kalman_predict",
        (
            (Var(local=mean), vector_type),
            (Var(local=covariance), matrix_type),
            (transition, matrix_type),
            (offset, vector_type),
            (
                spread("transition_spread", chain.transition.form, width_axis),
                matrix_type,
            ),
        ),
        {},
    )
    predicted = _helper_local(_CHAIN, "predicted", predicted_type)
    current_mean: Value = FieldProjection(
        record=Var(local=predicted), label="mean", result_type=vector_type
    )
    current_covariance: Value = FieldProjection(
        record=Var(local=predicted), label="covariance", result_type=matrix_type
    )
    updates: list[tuple[Local, Value]] = []
    evidences: list[Value] = []
    sequences = iter(observed_params)
    for index, observation in enumerate(chain.observations):
        loading, observation_offset, observed_axis = coefficients(
            f"observation_{index}_location"
        )
        location_type = component_types[
            _helper_name(_CHAIN, f"observation_{index}_location")
        ]
        if observation.response == cell.entry:
            raw: Value = Var(local=entry)
            raw_type = entry_type
        else:
            sequence_local = next(sequences)
            raw = Gather(
                value=Var(local=sequence_local),
                index=Var(local=position),
                result_type=location_type,
            )
            raw_type = location_type
        observed_axis_type = tensor_type(REAL, (observed_axis,))
        operands: list[tuple[Value, TypeExpr]] = [
            (current_mean, vector_type),
            (current_covariance, matrix_type),
            (_as_vector(raw, raw_type), observed_axis_type),
            (loading, tensor_type(REAL, (observed_axis, width_axis))),
            (observation_offset, observed_axis_type),
            (
                spread(
                    f"observation_{index}_spread",
                    observation.term.form,
                    observed_axis,
                ),
                tensor_type(REAL, (observed_axis, observed_axis)),
            ),
        ]
        if observation.weight is not None:
            operands.append(read(Var(local=origin_row), f"observation_{index}_weight"))
        value, result_type = _kernel_value("kalman_update", tuple(operands), {})
        updated = _helper_local(_CHAIN, f"updated_{index}", result_type)
        updates.append((updated, value))
        current_mean = FieldProjection(
            record=Var(local=updated), label="mean", result_type=vector_type
        )
        current_covariance = FieldProjection(
            record=Var(local=updated), label="covariance", result_type=matrix_type
        )
        evidences.append(
            FieldProjection(
                record=Var(local=updated), label="log_evidence", result_type=REAL
            )
        )
    rest = _helper_local(_CHAIN, "rest", REAL)
    total: Value = Var(local=rest)
    for index, evidence in reversed(tuple(enumerate(evidences))):
        total = primitive("add_real", (evidence, total), "accumulate", str(index))
    recur = Call(
        callee=identity,
        name=name,
        static_arguments=statics,
        arguments=(
            primitive(
                "add_int",
                (Var(local=visited), LiteralValue(value=1, type=INT)),
                "successor",
            ),
            Var(local=sequence),
            current_mean,
            current_covariance,
            *(Var(local=item) for item in observed_params),
            *(Var(local=item) for item in passed_locals),
        ),
        result_type=REAL,
        effects=signature.effects,
        origin=_origin_at(elaborator, path, "call", node),
    )
    continuation: Computation = Bind(binder=rest, first=recur, then=Return(value=total))
    for updated, value in reversed(updates):
        continuation = Bind(
            binder=updated, first=Return(value=value), then=continuation
        )
    continuation = Bind(
        binder=predicted, first=Return(value=predict_value), then=continuation
    )

    def row_at(point: Value, role: str) -> Call:
        """The cell's quantities at one state."""
        return Call(
            callee=signature.id,
            name=signature.name,
            static_arguments=row_statics,
            arguments=(Var(local=entry), point, *passed_arguments),
            result_type=row_type,
            effects=signature.effects,
            origin=_origin_at(elaborator, (*path, "rows", role), "call", node),
        )

    zero: Value = _zeros(() if scalar_state else (width_axis,))
    continuation = Bind(
        binder=origin_row,
        first=row_at(zero, "origin"),
        then=Bind(
            binder=unit_rows,
            first=Traverse(
                binder=coordinate,
                extent=width_axis,
                body=row_at(unit, "units"),
                result_type=unit_rows.type,
            ),
            then=continuation,
        ),
    )
    body: Computation = If(
        condition=primitive("eq_int", (Var(local=visited), length), "finished"),
        then=Return(value=LiteralValue(value=0.0, type=REAL)),
        otherwise=Bind(
            binder=position,
            first=Return(value=position_value),
            then=Bind(
                binder=entry,
                first=Return(
                    value=Gather(
                        value=Var(local=sequence),
                        index=Var(local=position),
                        result_type=entry_type,
                    )
                ),
                then=continuation,
            ),
        ),
    )
    state.helpers.append(
        elaborator._checked_computation(
            helper,
            (visited, sequence, mean, covariance, *observed_params, *passed_locals),
            body,
            node,
            path,
        )
    )
    marginal = Call(
        callee=identity,
        name=name,
        static_arguments=statics,
        arguments=(
            LiteralValue(value=0, type=INT),
            Var(local=chained),
            initial_mean,
            _zeros((width_axis, width_axis)),
            *(Var(local=item) for item in observed_locals),
            *(Var(local=item) for item in passed),
        ),
        result_type=REAL,
        effects=signature.effects,
        origin=_origin_at(elaborator, path, "call", node),
    )
    binder = elaborator._bind_step(scope, node.name, REAL, marginal, node)
    weight = elaborator._primitive(
        "as_weight", (Var(local=binder),), node, (*path, "weight")
    )
    assert state.score is not None
    elaborator._add_score(state.score, weight, scope, state, node)


def _zeros(axes: tuple[IndexTerm, ...]) -> Value:
    """The tensor of zeros over some axes, a number over none.

    Parameters
    ----------
    axes : tuple[IndexTerm, ...]
        The axes, literal or symbolic.

    Returns
    -------
    Value
        The zero.
    """
    if not axes:
        return LiteralValue(value=0.0, type=REAL)
    return Comprehension(
        binder=_helper_local(_CHAIN, f"zero_{len(axes)}", INT),
        extent=axes[0],
        body=_zeros(axes[1:]),
        result_type=tensor_type(REAL, axes),
    )


def _as_vector(value: Value, type_: TypeExpr) -> Value:
    """A number as a vector of one entry, and a vector as itself.

    Parameters
    ----------
    value : Value
        The value.
    type_ : TypeExpr
        Its type.

    Returns
    -------
    Value
        A value of a vector type.
    """
    if tensor_shape(type_) is not None:
        return value
    return TensorValue(
        items=(value,),
        result_type=tensor_type(REAL, (IndexLiteral(value=1, sort=NAT),)),
    )


def _is_real_vector(type_: TypeExpr) -> bool:
    """Whether a type is ``Real`` or a real vector.

    Parameters
    ----------
    type_ : TypeExpr
        A state's type.

    Returns
    -------
    bool
        ``True`` for a number or a tensor of reals of one axis.
    """
    shape = tensor_shape(type_)
    return type_ == REAL or (
        shape is not None and shape[0] == REAL and len(shape[1]) == 1
    )


def _vector_axis(type_: TypeExpr) -> IndexTerm:
    """The axis of a vector type, one entry for a number.

    Parameters
    ----------
    type_ : TypeExpr
        A number or a vector type.

    Returns
    -------
    IndexTerm
        Its axis.
    """
    shape = tensor_shape(type_)
    if shape is None:
        return IndexLiteral(value=1, sort=NAT)
    return shape[1][-1]


def _kernel_value(
    kernel: str,
    operands: tuple[tuple[Value, TypeExpr], ...],
    options: Mapping[str, KernelOptionValue],
) -> tuple[Value, TypeExpr]:
    """An application of a tensor kernel and the type its rule assigns.

    Parameters
    ----------
    kernel : str
        The kernel's name.
    operands : tuple[tuple[Value, TypeExpr], ...]
        Each operand and its type.
    options : Mapping[str, KernelOptionValue]
        The options given.

    Returns
    -------
    tuple[Value, TypeExpr]
        The term and its type.
    """
    normalized = normalize_options(kernel_spec(kernel), dict(options))
    result_type = kernel_result_type(
        kernel, tuple(type_ for _, type_ in operands), normalized
    )
    return (
        TensorKernel(
            kernel=kernel,
            arguments=tuple(value for value, _ in operands),
            options=normalized,
            result_type=result_type,
        ),
        result_type,
    )


def _positions_value(
    elaborator: _Elaborator,
    names: tuple[str, ...],
    scope: _Scope,
    node: LetStep,
) -> Comprehension:
    """Pair sequences position by position: ``$positions(a, b, ...)``.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator, which reports a refusal.
    names : tuple[str, ...]
        The sequences, each bound to a tensor of reals whose leading
        axis is the positions and whose entries have a literal width
        (or are scalars).
    scope : _Scope
        The scope.
    node : LetStep
        The step.

    Returns
    -------
    Comprehension
        The sequence whose entry at each position lays the entries
        of the sequences there end to end, ``Real[Fin E, Fin w]``
        for the shared positions ``E`` and the summed width ``w``.

    Raises
    ------
    QiecDiagnosticError
        If a name is unbound, is not such a sequence, or the
        sequences do not share their positions.
    """
    extent: IndexTerm | None = None
    position = Local(name="__positions_t", type=INT)
    entries: list[Value] = []
    for name in names:
        local = scope.lookup(name)
        shape = None if local is None else tensor_shape(local.type)
        if (
            local is None
            or shape is None
            or shape[0] != REAL
            or not 1 <= len(shape[1]) <= 2
            or (len(shape[1]) == 2 and not isinstance(shape[1][1], IndexLiteral))
        ):
            elaborator._fail(
                node,
                f"the branches paired position by position must each be a "
                f"sequence of real states; {name!r} is not",
                code="qiec-program",
            )
        assert local is not None and shape is not None
        if extent is None:
            extent = shape[1][0]
        elif shape[1][0] != extent:
            elaborator._fail(
                node,
                phrase(
                    "the branches paired position by position run over ",
                    mention_static(extent),
                    " and ",
                    mention_static(shape[1][0]),
                    " positions; pair sequences over one input",
                ),
                code="qiec-program",
            )
        if len(shape[1]) == 1:
            entries.append(
                Gather(
                    value=Var(local=local), index=Var(local=position), result_type=REAL
                )
            )
            continue
        width = shape[1][1]
        assert isinstance(width, IndexLiteral)
        row = Gather(
            value=Var(local=local),
            index=Var(local=position),
            result_type=tensor_type(REAL, (width,)),
        )
        entries.extend(
            Gather(
                value=row, index=LiteralValue(value=index, type=INT), result_type=REAL
            )
            for index in range(int(width.value))
        )
    assert extent is not None
    entry_type = tensor_type(REAL, (IndexLiteral(value=len(entries), sort=NAT),))
    return Comprehension(
        binder=position,
        extent=extent,
        body=TensorValue(items=tuple(entries), result_type=entry_type),
        result_type=tensor_type(
            REAL, (extent, IndexLiteral(value=len(entries), sort=NAT))
        ),
    )


def _scan_initial_state(
    elaborator: _Elaborator,
    init: str,
    state_type: TypeExpr,
    scope: _Scope,
    state: _ProgramState,
    node: LetStep,
) -> Value:
    """The state a scan starts from, named by its ``init``.

    Parameters
    ----------
    elaborator : _Elaborator
        The module's elaborator.
    init : str
        The scanning program's name the apply step binds the scan's
        ``init=`` label to, resolved in the program's scope: a binding
        made before the scan, else a data input of the program; or the
        input a learned initial state is read from.
    state_type : TypeExpr
        The scan's state type.
    scope : _Scope
        The scanning program's scope at the scan.
    state : _ProgramState
        The scanning program's state.
    node : LetStep
        The scan's step.

    Returns
    -------
    Value
        The binding, a scalar binding wrapped as the one entry of a
        one-wide state, or the learned initial state's input.

    Raises
    ------
    QiecDiagnosticError
        If the binding's type is not the state's.
    """
    bound = scope.lookup(init)
    if bound is None:
        # A learned initial state is a weight input; any other name the
        # program does not bind before the scan is a data input of the
        # program, as every free name of a program is.
        declared = elaborator._declare_parameter(
            init,
            state_type,
            "weight" if is_learned_scan_init(init) else "data",
            scope,
            state,
            node,
        )
        return Var(local=declared)
    if bound.type == state_type:
        return Var(local=bound)
    shape = tensor_shape(state_type)
    if (
        shape is not None
        and shape[1] == (IndexLiteral(value=1, sort=NAT),)
        and bound.type == shape[0]
    ):
        counter = _helper_local(_SCAN, "init_k", INT)
        return Comprehension(
            binder=counter,
            extent=IndexLiteral(value=1, sort=NAT),
            body=Var(local=bound),
            result_type=state_type,
        )
    elaborator._fail(
        node,
        phrase(
            f"the scan starts from {init!r}, of type ",
            mention_static(bound.type),
            ", but its state has type ",
            mention_static(state_type),
        ),
        code="qiec-program",
    )


#: Shape builtins whose result keeps the extent of the last axis.
_KEPT_EXTENTS: frozenset[str] = frozenset({"layer_norm", "rms_norm"})


def _unify_free_shapes(
    expr: LetExprNode,
    free: frozenset[str],
    bound_type: Callable[[str], TypeExpr | None],
    bound_batch: Callable[[str], _Shape],
) -> tuple[dict[str, _Shape], frozenset[str], dict[str, str], _Shape]:
    """Infer the shapes of free names from the plated operands they meet.

    A free name combined elementwise, by an arithmetic operator or
    through elementwise calls, with a value ranging over plates takes
    those plates' extents: it holds one entry per row the value has. A
    value's event axes, and the axes of a value no plate shapes, do not
    fix a free name, which a scalar could fill by broadcasting. A free
    name whose value a reduction or a rowwise operation consumes needs
    at least one axis; if nothing in the expression fixes its shape, it
    is reported as ambiguous. Whole-tensor queries consume their operand
    axes, which must be defined independently of the surrounding result.

    Parameters
    ----------
    expr : LetExprNode
        The expression.
    free : frozenset[str]
        The names no step binds.
    bound_type : Callable[[str], TypeExpr | None]
        The type of a bound name, or ``None`` for a name the expression
        binds itself.
    bound_batch : Callable[[str], _Shape]
        The plate extents a bound name ranges over, outermost first.

    Returns
    -------
    tuple[dict[str, _Shape], frozenset[str], dict[str, str], _Shape]
        The plate extents fixed for each free name a plated operand
        meets, the unresolved names consumed by ordinary reductions and
        the required shape descriptions of whole-tensor queries, and the
        result's plate extents.
    """
    fixed: dict[str, _Shape] = {}
    reduced: set[str] = set()
    tensor_inputs: dict[str, str] = {}

    def tensor_query(node: LetExprCall) -> tuple[str, ...]:
        """Describe required operands of an atomic scalar tensor query."""
        spec = BUILTIN_REGISTRY.get(node.func)
        if spec is not None and spec.shape_rule == "masked-rooted-tree-to-log-weight":
            return (
                "a square score matrix shape",
                "an integer root type",
                "a square Boolean mask shape",
            )
        if spec is not None and spec.shape_rule == "square-score-matrix-to-real":
            return ("a square score matrix shape",)
        if (
            spec is not None
            and spec.shape_rule == "feature-matrix-and-membership-to-real"
        ):
            return ("a real feature matrix shape", "a Boolean membership vector shape")
        return ()

    def bare(node: LetExprNode) -> set[str]:
        """Free names reaching ``node``'s value through elementwise steps.

        Parameters
        ----------
        node : LetExprNode
            The operand.

        Returns
        -------
        set[str]
            The names whose shape is the operand's.
        """
        if isinstance(node, LetExprVar):
            return {node.name} if node.name in free else set()
        if isinstance(node, LetExprBinOp):
            if node.op in (">>", "<<", "@"):
                return set()
            return bare(node.left) | bare(node.right)
        if isinstance(node, LetExprUnaryOp):
            return bare(node.operand)
        if (
            isinstance(node, LetExprCall)
            and node.func not in _REDUCTIONS
            and node.func not in SHAPE_BUILTINS
            and not tensor_query(node)
            and node.func in PURE_BUILTINS
        ):
            return set().union(*(bare(argument) for argument in node.args))
        return set()

    def rank(node: LetExprNode) -> int | None:
        """The number of axes of a value, when the expression fixes it.

        Parameters
        ----------
        node : LetExprNode
            The value.

        Returns
        -------
        int | None
            Its rank, or ``None`` when it reads a free name of unknown
            shape or a form whose rank this walk does not follow.
        """
        if isinstance(node, LetExprLiteral | LetExprString):
            return 0
        if isinstance(node, LetExprVar):
            if node.name in free:
                known = fixed.get(node.name)
                return None if known is None else len(known)
            type_ = bound_type(node.name)
            if type_ is None:
                return None
            split = tensor_shape(type_)
            return 0 if split is None else len(split[1])
        if isinstance(node, LetExprUnaryOp):
            return rank(node.operand)
        if isinstance(node, LetExprBinOp) and node.op in (">>", "<<", "@"):
            return 2
        if isinstance(node, LetExprCall) and tensor_query(node):
            return 0
        if isinstance(node, LetExprBinOp | LetExprCall):
            children = (
                (node.left, node.right) if isinstance(node, LetExprBinOp) else node.args
            )
            ranks = [rank(child) for child in children]
            known = [item for item in ranks if item is not None]
            if len(known) < len(ranks):
                return None
            if isinstance(node, LetExprCall) and node.func == "matmul":
                # One axis of each operand is summed over.
                return max(0, sum(known) - 2)
            widest = max(known, default=0)
            if (
                isinstance(node, LetExprCall)
                and node.func in _REDUCTIONS
                and len(node.args) == 1
            ):
                return max(0, widest - 1)
            return widest
        return None

    def batch(node: LetExprNode) -> _Shape | None:
        """The plate extents a value ranges over.

        Parameters
        ----------
        node : LetExprNode
            The value.

        Returns
        -------
        _Shape | None
            Its plate extents, outermost first, or ``None`` when it
            reads a free name nothing has fixed.
        """
        if isinstance(node, LetExprVar):
            if node.name in free:
                return fixed.get(node.name)
            return bound_batch(node.name)
        if isinstance(node, LetExprUnaryOp):
            return batch(node.operand)
        if isinstance(node, LetExprBinOp):
            if node.op == "@":
                return None
            if node.op in (">>", "<<"):
                left = node.left if node.op == ">>" else node.right
                plates = batch(left)
                return None if plates is None else plates[:1]
            left, right = batch(node.left), batch(node.right)
            if left is None and right is not None:
                meet(node.left, right)
                return right
            if right is None and left is not None:
                meet(node.right, left)
                return left
            if left is None or right is None:
                return None
            return left if len(left) >= len(right) else right
        if isinstance(node, LetExprCall):
            shapes = [batch(argument) for argument in node.args]
            if required := tensor_query(node):
                if len(shapes) == len(required):
                    for operand, shape, description in zip(
                        node.args, shapes, required, strict=True
                    ):
                        if shape is None:
                            for name in bare(operand):
                                tensor_inputs.setdefault(name, description)
                return ()
            if node.func in _REDUCTIONS and len(node.args) == 1:
                if shapes[0] is None:
                    reduced.update(bare(node.args[0]))
                    return None
                # The last axis is a plate's when the argument has no
                # event axis after its plates.
                if shapes[0] and rank(node.args[0]) == len(shapes[0]):
                    return shapes[0][:-1]
                return shapes[0]
            if node.func in _ROWWISE and len(node.args) == 1:
                if shapes[0] is None:
                    reduced.update(bare(node.args[0]))
                return shapes[0]
            if node.func in KERNEL_BUILTINS:
                # A kernel acts on its operands' trailing axes, so a free
                # operand is a whole tensor, and the plates of the first
                # operand lead the result.
                for argument, shape in zip(node.args, shapes, strict=True):
                    if shape is None:
                        reduced.update(bare(argument))
                return shapes[0] if shapes else ()
            if node.func in SHAPE_BUILTINS:
                # The plates lead every operand and are kept; the last
                # axis is rebuilt, so no free operand takes a shape here.
                operands = node.args if node.func == "concat" else node.args[:1]
                kept = {leading(operand) for operand in operands}
                if len(kept) != 1:
                    return None
                plates = next(iter(kept))
                if plates is None or node.func in _KEPT_EXTENTS:
                    return shapes[0]
                if node.func != "matmul" or len(node.args) != 2:
                    return plates
                return contracted(node.args[0], plates, node.args[1])
            if node.func in PURE_BUILTINS:
                known = [item for item in shapes if item is not None]
                if len(known) < len(shapes):
                    return None
                return max(known, key=len, default=())
            return ()
        for child in let_expr_children(node):
            batch(child)
        return ()

    def leading(node: LetExprNode) -> _Shape | None:
        """The plate extents of a value's axes before its last.

        Parameters
        ----------
        node : LetExprNode
            The value.

        Returns
        -------
        _Shape | None
            Its plate extents without its last axis, which is a plate's
            when the value has no event axis after its plates, or
            ``None`` when it reads a free name nothing has fixed.
        """
        plates = batch(node)
        if plates and rank(node) == len(plates):
            return plates[:-1]
        return plates

    def contracted(
        left: LetExprNode, plates: _Shape, right: LetExprNode
    ) -> _Shape | None:
        """The plate extents of a matrix product.

        The product has the leading axes of its first operand followed by
        the second axis of its second operand.

        Parameters
        ----------
        left : LetExprNode
            The first operand.
        plates : _Shape
            The plate extents of its leading axes.
        right : LetExprNode
            The second operand.

        Returns
        -------
        _Shape | None
            The product's plate extents, or ``None`` when the second operand
            reads a free name nothing has fixed.
        """
        columns = batch(right)
        if columns is None:
            return None
        width = rank(left)
        if width == len(plates) + 1 and rank(right) == len(columns) == 2:
            return (*plates, columns[-1])
        return plates

    def meet(unknown: LetExprNode, known: _Shape) -> None:
        """Fix the free names of an operand to a plated partner's extents.

        Parameters
        ----------
        unknown : LetExprNode
            The operand of unknown shape.
        known : _Shape
            Its partner's plate extents.
        """
        if not known:
            # A partner over no plate broadcasts a scalar as well as a
            # vector, so it fixes nothing.
            return
        for name in bare(unknown):
            fixed.setdefault(name, known)

    # A shape fixed late in the walk can settle an operand met earlier.
    batch(expr)
    result = batch(expr)
    return (
        fixed,
        frozenset(reduced - fixed.keys()),
        {name: shape for name, shape in tensor_inputs.items() if name not in fixed},
        result or (),
    )


def _argument_names(argument: DrawArg) -> list[str]:
    """The names a draw argument reads.

    Parameters
    ----------
    argument : DrawArg
        The argument.

    Returns
    -------
    list[str]
        Bare names, indexed bases and their indices, and list entries.
    """
    if isinstance(argument, DrawArgNamed):
        return _argument_names(argument.value)
    if isinstance(argument, DrawArgName):
        return [argument.text]
    if isinstance(argument, DrawArgIndex):
        return [
            argument.name,
            *(name for index in argument.indices for name in free_let_names(index)),
        ]
    if isinstance(argument, DrawArgValue):
        return list(free_let_names(argument.value))
    if isinstance(argument, DrawArgList):
        return [name for item in argument.items for name in _argument_names(item)]
    if isinstance(argument, DrawArgDist):
        return [name for item in argument.args for name in _argument_names(item)]
    return []


def _is_number_text(text: str) -> bool:
    """Whether wire text spells a number.

    Parameters
    ----------
    text : str
        The text.

    Returns
    -------
    bool
        ``True`` when ``float`` accepts it.
    """
    try:
        float(text)
    except ValueError:
        return False
    return True


class _Spread(dx.Model):
    """A single literal filling every position of a vector parameter.

    Parameters
    ----------
    value
        The literal.
    dimension
        The vector's length.
    """

    value: int | float
    dimension: int


class _LoweredArguments(ValueModel):
    """A draw's family arguments, lowered, with the ones its plate sized.

    Parameters
    ----------
    arguments : tuple[tuple[str, Value], ...]
        Each parameter's name and lowered value, in order.
    plate_sized : frozenset[str]
        The parameters whose argument the draw's plate sized rather than
        its own type: a single literal spread over a vector parameter, and
        a free name the draw's extents type.
    """

    arguments: tuple[tuple[str, Value], ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    plate_sized: frozenset[str]


def _literal(value: int | float, integral: bool) -> LiteralValue:
    """A numeric literal at the type a parameter expects.

    Parameters
    ----------
    value : float
        The number.
    integral : bool
        Whether the position takes an ``Int``.

    Returns
    -------
    LiteralValue
        An ``Int`` literal when integral and whole, else a ``Real``.
    """
    if integral and (isinstance(value, int) or value.is_integer()):
        return LiteralValue(value=int(value), type=INT)
    return LiteralValue(value=float(value), type=REAL)


def _element_of(parameter: FamilyParameter | _ScalarParameter) -> TypeApplication:
    """The scalar element type a family parameter is made of.

    Parameters
    ----------
    parameter : FamilyParameter | _ScalarParameter
        The parameter.

    Returns
    -------
    TypeApplication
        ``Bool`` for a Boolean constraint, ``Int`` for an integer one,
        else ``Real``.
    """
    if parameter.constraint == "boolean":
        return BOOL
    if "integer" in parameter.constraint:
        return INT
    return REAL


def _enclosing_module(display: str) -> str | None:
    """The module a module's code is written in, as a flat-name prefix.

    A nested module ``P.Inner`` is written in ``P``. An application
    ``F(A)``, or a generative one ``F(A)#site``, holds its own copies of
    the declarations written in the functor's body, so the module enclosing
    it is the one enclosing ``F``. A sealing ``(M:>S)#site`` is written as
    ``M``, and a module nested in a generative application or a sealing,
    ``(F(A)#site).Inner``, in that application or sealing. A functor's
    parameter ``F#W`` belongs to ``F``.
    (`quivers.dsl.modules.identity.module_display` renders each so.)

    Parameters
    ----------
    display : str
        A module's flat-name prefix.

    Returns
    -------
    str | None
        The prefix of the enclosing module, or ``None`` for a top-level
        module path of one segment.
    """
    if display.startswith("("):
        close = _matching_parenthesis(display, 0)
        inner, rest = display[1:close], display[close + 1 :]
        if rest.startswith("."):
            head, _, _ = rest.rpartition(".")
            return f"({inner}){head}" if head else inner
        return inner.split(":>", 1)[0] if ":>" in inner else inner
    opening = display.find("(")
    if opening >= 0:
        close = _matching_parenthesis(display, opening)
        rest = display[close + 1 :]
        if rest.startswith("."):
            return display[: close + 1] + rest.rpartition(".")[0]
        return _enclosing_module(display[:opening])
    if "#" in display:
        return display.partition("#")[0]
    head, dot, _ = display.rpartition(".")
    return head if dot else None


def _declaring_module(flat: str) -> str | None:
    """The module prefix of a flat-program name.

    The prefix ends at the last ``:`` that separates it from the local
    name. A sealing's display, ``(M:>S)#site``, writes ``:>`` inside the
    prefix, and that ``:`` separates nothing.

    Parameters
    ----------
    flat : str
        A flat-program name, ``display:name``, or a root module's bare name.

    Returns
    -------
    str | None
        The display, or ``None`` for a bare name.
    """
    index = len(flat)
    while (index := flat.rfind(":", 0, index)) >= 0:
        if not flat.startswith(">", index + 1):
            return flat[:index]
    return None


def _matching_parenthesis(text: str, opening: int) -> int:
    """The index of the parenthesis closing the one at ``opening``.

    Parameters
    ----------
    text : str
        The text.
    opening : int
        The index of an opening parenthesis.

    Returns
    -------
    int
        The index of its closing parenthesis.

    Raises
    ------
    ValueError
        If the parenthesis is never closed.
    """
    depth = 0
    for index in range(opening, len(text)):
        depth += {"(": 1, ")": -1}.get(text[index], 0)
        if depth == 0:
            return index
    raise ValueError(f"unbalanced module display {text!r}")


def _own_instance_name(
    instances: Mapping[str, NamedEffectInstance],
    program: str,
    name: str,
    sources: tuple[str, ...],
) -> str:
    """The instance a program addresses by one of its canonical names.

    A module that declares ``instance random : Random`` (or ``score``)
    makes that instance its programs' own: the programs written in it,
    and those of the modules, functors and functor applications written
    inside it, alone and in every module that imports it. The program's
    own module is read first, then each enclosing one
    (`_enclosing_module`), up to the source module the program is written
    in; a source module declaring none shares the built-in instance. In the flat program an imported module's declaration is
    qualified by its module, and the root's is bare.

    Parameters
    ----------
    instances : Mapping[str, NamedEffectInstance]
        The flat program's declared instances, by flat name.
    program : str
        The program's flat name.
    name : str
        The canonical instance name, ``random`` or ``score``.
    sources : tuple[str, ...]
        The flat-name prefixes of the program's source modules, the
        root's first; empty when the root imports nothing.

    Returns
    -------
    str
        The flat name of the nearest enclosing declaration of the
        instance, or the bare canonical name when that is the root's or
        no enclosing module declares one.
    """
    module = _declaring_module(program)
    if module is None:
        return name
    root = sources[0] if sources else None
    path: str | None = module
    while path is not None:
        if path == root:
            return name
        qualified = module_qualified(path, name)
        if qualified in instances:
            return qualified
        if path in sources:
            return name
        path = _enclosing_module(path)
    return name


class _ProgramElaboration(_SequenceFunctionElaboration):
    """Program elaboration, mixed into the QIEC elaborator.

    The methods read and extend the elaborator's declaration tables, so
    they run after the module's instances, handlers, and computation
    signatures are declared and before its computation bodies are
    lowered, which lets a program call a declared computation and a
    computation call a program.
    """

    @property
    def _source_modules(self: _Elaborator) -> tuple[str, ...]:
        """The flat-name prefixes of the program's source modules.

        Returns
        -------
        tuple[str, ...]
            The root's first, then each imported module's; empty when the
            root imports nothing.
        """
        imported = self.source.imported
        return () if imported is None else imported.sources

    def _declare_programs(self: _Elaborator) -> tuple[NamedComputation, ...]:
        """Elaborate every non-parametric program in the module.

        Returns
        -------
        tuple[NamedComputation, ...]
            The programs' computations followed by their marginalization
            helpers, in source order.

        Raises
        ------
        QiecDiagnosticError
            If a program uses a form the elaboration does not admit, or
            its body fails to check.
        """
        declarations = [
            statement
            for statement in self.source.syntax.statements
            if isinstance(statement, ProgramDecl) and _is_entry_point(statement)
        ]
        self._program_objects = _object_table(self.source.syntax.statements)
        self._object_aliases = object_aliases(self.source.syntax.statements)
        self._type_objects = self._named_type_objects()
        self._program_objects.update(self._type_objects)
        if not declarations or not self.source.elaborate_programs:
            return ()
        try:
            expanded = expand_composite_lets(self.source.syntax)
            self._program_morphisms = morphism_table(expanded)
        except ModelBindError as error:
            self._fail(error.step, error.explanation, code="qiec-program")
        except StepResolutionError as error:
            # The expansion runs over the whole module, so only the
            # failure itself locates what it refuses.
            self._fail(
                error,
                error.detail,
                code=GAP_CODE if _is_gap(error.kinds) else "qiec-program",
            )
        self._refuse_kernel_arguments()
        self._refuse_unread_kernel_supports()
        self._refuse_malformed_weight_options()
        self._program_latent_weight_names = frozenset(
            site
            for layers in latent_weight_layout(
                expanded, LEARNED_KERNEL_FAMILIES
            ).values()
            for weight, bias, _, _ in layers
            for site in (weight, bias)
        )
        self._program_lets = build_let_table(expanded)
        self._program_declarations = {
            declaration.name: declaration
            for declaration in expanded.statements
            if isinstance(declaration, ProgramDecl)
        }
        computations: list[NamedComputation] = []
        # The type of each latent every elaborated program samples, by
        # program, for the posterior blocks that consume them.
        self._program_latent_types: dict[str, dict[str, TypeExpr]] = {}
        # The cell of a marginalized chain returns the latent it
        # marginalizes; it elaborates only as the row of the scan that
        # runs it.
        cells = chain_cells(self.source.syntax)
        for declaration in expanded.statements:
            if (
                isinstance(declaration, ProgramDecl)
                and _is_entry_point(declaration)
                and declaration.name not in cells
            ):
                try:
                    computations.extend(self._elaborate_blocks(declaration))
                except QiecDiagnosticError as error:
                    error.program = declaration.name
                    raise
        return tuple(computations)

    def _elaborate_blocks(
        self: _Elaborator, declaration: ProgramDecl
    ) -> tuple[NamedComputation, ...]:
        """Elaborate a program, finding which latents its blocks sum jointly.

        A block over an index object sums its latent vector out. When every
        weight of the scope is one per element the sum factors into one per
        element, which is how the block is first elaborated. A scope that
        adds a weight of the whole vector does not factor; its latent is
        recorded, and the program is elaborated with that block enumerating
        the vector's joint values.

        Parameters
        ----------
        declaration : ProgramDecl
            The program.

        Returns
        -------
        tuple[NamedComputation, ...]
            As `_elaborate_program` gives them.

        Raises
        ------
        QiecDiagnosticError
            As `_elaborate_program` raises.
        """
        self._joint_latents = frozenset()
        while True:
            instances = dict(self.instances)
            objects = dict(self._program_objects)
            try:
                with self._own_readings():
                    return self._elaborate_program(declaration)
            except _JointWeight as found:
                assert found.latent not in self._joint_latents
                self._joint_latents |= {found.latent}
                self.instances.clear()
                self.instances.update(instances)
                self._program_objects = objects

    def _named_type_objects(self: _Elaborator) -> dict[str, ObjectInfo]:
        """The objects a program or morphism names by a type.

        An object position may hold the name of a type: a record, a family
        or an index sort of the module, or a builtin value type. It names
        the object whose elements are the type's values. A type alias
        named there is an object the flat program declares, so it is in
        the object table already.

        Returns
        -------
        dict[str, ObjectInfo]
            Each such name that no object declaration takes, by name.
        """
        found: dict[str, ObjectInfo] = {}
        for statement in self.source.syntax.statements:
            if not isinstance(statement, ProgramDecl | MorphismDecl):
                continue
            for factor in (*_factors(statement.domain), *_factors(statement.codomain)):
                if (
                    isinstance(factor, TypeName)
                    and factor.name not in self._program_objects
                    and self._names_value_type(factor.name)
                ):
                    found[factor.name] = ObjectInfo(
                        declared_type=QiecTypeName(name=factor.name)
                    )
        return found

    def _product_elements(self: _Elaborator, name: str) -> QiecProductType | None:
        """The type of a product object's elements, where its factors name types.

        Parameters
        ----------
        name : str
            A name in a type position.

        Returns
        -------
        QiecProductType | None
            The product of the factors' element types, in order, for an
            object declared as a product with an enumerated object among its
            factors; ``None`` for any other name.
        """
        if self._object_shapes is None:
            self._object_shapes = _object_table(self.source.syntax.statements)
        info = self._object_shapes.get(name)
        elements = None if info is None else info.elements
        return elements if isinstance(elements, QiecProductType) else None

    def _types_its_elements(self: _Elaborator, name: str) -> bool:
        """Whether an object's name is also the type of its elements.

        Parameters
        ----------
        name : str
            A name in a type position.

        Returns
        -------
        bool
            True for an enumerated object, an abstract alphabet, and a
            product with one among its factors. A finite set given by its
            size is an extent, whose positions are written ``Fin``.
        """
        return (
            enumerated_object(self, name) is not None
            or self._product_elements(name) is not None
        )

    def _names_value_type(self: _Elaborator, name: str) -> bool:
        """Whether a name is that of a type with values, taking no arguments.

        Parameters
        ----------
        name : str
            A name in an object position.

        Returns
        -------
        bool
            True for a builtin value type, a finite index sort, and a
            family or record declared without binders.
        """
        return name in VALUE_TYPES or self._names_finite_type(name)

    def _bind_program_object(
        self: _Elaborator, name: str, info: ObjectInfo, state: _ProgramState
    ) -> None:
        """Bind an object a program's telescope binds, while it elaborates.

        Parameters
        ----------
        name : str
            The binder's name.
        info : ObjectInfo
            The object's shape.
        state : _ProgramState
            The program's accumulating state, which records the name.
        """
        self._program_objects[name] = info
        state.template_objects.append(name)

    def _release_program_objects(
        self: _Elaborator, names: Sequence[str]
    ) -> dict[str, ObjectInfo]:
        """Drop the objects a program's telescope bound.

        Parameters
        ----------
        names : Sequence[str]
            The binders' names.

        Returns
        -------
        dict[str, ObjectInfo]
            What each name was bound to. A name another header uses for a
            type names that type's object again.
        """
        released = {name: self._program_objects.pop(name) for name in names}
        self._program_objects.update(
            (name, self._type_objects[name])
            for name in names
            if name in self._type_objects
        )
        return released

    def _module_extents(self: _Elaborator, state: _ProgramState) -> frozenset[str]:
        """The open extents of the objects the module itself declares.

        Parameters
        ----------
        state : _ProgramState
            The program being elaborated, whose own binders are left out.

        Returns
        -------
        frozenset[str]
            The extents' names, each of which means one extent in every
            program of the module.
        """
        own = frozenset(state.template_objects)
        return frozenset(
            info.extent.name
            for name, info in self._program_objects.items()
            if name not in own and isinstance(info.extent, IndexVariable)
        )

    def _binds_declared_object(self: _Elaborator, name: str) -> bool:
        """Whether a binder of this name would shadow a declared object.

        Parameters
        ----------
        name : str
            A static binder's name.

        Returns
        -------
        bool
            True for a declared object or an enclosing binder; false for a
            name some header uses for a type, which a binder may take.
        """
        return self._program_objects.get(name) != self._type_objects.get(name)

    def site_ties(self: _Elaborator) -> SiteTies:
        """The sharing the program's ``share`` statements declare.

        Returns
        -------
        SiteTies
            The tied sample sites and parameter owners.

        Raises
        ------
        QiecDiagnosticError
            With code ``qiec-share`` at a ``share`` whose sides do not
            correspond.
        """
        if self._site_ties is None:
            try:
                self._site_ties = site_ties(self.source.syntax)
            except ShareError as error:
                self._fail(error.statement, str(error), code="qiec-share")
        assert self._site_ties is not None
        return self._site_ties

    def _refuse_kernel_arguments(self: _Elaborator) -> None:
        """Refuse a kernel declaration whose family arguments read values.

        A kernel's ``~ Family(...)`` arguments are literals or absent; a
        name or reference among them has nothing to read, since a
        declaration binds no value. The declaration compiler refuses the
        same declarations with the same message.

        Raises
        ------
        QiecDiagnosticError
            At the first such argument, in source order.
        """
        for name, morphism in self._program_morphisms.items():
            init = morphism.init_family
            if init is None or not init.args:
                continue
            role = _option_entry(morphism.options, "role")
            if role is not None and not (
                isinstance(role, OptionName) and role.value == "kernel"
            ):
                continue
            refusal = kernel_argument_refusal(name, init.family, init.args)
            if refusal is None:
                continue
            offending, message = refusal
            node = offending if getattr(offending, "line", 0) else init
            self._fail(node, message, code="qiec-program")

    def _kernel_family(
        self: _Elaborator, morphism: MorphismDecl
    ) -> DistributionFamily | None:
        """The registry family a kernel declaration draws from.

        Parameters
        ----------
        morphism : MorphismDecl
            The declaration.

        Returns
        -------
        DistributionFamily | None
            The family of its ``~ Family`` initializer, when the
            declaration is a kernel (by role, or by having no role) and
            the family is in the registry; ``None`` otherwise.
        """
        role = _option_entry(morphism.options, "role")
        if role is not None and not (
            isinstance(role, OptionName) and role.value == "kernel"
        ):
            return None
        init = morphism.init_family
        family = (
            init.family
            if init is not None
            else morphism.init_expr.name
            if isinstance(morphism.init_expr, ExprIdent)
            else None
        )
        return None if family is None else self.distribution_families.get(family)

    def _refuse_unread_kernel_supports(self: _Elaborator) -> None:
        """Refuse a kernel whose family's support has no reading at its codomain.

        A kernel ``k : A -> B ~ F`` draws values of ``B``, so ``F``'s
        support must be read at ``B``. The family's registry record states
        its readings: a family of real or complex samples is read at a
        coordinate space of that number type; a family whose record names
        a class count (`DistributionFamily.class_count`) is read at a
        finite set of as many elements as it has classes, its sample an
        element of ``Fin K``. A finite codomain of a family of real or
        complex samples names the plate the draw ranges over, as a finite
        program codomain does, and is not read. Two conversions read the
        rest (`draw_reading`): a finite support listed in its element
        type's order, as Bernoulli's is in ``Bool``'s, is read at a finite
        set of as many elements by that order, and a discrete family's
        numbers are read at wider coordinates by the numeric tower's
        embedding. A family of rank-zero samples is read at an object of
        one value of its own element type.

        Raises
        ------
        QiecDiagnosticError
            At the first kernel declaration, in declaration order, whose
            family has no reading at its codomain, whose literal class
            argument is a nested list, or whose literal class vector has
            as many entries as its finite codomain has not.
        """
        for name, morphism in self._program_morphisms.items():
            record = self._kernel_family(morphism)
            codomain = morphism.codomain
            if record is None or not isinstance(codomain, TypeName):
                continue
            info = self._program_objects.get(codomain.name)
            if info is None:
                continue
            refusal = self._unread_support(name, record, morphism, codomain.name, info)
            if refusal is not None:
                self._fail(morphism, refusal, code="qiec-program")
            if not (info.finite and record.class_count and info.extent is not None):
                continue
            init = morphism.init_family
            bound = (
                bind_family_arguments(
                    init.family, init.args, record.parameter_names, allow_defaults=False
                )
                if init is not None and init.args
                else ()
            )
            for parameter, value in bound:
                if parameter not in record.class_count or not isinstance(
                    value, DrawArgList
                ):
                    continue
                written = next(
                    (
                        item
                        for item in (init.args if init is not None else ())
                        if isinstance(item, DrawArgNamed)
                        and item.parameter == parameter
                    ),
                    morphism,
                )
                if any(isinstance(item, DrawArgList) for item in value.items):
                    self._fail(
                        written,
                        f"morphism {name!r} gives {record.name} {parameter} a nested "
                        f"list; a kernel's {parameter} is one vector, with an entry "
                        f"per element of its codomain {codomain.name!r}",
                        code="qiec-program",
                    )
                if _extent(info.extent) != IndexLiteral(
                    value=len(value.items), sort=NAT
                ):
                    self._fail(
                        written,
                        phrase(
                            f"morphism {name!r} draws among {len(value.items)} classes "
                            f"of {record.name} {parameter}, but its codomain "
                            f"{codomain.name!r} has ",
                            mention_static(_extent(info.extent)),
                            " elements; give one entry per element",
                        ),
                        code="qiec-program",
                    )

    def _unread_support(
        self: _Elaborator,
        name: str,
        record: DistributionFamily,
        morphism: MorphismDecl,
        codomain: str,
        info: ObjectInfo,
    ) -> Phrase | None:
        """Why a kernel family's support has no reading at its codomain.

        Parameters
        ----------
        name : str
            The kernel.
        record : DistributionFamily
            Its family.
        morphism : MorphismDecl
            Its declaration, at which a declared type is resolved.
        codomain : str
            The codomain object's name.
        info : ObjectInfo
            The codomain object.

        Returns
        -------
        Phrase | None
            The refusal, naming the reading the family would need, or
            ``None`` when the family is read at the codomain.

        Raises
        ------
        QiecDiagnosticError
            If the codomain is an object of a declared type that names no
            type.
        """
        element = record.element
        numbers = element in (REAL, COMPLEX)
        if draw_reading(record, info) is not None:
            return None
        if info.declared_type is not None:
            declared = self._declared_object_type(info.declared_type, morphism)
            if declared == element and record.event_rank == 0:
                return None
            if declared == element:
                return phrase(
                    f"kernel {name!r} draws from {record.name}, whose samples are "
                    f"tensors of rank {record.event_rank} of ",
                    mention_static(element),
                    f", at {codomain!r}, an object of one ",
                    mention_static(declared),
                    " value; declare the codomain as a space with an axis for "
                    "each entry of a sample",
                )
            return phrase(
                f"kernel {name!r} draws from {record.name}, whose samples are ",
                mention_static(element),
                f" values, at {codomain!r}, an object of one ",
                mention_static(declared),
                " value; declare the codomain as "
                + ("a coordinate space of " if numbers else "an object of "),
                mention_static(element),
                " coordinates" if numbers else " values",
            )
        if info.coordinates is not None:
            if element == info.coordinates:
                return None
            if numbers:
                return phrase(
                    f"kernel {name!r} draws from {record.name}, whose samples are ",
                    mention_static(element),
                    f", at the coordinate space {codomain!r} of ",
                    mention_static(info.coordinates),
                    " coordinates; declare the codomain over ",
                    mention_static(element),
                    " coordinates",
                )
            return phrase(
                f"kernel {name!r} draws from {record.name}, whose samples are ",
                mention_static(element),
                " values, at the coordinate space "
                f"{codomain!r}; reading them as coordinates needs an embedding "
                "of ",
                mention_static(element),
                " into ",
                mention_static(info.coordinates),
                ", which the numeric tower does not give. Declare the codomain "
                "as an object of ",
                mention_static(element),
                " values",
            )
        if not info.finite or numbers or record.class_count:
            return None
        ordered = ORDERED_VALUES.get(element)
        if (
            record.finite_support is not None
            and ordered is not None
            and record.finite_support == ordered[0]
            and info.extent is not None
        ):
            return phrase(
                f"kernel {name!r} draws from {record.name}, whose "
                f"{len(record.finite_support)} values are read in ",
                mention_static(element),
                "'s order as the elements of a finite set of "
                f"{len(record.finite_support)} elements, but its codomain "
                f"{codomain!r} has ",
                mention_static(_extent(info.extent)),
                f" elements; declare the codomain with {len(record.finite_support)} "
                "elements",
            )
        return phrase(
            f"kernel {name!r} draws from {record.name}, whose samples are ",
            mention_static(element),
            f" values, at the finite set {codomain!r}; a finite set does not hold ",
            mention_static(element),
            " values. Declare the codomain as an object of ",
            mention_static(element),
            " values",
        )

    def _refuse_malformed_weight_options(self: _Elaborator) -> None:
        """Refuse a declaration whose latent-weight options disagree.

        A malformed ``weights`` or ``prior_scale`` option is a defect of
        the declaration, whatever draws through it, so it is refused
        before any program step is elaborated: an attention source with
        ``weights=latent`` is refused at its ``weights`` option, not at a
        step drawing through the attention source. A declaration under
        any role but a kernel or a learned function is left to the
        declaration compiler, which refuses the options its role does not
        read.

        Raises
        ------
        QiecDiagnosticError
            At the first such option, in declaration order.
        """
        for name, morphism in self._program_morphisms.items():
            role = _option_entry(morphism.options, "role")
            resolved = (
                "kernel"
                if role is None
                else str(role.value)
                if isinstance(role, OptionName)
                else ""
            )
            if resolved not in LATENT_WEIGHT_ROLES:
                continue
            try:
                refuse_malformed_weight_options(
                    morphism, name, resolved, LEARNED_KERNEL_FAMILIES
                )
            except LatentWeightsError as error:
                located = next(
                    (
                        entry
                        for entry in morphism.options
                        if (entry.line, entry.col) == (error.line, error.col)
                    ),
                    morphism,
                )
                self._fail(located, str(error), code="qiec-program")

    # ------------------------------------------------------------------
    # module-level scaffolding

    def _declare_program_instances(self: _Elaborator) -> None:
        """Allocate the canonical instances before any signature is read.

        A computation may name ``random`` or ``score`` in its row to call
        a program, so the instances exist as soon as the module has a
        program to elaborate.
        """
        if not self.source.elaborate_programs:
            return
        if not any(
            isinstance(statement, ProgramDecl) and _is_entry_point(statement)
            for statement in self.source.syntax.statements
        ):
            return
        self._program_instance(RANDOM_INSTANCE, "Random")
        self._program_instance(SCORE_INSTANCE, "Score")

    def _program_instance(
        self: _Elaborator, name: str, interface: str
    ) -> NamedEffectInstance:
        """The canonical module instance a program's requests address.

        Parameters
        ----------
        name : str
            The instance's name.
        interface : str
            The prelude interface it must be an instance of.

        Returns
        -------
        NamedEffectInstance
            The module's instance of that name, declared or synthesized.

        Raises
        ------
        QiecDiagnosticError
            If the module declares the name as an instance of another
            interface.
        """
        definition = self._prelude_effect(interface)
        existing = self.instances.get(name)
        if existing is not None:
            if existing.entry.effect.id != definition.ref.id:
                self._fail(
                    self.source.syntax.statements[0],
                    f"instance {name!r} is reserved for the program's {interface} "
                    f"requests but is an instance of {existing.entry.effect.name!r}",
                    code="qiec-program",
                )
            return existing
        entry = instantiate_effect(
            definition.ref,
            module=self.source.module_name,
            lexical_path=("instances", name),
        )
        instance = NamedEffectInstance(
            name=name,
            entry=entry,
            origin=_origin_at(self, ("instances", name), "effect-instance"),
        )
        self.instances[name] = instance
        self.registry.instance_names[entry.instance] = name
        return instance

    def _program_handlers(self: _Elaborator) -> dict[str, HandlerDef]:
        """The enumeration and collection handlers marginalization uses.

        Returns
        -------
        dict[str, HandlerDef]
            By name: the ``enumerate_marginal[w]`` handlers over
            ``Random``, one per reduction, whose input is a unit answer
            paired with the collected weight of type ``w`` and whose
            output is the marginal ``LogWeight``; the
            ``enumerate_grouped_marginal[w]`` handlers, alike but
            answering the collected weight's type ``w`` itself, one
            marginal per group position; the ``enumerate_marginal_table[w]``
            handler, whose input is a unit answer paired with a
            ``LogWeight`` and whose output ``w`` is the tensor of the
            weighted shots, one per support value; and the
            ``collect_marginal[w]`` handler over ``Weight[w]``, which
            pairs the scope's unit answer with its total.

        Raises
        ------
        QiecDiagnosticError
            If the module declares a handler under one of the reserved
            names.
        """
        names = (*MARGINAL_HANDLERS.values(), ENUMERATE_TABLE_HANDLER, COLLECT_HANDLER)
        for name in names:
            declared = self.handlers.get(name)
            if declared is not None and declared.implementation != "foreign":
                self._fail(
                    self.source.syntax.statements[0],
                    f"handler {name!r} is reserved for marginalization",
                    code="qiec-program",
                )
        if all(name in self.handlers for name in names):
            return {name: self.handlers[name] for name in names}
        weight_binder = TypeBinder(name="w")
        weight = TypeVariable(name="w")
        random = self._prelude_effect("Random")
        weight_effect = self._prelude_effect("Weight")
        sample = next(item for item in random.operations if item.name == "sample")
        add = next(item for item in weight_effect.operations if item.name == "add")
        declared_handlers: dict[str, HandlerDef] = {}
        for (grouped, reduction), name in MARGINAL_HANDLERS.items():
            declared_handlers[name] = HandlerDef(
                id=HandlerId.derive(PRELUDE, "handler", name),
                name=name,
                effect=random.ref,
                clauses=(
                    HandlerClauseDef(
                        operation=sample.id, grade=ResumptionGrade.UNRESTRICTED
                    ),
                ),
                input_type=product_type(UNIT, weight),
                output_type=weight if grouped else LOG_WEIGHT,
                introduced=EffectRow(),
                total=True,
                telescope=(weight_binder,),
                implementation="foreign",
                foreign=Enumeration(grouped=grouped, reduction=reduction),
            )
        declared_handlers[ENUMERATE_TABLE_HANDLER] = HandlerDef(
            id=HandlerId.derive(PRELUDE, "handler", ENUMERATE_TABLE_HANDLER),
            name=ENUMERATE_TABLE_HANDLER,
            effect=random.ref,
            clauses=(
                HandlerClauseDef(
                    operation=sample.id, grade=ResumptionGrade.UNRESTRICTED
                ),
            ),
            input_type=product_type(UNIT, LOG_WEIGHT),
            output_type=weight,
            introduced=EffectRow(),
            total=True,
            telescope=(weight_binder,),
            implementation="foreign",
            foreign=Enumeration(reduction="table"),
        )
        declared_handlers[COLLECT_HANDLER] = HandlerDef(
            id=HandlerId.derive(PRELUDE, "handler", COLLECT_HANDLER),
            name=COLLECT_HANDLER,
            effect=weight_effect.apply((weight,)),
            clauses=(HandlerClauseDef(operation=add.id, grade=ResumptionGrade.LINEAR),),
            input_type=UNIT,
            output_type=product_type(UNIT, weight),
            introduced=EffectRow(),
            total=True,
            telescope=(weight_binder,),
            implementation="foreign",
            foreign=SemiringProduct(semiring=KernelSemiring.of(LOG_PROB, LOG_WEIGHT)),
        )
        for name, definition in declared_handlers.items():
            self.handlers[name] = definition
            self.registry.register_handler(definition)
        return declared_handlers

    def _joint_handler(self: _Elaborator) -> HandlerDef:
        """The handler that sums a latent vector's joint values.

        A traversal requests the elements in turn, so the answer the handler
        weighs at one element is the sum it computed over the later ones, a
        ``LogWeight`` on both sides. It is declared by the first block that
        needs it.

        Returns
        -------
        HandlerDef
            The handler of ``Random``, from ``LogWeight`` to ``LogWeight``.

        Raises
        ------
        QiecDiagnosticError
            If the module declares a handler under the reserved name.
        """
        declared = self.handlers.get(ENUMERATE_JOINT_HANDLER)
        if declared is not None:
            if declared.implementation != "foreign":
                self._fail(
                    self.source.syntax.statements[0],
                    f"handler {ENUMERATE_JOINT_HANDLER!r} is reserved for "
                    "marginalization",
                    code="qiec-program",
                )
            return declared
        random = self._prelude_effect("Random")
        sample = next(item for item in random.operations if item.name == "sample")
        definition = HandlerDef(
            id=HandlerId.derive(PRELUDE, "handler", ENUMERATE_JOINT_HANDLER),
            name=ENUMERATE_JOINT_HANDLER,
            effect=random.ref,
            clauses=(
                HandlerClauseDef(
                    operation=sample.id, grade=ResumptionGrade.UNRESTRICTED
                ),
            ),
            input_type=LOG_WEIGHT,
            output_type=LOG_WEIGHT,
            introduced=EffectRow(),
            total=True,
            telescope=(),
            implementation="foreign",
            foreign=Enumeration(reduction="log_expectation"),
        )
        self.handlers[ENUMERATE_JOINT_HANDLER] = definition
        self.registry.register_handler(definition)
        return definition

    # ------------------------------------------------------------------
    # one program

    def _elaborate_program(
        self: _Elaborator, declaration: ProgramDecl
    ) -> tuple[NamedComputation, ...]:
        """Elaborate one program declaration.

        Parameters
        ----------
        declaration : ProgramDecl
            The program.

        Returns
        -------
        tuple[NamedComputation, ...]
            The program's computation and its marginalization helpers.

        Raises
        ------
        QiecDiagnosticError
            If a step cannot be elaborated or the body fails to check.
        """
        if declaration.name in self.computation_signatures:
            self._fail(
                declaration,
                f"program {declaration.name!r} shares its name with a computation",
                code="qiec-program",
            )
        random = self._program_instance(
            _own_instance_name(
                self.instances, declaration.name, RANDOM_INSTANCE, self._source_modules
            ),
            "Random",
        )
        score = self._program_instance(
            _own_instance_name(
                self.instances, declaration.name, SCORE_INSTANCE, self._source_modules
            ),
            "Score",
        )
        state = _ProgramState(declaration=declaration, random=random, score=score)
        for info in self._program_objects.values():
            if isinstance(info.extent, IndexVariable):
                state.extents[info.extent.name] = IndexBinder(
                    name=info.extent.name, sort=NAT
                )
        row = self._markov_rows.get(declaration.name)
        if row is not None:
            state.markov_row_cell[0], state.markov_entry_cell[0] = row
        self._program_state = state
        scope = _Scope()
        self._program_parameters(declaration, scope, state)
        self._bind_static_sizes(declaration, scope)
        state.input_shapes.update(self._infer_input_shapes(declaration))
        state.tables.update(_gathered_tables(declaration.draws))
        state.table_events.update(self._table_event_ranks(declaration, state.tables))
        self._elaborate_steps(declaration.draws, scope, state)
        terminal = declaration.return_computation
        if terminal is not None:
            context = scope.context()
            computation = self._lower_computation(
                terminal,
                (*state.static_binders, *state.extents.values()),
                context,
                ("programs", declaration.name, "result"),
            )
            try:
                checked = infer_computation(computation, self.registry, context)
            except (KernelError, TypeError, ValueError, dx.ValidationError) as error:
                self._fail_kernel(terminal, error)
            self._join_call_row(terminal, declaration.name, checked, state)
            self._bind_step(
                scope, RETURNED_VALUE, checked.result, computation, terminal
            )
        _refuse_unread_scan_bindings(self, state)
        self._program_latent_types[declaration.name] = {
            site.name: scope.locals[site.name].type
            for site in state.sites
            if site.kind == "sample" and site.name in scope.locals
        }
        self._report_draws(scope, state)
        self._compare_codomain(declaration, scope, state)
        result, result_type = self._program_return(declaration, scope, state)
        body = self._fold_steps(scope, Return(value=result))
        reported = self._program_reports(declaration, scope, state)
        report_type: TypeExpr | None = None
        report_body: Computation | None = None
        if reported:
            record_type = RecordType(
                row=TypeRow(
                    fields=tuple(
                        RowField(label=label, type=local.type)
                        for label, local in reported
                    )
                )
            )
            report_type = product_type(result_type, record_type)
            report_body = self._fold_steps(
                scope,
                Return(
                    value=TupleValue(
                        items=(
                            result,
                            RecordValue(
                                fields=tuple(
                                    RecordFieldValue(
                                        label=label, value=Var(local=local)
                                    )
                                    for label, local in reported
                                ),
                                result_type=record_type,
                            ),
                        ),
                        result_type=report_type,
                    )
                ),
            )
        if state.extent_solution:
            # Steps elaborated before an extent was fixed read it open;
            # the body, its sites, and the telescope take the fixed one.
            substitution = self._extent_substitution(state)
            body = substitute_computation(body, substitution)
            result_type = substitute_type(result_type, substitution)
            if report_body is not None and report_type is not None:
                report_body = substitute_computation(report_body, substitution)
                report_type = substitute_type(report_type, substitution)
            for name in state.extent_solution:
                state.extents.pop(name, None)
            state.sites[:] = [
                site.with_(
                    batch=fixed.batch,
                    event=fixed.event,
                )
                for site in state.sites
                for fixed in (
                    substitute_plate(
                        PlateShape(batch=site.batch, event=site.event), substitution
                    ),
                )
            ]
        self._report_draws(scope, state)
        row_entries: list[RowEntry] = []
        if state.uses_random_cell[0]:
            row_entries.append(random.entry)
        if state.uses_score_cell[0]:
            row_entries.append(score.entry)
        if state.uses_params_cell[0]:
            row_entries.append(self.instances[PARAMS_INSTANCE].entry)
        row_entries.extend(state.aborts)
        row = EffectRow(entries=tuple(row_entries))
        parameters = tuple(scope.locals[name] for name, _ in state.parameters)
        authored_names = {
            cast(str, parameter.name)
            for parameter in static_program_parameters(declaration)
        }
        mentioned = _program_extent_mentions(
            (
                body,
                result_type,
                row,
                *parameters,
                declaration.domain,
                declaration.codomain,
            ),
            self._program_objects,
        )
        available = {
            binder.name: binder
            for binder in (
                *state.static_binders,
                *(
                    binder
                    for name, binder in state.extents.items()
                    if name in mentioned or name in authored_names
                ),
            )
        }
        authored = []
        for parameter in static_program_parameters(declaration):
            if isinstance(parameter, MorphismParam):
                continue
            if parameter.name in available:
                authored.append(available.pop(parameter.name))
        telescope = (*authored, *available.values())
        identity = ComputationId.owned(
            self.source.module_name, declaration.name, "computation", declaration.name
        )
        signature = ComputationSignature(
            id=identity,
            name=declaration.name,
            telescope=telescope,
            parameters=tuple(parameter.type for parameter in parameters),
            result=result_type,
            effects=row,
        )
        try:
            self.registry.register_computation(signature)
        except (KernelError, TypeError, ValueError, dx.ValidationError) as error:
            self._fail_kernel(declaration, error, fallback="qiec-program")
        self.computation_signatures[declaration.name] = signature
        computation = NamedComputation(
            id=identity,
            name=declaration.name,
            telescope=telescope,
            parameters=parameters,
            body=body,
            type=ComputationType(effects=row, result=result_type),
            origin=_origin_at(
                self, ("programs", declaration.name), "computation", declaration
            ),
        )
        context = CheckContext(locals=parameters)
        try:
            actual = infer_computation(body, self.registry, context)
        except (KernelError, TypeError, ValueError, dx.ValidationError) as error:
            self._fail_kernel(declaration, error, fallback="qiec-program")
        if actual.result != result_type:
            self._fail(
                declaration,
                phrase(
                    "program body returns ",
                    mention_type(actual.result),
                    ", expected ",
                    mention_type(result_type),
                ),
                code="qiec-program",
                expected=result_type,
                actual=actual.result,
            )
        self.entries.append(
            ProgramEntry(
                name=declaration.name,
                computation=identity,
                parameters=tuple(
                    ProgramParameter(
                        name=name,
                        role=role,
                        type=scope.locals[name].type,
                        axes=state.parameter_axes.get(name, ()),
                        constraint=state.parameter_constraints.get(name),
                        per_row=name in state.per_row
                        and name not in state.declared_data,
                    )
                    for name, role in state.parameters
                ),
                return_names=tuple(declaration.return_vars),
                return_labels=declaration.return_labels,
                sites=tuple(state.sites),
                random_instance=random.entry.instance,
                score_instance=score.entry.instance,
                telescope=telescope,
            )
        )
        self._program_state = None
        self._release_program_objects(state.template_objects)
        if report_body is None or report_type is None:
            return (computation, *state.helpers)
        reports = self._report_computation(
            declaration, parameters, telescope, row, report_body, report_type
        )
        return (computation, reports, *state.helpers)

    def _report_computation(
        self: _Elaborator,
        declaration: ProgramDecl,
        parameters: tuple[Local, ...],
        telescope: tuple[TelescopeBinder, ...],
        row: EffectRow,
        body: Computation,
        result_type: TypeExpr,
    ) -> NamedComputation:
        """The computation a fit runs at each draw to read a program's reports.

        It is the program's body returning the pair of its result and the
        record of its ``report`` values, named ``NAME.reports`` so no source
        name can refer to it; an experiment runs it as the program, with the
        same parameters, sites, and effects.

        Parameters
        ----------
        declaration : ProgramDecl
            The program.
        parameters : tuple[Local, ...]
            The program's parameters.
        telescope : tuple[TelescopeBinder, ...]
            The program's telescope.
        row : EffectRow
            The program's effect row.
        body : Computation
            The body returning the result and the record of reported values.
        result_type : TypeExpr
            The pair's type.

        Returns
        -------
        NamedComputation
            The checked computation.

        Raises
        ------
        QiecDiagnosticError
            If the computation does not check.
        """
        name = f"{declaration.name}.reports"
        identity = ComputationId.owned(
            self.source.module_name, name, "computation", name
        )
        signature = ComputationSignature(
            id=identity,
            name=name,
            telescope=telescope,
            parameters=tuple(parameter.type for parameter in parameters),
            result=result_type,
            effects=row,
        )
        try:
            self.registry.register_computation(signature)
            infer_computation(body, self.registry, CheckContext(locals=parameters))
        except (KernelError, TypeError, ValueError, dx.ValidationError) as error:
            self._fail_kernel(declaration, error, fallback="qiec-program")
        self.computation_signatures[name] = signature
        return NamedComputation(
            id=identity,
            name=name,
            telescope=telescope,
            parameters=parameters,
            body=body,
            type=ComputationType(effects=row, result=result_type),
            origin=_origin_at(
                self, ("programs", declaration.name), "computation", declaration
            ),
        )

    def _program_reports(
        self: _Elaborator, declaration: ProgramDecl, scope: _Scope, state: _ProgramState
    ) -> tuple[tuple[str, Local], ...]:
        """The values a program's ``report`` steps report, each with its name.

        Parameters
        ----------
        declaration : ProgramDecl
            The program.
        scope : _Scope
            The body's scope, after its steps.
        state : _ProgramState
            The program's accumulating state.

        Returns
        -------
        tuple[tuple[str, Local], ...]
            Each reported name with the local holding its value, in step
            order; empty when the program has no ``report`` step.
        """
        del state
        # a report that rebinds a site, a parameter, or another report is
        # refused when it is elaborated as the let it also is
        reported: list[tuple[str, Local]] = []
        for step in declaration.draws:
            if not isinstance(step, ReportStep):
                continue
            local = scope.lookup(step.name)
            assert local is not None
            reported.append((step.name, local))
        return tuple(reported)

    def _program_parameters(
        self: _Elaborator, declaration: ProgramDecl, scope: _Scope, state: _ProgramState
    ) -> None:
        """Declare the parameters the program's signature names.

        A named parameter is typed by its domain factor: a real vector
        for a ``Real N`` factor, an index for a finite one. Without
        names, every ``Real N`` factor becomes a parameter named after
        its object in lowercase. Scalar parameters of the option block
        are reals or naturals.

        Parameters
        ----------
        declaration : ProgramDecl
            The program.
        scope : _Scope
            The body's scope, which the parameters are bound in.
        state : _ProgramState
            The program's accumulating state.

        Raises
        ------
        QiecDiagnosticError
            If the parameter count does not fit the domain, or a factor
            has no readable shape.
        """
        self._template_objects(declaration, state)
        # An extent of a pinned type or size that the program does not bind
        # is open: its uses fix it, and the program's caller ties it.
        for name in sorted(
            _index_variables_in(
                (*self._pinned_types.values(), *self._pinned_sizes.values())
            )
            - state.extents.keys()
        ):
            self._open_extent(name, state)
        factors = _factors(declaration.domain)
        scanned = _scanned_names(declaration.draws)
        if declaration.params is not None:
            if len(declaration.params) != len(factors):
                self._fail(
                    declaration,
                    f"program {declaration.name!r} names {len(declaration.params)} "
                    f"parameter(s) for a domain of {len(factors)} factor(s)",
                    code="qiec-program",
                )
            consumed = self._consumed_latent_types(declaration)
            for name, factor in zip(declaration.params, factors, strict=True):
                if consumed is not None:
                    latent = consumed.get(name)
                    if latent is None:
                        self._fail(
                            declaration,
                            f"posterior block {declaration.name!r} names the "
                            f"parameter {name!r}, which is not a latent the "
                            "model it consumes samples; its latents are "
                            + (", ".join(repr(n) for n in consumed) or "none"),
                            code="qiec-program",
                        )
                    self._declare_parameter(
                        name, latent, "domain", scope, state, declaration
                    )
                    continue
                info = self._object_info(factor, declaration)
                type_ = self._object_element(info, factor) or REAL
                self._report_element_parameter(name, info, type_, declaration)
                if name in scanned:
                    type_ = self._sequence_type(name, type_, state)
                self._declare_parameter(
                    name,
                    type_,
                    "domain",
                    scope,
                    state,
                    declaration,
                    axes=self._domain_axes(factor, type_),
                )
        else:
            for factor in factors:
                if not isinstance(factor, TypeName):
                    continue
                info = self._program_objects.get(factor.name)
                name = factor.name.lower()
                if (
                    info is not None
                    and info.coordinates is not None
                    and info.width is not None
                ):
                    type_ = tensor_type(info.coordinates, (_extent(info.width),))
                elif (
                    info is not None
                    and name in scanned
                    and (element := self._object_element(info, factor)) is not None
                ):
                    type_ = element
                    self._report_element_parameter(name, info, type_, declaration)
                else:
                    continue
                if name in scanned:
                    # A scanned input is a sequence, one entry per position
                    # of an open extent.
                    type_ = self._sequence_type(name, type_, state)
                self._declare_parameter(
                    name,
                    type_,
                    "domain",
                    scope,
                    state,
                    declaration,
                    axes=self._domain_axes(factor, type_),
                )
        if declaration.type_params is not None and not declaration.value_parameters:
            for parameter in declaration.type_params:
                if isinstance(parameter, ScalarParam):
                    self._declare_parameter(
                        parameter.name,
                        REAL if parameter.scalar_kind == "Real" else INT,
                        "scalar",
                        scope,
                        state,
                        declaration,
                        constraint="nonnegative"
                        if parameter.scalar_kind == "Nat"
                        else None,
                    )

        declared_here = {
            p.name
            for p in declaration.binders
            if isinstance(p, QiecIndexBinder | QiecTypeBinder | QiecEffectBinder)
        }
        declared_here.update(
            p.name
            for p in declaration.type_params or ()
            if isinstance(p, ObjectParam | MorphismParam)
        )
        for step in declaration.value_parameters:
            existing_role = next(
                (role for name, role in state.parameters if name == step.name), None
            )
            if step.name in declared_here or (
                scope.lookup(step.name) is not None
                and existing_role not in {"data", "index_map", "observation"}
            ):
                self._fail(
                    step,
                    f"duplicate program parameter {step.name!r}",
                    code="qiec-program",
                )
            declared_here.add(step.name)
            state.declared_data.add(step.name)
            bindings = {
                name: _extent(info.extent)
                for name, info in self._program_objects.items()
                if info.extent is not None
            }
            arrow = self._arrow_annotation(step.type_expr)
            declared_type = (
                arrow.tensor
                if arrow is not None
                else INT
                if isinstance(step.type_expr, QiecTypeName)
                and step.type_expr.name == "Nat"
                else self._lower_type(
                    step.type_expr,
                    (*state.static_binders, *state.extents.values()),
                    bindings,
                )
            )
            axes = self._axes_of_type(declared_type)
            written = self._written_axis_names(step.type_expr, declared_type)
            objects: tuple[str | None, ...] | None = (
                None
                if written is None
                else tuple(
                    canonical_object(self, name)
                    if name is not None and name in self._program_objects
                    else None
                    for name in written
                )
            )
            if written is not None:
                # Lowering closed dimensions replaces their names by sizes.
                # Keep the authored nominal axes beside the checked type;
                # equal cardinalities do not identify different objects.
                axes = tuple(
                    name if name is not None else inferred
                    for name, inferred in zip(written, axes, strict=True)
                )
            if arrow is not None:
                axes = (arrow.domain.name, arrow.codomain.name)
                objects = plate_objects(self, (arrow.domain, arrow.codomain))
            self._declare_parameter(
                step.name,
                declared_type,
                "scalar"
                if isinstance(step.type_expr, QiecTypeName)
                and step.type_expr.name in {"Real", "Nat"}
                else "data",
                scope,
                state,
                step,
                axes=axes,
                objects=objects,
                constraint="nonnegative"
                if isinstance(step.type_expr, QiecTypeName)
                and step.type_expr.name == "Nat"
                else None,
            )
            if arrow is not None:
                state.arrows[step.name] = (scope.locals[step.name], arrow)
            split = tensor_shape(declared_type)
            if split is not None:
                state.batch_shapes[step.name] = tuple(split[1])

    def _template_objects(
        self: _Elaborator, declaration: ProgramDecl, state: _ProgramState
    ) -> None:
        """Bind a template's object parameters as index binders.

        An object parameter ``K : FinSet`` is an object of the program's
        body whose extent is the index variable ``K`` of the nat sort,
        bound first in the computation's telescope so a call supplies
        it as a static argument, unless a caller that runs the program at
        values of one size fixes it there; a ``Space`` parameter is a real
        object of that width. The bindings last while the program elaborates.

        Parameters
        ----------
        declaration : ProgramDecl
            The program.
        state : _ProgramState
            The program's accumulating state, whose extents gain one
            binder per object parameter.

        Raises
        ------
        QiecDiagnosticError
            If an object parameter shadows a declared object.
        """
        for binder in self._lower_telescope(declaration.binders):
            if isinstance(binder, IndexBinder):
                size = self._pinned_sizes.get(binder.name)
                if size is None:
                    state.extents[binder.name] = binder
                if binder.sort == NAT:
                    if self._binds_declared_object(binder.name):
                        self._fail(
                            declaration,
                            f"static binder {binder.name!r} shadows an object",
                            code="qiec-program",
                        )
                    extent = (
                        IndexVariable(name=binder.name, sort=NAT)
                        if size is None
                        else _object_size(size)
                    )
                    self._bind_program_object(
                        binder.name, ObjectInfo(extent=extent, finite=True), state
                    )
            else:
                state.static_binders.append(binder)
        if declaration.type_params is None:
            return
        for parameter in declaration.type_params:
            if not isinstance(parameter, ObjectParam):
                continue
            if self._binds_declared_object(parameter.name):
                self._fail(
                    parameter,
                    f"object parameter {parameter.name!r} of program "
                    f"{declaration.name!r} shadows a declared object",
                    code="qiec-program",
                )
            size = self._pinned_sizes.get(parameter.name)
            if size is None:
                state.extents[parameter.name] = IndexBinder(
                    name=parameter.name, sort=NAT
                )
            variable = (
                IndexVariable(name=parameter.name, sort=NAT)
                if size is None
                else _object_size(size)
            )
            if parameter.universe == "Space":
                info = ObjectInfo(extent=variable, width=variable, coordinates=REAL)
            else:
                info = ObjectInfo(
                    extent=variable, finite=parameter.universe == "FinSet"
                )
            self._bind_program_object(parameter.name, info, state)

    def _consumed_latent_types(
        self: _Elaborator, declaration: ProgramDecl
    ) -> dict[str, TypeExpr] | None:
        """The latent types of the model a posterior block consumes.

        A posterior block (``[posterior_of=model]``) names the model's latents as
        its parameters, so each parameter has the type of the model's
        site of that name: real for a real draw, a real vector for a
        vector draw, an index for a draw over a finite set.

        Parameters
        ----------
        declaration : ProgramDecl
            The program.

        Returns
        -------
        dict[str, TypeExpr] | None
            The consumed model's sampled latents and their types, or
            ``None`` when the program is not a posterior block.

        Raises
        ------
        QiecDiagnosticError
            If the consumed model is not a program elaborated before the
            block.
        """
        over = _option_entry(declaration.options, "posterior_of")
        if not isinstance(over, OptionName):
            return None
        latents = self._program_latent_types.get(over.value)
        if latents is None:
            self._fail(
                declaration,
                f"posterior block {declaration.name!r} consumes {over.value!r}, "
                "which is not a program declared before it",
                code="qiec-program",
            )
        return latents

    def _declare_parameter(
        self: _Elaborator,
        name: str,
        type_: TypeExpr,
        role: ParameterRole,
        scope: _Scope,
        state: _ProgramState,
        node: object,
        axes: tuple[str, ...] | None = None,
        *,
        constraint: Literal["nonnegative"] | None = None,
        objects: tuple[str | None, ...] | None = None,
    ) -> Local:
        """Bind one program parameter in the body's scope.

        Parameters
        ----------
        name : str
            The parameter's name.
        type_ : TypeExpr
            Its type.
        role : ParameterRole
            How it is supplied.
        scope : _Scope
            The scope it is bound in; a nested scope binds it in the
            program body's scope beneath it.
        state : _ProgramState
            The program's accumulating state.
        node : object
            The source node the use is reported at.
        axes : tuple[str, ...] | None
            The name of each dimension of a tensor-typed parameter;
            read off the type when absent: an open extent's variable,
            else the one object of the dimension's cardinality, else
            the dimension's position.
        constraint : Literal["nonnegative"] | None
            An additional value restriction retained on the input contract.
        objects : tuple[str | None, ...] | None
            The declared object each dimension ranges over; ``None`` when
            nothing states one.

        Returns
        -------
        Local
            The parameter's local.

        Raises
        ------
        QiecDiagnosticError
            If the name is already a parameter at another type or a
            bound step, or it is a data input or index map that the steps
            of a program run in place read without the draw binding it.
        """
        if role in {"data", "index_map"}:
            for barrier in scope.input_barriers():
                if name not in barrier.allowed:
                    barrier.refuse(name)
        if constraint is not None:
            state.parameter_constraints[name] = constraint
        # An input first read after a use fixed an open extent of its type
        # is bound at the fixed extent, as the inputs bound before are
        # retyped when it is fixed.
        type_ = substitute_type(type_, self._extent_substitution(state))
        if objects is not None:
            state.axis_objects.setdefault(name, objects)
        root = scope
        while root.outer is not None:
            root = root.outer
        existing = root.locals.get(name)
        if existing is not None:
            if existing.type != type_ and not self._unify_types(
                existing.type, type_, scope, state
            ):
                self._fail(
                    node,
                    phrase(
                        f"program input {name!r} is read as ",
                        mention_type(type_),
                        " here but as ",
                        mention_type(existing.type),
                        " elsewhere",
                        self._element_advice(name, type_, existing.type),
                    ),
                    code="qiec-program",
                )
            if (
                role in {"weight", "bias"}
                and name not in self._program_latent_weight_names
            ):
                previous = next(
                    (value for key, value in state.parameters if key == name), None
                )
                if previous not in {"data", role}:
                    self._fail(
                        node,
                        f"learned parameter {name!r} conflicts with an existing {previous or 'step'} binding",
                        code="qiec-program",
                    )
                state.parameters[:] = [
                    (key, role if key == name else value)
                    for key, value in state.parameters
                ]
            elif role == "observation":
                state.parameters[:] = [
                    (key, "observation" if key == name else value)
                    for key, value in state.parameters
                ]
            if scope is not root:
                scope.referenced.add(name)
            return root.locals[name]
        if scope.lookup(name) is not None:
            self._fail(
                node,
                f"{name!r} is bound by a step and cannot also be a program input",
                code="qiec-program",
            )
        local = Local(name=name, type=type_)
        root.locals[name] = local
        state.parameters.append((name, role))
        state.parameter_axes[name] = (
            axes if axes is not None else self._axes_of_type(type_)
        )
        if scope is not root:
            scope.referenced.add(name)
        return local

    def _axes_of_type(self: _Elaborator, type_: TypeExpr) -> tuple[str, ...]:
        """The axis names a tensor type suggests.

        Parameters
        ----------
        type_ : TypeExpr
            The type.

        Returns
        -------
        tuple[str, ...]
            Per dimension: an open extent's variable name, the one
            declared object of the dimension's cardinality when there
            is exactly one, else ``axis<i>``.
        """
        shape = tensor_shape(type_)
        if shape is None:
            return ()
        names: list[str] = []
        for index, size in enumerate(shape[1]):
            if isinstance(size, AxisExtent):
                names.append(axis_name(size))
                continue
            if isinstance(size, IndexVariable):
                names.append(size.name)
                continue
            if isinstance(size, IndexLiteral):
                matching = [
                    name
                    for name, info in self._program_objects.items()
                    if info.extent == size.value or info.real_width == size.value
                ]
                if len(matching) == 1:
                    names.append(matching[0])
                    continue
            names.append(f"axis{index}")
        return tuple(names)

    # ------------------------------------------------------------------
    # steps

    def _elaborate_steps(
        self: _Elaborator,
        steps: Sequence[ProgramStep],
        scope: _Scope,
        state: _ProgramState,
    ) -> None:
        """Elaborate a sequence of steps into the scope's binds.

        Parameters
        ----------
        steps : Sequence[ProgramStep]
            The steps, in order.
        scope : _Scope
            The scope they bind into.
        state : _ProgramState
            The program's accumulating state.

        Raises
        ------
        QiecDiagnosticError
            If a step is of a kind the elaboration does not admit.
        """
        for step in steps:
            if isinstance(step, SampleStep):
                self._elaborate_sample(step, scope, state)
            elif isinstance(step, ObserveStep):
                self._elaborate_observe(step, scope, state)
            elif isinstance(step, LetStep):
                self._elaborate_let(step, scope, state)
            elif isinstance(step, CallStep):
                self._elaborate_call(step, scope, state)
            elif isinstance(step, ScoreStep):
                self._elaborate_score(step, scope, state)
            elif isinstance(step, MarginalizeStep):
                self._elaborate_marginalize(step, scope, state)
            elif isinstance(step, ReturnStep):
                continue
            else:
                self._fail(
                    step,
                    f"program step {step.kind!r} has no QIEC elaboration",
                    code="qiec-program",
                )

    def _bind_static_sizes(
        self: _Elaborator, declaration: ProgramDecl, scope: _Scope
    ) -> None:
        """Bind each static ``Nat`` binder the steps read to the ``Int`` it counts.

        A static size is a number at every instance of the program, so the
        steps may read it as a value; it is bound once, before the first
        step, and every read sees that binding.

        Parameters
        ----------
        declaration : ProgramDecl
            The program.
        scope : _Scope
            The body's scope, which gains one binding per size read.
        """
        for parameter in declaration.binders:
            if not (
                isinstance(parameter, QiecIndexBinder)
                and isinstance(parameter.sort, QiecNatSort)
                and reads_name(declaration, parameter.name)
            ):
                continue
            path = ("programs", declaration.name, "statics", parameter.name)
            self._bind_step(
                scope,
                parameter.name,
                INT,
                Return(
                    value=self._extent_value(
                        self._pinned_sizes.get(
                            parameter.name,
                            IndexVariable(name=parameter.name, sort=NAT),
                        ),
                        scope.context(),
                        path,
                    )
                ),
                parameter,
            )

    def _bind_step(
        self: _Elaborator,
        scope: _Scope,
        name: str | None,
        type_: TypeExpr,
        computation: Computation,
        node: object,
    ) -> Local:
        """Append one bind to a scope.

        Parameters
        ----------
        scope : _Scope
            The scope.
        name : str | None
            The bound name, or ``None`` for a step whose value is unused.
        type_ : TypeExpr
            The bound value's type.
        computation : Computation
            The computation bound.
        node : object
            The source node, for diagnostics.

        Returns
        -------
        Local
            The binder.

        Raises
        ------
        QiecDiagnosticError
            If the name is already bound.
        """
        if name is None:
            binder = self._shared_local("step", type_, scope.context())
        else:
            if scope.lookup(name) is not None:
                self._fail(
                    node,
                    f"variable {name!r} already bound in program",
                    code="qiec-program",
                )
            binder = Local(name=name, type=type_)
            scope.locals[name] = binder
        scope.steps.append((binder, computation))
        return binder

    def _fold_steps(self, scope: _Scope, tail: Computation) -> Computation:
        """Nest a scope's binds around a final computation.

        Parameters
        ----------
        scope : _Scope
            The scope.
        tail : Computation
            What runs after the last step.

        Returns
        -------
        Computation
            The nested binds.
        """
        body = tail
        for binder, computation in reversed(scope.steps):
            body = Bind(binder=binder, first=computation, then=body)
        return body

    def _elaborate_sample(
        self: _Elaborator, step: SampleStep, scope: _Scope, state: _ProgramState
    ) -> None:
        """Elaborate ``let x <- sample Family(args)`` to a ``Random.sample``.

        Parameters
        ----------
        step : SampleStep
            The step.
        scope : _Scope
            The scope.
        state : _ProgramState
            The program's accumulating state.

        Raises
        ------
        QiecDiagnosticError
            If the step destructures a family draw, or its distribution
            cannot be elaborated.
        """
        if step.morphism in self._program_declarations:
            self._elaborate_program_draw(step, scope, state)
            return
        if len(step.vars) != 1:
            self._fail(
                step,
                "a sample step destructures the value of a program; a family "
                "draw binds one name",
                code="qiec-program",
            )
        name = step.vars[0]
        state.current_site_cell[0] = name
        distribution = self._step_distribution(step, scope, state, name)
        self._bind_sample(step, name, distribution, scope, state)

    def _bind_sample(
        self: _Elaborator,
        step: SampleStep,
        name: str,
        distribution: DistributionValue,
        scope: _Scope,
        state: _ProgramState,
    ) -> None:
        """Bind a checked law at the draw's outward Random address.

        Parameters
        ----------
        step : SampleStep
            Source of the outward address.
        name : str
            Binder and site label.
        distribution : DistributionValue
            The checked law at the site.
        scope : _Scope
            The scope receiving the draw.
        state : _ProgramState
            The program's Random instance and accumulating site records.
        """
        sampled = self._sampled_type(distribution)
        state.uses_random_cell[0] = True
        request = self._sample_request(
            state.random, name, sampled, distribution, step, state
        )
        from quivers.qiec._distribution_axes import distribution_axes

        batch_axes, event_axes = distribution_axes(
            distribution, families=self.distribution_families
        )
        self._record_draw(step, name, "sample", distribution, state)
        state.sites.append(
            ProgramSite(
                name=name,
                kind="sample",
                family=distribution.name,
                batch=batch_axes,
                event=event_axes,
            )
        )
        local = self._read_draw(
            scope,
            name,
            sampled,
            Perform(request=request),
            step,
            ("programs", state.declaration.name, "sites", name, "reading"),
            distribution,
        )
        plate = distribution.plate
        if len(plate.batch) == len(plate.event) == 1:
            row, column = plate.batch[0], plate.event[0]
            if all(
                axis.name in self._program_objects
                and self._program_objects[axis.name].finite
                for axis in (row, column)
            ):
                arrow = _FiniteArrow(
                    self._arrow_endpoint(row), self._arrow_endpoint(column)
                )
                if local.type == arrow.tensor:
                    state.arrows[name] = (local, arrow)

    def _draw_reading_of(
        self: _Elaborator,
        step: SampleStep | ObserveStep | MarginalizeStep,
        scope: _Scope,
        distribution: DistributionValue,
    ) -> DrawReading | None:
        """The conversion reading a step's draw at the object naming its values.

        A kernel's draw is read at the kernel's codomain (`draw_reading`),
        and a class at the finite type its classes are named by
        (`_class_element`).

        Parameters
        ----------
        step : SampleStep | ObserveStep | MarginalizeStep
            The step.
        scope : _Scope
            The scope, in which a law bound by name shadows a morphism.

        Returns
        -------
        DrawReading | None
            The reading (`draw_reading`), or ``None`` when the step draws
            through no declared kernel or its family's values are the
            codomain's own.
        """
        if self._draws_law(step, scope):
            return None
        element = self._class_element(step, distribution, scope)
        if element is not None:
            return class_reading(
                _element_type(self._sampled_type(distribution)), element
            )
        morphism = self._program_morphisms.get(step.morphism)
        if morphism is None or not isinstance(morphism.codomain, TypeName):
            return None
        record = self._kernel_family(morphism)
        info = self._program_objects.get(morphism.codomain.name)
        if record is None or info is None:
            return None
        return draw_reading(record, info)

    def _observed_type(
        self: _Elaborator,
        step: ObserveStep,
        distribution: DistributionValue,
        scope: _Scope,
    ) -> TypeExpr:
        """The type of the datum an observation reads.

        Parameters
        ----------
        step : ObserveStep
            The observation.
        distribution : DistributionValue
            The law it is scored under.
        scope : _Scope
            The scope.

        Returns
        -------
        TypeExpr
            The type of the law's draws, read at the object naming their
            values.
        """
        sampled = self._sampled_type(distribution)
        reading = self._draw_reading_of(step, scope, distribution)
        return sampled if reading is None else with_element(sampled, reading.element)

    def _class_support(
        self: _Elaborator, step: SampleStep | ObserveStep | MarginalizeStep
    ) -> tuple[str, TypeExpr] | None:
        """The object a step names the classes of its draw by.

        Parameters
        ----------
        step : SampleStep | ObserveStep | MarginalizeStep
            A step that draws from a class family.

        Returns
        -------
        tuple[str, TypeExpr] | None
            The object as written and the type of its elements: the support
            a ``marginalize`` step annotates, else the finite codomain of
            the kernel drawn through. ``None`` when the step names neither.
        """
        named: ObjectExpr | None = None
        if isinstance(step, MarginalizeStep):
            named = step.index
        if named is None:
            morphism = self._program_morphisms.get(step.morphism)
            named = None if morphism is None else morphism.codomain
        if named is None:
            return None
        info = _object_expr_info(named, self._program_objects)
        if info is None or info.coordinates is not None:
            return None
        element = self._object_element(info, step)
        return None if element is None else (object_text(named), element)

    def _class_axis(
        self: _Elaborator,
        record: DistributionFamily,
        arguments: Sequence[tuple[str, Value]],
        scope: _Scope,
        node: object,
    ) -> IndexTerm | None:
        """The axis of a class family's parameter that weighs its classes.

        Parameters
        ----------
        record : DistributionFamily
            The family.
        arguments : Sequence[tuple[str, Value]]
            The lowered arguments.
        scope : _Scope
            The scope they are read in.
        node : object
            The source node.

        Returns
        -------
        IndexTerm | None
            The last axis of the parameter the family's record counts
            classes by, or ``None`` for a family that draws no class.
        """
        for name, value in arguments:
            if name not in record.class_count:
                continue
            shape = tensor_shape(self._value_type(value, scope.context(), node))
            if shape is not None and shape[1]:
                return shape[1][-1]
        return None

    def _class_element(
        self: _Elaborator,
        step: SampleStep | ObserveStep | MarginalizeStep,
        distribution: DistributionValue,
        scope: _Scope,
    ) -> TypeExpr | None:
        """The finite type whose elements a step's draw of a class is one of.

        The type is that of the object the step names the classes by
        (`_class_support`), else the finite type that names the class axis
        of the family's parameter, else ``Fin K`` for its ``K`` entries.

        Parameters
        ----------
        step : SampleStep | ObserveStep | MarginalizeStep
            The step.
        distribution : DistributionValue
            The law it draws from.
        scope : _Scope
            The scope its parameters are read in.

        Returns
        -------
        TypeExpr | None
            The type, or ``None`` for a family that draws no class.
        """
        record = self.distribution_families[distribution.name]
        if not record.class_count:
            return None
        support = self._class_support(step)
        if support is not None:
            return support[1]
        axis = self._class_axis(record, distribution.arguments, scope, step)
        if isinstance(axis, AxisExtent | AbstractAxisExtent):
            return axis.axis
        return _element_type(self._sampled_type(distribution))

    def _element_advice(
        self: _Elaborator, name: str, read: TypeExpr, elsewhere: TypeExpr
    ) -> Phrase:
        """Say how to give one type to a name read as a number and as an element.

        Parameters
        ----------
        name : str
            The program input.
        read : TypeExpr
            The type it is read at.
        elsewhere : TypeExpr
            The type it has.

        Returns
        -------
        Phrase
            The advice, empty unless one of the types holds integers and
            the other elements of a finite type.
        """
        elements = _element_type(read), _element_type(elsewhere)
        finite = [type_ for type_ in elements if type_ != INT]
        if INT not in elements or not finite or self._element_count(finite[0]) is None:
            return phrase()
        return phrase(
            f"; an integer is not an element of a finite type, so declare {name!r} at ",
            mention_type(finite[0]),
            ", or convert its positions with `from_int[",
            mention_type(finite[0]),
            f"]({name})`",
        )

    def _size_classes(
        self: _Elaborator,
        record: DistributionFamily,
        arguments: list[tuple[str, Value]],
        plate: PlateShape,
        step: SampleStep | ObserveStep | MarginalizeStep,
        scope: _Scope,
        state: _ProgramState,
    ) -> tuple[list[tuple[str, Value]], PlateShape]:
        """Hold a draw to one class per element of the object naming them.

        Parameters
        ----------
        record : DistributionFamily
            The family.
        arguments : list[tuple[str, Value]]
            The lowered arguments, whose class axis, when only data would
            size it, takes the object's size.
        plate : PlateShape
            The distribution's plate.
        step : SampleStep | ObserveStep | MarginalizeStep
            The step.
        scope : _Scope
            The scope.
        state : _ProgramState
            The program's accumulating state.

        Returns
        -------
        tuple[list[tuple[str, Value]], PlateShape]
            The arguments and plate at every extent fixed so far.

        Raises
        ------
        QiecDiagnosticError
            At the step, if the object and the class axis differ in size.
        """
        axis = self._class_axis(record, arguments, scope, step)
        support = None if axis is None else self._class_support(step)
        if axis is None or support is None:
            return arguments, plate
        name, element = support
        if isinstance(axis, AxisExtent | AbstractAxisExtent) and axis.axis != element:
            self._fail(
                step,
                phrase(
                    f"{record.name!r} draws classes over ",
                    mention_static(axis.axis),
                    f", but {name!r} names elements of ",
                    mention_static(element),
                ),
                code="qiec-program",
            )
        size = self._element_count(element)
        assert size is not None, "the elements of an object of classes are counted"
        classes = _size_of(axis)
        if self._unify_extents([(classes, size)], scope, state):
            return self._at_solved_extents(arguments, plate, state)
        self._fail(
            step,
            phrase(
                f"{record.name!r} draws one of ",
                mention_size(self._resolved_extent(classes, state)),
                f" classes here, and {name!r}, which names them, has ",
                mention_size(self._resolved_extent(size, state)),
                " elements",
            ),
            code="qiec-program",
        )

    def _read_draw(
        self: _Elaborator,
        scope: _Scope,
        name: str,
        sampled: TypeExpr,
        computation: Computation,
        step: SampleStep | MarginalizeStep,
        path: tuple[str | int, ...],
        distribution: DistributionValue,
    ) -> Local:
        """Bind a step's draw, read at its kernel's codomain, to its name.

        The draw is performed at the family's own type, which is the type
        of the site a run supplies or a trace records. When the kernel's
        family is read at its codomain by a conversion
        (`_draw_reading_of`), the draw is bound unnamed and the name is
        bound to the value converted.

        Parameters
        ----------
        scope : _Scope
            The scope receiving the bindings.
        name : str
            The name the step binds.
        sampled : TypeExpr
            The family's sample type.
        computation : Computation
            The draw.
        step : SampleStep | MarginalizeStep
            The step.
        path : tuple[str | int, ...]
            The structural path of the conversion.
        distribution : DistributionValue
            The law drawn from.

        Returns
        -------
        Local
            The binder of the name.
        """
        reading = self._draw_reading_of(step, scope, distribution)
        if reading is None:
            return self._bind_step(scope, name, sampled, computation, step)
        drawn = self._bind_step(scope, None, sampled, computation, step)
        value, value_type = read_drawn(
            self, reading, Var(local=drawn), sampled, step, path
        )
        return self._bind_step(scope, name, value_type, Return(value=value), step)

    def _elaborate_program_draw(
        self: _Elaborator, step: SampleStep, scope: _Scope, state: _ProgramState
    ) -> None:
        """Elaborate ``let x <- program sub[statics](values)`` in place.

        The program's steps join this program's under names of its own:
        each local ``z`` of ``sub`` becomes ``x$z``, the name ``sub``
        returns becomes ``x`` itself, and a pattern ``(u, v)`` takes the
        returned names positionally, as
        [`instantiate_program`][quivers.dsl.program_templates.instantiate_program]
        states. Static object, morphism, and index actuals specialize
        the callee; runtime actuals supply its typed values. Each list
        is checked independently, and every draw of a program contributes
        its own sites.

        Parameters
        ----------
        step : SampleStep
            The draw.
        scope : _Scope
            The scope.
        state : _ProgramState
            The program's accumulating state.

        Raises
        ------
        QiecDiagnosticError
            If the arguments do not fit the program's parameters, or the
            pattern's arity is not what it returns.
        """
        self._inline_program(
            step.morphism,
            step.vars,
            step.args or (),
            step,
            scope,
            state,
            static_arguments=step.static_args,
            labels=step.bindings,
        )

    def _specialize_program_indices(
        self: _Elaborator,
        template: ProgramDecl,
        bindings: TemplateBindings,
        node: SampleStep | CallStep,
        prefix: str,
    ) -> tuple[TemplateBindings, tuple[str, ...]]:
        """Give a supplied natural extent an object name inside an inlined body.

        The name of an object stands for itself; any other
        size is read by :meth:`_static_extent` and named afresh. The body
        writes a ``FinSet`` parameter as a size too, ``Fin K``, so the
        parameter's object is one there when it has an extent, and a finite
        type, which has none, is written as its number of values, or named
        afresh when the number is known only where a module is given. A
        nested draw passes a size on under the name introduced for it. The
        nested body's types write the size that name was introduced for,
        whether the parameter it fills is a ``Nat`` or a ``FinSet``.

        Parameters
        ----------
        template : ProgramDecl
            Program whose Nat binders are instantiated.
        bindings : TemplateBindings
            Capture-avoiding static and runtime argument substitutions.
        node : SampleStep | CallStep
            The draw, for the location of a refusal.
        prefix : str
            Invocation identity used to freshen local axis names.

        Returns
        -------
        tuple[TemplateBindings, tuple[str, ...]]
            Substitution extended with static axes and their introduced names.

        Raises
        ------
        QiecDiagnosticError
            If a size argument is not a size here.
        """
        objects = dict(bindings.objects)
        statics = dict(bindings.statics)
        introduced: list[str] = []
        for parameter in template.type_params or ():
            if not isinstance(parameter, ObjectParam) or parameter.universe != "FinSet":
                continue
            argument = objects[parameter.name]
            info = self._program_objects.get(argument)
            if info is not None and info.extent is not None:
                if argument in self._introduced_sizes:
                    statics[parameter.name] = self._introduced_sizes[argument]
                continue
            size = self._axis(argument, node).size
            if isinstance(size, IndexLiteral) and isinstance(size.value, int):
                statics[parameter.name] = QiecIndexLiteral(value=size.value)
                continue
            name = f"__qvr_static${template.name}${prefix}${parameter.name}"
            self._program_objects[name] = ObjectInfo(extent=size, finite=True)
            statics[parameter.name] = QiecTypeName(name=name)
            introduced.append(name)
        for parameter in template.binders:
            if not isinstance(parameter, QiecIndexBinder) or not isinstance(
                parameter.sort, QiecNatSort
            ):
                continue
            argument = bindings.statics[parameter.name]
            if (
                isinstance(argument, QiecTypeName)
                and argument.name in self._program_objects
            ):
                objects[parameter.name] = argument.name
                statics[parameter.name] = self._introduced_sizes.get(
                    argument.name, argument
                )
                continue
            size = self._static_extent(argument)
            spelled = size if isinstance(size, int) else render_static(size)
            name = f"__qvr_static${template.name}${prefix}${parameter.name}${spelled}"
            self._program_objects[name] = ObjectInfo(extent=size, finite=True)
            self._introduced_sizes[name] = argument
            objects[parameter.name] = name
            introduced.append(name)
        return bindings.with_(objects=objects, statics=statics), tuple(introduced)

    def _static_extent(
        self: _Elaborator, argument: QiecStaticArgument
    ) -> int | IndexTerm:
        """The extent a static size argument gives an index binder here.

        A literal is its value and a name its finite object's extent, which
        for a static binder of the enclosing program is the binder itself,
        so a sum or product of them is the size sum or product of their
        extents: a number when every extent is one, an index term over the
        enclosing program's static extents otherwise.

        Parameters
        ----------
        argument : QiecStaticArgument
            A size argument the application admitted at an index binder.

        Returns
        -------
        int or IndexTerm
            The extent.

        Raises
        ------
        QiecDiagnosticError
            If the argument is not size syntax, or a name in it is not a
            finite object or static extent of this program.
        """
        try:
            term = static_as_index(argument)
        except StaticIndexError as error:
            self._fail(argument, str(error), code="qiec-program")
        return self._index_extent(term)

    def _index_extent(self: _Elaborator, term: QiecIndexExpr) -> int | IndexTerm:
        """The extent an index term built from sizes denotes here.

        Parameters
        ----------
        term : QiecIndexExpr
            A literal, a name, or a ``nat_add`` or ``nat_mul`` of such
            terms.

        Returns
        -------
        int or IndexTerm
            The extent.

        Raises
        ------
        QiecDiagnosticError
            If a name is not a finite object or static extent of this
            program, or the term applies another index constructor.
        """
        if isinstance(term, QiecIndexLiteral):
            return term.value
        if isinstance(term, QiecIndexName):
            info = self._program_objects.get(term.name)
            if info is None or not info.finite or info.extent is None:
                self._fail(
                    term,
                    f"`{term.name}` is not a size here: a static size is a number, a "
                    "finite object, a static extent of the program, or a sum or "
                    "product of them",
                    code="qiec-program",
                )
            return info.extent
        if (
            isinstance(term, QiecIndexApplication)
            and term.constructor in ("nat_add", "nat_mul")
            and len(term.arguments) == 2
        ):
            left, right = (self._index_extent(item) for item in term.arguments)
            if isinstance(left, int) and isinstance(right, int):
                return left + right if term.constructor == "nat_add" else left * right
            operands = tuple(
                IndexLiteral(value=item, sort=NAT) if isinstance(item, int) else item
                for item in (left, right)
            )
            return (
                add_indices(*operands)
                if term.constructor == "nat_add"
                else multiply_indices(*operands)
            )
        self._fail(
            term,
            "a static size is a literal, a name, or a sum or product of them",
            code="qiec-program",
        )

    def _inline_program(
        self: _Elaborator,
        name: str,
        binders: tuple[str, ...],
        arguments: tuple[DrawArg, ...],
        node: SampleStep | CallStep,
        scope: _Scope,
        state: _ProgramState,
        *,
        static_arguments: tuple[QiecStaticArgument, ...] = (),
        labels: tuple[ApplyBinding, ...] = (),
    ) -> None:
        """Elaborate a program's steps in this program under a pattern.

        The steps read this program only through the substitution: the
        arguments, the names and numbers the draw binds the program's
        input labels to, and the program's own locals under names of
        this program. An input barrier on the scope refuses any other
        read of one of this program's names, and any new data input,
        while the steps elaborate.

        Parameters
        ----------
        name : str
            The program drawn from.
        binders : tuple[str, ...]
            The draw's pattern.
        arguments : tuple[DrawArg, ...]
            Runtime actuals, checked against the declared value parameters.
        static_arguments : tuple[QiecStaticArgument, ...]
            Static actuals in the authored telescope's order.
        labels : tuple[ApplyBinding, ...]
            The draw's bindings of the program's input labels.
        node : SampleStep | CallStep
            The source step, for diagnostics.
        scope : _Scope
            The scope.
        state : _ProgramState
            The program's accumulating state.

        Raises
        ------
        QiecDiagnosticError
            If the arguments do not fit the program's parameters, the
            pattern's arity is not what it returns, a binding names no
            input label of the program, or the program reads an input
            label the draw does not bind.
        """
        template = self._program_declarations[name]
        bound = {
            local.name: LetExprVar(name=local.name) for local in scope.context().locals
        }
        try:
            bindings = template_bindings(
                template,
                arguments,
                bound,
                static_arguments=static_arguments,
                labels=labels,
            )
        except TemplateError as error:
            self._fail(node, error.message, code="qiec-program")
        expected_objects = dict(self._program_objects)
        passed: dict[str, ObjectInfo] = {}
        for parameter in template.type_params or ():
            if not isinstance(parameter, ObjectParam):
                continue
            argument = bindings.objects[parameter.name]
            actual = self._program_objects.get(argument)
            typed = (
                self._names_value_type(argument)
                if actual is None
                else actual.declared_type is not None
            )
            if actual is None and not typed:
                self._fail(
                    node,
                    f"object {argument!r} passed as {parameter.name!r} of program "
                    f"{name!r} is not declared",
                    code="qiec-program",
                )
            if actual is None or (typed and parameter.universe == "FinSet"):
                # A type is a finite set exactly when an axis ranges over it.
                actual = (
                    ObjectInfo(
                        extent=self._axis(argument, node).size,
                        finite=True,
                        elements=(
                            QiecTypeName(name=argument)
                            if actual is None
                            else actual.declared_type
                        ),
                    )
                    if parameter.universe == "FinSet"
                    else ObjectInfo(declared_type=QiecTypeName(name=argument))
                )
            passed[parameter.name] = actual
            if (
                parameter.universe == "FinSet"
                and not actual.finite
                or parameter.universe == "Space"
                and actual.finite
            ):
                self._fail(
                    node,
                    f"static object parameter {parameter.name!r} requires {parameter.universe}",
                    code="qiec-program",
                )
            expected_objects[parameter.name] = actual
        indices = {
            binder.name
            for binder in template.binders
            if isinstance(binder, QiecIndexBinder)
        }
        for formal, argument in bindings.statics.items():
            if (
                isinstance(argument, QiecTypeName)
                and argument.name in self._program_objects
            ):
                expected_objects[formal] = self._program_objects[argument.name]
                continue
            if formal in indices:
                expected_objects[formal] = ObjectInfo(
                    extent=self._static_extent(argument), finite=True
                )
        for parameter in template.type_params or ():
            if not isinstance(parameter, MorphismParam):
                continue
            argument = bindings.morphisms[parameter.name]
            actual = self._program_morphisms.get(
                argument
            ) or self._program_declarations.get(argument)
            if actual is None:
                self._fail(
                    node,
                    f"morphism {argument!r} passed as {parameter.name!r} of program {name!r} is not declared",
                    code="qiec-program",
                )
            for side in ("domain", "codomain"):
                expected = _object_expr_info(getattr(parameter, side), expected_objects)
                received = _object_expr_info(
                    getattr(actual, side), self._program_objects
                )
                if expected is None or received is None or expected != received:
                    self._fail(
                        node,
                        f"morphism parameter {parameter.name!r} has incompatible {side}: {argument!r} does not inhabit its declared Mor type",
                        code="qiec-program",
                    )
        telescope = (*state.static_binders, *state.extents.values())
        static_bindings: dict[str, StaticArgument] = {
            object_name: _extent(info.extent)
            for object_name, info in self._program_objects.items()
            if info.extent is not None
        }
        for formal, info in passed.items():
            if info.extent is not None:
                static_bindings[formal] = _extent(info.extent)
        for parameter in template.binders:
            if not isinstance(
                parameter, QiecIndexBinder | QiecTypeBinder | QiecEffectBinder
            ):
                self._fail(node, "unsupported static binder", code="qiec-program")
            lowered_binder = self._lower_telescope((parameter,))[0]
            static_bindings[parameter.name] = self._lower_static_argument(
                bindings.statics[parameter.name],
                lowered_binder,
                telescope,
                static_bindings,
            )
        checked_values = dict(bindings.values)
        # The objects each argument's axes are over, and the names the
        # parameter's declared type gives them.
        ascribed: list[tuple[str, AxisObjects, tuple[str | None, ...]]] = []
        for parameter, argument in zip(
            runtime_program_parameters(template), arguments, strict=True
        ):
            is_nat = (
                (
                    isinstance(parameter, QiecValueParameter)
                    and isinstance(parameter.type_expr, QiecTypeName)
                    and parameter.type_expr.name == "Nat"
                )
                or isinstance(parameter, ScalarParam)
                and parameter.scalar_kind == "Nat"
            )
            if isinstance(parameter, ScalarParam):
                expected = REAL if parameter.scalar_kind == "Real" else INT
            else:
                expected = (
                    INT
                    if is_nat
                    else self._lower_type(
                        parameter.type_expr, telescope, static_bindings
                    )
                )
            expression = bindings.values[parameter.name]
            if (
                isinstance(argument, DrawArgName)
                and argument.text in self._program_objects
            ):
                self._fail(
                    node,
                    f"object {argument.text!r} is static and cannot fill runtime parameter {parameter.name!r}",
                    code="qiec-program",
                )
            if (
                isinstance(argument, DrawArgName)
                and scope.lookup(argument.text) is None
                and isinstance(expression, LetExprVar)
            ):
                self._declare_parameter(
                    argument.text,
                    expected,
                    "data",
                    scope,
                    state,
                    node,
                    constraint="nonnegative" if is_nat else None,
                )
            if is_nat and isinstance(expression, LetExprVar):
                actual_name = expression.name
                if any(key == actual_name for key, _ in state.parameters):
                    state.parameter_constraints[actual_name] = "nonnegative"
                elif state.parameter_constraints.get(actual_name) != "nonnegative":
                    self._fail(
                        node,
                        f"runtime Nat parameter {parameter.name!r} requires a natural literal "
                        "or a constrained Nat input; the local integer "
                        f"{actual_name!r} has no nonnegative proof",
                        code="qiec-program",
                    )
            if (
                isinstance(argument, DrawArgScalar)
                and expected == INT
                and (isinstance(argument.value, int) or argument.value.is_integer())
            ):
                expression = LetExprLiteral(value=int(argument.value), integral=True)
            if is_nat and isinstance(argument, DrawArgScalar) and argument.value < 0:
                self._fail(
                    node,
                    f"runtime Nat parameter {parameter.name!r} requires a natural number",
                    code="qiec-program",
                )
            value = self._lower_value(
                expression,
                telescope,
                scope.context(),
                static_bindings,
                ("programs", state.declaration.name, "arguments", parameter.name),
                expected=expected,
            )
            actual_type = self._value_type(value, scope.context(), node)
            if actual_type != expected and not self._unify_types(
                actual_type, expected, scope, state
            ):
                self._fail(
                    node,
                    phrase(
                        f"runtime parameter {parameter.name!r} of program {name!r} expects ",
                        mention_type(expected),
                        ", received ",
                        mention_type(actual_type),
                    ),
                    code="qiec-program",
                )
            held = read_objects(self, value, state.axis_objects, node)
            names = (
                self._written_axis_names(parameter.type_expr, expected)
                if isinstance(parameter, QiecValueParameter)
                else None
            ) or (None,) * len(held)
            if isinstance(expression, LetExprVar | LetExprLiteral):
                # Variables and literals already denote one value. Reusing them
                # avoids administrative bindings and preserves lexical identity.
                checked_values[parameter.name] = expression
                if held and isinstance(expression, LetExprVar):
                    ascribed.append((expression.name, held, names))
                continue
            alias = f"{'_'.join(binders)}$argument${parameter.name}"
            while scope.lookup(alias) is not None:
                alias += "$"
            self._bind_step(scope, alias, expected, Return(value=value), node)
            split = tensor_shape(expected)
            if split is not None:
                state.batch_shapes[alias] = tuple(split[1])
            if is_nat:
                state.parameter_constraints[alias] = "nonnegative"
            checked_values[parameter.name] = LetExprVar(name=alias)
            if held:
                ascribed.append((alias, held, names))
        bindings, introduced = self._specialize_program_indices(
            template, bindings.with_(values=checked_values), node, "_".join(binders)
        )
        # A site a share ties to an earlier draw reads the caller's name for
        # that draw: a binding the share declares, not one of the spelling.
        shared = shared_sites(template, self.site_ties(), state.drawn)
        tied = frozenset(shared.values())
        try:
            try:
                from quivers.dsl.program_templates import _is_standalone_application

                preserve_names = (
                    _is_standalone_application(state.declaration)
                    and node in state.declaration.draws
                )
                rename, _ = template_renaming(
                    template,
                    binders,
                    bindings,
                    preserve_names=preserve_names,
                    shared=shared,
                )
                steps = instantiate_tied(
                    template,
                    binders,
                    bindings,
                    self.site_ties(),
                    state.drawn,
                    preserve_names=preserve_names,
                )
            except TemplateError as error:
                self._fail(node, error.message, code="qiec-program")
            try:
                refuse_program_cell_calls(steps, self._program_declarations)
            except StepResolutionError as error:
                self._fail(node, error.detail, code="qiec-program")
            barrier = self._input_barrier(
                template, bindings, node, scope, state, tied=tied
            )
            scope.barriers.append(barrier)
            outside = dict(state.axis_objects)
            state.axis_objects.update(
                parameter_objects(self, ascribed, bindings.objects)
            )
            try:
                self._elaborate_steps(steps, scope, state)
                if template.return_computation is not None:
                    self._bind_drawn_result(
                        template,
                        template.return_computation,
                        binders[0],
                        bindings,
                        rename,
                        scope,
                        state,
                    )
            finally:
                scope.barriers.remove(barrier)
                for name, _, _ in ascribed:
                    state.axis_objects.pop(name, None)
                    if name in outside:
                        state.axis_objects[name] = outside[name]
                # An object introduced for a size is one only inside the body.
                for name, held in state.axis_objects.items():
                    if any(item in introduced for item in held):
                        state.axis_objects[name] = tuple(
                            None if item in introduced else item for item in held
                        )
            self._compare_instance_codomain(
                template,
                written_statics(bindings),
                binders,
                expected_objects,
                node,
                scope,
                state,
            )
        finally:
            for name in introduced:
                self._program_objects.pop(name, None)
                self._introduced_sizes.pop(name, None)

    def _bind_drawn_result(
        self: _Elaborator,
        template: ProgramDecl,
        terminal: QiecComputation,
        binder: str,
        bindings: TemplateBindings,
        rename: Mapping[str, str],
        scope: _Scope,
        state: _ProgramState,
    ) -> None:
        """Bind a drawn program's final computation to the draw's name.

        The computation is lowered over the program's own names, so it reads
        nothing else of the caller's. Each of them then becomes the caller's
        value for it, and each name the computation binds becomes a local of
        the draw, ``x$r``.

        Parameters
        ----------
        template : ProgramDecl
            The program drawn from.
        terminal : QiecComputation
            Its final computation.
        binder : str
            The name the draw binds.
        bindings : TemplateBindings
            What the draw's arguments substitute for the program's parameters.
        rename : Mapping[str, str]
            The caller's name of each name the program binds.
        scope : _Scope
            The caller's scope, after the program's steps.
        state : _ProgramState
            The caller's accumulating state.

        Raises
        ------
        QiecDiagnosticError
            If the kernel rejects the computation, or it performs on an
            instance the caller's row cannot carry.
        """
        telescope = (*state.static_binders, *state.extents.values())
        path = ("programs", state.declaration.name, "result", binder)
        written: dict[str, LetExprNode] = {
            **{name: LetExprVar(name=target) for name, target in rename.items()},
            **bindings.values,
        }
        replacements: dict[Local, Value] = {}
        for name, expression in written.items():
            if (
                isinstance(expression, LetExprVar)
                and scope.reads(expression.name) is None
            ):
                continue
            value = self._lower_value(
                expression, telescope, scope.context(), {}, (*path, name)
            )
            type_ = self._value_type(value, scope.context(), terminal)
            replacements[Local(name=name, type=type_)] = value
        context = CheckContext(locals=tuple(replacements))
        computation = self._lower_computation(
            terminal_at_statics(terminal, written_statics(bindings)),
            telescope,
            context,
            path,
        )
        try:
            checked = infer_computation(computation, self.registry, context)
        except (KernelError, TypeError, ValueError, dx.ValidationError) as error:
            self._fail_kernel(terminal, error)
        self._join_call_row(terminal, template.name, checked, state)
        self._bind_step(
            scope,
            binder,
            checked.result,
            instantiate_locals(
                computation, replacements, f"{binder}{INLINED_SEPARATOR}"
            ),
            terminal,
        )

    def _input_barrier(
        self: _Elaborator,
        template: ProgramDecl,
        bindings: TemplateBindings,
        node: SampleStep | CallStep,
        scope: _Scope,
        state: _ProgramState,
        *,
        tied: frozenset[str] = frozenset(),
    ) -> _InputBarrier:
        """The barrier a draw's instantiated steps elaborate behind.

        Parameters
        ----------
        template : ProgramDecl
            The program drawn from.
        bindings : TemplateBindings
            The draw's substitution: its arguments and its bindings of
            the program's input labels.
        node : SampleStep | CallStep
            The draw.
        scope : _Scope
            The caller's scope at the draw.
        state : _ProgramState
            The caller's state.
        tied : frozenset[str]
            The caller's names of earlier draws that sites of this draw
            read because a ``share`` ties them.

        Returns
        -------
        _InputBarrier
            The barrier: the caller's names, those the substitution
            introduces or a share ties, and the learned parameters the
            module names.

        Raises
        ------
        QiecDiagnosticError
            If the program reads, without binding it, a name the
            substitution also introduces, so that the two would read one
            binding of the caller.
        """

        def refuse(label: str) -> NoReturn:
            self._fail(
                node,
                f"program {template.name!r}, drawn at line {node.line}, reads the "
                f"input label {label!r}, which the draw does not bind; write "
                f"`[{label} = <name>]` on the draw, or `[{label}]` for this "
                f"program's name spelled like it",
                code="qiec-program",
            )

        introduced = {
            name for value in bindings.values.values() for name in free_let_names(value)
        }
        own = program_locals(template) | set(bindings.values)
        for name in sorted(introduced - own):
            # The program reads a name of the spelling an argument or a
            # binding introduces: that read is a label of its own, which
            # the draw leaves unbound.
            if reads_name(template, name):
                refuse(name)
        learned = {
            name
            for name, role in state.parameters
            if role in {"weight", "bias", "table", "kernel-input"}
        }
        return _InputBarrier(
            caller_names=frozenset(local.name for local in scope.context().locals),
            allowed=frozenset(
                introduced | tied | learned | set(self._program_latent_weight_names)
            ),
            refuse=refuse,
        )

    def _sample_request(
        self: _Elaborator,
        instance: NamedEffectInstance,
        label: str,
        sampled: TypeExpr,
        distribution: DistributionValue,
        node: object,
        state: _ProgramState,
    ) -> EffectRequest:
        """Build a ``Random.sample`` request on an instance.

        Parameters
        ----------
        instance : NamedEffectInstance
            The ``Random`` instance addressed.
        label : str
            The site's label.
        sampled : TypeExpr
            The sampled value's type.
        distribution : DistributionValue
            The distribution.
        node : object
            The source node.
        state : _ProgramState
            The program's accumulating state, for the site path.

        Returns
        -------
        EffectRequest
            The request, instantiated at the sampled type.
        """
        random = self._prelude_effect("Random")
        operation = next(item for item in random.operations if item.name == "sample")
        outer = instantiate_telescope(random.telescope, instance.entry.effect.arguments)
        parameter_types, result_type = instantiate_operation(
            operation, (sampled,), outer
        )
        del parameter_types
        path = ("programs", state.declaration.name, "sites", label)
        return EffectRequest(
            instance=instance.entry.instance,
            effect=instance.entry.effect,
            operation=operation.id,
            static_arguments=(sampled,),
            arguments=(
                SiteValue(label=label, result_type=site_type(sampled)),
                distribution,
            ),
            result_type=result_type,
            origin=SiteProvenance(
                origin=_origin_at(self, path, "effect-request", node)
            ),
        )

    def _elaborate_observe(
        self: _Elaborator, step: ObserveStep, scope: _Scope, state: _ProgramState
    ) -> None:
        """Elaborate ``observe y <- Family(args)`` to a scored log density.

        Outside a marginalization scope the density's total goes to the
        canonical ``score`` instance. Inside one it goes to the scope's
        weight instance: as the weight vector over the group axis when
        the observation is plated over it, segmented by the ``via``
        index map when the observation rows map to groups, or as its
        total in an ungrouped scope.

        Parameters
        ----------
        step : ObserveStep
            The step.
        scope : _Scope
            The scope.
        state : _ProgramState
            The program's accumulating state.

        Raises
        ------
        QiecDiagnosticError
            If the step destructures a tuple, uses ``via`` outside a
            grouped scope, or its weights cannot be brought to the
            scope's group axis.
        """
        if len(step.vars) != 1:
            self._fail(
                step,
                "an observe step names one observation; tuple destructuring has "
                "no elaboration",
                code="qiec-program",
            )
        name = step.vars[0]
        group = _enclosing_group(scope)
        via = _index_map_names(step)
        if via is not None and group is None:
            self._fail(
                step,
                f"observation {name!r} names the index map {'*'.join(via)!r} "
                "outside a grouped marginalization",
                code="qiec-program",
            )
        state.current_site_cell[0] = name
        distribution = self._step_distribution(
            step, scope, state, name, via=via, group=group
        )
        from quivers.qiec._distribution_axes import distribution_axes

        entered = scope.lookup(name)
        if entered is not None and self._unify_types(
            entered.type, self._observed_type(step, distribution, scope), scope, state
        ):
            # An entry observed at every position has the type its sequence
            # has, which fixes the extents only its table left open.
            distribution = cast(
                DistributionValue,
                substitute_value(distribution, self._extent_substitution(state)),
            )
        batch_axes, event_axes = distribution_axes(
            distribution, families=self.distribution_families
        )
        reading = self._draw_reading_of(step, scope, distribution)
        observed_type = self._observed_type(step, distribution, scope)
        if state.markov_row_cell[0] is not None and name == state.markov_entry_cell[0]:
            # The row of a marginalized chain's cell scores the entry it
            # reads as the observation its next state emits.
            entry = scope.lookup(name)
            assert entry is not None
            if entry.type != observed_type:
                self._fail(
                    step,
                    phrase(
                        f"the cell observes its entry {name!r} of type ",
                        mention_static(entry.type),
                        " from a family over ",
                        mention_static(observed_type),
                    ),
                    code="qiec-program",
                )
            observed = entry
        else:
            observed = self._declare_parameter(
                name,
                observed_type,
                "observation",
                scope,
                state,
                step,
                axes=tuple(axis.name for axis in (*batch_axes, *event_axes)),
                objects=state.axis_objects.get(name),
            )
        self._record_draw(step, name, "observe", distribution, state)
        state.sites.append(
            ProgramSite(
                name=name,
                kind="observe",
                family=distribution.name,
                batch=batch_axes,
                event=event_axes,
            )
        )
        from quivers.dsl._observation_lowering import recorded_density

        path = ("programs", state.declaration.name, "sites", name, "reading")
        point: Value = Var(local=observed)
        indicator: Value | None = None
        if reading is not None:
            point, indicator = observed_point(
                self, reading, point, observed_type, step, path
            )
        scored = distribution
        if group is None and (
            any(entry.key in EVENT_OPTIONS for entry in step.options)
            or self._weighs_entries(step, scope, distribution)
        ):
            scored = self._entrywise(distribution, scope, step)
            batch_axes, event_axes = distribution_axes(
                scored, families=self.distribution_families
            )
        density: Value = recorded_density(
            self,
            scored,
            point,
            step,
            scope,
            state,
            families=self.distribution_families,
        )
        if indicator is not None:
            # The pushforward along the embedding: the family's density at
            # the preimage, and none off the image.
            extents = tuple(axis.size for axis in batch_axes)
            density = self._primitive(
                "add_weight",
                (
                    density,
                    indicator_weight(
                        self,
                        indicator,
                        with_element(observed_type, REAL),
                        extents,
                        step,
                        path,
                    ),
                ),
                step,
                (*path, "density"),
                extents or None,
            )
        density = self._weighted_observation(
            density, PlateShape(batch=batch_axes, event=event_axes), step, scope, state
        )
        weight_scope = _weight_scope(scope)
        if weight_scope is None:
            self._add_score(state.score, WeightSum(value=density), scope, state, step)
            return
        assert weight_scope.weight_type_cell[0] is not None
        if weight_scope.group is None:
            weight: Value = WeightSum(value=density)
        else:
            batch = distribution.plate.batch
            if via is not None:
                if len(batch) != 1:
                    self._fail(
                        step,
                        f"observation {name!r} is grouped by {'*'.join(via)!r} "
                        "but is not plated over one row axis",
                        code="qiec-program",
                    )
                index_map = self._index_map(
                    via, batch[0].size, batch[0].name, weight_scope, scope, state, step
                )
                weight = SegmentSum(
                    value=density,
                    index=index_map,
                    groups=weight_scope.group.size,
                    result_type=tensor_type(LOG_WEIGHT, (weight_scope.group.size,)),
                )
            elif not batch and weight_scope.latent is not None:
                raise _JointWeight(weight_scope.latent)
            elif not batch:
                weight = density
            else:
                self._refuse_other_plate(step, batch, weight_scope)
                weight = density
        assert weight_scope.weight_instance_cell[0] is not None
        self._add_weight(
            weight_scope.weight_instance_cell[0], weight, scope, state, step
        )

    def _refuse_other_plate(
        self: _Elaborator,
        step: ObserveStep,
        batch: tuple[PlateAxis, ...],
        block: _Scope,
    ) -> None:
        """Refuse an observation with no index map whose rows are no group's.

        Parameters
        ----------
        step : ObserveStep
            The observation.
        batch : tuple[PlateAxis, ...]
            The axes of its rows, at least one.
        block : _Scope
            The scope of the grouped marginalization it is inside.

        Raises
        ------
        QiecDiagnosticError
            If its plate is not the grouping object.
        """
        if (
            len(batch) == 1
            and step.index is not None
            and block.grouping is not None
            and reads_by_identity(step.index, block.grouping, self._nominal_factors_of)
        ):
            return
        self._fail(
            step,
            identity_refusal(
                step.vars[0],
                object_text(step.index)
                if step.index is not None
                else " * ".join(axis.name for axis in batch),
                block.grouping_text,
            ),
            code="qiec-program",
        )

    def _weighs_entries(
        self: _Elaborator,
        step: ObserveStep,
        scope: _Scope,
        distribution: DistributionValue,
    ) -> bool:
        """Whether an observation's weights have an axis for each of its entries.

        Parameters
        ----------
        step : ObserveStep
            The observation.
        scope : _Scope
            The bindings its weights may name.
        distribution : DistributionValue
            Its distribution.

        Returns
        -------
        bool
            Whether the weights name a tensor with more axes than the
            observation has rows for.
        """
        for entry in step.options:
            if entry.key != "weights" or not isinstance(entry.value, OptionName):
                continue
            local = scope.lookup(entry.value.value)
            shape = None if local is None else tensor_shape(local.type)
            if shape is not None:
                return len(shape[1]) > len(distribution.plate.batch)
        return False

    def _entrywise(
        self: _Elaborator,
        distribution: DistributionValue,
        scope: _Scope,
        node: object,
    ) -> DistributionValue:
        """A distribution with every independent axis of its draw a batch axis.

        A clause's axes past the event rank of its family are axes of
        independent entries, whichever of them the site holds as its event.

        Parameters
        ----------
        distribution : DistributionValue
            The distribution.
        scope : _Scope
            The scope it is read in.
        node : object
            The source node.

        Returns
        -------
        DistributionValue
            The same law with one density for each entry; the distribution
            itself when its rows are its entries, or when it is built from
            another law, which holds the entries of its event together.
        """
        record = self.distribution_families[distribution.name]
        plate = distribution.plate
        count = len(plate.event) - record.event_rank
        if record.compositional or count <= 0:
            return distribution
        entrywise = distribution.with_(
            plate=PlateShape(
                batch=(*plate.batch, *plate.event[:count]), event=plate.event[count:]
            )
        )
        return entrywise.with_(result_type=self._plated_type(entrywise, scope, node))

    def _weighted_observation(
        self: _Elaborator,
        density: Value,
        plate: PlateShape,
        step: ObserveStep,
        scope: _Scope,
        state: _ProgramState,
    ) -> Value:
        """Validate and scale observation densities before reducing their batch.

        Parameters
        ----------
        density : Value
            The unreduced observation log density.
        plate : PlateShape
            Its independent batch and joint event axes.
        step : ObserveStep
            The source observation carrying an optional weights option.
        scope : _Scope
            The lexical bindings the weight may read.
        state : _ProgramState
            The program's accumulating input contract.

        Returns
        -------
        Value
            The density scaled by validated weights, or the original density.

        Raises
        ------
        QiecDiagnosticError
            If the option is malformed or its type or shape is incompatible.
        """
        entries = tuple(entry for entry in step.options if entry.key == "weights")
        if not entries:
            return density
        if len(entries) != 1:
            self._fail(
                step, "an observation has one weights option", code="qiec-program"
            )
        option = entries[0].value
        dimensions = tuple(axis.size for axis in plate.batch)
        expected = tensor_type(REAL, dimensions) if dimensions else REAL
        if isinstance(option, OptionNumber):
            if not math.isfinite(option.value) or option.value < 0:
                self._fail(
                    step,
                    "observation weights must be finite and nonnegative",
                    code="qiec-program",
                )
            weight: Value = _literal(option.value, False)
            weight_shape: tuple[IndexTerm, ...] | None = None
        elif isinstance(option, OptionName) and option.value not in {"true", "false"}:
            local = scope.lookup(option.value)
            if local is None:
                static_names = {
                    str(parameter.name)
                    for parameter in static_program_parameters(state.declaration)
                }
                if (
                    option.value in self._program_objects
                    or option.value in static_names
                ):
                    self._fail(
                        step,
                        f"observation weights require a runtime value; {option.value!r} is static",
                        code="qiec-program",
                    )
                local = self._declare_parameter(
                    option.value,
                    self._pinned_types.get(option.value, expected),
                    "data",
                    scope,
                    state,
                    step,
                    axes=tuple(axis.name for axis in plate.batch),
                    objects=plate_objects(self, plate.batch),
                )
            weight = Var(local=local)
            actual = local.type
            held = state.axis_objects.get(option.value, (None,) * len(dimensions))
            if actual != REAL and (
                actual != expected
                or not joinable(held, plate_objects(self, plate.batch))
            ):
                self._fail(
                    step,
                    phrase(
                        f"observation weights {option.value!r} must be Real or ",
                        mention_type(expected),
                        ", got ",
                        mention_type(actual),
                    ),
                    code="qiec-program",
                )
            weight_shape = dimensions if actual != REAL else None
        else:
            self._fail(
                step,
                "observation weights require a numeric literal or a value name",
                code="qiec-program",
            )
        path = ("programs", state.declaration.name, "sites", step.vars[0], "weights")
        checked = self._primitive(
            "observation_weight", (weight,), step, (*path, "validate"), weight_shape
        )
        return self._primitive(
            "scale_weight",
            (checked, density),
            step,
            (*path, "scale"),
            dimensions or None,
        )

    def _add_score(
        self: _Elaborator,
        instance: NamedEffectInstance,
        weight: Value,
        scope: _Scope,
        state: _ProgramState,
        node: object,
    ) -> None:
        """Append a ``Score.add`` of a weight to a scope.

        Parameters
        ----------
        instance : NamedEffectInstance
            The ``Score`` instance.
        weight : Value
            The ``LogWeight`` added.
        scope : _Scope
            The scope.
        state : _ProgramState
            The program's accumulating state.
        node : object
            The source node.
        """
        state.uses_score_cell[0] = True
        score = self._prelude_effect("Score")
        operation = next(item for item in score.operations if item.name == "add")
        request = EffectRequest(
            instance=instance.entry.instance,
            effect=instance.entry.effect,
            operation=operation.id,
            static_arguments=(),
            arguments=(weight,),
            result_type=UNIT,
            origin=SiteProvenance(
                origin=_origin_at(
                    self,
                    ("programs", state.declaration.name, "scores", len(scope.steps)),
                    "effect-request",
                    node,
                )
            ),
        )
        self._bind_step(scope, None, UNIT, Perform(request=request), node)

    def _add_weight(
        self: _Elaborator,
        instance: NamedEffectInstance,
        weight: Value,
        scope: _Scope,
        state: _ProgramState,
        node: object,
    ) -> None:
        """Append a ``Weight.add`` of a weight to a marginalization scope.

        Parameters
        ----------
        instance : NamedEffectInstance
            The scope's ``Weight`` instance.
        weight : Value
            The weight added, of the instance's weight type.
        scope : _Scope
            The scope.
        state : _ProgramState
            The program's accumulating state.
        node : object
            The source node.
        """
        weight_effect = self._prelude_effect("Weight")
        operation = next(
            item for item in weight_effect.operations if item.name == "add"
        )
        outer = instantiate_telescope(
            weight_effect.telescope, instance.entry.effect.arguments
        )
        _parameter_types, result_type = instantiate_operation(operation, (), outer)
        request = EffectRequest(
            instance=instance.entry.instance,
            effect=instance.entry.effect,
            operation=operation.id,
            static_arguments=(),
            arguments=(weight,),
            result_type=result_type,
            origin=SiteProvenance(
                origin=_origin_at(
                    self,
                    ("programs", state.declaration.name, "weights", len(scope.steps)),
                    "effect-request",
                    node,
                )
            ),
        )
        self._bind_step(scope, None, UNIT, Perform(request=request), node)
        owner = _weight_scope(scope)
        assert owner is not None
        owner.weights_added_cell[0] = True

    def _elaborate_let(
        self: _Elaborator, step: LetStep, scope: _Scope, state: _ProgramState
    ) -> None:
        """Elaborate ``let name = expr`` to a pure binding.

        Parameters
        ----------
        step : LetStep
            The step.
        scope : _Scope
            The scope.
        state : _ProgramState
            The program's accumulating state.
        """
        if isinstance(step.value, LetExprLambda):
            if scope.lookup(step.name) is not None or step.name in self._lambda_macros:
                self._fail(
                    step,
                    f"variable {step.name!r} already bound in program",
                    code="qiec-program",
                )
            # A program let of a lambda is a function value, as in a define:
            # its body resolves in the lambda environment of the let, and a
            # local of its name bound after the let shadows it. The macro is
            # keyed by the identity of the one lambda object stored.
            function = step.value
            self._lambda_macro_scopes[id(function)] = (
                dict(self._lambda_macros),
                len(scope.context().locals),
            )
            self._lambda_macros[step.name] = function
            return
        if (
            isinstance(step.value, LetExprCall)
            and step.value.func == "outcome_law"
            and not step.value.arg_names
            and step.value.func not in self.computation_signatures
        ):
            if len(step.value.args) != 1:
                self._fail(
                    step.value,
                    "outcome_law takes one weighted row list",
                    code=OUTCOME_CODE,
                )
            (argument,) = step.value.args
            rows = self._let_value(argument, scope, state, step)
            rows_type = self._value_type(rows, scope.context(), argument)
            result, computation = elaborate_outcome_law(
                self, step.value, rows, rows_type
            )
            self._bind_step(scope, step.name, result, computation, step)
            return
        deduction = self._parse_call(step.value, step)
        if deduction is not None:
            call = self._deduction_call(deduction, scope, state, step)
            if deduction.typed_outcome_key:
                rows = self._bind_step(scope, None, call.result_type, call, step)
                name = member_name(
                    deduction.deduction, deduction.outcome_key, "key_outcomes"
                )
                signature = self.computation_signatures[name]
                call = Call(
                    callee=signature.id,
                    name=signature.name,
                    static_arguments=(),
                    arguments=(
                        Var(local=rows),
                        LiteralValue(value=deduction.normalize_outcomes, type=BOOL),
                    ),
                    result_type=signature.result,
                    effects=signature.effects,
                    origin=call.origin,
                )
            self._bind_step(scope, step.name, call.result_type, call, step)
            return
        scan = scan_let_call(step.value)
        if scan is not None and scan.marginal:
            _elaborate_marginal_chain(self, scan, scope, state, step)
            return
        if scan is not None:
            call = self._scan_call(scan, scope, state, step)
            self._bind_step(scope, step.name, call.result_type, call, step)
            return
        paired = positions_let_call(step.value)
        _report_bundle(step, paired, state)
        if paired is not None:
            value = _positions_value(self, paired, scope, step)
            self._bind_step(
                scope, step.name, value.result_type, Return(value=value), step
            )
            return
        authored = step.value
        value = self._let_value(authored, scope, state, step)
        context = scope.context()
        type_ = self._value_type(value, context, authored)
        expression = authored
        while isinstance(expression, QiecAnnotatedValue):
            expression = expression.value
        operation = self._arrow_operation(expression, context)
        arrow = (
            operation.arrow
            if operation is not None and expression is authored
            else self._arrow_orientation(authored, context)
        )
        held, held_type, reading = self._held_part(value, type_, type_)
        state.axis_objects[step.name] = read_objects(
            self, value, state.axis_objects, step
        )
        local = self._bind_step(scope, step.name, held_type, Return(value=held), step)
        self._read_as(local, reading)
        if arrow is not None:
            state.arrows[step.name] = (local, arrow)
        if operation is not None and operation.kind != "compose":
            state.batch_shapes[step.name] = (operation.arrow.domain.size,)
        else:
            self._record_batch(step.name, authored, scope, state)

    def _parse_call(
        self: _Elaborator, expr: LetExprNode, node: object
    ) -> _ParseCall | None:
        """Read ``parse(D, x[, Plate][, ("A", p)...])``.

        Parameters
        ----------
        expr : LetExprNode
            The expression.
        node : object
            The step, blamed for a malformed call.

        Returns
        -------
        _ParseCall | None
            The call's parts when the expression applies ``parse`` to a
            declared deduction, else ``None``.

        Raises
        ------
        QiecDiagnosticError
            If a call of ``parse`` on a deduction does not name its input
            by a variable, or an argument after the input and the
            optional plate is not a pair of a string label and a value.
        """
        if (
            not isinstance(expr, LetExprCall)
            or expr.arg_names
            or (expr.func != "parse" and expr.func not in NATIVE_DEDUCTION_CALLS)
        ):
            return None
        packed_boolean = expr.func in PACKED_BOOLEAN_CALLS
        if packed_boolean and (
            len(expr.args) < 3
            or not all(isinstance(argument, LetExprVar) for argument in expr.args[:3])
        ):
            self._fail(
                node,
                f"{expr.func} requires a deduction, a token tensor binding, "
                "and a named closed Boolean proof interpretation",
                code=OUTCOME_CODE,
            )
        if expr.func == LINEAR_PARSE:
            if len(expr.args) != 3 or not all(
                isinstance(argument, LetExprVar) for argument in expr.args[:2]
            ):
                self._fail(
                    node,
                    "parse_linear requires a deduction name, a token tensor binding, "
                    "and a maximum closure size of type Int",
                    code=LINEAR_CODE,
                )
            target, source, closure_limit = expr.args
            assert isinstance(target, LetExprVar) and isinstance(source, LetExprVar)
            if target.name not in self._linear_goal_queries:
                self._fail(
                    node,
                    f"parse_linear requires a declared lexical deduction in a direct "
                    f"program let binding (found {target.name!r})",
                    code=LINEAR_CODE,
                )
            return _ParseCall(
                deduction=target.name,
                source=source.name,
                plate=None,
                bindings=(),
                linear_goal=closure_limit,
            )
        outcomes = expr.func in OUTCOME_CALLS or packed_boolean
        proofs = expr.func in PROOF_CALLS
        proof_key = expr.func in PROOF_KEY_CALLS
        if len(expr.args) < 2 or not isinstance(expr.args[0], LetExprVar):
            if outcomes:
                self._fail(
                    node,
                    f"{expr.func} needs a deduction, a sentence and "
                    f"{'a proof limit' if proofs else 'an outcome key'}",
                    code=OUTCOME_CODE,
                )
            return None
        target = expr.args[0]
        if target.name not in getattr(self, "_deductions", {}):
            if outcomes:
                self._fail(
                    node,
                    f"{expr.func} names unknown deduction {target.name!r}",
                    code=OUTCOME_CODE,
                )
            return None
        source = expr.args[1]
        if not isinstance(source, LetExprVar):
            if outcomes:
                self._fail(
                    node,
                    f"{expr.func} requires a token tensor named by a program binding",
                    code=OUTCOME_CODE,
                )
            self._fail(
                node,
                f"parse reads the input of {target.name!r} from a program input "
                "named by a variable",
                code="qiec-program",
            )
        rest = list(expr.args[2:])
        plate: str | None = None
        key: str | None = None
        typed_key = False
        proof_budget = None
        proof_interpretation: str | None = None
        packed_interpretation: str | None = None
        if packed_boolean:
            interpretation = rest.pop(0)
            assert isinstance(interpretation, LetExprVar)
            packed_interpretation = interpretation.name
        if proofs:
            if not proof_key and len(rest) > 1 and isinstance(rest[1], LetExprVar):
                selector = rest.pop(1)
                proof_interpretation = selector.name
                if (target.name, proof_interpretation) not in self._reindexed_queries:
                    self._fail(
                        selector,
                        f"{expr.func} requires a reindexed proof interpretation of {target.name!r}",
                        code=OUTCOME_CODE,
                    )
            elif target.name not in self._proof_queries:
                self._fail(
                    node,
                    f"{expr.func} requires a direct program let binding",
                    code=OUTCOME_CODE,
                )
            if not rest:
                self._fail(
                    node,
                    f"{expr.func} requires a positive Int proof budget",
                    code=OUTCOME_CODE,
                )
            proof_budget = rest.pop(0)
        if outcomes and not packed_boolean and (not proofs or proof_key):
            if not proofs and target.name not in self._outcome_queries:
                self._fail(
                    node,
                    f"{expr.func} requires a direct program let binding",
                    code=OUTCOME_CODE,
                )
            selector = rest.pop(0) if rest else None
            if (
                isinstance(selector, LetExprVar)
                and (target.name, selector.name) in self._outcome_keys
            ):
                key, typed_key = selector.name, True
            elif (
                not proofs
                and isinstance(selector, LetExprString)
                and selector.value in DEDUCTION_OUTCOME_KEYS
            ):
                key = selector.value
            else:
                self._fail(
                    node,
                    f"{expr.func} requires a named pure proof outcome key"
                    if proofs
                    else f'{expr.func} requires "item", "category", "form", or a named pure outcome key',
                    code=OUTCOME_CODE,
                )
            if (
                not typed_key
                and key == "form"
                and not self._deductions[target.name].uses_forms_cell[0]
            ):
                self._fail(
                    node,
                    f"deduction {target.name!r} has no logical form field",
                    code=OUTCOME_CODE,
                )
        elif not outcomes and rest and isinstance(rest[0], LetExprVar):
            plate = rest[0].name
            rest = rest[1:]
        bindings: list[_ParseBinding] = []
        for argument in rest:
            if not (
                isinstance(argument, LetExprTuple)
                and len(argument.items) == 2
                and isinstance(argument.items[0], LetExprString)
            ):
                self._fail(
                    argument,
                    "parse binds production probabilities as "
                    '("<left-hand side>", <probabilities>) pairs after its input '
                    "and optional plate",
                    code="qiec-program",
                )
            label = argument.items[0]
            assert isinstance(label, LetExprString)
            bindings.append(
                _ParseBinding(
                    label=label.value,
                    value=argument.items[1],
                    line=argument.line,
                    col=argument.col,
                )
            )
        return _ParseCall(
            deduction=target.name,
            source=source.name,
            plate=plate,
            bindings=tuple(bindings),
            outcome_key=key,
            typed_outcome_key=typed_key,
            proof_budget=proof_budget,
            proof_interpretation=proof_interpretation,
            packed_boolean=packed_interpretation,
            normalize_outcomes=expr.func
            in (
                "parse_normalized_outcomes",
                "parse_normalized_proofs",
                "parse_normalized_proof_outcomes",
                NORMALIZED_BOOLEAN_PARSE,
            ),
        )

    def _deduction_call(
        self: _Elaborator,
        parse: _ParseCall,
        scope: _Scope,
        state: _ProgramState,
        node: LetStep,
    ) -> Call:
        """Call a deduction's entry on a sentence or a corpus the program takes.

        A named sentence can be supplied as program data, with its length
        an open extent. A sentence query can also take a checked local
        token tensor and instantiate its extent from that local's type.
        With a plate, scalar ``parse`` reads data as a corpus whose
        sentences share one extent, and multiplies their inside weights.
        Without bindings the deduction reads its learned weights through
        the module's ``params`` instance, which the program's row gains.
        With bindings, the deduction must be normalized per left-hand
        side and each binding gives one left-hand side's production
        probabilities: the call goes to the deduction's weighted variant
        with the table of the probabilities' logarithms.

        Parameters
        ----------
        parse : _ParseCall
            The call's parts.
        scope : _Scope
            The scope.
        state : _ProgramState
            The program's accumulating state.
        node : LetStep
            The step.

        Returns
        -------
        Call
            The call.

        Raises
        ------
        QiecDiagnosticError
            If the deduction takes its axioms rather than a sentence, a
            local sentence is not a rank-one string tensor with a
            checked extent, a corpus names a local, the plate lacks
            a static extent, or the production bindings do not fit the
            deduction (see `_production_table`).
        """
        name, source = parse.deduction, parse.source
        if (
            parse.packed_boolean is not None
            and name not in self._boolean_outcome_queries
        ):
            self._fail(
                node,
                f"packed Boolean proof outcomes require a lexical deduction in a "
                f"direct program let binding (found {name!r})",
                code=OUTCOME_CODE,
            )
        signature = self.computation_signatures[member_name(name, "run")]
        if len(signature.parameters) != 1:
            self._fail(
                node,
                f"deduction {name!r} takes its axioms and their weights, not a "
                "sentence; a program supplies items to it through a computation",
                code="qiec-program",
            )
        tokens = scope.lookup(source)
        if tokens is not None and parse.plate is not None:
            self._fail(
                node,
                f"parse with a plate needs an external corpus, but {source!r} "
                "is already bound",
                code="qiec-program",
            )
        suffix = "run"
        extra: tuple[Value, ...] = ()
        if parse.linear_goal is not None:
            suffix = "linear_goal"
            authored = parse.linear_goal
            limit = self._let_value(authored, scope, state, node)
            if self._value_type(limit, scope.context(), authored) != INT:
                self._fail(
                    authored,
                    "linear deduction maximum closure size must have type Int",
                    code=LINEAR_CODE,
                )
            extra = (limit,)
        elif parse.packed_boolean is not None:
            suffix = parse.packed_boolean
            extra = (LiteralValue(value=parse.normalize_outcomes, type=BOOL),)
        elif parse.proof_budget is not None:
            suffix = "proofs"
            authored = parse.proof_budget
            budget = self._let_value(authored, scope, state, node)
            if self._value_type(budget, scope.context(), authored) != INT:
                self._fail(
                    authored,
                    "deduction proof budgets must have type Int",
                    code=OUTCOME_CODE,
                )
            extra = (
                budget,
                LiteralValue(
                    value=parse.normalize_outcomes and not parse.typed_outcome_key,
                    type=BOOL,
                ),
            )
        elif parse.outcome_key is not None:
            suffix = "outcomes"
            extra = (
                LiteralValue(
                    value="item" if parse.typed_outcome_key else parse.outcome_key,
                    type=STRING,
                ),
                LiteralValue(
                    value=parse.normalize_outcomes and not parse.typed_outcome_key,
                    type=BOOL,
                ),
            )
        members: tuple[str, ...] = (
            (suffix,)
            if parse.packed_boolean is None
            else (parse.packed_boolean, "packed_boolean_outcomes")
        )
        if parse.bindings:
            extra = (*extra, self._production_table(parse, scope, state, node))
            members = (f"weighted_{members[0]}", *members[1:])
        target = parse.proof_interpretation or name
        callee = (
            deduction_member_name(name, members[0])
            if parse.proof_interpretation is None and parse.packed_boolean is None
            else member_name(target, *members)
        )
        signature = self.computation_signatures[callee]
        params = self.instances.get(PARAMS_INSTANCE)
        if params is not None and any(
            entry.instance == params.entry.instance
            for entry in signature.effects.entries
        ):
            state.uses_params_cell[0] = True
        origin = cast(
            SourceOrigin,
            _origin_at(
                self,
                ("programs", state.declaration.name, "parses", name),
                "call",
                node,
            ),
        )
        extent: IndexTerm
        if tokens is None:
            binder = state.extents.get(f"{source}_extent")
            if binder is None:
                binder = IndexBinder(name=f"{source}_extent", sort=NAT)
                state.extents[binder.name] = binder
            external_extent = IndexVariable(name=binder.name, sort=binder.sort)
            rows = None if parse.plate is None else self._axis(parse.plate, node).size
            shape = (external_extent,) if rows is None else (rows, external_extent)
            tokens = self._declare_parameter(
                source, tensor_type(STRING, shape), "data", scope, state, node
            )
            if rows is not None:
                return self._corpus_call(
                    signature, tokens, rows, external_extent, extra, state, node, origin
                )
            extent = external_extent
        else:
            layout = tensor_shape(tokens.type)
            if layout is None or layout[0] != STRING or len(layout[1]) != 1:
                label, code = (
                    ("deduction linear goal", LINEAR_CODE)
                    if parse.linear_goal is not None
                    else ("deduction outcome", OUTCOME_CODE)
                    if parse.observes_rows
                    else ("deduction", "qiec-program")
                )
                self._fail(
                    node,
                    phrase(
                        f"{label} input {source!r} must be a rank-one "
                        "String tensor with a checked extent "
                        "(found ",
                        mention_static(tokens.type),
                        ")",
                    ),
                    code=code,
                )
            (extent,) = layout[1]
        return Call(
            callee=signature.id,
            name=signature.name,
            static_arguments=(extent,),
            arguments=(Var(local=tokens), *extra),
            result_type=signature.result,
            effects=signature.effects,
            origin=origin,
        )

    def _production_table(
        self: _Elaborator,
        parse: _ParseCall,
        scope: _Scope,
        state: _ProgramState,
        node: LetStep,
    ) -> TensorValue:
        """The table of production log-weights a call's bindings give.

        Each binding names a left-hand side of several productions and a
        probability vector over them, in the order
        `DeductionSystem.production_groups` lists; the table holds each
        entry's log-probability once the vector is renormalized,
        ``log p_q - log sum p``, groups in order. A value drawn at a
        sample site must come from a family whose support is the simplex.

        Parameters
        ----------
        parse : _ParseCall
            The call's parts.
        scope : _Scope
            The scope.
        state : _ProgramState
            The program's accumulating state.
        node : LetStep
            The step.

        Returns
        -------
        Value
            The table, a vector of reals: log-probabilities.

        Raises
        ------
        QiecDiagnosticError
            If the deduction is not normalized per left-hand side, a
            label names no left-hand side of several productions or is
            bound twice, a left-hand side of several productions is not
            bound, a value is not a vector of reals of its group's size,
            or a sample site's family's support is not the simplex.
        """
        system = self._deductions[parse.deduction]
        if not system.normalized_cell[0]:
            self._fail(
                node,
                f"parse binds production probabilities to {parse.deduction!r}, "
                "whose weights are free log-weights; probabilities replace the "
                "weights of a grammar normalized per left-hand side, so "
                "declare normalize=lhs",
                code="qiec-program",
            )
        bound = {
            group.label: group
            for group in system.groups_cell[0]
            if len(group.productions) > 1
        }
        values: dict[str, Value] = {}
        for binding in parse.bindings:
            group = bound.get(binding.label)
            if group is None:
                single = any(
                    item.label == binding.label for item in system.groups_cell[0]
                )
                self._fail(
                    binding,
                    f"parse binds {binding.label!r}, "
                    + (
                        f"which has one production in {parse.deduction!r}, whose "
                        "probability is one"
                        if single
                        else f"which is no left-hand side of {parse.deduction!r}"
                    )
                    + f"; the left-hand sides of several productions are "
                    f"{', '.join(bound)}",
                    code="qiec-program",
                )
            if binding.label in values:
                self._fail(
                    binding,
                    f"parse binds {binding.label!r} twice",
                    code="qiec-program",
                )
            size = len(group.productions)
            value = self._let_value(binding.value, scope, state, node)
            type_ = self._value_type(value, scope.context(), binding)
            if type_ != tensor_type(REAL, (IndexLiteral(value=size, sort=NAT),)):
                self._fail(
                    binding,
                    phrase(
                        f"parse binds {binding.label!r} to a value of type ",
                        mention_static(type_),
                        f", but {binding.label!r} has {size} "
                        f"productions ({', '.join(item.label for item in group.productions)}) "
                        f"and takes a probability vector of type ",
                        mention_static(
                            tensor_type(REAL, (IndexLiteral(value=size, sort=NAT),))
                        ),
                    ),
                    code="qiec-program",
                )
            support = _sampled_support(binding.value, state.declaration)
            if support is not None and support[1] != "simplex":
                self._fail(
                    binding,
                    f"parse binds {binding.label!r} to {support[0]!r}, drawn from a "
                    f"family whose support is {support[1]}; production "
                    "probabilities lie on the simplex, as a Dirichlet draw does",
                    code="qiec-program",
                )
            values[binding.label] = value
        missing = [label for label in bound if label not in values]
        if missing:
            self._fail(
                node,
                f"parse binds no probabilities for {', '.join(missing)} of "
                f"{parse.deduction!r}; every left-hand side of several "
                "productions takes one",
                code="qiec-program",
            )
        entries: list[Value] = []
        path = ("programs", state.declaration.name, "parses", parse.deduction)
        for label, group in bound.items():
            size = len(group.productions)
            probabilities = [
                Gather(
                    value=values[label],
                    index=LiteralValue(value=position, type=INT),
                    result_type=REAL,
                )
                for position in range(size)
            ]
            total: Value = probabilities[0]
            for item in probabilities[1:]:
                total = self._primitive(
                    "add_real", (total, item), node, (*path, "table", label, "total")
                )
            if parse.observes_rows:
                total = self._primitive(
                    "positive_parameter",
                    (total,),
                    node,
                    (*path, "table", label, "total"),
                )
            normalizer = self._primitive(
                "log", (total,), node, (*path, "table", label, "normalizer")
            )
            logarithm = "log_probability" if parse.observes_rows else "log"
            for position, item in enumerate(probabilities):
                entries.append(
                    self._primitive(
                        "sub_real",
                        (
                            self._primitive(
                                logarithm,
                                (item,),
                                node,
                                (*path, "table", label, position),
                            ),
                            normalizer,
                        ),
                        node,
                        (*path, "table", label, position, "normalized"),
                    )
                )
        return TensorValue(
            items=tuple(entries),
            result_type=tensor_type(
                REAL, (IndexLiteral(value=len(entries), sort=NAT),)
            ),
        )

    def _corpus_call(
        self: _Elaborator,
        signature: ComputationSignature,
        tokens: Local,
        rows: IndexTerm,
        extent: IndexVariable,
        extra: tuple[Value, ...],
        state: _ProgramState,
        node: LetStep,
        origin: SourceOrigin,
    ) -> Call:
        """Call a deduction's entry on every sentence of a corpus.

        A helper computation recurs over the corpus's rows, calls the
        entry on each sentence, and multiplies the answers in the
        semiring, starting from its one.

        Parameters
        ----------
        signature : ComputationSignature
            The entry's signature.
        tokens : Local
            The corpus, a table of tokens with one sentence per row.
        rows : IndexTerm
            The number of sentences.
        extent : IndexVariable
            The sentences' length.
        extra : tuple[Value, ...]
            The production table the entry takes after the sentence, if
            any.
        state : _ProgramState
            The program's accumulating state, which gains the helper.
        node : LetStep
            The step.
        origin : SourceOrigin
            The call's origin.

        Returns
        -------
        Call
            The call of the helper at the first row.

        Raises
        ------
        QiecDiagnosticError
            If the helper is declared twice.
        """
        carrier = signature.result
        name = inlined_member_name(state.declaration.name, node.name, "corpus")
        if name in self.computation_signatures:
            self._fail(
                node,
                f"corpus helper {name!r} is declared twice",
                code="qiec-program",
            )
        path = ("programs", state.declaration.name, "corpora", node.name)
        position = Local(name="__corpus_r", type=INT)
        corpus = Local(name="__corpus_tokens", type=tokens.type)
        total = Local(name="__corpus_total", type=carrier)
        carried = tuple(
            Local(name=f"__corpus_table_{index}", type=value.result_type)
            for index, value in enumerate(extra)
        )
        telescope = (IndexBinder(name=extent.name, sort=extent.sort),)
        identity = ComputationId.owned(
            self.source.module_name, name, "computation", name
        )
        helper = ComputationSignature(
            id=identity,
            name=name,
            telescope=telescope,
            parameters=(INT, tokens.type, carrier, *(item.type for item in carried)),
            result=carrier,
            effects=signature.effects,
        )
        try:
            self.registry.register_computation(helper)
        except (KernelError, TypeError, ValueError, dx.ValidationError) as error:
            self._fail_kernel(node, error, fallback="qiec-program")
        self.computation_signatures[name] = helper
        statics: tuple[StaticArgument, ...] = (extent,)
        counter = Local(name="__corpus_k", type=INT)
        count: Value = Reduction(
            operator="sum",
            value=Comprehension(
                binder=counter,
                extent=rows,
                body=LiteralValue(value=1, type=INT),
                result_type=tensor_type(INT, (rows,)),
            ),
            result_type=INT,
        )
        sentence = Local(name="__corpus_sentence", type=tensor_type(STRING, (extent,)))
        weight = Local(name="__corpus_weight", type=carrier)
        product = self._semiring_times(
            Var(local=total), Var(local=weight), carrier, node, path
        )
        recur = Call(
            callee=identity,
            name=name,
            static_arguments=statics,
            arguments=(
                self._primitive(
                    "add_int",
                    (Var(local=position), LiteralValue(value=1, type=INT)),
                    node,
                    (*path, "next"),
                ),
                Var(local=corpus),
                product,
                *(Var(local=item) for item in carried),
            ),
            result_type=carrier,
            effects=signature.effects,
            origin=origin,
        )
        body: Computation = If(
            condition=self._primitive(
                "eq_int", (Var(local=position), count), node, (*path, "finished")
            ),
            then=Return(value=Var(local=total)),
            otherwise=Bind(
                binder=sentence,
                first=Return(
                    value=Gather(
                        value=Var(local=corpus),
                        index=Var(local=position),
                        result_type=sentence.type,
                    )
                ),
                then=Bind(
                    binder=weight,
                    first=Call(
                        callee=signature.id,
                        name=signature.name,
                        static_arguments=(extent,),
                        arguments=(
                            Var(local=sentence),
                            *(Var(local=item) for item in carried),
                        ),
                        result_type=carrier,
                        effects=signature.effects,
                        origin=cast(
                            SourceOrigin,
                            _origin_at(self, (*path, "sentence"), "call", node),
                        ),
                    ),
                    then=recur,
                ),
            ),
        )
        state.helpers.append(
            self._checked_computation(
                helper, (position, corpus, total, *carried), body, node, path
            )
        )
        return Call(
            callee=identity,
            name=name,
            static_arguments=statics,
            arguments=(
                LiteralValue(value=0, type=INT),
                Var(local=tokens),
                self._semiring_one(carrier, node, path),
                *extra,
            ),
            result_type=carrier,
            effects=signature.effects,
            origin=origin,
        )

    def _semiring_one(
        self: _Elaborator, carrier: TypeExpr, node: object, path: tuple[str | int, ...]
    ) -> Value:
        """The multiplicative identity of a deduction's carrier.

        Parameters
        ----------
        carrier : TypeExpr
            ``LogWeight``, ``Bool``, or ``Int``.
        node : object
            The source node.
        path : tuple[str | int, ...]
            The origin path.

        Returns
        -------
        Value
            Log-weight zero, ``true``, or one.
        """
        if carrier == LOG_WEIGHT:
            return self._primitive(
                "as_weight", (LiteralValue(value=0.0, type=REAL),), node, (*path, "one")
            )
        if carrier == BOOL:
            return LiteralValue(value=True, type=BOOL)
        return LiteralValue(value=1, type=INT)

    def _semiring_times(
        self: _Elaborator,
        left: Value,
        right: Value,
        carrier: TypeExpr,
        node: object,
        path: tuple[str | int, ...],
    ) -> Value:
        """The semiring product of two carrier values.

        Parameters
        ----------
        left : Value
            A value of the carrier.
        right : Value
            A value of the carrier.
        carrier : TypeExpr
            ``LogWeight``, ``Bool``, or ``Int``.
        node : object
            The source node.
        path : tuple[str | int, ...]
            The origin path.

        Returns
        -------
        Value
            Their product: the sum of log-weights, the conjunction, or
            the integer product.
        """
        operation = (
            "add_weight"
            if carrier == LOG_WEIGHT
            else "and"
            if carrier == BOOL
            else "mul_int"
        )
        return self._primitive(operation, (left, right), node, (*path, "times"))

    def _check_scan_site_labels(
        self: _Elaborator,
        step_name: str,
        state: _ProgramState,
        node: LetStep,
        written: str,
    ) -> None:
        """Refuse a scan whose step shares a site label with another site.

        A site the step reaches is addressed by its label, and one
        axis of its value stacks every occurrence. The same label in
        another part of the program would name two different sites.
        The labels the expansion of a scan synthesizes derive from
        the program's bindings, so only the cell's own labels can collide.

        Parameters
        ----------
        step_name : str
            The step program's name.
        state : _ProgramState
            The scanning program's accumulating state.
        node : LetStep
            The scan's step.
        written : str
            The step program the source's scan names, which ``step_name``
            specializes when the cell reads bindings of the scanning
            program; it is the same scan, not another one.

        Raises
        ------
        QiecDiagnosticError
            If a label is shared.
        """
        reached = reached_site_labels(step_name, self._program_declarations)
        others: list[tuple[str, frozenset[str]]] = [
            (
                f"the program {state.declaration.name!r}",
                _own_site_labels(state.declaration.draws),
            )
        ]
        others.extend(
            (
                f"the step {callee!r}",
                reached_site_labels(callee, self._program_declarations),
            )
            for callee in _callees(state.declaration.draws)
            if callee not in (step_name, written)
        )
        for owner, labels in others:
            shared = sorted(reached & labels)
            if shared:
                self._fail(
                    node,
                    f"the scan step {step_name!r} reaches site "
                    f"{', '.join(repr(label) for label in shared)} at every "
                    f"position, and {owner} reaches a site under the same "
                    f"label, so the two would share addresses; rename one "
                    f"of them",
                    code="qiec-program",
                )

    def _scan_call(
        self: _Elaborator,
        scan: ScanCall,
        scope: _Scope,
        state: _ProgramState,
        node: LetStep,
    ) -> Call:
        """Elaborate a scan as a helper containing a QIEC loop.

        The loop reads one entry at each position and calls the step with
        that entry and the carried state. A scan that returns all states
        collects them and, when reversed, returns them in input order.
        The loop's iteration frames index the stacked sites in visit
        order independently of the result order.

        Parameters
        ----------
        scan : ScanCall
            The step program's name, the sequence's name, the initial
            state's name when there is one, and the scan's options.
        scope : _Scope
            The scope.
        state : _ProgramState
            The program's accumulating state, which gains the helper.
        node : LetStep
            The step.

        Returns
        -------
        Call
            The call of the loop helper.

        Raises
        ------
        QiecDiagnosticError
            If the step program is not a program of two parameters
            returning its state, or the sequence is neither a program
            input nor a tensor with a leading axis of entries the step
            reads.
        """
        written, source, init = scan.step, scan.sequence, scan.init
        _record_scan_bindings(scan, state, node)
        step_name = _specialized_scan_step(self, written, scan, scope, state, node)
        signature = self.computation_signatures.get(step_name)
        step_entry = next(
            (item for item in self.entries if item.name == step_name), None
        )
        if (
            signature is None
            or step_entry is None
            or len(signature.parameters) < 2
            or signature.parameters[1] != signature.result
            or [parameter.role for parameter in step_entry.parameters[:2]]
            != ["domain", "domain"]
        ):
            self._fail(
                node,
                f"scan steps with {step_name!r}, which is not a program of an "
                "input and a state returning the state",
                code="qiec-program",
            )
        entry_type, state_type = signature.parameters[:2]
        if _index_variables_in((entry_type, state_type)):
            self._fail(
                node,
                f"scan steps with {step_name!r}, whose input or state has an "
                "open extent",
                code="qiec-program",
            )
        local = scope.lookup(source)
        if local is None:
            self._fail(
                node,
                f"scan runs over {source!r}, which is neither bound nor a "
                "program input",
                code="qiec-program",
            )
        shape = tensor_shape(local.type)
        if shape is None or not shape[1]:
            self._fail(
                node,
                f"scan runs over {source!r}, which is not a sequence",
                code="qiec-program",
            )
        extent = shape[1][0]
        per_position: TypeExpr = (
            shape[0] if len(shape[1]) == 1 else tensor_type(shape[0], shape[1][1:])
        )
        if per_position != entry_type:
            self._fail(
                node,
                phrase(
                    f"scan feeds {step_name!r} entries of ",
                    mention_static(per_position),
                    ", not the ",
                    mention_static(entry_type),
                    " it reads",
                ),
                code="qiec-program",
            )
        self._check_scan_site_labels(step_name, state, node, written)
        passed, positional, step_statics, substitution = _scan_step_inputs(
            self, step_name, step_entry, signature, extent, scan, scope, state, node, {}
        )
        name = inlined_member_name(state.declaration.name, node.name, "scan")
        if name in self.computation_signatures:
            self._fail(
                node,
                f"scan helper {name!r} is declared twice",
                code="qiec-program",
            )
        mentioned = _index_variables_in(
            (local.type, *step_statics, *(item.type for item in passed))
        )
        telescope = tuple(
            binder for name_, binder in state.extents.items() if name_ in mentioned
        )
        statics: tuple[StaticArgument, ...] = tuple(
            IndexVariable(name=binder.name, sort=binder.sort) for binder in telescope
        )
        sequence = _helper_local(_SCAN, "xs", local.type)
        current = _helper_local(_SCAN, "h", state_type)
        gathers = scan.outputs == "all"
        state_shape = tensor_shape(state_type)
        states_type: TypeExpr = (
            tensor_type(state_type, (extent,))
            if state_shape is None
            else tensor_type(state_shape[0], (extent, *state_shape[1]))
        )
        result_type = states_type if gathers else state_type
        initial = _helper_local(_SCAN, "initial", state_type)
        carried = tuple(_helper_input(_SCAN, item) for item in passed)
        identity = ComputationId.owned(
            self.source.module_name, name, "computation", name
        )
        helper = ComputationSignature(
            id=identity,
            name=name,
            telescope=telescope,
            parameters=(local.type, state_type, *(item.type for item in carried)),
            result=result_type,
            effects=signature.effects,
        )
        try:
            self.registry.register_computation(helper)
        except (KernelError, TypeError, ValueError, dx.ValidationError) as error:
            self._fail_kernel(node, error, fallback="qiec-program")
        self.computation_signatures[name] = helper
        path = ("programs", state.declaration.name, "scans", node.name)
        visited = _helper_local(_SCAN, "t", INT)
        position = _helper_local(_SCAN, "p", INT)
        position_value: Value = Var(local=visited)
        end_index: Value | None = None
        if scan.reverse:
            counter = _helper_local(_SCAN, "k", INT)
            length = Reduction(
                operator="sum",
                value=Comprehension(
                    binder=counter,
                    extent=extent,
                    body=LiteralValue(value=1, type=INT),
                    result_type=tensor_type(INT, (extent,)),
                ),
                result_type=INT,
            )
            end_index = self._primitive(
                "sub_int",
                (length, LiteralValue(value=1, type=INT)),
                node,
                (*path, "last"),
            )
            position_value = self._primitive(
                "sub_int", (end_index, Var(local=visited)), node, (*path, "position")
            )
        step = Call(
            callee=signature.id,
            name=signature.name,
            static_arguments=step_statics,
            arguments=(
                Gather(
                    value=Var(local=sequence),
                    index=Var(local=position),
                    result_type=entry_type,
                ),
                Var(local=current),
                *(
                    Gather(
                        value=Var(local=item),
                        index=Var(local=position),
                        result_type=substitute_type(parameter.type, substitution),
                    )
                    if per_step
                    else Var(local=item)
                    for item, per_step, parameter in zip(
                        carried, positional, step_entry.parameters[2:], strict=True
                    )
                ),
            ),
            result_type=state_type,
            effects=signature.effects,
            origin=_origin_at(self, (*path, "step"), "call", node),
        )
        loop = Loop(
            binders=(current, visited),
            extent=extent,
            initial=Var(local=initial),
            body=Bind(binder=position, first=Return(value=position_value), then=step),
            collect=gathers,
            result_type=result_type,
        )
        body: Computation = loop
        if gathers and end_index is not None:
            states = _helper_local(_SCAN, "states", states_type)
            index = _helper_local(_SCAN, "j", INT)
            reversed_index = self._primitive(
                "sub_int", (end_index, Var(local=index)), node, (*path, "reverse")
            )
            body = Bind(
                binder=states,
                first=loop,
                then=Return(
                    value=Comprehension(
                        binder=index,
                        extent=extent,
                        body=Gather(
                            value=Var(local=states),
                            index=reversed_index,
                            result_type=state_type,
                        ),
                        result_type=states_type,
                    )
                ),
            )
        state.helpers.append(
            self._checked_computation(
                helper, (sequence, initial, *carried), body, node, path
            )
        )
        params = self.instances.get(PARAMS_INSTANCE)
        assert state.random is not None and state.score is not None
        for row_entry in signature.effects.entries:
            if row_entry.instance == state.random.entry.instance:
                state.uses_random_cell[0] = True
            elif row_entry.instance == state.score.entry.instance:
                state.uses_score_cell[0] = True
            elif params is not None and row_entry.instance == params.entry.instance:
                state.uses_params_cell[0] = True
        initial_value = (
            _zero_of(state_type)
            if init is None
            else _scan_initial_state(self, init, state_type, scope, state, node)
        )
        return Call(
            callee=identity,
            name=name,
            static_arguments=statics,
            arguments=(
                Var(local=local),
                initial_value,
                *(Var(local=item) for item in passed),
            ),
            result_type=result_type,
            effects=signature.effects,
            origin=_origin_at(self, path, "call", node),
        )

    def _domain_axes(
        self: _Elaborator, factor: ObjectExpr, type_: TypeExpr
    ) -> tuple[str, ...]:
        """The axis names of a domain input.

        Parameters
        ----------
        factor : ObjectExpr
            The domain factor the input carries.
        type_ : TypeExpr
            The input's type.

        Returns
        -------
        tuple[str, ...]
            The factor's object name for its width, after the extent's
            variable name when the input is a sequence.
        """
        shape = tensor_shape(type_)
        if shape is None:
            return ()
        names: list[str] = []
        for size in shape[1]:
            if isinstance(size, IndexVariable):
                names.append(size.name)
            elif isinstance(factor, TypeName):
                names.append(factor.name)
            else:
                names.append(f"axis{len(names)}")
        return tuple(names)

    def _sequence_type(
        self: _Elaborator, source: str, entry_type: TypeExpr, state: _ProgramState
    ) -> TypeExpr:
        """The type of a program input read as a sequence.

        Parameters
        ----------
        source : str
            The input's name.
        entry_type : TypeExpr
            The type of one position's entry.
        state : _ProgramState
            The program's accumulating state, which gains the extent.

        Returns
        -------
        TypeExpr
            A tensor with one entry per position of an open extent
            named ``<source>_extent``.
        """
        binder = state.extents.get(f"{source}_extent")
        if binder is None:
            binder = IndexBinder(name=f"{source}_extent", sort=NAT)
            state.extents[binder.name] = binder
        extent = IndexVariable(name=binder.name, sort=binder.sort)
        entry_shape = tensor_shape(entry_type)
        if entry_shape is None:
            return tensor_type(entry_type, (extent,))
        return tensor_type(entry_shape[0], (extent, *entry_shape[1]))

    def _unhandled_reason(self: _Elaborator, entry: RowEntry) -> str:
        """Why a callee's row names an instance, where a handler is the reason.

        Parameters
        ----------
        entry : RowEntry
            The instance and its interface.

        Returns
        -------
        str
            The handler clauses that request from the instance and the
            handlers of its interface that forward an operation, as a
            parenthetical; empty when there are none.
        """
        names = {
            operation.id: operation.name
            for definition in self.effects.values()
            for operation in definition.operations
        }
        reasons = [
            f"{clause} requests it"
            for handler in self.handlers.values()
            for clause, request in clause_requests(handler, names)
            if request.instance == entry.instance
        ]
        definition = self.effects[entry.effect.name]
        for handler in self.handlers.values():
            uncovered = [
                f"`{operation.name}`"
                for operation in definition.operations
                if handler.clause(operation.id) is None
            ]
            if handler.effect.id == entry.effect.id and uncovered:
                reasons.append(
                    f"handler `{handler.name}` has no clause "
                    f"{' or '.join(uncovered)} and leaves it to an outer handler"
                )
        return f" ({'; '.join(dict.fromkeys(reasons))})" if reasons else ""

    def _elaborate_call(
        self: _Elaborator, step: CallStep, scope: _Scope, state: _ProgramState
    ) -> None:
        """Elaborate ``let name <- computation(args)`` to a bound call.

        Parameters
        ----------
        step : CallStep
            The step.
        scope : _Scope
            The scope.
        state : _ProgramState
            The program's accumulating state.

        Raises
        ------
        QiecDiagnosticError
            If the callee is unknown or the arguments do not fit, or the
            callee's row names an instance other than the program's.
        """
        path = ("programs", state.declaration.name, "calls", step.name)
        signature = self.computation_signatures.get(step.call.callee)
        extents = self._explicit_extents(step, signature, state)
        step = self._with_passed_inputs(step, scope, state, extents)
        for position, argument in enumerate(step.call.arguments):
            for name in _free_let_names(argument):
                if (
                    scope.reads(name) is not None
                    or name in self._lambda_macros
                    or self._names_a_constant(name)
                ):
                    continue
                type_ = self._input_type(name, state)
                if (
                    signature is not None
                    and isinstance(argument, LetExprVar)
                    and position < len(signature.parameters)
                ):
                    # A bare name filling a parameter shaped by the callee's
                    # open extents takes that shape, over extents of the
                    # caller's own; two parameters sharing a callee extent
                    # share the caller's, named after the first name.
                    type_ = self._passed_input_type(
                        name, signature.parameters[position], state, extents
                    )
                self._declare_parameter(name, type_, "data", scope, state, step)
        try:
            # The call reads the program's static binders and extents, as
            # its lets do.
            call = self._lower_call(
                step.call,
                (*state.static_binders, *state.extents.values()),
                scope.context(),
                path,
                None,
            )
        except QiecDiagnosticError:
            if not (
                signature is not None
                and signature.telescope
                and not step.call.static_arguments
                and all(
                    isinstance(binder, IndexBinder) and binder.sort == NAT
                    for binder in signature.telescope
                )
            ):
                raise
            call = self._call_with_inferred_extents(step, signature, scope, path)
        try:
            call_type = infer_computation(call, self.registry, scope.context())
        except (KernelError, TypeError, ValueError, dx.ValidationError) as error:
            self._fail_kernel(step.call, error)
        self._join_call_row(step, step.call.callee, call_type, state)
        self._bind_step(scope, step.name, call_type.result, call, step)

    def _join_call_row(
        self: _Elaborator,
        step: ProgramStep | QiecComputation,
        callee: str,
        call_type: ComputationType,
        state: _ProgramState,
    ) -> None:
        """Join a called computation's effects to the program's row.

        Parameters
        ----------
        step : ProgramStep or QiecComputation
            The step making the call, for diagnostics.
        callee : str
            The computation called.
        call_type : ComputationType
            The call's checked type.
        state : _ProgramState
            The program's accumulating state, whose uses of its random,
            score, and parameter instances the call marks.

        Raises
        ------
        QiecDiagnosticError
            If the call performs on an instance other than the program's
            random, score, parameter or abort instances.
        """
        params = self.instances.get(PARAMS_INSTANCE)
        for entry in call_type.effects.entries:
            if entry.instance == state.random.entry.instance:
                state.uses_random_cell[0] = True
            elif entry.instance == state.score.entry.instance:
                state.uses_score_cell[0] = True
            elif params is not None and entry.instance == params.entry.instance:
                state.uses_params_cell[0] = True
            elif entry.effect.id == ABORT.id:
                if entry not in state.aborts:
                    state.aborts.append(entry)
            else:
                self._fail(
                    step,
                    phrase(
                        f"call to {callee!r} performs on instance `",
                        mention_entry(entry),
                        "`, which the program's row "
                        f"cannot carry{self._unhandled_reason(entry)}",
                    ),
                    code="qiec-program",
                )

    def _with_passed_inputs(
        self: _Elaborator,
        step: CallStep,
        scope: _Scope,
        state: _ProgramState,
        extents: dict[str, IndexTerm],
    ) -> CallStep:
        """Supply a called program's remaining inputs from the call.

        A program's computation takes every input the program reads:
        its domain, and then its data, observations, index maps, and
        the numbers of its parameter maps. A call that supplies the
        leading parameters as arguments supplies the rest as follows.
        Each data input and index map is an input label of the program,
        which the call's bracket block binds to a name of this program
        (a binding, else a data input of this program under that name)
        or a number; the label's spelling is never looked up here. An
        observation of the program is a site, observed under its label,
        so it is this program's observation of that name; and the
        numbers of a parameter map, named by the module, are this
        program's parameter of that name. The step program a scan
        generates around its cell forwards every input under its own
        label instead (`CallStep.forwards_inputs`).

        Parameters
        ----------
        step : CallStep
            The step.
        scope : _Scope
            The scope.
        state : _ProgramState
            The program's accumulating state.
        extents : dict[str, IndexTerm]
            The callee's index variables tied to extents of this
            program so far, extended in place.

        Returns
        -------
        CallStep
            The step with the supplied inputs appended to its arguments;
            the step itself when the callee is not a program or the
            call supplies every parameter.

        Raises
        ------
        QiecDiagnosticError
            If the call leaves an input label unbound, binds a name that
            is no input label of the callee or binds a callee that is
            not a program, or this program binds by a step the name of
            an observation of the callee.
        """
        entry = next(
            (item for item in self.entries if item.name == step.call.callee), None
        )
        if entry is None:
            if step.bindings:
                self._fail(
                    step,
                    f"the call at line {step.line} binds "
                    f"{step.bindings[0].label!r}, but `{step.call.callee}` is not "
                    "a program, so it has no input labels; pass every parameter "
                    "as an argument",
                    code="qiec-program",
                )
            return step
        remaining = entry.parameters[len(step.call.arguments) :]
        labels = {
            parameter.name
            for parameter in remaining
            if parameter.role in _CALL_LABEL_ROLES
        }
        for binding in step.bindings:
            if step.forwards_inputs or binding.label not in labels:
                self._fail(
                    step,
                    f"the call at line {step.line} binds {binding.label!r}, which "
                    f"is no input label of `{step.call.callee}`; its input labels "
                    "are the data inputs and index maps the arguments leave "
                    f"unsupplied: {', '.join(sorted(labels)) or 'none'}",
                    code="qiec-program",
                )
        passed = list(step.call.arguments)
        for parameter in remaining:
            if step.forwards_inputs or parameter.role not in _CALL_LABEL_ROLES:
                passed.append(
                    self._passed_by_label(parameter, step, scope, state, extents)
                )
                continue
            bound = next(
                (item.value for item in step.bindings if item.label == parameter.name),
                None,
            )
            if bound is None:
                self._fail(
                    step,
                    f"`{step.call.callee}`, called at line {step.line}, reads the "
                    f"input label {parameter.name!r}, which the call does not "
                    f"bind; write `[{parameter.name} = <name>]` on the call, or "
                    f"`[{parameter.name}]` for this program's name spelled like it",
                    code="qiec-program",
                )
            if isinstance(bound, LetExprVar) and scope.lookup(bound.name) is None:
                role: ParameterRole = (
                    "index_map" if parameter.role == "index_map" else "data"
                )
                self._declare_parameter(
                    bound.name,
                    self._passed_input_type(bound.name, parameter.type, state, extents),
                    role,
                    scope,
                    state,
                    step,
                )
            passed.append(bound)
        return step.with_(call=step.call.with_(arguments=tuple(passed)))

    def _passed_by_label(
        self: _Elaborator,
        parameter: ProgramParameter,
        step: CallStep,
        scope: _Scope,
        state: _ProgramState,
        extents: dict[str, IndexTerm],
    ) -> LetExprVar:
        """This program's input a called program's input is supplied by, by label.

        Parameters
        ----------
        parameter : ProgramParameter
            The callee's input: an observation, the numbers of a
            parameter map, or any input of a cell whose step program
            forwards its inputs.
        step : CallStep
            The call.
        scope : _Scope
            The scope.
        state : _ProgramState
            The program's accumulating state, which gains the input when
            this program has none of that name.
        extents : dict[str, IndexTerm]
            The callee's index variables tied to extents of this program
            so far, extended in place.

        Returns
        -------
        LetExprVar
            This program's input of the callee's label.

        Raises
        ------
        QiecDiagnosticError
            If this program binds the label by a step, other than in a
            step program forwarding its cell's inputs.
        """
        declared = {name for name, _ in state.parameters}
        existing = scope.lookup(parameter.name)
        if (
            existing is not None
            and parameter.name not in declared
            and not step.forwards_inputs
        ):
            self._fail(
                step,
                f"`{step.call.callee}`, called at line {step.line}, "
                + (
                    f"observes {parameter.name!r}"
                    if parameter.role == "observation"
                    else f"reads the parameter {parameter.name!r} the module names"
                )
                + ", which this program binds by a step; rename the binding",
                code="qiec-program",
            )
        if existing is None:
            type_ = self._passed_input_type(
                parameter.name, parameter.type, state, extents
            )
            self._declare_parameter(
                parameter.name, type_, parameter.role, scope, state, step
            )
        return LetExprVar(name=parameter.name)

    def _explicit_extents(
        self: _Elaborator,
        step: CallStep,
        signature: ComputationSignature | None,
        state: _ProgramState,
    ) -> dict[str, IndexTerm]:
        """The callee's index binders a call's static arguments fix.

        A call that writes its static arguments instantiates the callee's
        telescope at them, so a name passed to a parameter that a binder
        shapes has the parameter's type at that argument.

        Parameters
        ----------
        step : CallStep
            The step.
        signature : ComputationSignature or None
            The callee's signature, when it is a computation.
        state : _ProgramState
            The program's accumulating state, whose static binders and
            extents the arguments may name.

        Returns
        -------
        dict[str, IndexTerm]
            Each index binder of the callee's telescope mapped to its
            argument; empty when the call writes no static arguments.

        Raises
        ------
        QiecDiagnosticError
            If an argument is malformed for its binder.
        """
        if signature is None or len(step.call.static_arguments) != len(
            signature.telescope
        ):
            return {}
        scope = (*state.static_binders, *state.extents.values())
        extents: dict[str, IndexTerm] = {}
        for argument, binder in zip(
            step.call.static_arguments, signature.telescope, strict=True
        ):
            if isinstance(binder, IndexBinder):
                # An index binder's argument lowers to an index term.
                extents[binder.name] = cast(
                    IndexTerm, self._lower_static_argument(argument, binder, scope)
                )
        return extents

    def _passed_input_type(
        self: _Elaborator,
        name: str,
        parameter: TypeExpr,
        state: _ProgramState,
        extents: dict[str, IndexTerm],
    ) -> TypeExpr:
        """The type of a free name passed straight to a computation.

        Parameters
        ----------
        name : str
            The name.
        parameter : TypeExpr
            The callee's parameter type.
        state : _ProgramState
            The program's accumulating state, which gains one extent
            binder per index variable the parameter type mentions that
            no earlier argument of the call fixed.
        extents : dict[str, IndexTerm]
            The callee's index variables the call has already tied to
            extents of this program, extended in place.

        Returns
        -------
        TypeExpr
            The parameter type with each of the callee's index variables
            replaced by an extent of this program, named after the first
            name that fixed it; the type unchanged when it mentions none.
        """
        variables = sorted(_index_variables_in((parameter,)))
        if not variables:
            return parameter
        fresh = [variable for variable in variables if variable not in extents]
        for position, variable in enumerate(fresh):
            extent_name = (
                f"{name}_extent" if len(fresh) == 1 else f"{name}_extent{position}"
            )
            binder = state.extents.get(extent_name)
            if binder is None:
                binder = IndexBinder(name=extent_name, sort=NAT)
                state.extents[extent_name] = binder
            extents[variable] = IndexVariable(name=extent_name, sort=NAT)
        return substitute_type(
            parameter,
            StaticSubstitution(
                indices=tuple((variable, extents[variable]) for variable in variables)
            ),
        )

    def _call_with_inferred_extents(
        self: _Elaborator,
        step: CallStep,
        signature: ComputationSignature,
        scope: _Scope,
        path: tuple[str | int, ...],
    ) -> Call:
        """Call a computation whose index binders the arguments determine.

        A program with open input extents is a computation with index
        binders; a call step writes no static arguments, so each binder
        is read off the type of the argument filling a parameter the
        binder shapes.

        Parameters
        ----------
        step : CallStep
            The step.
        signature : ComputationSignature
            The callee's signature, with a non-empty telescope.
        scope : _Scope
            The scope.
        path : tuple[str | int, ...]
            The structural path of the call.

        Returns
        -------
        Call
            The call with its static arguments instantiated.

        Raises
        ------
        QiecDiagnosticError
            If the argument count differs from the parameter count, a
            binder is not an index binder or shapes no parameter, or the
            arguments do not instantiate the telescope.
        """
        context = scope.context()
        if len(step.call.arguments) != len(signature.parameters):
            self._fail(
                step,
                f"call to {step.call.callee!r} passes {len(step.call.arguments)} "
                f"argument(s); the declaration takes {len(signature.parameters)}",
                code="qiec-program",
            )
        arguments = tuple(
            self._lower_value(value, (), context, None, (*path, position))
            for position, value in enumerate(step.call.arguments)
        )
        bindings: dict[str, IndexTerm] = {}
        for parameter, argument in zip(signature.parameters, arguments, strict=True):
            try:
                _bind_extents(
                    parameter, self._value_type(argument, context, step), bindings
                )
            except (TypeError, ValueError) as error:
                self._fail_kernel(step, error, fallback="qiec-program")
        statics: list[StaticArgument] = []
        for binder in signature.telescope:
            bound = (
                bindings.get(binder.name) if isinstance(binder, IndexBinder) else None
            )
            if bound is None:
                self._fail(
                    step,
                    f"call to {step.call.callee!r} cannot fix its static "
                    f"{binder.name!r} from the arguments",
                    code="qiec-program",
                )
            statics.append(bound)
        try:
            substitution = instantiate_telescope(signature.telescope, tuple(statics))
        except (TypeError, ValueError, dx.ValidationError) as error:
            self._fail_kernel(step, error, fallback="qiec-program")
        return Call(
            callee=signature.id,
            name=step.call.callee,
            static_arguments=tuple(statics),
            arguments=arguments,
            result_type=substitute_type(signature.result, substitution),
            effects=substitute_row(signature.effects, substitution),
            origin=_origin_at(self, path, "call", step),
        )

    def _elaborate_score(
        self: _Elaborator, step: ScoreStep, scope: _Scope, state: _ProgramState
    ) -> None:
        """Elaborate ``score name = expr`` to a binding and a ``Score.add``.

        Parameters
        ----------
        step : ScoreStep
            The step.
        scope : _Scope
            The scope.
        state : _ProgramState
            The program's accumulating state.

        Raises
        ------
        QiecDiagnosticError
            If the expression is not real-valued, or the step lies in a
            grouped marginalization scope.
        """
        value = self._let_value(step.value, scope, state, step)
        type_ = self._value_type(value, scope.context(), step.value)
        if type_ != REAL:
            self._fail(
                step,
                phrase(
                    f"score {step.name!r} has type ",
                    mention_type(type_),
                    "; a score is a Real",
                ),
                code="qiec-program",
            )
        binder = self._bind_step(scope, step.name, REAL, Return(value=value), step)
        weight = self._primitive(
            "as_weight",
            (Var(local=binder),),
            step,
            ("programs", state.declaration.name, "scores", step.name),
        )
        weight_scope = _weight_scope(scope)
        if weight_scope is None:
            self._add_score(state.score, weight, scope, state, step)
            return
        if weight_scope.group is not None and weight_scope.latent is not None:
            raise _JointWeight(weight_scope.latent)
        if weight_scope.group is not None:
            self._fail(
                step,
                f"score {step.name!r} lies inside a grouped marginalization; a "
                "scalar factor has no group to belong to",
                code="qiec-program",
            )
        assert weight_scope.weight_instance_cell[0] is not None
        self._add_weight(
            weight_scope.weight_instance_cell[0], weight, scope, state, step
        )

    def _let_value(
        self: _Elaborator,
        expr: LetExprNode,
        scope: _Scope,
        state: _ProgramState,
        node: object,
    ) -> Value:
        """Lower a let expression, declaring its free names as inputs.

        Parameters
        ----------
        expr : LetExprNode
            The expression.
        scope : _Scope
            The scope.
        state : _ProgramState
            The program's accumulating state.
        node : object
            The source node.

        Returns
        -------
        Value
            The lowered value.
        """
        expr = self._hoist_function_calls(expr, scope, state, node)
        expr = self._hoist_computation_calls(expr, scope, state, node)
        context = scope.context()
        has_local_trace = False

        def checked_trace(call: LetExprMethodCall) -> bool:
            nonlocal has_local_trace
            if call.method != "trace":
                return False
            if not call.args:
                return True
            accepted = self._arrow_orientation(call.receiver, context) is not None
            has_local_trace |= accepted
            return accepted

        chart = _chart_construct(expr, checked=checked_trace)
        if chart is not None:
            self._fail(
                node,
                f"let:chart; {chart} has no elaboration yet; deduction charts "
                "are a logic-programming construct outside the program calculus",
                code=GAP_CODE,
            )
        host_only = next(
            (
                candidate.func
                for candidate in walk_let_expr(expr)
                if isinstance(candidate, LetExprCall)
                and candidate.func in HOST_ONLY_BUILTINS
            ),
            None,
        )
        if host_only is not None:
            self._fail(
                node,
                f"builtin {host_only!r} is available only to native eager "
                "execution and has no checked QIEC lowering",
                code="qiec-builtin:host-only",
            )
        unknown = _unknown_call(
            expr,
            self._lambda_macros,
            self.distribution_families,
            known=lambda call: self._known_call(call, context),
        )
        if unknown is not None:
            local = scope.lookup(unknown)
            if (
                local is not None
                and local.type in (REAL, INT)
                and unknown in free_let_callees(expr)
            ):
                self._fail(
                    node,
                    phrase(
                        f"let-expression callee {unknown!r} has numeric type ",
                        mention_type(local.type),
                        " and cannot be called",
                    ),
                    code="qiec-program",
                )
            self._fail(
                node,
                f"let:call:unknown:{unknown}; the call `{unknown}(...)` names no "
                "builtin, lambda, or computation; a host function reached by "
                "name has no elaboration",
                code=GAP_CODE,
            )
        # A checked trace's argument is an object name, not a host datum.
        scanned = expr
        if has_local_trace:
            scanned = map_let_expr(
                expr,
                lambda term: (
                    term.with_(args=())
                    if isinstance(term, LetExprMethodCall)
                    and term.args
                    and checked_trace(term)
                    else term
                ),
            )
        free_names = _free_let_names(scanned)
        free = frozenset(
            name
            for name in free_names
            if scope.reads(name) is None
            and name not in self._lambda_macros
            and not self._names_a_constant(name)
            and not (
                name.endswith(".dagger")
                and self._arrow_orientation(LetExprVar(name=name), context) is not None
            )
        )
        fixed, reduced, tensor_inputs, _ = _unify_free_shapes(
            expr,
            free,
            lambda name: (
                local.type if (local := scope.lookup(name)) is not None else None
            ),
            lambda name: self._batch_of(name, state),
        )
        for name in free_names:
            if name not in free or scope.reads(name) is not None:
                continue
            inferred = state.input_shapes.get(name)
            axis = inferred[1] if inferred is not None else None
            type_ = self._input_type(name, state)
            axes = (
                (axis.name,) if axis is not None and name not in state.tables else None
            )
            if name not in state.tables and name in fixed:
                dimensions = fixed[name]
                if axis is not None and dimensions != (axis.size,):
                    self._fail(
                        node,
                        phrase(
                            f"host datum {name!r} is combined here with a value of "
                            "shape ",
                            mention_type(tensor_type(REAL, dimensions)),
                            ", but "
                            f"the plated step reading it ranges over "
                            f"{axis.name!r}; the two uses disagree on its extent",
                        ),
                        code="qiec-program",
                    )
                element = inferred[0] if inferred is not None else REAL
                type_ = tensor_type(element, dimensions)
                axes = None
            elif name not in state.tables and name in tensor_inputs and axis is None:
                self._fail(
                    node,
                    f"host datum {name!r} needs {tensor_inputs[name]}. "
                    "Declare its tensor type in the program's parameters",
                    code="qiec-program",
                )
            elif name not in state.tables and name in reduced and axis is None:
                self._fail(
                    node,
                    f"host datum {name!r} is reduced here, but nothing fixes its "
                    "shape: no value of known shape is combined with it "
                    "elementwise and no plated step reads it. State the extent "
                    "it ranges over by combining it elementwise with a value over "
                    f"that object, or by reading it entrywise in a factor, as in "
                    f"`factor i : <Object> in {name}[i]`",
                    code="qiec-program",
                )
            self._declare_parameter(
                name,
                type_,
                "data",
                scope,
                state,
                node,
                axes=axes,
                objects=None
                if axes is None or axis is None
                else plate_objects(self, (axis,)),
            )
            split = tensor_shape(type_)
            if split is not None and name not in state.tables:
                state.batch_shapes[name] = tuple(split[1])
        for base, gathered in free_gathers(scanned):
            self._size_read_axes(base, gathered, scope, state)
        statics = (*state.static_binders, *state.extents.values())
        path = ("programs", state.declaration.name, "lets")
        # A function value a collection operation applies is a traversal,
        # bound as a step of its own before the expression reads it.
        hoisted, expr = self._normal_expression(
            expr, statics, scope.context(), (*path, getattr(node, "line", 0))
        )
        for name, bound in hoisted:
            context = scope.context()
            if isinstance(bound, QiecComputation):
                computation = self._lower_computation(
                    bound, statics, context, path, None
                )
                try:
                    type_ = infer_computation(
                        computation, self.registry, context
                    ).result
                except (
                    KernelError,
                    TypeError,
                    ValueError,
                    dx.ValidationError,
                ) as error:
                    self._fail_kernel(bound, error)
            else:
                value = self._lower_value(bound, statics, context, None, path)
                type_ = self._value_type(value, context, bound)
                computation = Return(value=value)
            self._bind_step(scope, name, type_, computation, node)
        return self._lower_value(expr, statics, scope.context(), None, path)

    def _arrow_annotation(
        self: _Elaborator, written: QiecTypeExpr
    ) -> _FiniteArrow | None:
        """Read `Mor[A, B]` as a local finite table's orientation."""
        if (
            not isinstance(written, QiecTypeApplication)
            or written.constructor != "Mor"
            or written.constructor in self.families
        ):
            return None
        if self._program_state is None:
            self._fail(
                written,
                "Mor[A, B] orients a finite table inside a program",
                code="qiec-arrow",
            )
        if written.indices or len(written.static_arguments) != 2:
            self._fail(written, "Mor takes a domain and a codomain", code="qiec-arrow")
        endpoints: list[_ArrowEndpoint] = []
        for argument in written.static_arguments:
            if not isinstance(argument, QiecTypeName):
                self._fail(
                    argument,
                    "a finite arrow endpoint must name a FinSet object",
                    code="qiec-arrow",
                )
            info = self._program_objects.get(argument.name)
            if info is None or not info.finite or info.extent is None:
                self._fail(
                    argument,
                    f"finite arrow endpoint {argument.name!r} is not a FinSet object",
                    code="qiec-arrow",
                )
            endpoints.append(self._arrow_endpoint(self._axis(argument.name, argument)))
        return _FiniteArrow(endpoints[0], endpoints[1])

    def _arrow_endpoint(self: _Elaborator, axis: PlateAxis) -> _ArrowEndpoint:
        info = self._program_objects[axis.name]
        return _ArrowEndpoint(info.arrow_factors or (axis,), axis.size, axis.name)

    def _product_arrow_endpoint(
        self: _Elaborator, factors: tuple[PlateAxis, ...], node: object
    ) -> _ArrowEndpoint:
        if len(factors) == 1:
            (axis,) = factors
            return _ArrowEndpoint(factors, axis.size, axis.name)
        extents = tuple(_fixed_extent(factor.size) for factor in factors)
        if any(extent is None for extent in extents):
            self._fail(
                node,
                "a product of local finite arrow endpoints needs fixed factor extents",
                code="qiec-arrow",
            )
        return _ArrowEndpoint(factors, _extent(prod(cast(tuple[int, ...], extents))))

    def _intrinsic_fan(
        self: _Elaborator, call: LetExprCall, context: CheckContext
    ) -> bool:
        """A user-defined, imported, or local callable takes precedence over fan."""
        return (
            call.func == "fan"
            and self._program_state is not None
            and context.local_type(call.func) is None
            and call.func not in PURE_BUILTINS
            and call.func not in self.distribution_families
            and call.func not in self._lambda_macros
            and call.func not in self.computation_signatures
            and call.func not in self._program_declarations
            and call.func not in self._program_morphisms
            and call.func not in self._program_lets
            and self._value_name_candidates(call.func) == ((), None)
        )

    def _arrow_orientation(
        self: _Elaborator, expression: LetExprNode, context: CheckContext
    ) -> _FiniteArrow | None:
        """Read orientation from an annotation, binding, or composition."""
        if isinstance(expression, QiecAnnotatedValue):
            annotation = self._arrow_annotation(expression.type_expr)
            if annotation is not None:
                inherited = self._arrow_orientation(expression.value, context)
                if inherited is not None and inherited != annotation:
                    self._fail(
                        expression,
                        "an annotation cannot change a finite arrow's endpoints",
                        code="qiec-arrow",
                    )
                return annotation
            return self._arrow_orientation(expression.value, context)
        if isinstance(expression, LetExprVar) and self._program_state is not None:
            binding = self._program_state.arrows.get(expression.name)
            if binding is not None and binding[0] is next(
                (
                    local
                    for local in reversed(context.locals)
                    if local.name == expression.name
                ),
                None,
            ):
                return binding[1]
        operation = self._arrow_operation(expression, context)
        return None if operation is None else operation.arrow

    def _arrow_operation(
        self: _Elaborator, expression: LetExprNode, context: CheckContext
    ) -> _ArrowOperation | None:
        """Check a local arrow operator while leaving other name uses in scope."""

        def oriented(operand: LetExprNode, operator: str) -> _FiniteArrow:
            arrow = self._arrow_orientation(operand, context)
            if arrow is None:
                self._fail(
                    operand,
                    f"finite arrow {operator} needs oriented operands. Annotate the table as (value : Mor[Domain, Codomain])",
                    code="qiec-arrow",
                )
            return arrow

        if isinstance(expression, LetExprBinOp) and expression.op in (">>", "<<", "@"):
            if self._program_state is None:
                self._fail(
                    expression,
                    "local finite arrows compose inside a program",
                    code="qiec-arrow",
                )
            operator = "tensor product" if expression.op == "@" else "composition"
            left = oriented(expression.left, operator)
            right = oriented(expression.right, operator)
            operands = ((expression.left, left), (expression.right, right))
            if expression.op == "@":
                return _ArrowOperation(
                    "tensor",
                    operands,
                    _FiniteArrow(
                        self._product_arrow_endpoint(
                            left.domain.factors + right.domain.factors, expression
                        ),
                        self._product_arrow_endpoint(
                            left.codomain.factors + right.codomain.factors, expression
                        ),
                    ),
                )
            first, second = (left, right) if expression.op == ">>" else (right, left)
            if first.codomain != second.domain:
                self._fail(
                    expression,
                    f"cannot compose a finite arrow into {first.codomain.name!r} with one from {second.domain.name!r}",
                    code="qiec-arrow",
                )
            return _ArrowOperation(
                "compose", operands, _FiniteArrow(first.domain, second.codomain)
            )

        if self._program_state is None:
            return None
        if isinstance(expression, LetExprCall) and self._intrinsic_fan(
            expression, context
        ):
            if expression.arg_names:
                self._fail(
                    expression,
                    "finite arrow fan takes positional operands",
                    code="qiec-arrow",
                )
            if not expression.args:
                self._fail(
                    expression,
                    "finite arrow fan needs at least one operand",
                    code="qiec-arrow",
                )
            operands = tuple((arg, oriented(arg, "fan")) for arg in expression.args)
            domain = operands[0][1].domain
            for arg, arrow in operands[1:]:
                if arrow.domain != domain:
                    self._fail(
                        arg,
                        f"finite arrow fan needs one domain, got {domain.name!r} and {arrow.domain.name!r}",
                        code="qiec-arrow",
                    )
            if len(operands) == 1:
                return _ArrowOperation("fan", operands, operands[0][1])
            codomain = self._product_arrow_endpoint(
                tuple(
                    factor for _, arrow in operands for factor in arrow.codomain.factors
                ),
                expression,
            )
            return _ArrowOperation("fan", operands, _FiniteArrow(domain, codomain))

        receiver = None
        if isinstance(expression, LetExprProjection) and expression.label == "dagger":
            receiver = expression.record
        elif (
            isinstance(expression, LetExprVar)
            and expression.name.endswith(".dagger")
            and context.local_type(expression.name) is None
        ):
            receiver = expression.with_(name=expression.name.removesuffix(".dagger"))
        if receiver is not None:
            arrow = self._arrow_orientation(receiver, context)
            if arrow is not None:
                return _ArrowOperation(
                    "dagger",
                    ((receiver, arrow),),
                    _FiniteArrow(arrow.codomain, arrow.domain),
                )

        if (
            isinstance(expression, LetExprMethodCall)
            and expression.method == "trace"
            and expression.args
        ):
            arrow = self._arrow_orientation(expression.receiver, context)
            if arrow is None:
                return None
            argument = expression.args[0] if len(expression.args) == 1 else None
            if not isinstance(argument, LetExprVar):
                self._fail(
                    expression,
                    "finite arrow trace takes one finite object name",
                    code="qiec-arrow",
                )
            info = self._program_objects.get(argument.name)
            if info is None or not info.finite or info.extent is None:
                self._fail(
                    argument,
                    f"trace object {argument.name!r} is not a finite object",
                    code="qiec-arrow",
                )
            feedback = self._axis(argument.name, argument)
            domain, codomain = arrow.domain.factors, arrow.codomain.factors
            if (
                len(domain) < 2
                or len(codomain) < 2
                or domain[0] != feedback
                or codomain[0] != feedback
            ):
                self._fail(
                    expression,
                    f"finite arrow trace requires {feedback.name!r} as the first factor of both product endpoints, got {arrow.domain.name!r} and {arrow.codomain.name!r}",
                    code="qiec-arrow",
                )
            result = _FiniteArrow(
                self._product_arrow_endpoint(domain[1:], expression),
                self._product_arrow_endpoint(codomain[1:], expression),
            )
            return _ArrowOperation(
                "trace", ((expression.receiver, arrow),), result, feedback
            )
        return None

    def _arrow_uses_noisy_or(
        self: _Elaborator, expression: LetExprNode, operation: _ArrowOperation
    ) -> bool:
        """Choose the supported denotation from the active composition rule."""
        state = self._program_state
        assert state is not None
        active = None
        for statement in self.source.syntax.statements:
            if (
                isinstance(statement, ProgramDecl)
                and statement.name == state.declaration.name
            ):
                break
            if isinstance(statement, CompositionDecl):
                active = statement
        if active is None:
            return True
        if active.registry_name in {"real", "product_fuzzy"} and not active.body:
            return active.registry_name == "product_fuzzy"
        if operation.kind in ("dagger", "trace") and (
            active.registry_name == "material_impl"
            or (active.body and active.level != "algebra")
        ):
            self._fail(
                expression,
                f"finite arrow {operation.kind} requires an algebra-level composition rule, got {active.name!r}",
                code="qiec-arrow",
            )
        self._fail(
            expression,
            f"finite arrow composition has no checked lowering for composition rule {active.name!r}",
            code="qiec-arrow",
        )

    def _function_morphism(self: _Elaborator, name: str) -> MorphismDecl | None:
        """The learned-function declaration a name denotes, if any.

        Parameters
        ----------
        name : str
            The name.

        Returns
        -------
        MorphismDecl | None
            The ``[role=function]`` morphism of that name, else ``None``.
        """
        morphism = self._program_morphisms.get(name)
        if morphism is None or _option_value(morphism.options, "role") != "function":
            return None
        return morphism

    def _hoist_function_calls(
        self: _Elaborator,
        expr: LetExprNode,
        scope: _Scope,
        state: _ProgramState,
        node: object,
    ) -> LetExprNode:
        """Bind every learned-function call in a let expression on its own.

        Each call ``f(a, b)`` of a ``[role=function]`` morphism is
        elaborated, innermost first, to its network applied to its
        arguments and bound to a fresh name in the scope, and the
        expression reads that name in its place.

        Parameters
        ----------
        expr : LetExprNode
            The expression.
        scope : _Scope
            The scope the calls bind in.
        state : _ProgramState
            The program's accumulating state.
        node : object
            The source node.

        Returns
        -------
        LetExprNode
            The expression with every learned-function call replaced.

        Raises
        ------
        QiecDiagnosticError
            If a call lies under a ``factor`` or lambda binder, or its
            arguments do not fit the function's domain.
        """
        calls = [
            candidate
            for candidate in walk_let_expr(expr)
            if isinstance(candidate, LetExprCall)
            and self._function_morphism(candidate.func) is not None
        ]
        if not calls:
            return expr
        for binder in walk_let_expr(expr):
            if not isinstance(binder, LetExprFactor | LetExprLambda):
                continue
            inner = next(
                (
                    candidate.func
                    for candidate in walk_let_expr(binder)
                    if isinstance(candidate, LetExprCall)
                    and self._function_morphism(candidate.func) is not None
                ),
                None,
            )
            if inner is not None:
                self._fail(
                    node,
                    f"the learned function {inner!r} is called inside a factor or "
                    "lambda body; call it in a let of its own and read the result "
                    "there",
                    code="qiec-program",
                )

        def hoist(candidate: LetExprNode) -> LetExprNode:
            """Bind one learned call before the enclosing pure expression.

            Parameters
            ----------
            candidate : LetExprNode
                Visited expression node.

            Returns
            -------
            LetExprNode
                Reference to the bound call, or the unchanged pure node.
            """
            if not isinstance(candidate, LetExprCall):
                return candidate
            morphism = self._function_morphism(candidate.func)
            if morphism is None:
                return candidate
            if candidate.arg_names:
                self._fail(
                    candidate,
                    f"learned function {candidate.func!r} requires positional arguments",
                    code="qiec-program",
                )
            value, type_ = self._function_call(morphism, candidate, scope, state, node)
            serial = state.function_calls_cell[0]
            state.function_calls_cell[0] += 1
            name = f"{candidate.func}__call{serial}"
            self._bind_step(scope, name, type_, Return(value=value), node)
            return LetExprVar(name=name)

        return map_let_expr(expr, hoist)

    def _known_call(
        self: _Elaborator, call: LetExprCall, context: CheckContext
    ) -> bool:
        """Whether a let-expression call is an intrinsic fan or a constructor.

        Parameters
        ----------
        call : LetExprCall
            The call.
        context : CheckContext
            The typing context it is read in.

        Returns
        -------
        bool
            Whether the call fans an intrinsic over its operand or names
            a constructor.
        """
        return self._intrinsic_fan(call, context) or bool(
            self._constructor_candidates(call.func)
        )

    def _hoist_computation_calls(
        self: _Elaborator,
        expr: LetExprNode,
        scope: _Scope,
        state: _ProgramState,
        node: object,
    ) -> LetExprNode:
        """Bind every computation call in a let expression on its own.

        A call ``f(a, b)`` or ``f[S](a, b)`` of a computation that the pure
        layer does not otherwise define (a builtin, family, macro or
        constructor of the same name keeps its meaning) is elaborated,
        innermost first, as the step ``let fresh <- f(a, b)`` would be, and
        the expression reads ``fresh`` in its place. A call under a ``factor`` or lambda
        binder may read the bound names, so no step can hold it, and the
        expression is left as written.

        Parameters
        ----------
        expr : LetExprNode
            The expression.
        scope : _Scope
            The scope the calls bind in.
        state : _ProgramState
            The program's accumulating state.
        node : object
            The source node.

        Returns
        -------
        LetExprNode
            The expression with every computation call replaced.

        Raises
        ------
        QiecDiagnosticError
            If a called computation performs effects, which only a call
            step may perform, or the call does not fit its signature.
        """
        context = scope.context()

        def computation_call(candidate: LetExprNode) -> bool:
            if (
                isinstance(candidate, QiecConstructorValue)
                and not candidate.field_names
                and candidate.constructor in self.computation_signatures
            ):
                # A name that is also a constructor or a kernel is left to
                # the value it could be, which refuses the ambiguity.
                kernel = TENSOR_KERNELS.get(candidate.constructor)
                return (
                    kernel is None or not kernel.surface
                ) and not self._constructor_candidates(candidate.constructor)
            return (
                isinstance(candidate, LetExprCall)
                and not candidate.arg_names
                and candidate.func in self.computation_signatures
                and not _pure_layer_call(
                    candidate,
                    self._lambda_macros,
                    self.distribution_families,
                    known=lambda call: self._known_call(call, context),
                )
            )

        if not any(computation_call(item) for item in walk_let_expr(expr)):
            return expr
        if any(
            computation_call(item)
            for binder in walk_let_expr(expr)
            if isinstance(binder, LetExprFactor | LetExprLambda)
            for item in walk_let_expr(binder)
        ):
            return expr

        def hoist(candidate: LetExprNode) -> LetExprNode:
            """Bind one computation call before the enclosing expression.

            Parameters
            ----------
            candidate : LetExprNode
                Visited expression node.

            Returns
            -------
            LetExprNode
                Reference to the bound call, or the unchanged node.
            """
            if not computation_call(candidate):
                return candidate
            call = positional_application(candidate)
            assert call is not None
            signature = self.computation_signatures[call.callee]
            if signature.effects.entries or signature.effects.tail is not None:
                self._fail(
                    candidate,
                    phrase(
                        f"`{call.callee}` performs effects (",
                        mention_row(signature.effects, self.registry.instance_names),
                        "); bind its result with `<-` in a statement of its own",
                    ),
                    code="qiec-program",
                )
            name = call_binding_name(call, state.computation_call_names)
            state.computation_call_names.append(name)
            self._elaborate_call(
                CallStep(name=name, call=call, line=call.line, col=call.col),
                scope,
                state,
            )
            return LetExprVar(name=name, line=call.line, col=call.col)

        return map_let_expr(expr, hoist)

    def _function_call(
        self: _Elaborator,
        morphism: MorphismDecl,
        call: LetExprCall,
        scope: _Scope,
        state: _ProgramState,
        node: object,
    ) -> tuple[Value, TypeExpr]:
        """Elaborate one call of a learned function to its network.

        The network's layers are affine maps whose weights and biases
        are program inputs named after the function, as a network
        kernel's are: ``<f>_param_layer<k>_weight`` and
        ``<f>_param_layer<k>_bias`` for each hidden layer, under the
        declared activation, then ``<f>_param_weight`` and
        ``<f>_param_bias`` for the output layer, under the declared
        output nonlinearity. An identity network applies only the
        output nonlinearity.

        Parameters
        ----------
        morphism : MorphismDecl
            The ``[role=function]`` declaration.
        call : LetExprCall
            The call, its arguments already free of learned-function
            calls.
        scope : _Scope
            The scope.
        state : _ProgramState
            The program's accumulating state.
        node : object
            The source node.

        Returns
        -------
        tuple[Value, TypeExpr]
            The image and its type: ``Real`` for a one-wide codomain,
            else ``Real[Fin width]``.

        Raises
        ------
        QiecDiagnosticError
            If the call's arity or an argument's width differs from the
            domain's factors, an argument is not a real scalar or vector,
            or a side has no fixed real width.
        """
        name = call.func
        widths: list[int] = []
        for factor in _factors(morphism.domain):
            info = (
                self._program_objects.get(factor.name)
                if isinstance(factor, TypeName)
                else None
            )
            width = (
                None
                if info is None or info.real_width is None
                else _fixed_extent(info.real_width)
            )
            if width is None:
                self._fail(
                    node,
                    f"the learned function {name!r} has a domain factor with no "
                    "fixed real width",
                    code="qiec-program",
                )
            widths.append(width)
        codomain = morphism.codomain
        info = (
            self._program_objects.get(codomain.name)
            if isinstance(codomain, TypeName)
            else None
        )
        out_width = (
            None
            if info is None or info.real_width is None
            else _fixed_extent(info.real_width)
        )
        if out_width is None:
            self._fail(
                node,
                f"the learned function {name!r} has a codomain with no fixed real "
                "width",
                code="qiec-program",
            )
        if len(call.args) != len(widths):
            self._fail(
                node,
                f"the learned function {name!r} takes {len(widths)} argument(s), "
                f"one per factor of its domain, but is called with "
                f"{len(call.args)}",
                code="qiec-program",
            )
        sequence_kind = sequence_source_kind(morphism)
        if sequence_kind is not None:
            return self._sequence_function_call(
                morphism,
                sequence_kind,
                call,
                widths[0],
                out_width,
                scope,
                state,
                node,
            )
        sources: list[Value] = []
        for position, (argument, width) in enumerate(
            zip(call.args, widths, strict=True)
        ):
            if (
                isinstance(argument, LetExprVar)
                and scope.lookup(argument.name) is None
                and argument.name not in self._lambda_macros
            ):
                # A host datum passed straight to the function takes the
                # type of the domain factor it fills.
                self._declare_parameter(
                    argument.name,
                    REAL if width == 1 else tensor_type(REAL, (_extent(width),)),
                    "data",
                    scope,
                    state,
                    node,
                )
            value = self._let_value(argument, scope, state, node)
            type_ = self._value_type(value, scope.context(), argument)
            shape = tensor_shape(type_)
            if type_ == REAL:
                given: int | None = 1
            elif (
                shape is not None
                and shape[0] == REAL
                and len(shape[1]) == 1
                and isinstance(shape[1][0], IndexLiteral)
            ):
                given = int(shape[1][0].value)
            else:
                given = None
            if given != width:
                self._fail(
                    node,
                    phrase(
                        f"argument {position} of the learned function {name!r} has "
                        "type ",
                        mention_type(type_),
                        f", but its domain factor is a {width}-wide real vector",
                    ),
                    code="qiec-program",
                )
            sources.append(value)
        output = _option_value(morphism.options, "output") or "identity"
        result: TypeExpr = (
            REAL if out_width == 1 else tensor_type(REAL, (_extent(out_width),))
        )
        result_shape: tuple[IndexTerm, ...] | None = (
            None if out_width == 1 else (_extent(out_width),)
        )
        path = ("programs", state.declaration.name, "functions", name)
        if _source_kind(morphism) == "identity":
            if len(sources) != 1:
                self._fail(
                    node,
                    f"the identity function {name!r} has a product domain",
                    code="qiec-program",
                )
            image: Value = sources[0]
        else:
            activation = str(_option_value(morphism.options, "activation") or "tanh")
            fan_in = sum(widths)
            for depth, hidden in enumerate(self._hidden_widths(morphism, node)):
                layer_weight = self._declare_parameter(
                    f"{name}_param_layer{depth}_weight",
                    tensor_type(REAL, (_extent(hidden), _extent(fan_in))),
                    "weight",
                    scope,
                    state,
                    node,
                    axes=(f"{name}_layer{depth}_row", f"{name}_layer{depth}_col"),
                )
                layer_bias = self._declare_parameter(
                    f"{name}_param_layer{depth}_bias",
                    tensor_type(REAL, (_extent(hidden),)),
                    "bias",
                    scope,
                    state,
                    node,
                    axes=(f"{name}_layer{depth}_row",),
                )
                hidden_type = tensor_type(REAL, (_extent(hidden),))
                sources = [
                    self._primitive(
                        activation,
                        (
                            AffineMap(
                                weight=Var(local=layer_weight),
                                bias=Var(local=layer_bias),
                                sources=tuple(sources),
                                row_offset=0,
                                rows=hidden,
                                transform="identity",
                                result_type=hidden_type,
                            ),
                        ),
                        node,
                        (*path, "layers", depth),
                        (_extent(hidden),),
                    )
                ]
                fan_in = hidden
            weight = self._declare_parameter(
                f"{name}_param_weight",
                tensor_type(REAL, (_extent(out_width), _extent(fan_in))),
                "weight",
                scope,
                state,
                node,
                axes=(f"{name}_param_row", f"{name}_param_col"),
            )
            bias = self._declare_parameter(
                f"{name}_param_bias",
                tensor_type(REAL, (_extent(out_width),)),
                "bias",
                scope,
                state,
                node,
                axes=(f"{name}_param_row",),
            )
            image = AffineMap(
                weight=Var(local=weight),
                bias=Var(local=bias),
                sources=tuple(sources),
                row_offset=0,
                rows=out_width,
                transform="identity",
                result_type=result,
            )
        if output != "identity":
            image = self._primitive(
                str(output), (image,), node, (*path, "output"), result_shape
            )
        return image, result

    def _batch_of(self: _Elaborator, name: str, state: _ProgramState) -> _Shape:
        """The plate extents a bound name ranges over.

        Parameters
        ----------
        name : str
            The name.
        state : _ProgramState
            The program's accumulating state.

        Returns
        -------
        _Shape
            A site's batch extents, a plated input's or let's recorded
            extents, else none.
        """
        known = state.batch_shapes.get(name)
        if known is not None:
            return known
        for site in state.sites:
            if site.name == name:
                return tuple(axis.size for axis in site.batch)
        return ()

    def _record_batch(
        self: _Elaborator,
        name: str,
        expr: LetExprNode,
        scope: _Scope,
        state: _ProgramState,
    ) -> None:
        """Record the plate extents a let's value ranges over.

        Parameters
        ----------
        name : str
            The let's name.
        expr : LetExprNode
            Its expression, whose free names are already declared.
        scope : _Scope
            The scope.
        state : _ProgramState
            The program's accumulating state.
        """
        _, _, _, extents = _unify_free_shapes(
            expr,
            frozenset(),
            lambda read: (
                local.type if (local := scope.lookup(read)) is not None else None
            ),
            lambda read: self._batch_of(read, state),
        )
        state.batch_shapes[name] = extents

    def _input_type(self: _Elaborator, name: str, state: _ProgramState) -> TypeExpr:
        """The type a free name read by a let expression is declared at.

        Parameters
        ----------
        name : str
            The name.
        state : _ProgramState
            The program's accumulating state, whose inferred shapes say
            which plate the name's values range over.

        Returns
        -------
        TypeExpr
            For a name some let gathers from, a table: the tensor of its
            element over one open extent per axis a gather indexes, and
            per axis of a row when the gathered rows fill a vector-valued
            family parameter, each a static binder of the program that a
            run reads off the data. Otherwise ``Int`` or ``Real`` when the name reaches no
            plated step, else the tensor of that element over the
            plate's first batch axis. A name pinned for a scan cell
            specialized to its scanning program has the pinned type.
        """
        pinned = self._pinned_types.get(name)
        if pinned is not None:
            return pinned
        element, axis = state.input_shapes.get(name, (REAL, None))
        rank = state.tables.get(name)
        if rank is not None:
            rank += state.table_events.get(name, 0)
            return tensor_type(element, self._open_extents(name, rank, state))
        if axis is None:
            return element
        return tensor_type(element, (axis.size,))

    def _table_event_ranks(
        self: _Elaborator, declaration: ProgramDecl, tables: Mapping[str, int]
    ) -> dict[str, int]:
        """The axes each table's rows carry, read off the draws they fill.

        A let that only gathers rows from a table, as in ``let row_cuts =
        cuts[participant_idx]``, and fills a family parameter of rank r
        with them, gathers vectors (or matrices) of that rank: the table
        has r further axes after the ones a gather indexes.

        Parameters
        ----------
        declaration : ProgramDecl
            The program.
        tables : Mapping[str, int]
            The gathered tables, with the axes a gather indexes.

        Returns
        -------
        dict[str, int]
            Each table whose rows fill a vector-valued parameter, with the
            rank of one row.
        """
        if not tables:
            return {}
        gathers: dict[str, str] = {}
        steps: list[ProgramStep] = []

        def collect(body: Sequence[ProgramStep]) -> None:
            """Gather a body's steps, marginalization scopes included.

            Parameters
            ----------
            body : Sequence[ProgramStep]
                The steps.
            """
            for step in body:
                steps.append(step)
                if isinstance(step, MarginalizeStep):
                    collect(step.scope)

        def gathered(value: LetExprNode | DrawArg) -> str | None:
            """Follow a gathered row through named or inline rowwise calls.

            Parameters
            ----------
            value : LetExprNode or DrawArg
                The value a let binds or a step reads.

            Returns
            -------
            str or None
                The table the row was gathered from, if any.
            """
            if isinstance(value, DrawArgName):
                return gathers.get(value.text)
            source = _row_operand(value)
            if isinstance(source, LetExprVar):
                return gathers.get(source.name)
            if isinstance(source, LetExprIndex):
                array = source.array
                while isinstance(array, LetExprIndex):
                    array = array.array
                if isinstance(array, LetExprVar) and array.name in tables:
                    return array.name
            return None

        collect(declaration.draws)
        for step in steps:
            if (
                isinstance(step, LetStep)
                and (table := gathered(step.value)) is not None
            ):
                gathers[step.name] = table
        events: dict[str, int] = {}
        for step in steps:
            if not isinstance(step, SampleStep | ObserveStep) or not step.args:
                continue
            # Resolve the family alone. A nested expression has no wire
            # argument, but its siblings still fix the event ranks.
            try:
                resolved = resolve_step_dist(
                    step.morphism,
                    None,
                    morphisms=self._program_morphisms,
                    lets=self._program_lets,
                    family_registry=frozenset(self.distribution_families),
                    target="qvr-qiec",
                )
            except StepResolutionError, TypeError:
                continue
            record = self.distribution_families.get(resolved.family)
            if record is None:
                continue
            for argument in step.args:
                if not isinstance(argument, DrawArgNamed):
                    continue
                try:
                    parameter = _semantic_family_parameter(
                        record, argument.parameter, step.morphism
                    )
                except KeyError:
                    continue
                if (
                    parameter.rank > 0
                    and (table := gathered(argument.value)) is not None
                ):
                    events[table] = max(parameter.rank, events.get(table, 0))
        return events

    def _infer_input_shapes(
        self: _Elaborator, declaration: ProgramDecl
    ) -> dict[str, tuple[TypeApplication, PlateAxis | None]]:
        """Infer the shapes of the free names let expressions read.

        A free name is a scalar unless a step plated over a batch axis
        reads a let expression that depends on it, in which case its
        values range over that axis; a name that indexes a tensor is
        integral. The inference walks the steps in order, so the first
        plated consumer of a name fixes its axis.

        Parameters
        ----------
        declaration : ProgramDecl
            The program.

        Returns
        -------
        dict[str, tuple[TypeApplication, PlateAxis | None]]
            Each free name's element type and batch axis, if any.
        """
        bound: set[str] = {parameter.name for parameter in declaration.value_parameters}
        if declaration.params is not None:
            bound.update(declaration.params)
        if declaration.type_params is not None:
            bound.update(
                parameter.name
                for parameter in declaration.type_params
                if isinstance(parameter, ScalarParam)
            )
        depends: dict[str, set[str]] = {}
        elements: dict[str, TypeApplication] = {}
        axes: dict[str, PlateAxis] = {}

        def free_of(expr: LetExprNode) -> set[str]:
            """Every free name an expression depends on, through lets.

            Parameters
            ----------
            expr : LetExprNode
                The expression.

            Returns
            -------
            set[str]
                Free names, transitively through let bindings.
            """
            found: set[str] = set()
            for name in _free_let_names(expr):
                # a path of fields reads the record local it starts at
                head = name.partition(".")[0]
                if name not in depends and name not in bound and head in bound:
                    name = head
                if name in depends:
                    found |= depends[name]
                elif (
                    name not in bound
                    and name not in self._lambda_macros
                    and not self._names_a_constant(name)
                ):
                    found.add(name)
            return found

        def visit(steps: Sequence[ProgramStep], group: PlateAxis | None) -> None:
            """Walk steps, recording dependencies and plated consumers.

            Parameters
            ----------
            steps : Sequence[ProgramStep]
                The steps.
            group : PlateAxis | None
                The grouping axis of the enclosing marginalization.
            """
            for step in steps:
                if isinstance(step, LetStep | ScoreStep):
                    if isinstance(step.value, LetExprLambda):
                        continue
                    for index_name in _index_names(step.value):
                        if index_name not in bound and index_name not in depends:
                            elements[index_name] = INT
                    depends[step.name] = free_of(step.value)
                    bound.add(step.name)
                elif isinstance(step, CallStep):
                    depends[step.name] = set().union(
                        *(free_of(argument) for argument in step.call.arguments)
                    )
                    bound.add(step.name)
                elif (
                    isinstance(step, SampleStep)
                    and step.morphism in self._program_declarations
                ):
                    # A draw from a program runs the program's steps in
                    # place, so the names they read are typed as they
                    # are read there.
                    template = self._program_declarations[step.morphism]
                    introduced: tuple[str, ...] = ()
                    try:
                        bindings = template_bindings(
                            template,
                            step.args or (),
                            {name: LetExprVar(name=name) for name in bound},
                            static_arguments=step.static_args,
                            labels=step.bindings,
                        )
                        bindings, introduced = self._specialize_program_indices(
                            template, bindings, step, "_".join(step.vars)
                        )
                        instantiated = instantiate_program(
                            template, step.vars, bindings
                        )
                    except TemplateError:
                        for name in introduced:
                            self._program_objects.pop(name, None)
                        # The elaboration of the draw reports the misfit
                        # with its location.
                        bound.update(step.vars)
                        continue
                    try:
                        visit(instantiated, group)
                    finally:
                        for name in introduced:
                            self._program_objects.pop(name, None)
                    bound.update(step.vars)
                elif isinstance(step, SampleStep | ObserveStep | MarginalizeStep):
                    names = (
                        [step.var]
                        if isinstance(step, MarginalizeStep)
                        else list(step.vars)
                    )
                    # The family fixes the plate. Read the argument names
                    # structurally below, including those in nested calls.
                    try:
                        resolved = resolve_step_dist(
                            step.morphism,
                            None,
                            morphisms=self._program_morphisms,
                            lets=self._program_lets,
                            family_registry=frozenset(self.distribution_families),
                            target="qvr-qiec",
                        )
                    except StepResolutionError, TypeError:
                        bound.update(names)
                        continue
                    record = self.distribution_families.get(resolved.family)
                    if record is None:
                        bound.update(names)
                        continue
                    morphism = self._program_morphisms.get(step.morphism)
                    # A grouped marginalization's latent is batched over
                    # its own group, so its prior's free names range over
                    # that axis as its scope's do.
                    own_group = group
                    if isinstance(step, MarginalizeStep):
                        if step.over is not None:
                            own_group = self._axis(step.over, step)
                        elif step.over_objs:
                            own_group = self._axis(step.over_objs[0], step)
                    plate = self._step_plate(step, record, morphism, own_group)
                    batch = plate.batch[0] if plate.batch else None
                    for argument in step.args or ():
                        if isinstance(row := _row_operand(argument), LetExprIndex):
                            for index in _index_names(row):
                                if index not in bound and index not in depends:
                                    elements[index] = INT
                                    if batch is not None:
                                        axes.setdefault(index, batch)
                    if batch is not None:
                        consumed = {
                            name
                            for argument in step.args or ()
                            for name in _argument_names(argument)
                        }
                        if isinstance(step, ObserveStep):
                            weight = _option_entry(step.options, "weights")
                            if isinstance(weight, OptionName):
                                consumed.add(weight.value)
                        for name in consumed:
                            for free in depends.get(name, set()):
                                axes.setdefault(free, batch)
                    bound.update(names)
                    if isinstance(step, MarginalizeStep):
                        visit(step.scope, own_group)

        visit(declaration.draws, None)
        return {
            name: (elements.get(name, REAL), axes.get(name))
            for name in set(elements) | set(axes)
        }

    def _compare_codomain(
        self: _Elaborator, declaration: ProgramDecl, scope: _Scope, state: _ProgramState
    ) -> None:
        """Compare the returned values with the program's codomain.

        A program ``p : A -> D`` returns a table of values of ``D`` over
        its plates, plates leading. A product codomain ``D1 * ... * Dk``
        returning ``k`` names compares each name with its factor, and one
        that returns several names at a codomain of one compared factor is
        refused. A factor is compared by its value type:

        - a coordinate space (``Real N``, ``Complex N``) holds vectors of
          ``N`` numbers of its coordinate type: a returned value has that
          number type, and when ``N`` exceeds one its trailing axis has
          ``N`` entries. At width one a table of any shape is a table of
          single numbers (``Real`` and ``Real[Fin 1]`` are both one value of
          ``Real 1``), so its axes keep the sizes the data give them.
          Otherwise a returned vector, or a square matrix, whose axes
          only data would size has those axes sized by ``N``: the square
          matrix reading, so ``Covariance``-shaped draws at ``Real 3``
          are three vectors of three;
        - a declared type of values holds exactly that type's values, so
          the returned type must equal it;
        - a finite set holds its elements: those of its alphabet when it
          names one, the positions ``Fin K`` when it is given by its size.

        These are the types a value of the object has as a program's input
        (`_object_element`), so what a program returns can be passed where
        its codomain is a domain.

        A returned value whose type mentions a ``Type`` binder of the
        program is compared at each instantiation instead
        (`_compare_instance_codomain`); the other factors of its codomain
        are compared here.

        Parameters
        ----------
        declaration : ProgramDecl
            The program.
        scope : _Scope
            The body's scope.
        state : _ProgramState
            The program's accumulating state.

        Raises
        ------
        QiecDiagnosticError
            At the program, if a returned value is not a value of its
            codomain factor, or several names are returned at a codomain of
            one compared factor.
        """
        if state.markov_row_cell[0] is not None:
            # A chain's row gives the weight of each next state in place of
            # the state the cell returns.
            return
        for paired in self._returned_factors(
            declaration,
            declaration.codomain,
            declaration.return_vars,
            self._program_objects,
            scope,
            declaration,
            state,
        ):
            info = _object_expr_info(paired.factor, self._program_objects)
            if info is None:
                continue
            value = self._object_element(info, declaration)
            if value is None:
                continue
            if self._other_cardinality(paired, info):
                self._refuse_other_cardinality(declaration, paired, info, value)
                continue
            if _compared_at_instances(paired, declaration):
                continue
            fits = self._returns_into(paired.type_, info, value, scope, state)
            factor = self._observe_codomain(declaration, paired, info, fits)
            if not fits:
                self._refuse_codomain(
                    declaration,
                    declaration,
                    (factor,),
                    phrase(
                        f"program {declaration.name!r} returns {paired.label} of type ",
                        mention_static(paired.type_),
                        " at its codomain ",
                        *_codomain_text(paired.factor, value),
                        ", whose values are ",
                        *_codomain_values(info, value),
                        "; return such a value, or "
                        "declare the codomain as an object of the returned values",
                    ),
                )

    def _refuse_codomain(
        self: _Elaborator,
        program: ProgramDecl,
        node: ProgramDecl | SampleStep | CallStep,
        factors: tuple[CodomainFactor, ...],
        message: Phrase,
    ) -> None:
        """Refuse a returned value that does not fit, here or at the end.

        Parameters
        ----------
        program : ProgramDecl
            The program being elaborated.
        node : ProgramDecl | SampleStep | CallStep
            Where the refusal is located.
        factors : tuple[CodomainFactor, ...]
            The factors that do not hold the values they receive.
        message : Phrase
            The diagnostic's message.

        Raises
        ------
        QiecDiagnosticError
            At the node, outside `codomain_refusals_last`.
        """
        try:
            self._fail(node, message, code="qiec-program")
        except QiecDiagnosticError as error:
            kept = _CODOMAIN_REFUSALS.get()
            if kept is None:
                raise
            error.program = program.name
            kept.append(CodomainRefusal(factors=factors, error=error))

    def _returned_factors(
        self: _Elaborator,
        program: ProgramDecl,
        codomain: ObjectExpr,
        names: tuple[str, ...],
        objects: Mapping[str, ObjectInfo],
        scope: _Scope,
        node: ProgramDecl | SampleStep | CallStep,
        state: _ProgramState,
    ) -> tuple[_ReturnedFactor, ...]:
        """Pair each factor of a codomain with the value it receives.

        A codomain of ``k`` factors receives ``k`` returned names, one per
        factor, or one name whose type is a product of ``k`` components,
        one per factor. Any other count is refused when a factor states a
        value type to compare with.

        Parameters
        ----------
        program : ProgramDecl
            The program.
        codomain : ObjectExpr
            Its codomain.
        names : tuple[str, ...]
            The names that hold the returned values.
        objects : Mapping[str, ObjectInfo]
            The objects the codomain names.
        scope : _Scope
            The scope the names are bound in.
        node : ProgramDecl | SampleStep | CallStep
            Where a refusal is located: the program declaration itself
            when it is compared there, otherwise the draw of an instance.
        state : _ProgramState
            The state of the program being elaborated.

        Returns
        -------
        tuple[_ReturnedFactor, ...]
            Each factor with the value it receives; none when the values
            cannot be paired with the factors.

        Raises
        ------
        QiecDiagnosticError
            If the values cannot be paired with the factors and a factor is
            compared.
        """
        factors = _factors(codomain)
        locals_ = [scope.lookup(name) for name in names]
        types = tuple(local.type for local in locals_ if local is not None)
        if len(types) != len(names):
            return ()
        if len(factors) == len(names):
            return tuple(
                _ReturnedFactor(
                    factor=factor, position=position, name=name, type_=type_
                )
                for position, (factor, name, type_) in enumerate(
                    zip(factors, names, types, strict=True)
                )
            )
        components = product_components(types[0]) if len(names) == 1 else None
        if components is not None and len(components) == len(factors):
            return tuple(
                _ReturnedFactor(
                    factor=factor,
                    position=position,
                    name=names[0],
                    type_=type_,
                    component=position,
                )
                for position, (factor, type_) in enumerate(
                    zip(factors, components, strict=True)
                )
            )
        compared = [
            (position, factor, info, value)
            for position, factor in enumerate(factors)
            if (info := _object_expr_info(factor, objects)) is not None
            and (value := self._object_element(info, node)) is not None
        ]
        if not compared:
            return ()
        if node is program and any(
            _mentions_type_binders(type_, program) for type_ in types
        ):
            # The count is compared where the binders are fixed.
            return ()
        returned = ", ".join(names)
        together = types[0] if len(types) == 1 else product_type(*types)
        unfit = tuple(
            self._observe_codomain(
                program,
                _ReturnedFactor(
                    factor=factor, position=position, name=returned, type_=together
                ),
                info,
                False,
                unpaired=True,
                observed=node is program,
            )
            for position, factor, info, _value in compared
        )
        if len(factors) == 1:
            _position, factor, _info, value = compared[0]
            self._refuse_codomain(
                state.declaration,
                node,
                unfit,
                phrase(
                    f"program {program.name!r} returns {len(names)} values "
                    f"({returned}) at its codomain ",
                    *_codomain_text(factor, value),
                    ", "
                    "which holds one value; declare a product codomain with one "
                    "factor per returned value",
                ),
            )
            return ()
        self._refuse_codomain(
            state.declaration,
            node,
            unfit,
            phrase(
                f"program {program.name!r} returns {len(names)} value(s) ({returned}) "
                "of type(s) ",
                *joined([mention_static(item) for item in types], ", "),
                " at a "
                f"codomain of {len(factors)} factors; return one value per factor, "
                "or one product with a component per factor",
            ),
        )
        return ()

    def _record_draw(
        self: _Elaborator,
        step: SampleStep | ObserveStep | MarginalizeStep,
        site: str,
        kind: SiteKind,
        distribution: DistributionValue,
        state: _ProgramState,
    ) -> None:
        """Keep a site's type for the draw observer, if there is one.

        Parameters
        ----------
        step : SampleStep | ObserveStep | MarginalizeStep
            The step.
        site : str
            The site's label.
        kind : SiteKind
            Whether the step samples, observes, or marginalizes.
        distribution : DistributionValue
            The checked law at the site.
        state : _ProgramState
            The program's accumulating state.
        """
        if DRAW_OBSERVER.get() is None:
            return
        record = self.distribution_families.get(distribution.name)
        state.draws.append(
            _RecordedDraw(
                site=site,
                kind=kind,
                family=distribution.name,
                line=step.line,
                col=step.col,
                type_=self._sampled_type(distribution),
                event_rank=0 if record is None else record.event_rank,
                fixed_event=(
                    record is not None
                    and record.event_rank > 0
                    and record.support != "simplex"
                ),
            )
        )

    def _report_draws(self: _Elaborator, root: _Scope, state: _ProgramState) -> None:
        """Tell the draw observer, if any, each site at its type so far.

        Parameters
        ----------
        root : _Scope
            The program body's scope, which binds its inputs.
        state : _ProgramState
            The program's accumulating state, whose fixed extents are read
            into the types.
        """
        observer = DRAW_OBSERVER.get()
        if observer is None:
            return
        substitution = self._extent_substitution(state)
        inputs: list[DataInput] = []
        for name, role in state.parameters:
            if role != "data":
                continue
            typed = substitute_type(root.locals[name].type, substitution)
            element, extents = tensor_shape(typed) or (typed, ())
            open_axes = tuple(
                size.name
                for item in extents
                if (size := self._open_extent_of(item, state)) is not None
            )
            if open_axes:
                inputs.append(
                    DataInput(
                        name=name,
                        element=element,
                        extents=extents,
                        open_axes=open_axes,
                    )
                )
        for draw in state.draws:
            type_ = substitute_type(draw.type_, substitution)
            element, extents = tensor_shape(type_) or (type_, ())
            event = {
                item.name
                for item in extents[len(extents) - draw.event_rank :]
                if isinstance(item, IndexVariable)
            }
            observer(
                ReportedDraw(
                    program=state.declaration.name,
                    site=draw.site,
                    kind=draw.kind,
                    family=draw.family,
                    step_line=draw.line,
                    step_col=draw.col,
                    element=element,
                    extents=extents,
                    event_rank=draw.event_rank,
                    codomain_length=state.codomain_lengths.get((draw.line, draw.col)),
                    length_fixed=(draw.line, draw.col) not in state.unfixed_lengths,
                    fixed_event=draw.fixed_event,
                    inputs=tuple(
                        item for item in inputs if not event.isdisjoint(item.open_axes)
                    ),
                )
            )

    def _observe_codomain(
        self: _Elaborator,
        program: ProgramDecl,
        paired: _ReturnedFactor,
        info: ObjectInfo,
        fits: bool,
        *,
        counted: bool = False,
        unpaired: bool = False,
        observed: bool = True,
    ) -> CodomainFactor:
        """Record one compared factor, and tell the codomain observer, if any.

        Parameters
        ----------
        program : ProgramDecl
            The program declaration compared.
        paired : _ReturnedFactor
            The factor and the value it receives.
        info : ObjectInfo
            The factor's shape.
        fits : bool
            Whether the value is a table of the factor's values.
        counted : bool
            Whether the value's elements are the positions of a finite set
            of another size.
        unpaired : bool
            Whether the value is all the returned values together.
        observed : bool
            Whether the program's own declaration is compared, which the
            observer is told, and not an instance of it.

        Returns
        -------
        CodomainFactor
            The factor with the value it receives.
        """
        components = product_components(paired.type_) or (paired.type_,)
        elements = tuple(_element_type(item) for item in components)
        declared = [item for item in elements if not _is_builtin_type(item)]
        width = None if info.width is None else _fixed_extent(_extent(info.width))
        record = CodomainFactor(
            program=program.name,
            program_line=program.line,
            program_col=program.col,
            position=paired.position,
            factor_line=getattr(paired.factor, "line", 0),
            factor_col=getattr(paired.factor, "col", 0),
            object_name=(
                paired.factor.name if isinstance(paired.factor, TypeName) else None
            ),
            returned=paired.name,
            returned_type=render_static(paired.type_),
            returned_type_written=(
                self._written_type(declared[0]) if len(declared) == 1 else None
            ),
            element=tuple(
                item.constructor.name
                if isinstance(item, TypeApplication) and _is_builtin_type(item)
                else "declared"
                for item in elements
            ),
            element_tree=tuple(
                node for item in elements for node in self._codomain_element_nodes(item)
            ),
            coordinate=(
                None if info.coordinates is None else render_static(info.coordinates)
            ),
            number=width,
            fits=fits,
            counted=counted,
            finite=info.finite and info.declared_type is None,
            unpaired=unpaired,
            open_axes=(
                self._open_axes(paired.type_)
                if info.coordinates is not None and width == 1
                else ()
            ),
        )
        observer = CODOMAIN_OBSERVER.get()
        if observed and observer is not None:
            observer(record)
        return record

    def _open_axes(self: _Elaborator, returned: TypeExpr) -> tuple[str, ...]:
        """The open extent of a returned vector or square matrix.

        Parameters
        ----------
        returned : TypeExpr
            The returned value's type.

        Returns
        -------
        tuple[str, ...]
            The extent's name, when only the input data fix it and it is
            the value's one axis or both of its two; else nothing.
        """
        state = self._program_state
        shape = tensor_shape(returned)
        if state is None or shape is None:
            return ()
        sizes = {self._resolved_extent(item, state) for item in shape[1]}
        if len(sizes) != 1 or len(shape[1]) > 2:
            return ()
        (size,) = sizes
        variable = self._open_extent_of(size, state)
        return () if variable is None else (variable.name,)

    def _data_sized(self: _Elaborator, extent: IndexTerm) -> bool:
        """Whether only the program's input data fix an extent.

        Parameters
        ----------
        extent : IndexTerm
            The extent.

        Returns
        -------
        bool
            Whether its resolved form is one of the program's open extents.
        """
        state = self._program_state
        return state is not None and self._open_extent_of(extent, state) is not None

    def _open_extent_of(
        self: _Elaborator, extent: IndexTerm, state: _ProgramState
    ) -> IndexVariable | None:
        """The index variable of an extent only the program's input data fix.

        Parameters
        ----------
        extent : IndexTerm
            The extent.
        state : _ProgramState
            The program's accumulating state.

        Returns
        -------
        IndexVariable | None
            The open extent it resolves to, or None when it is fixed.
        """
        size = self._resolved_extent(extent, state)
        if isinstance(size, IndexVariable) and size.name in state.open_extents:
            return size
        return None

    def _codomain_element_nodes(
        self: _Elaborator, type_: TypeExpr
    ) -> tuple[CodomainElement, ...]:
        """An element type's nodes in pre-order.

        Parameters
        ----------
        type_ : TypeExpr
            An element type: a builtin, a declared type, or a product of
            element types.

        Returns
        -------
        tuple[CodomainElement, ...]
            A product's node followed by each component's nodes, or the
            single node of a builtin or declared type.
        """
        components = product_components(type_)
        if components is not None:
            return (
                CodomainElement(kind="product", parts=len(components)),
                *(
                    node
                    for component in components
                    for node in self._codomain_element_nodes(_element_type(component))
                ),
            )
        if isinstance(type_, TypeApplication) and _is_builtin_type(type_):
            extent = fin_extent(type_)
            if extent is not None and self._data_sized(extent):
                return (CodomainElement(kind="Fin", data_sized=True),)
            size = (
                str(extent.value)
                if isinstance(extent, IndexLiteral)
                else extent.name
                if isinstance(extent, IndexVariable)
                else None
            )
            return (CodomainElement(kind=type_.constructor.name, written=size),)
        return (
            CodomainElement(
                kind="declared",
                written=self._written_type(type_),
                names=self._type_names(type_),
            ),
        )

    def _type_names(self: _Elaborator, type_: TypeExpr) -> tuple[DeclaredTypeName, ...]:
        """What a source may write for a declared type.

        Parameters
        ----------
        type_ : TypeExpr
            The type.

        Returns
        -------
        tuple[DeclaredTypeName, ...]
            The type at its arguments; for a record type, each ``record``
            declaration that names it, at the arguments that give the type.
            Empty for a type with no name, or with an argument that has none.
        """
        if isinstance(type_, TypeApplication):
            return self._names_at(type_.constructor.name, type_.arguments)
        if not isinstance(type_, RecordType):
            return ()
        found: list[DeclaredTypeName] = []
        for name in self._record_declarations:
            declared = self._record_named(name)
            if declared is None:
                continue
            telescope, record = declared
            binders = tuple(binder.name for binder in telescope)
            solved: dict[str, StaticArgument] = {}
            if not match_static(record, type_, frozenset(binders), solved) or any(
                binder not in solved for binder in binders
            ):
                continue
            found.extend(
                self._names_at(name, tuple(solved[binder] for binder in binders))
            )
        return tuple(found)

    def _names_at(
        self: _Elaborator, name: str, arguments: tuple[StaticArgument, ...]
    ) -> tuple[DeclaredTypeName, ...]:
        """A declaration at arguments, each record type among them by name.

        Parameters
        ----------
        name : str
            The declaration's name in the flat program.
        arguments : tuple[StaticArgument, ...]
            Its arguments.

        Returns
        -------
        tuple[DeclaredTypeName, ...]
            One name per choice among the declarations that name the record
            types; empty when one has none.
        """
        choices = [self._argument_names(argument) for argument in arguments]
        return tuple(
            DeclaredTypeName(name=name, arguments=chosen)
            for chosen in itertools.product(*choices)
        )

    def _argument_names(
        self: _Elaborator, argument: StaticArgument
    ) -> tuple[StaticArgument | DeclaredTypeName, ...]:
        """How a source may write one static argument of a type.

        Parameters
        ----------
        argument : StaticArgument
            The argument.

        Returns
        -------
        tuple[StaticArgument | DeclaredTypeName, ...]
            The argument itself when it reaches no record type; else its
            names (`_type_names`), empty for a builtin type at a record type.
        """
        if isinstance(argument, RecordType):
            return self._type_names(argument)
        if not isinstance(argument, TypeApplication) or all(
            self._argument_names(item) == (item,) for item in argument.arguments
        ):
            return (argument,)
        return () if _is_builtin_type(argument) else self._type_names(argument)

    def _written_type(self: _Elaborator, type_: TypeExpr) -> str | None:
        """A declared type as the root module writes it.

        Parameters
        ----------
        type_ : TypeExpr
            A declared type, without arguments.

        Returns
        -------
        str | None
            The root's own name for a type the root declares, the root's
            spelling of an imported one, or ``None`` for a type the root
            cannot name, such as one applied to arguments.
        """
        if not isinstance(type_, TypeApplication) or type_.arguments:
            return None
        flat = type_.constructor.name
        if _declaring_module(flat) is None:
            return flat
        for spelling in self.source.spellings:
            if spelling.flat == flat:
                return spelling.written
        return None

    def _object_value(
        self: _Elaborator,
        info: ObjectInfo,
        node: ObjectExpr | ProgramDecl | SampleStep | CallStep | MorphismDecl,
    ) -> TypeExpr | None:
        """The value type of an object, where the object states one.

        The same value type types a program's input at a domain factor
        and is compared with what it returns at a codomain factor.

        Parameters
        ----------
        info : ObjectInfo
            The factor's shape.
        node : ObjectExpr | ProgramDecl | SampleStep | CallStep | MorphismDecl
            The source node a diagnostic is located at.

        Returns
        -------
        TypeExpr | None
            ``Real[Fin N]`` or ``Complex[Fin N]`` for a coordinate space,
            the declared type for an object of a declared type, and
            ``None`` for any other object, such as a finite set.

        Raises
        ------
        QiecDiagnosticError
            If an object of a declared type names no type.
        """
        if info.coordinates is not None and info.width is not None:
            return tensor_type(info.coordinates, (_extent(info.width),))
        if info.declared_type is not None:
            state = self._program_state if info.in_header else None
            return self._declared_object_type(
                info.declared_type,
                node,
                ()
                if state is None
                else (*state.static_binders, *state.extents.values()),
            )
        return None

    def _report_element_parameter(
        self: _Elaborator,
        name: str,
        info: ObjectInfo,
        element: TypeExpr,
        declaration: ProgramDecl,
    ) -> None:
        """Tell the observer, if any, about an element of a finite object.

        Parameters
        ----------
        name : str
            The domain parameter.
        info : ObjectInfo
            The shape of its object.
        element : TypeExpr
            The type of the object's elements.
        declaration : ProgramDecl
            The program.
        """
        observer = ELEMENT_PARAMETER_OBSERVER.get()
        if observer is None or not info.finite:
            return
        observer(
            ElementParameter(
                program=declaration.name,
                name=name,
                type=element,
                line=declaration.line,
                col=declaration.col,
            )
        )

    def _object_element(
        self: _Elaborator,
        info: ObjectInfo,
        node: ObjectExpr | ProgramDecl | SampleStep | CallStep | MorphismDecl,
    ) -> TypeExpr | None:
        """The type of one element of an object.

        The element type is read from the object's shape, so a program's
        object parameter has the element type of the object passed for it.

        Parameters
        ----------
        info : ObjectInfo
            The object's shape.
        node : ObjectExpr | ProgramDecl | SampleStep | CallStep | MorphismDecl
            The source node a diagnostic is located at.

        Returns
        -------
        TypeExpr | None
            The object's value type where it states one (`_object_value`),
            the type of its symbols for an enumerated object or an
            alphabet, ``Fin n`` for any other finite set of ``n``
            elements, and ``None`` for an object with no element type.

        Raises
        ------
        QiecDiagnosticError
            If an object of a declared type names no type, or an
            enumerated object repeats a symbol.
        """
        value = self._object_value(info, node)
        if value is not None:
            return value
        if info.elements is not None:
            return self._declared_object_type(info.elements, node)
        if info.finite and info.extent is not None:
            return fin_type(_extent(info.extent))
        return None

    def _other_cardinality(
        self: _Elaborator, paired: _ReturnedFactor, info: ObjectInfo
    ) -> bool:
        """Whether positions ``Fin K`` are returned at a set of another size.

        Parameters
        ----------
        paired : _ReturnedFactor
            The returned value and its factor.
        info : ObjectInfo
            The factor's object.

        Returns
        -------
        bool
            Whether the factor is a finite set, both sizes are known, and
            they differ.
        """
        if not info.finite or not isinstance(info.extent, int):
            return False
        extent = fin_extent(_element_type(paired.type_))
        return isinstance(extent, IndexLiteral) and extent.value != info.extent

    def _refuse_other_cardinality(
        self: _Elaborator,
        declaration: ProgramDecl,
        paired: _ReturnedFactor,
        info: ObjectInfo,
        held: TypeExpr,
    ) -> None:
        """Refuse elements of ``Fin K`` returned at a finite set of another size.

        Parameters
        ----------
        declaration : ProgramDecl
            The program.
        paired : _ReturnedFactor
            The returned value and its factor.
        info : ObjectInfo
            The factor's object.
        held : TypeExpr
            The type of the factor's elements.

        Raises
        ------
        QiecDiagnosticError
            At the program, naming both sizes.
        """
        element = _element_type(paired.type_)
        extent = fin_extent(element)
        assert isinstance(extent, IndexLiteral)
        factor = self._observe_codomain(declaration, paired, info, False, counted=True)
        self._refuse_codomain(
            declaration,
            declaration,
            (factor,),
            phrase(
                f"program {declaration.name!r} returns {paired.label} of type ",
                mention_static(paired.type_),
                f", whose elements are the {extent.value} values of ",
                mention_static(element),
                ", at its codomain ",
                *_codomain_text(paired.factor, held),
                f", a finite set of {info.extent} elements",
            ),
        )

    def _returns_into(
        self: _Elaborator,
        returned: TypeExpr,
        info: ObjectInfo,
        value: TypeExpr,
        scope: _Scope,
        state: _ProgramState,
    ) -> bool:
        """Whether a returned type is a table of a codomain factor's values.

        Sizing the data-sized axes of a vector returned at more than one
        coordinate is part of the judgement, so a returned value that fits
        leaves them unified with the factor's width.

        Parameters
        ----------
        returned : TypeExpr
            The returned name's type.
        info : ObjectInfo
            The factor's shape.
        value : TypeExpr
            The type of the factor's values, from `_object_element`.
        scope : _Scope
            The body's scope.
        state : _ProgramState
            The program's accumulating state.

        Returns
        -------
        bool
            Whether the returned type fits the factor.
        """
        if info.coordinates is None or info.width is None:
            return self._tabulates(returned, value, scope, state)
        shape = tensor_shape(returned)
        element, axes = shape if shape is not None else (returned, ())
        if element != info.coordinates:
            return False
        width = _extent(info.width)
        single = width == IndexLiteral(value=1, sort=NAT)
        if single and not _SINGLE_NUMBER_LENGTHS.get():
            return True
        own = [self._resolved_extent(item, state) for item in axes]
        if len(own) == 1 or (len(own) == 2 and own[0] == own[1]):
            # A vector, or a square matrix over the width: every axis only
            # data would size has the width's entries.
            self._unify_extents(
                [
                    (size, width)
                    for size in own
                    if isinstance(size, IndexVariable)
                    and size.name in state.open_extents
                ],
                scope,
                state,
            )
            own = [self._resolved_extent(item, state) for item in axes]
        if single:
            return True
        trailing = own[-1] if own else None
        if isinstance(trailing, IndexVariable) and trailing.name in state.open_extents:
            self._unify_extents([(trailing, width)], scope, state)
            return True
        return trailing == width

    def _tabulates(
        self: _Elaborator,
        returned: TypeExpr,
        value: TypeExpr,
        scope: _Scope,
        state: _ProgramState,
    ) -> bool:
        """Whether a type is a table of a value type's values, plates leading.

        Parameters
        ----------
        returned : TypeExpr
            The returned name's type.
        value : TypeExpr
            The value type.
        scope : _Scope
            The body's scope.
        state : _ProgramState
            The program's accumulating state, whose data-sized extents an
            axis of the value type fixes.

        Returns
        -------
        bool
            Whether the types agree once the returned type's leading axes
            are read as plates.
        """
        shape = tensor_shape(returned)
        element, axes = shape if shape is not None else (returned, ())
        held = tensor_shape(value)
        held_element, held_axes = held if held is not None else (value, ())
        if element != held_element or len(axes) < len(held_axes):
            return False
        trailing = axes[len(axes) - len(held_axes) :]
        self._unify_extents(
            [
                (size, wanted)
                for item, wanted in zip(trailing, held_axes, strict=True)
                if isinstance(size := self._resolved_extent(item, state), IndexVariable)
                and size.name in state.open_extents
            ],
            scope,
            state,
        )
        return tuple(self._resolved_extent(item, state) for item in trailing) == tuple(
            self._resolved_extent(item, state) for item in held_axes
        )

    def _compare_instance_codomain(
        self: _Elaborator,
        template: ProgramDecl,
        statics: Mapping[str, QiecStaticArgument],
        binders: tuple[str, ...],
        objects: Mapping[str, ObjectInfo],
        node: SampleStep | CallStep,
        scope: _Scope,
        state: _ProgramState,
    ) -> None:
        """Compare an instance's returned values with its program's codomain.

        A program generic in a ``Type`` binder leaves the returned values
        whose types mention the binder uncompared at its declaration. Each
        draw fixes the binders, so the values the draw binds have the
        instance's types, and each is compared with its codomain factor by
        the judgement `_compare_codomain` applies. A top-level application
        and a host application both elaborate such a draw.

        A draw in a program that is itself generic may fix a binder at a type
        that mentions the caller's own binders. Each instance of the caller
        elaborates the draw again with those binders fixed, so the value is
        compared there.

        Parameters
        ----------
        template : ProgramDecl
            The program drawn from.
        statics : Mapping[str, QiecStaticArgument]
            The argument each static parameter of the program takes.
        binders : tuple[str, ...]
            The caller's names for the program's returned values.
        objects : Mapping[str, ObjectInfo]
            The objects the program's codomain names, its object parameters
            bound to the draw's arguments.
        node : SampleStep | CallStep
            The draw.
        scope : _Scope
            The caller's scope after the draw.
        state : _ProgramState
            The caller's state.

        Raises
        ------
        QiecDiagnosticError
            At the draw, if an instance's returned value is not a value of
            its codomain factor.
        """
        if not any(isinstance(binder, QiecTypeBinder) for binder in template.binders):
            return
        for paired in self._returned_factors(
            template,
            instantiate_header(template.codomain, statics),
            binders,
            objects,
            scope,
            node,
            state,
        ):
            info = _object_expr_info(paired.factor, objects)
            if info is None:
                continue
            value = self._object_element(info, node)
            if value is None:
                continue
            if _compared_at_instances(paired, state.declaration):
                continue
            if not self._returns_into(paired.type_, info, value, scope, state):
                self._refuse_codomain(
                    state.declaration,
                    node,
                    (
                        self._observe_codomain(
                            template, paired, info, False, observed=False
                        ),
                    ),
                    phrase(
                        f"program {template.name!r}, instantiated here, returns "
                        f"{paired.label} of type ",
                        mention_static(paired.type_),
                        " at its codomain ",
                        *_codomain_text(paired.factor, value),
                        ", whose values are ",
                        *_codomain_values(info, value),
                        "; instantiate it at a "
                        "type whose values its codomain holds, or declare the "
                        "codomain as an object of the returned values",
                    ),
                )

    def _declared_object_type(
        self: _Elaborator,
        written: QiecTypeExpr,
        node: ObjectExpr | ProgramDecl | SampleStep | CallStep | MorphismDecl,
        telescope: tuple[TelescopeBinder, ...] = (),
    ) -> TypeExpr:
        """The value type of an object declared by a declared type.

        Parameters
        ----------
        written : QiecTypeExpr
            The type as the object declaration or the header writes it.
        node : ObjectExpr | ProgramDecl | SampleStep | CallStep | MorphismDecl
            The source node a diagnostic is located at.
        telescope : tuple[TelescopeBinder, ...]
            The static binders in scope where the type is written.

        Returns
        -------
        TypeExpr
            The declared type.

        Raises
        ------
        QiecDiagnosticError
            If the name is neither an object nor a type of the module.
        """
        if isinstance(written, QiecTypeName):
            finite = finite_element_type(self, written.name)
            if finite is not None:
                return finite
        try:
            return self._lower_type(
                written.with_(
                    line=getattr(node, "line", 0), col=getattr(node, "col", 0)
                ),
                telescope,
            )
        except QiecDiagnosticError as error:
            reason = error.message if error.phrase is None else error.phrase
            if not isinstance(written, QiecTypeName):
                self._fail(
                    node,
                    phrase(
                        "`", *_mention_written(written), "` names no type: ", reason
                    ),
                    code=error.code,
                )
            offered = mention_name(written.name, quoted=True)
            self._fail(
                node,
                phrase(
                    "an object declared by ",
                    offered,
                    " denotes the values of a type, but ",
                    offered,
                    " names neither an object nor a type: ",
                    reason,
                ),
                code=error.code,
            )

    def _program_return(
        self: _Elaborator, declaration: ProgramDecl, scope: _Scope, state: _ProgramState
    ) -> tuple[Value, TypeExpr]:
        """The program's result value and type.

        Parameters
        ----------
        declaration : ProgramDecl
            The program.
        scope : _Scope
            The body's scope.
        state : _ProgramState
            The program's accumulating state.

        Returns
        -------
        tuple[Value, TypeExpr]
            The returned value, a tuple for several names, and its type.

        Raises
        ------
        QiecDiagnosticError
            If a returned name is unbound.
        """
        del state
        values: list[Value] = []
        types: list[TypeExpr] = []
        for name in declaration.return_vars:
            local = scope.lookup(name)
            if local is None:
                self._fail(
                    declaration,
                    f"program {declaration.name!r} returns unbound name {name!r}",
                    code="qiec-program",
                )
            values.append(Var(local=local))
            types.append(local.type)
        if not values:
            return LiteralValue(value=None, type=UNIT), UNIT
        if len(values) == 1:
            return values[0], types[0]
        result_type = product_type(*types)
        return TupleValue(items=tuple(values), result_type=result_type), result_type

    # ------------------------------------------------------------------
    # marginalization

    def _elaborate_marginalize(
        self: _Elaborator, step: MarginalizeStep, scope: _Scope, state: _ProgramState
    ) -> None:
        """Elaborate a marginalization block to a helper computation call.

        The helper allocates a ``Random`` instance for the latent, handles
        it with the enumeration handler, samples the latent, allocates a
        ``Weight`` instance for the scope, handles it with the collecting
        handler, runs the scope's steps, and answers ``unit``; the
        enumeration handler's answer is the block's log marginal, which
        the enclosing scope scores.

        Parameters
        ----------
        step : MarginalizeStep
            The block.
        scope : _Scope
            The enclosing scope.
        state : _ProgramState
            The program's accumulating state.

        Raises
        ------
        QiecDiagnosticError
            If the reduction is not one of ``logsumexp``, ``sum``, and
            ``mean``, a reduction is written on a latent with no finite
            support, the product group exceeds the signed index range,
            or the block lies inside a grouped marginalization without
            sharing its group's extent.
        """
        draw = _marginal_draw(step)
        if draw is not None:
            bindings, site = draw
            self._elaborate_marginal_draw(step, bindings, site, scope, state)
            return
        reduction = step.reduction or "logsumexp"
        if reduction not in MARGINAL_REDUCTIONS:
            self._fail(
                step,
                f"marginalize reduction {reduction!r} has no elaboration; the "
                f"reductions are {', '.join(MARGINAL_REDUCTIONS)}",
                code="qiec-program",
            )
        handlers = self._program_handlers()
        collect_handler = handlers[COLLECT_HANDLER]
        group: PlateAxis | None = None
        factors: tuple[PlateAxis, ...] = ()
        grouping: tuple[str, ...] | None = None
        grouping_text = ""
        if step.over is not None:
            group = self._axis(step.over, step)
            factors = (group,)
            grouping = grouping_factors((step.over,), self._nominal_factors_of)
            grouping_text = step.over
        elif step.over_objs:
            factors = tuple(self._axis(name, step) for name in step.over_objs)
            grouping = grouping_factors(step.over_objs, self._nominal_factors_of)
            grouping_text = " * ".join(step.over_objs)
            group = factors[0] if len(factors) == 1 else _product_axis(factors)
            if len(factors) > 1:
                assert isinstance(group.size, IndexLiteral)
                if group.size.value >= 1 << 63:
                    self._fail(
                        step,
                        "product group extent exceeds the signed index range",
                        code="qiec-program",
                    )
        elif step.index is not None:
            # An annotated axis that is not the family's support
            # replicates the latent: one marginal per element, which is
            # a grouping by the axis with every row its own group. An
            # axis that names the support names the latent's object.
            record = self._marginal_family(step)
            axis = self._object_axis(step.index, step)
            if record is not None and _names_support(record, axis):
                pass
            elif record is not None and record.event_rank == 0 and _enumerable(record):
                group = axis
                factors = (axis,)
                grouping = nominal_factors(step.index, self._nominal_factors_of)
                grouping_text = object_text(step.index)
        weight_scope = _weight_scope(scope)
        outer_group = weight_scope.group if weight_scope is not None else None
        block = (step.var, step.line, step.col)
        joint = block in self._joint_latents
        if joint and outer_group is not None:
            self._fail(
                step,
                f"a weight in the block of {step.var!r} reads the whole latent "
                "vector, and the block lies inside a grouped marginalization, "
                "which adds one weight per group",
                code="qiec-program",
            )
        inner = _Scope(
            outer=scope,
            group=None if joint else group,
            factors=() if joint else factors,
            grouping=None if joint else grouping,
            grouping_text="" if joint else grouping_text,
            # For a class family the annotation names its support. An
            # explicit single plate then gives the vector of class draws.
            latent=block
            if not step.over_objs and (step.over is None or step.index is not None)
            else None,
        )
        remaining = self._hoist_draws(step, scope, state)
        latent_name = step.var
        projection: Value | None = None
        if outer_group is not None:
            if group is None:
                self._fail(
                    step,
                    f"marginalization of {latent_name!r} lies inside a "
                    f"marginalization grouped over {outer_group.name!r} and must "
                    "be grouped itself to add to that group's weights",
                    code="qiec-program",
                )
            if group.size != outer_group.size:
                projection = _group_projection(factors, outer_group)
                if projection is None:
                    self._fail(
                        step,
                        f"marginalization of {latent_name!r} is grouped over "
                        f"{group.name!r} inside a marginalization grouped over "
                        f"{outer_group.name!r}; the inner group must be of the "
                        "outer's extent, identified with it position by "
                        "position, or a product with the outer axis as a factor, "
                        "projected onto it",
                        code="qiec-program",
                    )
        state.current_site_cell[0] = latent_name
        # A call that computes the law is made once, before the block, whose
        # draw reads its result.
        called = self._draws_law(step, scope) and scope.reads(step.morphism) is None
        distribution = self._step_distribution(
            step,
            scope if called else inner,
            state,
            latent_name,
            group=group,
            refinement=(
                None
                if projection is None or outer_group is None
                else (outer_group, projection)
            ),
        )
        if called:
            inner.referenced.update(local.name for local in free_locals(distribution))
        record = self.distribution_families[distribution.name]
        if not _enumerable(record) and not _holds_structured_values(
            self._sampled_type(distribution)
        ):
            # Nothing finite to sum over: the latent is drawn once per
            # position and the scope runs in the enclosing scope, which
            # is what the runtime does with such a block.
            if step.reduction is not None:
                self._fail(
                    step,
                    f"marginalize reduction {step.reduction!r} aggregates a "
                    f"finite support, which {distribution.name!r} has none of",
                    code="qiec-program",
                )
            self._elaborate_continuous_marginalize(
                step, distribution, scope, state, latent_name
            )
            return
        sampled = self._sampled_type(distribution)
        elements = group if joint else None
        if joint:
            group = None
        weight_type: TypeExpr = (
            LOG_WEIGHT if group is None else tensor_type(LOG_WEIGHT, (group.size,))
        )
        # Nested in a grouped marginalization, the block answers one
        # marginal per group position for the enclosing group's weights.
        result_type: TypeExpr = LOG_WEIGHT if outer_group is None else weight_type
        chooser = handlers[MARGINAL_HANDLERS[(outer_group is not None, reduction)]]
        if elements is not None:
            if reduction != "logsumexp":
                self._fail(
                    step,
                    f"marginalize reduction {reduction!r} aggregates one element's "
                    f"values, and a weight in the block of {latent_name!r} reads "
                    "the whole latent vector",
                    code="qiec-program",
                )
            chooser = self._joint_handler()
        # The row of a marginalized chain's cell keeps the block's weighted
        # shots, one per state, which the forward algorithm reduces.
        table = (
            state.markov_row_cell[0] == latent_name
            and weight_scope is None
            and group is None
        )
        if table:
            states = self._object_axis(state.declaration.codomain, step)
            result_type = tensor_type(LOG_WEIGHT, (states.size,))
            chooser = handlers[ENUMERATE_TABLE_HANDLER]
        path = ("programs", state.declaration.name, "marginals", latent_name)
        choice = self._local_instance(
            f"{latent_name}_choice", "Random", (), (*path, "choice")
        )
        weight = self._local_instance(
            f"{latent_name}_weight", "Weight", (weight_type,), (*path, "weight")
        )
        inner.weight_instance_cell[0] = weight
        inner.weight_type_cell[0] = weight_type
        first: Computation
        if elements is None:
            first = Perform(
                request=self._sample_request(
                    choice, latent_name, sampled, distribution, step, state
                )
            )
        else:
            first = self._joint_draw(
                choice, latent_name, sampled, distribution, elements, inner, step, state
            )
        self._record_draw(step, latent_name, "marginal", distribution, state)
        state.sites.append(
            ProgramSite(
                name=latent_name,
                kind="marginal",
                family=distribution.name,
                batch=distribution.plate.batch,
                event=distribution.plate.event,
            )
        )
        reading = self._draw_reading_of(step, scope, distribution)
        if reading is None:
            latent = Local(name=latent_name, type=sampled)
            inner.locals[latent_name] = latent
        else:
            # The handler enumerates the family's values; each is read at
            # the codomain before the scope's steps see it.
            latent = self._shared_local("step", sampled, inner.context())
            read, read_type = read_drawn(
                self, reading, Var(local=latent), sampled, step, (*path, "reading")
            )
            self._bind_step(inner, latent_name, read_type, Return(value=read), step)
        self._elaborate_steps(remaining, inner, state)
        if not inner.weights_added_cell[0]:
            # A scope adding nothing still performs on its instance, so
            # the collecting handler has the effect it handles: the
            # identity weight at the scope's type.
            self._add_weight(
                weight, self._zero_weight(weight_type, state, step), inner, state, step
            )
        collected = Handle(
            instance=weight.entry.instance,
            handler=collect_handler.id,
            computation=self._fold_steps(
                inner, Return(value=LiteralValue(value=None, type=UNIT))
            ),
            static_arguments=(weight_type,),
        )
        del self.instances[weight.name]
        del self.instances[choice.name]
        if elements is not None:
            # The joint handler weighs the scope's weight alone.
            paired = product_type(UNIT, LOG_WEIGHT)
            answer = self._shared_local("joint_answer", paired, inner.context())
            collected = Bind(
                binder=answer,
                first=collected,
                then=Return(
                    value=Projection(
                        value=Var(local=answer), position=1, result_type=LOG_WEIGHT
                    )
                ),
            )
        enumerated = Handle(
            instance=choice.entry.instance,
            handler=chooser.id,
            computation=Bind(
                binder=latent,
                first=first,
                then=NewInstance(
                    instance=weight.entry.instance,
                    effect=weight.entry.effect,
                    body=collected,
                    origin=_origin_at(self, (*path, "weight"), "local-instance", step),
                ),
            ),
            static_arguments=(
                () if elements is not None else (result_type if table else weight_type,)
            ),
        )
        body = NewInstance(
            instance=choice.entry.instance,
            effect=choice.entry.effect,
            body=enumerated,
            origin=_origin_at(self, (*path, "choice"), "local-instance", step),
        )
        helper = self._marginal_helper(step, inner, body, scope, state, result_type)
        if table:
            self._bind_step(scope, latent_name, result_type, helper, step)
            return
        weight_local = self._bind_step(scope, None, result_type, helper, step)
        if weight_scope is None:
            self._add_score(state.score, Var(local=weight_local), scope, state, step)
            return
        assert weight_scope.weight_instance_cell[0] is not None
        # Under an ungrouped scope the marginal is one log weight; under a
        # grouped one it is a weight per position of the enclosing group.
        marginal_weight: Value = Var(local=weight_local)
        if projection is not None and outer_group is not None:
            # The inner group refines the outer: its per-position
            # marginals sum into the outer positions they project to.
            marginal_weight = SegmentSum(
                value=marginal_weight,
                index=projection,
                groups=outer_group.size,
                result_type=tensor_type(LOG_WEIGHT, (outer_group.size,)),
            )
        self._add_weight(
            weight_scope.weight_instance_cell[0], marginal_weight, scope, state, step
        )

    def _joint_draw(
        self: _Elaborator,
        choice: NamedEffectInstance,
        latent: str,
        sampled: TypeExpr,
        distribution: DistributionValue,
        elements: PlateAxis,
        scope: _Scope,
        step: MarginalizeStep,
        state: _ProgramState,
    ) -> Computation:
        """Draw a latent vector one element at a time.

        The enumeration handler resumes each request once per value of its
        support, so the requests of a traversal are resumed at every joint
        value of the vector, and the block's answer is the sum over them.

        Parameters
        ----------
        choice : NamedEffectInstance
            The block's ``Random`` instance.
        latent : str
            The latent.
        sampled : TypeExpr
            The type of the latent vector.
        distribution : DistributionValue
            The vector's distribution, plated over its elements.
        elements : PlateAxis
            The axis of the elements.
        scope : _Scope
            The scope the distribution is read in.
        step : MarginalizeStep
            The block.
        state : _ProgramState
            The program's accumulating state.

        Returns
        -------
        Computation
            The traversal, whose result is the vector.

        Raises
        ------
        QiecDiagnosticError
            If the vector has more than `JOINT_VALUES` joint values.
        """
        record = self.distribution_families[distribution.name]
        shape = tensor_shape(sampled)
        assert shape is not None
        count = _support_count(record, distribution)
        size = _fixed_extent(elements.size)
        if count is not None and size is not None and count**size > JOINT_VALUES:
            self._fail(
                step,
                f"a weight in the block of {latent!r} reads the whole latent "
                f"vector, so the block sums its {count}^{size} joint values, more "
                f"than the {JOINT_VALUES} a block enumerates",
                code="qiec-program",
            )
        index = self._shared_local("latent_element", INT, scope.context())
        ranks = {parameter.name: parameter.rank for parameter in record.parameters}
        arguments: list[tuple[str, Value]] = []
        for name, value in distribution.arguments:
            axes = tensor_shape(self._value_type(value, scope.context(), step))
            # A parameter's leading axes are the last of the draw's, so it has
            # the outermost one, the elements, when it has them all.
            if axes is not None and len(axes[1]) - ranks[name] == len(
                draw_axes(record, distribution.plate)[0]
            ):
                value = Gather(
                    value=value,
                    index=Var(local=index),
                    result_type=(
                        tensor_type(axes[0], axes[1][1:]) if axes[1][1:] else axes[0]
                    ),
                )
            arguments.append((name, value))
        element = distribution.with_(
            arguments=tuple(arguments),
            result_type=sampleable_type(shape[0]),
            plate=distribution.plate.with_(batch=()),
        )
        return Traverse(
            binder=index,
            extent=elements.size,
            body=Perform(
                request=self._sample_request(
                    choice, latent, shape[0], element, step, state
                )
            ),
            result_type=sampled,
        )

    def _elaborate_marginal_draw(
        self: _Elaborator,
        step: MarginalizeStep,
        bindings: tuple[LetStep, ...],
        draw: SampleStep,
        scope: _Scope,
        state: _ProgramState,
    ) -> None:
        """Lower a finite mixture to one outward Random request.

        The components are pure typed values. Normalizing their weighted
        sum gives the law of the original draw after projecting out the
        finite latent coordinate.

        Parameters
        ----------
        step : MarginalizeStep
            The finite prior and its scope.
        bindings : tuple of LetStep
            Deterministic local values used to construct the kernel.
        draw : SampleStep
            The prior-dependent draw whose binder survives projection.
        scope : _Scope
            The enclosing scope receiving the resulting draw.
        state : _ProgramState
            The source program's accumulating state.

        Raises
        ------
        QiecDiagnosticError
            If the source or its checked types leave the scalar
            finite-prior scalar Normal fragment.
        """
        if (
            scope.outer is not None
            or state.markov_row_cell[0] is not None
            or step.index is not None
            or step.over is not None
            or step.over_objs
            or step.reduction is not None
            or len(draw.vars) != 1
            or draw.morphism in self._program_declarations
        ):
            self._fail(
                step,
                "a dependent marginal draw requires a single ungrouped "
                "probability kernel at the program scope",
                code="qiec-program",
            )
        state.current_site_cell[0] = step.var
        prior = self._step_distribution(step, scope, state, step.var)
        (label,) = draw.vars
        path = ("programs", state.declaration.name, "sites", label, "distribution")
        latent_type, extent, weights = self._finite_mixture_prior(
            prior, scope, step, path
        )
        latent = Local(name=step.var, type=latent_type)
        position = Local(name=f"{step.var}$position", type=INT)
        component_scope = _Scope(outer=scope, locals={step.var: latent})
        locals_: list[LetBinding] = []
        for binding in bindings:
            if component_scope.lookup(binding.name) is not None:
                self._fail(
                    binding,
                    f"variable {binding.name!r} already bound in program",
                    code="qiec-program",
                )
            value = self._let_value(binding.value, component_scope, state, binding)
            type_ = self._value_type(value, component_scope.context(), binding)
            local = Local(name=binding.name, type=type_)
            component_scope.locals[binding.name] = local
            locals_.append(LetBinding(binder=local, value=value))
        state.current_site_cell[0] = label
        component = self._step_distribution(draw, component_scope, state, label)
        if (
            component.family != FAMILIES["Normal"].id
            or self._sampled_type(component) != REAL
        ):
            self._fail(
                draw,
                "a dependent marginal draw requires a scalar Normal component",
                code="qiec-program",
            )
        component_arguments = dict(component.arguments)
        component_arguments["loc"] = self._primitive(
            "finite_parameter", (component_arguments["loc"],), draw, (*path, "loc")
        )
        component_arguments["scale"] = self._primitive(
            "positive_parameter",
            (component_arguments["scale"],),
            draw,
            (*path, "scale"),
        )
        component = component.with_(arguments=tuple(component_arguments.items()))
        scope.referenced.update(component_scope.referenced - scope.locals.keys())
        component_body: Value = component
        if locals_:
            component_body = LetValue(
                bindings=tuple(locals_),
                body=component,
                result_type=component.result_type,
            )
        components_type = tensor_type(component.result_type, (extent,))
        if latent_type != BOOL:
            components: Value = Comprehension(
                binder=position,
                extent=extent,
                body=LetValue(
                    bindings=(
                        LetBinding(
                            binder=latent,
                            value=FromOrdinal(
                                value=Var(local=position), result_type=latent_type
                            ),
                        ),
                    ),
                    body=component_body,
                    result_type=component.result_type,
                ),
                result_type=components_type,
            )
        else:
            components = TensorValue(
                items=tuple(
                    LetValue(
                        bindings=(
                            LetBinding(
                                binder=latent,
                                value=LiteralValue(value=value, type=BOOL),
                            ),
                        ),
                        body=component_body,
                        result_type=component.result_type,
                    )
                    for value in (False, True)
                ),
                result_type=components_type,
            )
        mixture = self.distribution_families["Mixture"]
        measure = DistributionValue(
            family=mixture.id,
            name=mixture.name,
            arguments=(("weights", weights), ("component", components)),
            result_type=component.result_type,
            origin=_origin_at(self, (*path, "mixture"), "distribution", draw),
        )
        normalize = self.distribution_families["Normalize"]
        distribution = DistributionValue(
            family=normalize.id,
            name=normalize.name,
            arguments=(("base", measure),),
            result_type=component.result_type,
            origin=_origin_at(self, path, "distribution", draw),
        )
        self._value_type(distribution, scope.context(), draw)
        self._bind_sample(draw, label, distribution, scope, state)

    def _finite_mixture_prior(
        self: _Elaborator,
        prior: DistributionValue,
        scope: _Scope,
        step: MarginalizeStep,
        path: tuple[str | int, ...],
    ) -> tuple[TypeExpr, IndexLiteral, Value]:
        """Choose the checked finite prior's domain and proportional weights.

        Parameters
        ----------
        prior : DistributionValue
            The checked prior construction.
        scope : _Scope
            The scope in which its parameters are evaluated.
        step : MarginalizeStep
            The source of the prior.
        path : tuple of str or int
            The structural path of the outward law.

        Returns
        -------
        tuple
            The latent type, finite extent, and proportional mixture weights
            in the prior's support order.

        Raises
        ------
        QiecDiagnosticError
            If the prior is outside the supported finite probability laws.
        """
        latent_type = self._sampled_type(prior)
        element = self._class_element(step, prior, scope)
        matches_categorical = (
            prior.family == FAMILIES["Categorical"].id
            and element is not None
            and tensor_shape(latent_type) is None
        )
        matches_bernoulli = (
            prior.family == FAMILIES["Bernoulli"].id and latent_type == BOOL
        )
        if (
            not (matches_categorical or matches_bernoulli)
            or len(prior.arguments) != 1
            or prior.arguments[0][0] not in {"logits", "probs"}
        ):
            self._fail(
                step,
                "a dependent marginal draw requires a scalar Bernoulli or "
                "Categorical prior with exactly one parameterization",
                code="qiec-program",
            )
        ((parameter, argument),) = prior.arguments
        argument_type = self._value_type(argument, scope.context(), step)
        if matches_bernoulli:
            if argument_type != REAL:
                self._fail(
                    step, "the Bernoulli prior must be scalar", code="qiec-program"
                )
            extent = _extent(2)
            if parameter == "logits":
                negative = self._primitive(
                    "neg_real", (argument,), step, (*path, "negative-logit")
                )
                failure = self._primitive(
                    "sigmoid", (negative,), step, (*path, "false-weight")
                )
                success = self._primitive(
                    "sigmoid", (argument,), step, (*path, "true-weight")
                )
            else:
                failure = self._primitive(
                    "sub_real",
                    (LiteralValue(value=1.0, type=REAL), argument),
                    step,
                    (*path, "false-weight"),
                )
                success = argument
            return (
                BOOL,
                extent,
                TensorValue(
                    items=(failure, success), result_type=tensor_type(REAL, (extent,))
                ),
            )

        shape = tensor_shape(argument_type)
        if shape is None or shape[0] != REAL or len(shape[1]) != 1:
            self._fail(
                step, "the Categorical prior needs one finite axis", code="qiec-program"
            )
        (extent,) = shape[1]
        if (
            not isinstance(extent, IndexLiteral)
            or type(extent.value) is not int
            or extent.value <= 0
        ):
            self._fail(
                step,
                "a dependent marginal draw requires a positive known prior extent",
                code="qiec-program",
            )
        if parameter == "logits":
            peak = Reduction(operator="max", value=argument, result_type=REAL)
            centered = self._primitive(
                "sub_real", (argument, peak), step, (*path, "center-logits"), (extent,)
            )
            argument = self._primitive(
                "exp", (centered,), step, (*path, "prior-weights"), (extent,)
            )
        assert element is not None, "a class draw is an element of a finite type"
        return element, extent, argument

    def _hoist_draws(
        self: _Elaborator,
        step: MarginalizeStep,
        scope: _Scope,
        state: _ProgramState,
    ) -> tuple[ProgramStep, ...]:
        """Draw a block's independent latents once, before the block.

        A ``sample`` inside a marginalization block reads nothing the
        block binds, so it is one draw the block's every shot shares,
        not a draw per value of the latent; the enclosing scope draws it
        before the block, as the runtime does.

        Parameters
        ----------
        step : MarginalizeStep
            The block.
        scope : _Scope
            The enclosing scope, which the draws join.
        state : _ProgramState
            The program's accumulating state.

        Returns
        -------
        tuple[ProgramStep, ...]
            The block's steps without the hoisted draws.

        Raises
        ------
        QiecDiagnosticError
            If a draw inside the block reads a name the block binds,
            which would be a draw per value of the latent.
        """
        bound: set[str] = {step.var}
        remaining: list[ProgramStep] = []
        for item in step.scope:
            if isinstance(item, SampleStep):
                names = _draw_dependencies(item)
                if names & bound:
                    self._fail(
                        item,
                        f"draw of {', '.join(item.vars)!r} inside the marginalization "
                        f"of {step.var!r} reads {', '.join(sorted(names & bound))!r}, "
                        "which the block binds; a draw per value of the latent "
                        "has no elaboration",
                        code="qiec-program",
                    )
                self._elaborate_sample(item, scope, state)
                continue
            remaining.append(item)
            bound.update(_step_binders(item))
        return tuple(remaining)

    def _zero_weight(
        self: _Elaborator, weight_type: TypeExpr, state: _ProgramState, node: object
    ) -> Value:
        """The identity weight at a scope's type.

        Parameters
        ----------
        weight_type : TypeExpr
            ``LogWeight`` or a tensor of it with literal dimensions.
        state : _ProgramState
            The program's accumulating state.
        node : object
            The source node.

        Returns
        -------
        Value
            Zero as a weight, or a tensor of zeros of that shape.
        """
        shape = tensor_shape(weight_type)
        if shape is None:
            return self._primitive(
                "as_weight",
                (LiteralValue(value=0.0, type=REAL),),
                node,
                ("programs", state.declaration.name, "weights", "identity"),
            )
        dimensions = shape[1]
        assert isinstance(dimensions[0], IndexLiteral)
        inner = (
            tensor_type(shape[0], dimensions[1:]) if len(dimensions) > 1 else shape[0]
        )
        entries = tuple(
            self._zero_weight(inner, state, node) for _ in range(dimensions[0].value)
        )
        return TensorValue(items=entries, result_type=weight_type)

    def _marginal_family(
        self: _Elaborator, step: MarginalizeStep
    ) -> DistributionFamily | None:
        """The family a marginalization's latent is drawn from.

        Parameters
        ----------
        step : MarginalizeStep
            The step.

        Returns
        -------
        DistributionFamily | None
            The registry family the step's morphism slot names, either
            directly or through a morphism's bare initializer; ``None``
            when neither names one.
        """
        name = OPERATOR_ALIASES.get(step.morphism, step.morphism)
        record = self.distribution_families.get(name)
        if record is not None:
            return record
        morphism = self._program_morphisms.get(step.morphism)
        if morphism is None:
            return None
        family = _bare_init_family(morphism)
        if family is None and morphism.init_family is not None:
            family = morphism.init_family.family
        return self.distribution_families.get(
            OPERATOR_ALIASES.get(family or "", family or "")
        )

    def _elaborate_continuous_marginalize(
        self: _Elaborator,
        step: MarginalizeStep,
        distribution: DistributionValue,
        scope: _Scope,
        state: _ProgramState,
        latent_name: str,
    ) -> None:
        """Elaborate a marginalization over a family with no finite support.

        The latent is sampled on the canonical ``random`` instance, plated
        as the block says, and the scope's steps run in the enclosing
        scope with the latent bound.

        Parameters
        ----------
        step : MarginalizeStep
            The block.
        distribution : DistributionValue
            The latent's construction.
        scope : _Scope
            The enclosing scope.
        state : _ProgramState
            The program's accumulating state.
        latent_name : str
            The latent's name.
        """
        sampled = self._sampled_type(distribution)
        state.uses_random_cell[0] = True
        request = self._sample_request(
            state.random, latent_name, sampled, distribution, step, state
        )
        self._record_draw(step, latent_name, "sample", distribution, state)
        state.sites.append(
            ProgramSite(
                name=latent_name,
                kind="sample",
                family=distribution.name,
                batch=distribution.plate.batch,
                event=distribution.plate.event,
            )
        )
        self._read_draw(
            scope,
            latent_name,
            sampled,
            Perform(request=request),
            step,
            ("programs", state.declaration.name, "sites", latent_name, "reading"),
            distribution,
        )
        self._elaborate_steps(step.scope, scope, state)

    def _local_instance(
        self: _Elaborator,
        name: str,
        interface: str,
        arguments: tuple[TypeExpr, ...],
        path: tuple[str | int, ...],
    ) -> NamedEffectInstance:
        """Allocate a lexical instance for a marginalization block.

        Parameters
        ----------
        name : str
            The instance's name.
        interface : str
            The prelude interface.
        arguments : tuple[TypeExpr, ...]
            The interface's type arguments.
        path : tuple[str | int, ...]
            The lexical path, which the instance's identity derives from.

        Returns
        -------
        NamedEffectInstance
            The instance, registered under its name until the block ends.

        Raises
        ------
        QiecDiagnosticError
            If the name shadows an instance in scope.
        """
        definition = self._prelude_effect(interface)
        effect: EffectRef = definition.apply(arguments) if arguments else definition.ref
        if name in self.instances:
            self._fail(
                self.source.syntax.statements[0],
                f"marginalization instance {name!r} shadows an instance in scope",
                code="qiec-program",
            )
        entry = instantiate_effect(
            effect, module=self.source.module_name, lexical_path=path
        )
        instance = NamedEffectInstance(
            name=name, entry=entry, origin=_origin_at(self, path, "effect-instance")
        )
        self.instances[name] = instance
        return instance

    def _marginal_helper(
        self: _Elaborator,
        step: MarginalizeStep,
        inner: _Scope,
        body: Computation,
        scope: _Scope,
        state: _ProgramState,
        result_type: TypeExpr,
    ) -> Computation:
        """Declare the helper computation holding a marginalization block.

        The helper takes every enclosing binding the block read, so the
        block is a closed computation the enclosing scope calls.

        Parameters
        ----------
        step : MarginalizeStep
            The block.
        inner : _Scope
            The block's scope, whose ``referenced`` names are the
            helper's parameters.
        body : Computation
            The block's body.
        scope : _Scope
            The enclosing scope.
        state : _ProgramState
            The program's accumulating state.
        result_type : TypeExpr
            What the block answers with: the marginal ``LogWeight``, or
            one per group position when nested in a grouped block.

        Returns
        -------
        Computation
            The call of the helper from the enclosing scope.

        Raises
        ------
        QiecDiagnosticError
            If the block's body fails to check.
        """
        captured = tuple(
            scope.lookup(name)
            for name in sorted(
                inner.referenced, key=lambda item: _binding_order(scope, item)
            )
        )
        parameters = tuple(local for local in captured if local is not None)
        if state.extent_solution:
            # Steps of the block elaborated before a read fixed an extent
            # read it open; the captured names are retyped, and the body
            # and its result take the fixed extent with them.
            substitution = self._extent_substitution(state)
            body = substitute_computation(body, substitution)
            result_type = substitute_type(result_type, substitution)
        name = marginal_helper_name(state.declaration.name, step.var)
        if name in self.computation_signatures:
            self._fail(
                step,
                f"marginalization helper {name!r} is declared twice",
                code="qiec-program",
            )
        # The helper takes the program's open extents its parameters, its
        # result and its body mention, so a captured input keeps its type,
        # a table over a state set of open extent is one per state, and a
        # latent vector of open extent is drawn over it.
        mentioned = _index_variables_in(
            (*(parameter.type for parameter in parameters), result_type)
        ) | _program_extent_mentions((body,), {})
        telescope = tuple(
            binder for name_, binder in state.extents.items() if name_ in mentioned
        )
        statics: tuple[StaticArgument, ...] = tuple(
            IndexVariable(name=binder.name, sort=binder.sort) for binder in telescope
        )
        identity = ComputationId.owned(
            self.source.module_name, name, "computation", name
        )
        signature = ComputationSignature(
            id=identity,
            name=name,
            telescope=telescope,
            parameters=tuple(parameter.type for parameter in parameters),
            result=result_type,
            effects=EffectRow(),
        )
        try:
            self.registry.register_computation(signature)
        except (KernelError, TypeError, ValueError, dx.ValidationError) as error:
            self._fail_kernel(step, error, fallback="qiec-program")
        self.computation_signatures[name] = signature
        context = CheckContext(locals=parameters)
        try:
            actual = infer_computation(body, self.registry, context)
        except (KernelError, TypeError, ValueError, dx.ValidationError) as error:
            self._fail_kernel(step, error, fallback="qiec-program")
        if actual.result != result_type or actual.effects.entries:
            self._fail(
                step,
                phrase(
                    f"marginalization of {step.var!r} does not close to ",
                    mention_static(result_type),
                ),
                code="qiec-program",
            )
        origin = _origin_at(
            self,
            ("programs", state.declaration.name, "marginals", step.var),
            "computation",
            step,
        )
        state.helpers.append(
            NamedComputation(
                id=identity,
                name=name,
                telescope=telescope,
                parameters=parameters,
                body=body,
                type=ComputationType(effects=EffectRow(), result=result_type),
                origin=origin,
            )
        )
        return Call(
            callee=identity,
            name=name,
            static_arguments=statics,
            arguments=tuple(Var(local=parameter) for parameter in parameters),
            result_type=result_type,
            effects=EffectRow(),
            origin=_origin_at(
                self,
                ("programs", state.declaration.name, "marginals", step.var, "call"),
                "call",
                step,
            ),
        )

    # ------------------------------------------------------------------
    # distributions and plates

    def _step_distribution(
        self: _Elaborator,
        step: SampleStep | ObserveStep | MarginalizeStep,
        scope: _Scope,
        state: _ProgramState,
        site: str,
        *,
        via: tuple[str, ...] | None = None,
        group: PlateAxis | None = None,
        refinement: tuple[PlateAxis, Value] | None = None,
    ) -> DistributionValue:
        """The distribution a step draws from, plated as the step says.

        Parameters
        ----------
        step : SampleStep | ObserveStep | MarginalizeStep
            The step.
        scope : _Scope
            The scope its arguments are read in.
        state : _ProgramState
            The program's accumulating state.
        site : str
            The site's name, for diagnostics and identities.
        via : str | None
            The index map re-indexing grouped arguments, for an observe.
        group : PlateAxis | None
            The grouping axis of the enclosing or this marginalization.
        refinement : tuple[PlateAxis, Value] | None
            For a marginalization grouped over a product refining the
            enclosing group: that group and the index projecting this
            group's positions onto it, which re-indexes arguments shaped
            by the enclosing group.

        Returns
        -------
        DistributionValue
            The typed construction.

        Raises
        ------
        QiecDiagnosticError
            If the morphism cannot be resolved to a family, or the
            arguments and plate do not type.
        """
        if self._draws_law(step, scope):
            return self._law_distribution(step, scope, state, site, group)
        # Resolve a nominal alias before choosing between family arguments
        # and a kernel's learned heads. Both uses share the same parameters.
        if isinstance(self._program_lets.get(step.morphism), ExprIdent):
            try:
                origin = resolve_step_dist(
                    step.morphism,
                    None,
                    morphisms=self._program_morphisms,
                    lets=self._program_lets,
                    family_registry=frozenset(self.distribution_families)
                    | frozenset(OPERATOR_ALIASES),
                    target="qvr-qiec",
                    native_kernel=True,
                )
            except StepResolutionError:
                # Preserve the ordinary diagnostic for unresolved names.
                pass
            else:
                if origin.original_morphism_name in self._program_morphisms:
                    step = step.with_(morphism=origin.original_morphism_name)
        if step.static_args and not self._binds_statics(step.morphism):
            self._fail(
                step,
                f"{step.morphism!r} is neither a program template nor a declared "
                "distribution with static binders and accepts no static arguments",
                code="qiec-program",
            )
        if self._function_morphism(step.morphism) is not None:
            self._fail(
                step, learned_function_draw_message(step.morphism), code="qiec-program"
            )
        structural = self._structural_components.get(step.morphism)
        if structural is not None:
            if structural.role == "decoder":
                self._fail(
                    step, decoder_draw_message(step.morphism), code="qiec-program"
                )
            if structural.role == "encoder":
                self._fail(
                    step, encoder_draw_message(step.morphism), code="qiec-program"
                )
        declared = self._program_morphisms.get(step.morphism)
        if declared is not None:
            refusal = prior_draw_refusal(
                step.morphism, latent_prior(declared), step.args
            )
            if refusal is not None:
                self._fail(step, refusal, code="qiec-program")
        if (
            step.morphism in self.distribution_families
            or step.morphism in OPERATOR_ALIASES
        ):
            # A family applied by name resolves to itself; its arguments
            # are read structurally, nested distributions included.
            resolved = ResolvedDist(
                family=step.morphism, args=(), original_morphism_name=step.morphism
            )
        else:
            try:
                resolved = resolve_step_dist(
                    step.morphism,
                    step.args,
                    morphisms=self._program_morphisms,
                    lets=self._program_lets,
                    family_registry=frozenset(self.distribution_families)
                    | frozenset(OPERATOR_ALIASES),
                    target="qvr-qiec",
                )
            except StepResolutionError as error:
                if any(
                    kind == "param-source:attention"
                    or kind.startswith("param-source:attention:")
                    for kind in error.kinds
                ):
                    self._fail(
                        step,
                        attention_draw_message(step.morphism),
                        code="qiec-program",
                    )
                network = self._network_kernel(step, error.kinds)
                if network is None:
                    self._fail(
                        step,
                        error.detail,
                        code=GAP_CODE if _is_gap(error.kinds) else "qiec-program",
                    )
                resolved = network
        family_name = OPERATOR_ALIASES.get(resolved.family, resolved.family)
        record = self.distribution_families.get(family_name)
        if record is None:
            self._fail(
                step,
                f"family:{resolved.family}: not in the semantic family registry",
                code="qiec-program",
            )
        morphism = self._program_morphisms.get(step.morphism)
        plate = self._step_plate(step, record, morphism, group)
        if record.measure or any(
            parameter.constraint == "sampleable" for parameter in record.parameters
        ):
            # A measure family denotes a measure of any mass, which the
            # step normalizes at its boundary: the construction itself is
            # unplated, and the normalization carries the step's plate. The
            # clause's axes are the law's own or independent copies of it, so
            # the construction is read at the other axes alone.
            named = self._clause_axes(step, plate)
            axes = (*plate.batch, *plate.event)
            outer = axes[: len(axes) - len(named)]
            if not named:
                plate = PlateShape(batch=outer)
            positions = tuple(
                (axis, Local(name=f"__measure_coordinate_{i}", type=INT))
                for i, axis in enumerate(outer)
            )
            inner_scope = (
                _Scope(
                    outer=scope, locals={local.name: local for _, local in positions}
                )
                if positions
                else scope
            )
            built = self._nested_distribution(
                DrawArgDist(family=resolved.family, args=tuple(step.args)),
                inner_scope,
                state,
                step,
                positions=positions,
                runs=None if isinstance(step, MarginalizeStep) else step.runs,
            )
            inner: Value = built
            if built.family == self.distribution_families["Normalize"].id:
                # The step normalizes the measure a written normalization
                # holds; it does so once, at the step's plate.
                inner = dict(built.arguments)["base"]
            # The outer normalization owns replication. Construct a scalar
            # conditional measure at each declared batch coordinate rather
            # than making a vector-valued inner event and replicating it again.
            inner_type = self._value_type(inner, inner_scope.context(), step)
            plate = self._named_law_axes(step, plate, outer, named, inner, inner_type)
            if outer and plate.batch + plate.event != outer:
                # The law has no axis of its own. Its copies along the clause
                # are drawn together at each element of the outer plate, so
                # that a parameter is read at that element alone.
                copies = self._normalized_law(
                    inner,
                    PlateShape(batch=named),
                    inner_scope,
                    ("programs", state.declaration.name, "sites", site, "copies"),
                    step,
                )
                inner = copies
                inner_type = copies.result_type
                plate = PlateShape(batch=outer)
            # A normalization takes one law or a vector of them, so the laws
            # along each axis after the first are drawn together at every
            # element of the ones before it.
            for depth in reversed(range(1, len(positions))):
                axis, local = positions[depth]
                before = _Scope(
                    outer=scope,
                    locals={local.name: local for _, local in positions[:depth]},
                )
                together = self._normalized_law(
                    Comprehension(
                        binder=local,
                        extent=axis.size,
                        body=inner,
                        result_type=tensor_type(inner_type, (axis.size,)),
                    ),
                    PlateShape(batch=(axis,)),
                    before,
                    (
                        "programs",
                        state.declaration.name,
                        "sites",
                        site,
                        "axes",
                        str(depth),
                    ),
                    step,
                )
                inner = together
                inner_type = together.result_type
                inner_scope.referenced.update(before.referenced)
            if len(positions) > 1:
                plate = PlateShape(batch=outer[:1])
            if positions:
                scope.referenced.update(inner_scope.referenced - scope.locals.keys())
                axis, local = positions[0]
                inner = Comprehension(
                    binder=local,
                    extent=axis.size,
                    body=inner,
                    result_type=tensor_type(inner_type, (axis.size,)),
                )
            path = ("programs", state.declaration.name, "sites", site, "distribution")
            value = self._normalized_law(inner, plate, scope, path, step)
            self._value_type(value, scope.context(), step)
            return value
        if morphism is not None and self._conditional_map(morphism, record.name):
            # A conditional map forms every parameter over the draw's own axes.
            named = False
            stated = True
            arguments = self._mapped_arguments(
                record, morphism, step, plate, scope, state
            )
        else:
            lowered = self._family_arguments(
                record, resolved, step, plate, scope, state, via, group, morphism
            )
            arguments = list(lowered.arguments)
            plate = self._annotated_plate(record, step, morphism, plate, lowered, scope)
            named = stated = bool(plate.batch or plate.event)
            plate = self._broadcast_plate(record, step, plate, arguments, scope)
        if refinement is not None:
            ranks = {parameter.name: parameter.rank for parameter in record.parameters}
            arguments = [
                (
                    name,
                    self._refined(value, refinement, ranks[name], plate, scope, step),
                )
                for name, value in arguments
            ]
        if named:
            block = _weight_scope(scope)
            if (
                isinstance(step, ObserveStep)
                and via is None
                and block is not None
                and block.group is not None
                and plate.batch
            ):
                # The block fixes what the rows are over, so a plate that is
                # not the grouping object is refused before a parameter is
                # matched to it.
                self._refuse_other_plate(step, plate.batch, block)
            runs = None if isinstance(step, MarginalizeStep) else step.runs
            arguments = align_arguments(
                self,
                record,
                arguments,
                plate,
                scope,
                state.axis_objects,
                step,
                0 if runs is None else runs.count,
                _run_arguments(record, step.morphism, runs),
            )
        axes, _ = draw_axes(record, plate)
        batch = (
            plate_objects(self, axes)
            if stated
            else joined_batch(
                self, record, arguments, len(axes), state.axis_objects, step
            )
        )
        state.axis_objects[site] = (
            *batch,
            *variate_objects(self, record, arguments, plate, state.axis_objects, step),
        )
        arguments, plate = self._size_classes(
            record, arguments, plate, step, scope, state
        )
        statics = self._step_statics(record, step)
        arguments, plate = self._unify_event_shape(
            record, arguments, plate, scope, state, step, statics
        )
        self._refuse_unnamed_axes(record, step, plate, arguments, scope)
        path = ("programs", state.declaration.name, "sites", site, "distribution")
        value = DistributionValue(
            family=record.id,
            name=record.name,
            arguments=tuple(arguments),
            result_type=sampleable_type(REAL),
            origin=_origin_at(self, path, "distribution", step),
            plate=plate,
            static_arguments=tuple(
                self._resolved_extent(size, state) for size in statics
            ),
        )
        value = value.with_(result_type=self._plated_type(value, scope, step))
        self._report_codomain_draw(record, step, site, value, scope, state)
        self._value_type(value, scope.context(), step)
        return value

    def _normalized_law(
        self: _Elaborator,
        base: Value,
        plate: PlateShape,
        scope: _Scope,
        path: tuple[str, ...],
        step: SampleStep | ObserveStep | MarginalizeStep,
    ) -> DistributionValue:
        """The probability law of a measure, drawn over a plate.

        Parameters
        ----------
        base : Value
            The measure, or one for each element of the plate's batch.
        plate : PlateShape
            The plate.
        scope : _Scope
            The scope the measure is written in.
        path : tuple[str, ...]
            The origin path of the construction.
        step : SampleStep | ObserveStep | MarginalizeStep
            The step.

        Returns
        -------
        DistributionValue
            The normalization of the measure at the plate.

        Raises
        ------
        QiecDiagnosticError
            If the kernel rejects the construction.
        """
        normalize = self.distribution_families["Normalize"]
        provisional = DistributionValue(
            family=normalize.id,
            name=normalize.name,
            arguments=(("base", base),),
            result_type=sampleable_type(REAL),
            origin=_origin_at(self, path, "distribution", step),
            plate=plate,
        )
        return provisional.with_(
            result_type=self._plated_type(provisional, scope, step)
        )

    def _clause_axes(
        self: _Elaborator,
        step: SampleStep | ObserveStep | MarginalizeStep,
        plate: PlateShape,
    ) -> tuple[PlateAxis, ...]:
        """The axes a step's ``over`` clause gives its plate, in order.

        Parameters
        ----------
        step : SampleStep | ObserveStep | MarginalizeStep
            The step.
        plate : PlateShape
            The plate read off the step, whose last axes are the clause's.

        Returns
        -------
        tuple[PlateAxis, ...]
            The axes, empty for a step with no clause. The runs of a drawn
            program and the site's own annotation are none of them.
        """
        if isinstance(step, MarginalizeStep) or not (over := _step_over(step)):
            return plate.event
        axes = (*plate.batch, *plate.event)
        ahead = 0 if step.runs is None else step.runs.count + step.runs.index
        return axes[max(len(axes) - len(over), ahead) :]

    def _named_law_axes(
        self: _Elaborator,
        step: SampleStep | ObserveStep | MarginalizeStep,
        plate: PlateShape,
        outer: tuple[PlateAxis, ...],
        named: tuple[PlateAxis, ...],
        value: Value,
        law: TypeExpr,
    ) -> PlateShape:
        """Read a clause's axes as the ones the drawn law already has.

        A law such as ``Independent(base=Normal(loc=u))`` with ``u`` over
        ``B`` has the axis ``B`` itself. ``[over=B]`` names that axis, as it
        names the axis of a parameter of a scalar family, and adds none. A
        law with no axis of its own is drawn once per element of the clause's.

        Parameters
        ----------
        step : SampleStep | ObserveStep | MarginalizeStep
            The step.
        plate : PlateShape
            The plate read off the step.
        outer : tuple[PlateAxis, ...]
            The plate's axes before the clause's.
        named : tuple[PlateAxis, ...]
            The clause's axes.
        value : Value
            The law at one element of the batch.
        law : TypeExpr
            Its ``Sampleable`` type.

        Returns
        -------
        PlateShape
            The plate, without the clause's axes when the law has them.

        Raises
        ------
        QiecDiagnosticError
            If the law's axes are not the ones the clause names.
        """
        assert isinstance(law, TypeApplication)
        shape = tensor_shape(cast(TypeExpr, law.arguments[0]))
        if not named or shape is None or not shape[1]:
            return plate
        sizes = tuple(axis.size for axis in named)
        if tuple(shape[1]) != sizes:
            draw = (
                step.var if isinstance(step, MarginalizeStep) else ", ".join(step.vars)
            )
            own, stated = (
                joined([mention_static(size) for size in extents], " x ")
                for extents in (shape[1], sizes)
            )
            self._fail(
                step,
                phrase(
                    f"the law drawn at {draw!r} has axes of ",
                    *own,
                    " entries, and its `over` clause names axes of ",
                    *stated,
                    "; name the law's own axes, or omit the clause",
                ),
                code="qiec-distribution",
            )
        state = self._program_state
        assert state is not None, "a law is drawn inside a program"
        own = law_objects(self, value, len(sizes), state.axis_objects, step)
        try:
            join_objects(plate_objects(self, named), own)
        except AxisObjectConflict as conflict:
            self._fail(
                step,
                f"the clause names an axis of the law over {conflict.first!r}, and the "
                f"law has it over {conflict.second!r}, which are two objects; name "
                f"{conflict.second!r}, or read the parameter over {conflict.first!r} "
                f"with `reindex_axis[Fin {conflict.first}](...)`",
                code="qiec-axis",
            )
        return PlateShape(batch=outer, event=())

    def _binds_statics(self: _Elaborator, name: str) -> bool:
        """Whether a name is a declared distribution with static binders.

        Parameters
        ----------
        name : str
            The name a step draws from.

        Returns
        -------
        bool
            True when the module declares a distribution of the name whose
            telescope binds a size.
        """
        return any(
            item.name == name and item.telescope for item in self.declared_families
        )

    def _step_statics(
        self: _Elaborator,
        record: DistributionFamily,
        step: SampleStep | ObserveStep | MarginalizeStep,
    ) -> tuple[IndexTerm, ...]:
        """The sizes a step writes for its declared distribution's binders.

        Parameters
        ----------
        record : DistributionFamily
            The family drawn from.
        step : SampleStep | ObserveStep | MarginalizeStep
            The step.

        Returns
        -------
        tuple[IndexTerm, ...]
            One size per binder in the order of the telescope, or none when
            the step writes none.

        Raises
        ------
        QiecDiagnosticError
            If the step does not write one size per binder, or one is not a
            size.
        """
        if not step.static_args:
            return ()
        telescope = record.effective_shape_signature.telescope
        if len(step.static_args) != len(telescope):
            self._fail(
                step,
                f"distribution {record.name!r} binds "
                f"[{', '.join(binder.name for binder in telescope)}]; "
                f"{len(step.static_args)} static argument(s) are written",
                code="qiec-program",
            )
        sizes = tuple(self._static_extent(written) for written in step.static_args)
        return tuple(
            IndexLiteral(value=size, sort=NAT) if isinstance(size, int) else size
            for size in sizes
        )

    def _report_codomain_draw(
        self: _Elaborator,
        record: DistributionFamily,
        step: SampleStep | ObserveStep | MarginalizeStep,
        site: str,
        distribution: DistributionValue,
        scope: _Scope,
        state: _ProgramState,
    ) -> None:
        """Tell the observer, if any, about a draw bound at another type.

        Parameters
        ----------
        record : DistributionFamily
            The family drawn from.
        step : SampleStep | ObserveStep | MarginalizeStep
            The step.
        site : str
            The name the step binds.
        distribution : DistributionValue
            The law at the site.
        scope : _Scope
            The scope the step is read in.
        state : _ProgramState
            The program's accumulating state.
        """
        observer = CODOMAIN_DRAW_OBSERVER.get()
        if observer is None:
            return
        reading = self._draw_reading_of(step, scope, distribution)
        if reading is not None:
            read = reading.element
        elif record.class_count:
            read = _element_type(self._sampled_type(distribution))
        else:
            return
        count = self._element_count(read)
        observer(
            CodomainDraw(
                program=state.declaration.name,
                binder=site,
                step_line=step.line,
                step_col=step.col,
                binder_line=None,
                binder_col=None,
                kind=_STEP_KINDS[type(step)],
                morphism=step.morphism,
                element=record.element,
                read=read,
                extent=int(count.value) if isinstance(count, IndexLiteral) else None,
            )
        )

    def _draws_law(
        self: _Elaborator,
        step: SampleStep | ObserveStep | MarginalizeStep,
        scope: _Scope,
    ) -> bool:
        """Whether a step draws from a law value rather than a family.

        A step's distribution names a family, a declared morphism, or a
        module ``define``d expression; any other name is a law value:
        a local of the program bound to a ``Sampleable`` (or a tensor of
        them), or a computation of the module whose result is one. A
        structural component is a computation too, so one that returns a
        law is a law value, and an encoder or a decoder itself is not.

        Parameters
        ----------
        step : SampleStep | ObserveStep | MarginalizeStep
            The step.
        scope : _Scope
            The scope its distribution is read in.

        Returns
        -------
        bool
            Whether the step's distribution is a law value.
        """
        name = step.morphism
        if (
            name in self.distribution_families
            or name in OPERATOR_ALIASES
            or name in self._program_morphisms
            or name in self._program_lets
            or name in self._program_declarations
        ):
            return False
        component = self._structural_components.get(name)
        if component is not None and sampled_element(component.result) is None:
            return False
        return scope.reads(name) is not None or name in self.computation_signatures

    def _law_distribution(
        self: _Elaborator,
        step: SampleStep | ObserveStep | MarginalizeStep,
        scope: _Scope,
        state: _ProgramState,
        site: str,
        group: PlateAxis | None,
    ) -> DistributionValue:
        """The distribution a step drawing from a law value draws from.

        The law is a local of type ``Sampleable[A]`` or a tensor of
        them, or the result of calling a computation that returns one,
        which binds the local ``site$law`` before the step. The step's
        distribution is the normalization of the law, which is the law
        itself, plated by the step: a single law is replicated over the
        step's batch axes, and a tensor of laws supplies one law per
        batch coordinate. A call whose arguments carry the batch axes
        beyond their parameters' ranks runs once per coordinate.

        Parameters
        ----------
        step : SampleStep | ObserveStep | MarginalizeStep
            The step.
        scope : _Scope
            The scope.
        state : _ProgramState
            The program's accumulating state.
        site : str
            The site's name.
        group : PlateAxis | None
            The grouping axis of the enclosing or this marginalization.

        Returns
        -------
        DistributionValue
            The ``Normalize`` construction over the law.

        Raises
        ------
        QiecDiagnosticError
            If the step names event axes with ``over``, passes arguments
            to a law local, or the law's type is not a law or a tensor of
            laws over the step's batch axes.
        """
        path = ("programs", state.declaration.name, "sites", site, "law")
        computation = scope.reads(step.morphism) is None
        if computation:
            declared = self.computation_signatures[step.morphism].result
        else:
            if step.args or step.static_args:
                self._fail(
                    step,
                    f"`{step.morphism}` is a law value, which takes no arguments",
                    code="qiec-program",
                )
            local = scope.reads(step.morphism)
            assert local is not None
            declared = local.type
        plate = self._law_plate(step, declared, group)
        if computation:
            law = self._law_call(step, scope, state, site, plate, path)
        else:
            law = self._lower_value(
                LetExprVar(name=step.morphism, line=step.line, col=step.col),
                (),
                scope.context(),
                None,
                path,
                None,
            )
        base = self._law_base(law, plate, scope, step)
        normalize = self.distribution_families["Normalize"]
        origin_path = (
            "programs",
            state.declaration.name,
            "sites",
            site,
            "distribution",
        )
        provisional = DistributionValue(
            family=normalize.id,
            name=normalize.name,
            arguments=(("base", base),),
            result_type=sampleable_type(REAL),
            origin=_origin_at(self, origin_path, "distribution", step),
            plate=plate,
        )
        value = provisional.with_(
            result_type=self._plated_type(provisional, scope, step)
        )
        self._value_type(value, scope.context(), step)
        return value

    def _law_plate(
        self: _Elaborator,
        step: SampleStep | ObserveStep | MarginalizeStep,
        declared: TypeExpr,
        group: PlateAxis | None,
    ) -> PlateShape:
        """The plate a step drawing from a law value ranges over.

        The law's element type is its event, so the plate has no event
        axes. The annotation is a batch axis, unless the element is a
        tensor, whose leading axis it then restates, as for a family
        with an event rank; the ``iid_over`` axes follow. A grouped
        marginalization's latent is batched over its group.

        Parameters
        ----------
        step : SampleStep | ObserveStep | MarginalizeStep
            The step.
        declared : TypeExpr
            The law's declared type: a ``Sampleable`` or a tensor of them.
        group : PlateAxis | None
            The grouping axis of this marginalization.

        Returns
        -------
        PlateShape
            The plate.

        Raises
        ------
        QiecDiagnosticError
            If the step names axes with ``over``.
        """
        if isinstance(step, MarginalizeStep):
            batch = (group,) if group is not None else ()
            if step.index is not None:
                axis = self._object_axis(step.index, step)
                if axis not in batch:
                    batch = (*batch, axis)
            return PlateShape(batch=batch, event=())
        if _step_over(step):
            self._fail(
                step,
                f"the step draws from the law value `{step.morphism}`, whose "
                f"event is the law's element type; `over` names the event axes "
                f"of a family construction, and a law has none to name",
                code="qiec-program",
            )
        shape = tensor_shape(declared)
        law_type = shape[0] if shape is not None else declared
        element = sampled_element(law_type)
        index = None if _annotation_is_iid(step) else step.index
        batch: tuple[PlateAxis, ...] = ()
        if index is not None and (element is None or tensor_shape(element) is None):
            batch = (self._object_axis(index, step),)
        return self._iid_plate(PlateShape(batch=batch, event=()), step)

    def _law_call(
        self: _Elaborator,
        step: SampleStep | ObserveStep | MarginalizeStep,
        scope: _Scope,
        state: _ProgramState,
        site: str,
        plate: PlateShape,
        path: tuple[str | int, ...],
    ) -> Value:
        """Bind the law a step's call of a computation returns.

        An argument whose rank exceeds its parameter's by the step's
        batch axes, which lead its shape, is read at one batch
        coordinate, and the call then runs once per coordinate as a
        traversal, its results a tensor of laws over the batch axes.

        Parameters
        ----------
        step : SampleStep | ObserveStep | MarginalizeStep
            The step, whose morphism names the computation.
        scope : _Scope
            The scope.
        state : _ProgramState
            The program's accumulating state.
        site : str
            The site's name; the law binds ``site$law``.
        plate : PlateShape
            The step's plate.
        path : tuple[str | int, ...]
            The structural path of the call.

        Returns
        -------
        Value
            The read of the bound law.

        Raises
        ------
        QiecDiagnosticError
            If an argument is passed by name, the call does not type, or
            the computation performs on an instance the program's row
            cannot carry.
        """
        signature = self.computation_signatures[step.morphism]
        # A draw with empty parentheses and a bare target both parse without
        # value arguments. A named computation's arity determines the call.
        given = step.args or ()
        if any(isinstance(argument, DrawArgNamed) for argument in given):
            self._fail(
                step,
                f"`{step.morphism}` is a computation, which takes its arguments "
                "by position",
                code="qiec-program",
            )
        if len(given) != len(signature.parameters):
            self._fail(
                step,
                f"call to {step.morphism!r} passes {len(given)} argument(s); "
                f"the declaration takes {len(signature.parameters)}",
                code="qiec-call-arity",
            )
        arguments = tuple(_draw_value_expression(argument) for argument in given)
        for argument in arguments:
            for name in _free_let_names(argument):
                if (
                    scope.reads(name) is not None
                    or name in self._lambda_macros
                    or self._names_a_constant(name)
                ):
                    continue
                self._declare_parameter(
                    name, self._input_type(name, state), "data", scope, state, step
                )
        statics = step.static_args
        context = scope.context()
        # The call reads the program's static binders and extents, as its
        # lets do.
        telescope = (*state.static_binders, *state.extents.values())
        dimensions = tuple(axis.size for axis in plate.batch)
        lifted = tuple(
            self._lifted_argument(argument, parameter, plate.batch, context, path)
            for argument, parameter in zip(arguments, signature.parameters, strict=True)
        )
        if not any(lifted):
            call = self._lower_call(
                QiecCallComputation(
                    callee=step.morphism,
                    static_arguments=statics,
                    arguments=arguments,
                    line=step.line,
                    col=step.col,
                ),
                telescope,
                context,
                path,
                None,
            )
            computation: Computation = call
            body_context = context
        else:
            indices: list[Local] = []
            body_context = context
            for _ in dimensions:
                index = self._shared_local("law_coordinate", INT, body_context)
                indices.append(index)
                body_context = body_context.extend(index)
            reads = tuple(
                LetExprVar(name=index.name, line=step.line, col=step.col)
                for index in indices
            )
            call = self._lower_call(
                QiecCallComputation(
                    callee=step.morphism,
                    static_arguments=statics,
                    arguments=tuple(
                        LetExprIndex(
                            array=argument,
                            indices=reads,
                            line=step.line,
                            col=step.col,
                        )
                        if lift
                        else argument
                        for argument, lift in zip(arguments, lifted, strict=True)
                    ),
                    line=step.line,
                    col=step.col,
                ),
                telescope,
                body_context,
                path,
                None,
            )
            try:
                item = infer_computation(call, self.registry, body_context)
            except (KernelError, TypeError, ValueError, dx.ValidationError) as error:
                self._fail_kernel(step, error)
            computation = call
            for position in reversed(range(len(indices))):
                computation = Traverse(
                    binder=indices[position],
                    extent=dimensions[position],
                    body=computation,
                    result_type=tensor_type(item.result, dimensions[position:]),
                )
        try:
            call_type = infer_computation(computation, self.registry, context)
        except (KernelError, TypeError, ValueError, dx.ValidationError) as error:
            self._fail_kernel(step, error)
        self._join_call_row(step, step.morphism, call_type, state)
        binder = self._bind_step(
            scope, f"{site}$law", call_type.result, computation, step
        )
        return Var(local=binder)

    def _lifted_argument(
        self: _Elaborator,
        argument: LetExprNode,
        parameter: TypeExpr,
        axes: tuple[PlateAxis, ...],
        context: CheckContext,
        path: tuple[str | int, ...],
    ) -> bool:
        """Whether a call argument carries a step's batch axes over its parameter.

        Parameters
        ----------
        argument : LetExprNode
            The argument.
        parameter : TypeExpr
            The parameter's declared type.
        axes : tuple[PlateAxis, ...]
            The step's batch axes.
        context : CheckContext
            The values in scope.
        path : tuple[str | int, ...]
            The structural path of the argument.

        Returns
        -------
        bool
            True when the step has batch axes, the argument's shape leads
            with them, and its rank exceeds the parameter's by their number.
        """
        dimensions = tuple(axis.size for axis in axes)
        if not dimensions:
            return False
        value = self._lower_value(argument, (), context, None, path, None)
        shape = tensor_shape(self._value_type(value, context, argument))
        if shape is None or shape[1][: len(dimensions)] != dimensions:
            return False
        state = self._program_state
        held = read_objects(
            self, value, {} if state is None else state.axis_objects, argument
        )
        if not joinable(held[: len(dimensions)], plate_objects(self, axes)):
            return False
        declared = tensor_shape(parameter)
        rank = len(declared[1]) if declared is not None else 0
        return len(shape[1]) == rank + len(dimensions)

    def _law_base(
        self: _Elaborator,
        law: Value,
        plate: PlateShape,
        scope: _Scope,
        step: SampleStep | ObserveStep | MarginalizeStep,
    ) -> Value:
        """The law a step's normalization holds, one per batch coordinate.

        Parameters
        ----------
        law : Value
            The law: a ``Sampleable`` or a tensor of them over the step's
            batch axes.
        plate : PlateShape
            The step's plate.
        scope : _Scope
            The scope.
        step : SampleStep | ObserveStep | MarginalizeStep
            The step.

        Returns
        -------
        Value
            The law itself without batch axes, else a comprehension over
            the batch axes of the law, or of its entry at each coordinate.

        Raises
        ------
        QiecDiagnosticError
            If the law's type is not a law, or its tensor axes are not the
            step's batch axes.
        """
        actual = self._value_type(law, scope.context(), step)
        dimensions = tuple(axis.size for axis in plate.batch)
        shape = tensor_shape(actual)
        if sampled_element(actual) is not None:
            law_type, sizes = actual, ()
        elif shape is not None and sampled_element(shape[0]) is not None:
            law_type, sizes = shape
            state = self._program_state
            held = read_objects(
                self, law, {} if state is None else state.axis_objects, step
            )
            if sizes != dimensions or not joinable(
                held, plate_objects(self, plate.batch)
            ):
                self._fail(
                    step,
                    phrase(
                        f"`{step.morphism}` is a tensor of laws of type ",
                        mention_type(actual),
                        ", whose axes are not the step's batch "
                        f"axes {', '.join(axis.name for axis in plate.batch) or '(none)'}; "
                        f"annotate the step with the axis the laws run over",
                    ),
                    code="qiec-program",
                )
        else:
            self._fail(
                step,
                phrase(
                    f"`{step.morphism}` has type ",
                    mention_type(actual),
                    ", which is not a law (a Sampleable) or a tensor of laws",
                ),
                code="qiec-program",
            )
        positions = tuple(
            Local(name=f"__law_coordinate_{i}", type=INT)
            for i in range(len(dimensions))
        )
        body = law
        remaining = sizes
        for position in positions[: len(sizes)]:
            remaining = remaining[1:]
            body = Gather(
                value=body,
                index=Var(local=position),
                result_type=tensor_type(law_type, remaining) if remaining else law_type,
            )
        for depth in reversed(range(len(positions))):
            body = Comprehension(
                binder=positions[depth],
                extent=dimensions[depth],
                body=body,
                result_type=tensor_type(law_type, dimensions[depth:]),
            )
        return body

    def _unify_event_shape(
        self: _Elaborator,
        record: DistributionFamily,
        arguments: list[tuple[str, Value]],
        plate: PlateShape,
        scope: _Scope,
        state: _ProgramState,
        node: object,
        statics: tuple[IndexTerm, ...],
    ) -> tuple[list[tuple[str, Value]], PlateShape]:
        """Fix the open extents of a draw's event source to its event axes.

        A family whose plate names its event axes samples over them, so
        the argument its event shape comes from has their extents: an
        open extent of that argument, a host datum's size the data would
        otherwise fix, is fixed to the axis's size. Extents that are not
        open and differ are left for the kernel to report.

        Parameters
        ----------
        record : DistributionFamily
            The family.
        arguments : list[tuple[str, Value]]
            The lowered arguments.
        plate : PlateShape
            The distribution's plate.
        scope : _Scope
            The scope.
        state : _ProgramState
            The program's accumulating state.
        node : object
            The source node.
        statics : tuple[IndexTerm, ...]
            The sizes the step writes for the family's binders, if any.

        Returns
        -------
        tuple[list[tuple[str, Value]], PlateShape]
            The arguments and plate at every extent fixed so far.
        """
        patterns, event = self._family_shape_patterns(record, state, statics=statics)
        actual = self._family_argument_shapes(record, arguments, scope, node)
        declared = (
            tuple(axis.size for axis in plate.event[-record.event_rank :])
            if record.event_rank and len(plate.event) >= record.event_rank
            else None
        )
        pairs = family_shape_equations(patterns, event, actual, declared)
        if not self._unify_extents(pairs, scope, state):
            self._fail(
                node,
                f"family {record.name!r} has incompatible parameter/event extents",
                code="qiec-program",
            )
        return self._at_solved_extents(arguments, plate, state)

    def _at_solved_extents(
        self: _Elaborator,
        arguments: list[tuple[str, Value]],
        plate: PlateShape,
        state: _ProgramState,
    ) -> tuple[list[tuple[str, Value]], PlateShape]:
        """A distribution's arguments and plate at the open extents fixed so far.

        Parameters
        ----------
        arguments : list[tuple[str, Value]]
            The lowered arguments.
        plate : PlateShape
            The distribution's plate.
        state : _ProgramState
            The program's accumulating state.

        Returns
        -------
        tuple[list[tuple[str, Value]], PlateShape]
            Both with every fixed extent in place of its name.
        """
        if not state.extent_solution:
            return arguments, plate
        substitution = self._extent_substitution(state)
        return (
            [
                (name, substitute_value(value, substitution))
                for name, value in arguments
            ],
            substitute_plate(plate, substitution),
        )

    def _plated_type(
        self: _Elaborator, value: DistributionValue, scope: _Scope, node: object
    ) -> TypeExpr:
        """The ``Sampleable`` type of a plated construction.

        Parameters
        ----------
        value : DistributionValue
            The construction, whose claimed type is provisional.
        scope : _Scope
            The scope.
        node : object
            The source node.

        Returns
        -------
        TypeExpr
            The type the kernel assigns from the family, its arguments,
            and its plate.

        Raises
        ------
        QiecDiagnosticError
            If the kernel rejects the construction.
        """
        record = self.distribution_families[value.name]
        context = scope.context()
        argument_types = {
            name: self._value_type(argument, context, node)
            for name, argument in value.arguments
        }
        try:
            own = _plated_sample_type(
                value, record, argument_types, families=self.distribution_families
            )
        except KernelError as error:
            self._fail_kernel(node, error, fallback="qiec-program")
        return class_sample_type(record, argument_types, own) or own

    def _sampled_type(self, distribution: DistributionValue) -> TypeExpr:
        """The type a distribution's draws have.

        Parameters
        ----------
        distribution : DistributionValue
            The construction.

        Returns
        -------
        TypeExpr
            The element of its ``Sampleable`` type.
        """
        assert isinstance(distribution.result_type, TypeApplication)
        return cast(TypeExpr, distribution.result_type.arguments[0])

    def _step_plate(
        self: _Elaborator,
        step: SampleStep | ObserveStep | MarginalizeStep,
        record: DistributionFamily,
        morphism: MorphismDecl | None,
        group: PlateAxis | None,
    ) -> PlateShape:
        """The plate a step's distribution ranges over.

        Event axes come from the step's ``over``, else the morphism's
        ``[over=...]``, else a multivariate family's codomain factors;
        batch axes from the ``: Axis`` annotation, a ``Real N``
        codomain's width for a scalar family, and the ``iid_over`` axes
        (`_iid_plate`). An annotation beside an ``over`` is the plate
        its event is repeated over. A grouped marginalization's latent
        is batched over its group.

        Parameters
        ----------
        step : SampleStep | ObserveStep | MarginalizeStep
            The step.
        record : DistributionFamily
            The family.
        morphism : MorphismDecl | None
            The declared morphism the step draws through, if any.
        group : PlateAxis | None
            The grouping axis of this marginalization.

        Returns
        -------
        PlateShape
            The plate.
        """
        if isinstance(step, MarginalizeStep):
            batch: list[PlateAxis] = [group] if group is not None else []
            event: list[PlateAxis] = []
            if step.index is not None:
                axis = self._object_axis(step.index, step)
                if record.event_rank > 0:
                    event.append(axis)
                elif (
                    not _enumerable(record) or not _names_support(record, axis)
                ) and axis not in batch:
                    # The annotation names the support only when the
                    # family's atoms are as many as the axis's elements;
                    # otherwise it replicates the latent, one per element,
                    # which is the grouping when the block groups by it.
                    batch.append(axis)
            return PlateShape(batch=tuple(batch), event=tuple(event))
        return self._iid_plate(self._declared_plate(step, record, morphism), step)

    def _declared_plate(
        self: _Elaborator,
        step: SampleStep | ObserveStep,
        record: DistributionFamily,
        morphism: MorphismDecl | None,
    ) -> PlateShape:
        """The plate a step's annotation, ``over`` and morphism give it.

        An annotation naming an ``iid_over`` axis restates that axis,
        which `_iid_plate` places, and is read here as absent.

        Parameters
        ----------
        step : SampleStep | ObserveStep
            The step.
        record : DistributionFamily
            The family.
        morphism : MorphismDecl | None
            The declared morphism the step draws through, if any.

        Returns
        -------
        PlateShape
            The plate before the ``iid_over`` axes.
        """
        index = None if _annotation_is_iid(step) else step.index
        over = _step_over(step)
        if over:
            batch_axes: tuple[PlateAxis, ...] = ()
            if index is not None and not (
                isinstance(index, TypeName) and index.name in over
            ):
                # The annotation is the plate the event axes' draws are
                # repeated over: ``let p : Row <- sample Dirichlet(concentration=1.0)
                # [over=Col]`` draws one simplex point per row. An
                # annotation naming an event axis restates it.
                batch_axes = (self._object_axis(index, step),)
            rank = record.event_rank
            if rank <= 1 and len(over) > rank and not (rank == 0 and len(over) == 1):
                # The leading axes beyond the family's event rank index
                # an independent array of variates, sampled or observed:
                # ``Normal`` over
                # ``[B, C]`` is a ``(B, C)`` array of independent
                # normals, ``Dirichlet`` over ``[B, K]`` one ``K``-simplex
                # point per element of ``B``. They are batch axes after
                # the plate, in the order written.
                split = len(over) - rank
                return PlateShape(
                    batch=(
                        *batch_axes,
                        *(self._axis(name, step) for name in over[:split]),
                    ),
                    event=tuple(self._axis(name, step) for name in over[split:]),
                )
            return PlateShape(
                batch=batch_axes, event=tuple(self._axis(name, step) for name in over)
            )
        if morphism is not None:
            morphism_over = _option_axes(morphism.options, "over")
            if morphism_over:
                return PlateShape(
                    batch=(),
                    event=tuple(self._axis(name, step) for name in morphism_over),
                )
        event_axes: tuple[PlateAxis, ...] = ()
        if record.event_rank > 0 and morphism is not None:
            factors = [
                factor
                for factor in _factors(morphism.codomain)
                if isinstance(factor, TypeName)
            ]
            finite = [
                self._axis(factor.name, step)
                for factor in factors
                if self._program_objects.get(factor.name) is not None
                and self._program_objects[factor.name].extent is not None
            ]
            if len(finite) == record.event_rank:
                event_axes = tuple(finite)
            elif finite and record.event_rank == 1:
                event_axes = (finite[0],)
        if event_axes:
            return PlateShape(batch=(), event=event_axes)
        width: PlateAxis | None = None
        if (
            record.event_rank == 0
            and morphism is not None
            and isinstance(morphism.codomain, TypeName)
        ):
            info = self._program_objects.get(morphism.codomain.name)
            if info is not None and info.real_width is not None:
                width = PlateAxis(
                    name=morphism.codomain.name, size=_extent(info.real_width)
                )
        batch: list[PlateAxis] = []
        if index is not None:
            axis = self._object_axis(index, step)
            if record.event_rank > 0 and not _fixed_event(record):
                # A matrix family draws one square variate whose side is
                # the annotated axis; a vector family one vector over it.
                return PlateShape(
                    batch=(), event=tuple(axis for _ in range(record.event_rank))
                )
            # A scalar family, or one whose event shape its declaration
            # fixes, draws one variate per element of the annotated axis.
            batch.append(axis)
        if width is not None:
            batch.append(width)
        return PlateShape(batch=tuple(batch), event=())

    def _iid_plate(
        self: _Elaborator,
        plate: PlateShape,
        step: SampleStep | ObserveStep,
    ) -> PlateShape:
        """Place a step's ``iid_over`` axes in its plate's batch.

        The batch reads in a fixed order: the annotation when it is the
        plate, then each ``iid_over`` axis it does not already name, then
        the ``over`` axes beyond the family's event rank; the axes an
        argument carries beyond its parameter's rank are the batch only
        of a draw nothing else plates (`_broadcast_plate`). ``let x : A <- sample Normal(loc=0.0,
        scale=1.0) [over=[B, K], iid_over=I]`` has batch ``(A, I, B)``
        and event ``K``.

        Parameters
        ----------
        plate : PlateShape
            The plate the annotation, ``over`` and morphism give.
        step : SampleStep | ObserveStep
            The step.

        Returns
        -------
        PlateShape
            The plate with the ``iid_over`` axes after the annotation's.
        """
        iid = tuple(
            axis
            for axis in (self._axis(name, step) for name in _step_iid_over(step))
            if axis not in plate.batch
        )
        if not iid:
            return plate
        index = step.index
        lead = (
            1
            if index is not None
            and not _annotation_is_iid(step)
            and plate.batch[:1] == (self._object_axis(index, step),)
            else 0
        )
        return PlateShape(
            batch=(*plate.batch[:lead], *iid, *plate.batch[lead:]), event=plate.event
        )

    def _annotated_plate(
        self: _Elaborator,
        record: DistributionFamily,
        step: SampleStep | ObserveStep | MarginalizeStep,
        morphism: MorphismDecl | None,
        plate: PlateShape,
        lowered: _LoweredArguments,
        scope: _Scope,
    ) -> PlateShape:
        """Read a ``: Axis`` annotation on an event family against its arguments.

        The annotation names the variate's own axes when nothing else
        fixes them: ``let pi : K <- sample Dirichlet(concentration=1.0)``
        draws one point of the ``K``-simplex, the single literal spread
        over ``K``. When the arguments written as tensors fix the event,
        the annotation is the plate the draws are repeated over, whatever
        its extent: ``let pc : Item <- sample Dirichlet(concentration=[1.0,
        2.0, 3.0])`` draws one point of the three-simplex per element of
        ``Item``, and ``let s : Dim <- sample Wishart(df=4.0,
        covariance_matrix=S)`` one matrix per element of ``Dim``. An
        argument the plate sized (a spread literal, a free name typed by
        the draw) is not such evidence.

        Parameters
        ----------
        record : DistributionFamily
            The family.
        step : SampleStep | ObserveStep | MarginalizeStep
            The step.
        morphism : MorphismDecl | None
            The declared morphism the step draws through, if any.
        plate : PlateShape
            The plate as the annotation alone reads.
        lowered : _LoweredArguments
            The lowered arguments, with those the plate sized.
        scope : _Scope
            The scope.

        Returns
        -------
        PlateShape
            The plate, the annotated axis moved to the batch when the
            arguments written as tensors fix the event.
        """
        if (
            step.index is None
            or isinstance(step, MarginalizeStep)
            or _step_over(step)
            or _annotation_is_iid(step)
            or record.event_rank == 0
            or not record.event_sources
            or (morphism is not None and _option_axes(morphism.options, "over"))
        ):
            return plate
        actual = self._family_argument_shapes(
            record,
            [
                (name, value)
                for name, value in lowered.arguments
                if name not in lowered.plate_sized
            ],
            scope,
            step,
        )
        try:
            natural = match_family_shapes(record.effective_shape_signature, actual)
        except ValueError:
            return plate
        if not all(isinstance(size, IndexLiteral) for size in natural):
            return plate
        annotation = self._object_axis(step.index, step)
        return PlateShape(
            batch=(annotation, *(axis for axis in plate.batch if axis != annotation)),
            event=(),
        )

    def _broadcast_plate(
        self: _Elaborator,
        record: DistributionFamily,
        step: SampleStep | ObserveStep | MarginalizeStep,
        plate: PlateShape,
        arguments: list[tuple[str, Value]],
        scope: _Scope,
    ) -> PlateShape:
        """Read an unplated draw's plate off a tensor argument.

        An argument's axes beyond the rank its parameter takes are the
        batch, as the torch runtime broadcasts them, named after the
        argument when it is a binding: ``Normal(mu, 0.5)`` with ``mu`` a
        vector draws one coordinate per entry of ``mu``, and
        ``Dirichlet(concentration=c)`` with ``c`` a matrix one simplex
        point per row of ``c``.

        Parameters
        ----------
        record : DistributionFamily
            The family.
        step : SampleStep | ObserveStep | MarginalizeStep
            The step.
        plate : PlateShape
            The plate read off the step.
        arguments : list[tuple[str, Value]]
            The lowered arguments.
        scope : _Scope
            The scope.

        Returns
        -------
        PlateShape
            The plate unchanged when the step fixes one or no argument
            has axes beyond its parameter's rank; else those axes.

        Raises
        ------
        QiecDiagnosticError
            If two tensor arguments disagree in shape.
        """
        if plate.batch or plate.event:
            return plate
        ranks = {parameter.name: parameter.rank for parameter in record.parameters}
        axes: tuple[PlateAxis, ...] | None = None
        for name, value in arguments:
            shape = tensor_shape(self._value_type(value, scope.context(), step))
            rank = ranks.get(name, 0)
            if shape is None or len(shape[1]) <= rank:
                continue
            stem = value.local.name if isinstance(value, Var) else name
            found = tuple(
                PlateAxis(name=stem if index == 0 else f"{stem}_{index}", size=size)
                for index, size in enumerate(shape[1][: len(shape[1]) - rank])
            )
            if axes is None:
                axes = found
            elif tuple(axis.size for axis in axes) != tuple(
                axis.size for axis in found
            ):
                draw = (
                    step.var
                    if isinstance(step, MarginalizeStep)
                    else ", ".join(step.vars)
                )
                first, second = (
                    tuple(axis.size for axis in extent) for extent in (axes, found)
                )
                shorter, longer = sorted((first, second), key=len)
                self._fail(
                    step,
                    phrase(
                        f"{record.name} draw of {draw!r} reads parameters over axes of ",
                        *self._extents(first),
                        " and ",
                        *self._extents(second),
                        " entries, and has no clause that names the draw's axes",
                        *(
                            (
                                "; write ",
                                *self._clause_over(
                                    longer, before_event=record.event_rank > 0
                                ),
                            )
                            if longer[len(longer) - len(shorter) :] == shorter
                            else (
                                "; no clause fits both, since a parameter's axes "
                                "are the last of the draw's",
                            )
                        ),
                    ),
                    code="qiec-program",
                )
        if axes is None:
            return plate
        return PlateShape(batch=axes, event=())

    def _refuse_unnamed_axes(
        self: _Elaborator,
        record: DistributionFamily,
        step: SampleStep | ObserveStep | MarginalizeStep,
        plate: PlateShape,
        arguments: list[tuple[str, Value]],
        scope: _Scope,
    ) -> None:
        """Refuse a plated draw whose parameter has axes nothing names.

        A parameter of a plated draw ranges over the last of the draw's
        axes. One with other axes needs them named by an ``over`` clause.

        Parameters
        ----------
        record : DistributionFamily
            The family.
        step : SampleStep | ObserveStep | MarginalizeStep
            The step.
        plate : PlateShape
            The draw's plate.
        arguments : list[tuple[str, Value]]
            The lowered arguments.
        scope : _Scope
            The scope.

        Raises
        ------
        QiecDiagnosticError
            If the step has no ``over`` clause and a parameter has axes the
            plate does not end with.
        """
        if (
            isinstance(step, MarginalizeStep)
            or _step_over(step)
            or (isinstance(step, ObserveStep) and (step.via or step.via_axes))
        ):
            return
        axes = tuple(axis.size for axis in plate.batch)
        if not axes:
            return
        parameters = {parameter.name: parameter for parameter in record.parameters}
        for name, value in arguments:
            type_ = self._value_type(value, scope.context(), step)
            shape = tensor_shape(type_)
            if shape is None or name not in parameters:
                continue
            batch = tuple(shape[1][: len(shape[1]) - parameters[name].rank])
            if not batch or (
                _parameter_expectation(
                    parameters[name], type_, plate, event_rank=record.event_rank
                )
                is None
            ):
                continue
            extra = batch[len(axes) :] if batch[: len(axes)] == axes else batch
            self._fail(
                step,
                phrase(
                    f"parameter {name!r} of {record.name!r} has axes of ",
                    *self._extents(batch),
                    " entries, and the draw is over a plate of ",
                    *self._extents(axes),
                    "; name the axes of ",
                    *self._extents(extra),
                    " entries with ",
                    *self._clause_over(extra, before_event=record.event_rank > 0),
                ),
                code="qiec-distribution",
            )

    @staticmethod
    def _extents(sizes: Iterable[IndexTerm]) -> tuple[str | Mention, ...]:
        """The pieces of a phrase that gives the extents of several axes.

        Parameters
        ----------
        sizes : Iterable[IndexTerm]
            The extents, outermost first.

        Returns
        -------
        tuple[str | Mention, ...]
            The extents, separated by a multiplication sign.
        """
        return joined([mention_static(size) for size in sizes], " x ")

    def _clause_over(
        self: _Elaborator, sizes: tuple[IndexTerm, ...], *, before_event: bool = False
    ) -> tuple[str | Mention, ...]:
        """The pieces of a phrase that gives the ``over`` clause for some axes.

        Parameters
        ----------
        sizes : tuple[IndexTerm, ...]
            The extents of the axes, outermost first.
        before_event : bool
            Whether the clause goes on to name the variate's own axes.

        Returns
        -------
        tuple[str | Mention, ...]
            The clause itself when each extent is that of one declared
            object alone, else its description.
        """
        named = [
            [
                name
                for name, info in self._program_objects.items()
                if info.extent is not None and _extent(info.extent) == size
            ]
            for size in sizes
        ]
        if before_event or any(len(names) != 1 for names in named):
            return (
                "an `over` clause that names axes of ",
                *self._extents(sizes),
                " entries",
                *((" and then the variate's own",) if before_event else ()),
            )
        over = [names[0] for names in named]
        written = over[0] if len(over) == 1 else f"[{', '.join(over)}]"
        return (f"`[over={written}]`",)

    def _axis(self: _Elaborator, name: str, node: object) -> PlateAxis:
        """A plate axis named by an object with a known extent.

        Parameters
        ----------
        name : str
            The object's name.
        node : object
            The source node.

        Returns
        -------
        PlateAxis
            The axis.

        Raises
        ------
        QiecDiagnosticError
            If the name is no object with a static extent, or the object
            of a type that is not finite (``qiec-axis``).
        """
        info = self._program_objects.get(name)
        written = None if info is None else info.declared_type
        if written is None and self._names_value_type(name):
            written = QiecTypeName(name=name)
        if (info is None or info.extent is None) and written is not None:
            extent = self._axis_dimension(
                written.with_(
                    line=getattr(node, "line", 0), col=getattr(node, "col", 0)
                ),
                (),
                None,
            )
            return PlateAxis(name=axis_name(extent), size=extent)
        if info is None or info.extent is None:
            self._fail(
                node,
                f"axis {name!r} names no object with a static extent and no finite "
                "type",
                code="qiec-program",
            )
        return PlateAxis(name=name, size=_extent(info.extent))

    def _object_axis(self: _Elaborator, expr: ObjectExpr, node: object) -> PlateAxis:
        """A plate axis from an index annotation.

        Parameters
        ----------
        expr : ObjectExpr
            The annotation: an object name, a ``FinSet N``, or a product
            of objects, which flattens to one axis.
        node : object
            The source node.

        Returns
        -------
        PlateAxis
            The axis.

        Raises
        ------
        QiecDiagnosticError
            If the expression has no static extent.
        """
        if isinstance(expr, TypeName):
            if expr.name.isdigit():
                return PlateAxis(name=expr.name, size=_extent(int(expr.name)))
            return self._axis(expr.name, node)
        info = self._object_info(expr, node)
        if info.extent is None:
            self._fail(
                node, "an index annotation needs a static extent", code="qiec-program"
            )
        named = written_object(self, expr)
        if named is not None:
            self._product_objects[_axis_name(expr)] = named
        return PlateAxis(name=_axis_name(expr), size=_extent(info.extent))

    def _nominal_factors_of(self: _Elaborator, name: str) -> tuple[str, ...]:
        """The named objects a declared object is the product of.

        Parameters
        ----------
        name : str
            The object.

        Returns
        -------
        tuple[str, ...]
            The factors of an object declared as a product of declared
            finite sets, in order, and the object's own name for any other.
        """
        info = self._program_objects.get(name)
        if info is None or info.arrow_factors is None:
            return (name,)
        return tuple(factor.name for factor in info.arrow_factors)

    def _object_info(self: _Elaborator, expr: ObjectExpr, node: object) -> ObjectInfo:
        """The shape an object expression denotes.

        Parameters
        ----------
        expr : ObjectExpr
            The expression.
        node : object
            The source node.

        Returns
        -------
        ObjectInfo
            Its extent, real width, and finiteness.

        Raises
        ------
        QiecDiagnosticError
            If the expression names an unknown object or one with no
            static shape.
        """
        info = _object_expr_info(expr, self._program_objects)
        if info is None:
            self._fail(
                node,
                f"object expression {_axis_name(expr)!r} has no static shape",
                code="qiec-program",
            )
        return info

    # ------------------------------------------------------------------
    # arguments

    def _family_arguments(
        self: _Elaborator,
        record: DistributionFamily,
        resolved: ResolvedDist,
        step: SampleStep | ObserveStep | MarginalizeStep,
        plate: PlateShape,
        scope: _Scope,
        state: _ProgramState,
        via: tuple[str, ...] | None,
        group: PlateAxis | None,
        morphism: MorphismDecl | None,
    ) -> _LoweredArguments:
        """Lower a step's arguments to the family's named parameters.

        The step's own arguments keep their structure; positions the
        resolver filled from a morphism's declaration or options come in
        wire form. Each is lowered against the parameter it fills, and a
        grouped argument reaching a grouped observation is re-indexed by
        the index map.

        Parameters
        ----------
        record : DistributionFamily
            The family.
        resolved : ResolvedDist
            The resolver's family and wire arguments.
        step : SampleStep | ObserveStep | MarginalizeStep
            The step.
        plate : PlateShape
            The distribution's plate.
        scope : _Scope
            The scope.
        state : _ProgramState
            The program's accumulating state.
        via : str | None
            The index map of a grouped observation.
        group : PlateAxis | None
            The grouping axis in force.
        morphism : MorphismDecl | None
            The morphism drawn through, whose codomain names the classes
            of a class family.

        Returns
        -------
        _LoweredArguments
            The named arguments in registry order, with those the plate
            sized.

        Raises
        ------
        QiecDiagnosticError
            If more arguments are supplied than the family has
            parameters.
        """
        direct_family = (
            step.morphism in self.distribution_families
            or step.morphism in OPERATOR_ALIASES
        )
        structural: tuple[DrawArg, ...] = (step.args or ()) if direct_family else ()
        if (
            not structural
            and not step.args
            and morphism is not None
            and morphism.init_family is not None
            and OPERATOR_ALIASES.get(
                morphism.init_family.family, morphism.init_family.family
            )
            == record.name
            and morphism.init_family.args
        ):
            init = morphism.init_family
            structural = init.args
        wire = tuple(resolved.args or ())
        raw: list[DrawArg | str | float | _Spread] = (
            list(structural) if structural else list(wire)
        )
        if (
            record.name == "Categorical"
            and not structural
            and not (morphism is not None and step.args)
        ):
            self._fail(
                step,
                "Categorical requires exactly one explicit parameterization; "
                "use probs=... or logits=...",
                code="qiec-program",
            )
        if structural:
            return self._named_family_arguments(
                record,
                resolved.family,
                list(structural),
                step,
                plate,
                scope,
                state,
                via,
                group,
            )

        raw = self._bundle_vector_argument(record, raw, step, plate, state)
        if len(raw) > len(record.parameters):
            self._fail(
                step,
                f"family {record.name!r} takes at most {len(record.parameters)} "
                f"parameters ({', '.join(record.parameter_names)})",
                code="qiec-program",
            )
        lowered = self._lower_family_parameters(
            record,
            list(zip(record.parameters, raw, strict=False)),
            step,
            plate,
            scope,
            state,
            via,
            group,
        )
        self._refuse_static_arguments(
            record, record.name, tuple(raw), lowered.arguments, step
        )
        return lowered

    def _named_family_arguments(
        self: _Elaborator,
        record: DistributionFamily,
        surface_family: str,
        raw: list[DrawArg],
        step: SampleStep | ObserveStep | MarginalizeStep,
        plate: PlateShape,
        scope: _Scope,
        state: _ProgramState,
        via: tuple[str, ...] | None,
        group: PlateAxis | None,
    ) -> _LoweredArguments:
        """Bind a keyword-only construction to one complete family schema.

        Parameters
        ----------
        record : DistributionFamily
            Canonical semantic family.
        surface_family : str
            Authored constructor name selecting accepted keyword schemas.
        raw : list[DrawArg]
            Authored arguments before canonical ordering.
        step : SampleStep | ObserveStep | MarginalizeStep
            Draw supplying source locations.
        plate : PlateShape
            Batch and event axes of the construction.
        scope : _Scope
            Current lexical environment.
        state : _ProgramState
            Accumulated bindings and inferred extents.
        via : tuple[str, ...] or None
            Group-to-row index maps.
        group : PlateAxis or None
            Active grouping axis.

        Returns
        -------
        _LoweredArguments
            Lowered named arguments in canonical constructor order, with
            those the plate sized.
        """
        try:
            bound = bind_family_arguments(
                surface_family, tuple(raw), record.parameter_names, allow_defaults=False
            )
        except TypeError as error:
            self._fail(step, str(error), code="qiec-program")

        pairs: list[tuple[FamilyParameter, DrawArg | str | float | _Spread]] = []
        for parameter_name, source_argument in bound:
            try:
                parameter = _semantic_family_parameter(
                    record, parameter_name, surface_family
                )
            except KeyError:
                self._fail(
                    step,
                    f"family {record.name!r} has no parameter "
                    f"{parameter_name!r}; it takes "
                    f"{', '.join(record.parameter_names)}",
                    code="qiec-program",
                )
            # A plate mismatch may prevent lowering the argument altogether.
            # Check a written matrix row by row before assigning its axes.
            if (
                parameter.constraint in SIMPLEX_SETS
                and isinstance(source_argument, DrawArgList)
                and any(isinstance(item, DrawArgList) for item in source_argument.items)
                and (value := written_value(source_argument)) is not None
            ):
                self._refuse_static_arguments(
                    record, surface_family, tuple(raw), ((parameter.name, value),), step
                )
            argument: DrawArg | str | float | _Spread = source_argument
            if len(bound) == 1:
                bundled = self._bundle_vector_argument(
                    record, [argument], step, plate, state
                )
                argument = bundled[0]
            pairs.append((parameter, argument))
        lowered = self._lower_family_parameters(
            record, pairs, step, plate, scope, state, via, group
        )
        self._refuse_static_arguments(
            record, surface_family, tuple(raw), lowered.arguments, step
        )
        return lowered

    def _refuse_static_arguments(
        self: _Elaborator,
        record: DistributionFamily,
        surface_family: str,
        raw: tuple[DrawArg | str | float | _Spread, ...],
        arguments: tuple[tuple[str, Value], ...],
        node: object,
    ) -> None:
        """Refuse arguments whose fixed values name no law of the family.

        Parameters
        ----------
        record : DistributionFamily
            The family.
        surface_family : str
            The family as written.
        raw : tuple[DrawArg | str | float | _Spread, ...]
            The arguments as written, for their locations and names.
        arguments : tuple[tuple[str, Value], ...]
            The lowered arguments, by the record's parameter names.
        node : object
            The draw or application, where no argument has a location.

        Raises
        ------
        QiecDiagnosticError
            ``qiec-simplex`` or ``qiec-parameter``, at the argument, if one
            is outside its parameter's set or a relation the record states
            fails (`quivers.dsl.static_parameters`).
        """
        written = {
            _semantic_family_parameter(
                record, item.parameter, surface_family
            ).name: item
            for item in raw
            if isinstance(item, DrawArgNamed)
        }
        refusal: StaticRefusal | None = None
        place: object = node
        for name, value in arguments:
            source = written.get(name)
            refusal = refused_argument(
                surface_family,
                name if source is None else source.parameter,
                record.parameter(name),
                value,
            )
            if refusal is not None:
                if source is not None:
                    place = (
                        source.value
                        if refusal.code == SIMPLEX_CODE
                        and getattr(source.value, "line", 0)
                        else source
                    )
                break
        if refusal is None:
            refusal = refused_arguments(
                surface_family, record.conditions, dict(arguments)
            )
            if refusal is not None:
                place = written.get(refusal.parameter, node)
        if refusal is not None:
            self._fail(place, refusal.message, code=refusal.code)

    def _lower_family_parameters(
        self: _Elaborator,
        record: DistributionFamily,
        pairs: list[tuple[FamilyParameter, DrawArg | str | float | _Spread]],
        step: SampleStep | ObserveStep | MarginalizeStep,
        plate: PlateShape,
        scope: _Scope,
        state: _ProgramState,
        via: tuple[str, ...] | None,
        group: PlateAxis | None,
    ) -> _LoweredArguments:
        """Lower each argument against its parameter, sizing free names by the draw.

        The family's dependent shape signature relates intrinsic parameter
        and sample-event dimensions. Typed arguments and explicit event axes
        constrain fresh open extents before free tensor names are lowered.
        Parameters sharing a signature index thus share one extent, including
        structural parameter dimensions unrelated to the scalar sample.

        Parameters
        ----------
        record : DistributionFamily
            The family.
        pairs : list[tuple[FamilyParameter, DrawArg | str | float | _Spread]]
            Each parameter with the argument filling it, in order.
        step : SampleStep | ObserveStep | MarginalizeStep
            The step.
        plate : PlateShape
            The distribution's plate.
        scope : _Scope
            The scope.
        state : _ProgramState
            The program's accumulating state.
        via : str | None
            The index map of a grouped observation.
        group : PlateAxis | None
            The grouping axis in force.

        Returns
        -------
        _LoweredArguments
            The named arguments, in the order of ``pairs``, with the
            parameters whose argument the plate sized: a spread literal and
            a free name typed by the draw's extents.
        """
        hints = {}
        signature = record.effective_shape_signature
        for parameter, argument in pairs:
            name = self._tied_free_name(parameter, argument, plate, scope)
            if name is None:
                continue
            for axis, term in enumerate(signature.parameter_shape(parameter.name)):
                if isinstance(term, IndexVariable):
                    hints.setdefault(
                        term.name,
                        f"{name}_extent"
                        if parameter.rank == 1
                        else f"{name}_extent{axis}",
                    )
        known = set(state.extents) | set(hints.values())
        statics = self._step_statics(record, step)
        patterns, event_shape = self._family_shape_patterns(
            record, state, hints, statics
        )
        # The extents this draw opened that no free name carries: only the
        # other arguments and the step's axes can fix them.
        unanchored = set(state.extents) - known
        declared = (
            tuple(axis.size for axis in plate.event[-record.event_rank :])
            if record.event_rank
            and len(plate.event) >= record.event_rank
            and not self._provisional_event(record, step)
            else None
        )
        values: dict[int, Value] = {}
        tied: list[int] = []
        spread: list[int] = []
        bijections: list[int] = []
        for position, (parameter, argument) in enumerate(pairs):
            if parameter.constraint == "bijection":
                bijections.append(position)
                continue
            if self._tied_free_name(parameter, argument, plate, scope) is not None:
                tied.append(position)
                continue
            try:
                spreads = _spread_literal(record, parameter, argument)
            except ValueError as error:
                self._fail(step, str(error), code="qiec-program")
            if spreads:
                spread.append(position)
                continue
            value = self._draw_argument(argument, parameter, plate, scope, state, step)
            if parameter.unit_trailing_axis:
                value = self._unit_trailing_axis(value, parameter, scope, step)
            values[position] = value
        for position in bijections:
            law = self._pushed_law(
                record,
                [
                    (other.name, values[index])
                    for index, (other, _) in enumerate(pairs)
                    if index in values
                ],
                scope,
                step,
            )
            values[position] = self._bijection(
                pairs[position][1], law, plate, scope, state, step
            )
        actual = self._family_argument_shapes(
            record,
            [(pairs[position][0].name, value) for position, value in values.items()],
            scope,
            step,
        )
        equations = family_shape_equations(patterns, event_shape, actual, declared)
        if not self._unify_extents(equations, scope, state):
            conflict = (
                static_argument_conflict(signature, statics, actual, declared)
                if statics
                else None
            )
            if conflict is not None:
                self._fail(
                    step,
                    f"distribution {record.name!r}: {conflict}",
                    code="qiec-program",
                )
            # Preserve both-use diagnostics after a conflicting joint solve.
            # The same Nat solver projects only declared event evidence here;
            # this projection explains the failure and does not change scope.
            if declared is not None:
                try:
                    anchor = infer_index_extents(
                        [
                            (pattern, int(axis.value))
                            for pattern, axis in zip(event_shape, declared, strict=True)
                            if isinstance(axis, IndexLiteral)
                        ]
                    )
                except ValueError, TypeError:
                    anchor = {}
                substitution = StaticSubstitution(
                    types=(),
                    indices=tuple(
                        (name, IndexLiteral(value=size, sort=NAT))
                        for name, size in anchor.items()
                    ),
                    effects=(),
                )
                event_names = _index_variables_in(event_shape)
                for parameter, argument in pairs:
                    for pattern, found in zip(
                        patterns[parameter.name],
                        actual.get(parameter.name, ()),
                        strict=False,
                    ):
                        wanted = substitute_index(pattern, substitution)
                        if (
                            isinstance(found, IndexLiteral)
                            and isinstance(wanted, IndexLiteral)
                            and found != wanted
                            and _index_variables_in((pattern,)) & event_names
                        ):
                            names = (
                                _argument_names(argument)
                                if isinstance(
                                    argument,
                                    DrawArgName
                                    | DrawArgNamed
                                    | DrawArgIndex
                                    | DrawArgList
                                    | DrawArgDist
                                    | DrawArgScalar
                                    | DrawArgValue,
                                )
                                else [argument]
                                if isinstance(argument, str)
                                else []
                            )
                            source = names[0] if names else parameter.name
                            self._fail(
                                step,
                                phrase(
                                    f"{record.name} reads its {parameter.name!r} from {source!r}, an axis of extent ",
                                    mention_static(found),
                                    ", but the sample's axis it spans has extent ",
                                    mention_static(wanted),
                                ),
                                code="qiec-program",
                            )
            reason = (
                unsolved_extent(record.shape_signature, actual, declared)
                if record.shape_signature is not None
                else None
            )
            self._fail(
                step,
                f"family {record.name!r} has incompatible or underdetermined "
                "parameter/event extents" + (f": {reason}" if reason else ""),
                code="qiec-program",
            )
        for position in tied:
            parameter, argument = pairs[position]
            extents = tuple(
                self._resolved_extent(t, state) for t in patterns[parameter.name]
            )
            value = self._draw_argument(
                argument, parameter, plate, scope, state, step, extents=extents
            )
            values[position] = value
            actual = self._family_argument_shapes(
                record, [(parameter.name, value)], scope, step
            )
            if not self._unify_extents(
                family_shape_equations(patterns, event_shape, actual), scope, state
            ):
                self._fail(
                    step,
                    f"parameter {parameter.name!r} of family {record.name!r} has incompatible event extents",
                    code="qiec-program",
                )
        for position in spread:
            parameter, argument = pairs[position]
            number = _scalar_literal(argument)
            assert number is not None
            extents = tuple(
                self._resolved_extent(t, state) for t in patterns[parameter.name]
            )
            if _index_variables_in(extents) & unanchored:
                self._fail(
                    step,
                    f"family {record.name!r} reads the number written for its "
                    f"{parameter.name!r} at every entry of a tensor whose "
                    "extents neither another argument nor the step's axes "
                    f"fix; write the {parameter.name} as a tensor",
                    code="qiec-program",
                )
            literal = _literal(number, _element_of(parameter) == INT)
            value: Value = literal
            for depth in reversed(range(len(extents))):
                value = Comprehension(
                    binder=Local(
                        name=f"__spread_{state.current_site_cell[0]}_{parameter.name}_{depth}",
                        type=INT,
                    ),
                    extent=extents[depth],
                    body=value,
                    result_type=tensor_type(literal.type, extents[depth:]),
                )
            values[position] = value
        if state.extent_solution:
            # A free name's typing may fix an extent an argument lowered
            # before it reads.
            self._apply_extent_solution(scope, state)
            substitution = self._extent_substitution(state)
            values = {
                position: substitute_value(value, substitution)
                for position, value in values.items()
            }
        arguments: list[tuple[str, Value]] = []
        for position, (parameter, _) in enumerate(pairs):
            value = values[position]
            if via is not None and group is not None:
                value = self._grouped(value, via, group, plate, scope, state, step)
            arguments.append((parameter.name, value))
        return _LoweredArguments(
            arguments=tuple(arguments),
            plate_sized=frozenset(
                parameter.name
                for position, (parameter, argument) in enumerate(pairs)
                if position in tied
                or position in spread
                or isinstance(argument, _Spread)
            ),
        )

    def _provisional_event(
        self: _Elaborator,
        record: DistributionFamily,
        step: SampleStep | ObserveStep | MarginalizeStep,
    ) -> bool:
        """Whether a draw's event axes come from an annotation its arguments may override.

        A vector family's ``: Axis`` annotation, with no axis-role
        clause, names the event axis only when no argument written as a
        tensor fixes the event; otherwise it is the plate the draws repeat
        over, whatever the event's size.

        Parameters
        ----------
        record : DistributionFamily
            The family.
        step : SampleStep | ObserveStep | MarginalizeStep
            The step.

        Returns
        -------
        bool
            Whether the plate's event axes are such an annotation.
        """
        if (
            step.index is None
            or isinstance(step, MarginalizeStep)
            or _step_over(step)
            or _annotation_is_iid(step)
            or record.event_rank == 0
            or not record.event_sources
        ):
            return False
        morphism = self._program_morphisms.get(step.morphism)
        return morphism is None or not _option_axes(morphism.options, "over")

    def _family_shape_patterns(
        self: _Elaborator,
        record: DistributionFamily,
        state: _ProgramState,
        hints: Mapping[str, str] | None = None,
        statics: tuple[IndexTerm, ...] = (),
    ) -> tuple[dict[str, tuple[IndexTerm, ...]], tuple[IndexTerm, ...]]:
        """Freshen one local shape telescope into the existing extent scope.

        Parameters
        ----------
        record : DistributionFamily
            Family carrying the shared dependent shape contract.
        state : _ProgramState
            Existing program extent scope and solutions.
        hints : Mapping[str, str] or None
            Preferred names for dimensions inferred from free arguments.
        statics : tuple[IndexTerm, ...]
            The sizes the draw writes for the telescope, which stand for
            its binders; when there are none every binder is an open extent.

        Returns
        -------
        tuple[dict[str, tuple[IndexTerm, ...]], tuple[IndexTerm, ...]]
            Parameter and sample-event patterns at those sizes.
        """
        telescope = record.effective_shape_signature.telescope
        if statics:
            return instantiate_family_shapes(
                record.effective_shape_signature,
                {
                    binder.name: size
                    for binder, size in zip(telescope, statics, strict=True)
                },
            )
        indices = {}
        for binder in telescope:
            name = (hints or {}).get(
                binder.name, f"__family_shape_{len(state.extents)}_{binder.name}"
            )
            while name in state.extents:
                name += "_"
            indices[binder.name] = self._open_extent(name, state)
        return instantiate_family_shapes(record.effective_shape_signature, indices)

    def _family_argument_shapes(
        self: _Elaborator,
        record: DistributionFamily,
        arguments: Sequence[tuple[str, Value]],
        scope: _Scope,
        node: object,
    ) -> dict[str, tuple[IndexTerm, ...]]:
        """Read intrinsic parameter dimensions while excluding plate prefixes.

        Parameters
        ----------
        record : DistributionFamily
            Family declaring each parameter's rank.
        arguments : Sequence[tuple[str, Value]]
            Named arguments whose types are already available.
        scope : _Scope
            Value typing scope.
        node : object
            Source node for a typing diagnostic.

        Returns
        -------
        dict[str, tuple[IndexTerm, ...]]
            Intrinsic dimensions; scalar broadcasts supply no shape evidence.
        """
        result = {}
        for name, value in arguments:
            parameter = record.parameter(name)
            if not parameter.rank:
                result[name] = ()
                continue
            shape = tensor_shape(self._value_type(value, scope.context(), node))
            if shape is not None and len(shape[1]) >= parameter.rank:
                result[name] = tuple(shape[1][-parameter.rank :])
        return result

    def _tied_free_name(
        self: _Elaborator,
        parameter: FamilyParameter,
        argument: DrawArg | str | float | _Spread,
        plate: PlateShape,
        scope: _Scope,
    ) -> str | None:
        """The free name filling a parameter whose axes the draw sizes.

        Parameters
        ----------
        parameter : FamilyParameter
            The parameter.
        argument : DrawArg | str | float | _Spread
            The argument filling it.
        plate : PlateShape
            The distribution's plate.
        scope : _Scope
            The scope.

        Returns
        -------
        str | None
            The unbound name when the argument requires intrinsic tensor
            dimensions. A scalar-broadcasting vector beside event axes keeps
            the existing scalar interpretation; matrices and structural
            tables require their signature dimensions, and so does a name
            read through a rowwise operation. ``None`` otherwise.
        """
        if not parameter.rank:
            return None
        if isinstance(argument, DrawArgNamed):
            argument = argument.value
        rowwise = False
        if isinstance(argument, DrawArgName):
            name = argument.text
        elif isinstance(argument, str):
            if _is_number_text(argument) or "[" in argument:
                return None
            name = argument
        elif isinstance(argument, DrawArg) and isinstance(
            row := _row_operand(argument), LetExprVar
        ):
            # A rowwise operation keeps every axis of the name it reads, and
            # reads a tensor: the name has no scalar interpretation.
            name = row.name
            rowwise = True
        else:
            return None
        if (
            scope.lookup(name) is not None
            or name in self._program_morphisms
            or name in self._pinned_types
        ):
            return None
        if (
            parameter.scalar_broadcast
            and not rowwise
            and plate.event
            and parameter.constraint not in _MATRIX_CONSTRAINTS
            and parameter.rank < 2
        ):
            return None
        return name

    def _bundle_vector_argument(
        self: _Elaborator,
        record: DistributionFamily,
        raw: list[DrawArg | str | float | _Spread],
        step: SampleStep | ObserveStep | MarginalizeStep,
        plate: PlateShape,
        state: _ProgramState,
    ) -> list[DrawArg | str | float | _Spread]:
        """Gather scalar literals filling a family's one vector parameter.

        A family whose only parameter is a vector, such as ``Dirichlet``,
        is written with its entries spread as positional literals:
        ``Dirichlet(concentration=[1.0, 2.0, 3.0])`` is the three-simplex with that
        concentration. A single literal, ``Dirichlet(1.0)``, is the
        symmetric concentration on a simplex whose dimension the step's
        axis fixes, or the codomain the draw is returned at
        (`_returned_length`).

        Parameters
        ----------
        record : DistributionFamily
            The family.
        raw : list[DrawArg | str | float | _Spread]
            The arguments as written.
        step : SampleStep | ObserveStep | MarginalizeStep
            The step.
        plate : PlateShape
            The distribution's plate, whose event axis fixes the vector's
            length when the step annotates one.
        state : _ProgramState
            The program's accumulating state.

        Returns
        -------
        list[DrawArg | str | float | _Spread]
            The arguments, the literals gathered into one list argument
            when the family takes a vector, a single literal spread over
            its dimension; unchanged otherwise.

        Raises
        ------
        QiecDiagnosticError
            If nothing fixes the length of a single literal's vector:
            the step names no axis, and the program does not return the
            draw at a row of fixed length.
        """
        if len(record.parameters) != 1 or record.parameters[0].rank != 1:
            return raw
        if record.parameters[0].constraint in ("sampleable", "bijection"):
            return raw
        literals = [
            item
            for item in raw
            if isinstance(item, float | int | DrawArgScalar)
            or (isinstance(item, str) and _is_number_text(item))
        ]
        if not raw or len(literals) != len(raw):
            return raw
        items = tuple(
            item
            if isinstance(item, DrawArgScalar)
            else DrawArgScalar(
                value=item
                if isinstance(item, int | float)
                else float(item)
                if any(c in item for c in ".eE")
                else int(item),
                line=step.line,
                col=step.col,
            )
            for item in literals
        )
        if len(items) >= 2:
            return [DrawArgList(items=items, line=step.line, col=step.col)]
        if plate.event:
            length = plate.event[-1].size
            if not isinstance(length, IndexLiteral):
                self._fail(
                    step,
                    f"family {record.name!r} takes a vector whose length the "
                    "annotated axis leaves open; write its entries",
                    code="qiec-program",
                )
            dimension = length.value
        else:
            dimension = self._returned_length(step, state)
            if dimension is None:
                self._refuse_codomain(
                    state.declaration,
                    step,
                    (),
                    phrase(
                        f"nothing fixes how many entries {record.name!r} draws: its "
                        f"{record.parameters[0].name!r} is one number, the step names "
                        "no axis, and the program does not return the draw at a "
                        "codomain of fixed length; name the axis, as `[over=K]`, or "
                        "write one number per entry"
                    ),
                )
                state.unfixed_lengths.add((step.line, step.col))
                info = self._object_info(state.declaration.codomain, step)
                dimension = None if info.extent is None else _fixed_extent(info.extent)
            if dimension is None:
                self._fail(
                    step,
                    f"family {record.name!r} takes a vector whose length the "
                    "program's codomain leaves open; write its entries",
                    code="qiec-program",
                )
            state.codomain_lengths[step.line, step.col] = dimension
        return [_Spread(value=items[0].value, dimension=dimension)]

    def _returned_length(
        self: _Elaborator,
        step: SampleStep | ObserveStep | MarginalizeStep,
        state: _ProgramState,
    ) -> int | None:
        """The length of the row a program returns a step's draw at.

        A coordinate space such as ``Real 3`` holds rows of three numbers,
        so a draw the program returns there has three entries. ``Real 1``
        holds a table of any length, and a finite set holds no row.

        Parameters
        ----------
        step : SampleStep | ObserveStep | MarginalizeStep
            The step.
        state : _ProgramState
            The program's accumulating state.

        Returns
        -------
        int | None
            The length, or ``None`` when the program does not return the
            draw itself, or returns it at a space that fixes no length.
        """
        names = state.declaration.return_vars
        factors = _factors(state.declaration.codomain)
        if (
            isinstance(step, MarginalizeStep)
            or len(step.vars) != 1
            or len(factors) != len(names)
        ):
            return None
        for name, factor in zip(names, factors, strict=True):
            if name == step.vars[0]:
                info = self._object_info(factor, step)
                if info.coordinates is not None and info.width == 1:
                    return None
                value = self._object_value(info, step)
                shape = None if value is None else tensor_shape(value)
                return _fixed_extent(shape[1][-1]) if shape and shape[1] else None
        return None

    def _unit_trailing_axis(
        self: _Elaborator,
        value: Value,
        parameter: FamilyParameter,
        scope: _Scope,
        step: SampleStep | ObserveStep | MarginalizeStep,
    ) -> Value:
        """Read a value one rank short as having a trailing axis of extent 1.

        Parameters
        ----------
        value : Value
            The lowered argument.
        parameter : FamilyParameter
            The parameter it fills, which declares ``unit_trailing_axis``.
        scope : _Scope
            The scope.
        step : SampleStep | ObserveStep | MarginalizeStep
            The step, for diagnostics.

        Returns
        -------
        Value
            The value itself when its rank is the parameter's; otherwise,
            for a value of one rank less, the tensor whose entry at
            ``(i, ..., 0)`` is the value's entry at ``(i, ...)``.
        """
        shape = tensor_shape(self._value_type(value, scope.context(), step))
        if shape is None or len(shape[1]) != parameter.rank - 1:
            return value
        element, dims = shape
        unit = _extent(1)

        def lifted(inner: Value, axes: tuple[IndexTerm, ...], depth: int) -> Value:
            if not axes:
                return TensorValue(
                    items=(inner,), result_type=tensor_type(element, (unit,))
                )
            binder = Local(name=f"__{parameter.name}_unit_axis{depth}", type=INT)
            rest = axes[1:]
            entry = Gather(
                value=inner,
                index=Var(local=binder),
                result_type=tensor_type(element, rest) if rest else element,
            )
            return Comprehension(
                binder=binder,
                extent=axes[0],
                body=lifted(entry, rest, depth + 1),
                result_type=tensor_type(element, (*axes, unit)),
            )

        return lifted(value, tuple(dims), 0)

    def _draw_argument(
        self: _Elaborator,
        argument: DrawArg | str | float | _Spread,
        parameter: FamilyParameter | _ScalarParameter,
        plate: PlateShape,
        scope: _Scope,
        state: _ProgramState,
        node: object,
        extents: tuple[IndexTerm, ...] | None = None,
    ) -> Value:
        """Lower one draw argument against the parameter it fills.

        Parameters
        ----------
        argument : DrawArg | str | float | _Spread
            The argument: a tagged node, wire text or a number, or a
            literal spread over a vector.
        parameter : FamilyParameter | _ScalarParameter
            The family parameter, which fixes the element type and rank.
        plate : PlateShape
            The distribution's plate.
        scope : _Scope
            The scope.
        state : _ProgramState
            The program's accumulating state.
        node : object
            The source node.
        extents : tuple[IndexTerm, ...] | None
            The extents the draw fixes for each axis of a free name
            filling the parameter; ``None`` when it fixes none.

        Returns
        -------
        Value
            The lowered value.

        Raises
        ------
        QiecDiagnosticError
            If the argument is a nested distribution where a value is
            expected, or names something unreadable.
        """
        element = _element_of(parameter)
        integral = element == INT
        rank = parameter.rank
        constraint = parameter.constraint
        if constraint == "boolean":
            text = argument.text if isinstance(argument, DrawArgName) else argument
            if isinstance(text, str) and text in {"true", "false"}:
                return LiteralValue(value=text == "true", type=BOOL)
        if isinstance(argument, _Spread):
            # A single literal spread over a vector parameter is the
            # same number at every position of the vector.
            spread = Local(name=f"__spread_{state.current_site_cell[0]}", type=INT)
            return Comprehension(
                binder=spread,
                extent=_extent(argument.dimension),
                body=_literal(argument.value, integral),
                result_type=tensor_type(element, (_extent(argument.dimension),)),
            )
        if isinstance(argument, float | int):
            return _literal(argument, integral)
        if isinstance(argument, DrawArgScalar):
            return _literal(argument.value, integral)
        if isinstance(argument, DrawArgNamed):
            return self._draw_argument(
                argument.value, parameter, plate, scope, state, node, extents
            )
        elif isinstance(argument, DrawArgName):
            return self._named_argument(
                argument.text,
                element,
                rank,
                constraint,
                plate,
                scope,
                state,
                node,
                extents,
            )
        row = _row_operand(argument) if isinstance(argument, DrawArg) else None
        if (
            rank > 0
            and isinstance(row, LetExprVar)
            and scope.lookup(row.name) is None
            and scope.reads(row.name) is None
        ):
            # A rowwise operation keeps every axis of its operand, so a free
            # name under one has the type it has as the argument itself.
            self._named_argument(
                row.name,
                element,
                rank,
                constraint,
                plate,
                scope,
                state,
                node,
                extents,
            )
        if isinstance(argument, DrawArgIndex):
            if is_value_call(argument):
                return self._let_value(
                    argument_expression(argument), scope, state, node
                )
            return self._indexed_argument(
                argument.name, plain_indices(argument), element, scope, state, node
            )
        if isinstance(argument, DrawArgValue):
            return self._let_value(argument.value, scope, state, node)
        if isinstance(argument, DrawArgList) and constraint == "sampleable":
            return self._distribution_list(argument, scope, state, node)
        if isinstance(argument, DrawArgList):
            return self._list_argument(argument, element, scope, state, node)
        if isinstance(argument, DrawArgDist):
            if constraint == "sampleable":
                return self._nested_distribution(argument, scope, state, node)
            try:
                applied = applied_argument(
                    argument,
                    lambda name: (
                        name not in self.distribution_families
                        and (
                            name in self.computation_signatures
                            or name in self._lambda_macros
                            or scope.lookup(name) is not None
                        )
                    ),
                )
                value = argument_expression(applied)
            except NotAValue as error:
                self._fail(
                    node,
                    f"a nested distribution {error.called!r} fills a parameter "
                    "that takes a value"
                    if error.called in self.distribution_families
                    else f"{error.called!r}, called in a draw's argument, is no "
                    "builtin, computation or function in scope",
                    code="qiec-program",
                )
            return self._let_value(value, scope, state, node)
        text = str(argument)
        if _is_number_text(text):
            return _literal(
                float(text) if any(c in text for c in ".eE") else int(text), integral
            )
        if "[" in text:
            base, _, rest = text.partition("[")
            indices = tuple(item.rstrip("]") for item in rest.split("["))
            return self._indexed_argument(base, indices, element, scope, state, node)
        return self._named_argument(
            text, element, rank, constraint, plate, scope, state, node, extents
        )

    def _named_argument(
        self: _Elaborator,
        name: str,
        element: TypeApplication,
        rank: int,
        constraint: str,
        plate: PlateShape,
        scope: _Scope,
        state: _ProgramState,
        node: object,
        extents: tuple[IndexTerm, ...] | None = None,
    ) -> Value:
        """Lower a bare name in argument position.

        A bound name is read; a morphism with a distribution initializer
        is that distribution when a sampleable is expected; any other
        name is a data input. Filling a parameter of a plated draw whose
        plate names no event axes, it holds one value per row: its type is
        the plate's first batch axis, then the parameter's own axes, and a
        datum without the plate axis is a value every row shares. Filling
        a tensor parameter of a draw with no batch axes, it is one tensor
        over the parameter's own axes. A parameter's own axes are the
        ``extents`` the draw fixes, when given, and otherwise one open
        extent each. Filling any other parameter of a draw whose plate
        names event axes (`[over=...]`), it is one value of the
        parameter's element type, which the plate broadcasts; filling a
        scalar parameter of a draw with no plate, one value of its
        element type.

        Parameters
        ----------
        name : str
            The name.
        element : TypeApplication
            The parameter's element type.
        rank : int
            The parameter's rank.
        constraint : str
            The parameter's constraint.
        plate : PlateShape
            The distribution's plate.
        scope : _Scope
            The scope.
        state : _ProgramState
            The program's accumulating state.
        node : object
            The source node.
        extents : tuple[IndexTerm, ...] | None
            The extent of each of the parameter's own axes, as the draw
            fixes them; ``None`` when the draw fixes none.

        Returns
        -------
        Value
            The lowered value.
        """
        local = scope.lookup(name)
        if local is not None:
            return Var(local=local)
        if scope.reads(name) is not None:
            # a path of fields of a record local, read as a define reads it
            member = self._member_value(name, scope.context())
            assert member is not None
            return member[0]
        if any(
            isinstance(binder, QiecIndexBinder) and binder.name == name
            for binder in state.declaration.binders
        ):
            self._fail(
                node,
                f"static index {name!r} is an extent, not a runtime distribution value; "
                f"declare ({name} : Nat) as a runtime program parameter to use a count",
                code="qiec-program",
            )
        morphism = self._program_morphisms.get(name)
        if constraint == "sampleable":
            if morphism is None and name in self._program_lets:
                try:
                    resolved = resolve_step_dist(
                        name,
                        None,
                        morphisms=self._program_morphisms,
                        lets=self._program_lets,
                        family_registry=frozenset(self.distribution_families),
                        target="qvr-qiec",
                        native_kernel=True,
                    )
                except StepResolutionError as error:
                    self._fail(
                        node,
                        error.detail,
                        code=GAP_CODE if _is_gap(error.kinds) else "qiec-program",
                    )
                morphism = self._program_morphisms.get(resolved.original_morphism_name)
            if morphism is not None:
                return self._morphism_distribution(morphism, name, scope, state, node)
        if rank > 0 and not plate.batch and (plate.empty or extents is not None):
            # A draw with no batch axes reads the input as one tensor over
            # the parameter's own axes. An axis the draw does not fix is a
            # static index parameter of the program: the input is typed
            # over a fresh index variable the program's telescope binds,
            # and a run reads its value off the data it is given.
            own = (
                extents
                if extents is not None
                else self._open_extents(name, rank, state)
            )
            return Var(
                local=self._declare_parameter(
                    name,
                    tensor_type(element, own),
                    "data",
                    scope,
                    state,
                    node,
                )
            )
        if plate.batch and not plate.event:
            # A parameter of a plated draw takes one value per row, as a
            # name a let feeds to the draw does: the host datum ranges over
            # the plate's first batch axis, then over the parameter's own
            # axes. A datum without the plate axis is one value every row
            # shares.
            axis = plate.batch[0]
            own = (
                extents
                if extents is not None
                else self._open_extents(name, rank, state)
            )
            dimensions_per_row: list[IndexTerm] = [axis.size, *own]
            axes_per_row: list[str] = [
                axis.name,
                *self._axes_of_type(tensor_type(element, own))[:rank],
            ]
            local = self._declare_parameter(
                name,
                tensor_type(element, tuple(dimensions_per_row)),
                "data",
                scope,
                state,
                node,
                axes=tuple(axes_per_row),
                objects=(*plate_objects(self, (axis,)), *(None for _ in own)),
            )
            state.per_row.add(name)
            state.batch_shapes[name] = (axis.size,)
            return Var(local=local)
        if rank > 0 and extents is not None:
            # A tensor parameter whose axes the draw's event fixes, such
            # as a Cholesky factor beside an ``[over=...]`` plate, is one
            # tensor every row shares.
            return Var(
                local=self._declare_parameter(
                    name,
                    tensor_type(element, extents),
                    "data",
                    scope,
                    state,
                    node,
                )
            )
        return Var(
            local=self._declare_parameter(name, element, "data", scope, state, node)
        )

    def _open_extents(
        self: _Elaborator,
        name: str,
        rank: int,
        state: _ProgramState,
        *,
        fixed: Mapping[int, IndexTerm] | None = None,
    ) -> tuple[IndexTerm, ...]:
        """Fresh open extents for each axis of a free name's value.

        Parameters
        ----------
        name : str
            The free name.
        rank : int
            How many axes its value has.
        state : _ProgramState
            The program's accumulating state, whose telescope binds each
            extent.
        fixed : Mapping[int, IndexTerm] or None
            Axes given by the types of their readers.

        Returns
        -------
        tuple[IndexTerm, ...]
            One index variable per axis, named after the name and the
            axis's position, or the term a later use fixed it to.
        """
        return tuple(
            fixed[position]
            if fixed is not None and position in fixed
            else self._open_extent(
                f"{name}_extent" if rank == 1 else f"{name}_extent{position}", state
            )
            for position in range(rank)
        )

    def _open_extent(self: _Elaborator, name: str, state: _ProgramState) -> IndexTerm:
        """The open extent of a given name, bound by the program's telescope.

        Parameters
        ----------
        name : str
            The extent's name.
        state : _ProgramState
            The program's accumulating state.

        Returns
        -------
        IndexTerm
            The extent's index variable, or the term a use has fixed it
            to.
        """
        if name in state.extent_solution:
            return state.extent_solution[name]
        if name not in state.extents:
            state.extents[name] = IndexBinder(name=name, sort=NAT)
            state.open_extents.add(name)
        return IndexVariable(name=name, sort=NAT)

    @staticmethod
    def _resolved_extent(term: IndexTerm, state: _ProgramState) -> IndexTerm:
        """An extent with every open extent a use has fixed replaced.

        Parameters
        ----------
        term : IndexTerm
            The extent.
        state : _ProgramState
            The program's accumulating state.

        Returns
        -------
        IndexTerm
            The term the extent equals.
        """
        if isinstance(term, IndexVariable) and term.identity is None:
            return state.extent_solution.get(term.name, term)
        if isinstance(term, IndexSum | IndexProduct) and state.extent_solution:
            return substitute_index(
                term,
                StaticSubstitution(
                    types=(), indices=tuple(state.extent_solution.items()), effects=()
                ),
            )
        return term

    def _unify_extents(
        self: _Elaborator,
        pairs: Sequence[tuple[IndexTerm, IndexTerm]],
        scope: _Scope,
        state: _ProgramState,
    ) -> bool:
        """Fix open extents so that each pair of extents is one extent.

        An open extent a free name's typing introduced equals whatever it
        meets: a declared object's size, a literal, or another extent.
        Exact ground equations are solved jointly by the shared Nat solver;
        symbolic aliases use capture-safe cancellation. Only open extents can
        be fixed. Each substitution retypes names already bound in the scope.

        Parameters
        ----------
        pairs : Sequence[tuple[IndexTerm, IndexTerm]]
            The extents that must be equal.
        scope : _Scope
            The scope in force, whose bindings and enclosing ones take
            the fixed types.
        state : _ProgramState
            The program's accumulating state.

        Returns
        -------
        bool
            Whether every pair unifies. Fixes found before a pair that
            does not unify are kept.
        """
        resolved = [
            (self._resolved_extent(left, state), self._resolved_extent(right, state))
            for left, right in pairs
        ]
        ground = []
        axes: dict[str, AxisExtent] = {}
        for left, right in resolved:
            if isinstance(left, IndexLiteral):
                left, right = right, left
            if (
                isinstance(right, IndexLiteral)
                and right.sort == NAT
                and _index_variables_in((left,)) <= state.open_extents
            ):
                ground.append((left, int(right.value)))
                # An open extent that meets an axis over a type is that
                # axis: the joint solve fixes its size with the rest, and
                # the type stays.
                if isinstance(left, IndexVariable) and isinstance(right, AxisExtent):
                    axes[left.name] = right
        try:
            inferred = infer_index_extents(ground)
        except ValueError, TypeError:
            return False
        changed = bool(inferred)
        if inferred:
            fixed = StaticSubstitution(
                types=(),
                indices=tuple(
                    (name, axes.get(name, IndexLiteral(value=value, sort=NAT)))
                    for name, value in inferred.items()
                ),
                effects=(),
            )
            state.extent_solution.update(
                {
                    name: substitute_index(value, fixed)
                    for name, value in state.extent_solution.items()
                }
            )
            state.extent_solution.update(dict(fixed.indices))
        # Ground evidence can determine several open variables jointly. The
        # existing symbolic cancellation then handles aliases and caller axes;
        # revisit earlier equations after later aliases become known.
        while True:
            progressed = False
            unresolved = False
            for left, right in resolved:
                left = self._resolved_extent(left, state)
                right = self._resolved_extent(right, state)
                if left == right:
                    continue
                solved = None
                for name in sorted(
                    _index_variables_in((left, right)) & state.open_extents
                ):
                    variable = IndexVariable(name=name, sort=NAT)
                    term = solve_extent(left, right, variable)
                    if term is not None:
                        solved = variable, term
                        break
                if solved is None:
                    unresolved = True
                    continue
                variable, term = solved
                fixed = StaticSubstitution(
                    types=(), indices=((variable.name, term),), effects=()
                )
                state.extent_solution.update(
                    {
                        name: substitute_index(value, fixed)
                        for name, value in state.extent_solution.items()
                    }
                )
                state.extent_solution[variable.name] = term
                progressed = changed = True
            if not progressed:
                break
        if changed:
            self._apply_extent_solution(scope, state)
        return not unresolved

    def _unify_types(
        self: _Elaborator,
        left: TypeExpr,
        right: TypeExpr,
        scope: _Scope,
        state: _ProgramState,
    ) -> bool:
        """Fix open extents so that two tensor or law types are one type.

        Parameters
        ----------
        left : TypeExpr
            One type.
        right : TypeExpr
            The other.
        scope : _Scope
            The scope in force.
        state : _ProgramState
            The program's accumulating state.

        Returns
        -------
        bool
            Whether the types are equal once their open extents are
            fixed: tensors of one element and rank whose extents unify, or
            laws of two such types.
        """
        left_shape = tensor_shape(left) or (left, ())
        right_shape = tensor_shape(right) or (right, ())
        if len(left_shape[1]) != len(right_shape[1]):
            return False
        pairs = list(zip(left_shape[1], right_shape[1], strict=True))
        drawn = sampled_element(left_shape[0]), sampled_element(right_shape[0])
        if drawn[0] is not None and drawn[1] is not None:
            return self._unify_types(
                drawn[0], drawn[1], scope, state
            ) and self._unify_extents(pairs, scope, state)
        if left_shape[0] != right_shape[0]:
            left_size, right_size = (
                fin_extent(left_shape[0]),
                fin_extent(right_shape[0]),
            )
            if left_size is None or right_size is None:
                return False
            pairs.append((left_size, right_size))
        return self._unify_extents(pairs, scope, state)

    def _extent_substitution(
        self: _Elaborator, state: _ProgramState
    ) -> StaticSubstitution:
        """The substitution fixing every open extent a use has fixed.

        Parameters
        ----------
        state : _ProgramState
            The program's accumulating state.

        Returns
        -------
        StaticSubstitution
            Each fixed extent to its term.
        """
        return StaticSubstitution(
            types=(), indices=tuple(state.extent_solution.items()), effects=()
        )

    def _apply_extent_solution(
        self: _Elaborator, scope: _Scope, state: _ProgramState
    ) -> None:
        """Retype every name and object bound so far at the fixed extents.

        Parameters
        ----------
        scope : _Scope
            The scope in force; it and every enclosing scope are retyped.
        state : _ProgramState
            The program's accumulating state.
        """
        substitution = self._extent_substitution(state)
        current: _Scope | None = scope
        while current is not None:
            for name, local in list(current.locals.items()):
                fixed = substitute_type(local.type, substitution)
                if fixed != local.type:
                    current.locals[name] = Local(name=local.name, type=fixed)
            current = current.outer
        # An object the telescope binds has a size of the program that runs
        # this one when the values it is run at fix it.
        for name in state.template_objects:
            info = self._program_objects[name]
            if not isinstance(info.extent, int | None):
                self._program_objects[name] = info.with_(
                    extent=_object_size(substitute_index(info.extent, substitution))
                )

    def _size_read_axes(
        self: _Elaborator,
        base: str,
        indices: tuple[GatherIndex, ...],
        scope: _Scope,
        state: _ProgramState,
    ) -> None:
        """Fix the open axes of a tensor that elements of finite types read.

        An index selects an axis of its type, as the selection itself does
        (`_position_by_type`): an element of ``Fin n`` the first free
        positional axis of ``n`` entries, an element of any other finite
        type the first free axis over that type. An element of ``Fin n``
        that finds no such axis fixes the first free open one to ``n``. A
        position ``int(x)`` reads the first free positional axis, which it
        fixes, when it is open, to the size of the type of ``x``.

        The axes are fixed only as far as the selections are known here: an
        index that is not a name in scope ends the reading.

        Parameters
        ----------
        base : str
            The name read.
        indices : tuple[GatherIndex, ...]
            Each index, outermost first.
        scope : _Scope
            The scope, whose bindings take the fixed extents.
        state : _ProgramState
            The program's accumulating state.
        """
        local = scope.lookup(base)
        shape = tensor_shape(local.type) if local is not None else None
        if shape is None:
            return
        named = (AxisExtent, AbstractAxisExtent)
        free = list(range(len(shape[1])))
        for index in indices:
            reader = scope.lookup(index.name) if index.name is not None else None
            if reader is None or index.name is None:
                return
            axes = {
                place: self._resolved_extent(shape[1][place], state) for place in free
            }
            positional = [
                place for place, axis in axes.items() if not isinstance(axis, named)
            ]
            read = _element_type(reader.type)
            size = self._element_count(read)
            extent = fin_extent(read)
            if index.position or read == INT:
                chosen = positional[0] if positional else None
            elif extent is not None:
                chosen = next(
                    (
                        place
                        for place in positional
                        if axes[place] == self._resolved_extent(extent, state)
                    ),
                    next(
                        (
                            place
                            for place in positional
                            if self._is_open_extent(axes[place], state)
                        ),
                        None,
                    ),
                )
            else:
                chosen = next(
                    (
                        place
                        for place, axis in axes.items()
                        if isinstance(axis, named) and axis.axis == read
                    ),
                    None,
                )
            if chosen is None:
                return
            free.remove(chosen)
            if size is None or isinstance(axes[chosen], named):
                continue
            self._index_reads.setdefault(state.declaration.name, {})[(base, chosen)] = (
                index.name,
                read,
            )
            if self._is_open_extent(axes[chosen], state):
                self._unify_extents([(axes[chosen], size)], scope, state)

    @staticmethod
    def _is_open_extent(term: IndexTerm, state: _ProgramState) -> bool:
        """Whether an extent is open, to be fixed by a use.

        Parameters
        ----------
        term : IndexTerm
            The extent, with fixed open extents already replaced.
        state : _ProgramState
            The program's accumulating state, which names its open
            extents.

        Returns
        -------
        bool
            Whether the extent is an open extent of the program.
        """
        return (
            isinstance(term, IndexVariable)
            and term.identity is None
            and term.name in state.open_extents
        )

    def _indexed_argument(
        self: _Elaborator,
        base: str,
        indices: Sequence[str],
        element: TypeApplication,
        scope: _Scope,
        state: _ProgramState,
        node: object,
    ) -> Value:
        """Lower ``base[i][j]`` as the let expression ``base[i][j]`` is lowered.

        An undeclared input has one axis per index. A finite element
        determines its axis size. A position leaves that extent to the
        input's other uses or its data. The selection itself reads
        the same axis in a draw argument as in a ``let``.

        Parameters
        ----------
        base : str
            The indexed name.
        indices : Sequence[str]
            The index names, outermost first.
        element : TypeApplication
            The parameter's element type, which types an unbound base.
        scope : _Scope
            The scope.
        state : _ProgramState
            The program's accumulating state.
        node : object
            The source node.

        Returns
        -------
        Value
            The selection.

        Raises
        ------
        QiecDiagnosticError
            If an index is unbound, the base is not a tensor, or the
            selection is one a ``let`` refuses.
        """
        line = int(getattr(node, "line", 0))
        col = int(getattr(node, "col", 0))
        written: list[LetExprNode] = []
        for index in indices:
            if scope.lookup(index) is not None:
                written.append(LetExprVar(name=index, line=line, col=col))
            elif _is_number_text(index):
                written.append(
                    LetExprLiteral(
                        value=int(float(index)), integral=True, line=line, col=col
                    )
                )
            else:
                self._fail(
                    node,
                    f"index {index!r} of {base!r} is not bound by a step",
                    code="qiec-program",
                )
        gathered = tuple(gather_index(index) for index in written)
        source = scope.lookup(base)
        pinned = self._pinned_types.get(base) if source is None else None
        if pinned is not None:
            source = self._declare_parameter(base, pinned, "data", scope, state, node)
        if source is None:
            # An undeclared table takes each of its axes from the
            # corresponding reader. Only a position leaves an axis open.
            known_axes: dict[int, IndexTerm] = {}
            for i, index in enumerate(gathered):
                if index.name is None or index.position:
                    continue
                reader = scope.lookup(index.name)
                if reader is None:
                    continue
                read = _element_type(reader.type)
                if self._element_count(read) is not None:
                    known_axes[i] = axis_dimension(
                        cast(AxisType, read), self._declaration_tables()
                    )
            source = self._declare_parameter(
                base,
                tensor_type(
                    element,
                    self._open_extents(base, len(indices), state, fixed=known_axes),
                ),
                "data",
                scope,
                state,
                node,
            )
        self._size_read_axes(base, gathered, scope, state)
        source = scope.lookup(base)
        assert source is not None
        if tensor_shape(source.type) is None:
            self._fail(
                node,
                f"{base!r} is indexed but is not a Tensor",
                code="qiec-program",
            )
        selection = LetExprIndex(
            array=LetExprVar(name=base, line=line, col=col),
            indices=tuple(written),
            line=line,
            col=col,
        )
        statics = (*state.static_binders, *state.extents.values())
        return self._lower_value(
            selection,
            statics,
            scope.context(),
            None,
            ("programs", state.declaration.name, "arguments", line, col),
        )

    def _list_argument(
        self: _Elaborator,
        argument: DrawArgList,
        element: TypeApplication,
        scope: _Scope,
        state: _ProgramState,
        node: object,
    ) -> Value:
        """Lower a list argument to a tensor literal.

        Parameters
        ----------
        argument : DrawArgList
            The list.
        element : TypeApplication
            The entry type.
        scope : _Scope
            The scope.
        state : _ProgramState
            The program's accumulating state.
        node : object
            The source node.

        Returns
        -------
        Value
            The tensor.

        Raises
        ------
        QiecDiagnosticError
            If the list is empty or its entries differ in type.
        """
        if not argument.items:
            self._fail(
                node,
                "an empty list fills no distribution parameter",
                code="qiec-program",
            )
        items = [
            self._list_argument(item, element, scope, state, node)
            if isinstance(item, DrawArgList)
            else self._draw_argument(
                item, _ScalarParameter(element), PlateShape(), scope, state, node
            )
            for item in argument.items
        ]
        context = scope.context()
        types = [self._value_type(item, context, node) for item in items]
        if any(item != types[0] for item in types):
            self._fail(node, "list entries have differing types", code="qiec-program")
        inner = tensor_shape(types[0])
        if inner is None:
            result = tensor_type(types[0], (_extent(len(items)),))
        else:
            result = tensor_type(inner[0], (_extent(len(items)), *inner[1]))
        return TensorValue(items=tuple(items), result_type=result)

    def _at_positions(
        self: _Elaborator,
        value: Value,
        rank: int,
        positions: tuple[tuple[PlateAxis, Local], ...],
        reserve: int | None,
        context: CheckContext,
        node: object,
        label: str,
        leading: int = 0,
    ) -> Value:
        """Gather a parameter's leading plate axes at the enclosing positions.

        Parameters
        ----------
        value : Value
            The lowered parameter.
        rank : int
            The parameter's own rank.
        positions : tuple[tuple[PlateAxis, Local], ...]
            The enclosing plate coordinates, outermost first.
        reserve : int or None
            Trailing intrinsic batch axes an enclosing Independent
            reserves, which stay on the value.
        context : CheckContext
            The parameters and the plate coordinates in scope.
        node : object
            The source node.
        label : str
            The parameter, as diagnostics name it.
        leading : int
            How many leading axes are the plate's by their objects.

        Returns
        -------
        Value
            The value with each leading axis the plate gives gathered at
            its position.

        Raises
        ------
        QiecDiagnosticError
            If the leading axes do not follow the declared plate.
        """
        shape = tensor_shape(self._value_type(value, context, node))
        if shape is None or not positions:
            return value
        state = self._program_state
        outer = tuple(axis for axis, _ in positions)
        objects = read_objects(
            self, value, {} if state is None else state.axis_objects, node
        )
        consumed = len(shape[1]) - rank
        if reserve is not None:
            consumed, _ = reserved_parameter_axes(
                tuple(shape[1]), rank, len(positions), reserve
            )
            consumed = max(consumed, leading)
        if consumed <= 0:
            return value
        axes = tuple(axis.size for axis in outer)
        if consumed > len(axes) or any(
            size not in axes for size in shape[1][:consumed]
        ):
            self._fail(
                node,
                phrase(
                    f"{label} has axes of ",
                    *self._extents(shape[1][:consumed]),
                    " entries, and the law it is inside is read at each element of "
                    "a plate of ",
                    *self._extents(axes),
                    "; to draw the law over axes of its own, write it as the base "
                    "of `Independent`",
                ),
                code="qiec-distribution",
            )
        places = match_positions(
            self, label, objects[:consumed], shape[1][:consumed], outer, node
        )
        for place in places:
            value = self._read_first(value, positions[place][1], context, node)
        return value

    def _read_first(
        self: _Elaborator,
        value: Value,
        position: Local,
        context: CheckContext,
        node: object,
    ) -> Value:
        """A tensor read at one position of its first axis.

        Parameters
        ----------
        value : Value
            The tensor.
        position : Local
            The position.
        context : CheckContext
            The values in scope.
        node : object
            The source node.

        Returns
        -------
        Value
            The entry, a tensor over the axes left.
        """
        shape = tensor_shape(self._value_type(value, context, node))
        assert shape is not None
        return Gather(
            value=value,
            index=Var(local=position),
            result_type=tensor_type(shape[0], shape[1][1:])
            if len(shape[1]) > 1
            else shape[0],
        )

    def _pushed_law(
        self: _Elaborator,
        record: DistributionFamily,
        arguments: Sequence[tuple[str, Value]],
        scope: _Scope,
        node: object,
    ) -> TypeExpr:
        """The type of one value of the law a family pushes through bijections.

        Parameters
        ----------
        record : DistributionFamily
            The family.
        arguments : Sequence[tuple[str, Value]]
            The arguments lowered so far, by parameter name.
        scope : _Scope
            The scope.
        node : object
            The source node.

        Returns
        -------
        TypeExpr
            The sample type of the family's first law argument.

        Raises
        ------
        QiecDiagnosticError
            If no law argument precedes the bijections.
        """
        for name, value in arguments:
            if record.parameter(name).constraint != "sampleable":
                continue
            law = sampled_element(self._value_type(value, scope.context(), node))
            if law is not None:
                return law
        self._fail(
            node,
            f"family {record.name!r} pushes no law through its bijections; "
            "give the law before the transforms",
            code="qiec-program",
        )

    def _bijection(
        self: _Elaborator,
        argument: DrawArg | str | float | _Spread,
        law: TypeExpr,
        plate: PlateShape,
        scope: _Scope,
        state: _ProgramState,
        step: object,
        positions: tuple[tuple[PlateAxis, Local], ...] = (),
        reserved_batch_ndims: int | None = None,
    ) -> Value:
        """Lower the bijections a pushforward applies to the values of a law.

        Parameters
        ----------
        argument : DrawArg | str | float | _Spread
            The ``transforms`` argument: a bijector's name, its
            application to parameters, or a list of them applied in order.
        law : TypeExpr
            The type of one value of the law pushed.
        plate : PlateShape
            The distribution's plate, which a parameter's leading axes
            may follow.
        scope : _Scope
            The scope.
        state : _ProgramState
            The program's accumulating state.
        step : object
            The source node: the step, or the nested construction.
        positions : tuple[tuple[PlateAxis, Local], ...]
            The enclosing plate coordinates, at which a parameter's
            leading plate axes are gathered.
        reserved_batch_ndims : int or None
            Trailing intrinsic batch axes an enclosing Independent
            reserves.

        Returns
        -------
        Value
            The bijection, or a tuple of them.

        Raises
        ------
        QiecDiagnosticError
            If the argument is not a bijection, names an unknown
            bijector, misapplies one, or a bijection does not take the
            shape the law or the one before it gives.
        """

        def links(item: DrawArg | str | float | _Spread) -> list[BijectorLink]:
            if isinstance(item, DrawArgNamed):
                return links(item.value)
            if isinstance(item, DrawArgList):
                return [link for entry in item.items for link in links(entry)]
            if isinstance(item, DrawArgName):
                return [BijectorLink(name=item.text)]
            if isinstance(item, str) and not _is_number_text(item):
                return [BijectorLink(name=item)]
            if isinstance(item, DrawArgDist):
                return [
                    BijectorLink(
                        name=item.family,
                        arguments=tuple(
                            (entry.parameter, entry.value)
                            if isinstance(entry, DrawArgNamed)
                            else (None, entry)
                            for entry in item.args
                        ),
                    )
                ]
            self._fail(
                step,
                "a pushforward's transforms are a bijector, its application to "
                "parameters, or a list of them",
                code="qiec-program",
            )

        split = tensor_shape(law)
        element, domain = (
            (split[0], tuple(split[1])) if split is not None else (law, ())
        )
        lowering = ChainLowering(
            lower=lambda raw, parameter: self._at_positions(
                self._draw_argument(
                    cast(DrawArg | str | float, raw),
                    parameter,
                    plate,
                    scope,
                    state,
                    step,
                ),
                parameter.rank,
                positions,
                reserved_batch_ndims,
                scope.context(),
                step,
                f"parameter {parameter.name!r} of a bijector",
            ),
            value_type=lambda value: self._value_type(value, scope.context(), step),
            bijectors=self.registry.bijectors,
        )
        try:
            return lower_bijection_chain(links(argument), element, domain, lowering)
        except BijectionError as error:
            self._fail(step, str(error), code="qiec-program")

    def _distribution_list(
        self: _Elaborator,
        argument: DrawArgList,
        scope: _Scope,
        state: _ProgramState,
        node: object,
        positions: tuple[tuple[PlateAxis, Local], ...] = (),
        reserved_batch_ndims: int | None = None,
    ) -> Value:
        """Lower a list of distributions to a tensor of sampleables.

        Parameters
        ----------
        argument : DrawArgList
            The list, whose entries are family applications.
        scope : _Scope
            The scope.
        state : _ProgramState
            The program's accumulating state.
        node : object
            The source node.
        positions : tuple[tuple[PlateAxis, Local], ...]
            Declared enclosing batch coordinates used by component parameters.
        reserved_batch_ndims : int or None
            Trailing intrinsic batch axes reserved by an enclosing Independent.

        Returns
        -------
        Value
            A tensor of sampleables of one element type, with one axis.

        Raises
        ------
        QiecDiagnosticError
            If the list is empty, an entry is not a distribution, or the
            entries sample different types.
        """
        if not argument.items:
            self._fail(
                node, "a mixture needs at least one component", code="qiec-program"
            )
        items: list[Value] = []
        for item in argument.items:
            if isinstance(item, DrawArgDist):
                lowered = self._nested_distribution(
                    item,
                    scope,
                    state,
                    node,
                    positions=positions,
                    reserved_batch_ndims=reserved_batch_ndims,
                )
            elif isinstance(item, DrawArgName):
                lowered = self._draw_argument(
                    item,
                    self.distribution_families["Mixture"].parameter("component"),
                    PlateShape(batch=tuple(axis for axis, _ in positions)),
                    scope,
                    state,
                    node,
                )
            else:
                self._fail(
                    node,
                    "every component of a mixture must be a distribution",
                    code="qiec-program",
                )
            items.append(lowered)
        types = [self._value_type(item, scope.context(), node) for item in items]
        for other in types[1:]:
            # The components are laws of one type, which fixes an extent one
            # of them leaves open.
            self._unify_types(types[0], other, scope, state)
        solved, _ = self._at_solved_extents(
            [("component", item) for item in items], PlateShape(), state
        )
        items = [item for _, item in solved]
        context = scope.context()
        types = [self._value_type(item, context, node) for item in items]
        if any(item != types[0] for item in types):
            # An atom written as a real literal beside an integer-valued
            # component is an atom of the integers: a count model with a
            # spike at zero writes ``PointMass(0.0)``.
            elements = {sampled_element(item) for item in types}
            if elements == {INT, REAL}:
                items = [
                    self._nested_distribution(
                        item,
                        scope,
                        state,
                        node,
                        element=INT,
                        positions=positions,
                        reserved_batch_ndims=reserved_batch_ndims,
                    )
                    if isinstance(item, DrawArgDist)
                    and item.family == "PointMass"
                    and sampled_element(self._value_type(lowered, context, node))
                    == REAL
                    else lowered
                    for item, lowered in zip(argument.items, items, strict=True)
                ]
                types = [self._value_type(item, context, node) for item in items]
        if any(item != types[0] for item in types):
            self._fail(
                node, "mixture components sample differing types", code="qiec-program"
            )
        return TensorValue(
            items=tuple(items),
            result_type=tensor_type(types[0], (_extent(len(items)),)),
        )

    def _nested_distribution(
        self: _Elaborator,
        argument: DrawArgDist,
        scope: _Scope,
        state: _ProgramState,
        node: object,
        element: TypeApplication | None = None,
        positions: tuple[tuple[PlateAxis, Local], ...] = (),
        reserved_batch_ndims: int | None = None,
        runs: RunAxes | None = None,
    ) -> DistributionValue:
        """Lower a nested family application in argument position.

        Parameters
        ----------
        argument : DrawArgDist
            The application.
        scope : _Scope
            The scope.
        state : _ProgramState
            The program's accumulating state.
        node : object
            The source node.
        element : TypeApplication | None
            The element type an atom's value is read at, for a
            ``PointMass`` whose siblings fix it; ``None`` reads the
            family's own.
        positions : tuple[tuple[PlateAxis, Local], ...]
            Declared enclosing batch coordinates. Only parameter dimensions
            preceding each family's intrinsic rank are gathered at them.
        reserved_batch_ndims : int or None
            Minimum number of trailing base batch dimensions reserved by an
            enclosing Independent. None preserves ordinary scalar-call rules.
        runs : RunAxes or None
            Which of the coordinates are runs of the program the step is in,
            and the runs each argument varies with.

        Returns
        -------
        DistributionValue
            The unplated construction.

        Raises
        ------
        QiecDiagnosticError
            If the family is unknown.
        """
        record = self.distribution_families.get(
            OPERATOR_ALIASES.get(argument.family, argument.family)
        )
        if record is None:
            self._fail(
                node,
                f"family:{argument.family}: not in the semantic family registry",
                code="qiec-program",
            )
        try:
            bound = bind_family_arguments(
                argument.family,
                argument.args,
                record.parameter_names,
                allow_defaults=False,
            )
        except TypeError as error:
            self._fail(node, str(error), code="qiec-program")
        reserve = reserved_batch_ndims
        if record.name == "Independent":
            from quivers._independent import independent_ndims

            raw_count = dict(bound).get("reinterpreted_batch_ndims")
            if not isinstance(raw_count, DrawArgScalar):
                self._fail(
                    node,
                    "Independent requires a static integer reinterpreted_batch_ndims",
                    code="qiec-distribution",
                )
            try:
                count = independent_ndims(raw_count.value)
            except (TypeError, ValueError) as error:
                self._fail(node, str(error), code="qiec-distribution")
            reserve = count + (reserved_batch_ndims or 0)
        arguments: list[tuple[str, Value]] = []
        numeric: dict[int, FamilyParameter] = {}
        spread: list[tuple[int, FamilyParameter, int | float]] = []
        for parameter_name, parameter_argument in bound:
            # A law that is the same at every run is read at the coordinates
            # the program itself gives the step.
            shared = runs is not None and runs.of(parameter_name) == ()
            read_at = positions[runs.count :] if runs and shared else positions
            try:
                parameter = _semantic_family_parameter(
                    record, parameter_name, argument.family
                )
            except KeyError:
                self._fail(
                    node,
                    f"family {record.name!r} has no parameter {parameter_name!r}",
                    code="qiec-program",
                )
            try:
                spreads = _spread_literal(record, parameter, parameter_argument)
            except ValueError as error:
                self._fail(node, str(error), code="qiec-program")
            if (
                isinstance(parameter_argument, DrawArgDist)
                and parameter.constraint == "sampleable"
            ):
                lowered = self._nested_distribution(
                    parameter_argument,
                    scope,
                    state,
                    node,
                    positions=read_at,
                    reserved_batch_ndims=reserve,
                )
            elif (
                isinstance(parameter_argument, DrawArgList)
                and parameter.constraint == "sampleable"
            ):
                lowered = self._distribution_list(
                    parameter_argument,
                    scope,
                    state,
                    node,
                    positions=read_at,
                    reserved_batch_ndims=reserve,
                )
            elif spreads:
                # The number fills every entry once the other arguments fix
                # the parameter's extents, as at a step.
                number = _scalar_literal(parameter_argument)
                assert number is not None
                spread.append((len(arguments) + len(spread), parameter, number))
                continue
            elif parameter.constraint == "bijection":
                lowered = self._bijection(
                    parameter_argument,
                    self._pushed_law(record, arguments, scope, node),
                    PlateShape(batch=tuple(axis for axis, _ in read_at)),
                    scope,
                    state,
                    node,
                    positions=read_at,
                    reserved_batch_ndims=reserve,
                )
            else:
                lowered = self._draw_argument(
                    parameter_argument,
                    _ScalarParameter(element)
                    if element is not None and record.name == "PointMass"
                    else parameter,
                    PlateShape(batch=tuple(axis for axis, _ in read_at)),
                    scope,
                    state,
                    node,
                )
                numeric[len(arguments)] = parameter
            arguments.append((parameter.name, lowered))
        gathered = self._read_at_plate(
            record,
            arguments,
            numeric,
            positions,
            reserve,
            scope,
            state,
            node,
            0 if runs is None else runs.count,
            _run_arguments(record, argument.family, runs),
        )
        if spread:
            arguments = self._nested_spread(
                record, arguments, spread, positions, reserve, scope, state, node
            )
        self._refuse_static_arguments(
            record, argument.family, argument.args, tuple(arguments), node
        )
        arguments, _ = self._unify_event_shape(
            record, arguments, PlateShape(), scope, state, node, ()
        )
        intrinsic_plate = PlateShape()
        if reserve is not None and not record.compositional:
            arguments, intrinsic_plate = align_base(
                self, record, arguments, gathered, scope, state.axis_objects, node
            )
        provisional = DistributionValue(
            family=record.id,
            name=record.name,
            arguments=tuple(arguments),
            result_type=sampleable_type(REAL),
            origin=_origin_at(
                self,
                (
                    "programs",
                    state.declaration.name,
                    "sites",
                    state.current_site_cell[0],
                    "nested",
                    argument.family,
                ),
                "distribution",
                node,
            ),
            plate=intrinsic_plate,
        )
        return DistributionValue(
            family=record.id,
            name=record.name,
            arguments=tuple(arguments),
            result_type=self._plated_type(provisional, scope, node),
            origin=provisional.origin,
            plate=intrinsic_plate,
        )

    def _read_at_plate(
        self: _Elaborator,
        record: DistributionFamily,
        arguments: list[tuple[str, Value]],
        numeric: Mapping[int, FamilyParameter],
        positions: tuple[tuple[PlateAxis, Local], ...],
        reserve: int | None,
        scope: _Scope,
        state: _ProgramState,
        node: object,
        runs: int = 0,
        varying: Mapping[str, tuple[int, ...]] = MappingProxyType({}),
    ) -> set[str]:
        """Read a nested law's numerical parameters at the enclosing plate.

        A leading axis over an object of the plate varies along the plate,
        unless the law would then have fewer axes of its own than are
        reinterpreted as its event: the axis is one of those.

        Parameters
        ----------
        record : DistributionFamily
            The nested family.
        arguments : list[tuple[str, Value]]
            The lowered arguments, whose numerical ones are replaced.
        numeric : Mapping[int, FamilyParameter]
            The numerical parameters, by their places among the arguments.
        positions : tuple[tuple[PlateAxis, Local], ...]
            The enclosing batch coordinates.
        reserve : int or None
            Trailing base batch dimensions an enclosing ``Independent``
            reserves; ``None`` outside one.
        scope : _Scope
            The scope.
        state : _ProgramState
            The program's accumulating state.
        node : object
            The nested application, for diagnostics.
        runs : int
            How many of the coordinates are runs of the program the step is
            in.
        varying : Mapping[str, tuple[int, ...]]
            The runs each parameter varies with, which are its first axes.
            The axes of one it leaves out are read among all the coordinates.

        Returns
        -------
        set[str]
            The parameters that vary along the plate, under an
            ``Independent``.

        Raises
        ------
        QiecDiagnosticError
            If a parameter's one axis over an object may be the step's or one
            the law has itself.
        """
        read_at = dict.fromkeys(numeric, positions)
        for place, parameter in numeric.items():
            name, value = arguments[place]
            along = varying.get(name)
            if along is None:
                continue
            read_at[place] = positions[runs:]
            for run in along:
                value = self._read_first(
                    value, positions[run][1], scope.context(), node
                )
            arguments[place] = (name, value)
        batches: dict[int, AxisObjects] = {}
        for place, parameter in numeric.items():
            held = read_objects(self, arguments[place][1], state.axis_objects, node)
            batches[place] = held[: max(len(held) - parameter.rank, 0)]
        leading = {
            place: _leading_axes_over(
                batch, plate_objects(self, tuple(axis for axis, _ in read_at[place]))
            )
            for place, batch in batches.items()
        }
        if reserve is not None and reserve > max(
            (len(batch) - leading[place] for place, batch in batches.items()),
            default=0,
        ):
            leading = dict.fromkeys(leading, 0)
        gathered: set[str] = set()
        at_plate: dict[str, str] = {}
        own: set[str | None] = set()
        for place, parameter in numeric.items():
            name, value = arguments[place]
            value = self._at_positions(
                value,
                parameter.rank,
                read_at[place],
                reserve,
                scope.context(),
                node,
                f"parameter {name!r} of {record.name!r}",
                leading[place],
            )
            arguments[place] = (name, value)
            if reserve is None:
                continue
            kept = read_objects(self, value, state.axis_objects, node)
            batch = batches[place]
            taken = batch[: max(len(batch) + parameter.rank - len(kept), 0)]
            own.update(batch[len(taken) :])
            if taken:
                gathered.add(name)
            if len(batch) <= reserve:
                at_plate.update((item, name) for item in taken if item is not None)
        for item, name in at_plate.items():
            if item in own:
                self._fail(
                    node,
                    f"the axis over {item!r} of parameter {name!r} of "
                    f"{record.name!r} may be the step's or one the law has itself; "
                    "give the parameter both axes",
                    code="qiec-axis",
                )
        return gathered

    def _nested_spread(
        self: _Elaborator,
        record: DistributionFamily,
        arguments: list[tuple[str, Value]],
        spread: list[tuple[int, FamilyParameter, int | float]],
        positions: tuple[tuple[PlateAxis, Local], ...],
        reserve: int | None,
        scope: _Scope,
        state: _ProgramState,
        node: object,
    ) -> list[tuple[str, Value]]:
        """Fill the parameters of a nested family written as one number.

        The family's shape signature relates its parameters' extents, so
        the other arguments fix the extents a number written for a tensor
        parameter fills, exactly as at a step (`_family_arguments`).

        Parameters
        ----------
        record : DistributionFamily
            The nested family.
        arguments : list[tuple[str, Value]]
            The lowered arguments other than the spread numbers, in order.
        spread : list[tuple[int, FamilyParameter, int | float]]
            Each spread number's position among all the arguments, its
            parameter and the number.
        positions : tuple[tuple[PlateAxis, Local], ...]
            The enclosing batch coordinates the other arguments are read at.
        reserve : int or None
            Trailing base batch dimensions an enclosing ``Independent``
            reserves.
        scope : _Scope
            The scope.
        state : _ProgramState
            The program's accumulating state.
        node : object
            The nested application, for diagnostics.

        Returns
        -------
        list[tuple[str, Value]]
            All the arguments, in order, each number spread over its
            parameter's extents.

        Raises
        ------
        QiecDiagnosticError
            If the arguments' extents disagree, or no other argument fixes
            an extent a number fills.
        """
        patterns, _ = self._family_shape_patterns(record, state)
        opened = _index_variables_in(
            tuple(term for shape in patterns.values() for term in shape)
        )
        actual = self._family_argument_shapes(record, arguments, scope, node)
        try:
            equations = family_shape_equations(patterns, (), actual)
        except ValueError as error:
            self._fail(node, f"family {record.name!r}: {error}", code="qiec-program")
        if not self._unify_extents(equations, scope, state):
            self._fail(
                node,
                f"family {record.name!r} has incompatible or underdetermined "
                "parameter/event extents",
                code="qiec-program",
            )
        result = list(arguments)
        for position, parameter, number in spread:
            extents = tuple(
                self._resolved_extent(term, state) for term in patterns[parameter.name]
            )
            if _index_variables_in(extents) & opened:
                self._fail(
                    node,
                    f"family {record.name!r} reads the number written for its "
                    f"{parameter.name!r} at every entry of a tensor whose "
                    "extents no other argument fixes; write the "
                    f"{parameter.name} as a tensor",
                    code="qiec-program",
                )
            literal = _literal(number, _element_of(parameter) == INT)
            value: Value = literal
            for depth in reversed(range(len(extents))):
                value = Comprehension(
                    binder=Local(
                        name=f"__spread_{record.name}_{parameter.name}_{depth}",
                        type=INT,
                    ),
                    extent=extents[depth],
                    body=value,
                    result_type=tensor_type(literal.type, extents[depth:]),
                )
            value = self._at_positions(
                value,
                parameter.rank,
                positions,
                reserve,
                scope.context(),
                node,
                f"parameter {parameter.name!r} of {record.name!r}",
            )
            result.insert(position, (parameter.name, value))
        return result

    def _morphism_distribution(
        self: _Elaborator,
        morphism: MorphismDecl,
        name: str,
        scope: _Scope,
        state: _ProgramState,
        node: object,
    ) -> DistributionValue:
        """The distribution a morphism's initializer names, as a value.

        Parameters
        ----------
        morphism : MorphismDecl
            The morphism.
        name : str
            Its name.
        scope : _Scope
            The scope.
        state : _ProgramState
            The program's accumulating state.
        node : object
            The source node.

        Returns
        -------
        DistributionValue
            The construction from the initializer's family and arguments.

        Raises
        ------
        QiecDiagnosticError
            If the morphism has no distribution initializer.
        """
        family = _bare_init_family(morphism)
        if family is not None and self._conditional_map(morphism, family):
            try:
                origin = resolve_step_dist(
                    name,
                    None,
                    morphisms=self._program_morphisms,
                    lets=self._program_lets,
                    family_registry=frozenset(self.distribution_families),
                    target="qvr-qiec",
                    native_kernel=True,
                )
            except StepResolutionError as error:
                self._fail(
                    node,
                    error.detail,
                    code=GAP_CODE if _is_gap(error.kinds) else "qiec-program",
                )
            # A sampleable value retains exactly the ordinary named kernel's
            # conditioning inputs and explicit parameter-map telescope.
            step = SampleStep(
                vars=("__sampleable_value",),
                morphism=origin.original_morphism_name,
                args=None,
                line=getattr(node, "line", 0),
                col=getattr(node, "col", 0),
            )
            return self._step_distribution(
                step, scope, state, f"__sampleable_{origin.original_morphism_name}"
            )
        try:
            resolved = resolve_step_dist(
                name,
                None,
                morphisms=self._program_morphisms,
                lets=self._program_lets,
                family_registry=frozenset(self.distribution_families),
                target="qvr-qiec",
            )
        except StepResolutionError as error:
            self._fail(
                node,
                error.detail,
                code=GAP_CODE if _is_gap(error.kinds) else "qiec-program",
            )
        record = self.distribution_families.get(resolved.family)
        if record is None:
            self._fail(
                node,
                f"family:{resolved.family}: not in the semantic family registry",
                code="qiec-program",
            )
        init = morphism.init_family
        if init is not None and init.args:
            try:
                bound = bind_family_arguments(
                    init.family, init.args, record.parameter_names, allow_defaults=False
                )
            except TypeError as error:
                self._fail(node, str(error), code="qiec-program")
            arguments = []
            for parameter_name, parameter_argument in bound:
                parameter = _semantic_family_parameter(
                    record, parameter_name, init.family
                )
                arguments.append(
                    (
                        parameter.name,
                        self._draw_argument(
                            parameter_argument,
                            parameter,
                            PlateShape(),
                            scope,
                            state,
                            node,
                        ),
                    )
                )
        else:
            arguments = [
                (
                    parameter.name,
                    self._draw_argument(
                        item, parameter, PlateShape(), scope, state, node
                    ),
                )
                for parameter, item in zip(
                    record.parameters, resolved.args or (), strict=False
                )
            ]
        self._refuse_static_arguments(
            record,
            record.name if init is None else init.family,
            () if init is None else init.args,
            tuple(arguments),
            node,
        )
        provisional = DistributionValue(
            family=record.id,
            name=record.name,
            arguments=tuple(arguments),
            result_type=sampleable_type(REAL),
            origin=_origin_at(
                self,
                ("programs", state.declaration.name, "morphisms", name),
                "distribution",
                node,
            ),
        )
        return DistributionValue(
            family=record.id,
            name=record.name,
            arguments=tuple(arguments),
            result_type=self._plated_type(provisional, scope, node),
            origin=provisional.origin,
        )

    def _grouped(
        self: _Elaborator,
        value: Value,
        via: tuple[str, ...],
        group: PlateAxis,
        plate: PlateShape,
        scope: _Scope,
        state: _ProgramState,
        node: object,
    ) -> Value:
        """Re-index a grouped argument to the observation rows.

        Parameters
        ----------
        value : Value
            The argument.
        via : tuple[str, ...]
            The index map's names, one per factor of the group.
        group : PlateAxis
            The grouping axis.
        plate : PlateShape
            The observation's plate, whose one batch axis is the rows.
        scope : _Scope
            The scope.
        state : _ProgramState
            The program's accumulating state.
        node : object
            The source node.

        Returns
        -------
        Value
            The argument gathered by the index map when its leading
            dimension is the group axis, else unchanged.

        Raises
        ------
        QiecDiagnosticError
            If the observation is not plated over one row axis.
        """
        shape = tensor_shape(self._value_type(value, scope.context(), node))
        if shape is None or not shape[1] or shape[1][0] != group.size:
            return value
        if len(plate.batch) != 1:
            self._fail(
                node,
                f"index map {'*'.join(via)!r} needs an observation plated over "
                "one row axis",
                code="qiec-program",
            )
        rows = plate.batch[0].size
        grouped = _weight_scope(scope)
        assert grouped is not None
        index_map = self._index_map(
            via, rows, plate.batch[0].name, grouped, scope, state, node
        )
        return Gather(
            value=value,
            index=index_map,
            result_type=tensor_type(shape[0], (rows, *shape[1][1:])),
        )

    def _refined(
        self: _Elaborator,
        value: Value,
        refinement: tuple[PlateAxis, Value],
        rank: int,
        plate: PlateShape,
        scope: _Scope,
        node: object,
    ) -> Value:
        """Re-index an argument shaped by the outer group to a refining group.

        Parameters
        ----------
        value : Value
            The argument.
        refinement : tuple[PlateAxis, Value]
            The outer group and the index projecting the refining group's
            positions onto it.
        rank : int
            The rank of one value of the parameter, whose own axes are not
            the group's.
        plate : PlateShape
            The latent's plate, whose batch axis is the refining group.
        scope : _Scope
            The scope.
        node : object
            The source node.

        Returns
        -------
        Value
            The argument gathered by the projection when its leading
            dimension is the outer group, else unchanged.
        """
        outer, projection = refinement
        shape = tensor_shape(self._value_type(value, scope.context(), node))
        if shape is None or len(shape[1]) <= rank or shape[1][0] != outer.size:
            return value
        assert len(plate.batch) == 1
        rows = plate.batch[0].size
        return Gather(
            value=value,
            index=projection,
            result_type=tensor_type(shape[0], (rows, *shape[1][1:])),
        )

    def _index_map(
        self: _Elaborator,
        via: tuple[str, ...],
        rows: IndexTerm,
        rows_name: str,
        grouped: _Scope,
        scope: _Scope,
        state: _ProgramState,
        node: object,
    ) -> Value:
        """The index of each observation row's group.

        A single index map is the program input of that name; a product
        index map into a product group is the row-major flattening of
        its factors' indices, the last factor varying fastest.

        Parameters
        ----------
        via : tuple[str, ...]
            The index map's names, one per factor of the group.
        rows : IndexTerm
            The observation's row extent.
        rows_name : str
            The row axis's name.
        grouped : _Scope
            The grouped marginalization scope, whose factors the names
            fill.
        scope : _Scope
            The scope.
        state : _ProgramState
            The program's accumulating state.
        node : object
            The source node.

        Returns
        -------
        Value
            An ``Int`` tensor over the rows.

        Raises
        ------
        QiecDiagnosticError
            If the index map names fewer or more factors than the group
            has, or a name is bound by a step at another type.
        """
        factors = grouped.factors
        assert grouped.group is not None
        if len(via) != len(factors):
            self._fail(
                node,
                f"index map {'*'.join(via)!r} names {len(via)} factor(s) but the "
                f"group {grouped.group.name!r} has {len(factors)}",
                code="qiec-program",
            )
        index_type = tensor_type(INT, (rows,))
        entries: list[Value] = []
        for name, factor in zip(via, factors, strict=True):
            bound = scope.lookup(name)
            info = self._program_objects.get(factor.name)
            element = (
                None if info is None else self._object_element(info, node)
            ) or fin_type(factor.size)
            if bound is not None and bound.type not in (
                index_type,
                tensor_type(element, (rows,)),
            ):
                self._fail(
                    node,
                    phrase(
                        f"index map {name!r} is bound by a step at ",
                        mention_type(bound.type),
                        ", not a tensor over the rows of ",
                        mention_type(element),
                        " or of Int",
                    ),
                    code="qiec-program",
                )
            if bound is not None:
                entry: Value = Var(local=bound)
                if bound.type != index_type:
                    entry = Ordinal(value=entry, axis=element, result_type=index_type)
            else:
                parameter = self._declare_parameter(
                    name, index_type, "index_map", scope, state, node, axes=(rows_name,)
                )
                entry = Var(local=parameter)
            entries.append(entry)
        if len(entries) == 1:
            return entries[0]

        radices: list[int] = []
        for factor in factors:
            assert isinstance(factor.size, IndexLiteral)
            radices.append(factor.size.value)
        assert isinstance(grouped.group.size, IndexLiteral)
        path = ("programs", state.declaration.name, "index_maps")

        def checked(position: int) -> Value:
            return self._primitive(
                "check_index_range",
                (entries[position], LiteralValue(value=radices[position], type=INT)),
                node,
                (*path, via[position], "bounds", str(position)),
                shape=(rows,),
            )

        if grouped.group.size.value == 0:
            # A map into an empty product exists exactly when it has no rows.
            # No other factor range or radix can distinguish those cases.
            return checked(radices.index(0))
        flat = checked(0)
        for position, (name, size) in enumerate(
            zip(via[1:], radices[1:], strict=True), 1
        ):
            scaled = self._primitive(
                "mul_int",
                (flat, LiteralValue(value=size, type=INT)),
                node,
                (*path, name, "scale"),
                shape=(rows,),
            )
            flat = self._primitive(
                "add_int",
                (scaled, checked(position)),
                node,
                (*path, name, "offset"),
                shape=(rows,),
            )
        return flat

    def _conditional_map(
        self: _Elaborator, morphism: MorphismDecl, family: str
    ) -> bool:
        """Whether a kernel morphism learns its family's parameters.

        Parameters
        ----------
        morphism : MorphismDecl
            The morphism.
        family : str
            The family it draws from.

        Returns
        -------
        bool
            ``True`` for a kernel-role morphism with a bare ``~ Family``
            initializer none of whose learned parameters the option block
            writes, and for an embedding, which is a Normal kernel.
        """
        role = _option_value(morphism.options, "role")
        if role == "embed":
            return family == "Normal"
        if role is not None and role != "kernel":
            return False
        if _bare_init_family(morphism) != family:
            return False
        spec = FAMILY_REGISTRY.get(family)
        names = (
            set()
            if spec is None or kernel_refusal(family) is not None
            else {head.parameter for head in spec.learned_heads}
        )
        return not any(
            entry.key in names and isinstance(entry.value, OptionNumber | OptionString)
            for entry in morphism.options
        )

    def _kernel_layout(
        self: _Elaborator,
        record: DistributionFamily,
        morphism: MorphismDecl,
        plate: PlateShape,
        step: SampleStep | ObserveStep | MarginalizeStep,
    ) -> KernelLayout:
        """Lay a learned kernel's heads out over its codomain.

        Parameters
        ----------
        record : DistributionFamily
            The family.
        morphism : MorphismDecl
            The kernel morphism.
        plate : PlateShape
            The distribution's plate, whose event axes fix a matrix
            family's sample.
        step : SampleStep | ObserveStep | MarginalizeStep
            The step.

        Returns
        -------
        KernelLayout
            The heads with their shapes and row blocks.

        Raises
        ------
        QiecDiagnosticError
            If the family has no learned kernel, or the codomain fixes no
            extent a head needs.
        """
        codomain = morphism.codomain
        info = (
            self._program_objects.get(codomain.name)
            if isinstance(codomain, TypeName)
            else None
        )
        coordinates = (
            None
            if info is None or info.real_width is None
            else _fixed_extent(info.real_width)
        )
        classes = (
            None
            if info is None or not info.finite or info.extent is None
            else _fixed_extent(info.extent)
        )
        extents = tuple(_fixed_extent(axis.size) for axis in plate.event)
        event = (
            tuple(extent for extent in extents if extent is not None)
            if extents and all(extent is not None for extent in extents)
            else None
        )
        options: dict[str, int] = {}
        spec = FAMILY_REGISTRY.get(record.name)
        for head in () if spec is None else spec.learned_heads:
            if head.extent_option is None:
                continue
            value = _option_value(morphism.options, head.extent_option)
            if value is None:
                continue
            if not isinstance(value, float | int) or not float(value).is_integer():
                self._fail(
                    step,
                    f"morphism {step.morphism!r} sets {head.extent_option!r} to "
                    f"{value!r}, which is not an integer",
                    code="qiec-program",
                )
            options[head.extent_option] = int(value)
        try:
            return kernel_layout(
                record.name,
                coordinates=coordinates,
                classes=classes,
                single=info is not None and info.declared_type is not None,
                event=event,
                options=options,
            )
        except KernelLayoutError as error:
            self._fail(
                step, f"morphism {step.morphism!r}: {error}", code="qiec-program"
            )

    def _mapped_arguments(
        self: _Elaborator,
        record: DistributionFamily,
        morphism: MorphismDecl,
        step: SampleStep | ObserveStep | MarginalizeStep,
        plate: PlateShape,
        scope: _Scope,
        state: _ProgramState,
    ) -> list[tuple[str, Value]]:
        """The arguments of a draw through a learned kernel morphism.

        The family's registry lays the kernel's heads out
        ([`kernel_layout`][quivers.dsl.kernel_heads.kernel_layout]). Its
        ``map`` heads read their row blocks of the morphism's parameter
        map applied to the conditioning row, which is the step's
        arguments or, absent any, the program's domain inputs; the map's
        weight and bias are program inputs. A morphism over a finite
        domain reads a table instead, one row per element of the domain,
        at the element the program is applied to. A ``free`` head is a
        program input of its own, and a ``domain`` head is the
        conditioning value itself.

        Parameters
        ----------
        record : DistributionFamily
            The family.
        morphism : MorphismDecl
            The morphism.
        step : SampleStep | ObserveStep | MarginalizeStep
            The step.
        plate : PlateShape
            The distribution's plate.
        scope : _Scope
            The scope.
        state : _ProgramState
            The program's accumulating state.

        Returns
        -------
        list[tuple[str, Value]]
            One argument per head.

        Raises
        ------
        QiecDiagnosticError
            If the family has no learned kernel, the codomain fixes no
            extent a head needs, the conditioning row is not made of
            bindings, or its width differs from the domain's.
        """
        layout = self._kernel_layout(record, morphism, plate, step)
        finite = self._finite_domain(morphism)
        if finite is not None and len(step.args or ()) <= (
            1 if len(finite) == 1 else 0
        ):
            return self._table_arguments(
                record, layout, step, finite, plate, scope, state
            )
        mapped = layout.map_rows > 0
        declared = 0
        for factor in _factors(morphism.domain):
            factor_info = (
                self._program_objects.get(factor.name)
                if isinstance(factor, TypeName)
                else None
            )
            factor_width = (
                None
                if factor_info is None or factor_info.real_width is None
                else _fixed_extent(factor_info.real_width)
            )
            if factor_width is None:
                self._fail(
                    step,
                    f"morphism {step.morphism!r} has a domain factor with no fixed "
                    "real width",
                    code="qiec-program",
                )
            declared += factor_width
        rows_axis = _rows_axis(plate, step)
        sources: list[Value] = []
        widths: list[int] = []
        conditioning: list[Value] = []
        batched = False
        row = Local(name=f"__{step.morphism}_row", type=INT)
        if step.args:
            for argument in step.args:
                if not isinstance(argument, DrawArgName):
                    self._fail(
                        step,
                        f"morphism {step.morphism!r} conditions on a value, not a {argument.kind} argument",
                        code="qiec-program",
                    )
                local = scope.lookup(argument.text)
                if local is None:
                    if rows_axis is None or len(step.args) != 1:
                        self._fail(
                            step,
                            f"conditioning binding {argument.text!r} is not bound",
                            code="qiec-program",
                        )
                    # An unbound conditioning name under a plate is a
                    # data input with one row of the morphism's domain
                    # per position of the plate.
                    local = self._declare_parameter(
                        argument.text,
                        tensor_type(REAL, (rows_axis.size, _extent(declared))),
                        "data",
                        scope,
                        state,
                        step,
                    )
                conditioning.append(Var(local=local))
                shape = tensor_shape(local.type)
                if local.type == REAL:
                    widths.append(1)
                    sources.append(Var(local=local))
                elif (
                    shape is not None
                    and len(shape[1]) == 1
                    and isinstance(shape[1][0], IndexLiteral)
                ):
                    widths.append(int(shape[1][0].value))
                    sources.append(Var(local=local))
                elif (
                    shape is not None
                    and rows_axis is not None
                    and len(shape[1]) == 2
                    and shape[1][0] == rows_axis.size
                    and isinstance(shape[1][1], IndexLiteral)
                ):
                    # A row of the binding per position of the plate:
                    # the map applies at each row.
                    batched = True
                    widths.append(int(shape[1][1].value))
                    sources.append(
                        Gather(
                            value=Var(local=local),
                            index=Var(local=row),
                            result_type=tensor_type(REAL, (shape[1][1],)),
                        )
                    )
                elif (
                    shape is not None
                    and len(shape[1]) == 2
                    and isinstance(shape[1][0], IndexLiteral)
                    and isinstance(shape[1][1], IndexLiteral)
                ):
                    # A bundle of rows, as a fan or a product leaves
                    # behind, conditions on the rows in order.
                    for position in range(int(shape[1][0].value)):
                        widths.append(int(shape[1][1].value))
                        sources.append(
                            Gather(
                                value=Var(local=local),
                                index=LiteralValue(value=position, type=INT),
                                result_type=tensor_type(REAL, (shape[1][1],)),
                            )
                        )
                else:
                    self._fail(
                        step,
                        f"conditioning binding {argument.text!r} has no static width",
                        code="qiec-program",
                    )
        else:
            for name, role in state.parameters:
                if role != "domain":
                    continue
                local = scope.lookup(name)
                assert local is not None
                conditioning.append(Var(local=local))
                shape = tensor_shape(local.type)
                if (
                    shape is None
                    or len(shape[1]) != 1
                    or not isinstance(shape[1][0], IndexLiteral)
                ):
                    continue
                widths.append(int(shape[1][0].value))
                sources.append(Var(local=local))
        if mapped and declared != sum(widths):
            self._fail(
                step,
                f"morphism {step.morphism!r} reads a {declared}-wide row but is "
                f"conditioned on {sum(widths)} coordinates",
                code="qiec-program",
            )
        if not mapped:
            return self._head_arguments(
                record, layout, step, scope, state, conditioning, None, None
            )
        # A network's hidden layers each read the previous layer's
        # activations through an affine map followed by a tanh; the
        # family's heads read the last layer.
        fan_in = declared
        for depth, hidden in enumerate(self._hidden_widths(morphism, step)):
            layer_weight = self._declare_parameter(
                f"{step.morphism}_param_layer{depth}_weight",
                tensor_type(REAL, (_extent(hidden), _extent(fan_in))),
                "weight",
                scope,
                state,
                step,
                axes=(
                    f"{step.morphism}_layer{depth}_row",
                    f"{step.morphism}_layer{depth}_col",
                ),
            )
            layer_bias = self._declare_parameter(
                f"{step.morphism}_param_layer{depth}_bias",
                tensor_type(REAL, (_extent(hidden),)),
                "bias",
                scope,
                state,
                step,
                axes=(f"{step.morphism}_layer{depth}_row",),
            )
            hidden_type = tensor_type(REAL, (_extent(hidden),))
            activation = self._primitive(
                "tanh",
                (
                    AffineMap(
                        weight=Var(local=layer_weight),
                        bias=Var(local=layer_bias),
                        sources=tuple(sources),
                        row_offset=0,
                        rows=hidden,
                        transform="identity",
                        result_type=hidden_type,
                    ),
                ),
                step,
                ("programs", state.declaration.name, "layers", step.morphism, depth),
                (_extent(hidden),),
            )
            sources = [activation]
            fan_in = hidden
        rows = layout.map_rows
        weight = self._declare_parameter(
            f"{step.morphism}_param_weight",
            tensor_type(REAL, (_extent(rows), _extent(fan_in))),
            "weight",
            scope,
            state,
            step,
            axes=(f"{step.morphism}_param_row", f"{step.morphism}_param_col"),
        )
        bias = self._declare_parameter(
            f"{step.morphism}_param_bias",
            tensor_type(REAL, (_extent(rows),)),
            "bias",
            scope,
            state,
            step,
            axes=(f"{step.morphism}_param_row",),
        )
        mapped_sources = tuple(sources)

        def read(
            offset: int,
            height: int,
            transform: Literal["identity", "exp", "exp_floor"],
            result: TypeExpr,
        ) -> Value:
            """One row block of the parameter map at the conditioning row.

            Parameters
            ----------
            offset : int
                The block's first row.
            height : int
                Its height.
            transform : Literal["identity", "exp", "exp_floor"]
                The transform the map applies.
            result : TypeExpr
                The block's type.

            Returns
            -------
            Value
                The block.
            """
            return AffineMap(
                weight=Var(local=weight),
                bias=Var(local=bias),
                sources=mapped_sources,
                row_offset=offset,
                rows=height,
                transform=transform,
                result_type=result,
            )

        return self._head_arguments(
            record,
            layout,
            step,
            scope,
            state,
            conditioning,
            read,
            (row, rows_axis) if batched and rows_axis is not None else None,
        )

    def _head_arguments(
        self: _Elaborator,
        record: DistributionFamily,
        layout: KernelLayout,
        step: SampleStep | ObserveStep | MarginalizeStep,
        scope: _Scope,
        state: _ProgramState,
        conditioning: list[Value],
        read: _HeadReader | None,
        per_row: tuple[Local, PlateAxis] | None,
    ) -> list[tuple[str, Value]]:
        """The family arguments a learned kernel's heads supply.

        Parameters
        ----------
        record : DistributionFamily
            The family.
        layout : KernelLayout
            The kernel's heads.
        step : SampleStep | ObserveStep | MarginalizeStep
            The step.
        scope : _Scope
            The scope.
        state : _ProgramState
            The program's accumulating state.
        conditioning : list[Value]
            The conditioning values, which a ``domain`` head reads.
        read : _HeadReader or None
            Reads a row block of the parameter map, or ``None`` when no
            head reads the map.
        per_row : tuple[Local, PlateAxis] or None
            The row local and the plate axis of a map read once per row
            of a plate.

        Returns
        -------
        list[tuple[str, Value]]
            One argument per head, in the family's order.

        Raises
        ------
        QiecDiagnosticError
            If a ``domain`` head has no single conditioning value, or is
            read per row of a plate.
        """
        arguments: list[tuple[str, Value]] = []
        for head in layout.heads:
            name = head.head.parameter
            if head.head.role == "domain":
                if len(conditioning) != 1 or per_row is not None:
                    self._fail(
                        step,
                        f"morphism {step.morphism!r} binds {record.name}'s {name!r} "
                        "to its input, which must be one conditioning value",
                        code="qiec-program",
                    )
                value = conditioning[0]
                parameter = record.parameter(name)
                if parameter.unit_trailing_axis:
                    value = self._unit_trailing_axis(value, parameter, scope, step)
                arguments.append((name, value))
                continue
            if head.head.role == "free":
                local = self._declare_parameter(
                    f"{step.morphism}_param_{name}",
                    REAL
                    if not head.shape
                    else tensor_type(REAL, tuple(_extent(n) for n in head.shape)),
                    "weight",
                    scope,
                    state,
                    step,
                )
                shape = tuple(_extent(n) for n in head.shape) or None
                arguments.append(
                    (
                        name,
                        self._transformed_head(
                            Var(local=local),
                            head.head.transform,
                            shape,
                            step,
                            state,
                            name,
                        ),
                    )
                )
                continue
            assert read is not None
            value = self._map_head(head, read, step, state)
            if per_row is not None:
                row, rows_axis = per_row
                value = _per_row(value, head, row, rows_axis)
            arguments.append((name, value))
        return arguments

    def _map_head(
        self: _Elaborator,
        head: HeadLayout,
        read: _HeadReader,
        step: SampleStep | ObserveStep | MarginalizeStep,
        state: _ProgramState,
    ) -> Value:
        """One parameter read off a learned kernel's parameter map.

        Parameters
        ----------
        head : HeadLayout
            The head.
        read : _HeadReader
            Reads a row block of the map.
        step : SampleStep | ObserveStep | MarginalizeStep
            The step.
        state : _ProgramState
            The program's accumulating state.

        Returns
        -------
        Value
            The parameter: a ``Real`` or a tensor of the head's shape, a
            per-coordinate head's ``Real`` at one coordinate.
        """
        transform = head.head.transform
        name = head.head.parameter
        carried = _MAP_TRANSFORMS.get(transform, "identity")
        if head.factor != "none":
            return self._factor_head(head, read, step, state)
        if head.per_coordinate or not head.shape:
            width = head.shape[0] if head.shape else 1
            value = read(
                head.offset,
                width,
                carried,
                REAL if width == 1 else tensor_type(REAL, (_extent(width),)),
            )
            shape = None if width == 1 else (_extent(width),)
            return self._transformed_head(value, transform, shape, step, state, name)
        if len(head.shape) == 1:
            (width,) = head.shape
            return self._vector_head(
                head.offset, width, read, transform, step, state, name
            )
        if len(head.shape) != 2:
            self._fail(
                step,
                f"morphism {step.morphism!r} reads {name!r}, a parameter of rank "
                f"{len(head.shape)}, which no kernel head lays out",
                code="qiec-program",
            )
        outer, inner = head.shape
        rows = [
            self._vector_head(
                head.offset + position * inner,
                inner,
                read,
                transform,
                step,
                state,
                f"{name}_{position}",
            )
            for position in range(outer)
        ]
        return TensorValue(
            items=tuple(rows),
            result_type=tensor_type(REAL, (_extent(outer), _extent(inner))),
        )

    def _vector_head(
        self: _Elaborator,
        offset: int,
        width: int,
        read: _HeadReader,
        transform: KernelTransform,
        step: SampleStep | ObserveStep | MarginalizeStep,
        state: _ProgramState,
        name: str,
    ) -> Value:
        """A vector of a head's rows, under the head's transform.

        Parameters
        ----------
        offset : int
            The first row.
        width : int
            The number of rows.
        read : _HeadReader
            Reads a row block of the map.
        transform : KernelTransform
            The head's transform.
        step : SampleStep | ObserveStep | MarginalizeStep
            The step.
        state : _ProgramState
            The program's accumulating state.
        name : str
            The parameter, for the transform's origin.

        Returns
        -------
        Value
            The ``Real[Fin width]`` vector; a one-row block, which the map
            reads as a ``Real``, is the vector of that one entry.
        """
        carried = _MAP_TRANSFORMS.get(transform, "identity")
        if width == 1:
            entry = self._transformed_head(
                read(offset, 1, carried, REAL), transform, None, step, state, name
            )
            return TensorValue(
                items=(entry,), result_type=tensor_type(REAL, (_extent(1),))
            )
        value = read(offset, width, carried, tensor_type(REAL, (_extent(width),)))
        return self._transformed_head(
            value, transform, (_extent(width),), step, state, name
        )

    def _factor_head(
        self: _Elaborator,
        head: HeadLayout,
        read: _HeadReader,
        step: SampleStep | ObserveStep | MarginalizeStep,
        state: _ProgramState,
    ) -> Value:
        """A factor parameter read from a packed lower triangle.

        The head's rows hold the triangle row by row, entry ``(i, j)``
        for ``j <= i`` at row ``i (i + 1) / 2 + j``. The diagonal passes
        through the head's transform and the entries above it are zero;
        a ``covariance`` head is that factor times its transpose.

        Parameters
        ----------
        head : HeadLayout
            The head, whose shape is square.
        read : _HeadReader
            Reads a row block of the map.
        step : SampleStep | ObserveStep | MarginalizeStep
            The step.
        state : _ProgramState
            The program's accumulating state.

        Returns
        -------
        Value
            The ``Real[Fin n, Fin n]`` factor or covariance.
        """
        size = head.shape[0]
        name = head.head.parameter
        transform = head.head.transform
        matrix = tensor_type(REAL, (_extent(size), _extent(size)))
        rows: list[Value] = []
        for i in range(size):
            entries: list[Value] = []
            for j in range(size):
                if j > i:
                    entries.append(LiteralValue(value=0.0, type=REAL))
                    continue
                offset = head.offset + i * (i + 1) // 2 + j
                if j < i:
                    entries.append(read(offset, 1, "identity", REAL))
                    continue
                entry = read(
                    offset, 1, _MAP_TRANSFORMS.get(transform, "identity"), REAL
                )
                entries.append(
                    self._transformed_head(
                        entry, transform, None, step, state, f"{name}_{i}"
                    )
                )
            rows.append(
                TensorValue(
                    items=tuple(entries),
                    result_type=tensor_type(REAL, (_extent(size),)),
                )
            )
        factor = TensorValue(items=tuple(rows), result_type=matrix)
        if head.factor == "cholesky":
            return factor
        binder = Local(name=f"__{step.morphism}_{name}_factor", type=matrix)
        path = ("programs", state.declaration.name, "heads", step.morphism, name)

        def entry_of(i: int, k: int) -> Value:
            """Entry ``(i, k)`` of the bound factor.

            Parameters
            ----------
            i : int
                The row.
            k : int
                The column.

            Returns
            -------
            Value
                The entry.
            """
            return Gather(
                value=Gather(
                    value=Var(local=binder),
                    index=LiteralValue(value=i, type=INT),
                    result_type=tensor_type(REAL, (_extent(size),)),
                ),
                index=LiteralValue(value=k, type=INT),
                result_type=REAL,
            )

        covariance: list[Value] = []
        for i in range(size):
            entries = []
            for j in range(size):
                total: Value | None = None
                for k in range(min(i, j) + 1):
                    product = self._primitive(
                        "mul_real",
                        (entry_of(i, k), entry_of(j, k)),
                        step,
                        (*path, "product", i, j, k),
                    )
                    total = (
                        product
                        if total is None
                        else self._primitive(
                            "add_real", (total, product), step, (*path, "sum", i, j, k)
                        )
                    )
                assert total is not None
                entries.append(total)
            covariance.append(
                TensorValue(
                    items=tuple(entries),
                    result_type=tensor_type(REAL, (_extent(size),)),
                )
            )
        return LetValue(
            bindings=(LetBinding(binder=binder, value=factor),),
            body=TensorValue(items=tuple(covariance), result_type=matrix),
            result_type=matrix,
        )

    def _transformed_head(
        self: _Elaborator,
        head: Value,
        transform: KernelTransform,
        shape: tuple[IndexTerm, ...] | None,
        step: SampleStep | ObserveStep | MarginalizeStep,
        state: _ProgramState,
        name: str,
    ) -> Value:
        """Apply a head's transform the map itself does not carry.

        Parameters
        ----------
        head : Value
            The head, read as it is off the map.
        transform : KernelTransform
            The head's transform.
        shape : tuple[IndexTerm, ...] or None
            The head's shape, or ``None`` for a ``Real``.
        step : SampleStep | ObserveStep | MarginalizeStep
            The step.
        state : _ProgramState
            The program's accumulating state.
        name : str
            The family parameter the head fills.

        Returns
        -------
        Value
            The head under a softplus lifted or shifted, a sigmoid or a
            tanh, or unchanged when the map carries the transform.
        """
        if transform in _MAP_TRANSFORMS:
            return head
        path = ("programs", state.declaration.name, "heads", step.morphism, name)
        if transform in ("sigmoid", "tanh"):
            return self._primitive(transform, (head,), step, path, shape)
        lifted = self._primitive("softplus", (head,), step, (*path, "softplus"), shape)
        offset = SOFTPLUS_LIFT if transform == "softplus" else SOFTPLUS_SHIFT
        return self._primitive(
            "add_real",
            (lifted, LiteralValue(value=offset, type=REAL)),
            step,
            (*path, "offset"),
            shape,
        )

    def _hidden_widths(
        self: _Elaborator, morphism: MorphismDecl, node: object
    ) -> tuple[int, ...]:
        """The hidden layer widths a network-parameterized morphism declares.

        Parameters
        ----------
        morphism : MorphismDecl
            The morphism.
        node : object
            The source node.

        Returns
        -------
        tuple[int, ...]
            Empty for a linear map; for ``[param_source=mlp]`` the
            widths ``mlp(a, b, ...)`` lists, else the ``hidden_dim``
            option's one width or list of widths, else two layers of
            sixty-four.

        Raises
        ------
        QiecDiagnosticError
            If a width is not a positive integer.
        """
        source = _option_entry(morphism.options, "param_source")
        if source is None:
            return ()
        kind = (
            source.func
            if isinstance(source, OptionCall)
            else source.value
            if isinstance(source, OptionName)
            else None
        )
        if kind != "mlp":
            return ()
        raw: list[OptionValue] = []
        if isinstance(source, OptionCall) and source.args:
            raw = list(source.args)
        else:
            hidden = _option_entry(morphism.options, "hidden_dim")
            if isinstance(hidden, OptionList):
                raw = list(hidden.items)
            elif hidden is not None:
                raw = [hidden]
        if not raw:
            return (64, 64)
        widths: list[int] = []
        for item in raw:
            if not isinstance(item, OptionNumber) or not float(item.value).is_integer():
                self._fail(
                    node,
                    f"morphism {morphism.names[0]!r} declares a hidden width that is "
                    "not an integer",
                    code="qiec-program",
                )
            widths.append(int(item.value))
        return tuple(widths)

    def _network_kernel(
        self: _Elaborator,
        step: SampleStep | ObserveStep | MarginalizeStep,
        kinds: Sequence[str],
    ) -> ResolvedDist | None:
        """Resolve a draw through a network-parameterized kernel morphism.

        The resolver refuses a morphism whose parameters come from a
        network or an embedding table, since no transpile target can
        read them; the elaboration reads them as typed inputs and maps
        them through the network's layers, so a multilayer perceptron
        with a bare family initializer resolves to that family, and an
        embedding to the Gaussian kernel at each element's centre.

        Parameters
        ----------
        step : SampleStep | ObserveStep | MarginalizeStep
            The step.
        kinds : Sequence[str]
            The resolver's structured kinds.

        Returns
        -------
        ResolvedDist | None
            The family the morphism draws from, or ``None`` when the
            refusal is neither a perceptron nor an embedding at the
            site itself.
        """
        morphism = self._program_morphisms.get(step.morphism)
        if morphism is None:
            return None
        if f"embed:{step.morphism}" in kinds:
            return ResolvedDist(
                family="Normal", args=(), original_morphism_name=step.morphism
            )
        if "param-source:mlp" not in kinds and "param-source:linear" not in kinds:
            return None
        family = _bare_init_family(morphism)
        if family is None or family not in LEARNED_KERNEL_FAMILIES:
            return None
        return ResolvedDist(
            family=family, args=(), original_morphism_name=step.morphism
        )

    def _finite_domain(
        self: _Elaborator, morphism: MorphismDecl
    ) -> tuple[tuple[str, int], ...] | None:
        """The finite objects a morphism's domain is the product of, if it is one.

        Parameters
        ----------
        morphism : MorphismDecl
            The morphism.

        Returns
        -------
        tuple[tuple[str, int], ...] | None
            Each factor's name and extent, in order, when every factor of
            the domain is a finite object of fixed size, else ``None``.
        """
        factors: list[tuple[str, int]] = []
        for factor in _factors(morphism.domain):
            if not isinstance(factor, TypeName):
                return None
            info = self._program_objects.get(factor.name)
            if info is None or not info.finite or info.extent is None:
                return None
            rows = _fixed_extent(info.extent)
            if rows is None:
                return None
            factors.append((factor.name, rows))
        return tuple(factors) or None

    def _domain_element(
        self: _Elaborator,
        factor: str,
        step: SampleStep | ObserveStep | MarginalizeStep,
    ) -> TypeExpr:
        """The type of the elements of a finite factor of a kernel's domain.

        Parameters
        ----------
        factor : str
            The factor's object, from `_finite_domain`.
        step : SampleStep | ObserveStep | MarginalizeStep
            The step that draws through the kernel.

        Returns
        -------
        TypeExpr
            The object's element type (`_object_element`).
        """
        element = self._object_element(self._program_objects[factor], step)
        assert element is not None, "a finite factor of known size has elements"
        return element

    @staticmethod
    def _domain_position(local: Local) -> Value:
        """The row of a kernel's table a value of its domain names.

        Parameters
        ----------
        local : Local
            A name bound to an element of a finite type, or to its position.

        Returns
        -------
        Value
            The position, an ``Int``.
        """
        read = Var(local=local)
        if local.type == INT:
            return read
        return Ordinal(value=read, axis=local.type, result_type=INT)

    def _product_index(
        self: _Elaborator,
        finite: tuple[tuple[str, int], ...],
        scope: _Scope,
        state: _ProgramState,
        step: SampleStep | ObserveStep | MarginalizeStep,
    ) -> Value:
        """The row of a finite product the program's domain inputs name.

        Parameters
        ----------
        finite : tuple[tuple[str, int], ...]
            The domain factors' names and extents.
        scope : _Scope
            The scope.
        state : _ProgramState
            The program's accumulating state.
        step : SampleStep | ObserveStep | MarginalizeStep
            The step.

        Returns
        -------
        Value
            The domain input itself over one factor; over several, the
            entry of the row-major grid of row numbers at the inputs.
        """
        rows = [
            self._domain_position(
                self._declare_parameter(
                    factor.lower(),
                    self._domain_element(factor, step),
                    "domain",
                    scope,
                    state,
                    step,
                )
            )
            for factor, _ in finite
        ]
        if len(rows) == 1:
            return rows[0]
        sizes = [size for _, size in finite]

        def grid(depth: int, base: int) -> Value:
            """The row numbers of the factors from ``depth`` on.

            Parameters
            ----------
            depth : int
                The first factor the grid ranges over.
            base : int
                The row number of the grid's first entry.

            Returns
            -------
            Value
                An ``Int`` literal at the last factor, else a tensor of
                grids.
            """
            if depth == len(sizes):
                return LiteralValue(value=base, type=INT)
            stride = math.prod(sizes[depth + 1 :])
            return TensorValue(
                items=tuple(
                    grid(depth + 1, base + position * stride)
                    for position in range(sizes[depth])
                ),
                result_type=tensor_type(INT, tuple(_extent(n) for n in sizes[depth:])),
            )

        value = grid(0, 0)
        for depth, row in enumerate(rows):
            rest = sizes[depth + 1 :]
            value = Gather(
                value=value,
                index=row,
                result_type=tensor_type(INT, tuple(_extent(n) for n in rest))
                if rest
                else INT,
            )
        return value

    def _table_arguments(
        self: _Elaborator,
        record: DistributionFamily,
        layout: KernelLayout,
        step: SampleStep | ObserveStep | MarginalizeStep,
        finite: tuple[tuple[str, int], ...],
        plate: PlateShape,
        scope: _Scope,
        state: _ProgramState,
    ) -> list[tuple[str, Value]]:
        """The arguments of a draw through a learned kernel over a finite domain.

        The morphism's table is a program input with one row per
        element of the domain and one column per raw row of its heads; a
        product of finite objects has one row per tuple of elements, in
        row-major order. Over one finite object, the step's one argument
        names the row: a bound element of the object or its ``Int``
        position, a name of the program's domain, or,
        under a plate, an ``Int`` tensor with one element per position,
        which reads a row per position. Without an argument the program's
        domain inputs, one per factor, name the row.

        Parameters
        ----------
        record : DistributionFamily
            The family.
        layout : KernelLayout
            The kernel's heads.
        step : SampleStep | ObserveStep | MarginalizeStep
            The step.
        finite : tuple[tuple[str, int], ...]
            The domain factors' names and extents.
        plate : PlateShape
            The distribution's plate.
        scope : _Scope
            The scope.
        state : _ProgramState
            The program's accumulating state.

        Returns
        -------
        list[tuple[str, Value]]
            One argument per head.

        Raises
        ------
        QiecDiagnosticError
            If the argument is not a binding, is unbound and not a
            domain name, or is not an index.
        """
        name = "_".join(factor for factor, _ in finite)
        extent = math.prod(size for _, size in finite)
        rows_axis = _rows_axis(plate, step)
        row = Local(name=f"__{step.morphism}_row", type=INT)
        index_value: Value
        batched = False
        if step.args:
            argument = step.args[0]
            if not isinstance(argument, DrawArgName):
                self._fail(
                    step,
                    f"morphism {step.morphism!r} conditions on a value, not a "
                    f"{argument.kind} argument",
                    code="qiec-program",
                )
            element = (
                self._domain_element(finite[0][0], step) if len(finite) == 1 else INT
            )
            local = scope.lookup(argument.text)
            if local is None:
                if argument.text in self._domain_names(state.declaration):
                    local = self._declare_parameter(
                        argument.text, element, "domain", scope, state, step
                    )
                elif rows_axis is not None:
                    # An unbound index under a plate is a data input
                    # with one element of the domain per position.
                    local = self._declare_parameter(
                        argument.text,
                        tensor_type(element, (rows_axis.size,)),
                        "data",
                        scope,
                        state,
                        step,
                    )
                else:
                    self._fail(
                        step,
                        f"conditioning binding {argument.text!r} is not bound",
                        code="qiec-program",
                    )
            shape = tensor_shape(local.type)
            if local.type in (INT, element):
                index_value = self._domain_position(local)
            elif (
                shape is not None
                and shape[0] in (INT, element)
                and rows_axis is not None
                and len(shape[1]) == 1
                and shape[1][0] == rows_axis.size
            ):
                batched = True
                index_value = Gather(
                    value=Var(local=local), index=Var(local=row), result_type=shape[0]
                )
                if shape[0] != INT:
                    index_value = Ordinal(
                        value=index_value, axis=shape[0], result_type=INT
                    )
            else:
                self._fail(
                    step,
                    f"conditioning binding {argument.text!r} is not an index of {name}",
                    code="qiec-program",
                )
        else:
            index_value = self._product_index(finite, scope, state, step)
        if layout.map_rows == 0:
            return self._head_arguments(
                record, layout, step, scope, state, [index_value], None, None
            )
        table = self._declare_parameter(
            f"{step.morphism}_param_table",
            tensor_type(REAL, (_extent(extent), _extent(layout.map_rows))),
            "table",
            scope,
            state,
            step,
            axes=(name, f"{step.morphism}_param_row"),
        )

        def read(
            offset: int,
            height: int,
            transform: Literal["identity", "exp", "exp_floor"],
            result: TypeExpr,
        ) -> Value:
            """One block of columns of the table at the conditioning row.

            Parameters
            ----------
            offset : int
                The block's first column.
            height : int
                Its width.
            transform : Literal["identity", "exp", "exp_floor"]
                The transform the map applies.
            result : TypeExpr
                The block's type.

            Returns
            -------
            Value
                The block.
            """
            return TableMap(
                table=Var(local=table),
                index=index_value,
                row_offset=offset,
                rows=height,
                transform=transform,
                result_type=result,
            )

        return self._head_arguments(
            record,
            layout,
            step,
            scope,
            state,
            [index_value],
            read,
            (row, rows_axis) if batched and rows_axis is not None else None,
        )

    def _domain_names(self: _Elaborator, declaration: ProgramDecl) -> tuple[str, ...]:
        """The names a program's domain factors are read through.

        Parameters
        ----------
        declaration : ProgramDecl
            The program.

        Returns
        -------
        tuple[str, ...]
            The declared parameter names when the program names them,
            else each named factor's object name in lowercase.
        """
        if declaration.params is not None:
            return tuple(declaration.params)
        return tuple(
            factor.name.lower()
            for factor in _factors(declaration.domain)
            if isinstance(factor, TypeName)
        )


def _semantic_family_parameter(
    record: DistributionFamily,
    surface_name: str,
    surface_family: str | None = None,
) -> FamilyParameter:
    """Resolve a QVR keyword to the semantic registry parameter it fills.

    Most names coincide. A few surface families name a parameter
    differently from the registry record (``LogitNormal(mu=..., sigma=...)``
    fills ``loc`` and ``scale``); `PARAMETER_ALIASES` states each such
    correspondence, so a keyword always fills the parameter meaning the
    same quantity, never one at the same position.

    Parameters
    ----------
    record : DistributionFamily
        The family's registry record.
    surface_name : str
        The keyword the source wrote.
    surface_family : str | None
        The family name the source wrote, when it is an alias of
        ``record``.

    Returns
    -------
    FamilyParameter
        The registry parameter the keyword fills.

    Raises
    ------
    KeyError
        If the keyword names no parameter of the family.
    """
    aliases = PARAMETER_ALIASES.get(surface_family or record.name, {})
    return record.parameter(aliases.get(surface_name, surface_name))


def _run_arguments(
    record: DistributionFamily, family: str, runs: RunAxes | None
) -> dict[str, tuple[int, ...]]:
    """The runs each parameter of a site varies with, by the registry's names.

    Parameters
    ----------
    record : DistributionFamily
        The family's registry record.
    family : str
        The family's name at the site.
    runs : RunAxes | None
        The site's run axes; ``None`` for a site with none.

    Returns
    -------
    dict[str, tuple[int, ...]]
        The runs of each parameter the site states them for, none when the
        site draws through a declared kernel, whose arguments fill no
        parameter of the family.
    """
    if runs is None or OPERATOR_ALIASES.get(family, family) != record.name:
        return {}
    return {
        _semantic_family_parameter(record, entry.parameter, family).name: entry.axes
        for entry in runs.arguments
    }


class _ScalarParameter:
    """A stand-in family parameter for a list entry.

    Parameters
    ----------
    element : TypeApplication
        The entry's element type.
    """

    def __init__(self, element: TypeApplication) -> None:
        self.rank = 0
        self.constraint = (
            "boolean"
            if element == BOOL
            else "nonnegative_integer"
            if element == INT
            else "real"
        )


class _ParseBinding(dx.Model):
    """One ``("A", p)`` binding of a ``parse`` call.

    Parameters
    ----------
    label : str
        The left-hand side.
    value : LetExprNode
        The probability vector's expression.
    line : int
        The binding's source line.
    col : int
        The binding's source column.
    """

    label: str
    value: LetExprNode
    line: int
    col: int


class _ParseCall(dx.Model):
    """The parts of ``parse(D, x[, Plate][, ("A", p)...])``.

    Parameters
    ----------
    deduction : str
        The deduction.
    source : str
        The program input or checked local token tensor the deduction parses.
    plate : str | None
        The object whose elements index the corpus's sentences, when the
        input is a corpus.
    bindings : tuple[_ParseBinding, ...]
        The production probabilities, by left-hand side.
    outcome_key : str or None
        The structural selector or the name of a checked key computation.
    typed_outcome_key : bool
        Whether the selector names a checked key computation.
    proof_budget : LetExprNode or None
        The checked integer budget of a proof query.
    proof_interpretation : str or None
        The reindexed interpretation selected by a proof query.
    normalize_outcomes : bool
        Whether to normalize the outcome weights by the total goal mass.
    linear_goal : LetExprNode or None
        The checked closure size cap for a certified linear query.
    packed_boolean : str or None
        The closed Boolean interpretation of a packed query.
    """

    deduction: str
    source: str
    plate: str | None
    bindings: tuple[_ParseBinding, ...]
    outcome_key: str | None = None
    typed_outcome_key: bool = False
    proof_budget: LetExprNode | None = None
    proof_interpretation: str | None = None
    normalize_outcomes: bool = False
    linear_goal: LetExprNode | None = None
    packed_boolean: str | None = None

    @property
    def observes_rows(self) -> bool:
        """Whether the query observes weighted keys or explicit proofs."""
        return (
            self.outcome_key is not None
            or self.proof_budget is not None
            or self.packed_boolean is not None
        )


def _sampled_support(
    expr: LetExprNode, declaration: ProgramDecl
) -> tuple[str, str] | None:
    """The support of the family a variable is drawn from, if it is a draw.

    Parameters
    ----------
    expr : LetExprNode
        A binding's value.
    declaration : ProgramDecl
        The program.

    Returns
    -------
    tuple[str, str] | None
        The variable and its family's support when the value is a
        variable a ``sample`` step of a known family draws, else
        ``None``.
    """
    if not isinstance(expr, LetExprVar):
        return None
    for step in declaration.draws:
        if isinstance(step, SampleStep) and expr.name in step.vars:
            record = FAMILIES.get(step.morphism)
            return None if record is None else (expr.name, record.support)
    return None


class _RecordedDraw(ValueModel):
    """A site's law and type, as the step that makes it has them.

    Parameters
    ----------
    site
        The site's label.
    kind
        Whether the step samples, observes, or marginalizes.
    family
        The distribution family.
    line
        The step's line.
    col
        Its column.
    type_
        The value's type, whose open extents a later step may fix.
    event_rank
        How many axes one event of the family has.
    fixed_event
        Whether the compiled runtime builds the law only at an event of known
        length.
    """

    site: str
    kind: str
    family: str
    line: int
    col: int
    type_: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    event_rank: int
    fixed_event: bool


class _ProgramState(QiecModel):
    """What accumulates while one program elaborates.

    Parameters
    ----------
    declaration
        The program.
    parameters
        The computation's parameters with their roles, in order.
    parameter_constraints
        Additional restrictions on external inputs and proven internal aliases.
    sites
        The probabilistic steps seen so far.
    helpers
        The marginalization helper computations declared so far.
    scan_bindings
        For each apply step that expands to scans, by its line and column:
        the labels it binds and the labels some scan of it has read.
    uses_random_cell
        Owned one-element cell.
        Whether any step performs on the canonical ``random`` instance.
    uses_score_cell
        Owned one-element cell.
        Whether any step performs on the canonical ``score`` instance.
    uses_params_cell
        Owned one-element cell.
        Whether any step calls a deduction, which reads its learned
        weights through the module's ``params`` instance.
    aborts
        Distinct abort instances in order of first use.
    current_site_cell
        Owned one-element cell.
        The name of the step being elaborated.
    input_shapes
        The element type and batch axis inferred for each free name a
        let expression reads.
    tables
        The names let expressions gather from, with how many axes a
        gather indexes; a free one is a table of open extents.
    table_events
        The tables whose gathered rows fill a vector-valued family
        parameter, with the rank of one row.
    batch_shapes
        The plate extents each bound name ranges over, outermost first:
        a site's batch axes, a plated input's axes, and those a let
        inherits from the plated values it combines.
    arrows
        Oriented finite tables and the locals that bind them.
    parameter_axes
        The axis names of each parameter's dimensions.
    axis_objects
        The declared object each axis of each bound name ranges over,
        ``None`` for an axis whose object nothing states.
    per_row
        The inputs that fill a family parameter of a plated draw
        directly, whose leading axis is that draw's plate.
    function_calls_cell
        Owned one-element cell.
        The number of learned-function calls bound so far, which numbers
        the binding of the next one.
    computation_call_names
        Owned list.
        The names bound so far to calls of computations written inside
        expressions.
    markov_row_cell
        Owned one-element cell.
        For the row of a marginalized chain's cell, the latent its block
        marginalizes, which the row binds to the block's weighted shots
        (one per state) rather than scoring their marginal; else
        ``None``.
    markov_entry_cell
        Owned one-element cell.
        For such a row, the parameter holding one position's entry,
        which an observation of that name scores in place.
    draws
        Each site's law and type, kept when a draw observer is set.
    codomain_lengths
        The length the program's codomain gave the event of each step, by
        the step's line and column, that states none.
    unfixed_lengths
        The steps among them whose draw the program does not return at a
        row of that length.
    extents
        The index binders of the computation's telescope: the object
        parameters of a template, then the open extents of its inputs.
    open_extents
        The open extents a free name's typing introduced, which a later
        use may fix: a declared object, or another extent.
    extent_solution
        Each open extent a use has fixed, to the term it equals, with no
        solved extent on any right-hand side.
    template_objects
        The object parameters bound as objects of the body while the
        program elaborates.
    random
        The canonical ``Random`` instance.
    score
        The canonical ``Score`` instance.
    """

    declaration: ProgramDecl = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    parameters: list[tuple[str, ParameterRole]] = dx.field(
        default_factory=list, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    parameter_constraints: dict[str, Literal["nonnegative"]] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    declared_data: set[str] = dx.field(
        default_factory=set, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    sites: list[ProgramSite] = dx.field(
        default_factory=list, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    drawn: dict[tuple[str, str], tuple[str, tuple[str, str]]] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    helpers: list[NamedComputation] = dx.field(
        default_factory=list, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    scan_bindings: dict[tuple[int, int], tuple[tuple[str, ...], set[str]]] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    uses_random_cell: list[bool] = dx.field(
        default_factory=lambda: [False], opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    uses_score_cell: list[bool] = dx.field(
        default_factory=lambda: [False], opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    uses_params_cell: list[bool] = dx.field(
        default_factory=lambda: [False], opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    aborts: list[RowEntry] = dx.field(
        default_factory=list, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    current_site_cell: list[str] = dx.field(
        default_factory=lambda: [""], opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    static_binders: list[TelescopeBinder] = dx.field(
        default_factory=list, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    extents: dict[str, IndexBinder] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    open_extents: set[str] = dx.field(
        default_factory=set, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    extent_solution: dict[str, IndexTerm] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    template_objects: list[str] = dx.field(
        default_factory=list, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    input_shapes: dict[str, tuple[TypeApplication, PlateAxis | None]] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    tables: dict[str, int] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    table_events: dict[str, int] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    batch_shapes: dict[str, tuple[IndexTerm, ...]] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    arrows: dict[str, tuple[Local, _FiniteArrow]] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    axis_objects: dict[str, tuple[str | None, ...]] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    parameter_axes: dict[str, tuple[str, ...]] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    per_row: set[str] = dx.field(
        default_factory=set, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    computation_call_names: list[str] = dx.field(
        default_factory=list, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    function_calls_cell: list[int] = dx.field(
        default_factory=lambda: [0], opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    markov_row_cell: list[str | None] = dx.field(
        default_factory=lambda: [None], opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    markov_entry_cell: list[str | None] = dx.field(
        default_factory=lambda: [None], opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    draws: list[_RecordedDraw] = dx.field(
        default_factory=list, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    codomain_lengths: dict[tuple[int, int], int] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    unfixed_lengths: set[tuple[int, int]] = dx.field(
        default_factory=set, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    random: NamedEffectInstance = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    score: NamedEffectInstance = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


def _program_extent_mentions(
    roots: Sequence[object], objects: Mapping[str, ObjectInfo]
) -> frozenset[str]:
    """Find extents this entry actually uses, without capturing other entries.

    Parameters
    ----------
    roots : Sequence[object]
        Checked body, interface types, effect row and source domain/codomain.
    objects : Mapping[str, ObjectInfo]
        Module object metadata resolving source object names.

    Returns
    -------
    frozenset[str]
        Unskolemized index names referenced by this entry. Traversal visits
        shared kernel records once per bound-index scope and ignores literal
        data buffers.
    """
    from quivers.qiec.terms import CaseMotive

    found: set[str] = set()
    pending = [(root, frozenset()) for root in roots]
    seen: set[tuple[int, frozenset[str]]] = set()
    while pending:
        node, bound = pending.pop()
        if isinstance(node, IndexVariable):
            if node.identity is None and node.name not in bound:
                found.add(node.name)
        elif isinstance(node, TypeName):
            info = objects.get(node.name)
            if info is not None and isinstance(info.extent, IndexVariable):
                pending.append((info.extent, bound))
        elif isinstance(node, tuple | list):
            pending.extend((item, bound) for item in node)
        elif isinstance(node, Mapping):
            pending.extend((item, bound) for item in node.values())
        elif isinstance(node, dx.Model):
            key = (id(node), bound)
            if key in seen:
                continue
            seen.add(key)
            if isinstance(node, CaseMotive):
                pending.append(
                    (node.result_type, bound | {binder.name for binder in node.indices})
                )
                continue
            fields = (
                ("type",) if isinstance(node, LiteralValue) else node.__field_specs__
            )
            pending.extend(
                (getattr(node, name), bound)
                for name in fields
                if name not in {"origin", "tag", "identity"}
            )
    return frozenset(found)


def _index_variables_in(terms: Sequence[StaticArgument]) -> frozenset[str]:
    """The names of every index variable a set of static terms mentions.

    Parameters
    ----------
    terms : Sequence[StaticArgument]
        The terms to walk.

    Returns
    -------
    frozenset[str]
        The variable names.
    """
    found: set[str] = set()
    pending: list[StaticArgument] = list(terms)
    while pending:
        term = pending.pop()
        if isinstance(term, TypeApplication):
            pending.extend(term.arguments)
        elif isinstance(term, ShapeIndex):
            pending.extend(term.dimensions)
        elif isinstance(term, IndexVariable):
            # No binder introduces the size of an abstract family.
            if term.size_of is None:
                found.add(term.name)
        elif isinstance(term, AbstractAxisExtent):
            pending.append(term.size)
        elif isinstance(term, IndexSum):
            pending.extend(term.terms)
        elif isinstance(term, IndexProduct):
            pending.extend(term.factors)
    return frozenset(found)


def _bind_extents(
    parameter: TypeExpr, argument: TypeExpr, bindings: dict[str, IndexTerm]
) -> None:
    """Bind the index variables of a parameter type to an argument type's terms.

    Parameters
    ----------
    parameter : TypeExpr
        The declared parameter type, which may mention index variables.
    argument : TypeExpr
        The argument's type, whose corresponding terms are bound.
    bindings : dict[str, IndexTerm]
        The bindings found so far, extended in place; a variable already
        bound keeps its first binding.
    """
    pairs: list[tuple[IndexTerm, IndexTerm]] = []
    pending = [(parameter, argument)]
    while pending:
        expected_type, actual_type = pending.pop()
        if not isinstance(expected_type, TypeApplication) or not isinstance(
            actual_type, TypeApplication
        ):
            continue
        for expected, actual in zip(expected_type.arguments, actual_type.arguments):
            if isinstance(expected, ShapeIndex) and isinstance(actual, ShapeIndex):
                pairs.extend(zip(expected.dimensions, actual.dimensions))
            elif isinstance(expected, TypeApplication | TypeVariable) and isinstance(
                actual, TypeApplication | TypeVariable
            ):
                pending.append((expected, actual))
    # Callee binders and caller dimensions can share a display name while
    # denoting different lexical variables. Freshen only the formal side
    # before applying the shared equation solver.
    names = sorted(_index_variables_in((parameter,)) - bindings.keys())
    occupied = set(_index_variables_in((argument,))) | set(bindings)
    fresh: dict[str, str] = {}
    for name in names:
        candidate = f"__qvr_bind_extent${name}"
        while candidate in occupied:
            candidate += "$"
        occupied.add(candidate)
        fresh[name] = candidate
    formal = StaticSubstitution(
        indices=tuple(
            (
                *bindings.items(),
                *(
                    (name, IndexVariable(name=actual, sort=NAT))
                    for name, actual in fresh.items()
                ),
            )
        )
    )
    pairs = [(substitute_index(left, formal), right) for left, right in pairs]
    closed = [
        (left, int(right.value))
        for left, right in pairs
        if isinstance(right, IndexLiteral) and right.sort == NAT
    ]
    solved = (
        {
            name: IndexLiteral(value=size, sort=NAT)
            for name, size in infer_index_extents(closed).items()
        }
        if closed
        else {}
    )
    # Every successful pass fixes a fresh variable, bounding this loop by
    # the finite formal type rather than any runtime tensor dimension.
    changed = True
    while changed:
        changed = False
        substitution = StaticSubstitution(indices=tuple(solved.items()))
        for dimension, extent in pairs:
            dimension = substitute_index(dimension, substitution)
            for name in sorted(
                _index_variables_in((dimension,))
                & (set(fresh.values()) - solved.keys())
            ):
                solution = solve_extent(
                    dimension, extent, IndexVariable(name=name, sort=NAT)
                )
                if solution is not None:
                    solved[name] = solution
                    changed = True
    substitution = StaticSubstitution(indices=tuple(solved.items()))
    for name, local in fresh.items():
        if local in solved:
            term = substitute_index(solved[local], substitution)
            if not (_index_variables_in((term,)) & set(fresh.values())):
                bindings[name] = term


def _is_entry_point(declaration: ProgramDecl) -> bool:
    """Whether a program elaborates to a computation of its own.

    Parameters
    ----------
    declaration : ProgramDecl
        The program.

    Returns
    -------
    bool
        ``True`` unless the program is a template over morphisms, which
        only its call sites instantiate; scalar parameters make an
        ordinary computation with real or natural parameters, and object
        parameters bind the computation's telescope.
    """
    return declaration.type_params is None or not any(
        isinstance(parameter, MorphismParam) for parameter in declaration.type_params
    )


def _extent(size: int | IndexTerm) -> IndexTerm:
    """An axis extent as an index term.

    Parameters
    ----------
    size : int | IndexTerm
        The extent: a cardinality, or the index variable a program
        template binds for an object parameter.

    Returns
    -------
    IndexTerm
        The literal of the nat sort, or the variable itself.
    """
    if isinstance(size, int):
        return IndexLiteral(value=size, sort=NAT)
    return size


def _size_of(axis: IndexTerm) -> IndexTerm:
    """The number of entries along an axis.

    Parameters
    ----------
    axis : IndexTerm
        A tensor axis, named by a finite type or positional.

    Returns
    -------
    IndexTerm
        The size, with no name.
    """
    return (
        dimension_size(axis)
        if isinstance(axis, AxisExtent | AbstractAxisExtent)
        else axis
    )


def _object_size(size: IndexTerm) -> int | IndexTerm:
    """A size as an object records its extent.

    Parameters
    ----------
    size : IndexTerm
        A term of the nat sort.

    Returns
    -------
    int | IndexTerm
        The number a literal is, or the term itself.
    """
    return int(size.value) if isinstance(size, IndexLiteral) else size


def _mentions_type_binders(type_: TypeExpr, declaration: ProgramDecl) -> bool:
    """Whether a type mentions a ``Type`` binder of a program.

    Parameters
    ----------
    type_ : TypeExpr
        The type.
    declaration : ProgramDecl
        The program whose binders are asked about.

    Returns
    -------
    bool
        Whether substituting the program's ``Type`` binders changes the
        type, that is, whether one of them occurs in it.
    """
    names = tuple(
        binder.name
        for binder in declaration.binders
        if isinstance(binder, QiecTypeBinder)
    )
    if not names:
        return False
    marker = TypeVariable(name="$instantiated")
    substitution = StaticSubstitution(types=tuple((name, marker) for name in names))
    return substitute_type(type_, substitution) != type_


class _ReturnedFactor(QiecModel):
    """A codomain factor and the returned value it receives.

    Parameters
    ----------
    factor
        The factor as written.
    position
        Its position in the codomain, from zero.
    name
        The name holding the value.
    type_
        The value's type.
    component
        For a factor paired with a component of one returned product, the
        component's position; ``None`` when the name is the factor's own.
    """

    factor: ObjectExpr
    position: int
    name: str
    type_: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    component: int | None = None

    @property
    def label(self) -> str:
        """The returned value as a diagnostic quotes it.

        Returns
        -------
        str
            ``'x'``, or ``component i of 'x'`` for a product's component.
        """
        if self.component is None:
            return repr(self.name)
        return f"component {self.component} of {self.name!r}"


def _compared_at_instances(paired: _ReturnedFactor, program: ProgramDecl) -> bool:
    """Whether a returned value is compared only where a program is instantiated.

    A value whose type mentions a ``Type`` binder of the program being
    elaborated has no determined type in it. Its codomain factor can hold it
    at one argument of the binder and not at another, so the comparison
    belongs to each instance (`_compare_instance_codomain`). A factor that is
    itself applied at a static parameter states the type for every instance,
    and is compared in the program.

    Parameters
    ----------
    paired : _ReturnedFactor
        The codomain factor and the value returned at it.
    program : ProgramDecl
        The program being elaborated.

    Returns
    -------
    bool
        True for a value of type ``A`` at ``Real 1`` in a program with the
        parameter ``A : Type``.
    """
    return _mentions_type_binders(paired.type_, program) and not names_static_parameter(
        paired.factor, program
    )


def _element_type(type_: TypeExpr) -> TypeExpr:
    """The element type of a table, or the type itself when it is no table.

    Parameters
    ----------
    type_ : TypeExpr
        A type.

    Returns
    -------
    TypeExpr
        ``T`` for ``T[...]``, ``type_`` otherwise.
    """
    shape = tensor_shape(type_)
    return type_ if shape is None else shape[0]


def _is_builtin_type(type_: TypeExpr) -> bool:
    """Whether a type is a builtin's application.

    Parameters
    ----------
    type_ : TypeExpr
        A type.

    Returns
    -------
    bool
        Whether its constructor is in the ``builtin`` namespace.
    """
    return isinstance(type_, TypeApplication) and type_.constructor.id == (
        TypeId.derive("builtin", type_.constructor.name)
    )


def _mention_written(
    written: QiecStaticArgument,
) -> tuple[str | Mention, ...]:
    """A static argument as the source writes it, each name a mention.

    Parameters
    ----------
    written : QiecStaticArgument
        The argument: a type, an index literal, or an effect written as a
        type.

    Returns
    -------
    tuple[str | Mention, ...]
        The pieces of its source form. The name of a type and of an
        applied constructor is mentioned, so a refusal spells it as its
        scope reaches it; any other form is its text.
    """
    if isinstance(written, QiecTypeName):
        return (mention_name(written.name),)
    if isinstance(written, QiecTypeApplication) and not written.indices:
        pieces: list[str | Mention] = [mention_name(written.constructor)]
        for position, argument in enumerate(written.static_arguments):
            pieces.append(", " if position else "[")
            pieces.extend(_mention_written(argument))
        return (*pieces, "]")
    return (static_argument_to_source(written),)


def _codomain_text(expr: ObjectExpr, value: TypeExpr) -> tuple[str | Mention, ...]:
    """How a diagnostic names a compared codomain factor.

    Parameters
    ----------
    expr : ObjectExpr
        The factor as written.
    value : TypeExpr
        Its value type.

    Returns
    -------
    tuple[str | Mention, ...]
        The pieces of ```D` (`T`)`` for a named object with value type
        ``T`` and for an applied type that stands for another, of ```T```
        otherwise.
    """
    if isinstance(expr, TypeName):
        return ("`", mention_name(expr.name), "` (`", mention_type(value), "`)")
    if isinstance(expr, ObjectOfType):
        written = expr.type_expr
        if not (
            isinstance(written, QiecTypeApplication)
            and isinstance(value, TypeApplication)
            and value.constructor.name == written.constructor
        ):
            return (
                "`",
                *_mention_written(written),
                "` (`",
                mention_type(value),
                "`)",
            )
    return ("`", mention_type(value), "`")


def _codomain_values(info: ObjectInfo, value: TypeExpr) -> tuple[str | Mention, ...]:
    """The values a compared codomain factor holds, for a diagnostic.

    Parameters
    ----------
    info : ObjectInfo
        The factor's shape.
    value : TypeExpr
        Its value type.

    Returns
    -------
    tuple[str | Mention, ...]
        The pieces of: single numbers at width one, vectors whose trailing
        axis has the width over any leading plates otherwise, and the
        declared type's values for an object of a declared type.
    """
    if info.coordinates is None or info.width is None:
        return ("values of `", mention_type(value), "`")
    number = mention_type(info.coordinates)
    width = _extent(info.width)
    if width == IndexLiteral(value=1, sort=NAT):
        return (
            "single numbers (`",
            number,
            "`, or `",
            number,
            "[Fin 1]`, over any plates)",
        )
    return (
        "vectors of ",
        mention_size(width),
        " entries (`",
        mention_type(value),
        "`, over any plates)",
    )


def _fixed_extent(size: int | IndexTerm) -> int | None:
    """An extent as a cardinality, when it has one.

    Parameters
    ----------
    size : int | IndexTerm
        The extent.

    Returns
    -------
    int | None
        The cardinality, or ``None`` for the index variable of a
        template's object parameter, which no call has fixed yet.
    """
    if isinstance(size, int):
        return size
    return (
        int(size.value) if isinstance(size, IndexLiteral) and size.sort == NAT else None
    )


def _axis_name(expr: ObjectExpr) -> str:
    """A readable name for an object expression used as an axis.

    Parameters
    ----------
    expr : ObjectExpr
        The expression.

    Returns
    -------
    str
        The object's name, the factor names joined by ``x``, or the
        constructor's spelling.
    """
    if isinstance(expr, TypeName):
        return expr.name
    if isinstance(expr, ObjectProduct):
        return "x".join(_axis_name(item) for item in expr.components)
    if isinstance(expr, DiscreteConstructor | ContinuousConstructor):
        return f"{expr.constructor}{''.join(expr.args)}"
    if isinstance(expr, ObjectOfType):
        return static_argument_to_source(expr.type_expr)
    return expr.kind


def _index_map_names(step: ObserveStep) -> tuple[str, ...] | None:
    """The names of an observation's index map into its group.

    Parameters
    ----------
    step : ObserveStep
        The step.

    Returns
    -------
    tuple[str, ...] | None
        The single ``via`` name, the product's names, or ``None`` when
        the observation is not grouped.
    """
    if step.via_axes:
        return tuple(step.via_axes)
    if step.via is not None:
        return (step.via,)
    return None


def _product_axis(factors: tuple[PlateAxis, ...]) -> PlateAxis:
    """The flat axis a product grouping plate is indexed by.

    Parameters
    ----------
    factors : tuple[PlateAxis, ...]
        The product's axes, each of literal extent.

    Returns
    -------
    PlateAxis
        The axis named by the factors, of the product of their extents.
    """
    extent = 1
    for factor in factors:
        assert isinstance(factor.size, IndexLiteral)
        extent *= factor.size.value
    return PlateAxis(
        name="x".join(factor.name for factor in factors), size=_extent(extent)
    )


def _marginal_draw(
    step: ProgramStep,
) -> tuple[tuple[LetStep, ...], SampleStep] | None:
    """Identify the outward draw and its pure kernel bindings.

    Parameters
    ----------
    step : ProgramStep
        A possible marginalization block.

    Returns
    -------
    tuple or None
        The local deterministic bindings and terminal draw when its law
        reads the bound latent or a local binding from the block.
    """
    if not isinstance(step, MarginalizeStep) or not step.scope:
        return None
    *prefix, draw = step.scope
    if not isinstance(draw, SampleStep):
        return None
    bindings = tuple(item for item in prefix if isinstance(item, LetStep))
    if len(bindings) != len(prefix):
        return None
    bound = {step.var, *(binding.name for binding in bindings)}
    return (bindings, draw) if bound & _draw_dependencies(draw) else None


def _draw_dependencies(step: SampleStep) -> set[str]:
    """The names a draw step's arguments read.

    Parameters
    ----------
    step : SampleStep
        The step.

    Returns
    -------
    set[str]
        Every bare name, indexed base, and index the arguments mention.
    """
    names: set[str] = set()

    def visit(argument: DrawArg | str | float) -> None:
        """Collect the names one argument reads.

        Parameters
        ----------
        argument : DrawArg | str | float
            The argument.
        """
        if isinstance(argument, DrawArgNamed):
            visit(argument.value)
        elif isinstance(argument, DrawArgName):
            if argument.text not in {"true", "false"}:
                names.add(argument.text)
        elif isinstance(argument, DrawArgIndex):
            names.add(argument.name)
            for index in argument.indices:
                names.update(free_let_names(index))
        elif isinstance(argument, DrawArgValue):
            names.update(free_let_names(argument.value))
        elif isinstance(argument, DrawArgDist | DrawArgList):
            for item in (
                argument.args if isinstance(argument, DrawArgDist) else argument.items
            ):
                visit(item)
        elif isinstance(argument, str) and not _is_number_text(argument):
            base, _, rest = argument.partition("[")
            names.add(base)
            if rest:
                names.update(item.rstrip("]") for item in rest.split("["))

    for argument in step.args or ():
        visit(argument)
    return names


def _step_binders(step: ProgramStep) -> tuple[str, ...]:
    """The names a step binds in its scope.

    Parameters
    ----------
    step : ProgramStep
        The step.

    Returns
    -------
    tuple[str, ...]
        The bound names; empty for a step binding nothing.
    """
    if isinstance(step, SampleStep | ObserveStep):
        return tuple(step.vars)
    if isinstance(step, LetStep | ScoreStep | CallStep):
        return (step.name,)
    if isinstance(step, MarginalizeStep):
        return (step.var,)
    return ()


def _group_projection(factors: tuple[PlateAxis, ...], outer: PlateAxis) -> Value | None:
    """The index projecting a product group's positions onto one factor.

    Parameters
    ----------
    factors : tuple[PlateAxis, ...]
        The product group's axes, row-major, each of literal extent.
    outer : PlateAxis
        The enclosing group's axis.

    Returns
    -------
    Value | None
        A literal ``Int`` tensor over the product's positions naming
        each position's coordinate along the factor that is the outer
        axis; ``None`` when no factor is.
    """
    position = next(
        (index for index, factor in enumerate(factors) if factor.name == outer.name),
        None,
    )
    if position is None:
        return None
    sizes: list[int] = []
    for factor in factors:
        assert isinstance(factor.size, IndexLiteral)
        sizes.append(factor.size.value)
    stride = math.prod(sizes[position + 1 :])
    total = math.prod(sizes)
    entries = tuple(
        LiteralValue(value=(flat // stride) % sizes[position], type=INT)
        for flat in range(total)
    )
    return TensorValue(items=entries, result_type=tensor_type(INT, (_extent(total),)))


def _enclosing_group(scope: _Scope) -> PlateAxis | None:
    """The grouping axis of the nearest grouped marginalization.

    Parameters
    ----------
    scope : _Scope
        The scope.

    Returns
    -------
    PlateAxis | None
        The axis, or ``None`` outside any grouped scope.
    """
    current: _Scope | None = scope
    while current is not None:
        if current.weight_instance_cell[0] is not None:
            return current.group
        current = current.outer
    return None


def _weight_scope(scope: _Scope) -> _Scope | None:
    """The nearest marginalization scope collecting weights.

    Parameters
    ----------
    scope : _Scope
        The scope.

    Returns
    -------
    _Scope | None
        The scope owning a ``Weight`` instance, or ``None`` in the program
        body.
    """
    current: _Scope | None = scope
    while current is not None:
        if current.weight_instance_cell[0] is not None:
            return current
        current = current.outer
    return None


def _binding_order(scope: _Scope, name: str) -> int:
    """Where a name was bound among a scope chain's bindings.

    Parameters
    ----------
    scope : _Scope
        The innermost scope.
    name : str
        The name.

    Returns
    -------
    int
        The binding's position, outermost scope first.
    """
    context = scope.context()
    for position, local in enumerate(context.locals):
        if local.name == name:
            return position
    return len(context.locals)


def _object_expr_info(
    expr: ObjectExpr, table: Mapping[str, ObjectInfo]
) -> ObjectInfo | None:
    """The shape an object expression denotes.

    Parameters
    ----------
    expr : ObjectExpr
        The expression.
    table : Mapping[str, ObjectInfo]
        The objects declared so far.

    Returns
    -------
    ObjectInfo | None
        The shape, or ``None`` for an expression with no static one.
    """
    if isinstance(expr, TypeName):
        if expr.name.isdigit():
            return ObjectInfo(extent=int(expr.name), finite=True)
        return table.get(expr.name)
    if isinstance(expr, ObjectOfType):
        named = type_object(expr)
        if isinstance(named, ObjectExpr):
            return _object_expr_info(named, table)
        return ObjectInfo(declared_type=named, in_header=True)
    if isinstance(expr, DiscreteConstructor):
        if not expr.args:
            return None
        size = _size_argument(expr.args[0], table)
        return None if size is None else ObjectInfo(extent=size, finite=True)
    if isinstance(expr, ContinuousConstructor):
        if not expr.args:
            return None
        sizes = [_size_argument(item, table) for item in expr.args]
        if any(size is None for size in sizes):
            return None
        spec = space_spec(expr.constructor)
        coordinates = (
            None
            if spec is None or spec.coordinates is None
            else TypeApplication(
                constructor=TypeConstructorRef.builtin(spec.coordinates)
            )
        )
        if len(sizes) == 1 and isinstance(sizes[0], IndexVariable):
            return ObjectInfo(
                extent=sizes[0],
                width=sizes[0] if coordinates is not None else None,
                coordinates=coordinates,
            )
        if any(isinstance(size, IndexVariable) for size in sizes):
            return None
        extents = tuple(cast(int, size) for size in sizes)
        width = coordinate_width(expr.constructor, extents)
        if width is not None:
            return ObjectInfo(extent=width, width=width, coordinates=coordinates)
        return ObjectInfo(extent=extents[0])
    if isinstance(expr, ObjectProduct):
        factors = _factors(expr)
        infos = tuple(_object_expr_info(item, table) for item in factors)
        if any(
            item is None or item.extent is None or _fixed_extent(item.extent) is None
            for item in infos
        ):
            return None
        total = 1
        finite = True
        nominal: list[PlateAxis] = []
        typed = True
        for factor, item in zip(factors, infos, strict=True):
            assert item is not None and item.extent is not None
            total *= cast(int, _fixed_extent(item.extent))
            finite = finite and item.finite
            if item.arrow_factors is not None:
                nominal.extend(item.arrow_factors)
            elif isinstance(factor, TypeName) and factor.name in table:
                nominal.append(PlateAxis(name=factor.name, size=_extent(item.extent)))
            else:
                typed = False
        return ObjectInfo(
            extent=total,
            finite=finite,
            arrow_factors=tuple(nominal) if typed and finite else None,
            elements=_product_element_type(infos) if finite else None,
        )
    return None


def _product_element_type(factors: Sequence[ObjectInfo]) -> QiecProductType | None:
    """The type of the elements of a product of finite objects.

    Parameters
    ----------
    factors : Sequence[ObjectInfo]
        The factors' shapes, each of a known extent.

    Returns
    -------
    QiecProductType | None
        One component per factor, a product factor contributing its own:
        the factor's element type, or ``Fin n`` for one given by its size.
        ``None`` when every factor is given by its size, whose product is a
        set of positions too.
    """
    if all(item.elements is None for item in factors):
        return None
    components: list[QiecTypeExpr] = []
    for item in factors:
        if isinstance(item.elements, QiecProductType):
            components.extend(item.elements.components)
        elif item.elements is not None:
            components.append(item.elements)
        else:
            assert item.extent is not None
            size = _fixed_extent(item.extent)
            assert size is not None
            components.append(QiecFinType(extent=QiecIndexLiteral(value=size)))
    return QiecProductType(components=tuple(components))


def _size_argument(
    argument: str, table: Mapping[str, ObjectInfo]
) -> int | IndexTerm | None:
    """Resolve a constructor size argument.

    Parameters
    ----------
    argument : str
        An integer literal or an object name.
    table : Mapping[str, ObjectInfo]
        The objects declared so far.

    Returns
    -------
    int | None
        The size, or ``None`` when the name has no extent.
    """
    if argument.isdigit():
        return int(argument)
    prior = table.get(argument)
    return None if prior is None else prior.extent


def _object_table(statements: Sequence[object]) -> dict[str, ObjectInfo]:
    """The shapes of every object declaration in a module.

    Parameters
    ----------
    statements : Sequence[object]
        The module's statements.

    Returns
    -------
    dict[str, ObjectInfo]
        Name to shape, in declaration order, so a later declaration can
        size itself by an earlier one.
    """
    table: dict[str, ObjectInfo] = {}
    for statement in statements:
        if not isinstance(statement, ObjectDecl):
            continue
        info: ObjectInfo | None = None
        if isinstance(statement.init, TypeEnumSet):
            for name in statement.names:
                table[name] = ObjectInfo(
                    extent=len(statement.init.elements),
                    finite=True,
                    elements=QiecTypeName(name=name),
                )
            continue
        elif isinstance(statement.init, TypeAbstractAlphabet):
            for name in statement.names:
                table[name] = ObjectInfo(
                    extent=IndexVariable(name=name, sort=NAT),
                    finite=True,
                    elements=QiecTypeName(name=name),
                )
            continue
        elif isinstance(statement.init, TypeOfValues):
            info = ObjectInfo(declared_type=statement.init.type_expr)
        elif isinstance(statement.init, TypeFromExpr):
            expr = statement.init.expr
            if isinstance(expr, DiscreteConstructor) and expr.args == ("_",):
                for name in statement.names:
                    table[name] = ObjectInfo(
                        extent=IndexVariable(name=name, sort=NAT), finite=True
                    )
                continue
            info = _object_expr_info(expr, table)
            if (
                info is None
                and isinstance(expr, TypeName)
                and not expr.name.isdigit()
                and expr.name not in table
            ):
                # A name that is no object declared before is a declared
                # type of values, which the elaborator resolves on use.
                info = ObjectInfo(declared_type=QiecTypeName(name=expr.name))
        if info is None:
            continue
        for name in statement.names:
            table[name] = info
    return table


def _origin_at(
    elaborator: _Elaborator,
    path: tuple[str | int, ...],
    role: str,
    node: object | None = None,
) -> SourceOrigin:
    """A source origin at a structural path.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator, for the module name.
    path : tuple[str | int, ...]
        The structural path the identity derives from.
    role : str
        What the position is.
    node : object | None
        The source node whose line and column are recorded.

    Returns
    -------
    SourceOrigin
        The origin.
    """
    return elaborator._origin(
        node if node is not None else elaborator.source.syntax.statements[0], path, role
    )


__all__ = []
