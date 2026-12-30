"""Compiler mixin: program / contraction / define compilation.

Handles bind-step expansion, effect verification, template inlining,
program bodies, contractions, define bindings, and let-expression
compilation.
"""

from __future__ import annotations
import inspect
from abc import abstractmethod
import math
import operator
from collections.abc import (
    Callable,
    Collection,
    Hashable,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from functools import partial
from itertools import product as _cartesian_product
from numbers import Integral, Real as RealNumber
from typing import Literal, TypeVar, cast
from quivers._values import OPAQUE_BY_IDENTITY, OPAQUE_BY_VALUE, ValueModel
from quivers._positions import branch
from quivers._observation import EVENT_OPTIONS, ObservationEvent
import didactic.api as dx
import torch
from torch.distributions.distribution import Distribution as TorchDistribution
from torch.distributions import constraints as _constraints
from quivers.continuous.chain_draws import (
    ChainLawRefused,
    GaussianSequence,
    _finite_evidence,
    finite_path,
)
from quivers.continuous.deterministic import (
    LearnedFunction,
    learned_function_draw_message,
)
from quivers.continuous.family_spec import (
    FAMILY_REGISTRY,
    FamilySpec,
)
from quivers.continuous.morphisms import (
    AnySpace,
    ContinuousMorphism,
    MarginalizedFactor,
    _event_dim,
)
from quivers._independent import independent_ndims, reserved_parameter_axes
from quivers.core.algebras import CompositionRule
from quivers.core.morphisms import Morphism, ObservedMorphism
from quivers.core.signal import _tiled_squared_row_sum
from quivers.dsl._deduction_outcomes import NATIVE_DEDUCTION_CALLS
from quivers.dsl._grouping_plates import (
    grouping_factors,
    identity_refusal,
    nominal_factors,
    object_text,
    reads_by_identity,
)
from quivers.dsl.latent_weights import latent_kernel_draw_refusal, latent_weight_layout
from quivers.dsl.program_elaboration import (
    ENUMERATE_JOINT_HANDLER,
    LEARNED_KERNEL_FAMILIES,
    _axis_name,
    _bound_names,
    _marginal_draw,
)

from quivers.continuous.inline import (
    MixedInlineDistribution,
    UnsizedParameterError,
    get_inline_param_names,
    literal_dtype_for,
    make_inline_distribution,
)
from quivers.continuous.literal_precision import run_literal_dtype
from quivers.continuous.plate import PlateDraw, VectorisedObserve
from quivers.continuous.program_steps import (
    Call,
    Draw,
    Indexed,
    Let,
    Observe,
    ResponseLaw,
    Scan,
    Score,
    Step,
    RunConditions,
    StepArgument,
    StepFunction,
    UnitFactorization,
    UnitRows,
    mappable,
    mapping_of,
    reading,
    reads_of,
)
from quivers.continuous.programs import MonadicProgram, _lookup_arg
from quivers.continuous._complex import hermitian_positive_definite
from quivers.effects.checked_program import CheckedProgram
from quivers.continuous.param_source import (
    AttentionSource,
    IdentitySource,
    ParamSource,
    attention_draw_message,
)
from quivers.continuous.spaces import (
    CholeskyFactor,
    ContinuousSpace,
    Covariance,
    HermitianCovariance,
    Euclidean,
    LowerTriangular,
    PositiveReals,
    ProductSpace,
    OpenSimplex,
    Simplex,
    UnitInterval,
)
from quivers.core.objects import FinSet, ProductSet, SetObject, ValueSet
from quivers.core.wiring import EinsumWiring
from quivers.dsl.modules.sites import ShareError, SiteTies, site_ties
from quivers.dsl.program_templates import (
    TemplateBindings,
    instantiate_tied,
    static_argument_source,
    static_program_parameters,
)
from quivers.dsl.static_arguments import rename_template_statics, static_as_index
from quivers.dsl.ast_nodes.qiec import (
    QiecIndexApplication,
    QiecIndexExpr,
    QiecIndexLiteral,
    QiecIndexName,
    QiecShapeIndex,
    QiecStaticArgument,
    QiecTypeApplication,
)
from quivers.dsl.ast_nodes.axes import (
    LetExprReduction,
    LetExprTabulation,
    QiecFinType,
    QiecTensorType,
)
from quivers.dsl.ast_nodes import (
    DiscreteConstructor,
    AxisSpec,
    BindStep,
    ContractionDecl,
    ContractionInput,
    DrawArg,
    DrawArgDist,
    DrawArgIndex,
    DrawArgList,
    DrawArgName,
    DrawArgNamed,
    DrawArgScalar,
    DrawArgValue,
    DrawStep,
    Expr,
    ExprIdent,
    ExprMorphismCall,
    ExprTransCompose,
    DefineDecl,
    GroupedBodyObserveStep,
    GroupedLatentInitStep,
    GroupedObserveEntry,
    LetExprBinOp,
    LetExprBool,
    LetExprCaseValue,
    LetExprCall,
    LetExprIndex,
    LetExprLambda,
    LetExprFactor,
    LetExprList,
    LetFactorCase,
    LetExprLiteral,
    LetExprImaginary,
    LetExprInjection,
    LetExprMethodCall,
    LetExprProjection,
    LetExprNode,
    LetExprRecord,
    LetExprString,
    LetExprTuple,
    LetExprUnaryOp,
    LetExprUnit,
    LetExprVar,
    LetStep,
    CallStep,
    ScoreStep,
    MarginalizeStep,
    Module,
    GroupedMarginalizeStep,
    MorphismParam,
    MorphismDecl,
    ObjectParam,
    ObserveStep,
    PlateDrawStep,
    ProgramDecl,
    ProgramStep,
    QiecAnnotatedValue,
    QiecConstructorValue,
    QiecIndexBinder,
    QiecTypeExpr,
    QiecTypeName,
    QiecValueParameter,
    SampleStep,
    ScalarParam,
    ObjectExpr,
    TypeName,
    ObjectProduct,
    VectorisedObserveStep,
    OptionName,
    OptionNumber,
)
from quivers.dsl.draw_args import bind_family_arguments
from quivers.dsl.compiler._options import (
    check_option_keys,
    find_option,
    get_option_name,
    get_option_name_list,
    get_option_string,
    get_program_effects,
    get_program_posterior_model,
)
from quivers.dsl.compiler._deduction_terms import (
    LET_BOUND_VARIABLES_KEY,
    LET_BINDERS_KEY,
    LET_CONSTRUCTORS_KEY,
    LET_INTERNAL_KEYS,
    LET_FAMILIES_KEY,
    atom_term,
    variable_term,
    substitute,
)
from quivers.dsl.compiler._call_lowering import (
    names_elements,
    draws_a_law,
    parameter_law_refusal,
    has_structural_lets,
    FirstOrderForms,
    lower_calls,
)
from quivers.transpile._pure_calls import (
    LOG_PROB_CALL,
    LOG_MASS_CALL,
    DISTRIBUTION_CALL,
    CONDITIONAL_CALL,
    APPLY_CALL,
    INDEX_FOLD_CALL,
    LOOP_CALL,
    VALUE_CALL,
    FUNCTION_CALL,
    DATA_CALL,
    DataValue,
    data_operands,
)
from quivers.dsl.compiler.sugar import desugar_step
from quivers.dsl.ast_nodes.program_steps import plain_indices
from quivers.dsl.draw_value_calls import (
    applied_argument,
    hoist_value_calls,
    is_value_call,
)
from quivers.dsl.composite_lets import (
    expand_program_scans,
    ScanCall,
    is_learned_scan_init,
    positions_let_call,
    refuse_standalone_cell,
    scan_let_call,
)
from quivers.dsl.emit import let_expr_to_source
from quivers.dsl.let_expr_traversal import (
    call_binding_name,
    positional_application,
    let_expr_children,
    free_let_callees,
    free_let_names,
    map_let_expr,
    substitute_let_expr,
    walk_let_expr,
)
from quivers.dsl.compiler._axis_layouts import (
    LawArgument,
    law_arguments,
    static_extents,
)
from quivers.dsl.compiler._chain_cells import (
    ChainCell,
    GaussianQuantities,
    chain_row,
    lower_chain_cell,
)
from quivers.dsl.compiler.gaussian_chains import (
    CompiledGaussianTerm,
    CompiledObservation,
    GaussianChainProgram,
)
from quivers.dsl.compiler.gaussian_chains import draw_response as gaussian_draw_response
from quivers.dsl.compiler.gaussian_chains import log_marginal as gaussian_log_marginal
from quivers.dsl.compiler.gaussian_chains import (
    refuse_marginal as gaussian_refuse_marginal,
)
from quivers.dsl.compiler.gaussian_chains import varies as gaussian_varies
from quivers.dsl.markov_chains import (
    affine_functions,
    chain_cells,
    ChainStart,
    chain_messages,
    chain_quantity,
    gaussian_chain,
    gaussian_row,
    markov_cell,
    module_computations,
)
from quivers.dsl.step_resolution import (
    StepResolutionError,
    _expr_ident_names,
    morphism_table,
    build_let_table,
    prior_draw_refusal,
    resolve_step_dist,
)
from quivers.dsl.family_schemas import FAMILY_ALIASES, PARAMETER_ALIASES
from quivers.dsl.pure_builtins import EAGER_BUILTINS, PURE_BUILTINS, STRING_PRIMITIVES
from quivers.dsl.kernel_options import literal_option
from quivers._traced import opaque_call
from quivers.qiec._distribution_axes import native_event_rank
from quivers.qiec.kernel_functions import CapturingFunction, StructureValue
from quivers.qiec.kernel_application import bound_kernel
from quivers.qiec.loops import (
    CompiledValue,
    LoopRefused,
    compiled_loop_text,
    compiled_value_text,
)
from quivers.qiec.kernels import TENSOR_KERNELS
from quivers.qiec.tensor_kernels import KernelAbort
from quivers.program import Program
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import (
    NamedComputation,
    QiecModule,
    ProgramParameter,
    ProgramEntry,
    NAT,
    PlateAxis,
    PlateShape,
    StaticSubstitution,
    instantiate_telescope,
    substitute_computation,
    substitute_plate,
    substitute_static,
    substitute_type,
    substitute_value,
)
from quivers.qiec._models import QiecModel
from quivers.qiec.elimination import nodes
from quivers.qiec.numbers import NumberDomain
from quivers.qiec.primitives import IMPLEMENTATIONS
from quivers.qiec.canonical import tensor_shape
from quivers.qiec.terms import Call as CheckedCall, Computation, Local
from quivers.qiec.terms import (
    Handle,
    DistributionValue,
    EffectRequest,
    LogDensity,
    SiteValue,
    Value,
    Var,
)
from quivers.qiec.terms import ConstructorValue as CheckedConstructor
from quivers._values import HeldValue
from quivers.qiec.evaluator import RuntimeConstructor, RuntimeInjection
from quivers.qiec.serialization import dumps as dump_term, loads as load_term
from quivers.qiec.chain_messages import GaussianMessages
from quivers.qiec.families import FAMILIES, DistributionFamily
from quivers.family_catalog import FamilyCatalog
from quivers.qiec.types import INT, REAL, IndexLiteral, TypeExpr
from quivers.stochastic.agenda import DeductionSystem
from quivers.structural.decoder import Decoder, decoder_draw_message
from quivers.structural.encoder import Encoder, encoder_draw_message
from quivers.continuous.kalman import SpreadForm
from quivers.dsl.compiler._marginal_blocks import (
    BlockEntry,
    EnumeratedBlock,
    EnumeratedObservation,
    GroupedBlock,
    GroupedObservation,
    Reduction,
    _observation_parameter,
    _variable_event_ranks,
    group_projection,
)
from quivers.dsl.compiler._prelude import (
    CompileError,
    ProgramGapError,
    _CompiledContraction,
    _ALGEBRA_REGISTRY,
    _get_family_registry,
    _numel_shape,
)
from quivers.qiec.names import target_identifier
from quivers.continuous.inline import _raw_distribution_value
from quivers.continuous._measure_queries import log_mass


def _arg_names(args: tuple) -> tuple[str, ...]:
    """The environment names a tuple of draw arguments reads.

    Parameters
    ----------
    args : tuple[DrawArgName | DrawArgIndex | Indexed | str, ...]
        The arguments as the compiler carries them, in source form or
        as step arguments.

    Returns
    -------
    tuple[str, ...]
        The referenced names, an indexed reference's indices included;
        a scalar literal reads nothing.
    """
    names: list[str] = []
    for arg in args:
        if isinstance(arg, DrawArgNamed):
            names.extend(_arg_names((arg.value,)))
        elif isinstance(arg, DrawArgDist):
            names.extend(_arg_names(arg.args))
        elif isinstance(arg, DrawArgList):
            names.extend(_arg_names(arg.items))
        elif isinstance(arg, str):
            names.append(arg)
        elif isinstance(arg, Indexed):
            names.append(arg.name)
            names.extend(arg.indices)
        elif isinstance(arg, DrawArgIndex):
            names.append(arg.name)
            for index in arg.indices:
                names.extend(free_let_names(index))
        elif isinstance(arg, DrawArgName):
            names.append(arg.text)
        elif isinstance(arg, DrawArgValue):
            names.extend(free_let_names(arg.value))
    return tuple(names)


def _literal_extents(axes: tuple[PlateAxis, ...]) -> tuple[int, ...] | None:
    """The extents of plate axes whose sizes are integer literals.

    Parameters
    ----------
    axes : tuple[PlateAxis, ...]
        The axes.

    Returns
    -------
    tuple[int, ...] | None
        Each axis's extent, or ``None`` when one is not a literal.
    """
    extents: list[int] = []
    for axis in axes:
        size = axis.size
        if not isinstance(size, IndexLiteral) or not isinstance(size.value, int):
            return None
        extents.append(size.value)
    return tuple(extents)


def _plated(family: ContinuousMorphism, batch: tuple[int, ...]) -> ContinuousMorphism:
    """A family drawn once per element of a plate's batch axes.

    Parameters
    ----------
    family : ContinuousMorphism
        The family of one element's variate.
    batch : tuple[int, ...]
        The batch axes' extents, outermost first; empty for one draw.

    Returns
    -------
    ContinuousMorphism
        The family itself when the batch is empty, else a `PlateDraw`
        whose value holds the batch axes before the variate's.
    """
    if not batch:
        return family
    return PlateDraw(math.prod(batch), family, domain=family.domain, index_shape=batch)


def _argument_prefix(step: SampleStep | ObserveStep | MarginalizeStep) -> str:
    """The prefix of the names of a draw's hoisted arguments.

    It holds the name the draw binds, which one program binds once. A program
    drawn in place binds each of its names under the draw's own, so each
    instance of a draw has its own prefix.

    Parameters
    ----------
    step : SampleStep | ObserveStep | MarginalizeStep
        The draw.

    Returns
    -------
    str
        The prefix, a function of the draw alone. Its ``$`` is in no name a
        source can write.
    """
    bound = step.var if isinstance(step, MarginalizeStep) else step.vars[0]
    return f"__draw_argument${bound}$"


def _hoist_value_calls(steps: tuple[ProgramStep, ...]) -> tuple[ProgramStep, ...]:
    """Bind the value calls in each draw's arguments to lets before the draw.

    A draw argument such as ``loc=[complex(0.0, 1.0), complex(1.0, 0.0)]``
    holds calls of pure builtins, which the inline families read only as
    let-bound values; each such argument becomes a let step named for its
    draw (`_argument_prefix`), and the draw reads that name.

    Parameters
    ----------
    steps : tuple[ProgramStep, ...]
        The program's surface steps.

    Returns
    -------
    tuple[ProgramStep, ...]
        The steps, with each draw preceded by the lets of its hoisted
        arguments.
    """
    out: list[ProgramStep] = []
    for step in steps:
        if isinstance(step, SampleStep | ObserveStep | MarginalizeStep):
            lets, step = hoist_value_calls(step, _argument_prefix(step))
            out.extend(lets)
        out.append(step)
    return tuple(out)


def _hoisted_arguments(
    steps: tuple[ProgramStep, ...],
) -> Iterator[tuple[str, str, tuple[str | int, ...]]]:
    """The place in a draw's law of the argument each generated let holds.

    Parameters
    ----------
    steps : tuple[ProgramStep, ...]
        The program's surface steps, whose marginalization scopes are read
        too.

    Yields
    ------
    tuple[str, str, tuple[str | int, ...]]
        The let's name, the name the draw binds, and the path from the law
        to the argument: a parameter's name at each distribution and a
        position in each list. A positional argument, which a morphism or
        a program takes and a family does not, has none. The path starts at
        the measure when the draw writes its ``Normalize``.
    """

    def places(
        argument: DrawArg, path: tuple[str | int, ...], names: set[str]
    ) -> Iterator[tuple[str, tuple[str | int, ...]]]:
        """Each generated name within an argument at a path, and its path."""
        if isinstance(argument, DrawArgNamed):
            yield from places(argument.value, (*path, argument.parameter), names)
        elif isinstance(argument, DrawArgName):
            if path and argument.text in names:
                yield argument.text, path
        elif isinstance(argument, DrawArgDist):
            for item in argument.args:
                if isinstance(item, DrawArgNamed):
                    yield from places(item, path, names)
        elif isinstance(argument, DrawArgList) and path:
            for position, item in enumerate(argument.items):
                yield from places(item, (*path, position), names)

    for step in steps:
        if not isinstance(step, SampleStep | ObserveStep | MarginalizeStep):
            continue
        lets, drawn = hoist_value_calls(step, _argument_prefix(step))
        names = {item.name for item in lets}
        bound = step.var if isinstance(step, MarginalizeStep) else step.vars[0]
        written = drawn.morphism == "Normalize"
        for argument in drawn.args or ():
            for name, path in places(argument, (), names):
                yield name, bound, path[1:] if written else path
        if isinstance(step, MarginalizeStep):
            yield from _hoisted_arguments(step.scope)


def _checked_laws(
    parts: tuple[tuple[Local, ...] | Computation, ...],
) -> dict[str, tuple[DistributionValue, ...]]:
    """The law of each draw, by the draw's name.

    Parameters
    ----------
    parts : tuple[tuple[Local, ...] | Computation, ...]
        Parameter lists and bodies, trees of checked terms.

    Returns
    -------
    dict[str, tuple[DistributionValue, ...]]
        Each site's or observed datum's laws, one for each term that draws
        or scores it.
    """
    found: dict[str, tuple[DistributionValue, ...]] = {}
    for node in nodes(parts):
        if isinstance(node, LogDensity):
            law, drawn = node.sampleable, node.value
            name = drawn.local.name if isinstance(drawn, Var) else None
        elif isinstance(node, EffectRequest) and len(node.arguments) >= 2:
            site, law = node.arguments[:2]
            name = site.label if isinstance(site, SiteValue) else None
        else:
            continue
        if name is None or not isinstance(law, DistributionValue):
            continue
        found[name] = (*found.get(name, ()), law)
    return found


def _hoisted_argument_extents(
    steps: tuple[ProgramStep, ...],
    parts: tuple[tuple[Local, ...] | Computation, ...],
) -> dict[str, tuple[int, ...]]:
    """The extents of the computed draw arguments generated lets hold.

    Parameters
    ----------
    steps : tuple[ProgramStep, ...]
        The surface steps, their draws' arguments as written.
    parts : tuple[tuple[Local, ...] | Computation, ...]
        The checked parameter lists and bodies the steps elaborate to.

    Returns
    -------
    dict[str, tuple[int, ...]]
        The extents of each checked draw's argument, by the name of the let
        `_hoist_value_calls` binds it to. A name is absent when the
        checked draws leave its extents open or disagree on them.
    """
    hoisted = tuple(_hoisted_arguments(steps))
    laws = _checked_laws(parts) if hoisted else {}
    extents: dict[str, tuple[int, ...]] = {}
    arguments = {
        bound: [dict(law_arguments(law)) for law in laws.get(bound, ())]
        for bound in {bound for _, bound, _ in hoisted}
    }
    for name, bound, path in hoisted:
        shapes = {
            None if path not in held else held[path].shape for held in arguments[bound]
        }
        shape = shapes.pop() if len(shapes) == 1 else None
        if shape is not None:
            extents[name] = shape
    return extents


def _per_row_parameters(
    family: str,
    args: tuple,
    parameter_names: tuple[str, ...] | list[str],
    value_extents: Mapping[str, tuple[int, ...]],
    rows: int,
    families: FamilyCatalog | None = None,
    reserved: int = 0,
) -> frozenset[str]:
    """The bindings a plated observe reads one entry of per row.

    ``observe y : Row <- Normal(loc=z, ...)`` with ``z`` one vector over
    ``Row`` scores row ``i`` at ``z[i]``: a binding of exactly the
    plate's rows filling a rank-0 parameter holds one value per row,
    not a vector every row reads whole. Inside ``Independent`` the axes
    its count takes are the base law's own, so a vector it takes is read
    whole at every row.

    Parameters
    ----------
    family : str
        The inline family's name.
    args : tuple
        The draw's arguments, positional or named.
    parameter_names : tuple[str, ...] | list[str]
        The family's parameters in positional order.
    value_extents : Mapping[str, tuple[int, ...]]
        The checked extents of the program's bindings.
    rows : int
        The plate's rows.
    families : FamilyCatalog | None
        The families in scope; the built-in ones by default.
    reserved : int
        The trailing axes the enclosing ``Independent`` laws take.

    Returns
    -------
    frozenset[str]
        The names of the bindings read at each row.
    """
    record = (families if families is not None else FAMILIES).get(family)
    if family == "Independent":
        for parameter, value in bind_family_arguments(family, args, parameter_names):
            if parameter == "reinterpreted_batch_ndims" and isinstance(
                value, DrawArgScalar
            ):
                reserved += independent_ndims(value.value)
    found: set[str] = set()
    for position, arg in enumerate(args):
        if isinstance(arg, DrawArgNamed):
            parameter: str | None = arg.parameter
            value = arg.value
        else:
            parameter = (
                parameter_names[position] if position < len(parameter_names) else None
            )
            value = arg
        # Constructors retain the same declared plate in their scalar leaves.
        # Inspect each leaf's semantic parameter rank; vector/matrix event
        # parameters must remain whole even when their extent equals rows.
        nested = value.items if isinstance(value, DrawArgList) else (value,)
        for component in nested:
            if isinstance(component, DrawArgDist):
                found.update(
                    _per_row_parameters(
                        component.family,
                        component.args,
                        get_inline_param_names(component.family, families) or (),
                        value_extents,
                        rows,
                        families,
                        reserved,
                    )
                )
        if (
            record is None
            or parameter is None
            or parameter not in record.parameter_names
            or record.parameter(parameter).rank != 0
            or not isinstance(value, DrawArgName)
            or tuple(value_extents.get(value.text, ())) != (rows,)
            or not reserved_parameter_axes((rows,), 0, 1, reserved)[0]
        ):
            continue
        found.add(value.text)
    return frozenset(found)


def _let_expr_reads(node: LetExprNode) -> frozenset[str]:
    """The names a let expression reads from its environment.

    Parameters
    ----------
    node : LetExprNode
        The expression.

    Returns
    -------
    frozenset[str]
        Every variable the expression references outside a binder of
        its own (a lambda's parameter, a factor's index variables). A
        name that resolves elsewhere (a deduction, a built-in) may be
        included; the encoding passes only the names bound in the
        program.
    """
    return frozenset(free_let_names(node))


def _checked_real_space(name: str, type_: TypeExpr, per_row: bool) -> Euclidean | None:
    """The Euclidean space a checked real-valued datum occupies.

    Parameters
    ----------
    name : str
        The datum's name.
    type_ : TypeExpr
        Its checked type.
    per_row : bool
        Whether the datum holds one value per row of a plate, along its
        leading extent.

    Returns
    -------
    Euclidean | None
        One coordinate for ``Real``; for a ``Real`` tensor of fixed
        extents its entries, as rows of its leading extent when it
        ranges over a plate. ``None`` for any other element type or an
        extent no literal fixes.
    """
    split = tensor_shape(type_)
    element, dimensions = (type_, ()) if split is None else split
    if element != REAL:
        return None
    extents: list[int] = []
    for dimension in dimensions:
        if not isinstance(dimension, IndexLiteral) or not isinstance(
            dimension.value, int
        ):
            return None
        extents.append(dimension.value)
    if not extents:
        return Euclidean(name=f"_{name}", dim=1)
    total = math.prod(extents)
    return Euclidean(
        name=f"_{name}", dim=total, plate_rows=extents[0] if per_row else None
    )


def _checked_local_extents(
    parts: tuple[tuple[Local, ...] | Computation, ...],
) -> dict[str, tuple[int, ...]]:
    """The extents of every value checked computations bind by name.

    The parameters given and every local the bodies bind (each site's
    draw and each let) are read off their checked types. A name bound at
    two different types, or at an extent no literal fixes, is left out,
    so no width is read for it.

    Parameters
    ----------
    parts : tuple[tuple[Local, ...] | Computation, ...]
        Parameter lists and bodies, trees of checked terms.

    Returns
    -------
    dict[str, tuple[int, ...]]
        Each name's extents, outermost first.
    """
    types: dict[str, set[TypeExpr]] = {}
    seen: set[int] = set()
    pending: list[Hashable] = [*parts]
    while pending:
        node = pending.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, Local):
            types.setdefault(node.name, set()).add(node.type)
        elif isinstance(node, tuple | list):
            pending.extend(node)
        elif isinstance(node, QiecModel):
            pending.extend(getattr(node, name) for name in type(node).__field_specs__)
    extents: dict[str, tuple[int, ...]] = {}
    for name, bound in types.items():
        if len(bound) != 1:
            continue
        static = static_extents(next(iter(bound)))
        if static is not None:
            extents[name] = static
    return extents


def _program_helpers(
    module: QiecModule, body: Computation
) -> tuple[tuple[Local, ...] | Computation, ...]:
    """The parameters and bodies of the computations a program's elaboration calls.

    Elaborating a program generates computations its body calls: a
    ``marginalize`` block's helper, whose lets and draws are the block's,
    a scan's step and recursion, and the cell a step runs. Each has an
    origin under the ``programs`` path, unlike a ``define`` the program
    calls, and a program drawn from another is inlined rather than
    called. Each such computation the body calls, and each one those call
    in turn, is instantiated once per static instantiation, at the call's
    static arguments, so its locals are typed in the program's extents.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    body : Computation
        The program's checked body.

    Returns
    -------
    tuple[tuple[Local, ...] | Computation, ...]
        Each called computation's instantiated parameters and body, in the
        order they are reached.
    """
    by_id = {computation.id: computation for computation in module.computations}
    parts: list[tuple[Local, ...] | Computation] = []
    seen: set[int] = set()
    instantiated: set[Hashable] = set()
    pending: list[Hashable] = [body]
    while pending:
        node = pending.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, tuple | list):
            pending.extend(node)
            continue
        if not isinstance(node, QiecModel):
            continue
        if isinstance(node, CheckedCall):
            helper = by_id.get(node.callee)
            instance = (node.callee, node.static_arguments)
            if (
                helper is not None
                and helper.origin.structural_path[:1] == ("programs",)
                and instance not in instantiated
            ):
                instantiated.add(instance)
                substitution = instantiate_telescope(
                    helper.telescope, node.static_arguments
                )
                parameters = tuple(
                    local.with_(type=substitute_type(local.type, substitution))
                    for local in helper.parameters
                )
                helper_body = substitute_computation(helper.body, substitution)
                parts.extend((parameters, helper_body))
                pending.append(helper_body)
        pending.extend(getattr(node, name) for name in type(node).__field_specs__)
    return tuple(parts)


def _space_rows(space: AnySpace | None) -> tuple[int | None, int] | None:
    """A parameter space as plate rows and per-row width.

    Parameters
    ----------
    space : AnySpace | None
        The space.

    Returns
    -------
    tuple[int | None, int] | None
        The plate rows (``None`` for a value shared by every row) and
        the width of one row; ``None`` for a space with no Euclidean
        reading.
    """
    if isinstance(space, Euclidean):
        return (space.plate_rows, space.row_width)
    if isinstance(space, ContinuousSpace) and not isinstance(space, ProductSpace):
        dim = getattr(space, "dim", None)
        if isinstance(dim, int) and len(space.event_shape) <= 1:
            return (None, dim)
    return None


#: Builtins that apply entrywise, so their result has the shape of
#: their argument.
_ENTRYWISE_BUILTINS = frozenset(
    {
        "abs",
        "exp",
        "expm1",
        "int",
        "log",
        "log1p",
        "neg",
        "real",
        "reciprocal",
        "relu",
        "rsqrt",
        "sigmoid",
        "softplus",
        "sqrt",
        "square",
        "tanh",
    }
)


def _let_space(
    expr: LetExprNode,
    bound: Mapping[str, AnySpace | None],
    known: Mapping[str, AnySpace],
    functions: Mapping[str, int],
) -> Euclidean | None:
    """The space an entrywise let expression's value occupies.

    A variable, a number, and entrywise arithmetic and builtins over
    them have the broadcast shape of their operands: a value shared by
    every row broadcasts against one plated over rows, and a single
    coordinate against several.

    Parameters
    ----------
    expr : LetExprNode
        The expression.
    bound : Mapping[str, AnySpace | None]
        The spaces of the names bound in the body.
    known : Mapping[str, AnySpace]
        The spaces of host data and of earlier lets.
    functions : Mapping[str, int]
        The codomain width of each learned function by name; a call of
        one has that width per row of its arguments.

    Returns
    -------
    Euclidean | None
        The broadcast space; ``None`` for any other expression or an
        operand whose space is unknown or whose shape does not
        broadcast.
    """

    def shape(node: LetExprNode) -> tuple[int | None, int] | None:
        """The plate rows and per-row width of a let expression's value.

        Parameters
        ----------
        node : LetExprNode
            The expression.

        Returns
        -------
        tuple[int | None, int] | None
            The rows (``None`` for a value shared by every row) and the
            width of one row, or ``None`` when they cannot be read.
        """
        if isinstance(node, LetExprLiteral | LetExprImaginary):
            return (None, 1)
        if isinstance(node, LetExprVar):
            space = bound.get(node.name)
            return _space_rows(space if space is not None else known.get(node.name))
        if isinstance(node, LetExprUnaryOp) and node.op == "-":
            return shape(node.operand)
        if isinstance(node, LetExprBinOp) and node.op in ("+", "-", "*", "/"):
            left, right = shape(node.left), shape(node.right)
            if left is None or right is None:
                return None
            if left[0] is not None and right[0] is not None and left[0] != right[0]:
                return None
            if left[1] != right[1] and 1 not in (left[1], right[1]):
                return None
            return (
                left[0] if left[0] is not None else right[0],
                max(left[1], right[1]),
            )
        if (
            isinstance(node, LetExprCall)
            and not node.arg_names
            and node.func in _ENTRYWISE_BUILTINS
            and len(node.args) == 1
        ):
            return shape(node.args[0])
        if (
            isinstance(node, LetExprCall)
            and not node.arg_names
            and node.func in functions
        ):
            # A network maps each row of its arguments: its value has
            # their plate rows, if any, and its codomain's width.
            rows: int | None = None
            for argument in node.args:
                found = shape(argument)
                if found is not None and found[0] is not None:
                    rows = found[0]
            return (rows, functions[node.func])
        return None

    found = shape(expr)
    if found is None:
        return None
    rows, width = found
    return Euclidean(
        name="_let",
        dim=width if rows is None else rows * width,
        plate_rows=rows,
    )


def _first_call_step(steps: tuple[ProgramStep, ...]) -> CallStep | None:
    """The first step of a body that calls a named computation.

    Parameters
    ----------
    steps : tuple[ProgramStep, ...]
        The body, whose marginalization scopes are searched too.

    Returns
    -------
    CallStep | None
        The first `CallStep` at any depth, or ``None``.
    """
    for step in steps:
        if isinstance(step, CallStep):
            return step
        if isinstance(step, MarginalizeStep):
            found = _first_call_step(step.scope)
            if found is not None:
                return found
    return None


def _names_in(steps: tuple[ProgramStep, ...]) -> set[str]:
    """Every name a program's steps bind or read.

    Parameters
    ----------
    steps : tuple[ProgramStep, ...]
        The steps.

    Returns
    -------
    set[str]
        The names: every bound variable and every variable an
        expression reads, host data included.
    """
    found: set[str] = set()

    def visit(node: dx.Model | tuple[dx.Model | str, ...]) -> None:
        if isinstance(node, LetExprVar):
            found.add(node.name)
        if isinstance(node, tuple):
            for item in node:
                if not isinstance(item, str):
                    visit(item)
            return
        specs = getattr(type(node), "__field_specs__", None)
        if specs is None:
            return
        for field_name in specs:
            value = getattr(node, field_name, None)
            if field_name in ("name", "var") and isinstance(value, str):
                found.add(value)
            elif field_name == "vars" and isinstance(value, tuple):
                found.update(item for item in value if isinstance(item, str))
            elif isinstance(value, tuple) or hasattr(type(value), "__field_specs__"):
                visit(value)

    visit(steps)
    return found


def _fresh_name(base: str, occupied: set[str]) -> str:
    """A name not in ``occupied``, which it joins.

    Parameters
    ----------
    base : str
        The preferred name.
    occupied : set[str]
        The names in use.

    Returns
    -------
    str
        ``base``, or ``base`` with a numeric suffix.
    """
    candidate = base.lstrip("_") or "arg"
    suffix = 0
    while candidate in occupied:
        suffix += 1
        candidate = f"{base.lstrip('_') or 'arg'}_{suffix}"
    occupied.add(candidate)
    return candidate


def _hoist_computation_calls(
    steps: tuple[ProgramStep, ...], computations: frozenset[str]
) -> tuple[ProgramStep, ...]:
    """Bind each computation call inside a value expression as a step.

    A call ``f(a, b)`` written inside the expression of a ``let`` or
    ``score`` step or an argument of a draw, where ``f`` names a computation of the checked module
    and no builtin, family or name the program binds earlier, becomes the
    step ``let fresh <- f(a, b)`` before it, innermost first, and the
    expression reads ``fresh``: the form the checked elaboration gives the
    same expression, which the call lowering then reads as it reads a
    written call step. A call under a ``factor`` or lambda binder may read
    the bound names, so its expression is left as written.

    Parameters
    ----------
    steps : tuple[ProgramStep, ...]
        The body, whose marginalization scopes are searched too.
    computations : frozenset[str]
        The names of the checked module's computations.

    Returns
    -------
    tuple[ProgramStep, ...]
        The body with every such call bound by a step of its own.
    """
    occupied = _names_in(steps)

    def visit(
        body: tuple[ProgramStep, ...], bound: frozenset[str]
    ) -> tuple[ProgramStep, ...]:
        local = set(bound)
        out: list[ProgramStep] = []

        def hoisted(node: LetExprNode) -> bool:
            call = positional_application(node)
            return (
                call is not None
                and call.callee in computations
                and call.callee not in local
                and call.callee not in PURE_BUILTINS
                and call.callee not in FAMILIES
            )

        def hoist(node: LetExprNode) -> LetExprNode:
            call = positional_application(node)
            if call is None or not hoisted(node):
                return node
            name = call_binding_name(call, occupied)
            occupied.add(name)
            out.append(CallStep(name=name, call=call, line=call.line, col=call.col))
            return LetExprVar(name=name, line=call.line, col=call.col)

        def bind_calls(value: LetExprNode) -> LetExprNode:
            if any(
                hoisted(item)
                for binder in walk_let_expr(value)
                if isinstance(binder, LetExprFactor | LetExprLambda)
                for item in walk_let_expr(binder)
            ):
                return value
            return map_let_expr(value, hoist)

        def applies(name: str) -> bool:
            return name not in FAMILIES and (name in computations or name in local)

        def bind_argument(argument: DrawArg) -> DrawArg:
            if isinstance(argument, DrawArgNamed):
                return argument.with_(value=bind_argument(argument.value))
            if isinstance(argument, DrawArgList):
                return argument.with_(items=tuple(map(bind_argument, argument.items)))
            if isinstance(argument, DrawArgDist):
                return argument.with_(args=tuple(map(bind_argument, argument.args)))
            if isinstance(argument, DrawArgValue):
                return argument.with_(value=bind_calls(argument.value))
            return argument

        for step in body:
            if (
                isinstance(step, SampleStep | ObserveStep | MarginalizeStep)
                and step.args
            ):
                step = step.with_(
                    args=tuple(
                        bind_argument(applied_argument(argument, applies))
                        for argument in step.args
                    )
                )
            if isinstance(step, MarginalizeStep):
                step = step.with_(
                    scope=visit(step.scope, frozenset(local | {step.var}))
                )
            elif isinstance(step, LetStep | ScoreStep):
                step = step.with_(value=bind_calls(step.value))
            out.append(step)
            local |= _bound_names(step)
        return tuple(out)

    return visit(steps, frozenset())


def _calls_a_computation(
    steps: tuple[ProgramStep, ...],
    deductions: Mapping[str, DeductionSystem] | None = None,
) -> bool:
    """Whether a program body calls a checked computation anywhere.

    Parameters
    ----------
    steps : tuple[ProgramStep, ...]
        The body, whose marginalization scopes are searched too.

    deductions : Mapping of str to DeductionSystem or None
        The declared deductions whose checked guards select native execution.

    Returns
    -------
    bool
        ``True`` for a named computation, typed deduction query, or scalar
        parse with checked rule guards or a computed token binding.
    """
    local: set[str] = set()

    def visit(body: tuple[ProgramStep, ...], latent: str | None = None) -> bool:
        """Track lexical names without copying the enclosing scope."""
        introduced: set[str] = set()
        if latent is not None and latent not in local:
            introduced.add(latent)
            local.add(latent)
        try:
            for step in body:
                if isinstance(step, CallStep):
                    return True
                if (
                    isinstance(step, LetStep)
                    and isinstance(step.value, LetExprCall)
                    and not step.value.arg_names
                ):
                    value = step.value
                    if value.func in NATIVE_DEDUCTION_CALLS:
                        return True
                    if value.func == "parse" and len(value.args) >= 2:
                        target, tokens = value.args[:2]
                        if isinstance(tokens, LetExprVar) and tokens.name in local:
                            return True
                        if deductions is not None and isinstance(target, LetExprVar):
                            system = deductions.get(target.name)
                            if (
                                system is not None
                                and system.presentation is not None
                                and system.presentation.conditions
                            ):
                                return True
                if isinstance(step, MarginalizeStep):
                    if visit(step.scope, step.var):
                        return True
                else:
                    names = _bound_names(step) - local
                    local.update(names)
                    introduced.update(names)
            return False
        finally:
            local.difference_update(introduced)

    return visit(steps)


def _uses_checked_tensors(
    decl: ProgramDecl,
    *,
    axis_is_open: Callable[[QiecTypeExpr], bool],
    has_finite_arrow_type: Callable[[], bool],
    has_checked_arrow_operations: Callable[[], bool],
) -> bool:
    """Whether a program needs checked tensor operations or arrow values.

    Such a program runs as its checked computation. A parameter over the
    elements of a finite type is no reason to: the compiled steps hold the
    axis by position, in the type's canonical order. An axis whose type an
    interpretation settles has no positions yet.

    Parameters
    ----------
    decl : ProgramDecl
        The program.
    axis_is_open : callable
        Whether the elements of an axis are fixed only by an interpretation.
    has_finite_arrow_type : callable
        Whether ``Mor`` names the built-in finite arrow type here.
    has_checked_arrow_operations : callable
        Whether an overloaded spelling checked as a local arrow operation.

    Returns
    -------
    bool
        True when a body needs checked tensor operations, or a parameter
        has an open axis or a finite arrow type.
    """

    def is_open(axes: Iterable[QiecStaticArgument]) -> bool:
        """Whether a named axis is open; the data give ``Fin n`` its length."""
        return any(
            isinstance(axis, QiecTypeExpr)
            and not isinstance(axis, QiecFinType)
            and axis_is_open(axis)
            for axis in axes
        )

    for parameter in decl.value_parameters:
        written = parameter.type_expr
        if isinstance(written, QiecTensorType):
            if is_open(written.axes):
                return True
            continue
        if not isinstance(written, QiecTypeApplication) or not written.static_arguments:
            continue
        if written.constructor == "Mor" and has_finite_arrow_type():
            return True
        if written.constructor in _ELEMENT_TYPES and is_open(written.static_arguments):
            return True
    return _writes_checked_tensors(
        decl,
        has_finite_arrow_type=has_finite_arrow_type,
        has_checked_arrow_operations=has_checked_arrow_operations,
    )


_CHECKED_FORMS = (
    LetExprRecord,
    LetExprProjection,
    LetExprInjection,
    LetExprCaseValue,
    LetExprTabulation,
    LetExprReduction,
    QiecConstructorValue,
)
"""The let expressions evaluated from their checked types alone.

The let compiler has no case for them: their values depend on a record's
declared field order, a variant's alternatives, or the elements of an axis,
which the text does not state. Every other variant it evaluates as written.
"""


def _writes_checked_tensors(
    decl: ProgramDecl,
    *,
    has_finite_arrow_type: Callable[[], bool],
    has_checked_arrow_operations: Callable[[], bool],
) -> bool:
    """Whether a program's body writes a checked tensor or arrow operation.

    A program that draws from this one runs its body in place, so it needs
    the checked computation as well.

    Parameters
    ----------
    decl : ProgramDecl
        The program.
    has_finite_arrow_type : callable
        Whether ``Mor`` names the built-in finite arrow type here.
    has_checked_arrow_operations : callable
        Whether an overloaded spelling checked as a local arrow operation.

    Returns
    -------
    bool
        True for a tabulation, a reduction over named axes, a case, a draw
        argument read from its checked type, the element at a position
        (``from_int``), a selection whose indices read the axes out of their
        order, or an operation on finite arrows.
    """
    for node in _authored_nodes(decl):
        # A local function can be called in a draw argument. The host step
        # interface only passes data, so keep the closure on the machine.
        # Hoisting a distribution argument can also produce a record
        # binding. Only the checked program knows the declared field order.
        # A case is a function wherever it is written.
        if isinstance(node, LetExprRecord | LetExprCaseValue) or (
            isinstance(node, LetStep) and isinstance(node.value, LetExprLambda)
        ):
            return True
        # A let is lowered from its checked form; a draw's argument is not.
        if isinstance(node, DrawArgValue | DrawArgIndex) and any(
            isinstance(item, _CHECKED_FORMS)
            for expression in (
                node.indices if isinstance(node, DrawArgIndex) else (node.value,)
            )
            for item in walk_let_expr(expression)
        ):
            return True
        if isinstance(node, LetExprTabulation | LetExprReduction):
            return True
        if isinstance(node, QiecConstructorValue) and node.constructor == "from_int":
            return True
        if isinstance(node, LetExprIndex | DrawArgIndex) and (
            has_checked_arrow_operations()
        ):
            return True
        if isinstance(node, LetExprBinOp) and node.op in (">>", "<<", "@"):
            return True
        if (
            (isinstance(node, LetExprCall) and node.func == "fan")
            or (
                isinstance(node, LetExprMethodCall)
                and node.method == "trace"
                and node.args
            )
            or (isinstance(node, LetExprVar) and node.name.endswith(".dagger"))
            or (isinstance(node, LetExprProjection) and node.label == "dagger")
        ) and has_checked_arrow_operations():
            return True
        if (
            isinstance(node, QiecAnnotatedValue)
            and isinstance(node.type_expr, QiecTypeApplication)
            and node.type_expr.constructor == "Mor"
            and has_finite_arrow_type()
        ):
            return True
    return False


def _written_step_names(
    decl: ProgramDecl, lowered: tuple[ProgramStep, ...]
) -> dict[str, str]:
    """What the source calls the binding each generated step computes for.

    Parameters
    ----------
    decl : ProgramDecl
        The program as written.
    lowered : tuple[ProgramStep, ...]
        Its steps after its calls are lowered. A step a call becomes stands
        at the position of the call.

    Returns
    -------
    dict[str, str]
        The name written at the position of each step the source does not
        name, by the step's own name.
    """
    named = (CallStep, LetStep, ScoreStep)
    written = {
        (node.line, node.col): node.name
        for node in _authored_nodes(decl)
        if isinstance(node, named) and node.line
    }
    authored = frozenset(written.values())
    return {
        node.name: written[node.line, node.col]
        for node in _authored_nodes(decl.with_(draws=lowered))
        if isinstance(node, named)
        and node.name not in authored
        and (node.line, node.col) in written
    }


def _authored_nodes(decl: ProgramDecl) -> Iterator[dx.Model]:
    """Every syntax node of a program's body, as written.

    Parameters
    ----------
    decl : ProgramDecl
        The program.

    Yields
    ------
    dx.Model
        Each node of its steps, depth first.
    """
    stack: list[object] = list(decl.draws)
    while stack:
        node = stack.pop()
        if isinstance(node, tuple):
            stack.extend(node)
        elif isinstance(node, dx.Model):
            yield node
            stack.extend(getattr(node, name) for name in type(node).__field_specs__)


_ELEMENT_TYPES = frozenset({"Real", "Int", "Bool", "String", "LogWeight", "Unit"})
"""The builtin element types a tensor type is written with."""


def _scanned_step_programs(steps: tuple[ProgramStep, ...]) -> tuple[str, ...]:
    """The step programs a body's scans run.

    Parameters
    ----------
    steps : tuple[ProgramStep, ...]
        The steps, searched through marginalization scopes.

    Returns
    -------
    tuple[str, ...]
        The step program of every ``let h = scan(step, xs)``.
    """
    found: list[str] = []
    for step in steps:
        if isinstance(step, MarginalizeStep):
            found.extend(_scanned_step_programs(step.scope))
        elif isinstance(step, LetStep):
            scan = scan_let_call(step.value)
            if scan is not None and not scan.marginal:
                found.append(scan.step)
    return tuple(found)


def _marginal_chains(steps: tuple[ProgramStep, ...]) -> bool:
    """Whether a body draws a marginalized chain.

    Parameters
    ----------
    steps : tuple[ProgramStep, ...]
        The expanded steps.

    Returns
    -------
    bool
        ``True`` when a ``let h = scan(cell, xs, p, "marginal")`` is
        among them.
    """
    for step in steps:
        if isinstance(step, LetStep):
            scan = scan_let_call(step.value)
            if scan is not None and scan.marginal:
                return True
    return False


def _shared_vector_parameter(family: ContinuousMorphism | None) -> bool:
    """Whether an observation family takes one vector-valued parameter.

    Parameters
    ----------
    family : ContinuousMorphism | None
        The family.

    Returns
    -------
    bool
        ``True`` when its single variable parameter slot is wider than
        one, as a ``Categorical`` row is.
    """
    spec = getattr(family, "_param_spec", None)
    widths = (
        [1 if width is None else int(width) for kind, width in spec if kind == "var"]
        if spec is not None
        else []
    )
    return len(widths) == 1 and widths[0] > 1


def _draw_bundle(
    value: LetExprNode, bound_vars: dict[str, AnySpace | None]
) -> tuple[str, ...] | None:
    """The draws a list literal bundles, when it bundles only draws.

    The expansion of ``fan`` and ``@`` in a chain gathers the branches'
    tails, each a per-row vector a draw or a scan bound, into a list
    the next element of the chain reads as its input. That input is the
    branches' product, the vectors laid end to end per row, as the
    checked elaboration flattens it.

    Parameters
    ----------
    value : LetExprNode
        A let's value.
    bound_vars : dict[str, AnySpace | None]
        The names bound so far and their spaces.

    Returns
    -------
    tuple[str, ...] | None
        The bundled names, when ``value`` is a list of names each bound
        to a continuous space; ``None`` otherwise.
    """
    if not isinstance(value, LetExprList) or not value.items:
        return None
    names: list[str] = []
    for item in value.items:
        if not isinstance(item, LetExprVar) or not isinstance(
            bound_vars.get(item.name), ContinuousSpace
        ):
            return None
        names.append(item.name)
    return tuple(names)


def _concatenation(names: tuple[str, ...]) -> Callable[[dict], torch.Tensor]:
    """A let function laying bound per-row vectors end to end.

    Parameters
    ----------
    names : tuple[str, ...]
        The bound names, in order.

    Returns
    -------
    Callable[[dict], torch.Tensor]
        The function, reading exactly ``names``, returning their
        concatenation along the feature axis.
    """

    def concatenate(env: dict) -> torch.Tensor:
        """Concatenate the bundled values per row.

        Parameters
        ----------
        env : dict
            The bindings.

        Returns
        -------
        torch.Tensor
            ``(batch, sum of widths)``.
        """
        return torch.cat([env[name] for name in names], dim=-1)

    return _compiled_step(concatenate, names)


def _input_name(decl: ProgramDecl) -> str:
    """The name a program without named parameters reads its input under.

    Parameters
    ----------
    decl : ProgramDecl
        The program.

    Returns
    -------
    str
        Its domain object's name in lowercase, which the expansion of a
        scan over the input names the sequence by; empty for a product
        domain.
    """
    domain = decl.domain
    return domain.name.lower() if isinstance(domain, TypeName) else ""


def _response_event(family: ContinuousMorphism) -> tuple[int, ...]:
    """The axes of one row of a response, after its plate's.

    Parameters
    ----------
    family : ContinuousMorphism
        The response family.

    Returns
    -------
    tuple[int, ...]
        Nothing for a discrete or scalar response, else its coordinates.
    """
    codomain = family.codomain
    if isinstance(codomain, SetObject) or int(getattr(codomain, "dim", 1)) == 1:
        return ()
    if hasattr(codomain, "dim"):
        return (int(getattr(codomain, "dim")),)
    return tuple(codomain.shape)


def _single_unit(name: str, width: int | None) -> StepFunction:
    """The row map of a sequence whose positions all belong to one unit.

    Parameters
    ----------
    name : str
        The sequence.
    width : int or None
        The number of entries a position holds, or ``None`` for one.

    Returns
    -------
    StepFunction
        From the environment to a zero per position.
    """

    def units(env: dict[str, torch.Tensor]) -> torch.Tensor:
        """The unit of each position.

        Parameters
        ----------
        env : dict[str, torch.Tensor]
            The bindings.

        Returns
        -------
        torch.Tensor
            ``(positions,)``.
        """
        value = env[name]
        positions = value.numel() // (1 if width is None else width)
        return torch.zeros(positions, dtype=torch.long, device=value.device)

    return reading(units, (name,))


def _under(
    function: Callable[[dict[str, torch.Tensor], RunConditions], torch.Tensor],
    reads: Iterable[str],
) -> Callable[[RunConditions], StepFunction]:
    """A step's function in each run, from one of the run's conditions too.

    Parameters
    ----------
    function : Callable[[dict[str, torch.Tensor], RunConditions], torch.Tensor]
        The step's value given the bindings and the run's conditions.
    reads : Iterable[str]
        The names it reads from the bindings.

    Returns
    -------
    Callable[[RunConditions], StepFunction]
        From conditions to the function of the bindings alone.
    """
    names = frozenset(reads)

    def under(run: RunConditions) -> StepFunction:
        """The step's function in a run under conditions.

        Parameters
        ----------
        run : RunConditions
            The conditions.

        Returns
        -------
        StepFunction
            The function of the bindings.
        """

        def conditioned(env: dict[str, torch.Tensor]) -> torch.Tensor:
            """The step's value under the conditions.

            Parameters
            ----------
            env : dict[str, torch.Tensor]
                The bindings.

            Returns
            -------
            torch.Tensor
                The value.
            """
            return function(env, run)

        return reading(conditioned, names)

    return under


def _reads_response(step: Step, response: str) -> bool:
    """Whether a step reads a response as a value.

    Parameters
    ----------
    step : Step
        The native program step.
    response : str
        The name whose references to check.

    Returns
    -------
    bool
        Whether the arguments or the step's computation read the response.
    """
    if isinstance(step, Draw | Observe):
        if response in _arg_names(step.args or ()):
            return True
        if isinstance(step, Observe):
            return (
                response in _arg_names((step.weights,))
                or step.event is not None
                and response in step.event.names()
                or step.law is not None
                and response in (step.law.reads or ())
            )
    elif isinstance(step, Let):
        if isinstance(step.value, str):
            return step.value == response
        return callable(step.value) and response in (reads_of(step.value) or ())
    elif isinstance(step, Score):
        return response in (reads_of(step.score) or ())
    elif isinstance(step, Call):
        return response in step.args
    elif isinstance(step, Scan):
        return response in (step.source, step.initial_from, *step.bindings.values())
    return False


def _draws_response(steps: Sequence[Step], response: str) -> bool:
    """Whether a run draws a marginalized response it is given no value for.

    A response that an earlier step reads or already observes is data of
    the run rather than a value the run could draw there.

    Parameters
    ----------
    steps : Sequence[Step]
        The steps compiled so far.
    response : str
        The response.

    Returns
    -------
    bool
        Whether the observation is a site of its own.
    """
    return not any(
        (isinstance(step, Draw | Observe) and response in step.names)
        or _reads_response(step, response)
        for step in steps
    )


# Value carried by a let-binding at compile time.  The let
# sublanguage is a small typed lambda calculus over heterogeneous
# values: numeric literals lift to torch tensors; identifier
# references resolve to whatever is bound (morphisms, programs,
# chart views, structured tuples); composite expressions return
# tensors of derived shape; lambdas wrap functions.  The union
# below enumerates the kinds the program-theory check admits at a
# let position.
type LetValue = (
    torch.Tensor
    | TorchDistribution
    | int
    | float
    | bool
    | str
    | tuple["LetValue", ...]
    | list["LetValue"]
    | Morphism
    | ContinuousMorphism
    | FamilyCatalog
    | RuntimeConstructor
    | RuntimeInjection
    | Callable[[dict[str, "LetValue"]], "LetValue"]
)


def _factor_value(flat: list[LetValue], sizes: tuple[int, ...]) -> LetValue:
    """The value of a factor expression from its body's values.

    A body of tensors gives the tensor with the binders' axes in front of
    the body's shape. A body of values with no tensor form (records,
    products, text) gives the nested lists a collection of them is held
    as, one level per binder.

    Parameters
    ----------
    flat : list[LetValue]
        The body's value at each tuple of indices, in lexicographic order.
    sizes : tuple[int, ...]
        The size of each binder's axis.

    Returns
    -------
    LetValue
        The tensor or the nested lists.
    """
    if flat and all(isinstance(item, torch.Tensor) for item in flat):
        stacked = torch.stack(cast(list[torch.Tensor], flat), dim=0)
        return stacked.reshape(*sizes, *stacked.shape[1:])
    nested: list[LetValue] = list(flat)
    for size in reversed(sizes[1:]):
        nested = [nested[i : i + size] for i in range(0, len(nested), size)]
    return nested


def _specialize_terms(
    steps: tuple[ProgramStep, ...], substitution: StaticSubstitution
) -> tuple[ProgramStep, ...]:
    """Instantiate static axes inside the serialized values of a template.

    A comprehension lowered before application still names its formal
    extent. Surface substitution cannot see that name inside the term.
    """
    if not substitution.indices:
        return steps

    def rewrite(node: LetExprNode) -> LetExprNode:
        if not isinstance(node, LetExprCall) or node.func not in (
            VALUE_CALL,
            FUNCTION_CALL,
        ):
            return node
        text, *arguments = node.args
        if not isinstance(text, LetExprString):
            raise CompileError("a compiled value names its term")
        value = substitute_value(cast(Value, load_term(text.value)), substitution)
        return node.with_(args=(text.with_(value=dump_term(value)), *arguments))

    result: list[ProgramStep] = []
    for step in steps:
        if isinstance(step, LetStep | ScoreStep):
            step = step.with_(value=map_let_expr(step.value, rewrite))
        elif isinstance(step, MarginalizeStep):
            step = step.with_(scope=_specialize_terms(step.scope, substitution))
        result.append(step)
    return tuple(result)


def _compiled_value(text: str) -> CompiledValue:
    """Compile a serialized value or function value to torch code.

    Parameters
    ----------
    text : str
        The serialized term.

    Returns
    -------
    CompiledValue
        The compiled value.

    Raises
    ------
    CompileError
        If the value has a construct the compiler has no form for.
    """
    try:
        return compiled_value_text(text)
    except LoopRefused as refusal:
        raise CompileError(f"a compiled value: {refusal.reason}") from refusal


def _collection_value(items: list[LetValue]) -> torch.Tensor | list[LetValue]:
    """The eager value of a list literal or a ``map``.

    The checked surface types a collection of numbers as a ``Tensor``
    whose leading axis runs over the items, and indexes, reduces, and
    folds it as one. A collection whose items are all tensors is thus
    stacked along a new leading axis, after broadcasting the items to
    one shape. A collection of other host values, such as the tokens a
    ``parse`` call reads, has no tensor form and stays a Python list.

    Parameters
    ----------
    items : list[LetValue]
        The evaluated items, in order.

    Returns
    -------
    torch.Tensor | list[LetValue]
        The stacked tensor, or the items themselves.
    """
    if items and all(isinstance(item, torch.Tensor) for item in items):
        tensors = cast(list[torch.Tensor], items)
        return torch.stack(torch.broadcast_tensors(*tensors))
    return items


# ---------------------------------------------------------------------------
# Built-in tensor primitives visible to let-expression bodies.
# ---------------------------------------------------------------------------
#
# Each entry maps a function name (as users write it in source) to a
# callable that the let-expression compiler dispatches through.
# Categorically these are the deterministic generators of the
# ``Smooth(R^n, R^m)`` strata embedded into our V-Cat surface as
# pointwise / shape-preserving operations on tensors.  User-defined
# neural-network programs compose these with ``latent`` morphisms
# (the learnable weights) inside the existing ``program`` declaration
# — no separate ``module`` construct is needed.
#
# Coverage: every standard ``torch.nn.functional`` activation and a
# broad set of element-wise + reduction primitives from
# ``torch``.  When the underlying torch function takes a ``dim``
# keyword we default to ``dim=-1`` (the natural choice for per-row
# operations in V-Cat morphisms); users wanting a different axis
# write the contraction via the typed ``contraction`` declaration.
_LET_EXPR_BUILTINS: Mapping[str, Callable] = EAGER_BUILTINS

#: The calls the let evaluator implements itself rather than through
#: the builtin table: the collection combinators, which read a lambda,
#: and the deduction and term operations.
_LET_SPECIAL_CALLS: frozenset[str] = frozenset(
    {
        "length",
        "map",
        "filter",
        "fold",
        "logsumexp_over",
        "parse",
        "subst",
        "compose",
        "cholesky_quad_form",
        LOG_PROB_CALL,
        LOG_MASS_CALL,
        DISTRIBUTION_CALL,
        CONDITIONAL_CALL,
        APPLY_CALL,
        INDEX_FOLD_CALL,
        LOOP_CALL,
        VALUE_CALL,
        FUNCTION_CALL,
        DATA_CALL,
    }
)


type _LetClosure = Callable[[dict], LetValue]
"""A compiled let expression: a function of the environment."""


def _held_data(
    term: DataValue, operands: tuple[HeldValue, ...]
) -> RuntimeConstructor | RuntimeInjection:
    """A data value as the checked machine holds it, over computed operands.

    Parameters
    ----------
    term : DataValue
        The checked data value, which fixes its tag and type.
    operands : tuple[HeldValue, ...]
        Its operands' values, in the order `data_operands` gives them.

    Returns
    -------
    RuntimeConstructor | RuntimeInjection
        The constructor over its fields, or the summand's element at its
        position.
    """
    if isinstance(term, CheckedConstructor):
        return RuntimeConstructor(
            constructor=term.constructor,
            static_arguments=term.static_arguments,
            fields=operands,
            result_type=term.result_type,
        )
    (payload,) = operands
    return RuntimeInjection(position=term.position, payload=payload)


def _let_free_names(node: LetExprNode) -> frozenset[str]:
    """The names a let expression reads that it does not bind.

    Parameters
    ----------
    node : LetExprNode
        The expression.

    Returns
    -------
    frozenset[str]
        The name of every variable read outside the scope of a binder of
        it: a lambda's parameter, or a factor's binders.
    """
    if isinstance(node, LetExprVar):
        return frozenset((node.name,))
    if isinstance(node, LetExprLambda):
        return _let_free_names(node.body) - {node.param}
    if isinstance(node, LetExprFactor):
        inner: frozenset[str] = frozenset()
        if node.body is not None:
            inner |= _let_free_names(node.body)
        for case in node.cases:
            inner |= _let_free_names(case.value)
        return inner - {binder.var for binder in node.binders}
    found: frozenset[str] = frozenset()
    for name in type(node).__field_specs__:
        current = getattr(node, name)
        items = current if isinstance(current, tuple) else (current,)
        for item in items:
            if isinstance(item, LetExprNode):
                found |= _let_free_names(item)
    return found


def _applied(
    function: Callable[..., LetValue], arguments: tuple[_LetClosure, ...]
) -> _LetClosure:
    """A call of a function resolved at compile time on compiled arguments.

    The common arities get closures of their own, so a call evaluates its
    arguments and applies the function with no further Python work.

    Parameters
    ----------
    function : Callable[..., LetValue]
        The function applied.
    arguments : tuple[_LetClosure, ...]
        The compiled arguments, in order.

    Returns
    -------
    _LetClosure
        The compiled call.
    """
    if len(arguments) == 0:
        return lambda _env: function()
    if len(arguments) == 1:
        (first,) = arguments
        return lambda env: function(first(env))
    if len(arguments) == 2:
        first, second = arguments
        return lambda env: function(first(env), second(env))
    if len(arguments) == 3:
        first, second, third = arguments
        return lambda env: function(first(env), second(env), third(env))
    return lambda env: function(*[argument(env) for argument in arguments])


def _builtin_applied(
    name: str, function: Callable[..., LetValue], arguments: tuple[_LetClosure, ...]
) -> _LetClosure:
    """A call of a builtin of the eager table, its misuse named.

    Parameters
    ----------
    name : str
        The builtin's name, for the diagnostic.
    function : Callable[..., LetValue]
        Its eager implementation.
    arguments : tuple[_LetClosure, ...]
        The compiled arguments, in order.

    Returns
    -------
    _LetClosure
        The compiled call.
    """
    call = _applied(function, arguments)

    def _builtin_call(env: dict) -> LetValue:
        try:
            return call(env)
        except TypeError as error:
            raise CompileError(
                f"builtin {name!r} does not accept "
                f"{len(arguments)} argument(s): {error}"
            ) from error

    return _builtin_call


def _integral(value: torch.Tensor | float) -> bool:
    """Whether an operand is a tensor of integers or truth values.

    Parameters
    ----------
    value : torch.Tensor | float
        The operand.

    Returns
    -------
    bool
        ``True`` for a tensor neither real nor complex.
    """
    return isinstance(value, torch.Tensor) and not (
        value.is_floating_point() or value.is_complex()
    )


def _divide(left: torch.Tensor | float, right: torch.Tensor | float) -> torch.Tensor:
    """Divide, truncating toward zero when both operands are integral.

    Parameters
    ----------
    left, right : torch.Tensor | float
        The operands; at least one is a tensor.

    Returns
    -------
    torch.Tensor
        The quotient: exact for real and complex operands, truncated for
        integers.
    """
    if _integral(left) and _integral(right):
        return torch.div(left, right, rounding_mode="trunc")
    return cast("torch.Tensor", left / right)


def _annotated_number_kind(
    type_expr: QiecTypeExpr,
) -> Literal["Real", "Complex"] | None:
    """The number kind an annotation widens a value's numbers to.

    The checker lowers ``(e : T)`` with ``T`` expected, so an integer
    literal checked at ``Real`` is a real number and a real one checked at
    ``Complex`` a complex number; every other value already has the
    annotated type and keeps its host form.

    Parameters
    ----------
    type_expr : QiecTypeExpr
        The annotated type.

    Returns
    -------
    Literal["Real", "Complex"] | None
        ``Real`` or ``Complex`` when the annotation, or the element type of
        an annotated tensor, is that number type; ``None`` otherwise.
    """
    if isinstance(type_expr, QiecTensorType):
        return _annotated_number_kind(type_expr.element)
    if isinstance(type_expr, QiecTypeName) and type_expr.name in ("Real", "Complex"):
        return "Complex" if type_expr.name == "Complex" else "Real"
    return None


def _real_tensor(value: float, *meets: object) -> torch.Tensor:
    """A real number as a dimensionless tensor at the working precision.

    Parameters
    ----------
    value : float
        The number, exact in double precision.
    *meets : object
        The operands the number is combined with; the tensors among them
        fix its device and, with the run's working precision, its dtype.

    Returns
    -------
    torch.Tensor
        The number at the promotion of the floating dtypes it meets and
        of the run's working precision, or at the default dtype when
        neither is present.
    """
    tensors = [meet for meet in meets if isinstance(meet, torch.Tensor)]
    dtype = literal_dtype_for(
        *(tensor.dtype for tensor in tensors), run_literal_dtype()
    )
    device = tensors[0].device if tensors else None
    return torch.tensor(float(value), dtype=dtype, device=device)


def _tensor_operand(value: torch.Tensor | float, other: object) -> torch.Tensor:
    """An operand as a tensor, a number taking the working precision.

    Parameters
    ----------
    value : torch.Tensor or float
        The operand.
    other : object
        The operand it is combined with.

    Returns
    -------
    torch.Tensor
        ``value`` itself when it is a tensor; an integral number as an
        integer tensor; a real number through ``_real_tensor``.
    """
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, int):
        device = other.device if isinstance(other, torch.Tensor) else None
        return torch.tensor(value, device=device)
    return _real_tensor(value, other)


def _tensor_operator(
    operation: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
) -> Callable[[torch.Tensor | float, torch.Tensor | float], torch.Tensor]:
    """An operation of two tensors applied to a tensor and a number too.

    Parameters
    ----------
    operation : Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
        A torch operation whose first operand must be a tensor.

    Returns
    -------
    Callable[[torch.Tensor | float, torch.Tensor | float], torch.Tensor]
        The operation, a number operand read as a tensor.
    """

    def apply(left: torch.Tensor | float, right: torch.Tensor | float) -> torch.Tensor:
        return operation(_tensor_operand(left, right), _tensor_operand(right, left))

    return apply


#: The operation of each binary operator of a let expression, on two tensors
#: or a tensor and a number; each broadcasts its operands.
_LET_OPERATORS: Mapping[
    str, Callable[[torch.Tensor | float, torch.Tensor | float], torch.Tensor]
] = cast(
    "Mapping[str, Callable[[torch.Tensor | float, torch.Tensor | float], torch.Tensor]]",
    {
        "+": operator.add,
        "-": operator.sub,
        "*": operator.mul,
        "/": _divide,
        "%": _tensor_operator(torch.fmod),
        "==": operator.eq,
        "!=": operator.ne,
        "<": operator.lt,
        "<=": operator.le,
        ">": operator.gt,
        ">=": operator.ge,
        "&&": _tensor_operator(torch.logical_and),
        "||": _tensor_operator(torch.logical_or),
    },
)


def _real_literal(node: LetExprNode) -> float | None:
    """The value of a real (non-integral) number literal.

    Parameters
    ----------
    node : LetExprNode
        A let expression.

    Returns
    -------
    float | None
        The literal's value, or ``None`` for any other expression.
    """
    if isinstance(node, LetExprLiteral) and not node.integral:
        return float(node.value)
    return None


def _family_log_prob(arguments: list[LetValue]) -> torch.Tensor:
    """Evaluate a checked raw distribution's log density.

    Parameters
    ----------
    arguments : list[LetValue]
        Native distribution, observation, and retained batch rank.

    Returns
    -------
    torch.Tensor
        The log density, broadcast over the value and the parameters.

    Raises
    ------
    CompileError
        If the query's distribution or retained batch rank is invalid.
    """
    distribution, value, retained = arguments
    if not isinstance(distribution, TorchDistribution):
        raise CompileError("log_prob requires a native distribution value")
    if (
        isinstance(retained, torch.Tensor)
        and retained.ndim == 0
        and not retained.is_floating_point()
        and retained.dtype != torch.bool
    ):
        retained = int(retained)
    density = distribution.log_prob(torch.as_tensor(value))
    if (
        isinstance(retained, bool)
        or not isinstance(retained, int)
        or not 0 <= retained <= density.ndim
    ):
        raise CompileError(
            "log_prob retained axes must be within the density batch rank"
        )
    return (
        density.sum(tuple(range(retained, density.ndim)))
        if density.ndim > retained
        else density
    )


def _grouped_data_dependencies(
    expression: LetExprNode,
    group_shapes: Mapping[str, tuple[int, ...]],
    extents: Mapping[str, tuple[int, ...]],
    dependencies: Mapping[str, frozenset[str]],
    classes: Mapping[str, frozenset[str]],
) -> frozenset[str]:
    """Read group-varying operands without mistaking a class gather for one.

    Parameters
    ----------
    expression : LetExprNode
        The pure let expression.
    group_shapes : Mapping[str, tuple[int, ...]]
        Canonical group extents keyed by the grouped latent.
    extents : Mapping[str, tuple[int, ...]]
        Checked binding extents.
    dependencies : Mapping[str, frozenset[str]]
        Group-varying dependencies of earlier bindings.
    classes : Mapping[str, frozenset[str]]
        Enumeration dependencies of earlier bindings.

    Returns
    -------
    frozenset[str]
        Grouped latents whose group coordinates the expression varies over.
    """
    if isinstance(expression, LetExprVar):
        return dependencies.get(expression.name, frozenset())
    if isinstance(expression, LetExprIndex) and isinstance(
        expression.array, LetExprVar
    ):
        indices = frozenset().union(
            *(
                classes.get(name, frozenset())
                for index in expression.indices
                for name in _let_expr_reads(index)
            )
        )
        if indices:
            remaining = extents.get(expression.array.name, ())[
                len(expression.indices) :
            ]
            return frozenset(
                latent
                for latent, shape in group_shapes.items()
                if remaining[: len(shape)] == shape
            )
    return frozenset().union(
        *(
            _grouped_data_dependencies(
                child, group_shapes, extents, dependencies, classes
            )
            for child in let_expr_children(expression)
        )
    )


def _classwise_let(
    function: Callable[[dict[str, LetValue]], LetValue],
    classes: tuple[str, ...],
    sizes: tuple[int, ...],
    input_classes: Mapping[str, tuple[str, ...]],
) -> Callable[[dict[str, LetValue]], LetValue]:
    """Evaluate a multi-class or class-and-group let at each class coordinate.

    Parameters
    ----------
    function : Callable[[dict], torch.Tensor]
        The compiled pure let, reading one class coordinate and batched groups.
    classes : tuple[str, ...]
        Lexically ordered grouped latent names the result depends on.
    sizes : tuple[int, ...]
        Their finite enumeration extents.
    input_classes : Mapping[str, tuple[str, ...]]
        Leading enumeration axes carried by each class-dependent operand.

    Returns
    -------
    Callable[[dict], torch.Tensor]
        A let retaining those leading class axes and all group axes.
    """
    positions = {name: index for index, name in enumerate(classes)}
    selections = tuple(
        (name, tuple(positions[axis] for axis in axes))
        for name, axes in input_classes.items()
    )

    def evaluate(env: dict[str, LetValue]) -> torch.Tensor:
        """Stack evaluations at the finite class coordinates.

        Parameters
        ----------
        env : dict
            Runtime bindings, with group arrays kept batched.

        Returns
        -------
        torch.Tensor
            Results with leading class axes followed by group and event axes.
        """
        values = []
        for coordinate in _cartesian_product(*(range(size) for size in sizes)):
            local = dict(env)
            for name, axes in selections:
                value = cast(torch.Tensor, env[name])
                for position in axes:
                    value = value[coordinate[position]]
                local[name] = value
            values.append(cast(torch.Tensor, function(local)))
        return torch.stack(values).reshape(*sizes, *values[0].shape)

    return evaluate


CompiledFunction = TypeVar("CompiledFunction", bound=Callable[..., object])


def _first_obstacle(
    *parts: Callable[[dict[str, LetValue]], LetValue] | ContinuousMorphism,
) -> str | None:
    """Why a step built of parts cannot be mapped over many positions.

    Parameters
    ----------
    *parts : Callable or ContinuousMorphism
        The compiled functions and morphisms the step evaluates.

    Returns
    -------
    str | None
        The first part's obstacle, or ``None`` when every part can be
        mapped.
    """
    for part in parts:
        obstacle = (
            part.mapping_obstacle()
            if isinstance(part, ContinuousMorphism)
            else mapping_of(part).obstacle
        )
        if obstacle is not None:
            return obstacle
    return None


def _shared_reads(
    functions: Iterable[Callable[..., LetValue]],
) -> set[str]:
    """The names compiled functions need the same at every position.

    Parameters
    ----------
    functions : Iterable[Callable]
        The functions.

    Returns
    -------
    set[str]
        The names any of them declares shared.
    """
    return {name for function in functions for name in mapping_of(function).shared}


class _Enumeration(ValueModel):
    """An ungrouped ``marginalize`` block as compiled, with those nested in it.

    Parameters
    ----------
    block : EnumeratedBlock
        The block's score.
    prior : ContinuousMorphism
        The latent's prior family.
    inner : tuple[_Enumeration, ...]
        The blocks nested in the body, in order.
    """

    block: EnumeratedBlock = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    prior: ContinuousMorphism = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    inner: tuple[_Enumeration, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )

    def live_steps(self, *enclosing: EnumeratedBlock) -> Iterator[Let | Observe]:
        """The steps that bind what the block draws and computes in a run.

        They follow the program's order: the latent, the body's
        deterministic lets, the nested blocks', then the response. A run
        draws each latent from its prior, so the lets and a drawn response
        agree with one value of it.

        Parameters
        ----------
        *enclosing : EnumeratedBlock
            The blocks around this one, outermost first.

        Yields
        ------
        Let or Observe
            Each step.
        """

        def latent(env: dict[str, torch.Tensor]) -> torch.Tensor:
            """One draw of the latent from its prior.

            Parameters
            ----------
            env : dict[str, torch.Tensor]
                The bindings.

            Returns
            -------
            torch.Tensor
                The draw.
            """
            return self.prior.rsample(self.block.prior_value(env))

        yield Let(
            name=self.block.latent,
            value=mappable(
                reading(latent, _arg_names((self.block.prior,))), draws=True
            ),
        )
        for name, function in self.block.lets:
            yield Let(name=name, value=function)
        for nested in self.inner:
            yield from nested.live_steps(*enclosing, self.block)
        observation = self.block.observation
        if observation is not None:
            yield Observe(
                names=(observation.response,),
                morphism=MarginalizedFactor(
                    observation.family,
                    len(_response_event(observation.family))
                    if observation.placeholder is None
                    else observation.placeholder.dim(),
                ),
                args=(),
                law=self.block.response_law(*enclosing),
            )

    def scored_parts(
        self,
    ) -> tuple[
        tuple[Callable[..., LetValue] | ContinuousMorphism, ...],
        set[str],
    ]:
        """What the block's score evaluates.

        Returns
        -------
        tuple[tuple[Callable or ContinuousMorphism, ...], set[str]]
            The lets and response families, nested blocks' included, and
            the names they need the same at every position.
        """
        functions = tuple(function for _, function in self.block.lets)
        parts: tuple[Callable[..., LetValue] | ContinuousMorphism, ...] = functions
        shared = _shared_reads(functions)
        observation = self.block.observation
        if observation is not None:
            parts = (*parts, observation.family)
            if isinstance(observation.weights, str):
                shared.add(observation.weights)
        for nested in self.inner:
            nested_parts, nested_shared = nested.scored_parts()
            parts = (*parts, *nested_parts)
            shared |= nested_shared - self.block.bound_names
        return parts, shared


def _chain_start(scan: ScanCall) -> ChainStart:
    """How a marginalized scan gives the state before its first position.

    Parameters
    ----------
    scan : ScanCall
        The scan.

    Returns
    -------
    ChainStart
        ``"zero"`` without ``init=``, ``"given"`` for an input label the
        apply step binds, and ``"learned"`` for a learned initial state.
    """
    if scan.init is None:
        return "zero"
    return "given" if scan.init_label is not None else "learned"


def _argument_layout(
    argument: DrawArg, extents: Mapping[str, tuple[int, ...]]
) -> tuple[StepArgument, tuple[int, ...]] | None:
    """What a draw argument reads and the checked shape of its value.

    Parameters
    ----------
    argument : DrawArg
        The argument, without its parameter's name.
    extents : Mapping[str, tuple[int, ...]]
        The checked extents of the program's bindings.

    Returns
    -------
    tuple[StepArgument, tuple[int, ...]] | None
        The binding, or the gather of one at index bindings in turn, and its
        value's extents; ``None`` for an argument of another form, or one
        whose extents the checked program leaves open.
    """
    if isinstance(argument, DrawArgName):
        shape = extents.get(argument.text)
        return None if shape is None else (argument.text, shape)
    if not isinstance(argument, DrawArgIndex) or is_value_call(argument):
        return None
    shape = extents.get(argument.name)
    indices = plain_indices(argument)
    if shape is None or len(indices) > len(shape):
        return None
    # Each index gathers the leading axis of what the ones before it left.
    for index in indices:
        if index not in extents:
            return None
        shape = (*extents[index], *shape[1:])
    return Indexed(name=argument.name, indices=tuple(indices)), shape


def _entry_layout(
    source: StepArgument,
    aligned: tuple[int, ...],
    shape: tuple[int, ...],
    order: tuple[int, ...],
    target: tuple[int, ...],
    rows: int,
    event: tuple[int, ...],
    at_atom: bool = False,
) -> Callable[[dict[str, torch.Tensor]], torch.Tensor]:
    """The step that lays an argument out one row per independent entry.

    Parameters
    ----------
    source : StepArgument
        What the argument reads.
    aligned : tuple[int, ...]
        The extents that broadcast to the target.
    shape : tuple[int, ...]
        The checked extents of its value.
    order : tuple[int, ...]
        The value's leading axes in the order the draw has them.
    target : tuple[int, ...]
        The draw's independent axes, then the parameter's own.
    rows : int
        The number of entries.
    event : tuple[int, ...]
        The parameter's own axes.
    at_atom : bool
        Whether the step also runs where a latent of the rows has one value
        for all of them, so that a value computed from it has no row axis.

    Returns
    -------
    Callable[[dict[str, torch.Tensor]], torch.Tensor]
        The step, whose value has shape ``(rows, *event)``.
    """

    def laid_out(env: dict[str, torch.Tensor]) -> torch.Tensor:
        """The argument's row for every entry.

        Parameters
        ----------
        env : dict[str, torch.Tensor]
            The bindings.

        Returns
        -------
        torch.Tensor
            The rows.

        Raises
        ------
        ValueError
            If the value does not have the checked shape, up to the axis of
            a single run in front.
        """
        value = _lookup_arg(env, source)
        if at_atom and tuple(value.shape) == shape[1:]:
            return value.broadcast_to(target).reshape(rows, *event)
        if value.numel() != math.prod(shape) or value.shape[-len(shape) :] != shape:
            raise ValueError(
                f"a draw's argument has shape {tuple(value.shape)}, and the checked "
                f"program gives it {shape}"
            )
        value = value.reshape(shape).permute(*order, *range(len(order), len(shape)))
        return value.reshape(aligned).broadcast_to(target).reshape(rows, *event)

    return laid_out


def _compiled_step(
    function: CompiledFunction,
    reads: Iterable[str],
    obstacle: str | None = None,
    shared: Iterable[str] = (),
) -> CompiledFunction:
    """Declare what a compiled step function reads and whether it maps.

    Parameters
    ----------
    function : CompiledFunction
        The function.
    reads : Iterable[str]
        The names it reads.
    obstacle : str | None
        Why it cannot be evaluated at many positions in one pass, or
        ``None`` when it can.
    shared : Iterable[str]
        The names among them whose values must be the same at every
        position.

    Returns
    -------
    CompiledFunction
        The same function, carrying both declarations.
    """
    return mappable(reading(function, reads), obstacle, shared)


def _checked_layout(
    function: Callable[[dict[str, LetValue]], LetValue],
    reads: frozenset[str],
    extents: Mapping[str, tuple[int, ...]],
    result: str,
) -> Callable[[dict[str, LetValue]], LetValue]:
    """Evaluate a let body on its operands' checked shapes.

    Within one run, the runtime holds a number drawn from a continuous
    family, or read from a one-coordinate input, as a vector of one
    entry. Elementwise arithmetic cannot tell the difference, but a
    body that lays numbers out along a new axis (a list literal or a
    ``factor``) or reduces one would read that stray axis as data:
    ``[h, 1.0]`` would be ``(2, 1)`` rather than the checked ``(2,)``.
    Each operand the checked program types as a number is thus handed
    to the body as a number, and a result the checked program types as
    a number is given back the one-entry layout its operands had.

    Parameters
    ----------
    function : Callable[[dict[str, LetValue]], LetValue]
        The compiled body.
    reads : frozenset[str]
        The names the body reads.
    extents : Mapping[str, tuple[int, ...]]
        The checked extents of the program's bindings, ``()`` for a
        number.
    result : str
        The name the body's value is bound to.

    Returns
    -------
    Callable[[dict[str, LetValue]], LetValue]
        The body, reading and returning values at their checked layout.
    """
    numbers = frozenset(name for name in reads if extents.get(name) == ())
    if not numbers:
        return function
    returns_number = extents.get(result) == ()

    def _run(env: dict[str, LetValue]) -> LetValue:
        view = dict(env)
        unwrapped = False
        for name in numbers:
            value = env.get(name)
            if isinstance(value, torch.Tensor) and tuple(value.shape) == (1,):
                view[name] = value.reshape(())
                unwrapped = True
        value = function(view)
        if (
            unwrapped
            and returns_number
            and isinstance(value, torch.Tensor)
            and value.dim() == 0
        ):
            return value.reshape(1)
        return value

    return _run


def _unknown_let_call(
    node: LetExprNode,
    globals_: Mapping[str, LetValue | frozenset[str]],
    bound: Collection[str],
) -> LetExprCall | None:
    """The first call in a let expression to a name the evaluator lacks.

    The let evaluator resolves a call against its builtin table, its own
    combinators, the static globals it is compiled with (compiled
    deductions and injected callables), and the declared constructors.
    A call naming none of them fails whenever it runs, so it is reported
    when the program compiles instead.

    Parameters
    ----------
    node : LetExprNode
        The let's value.
    globals_ : Mapping[str, LetValue | frozenset[str]]
        The static globals the expression is compiled with.
    bound : Collection[str]
        The names the program binds before the let, which a call may
        name when one of them holds a function.

    Returns
    -------
    LetExprCall | None
        The first such call in preorder, or ``None``.
    """
    constructors = globals_.get(LET_CONSTRUCTORS_KEY, frozenset())
    assert isinstance(constructors, frozenset)
    for candidate in walk_let_expr(node):
        if not isinstance(candidate, LetExprCall):
            continue
        name = candidate.func
        if (
            name in _LET_EXPR_BUILTINS
            or name in _LET_SPECIAL_CALLS
            or (name in globals_ and name not in LET_INTERNAL_KEYS)
            or name in constructors
            or name in bound
        ):
            continue
        return candidate
    return None


def _drawn_weights(
    function: LearnedFunction, env: Mapping[str, "LetValue"], name: str
) -> dict[str, torch.Tensor] | None:
    """The drawn values of a latent network's weights, read from a run.

    Parameters
    ----------
    function : LearnedFunction
        The network.
    env : Mapping[str, LetValue]
        The run's bindings.
    name : str
        The name the network is called by, for the error.

    Returns
    -------
    dict[str, torch.Tensor] | None
        Each weight site's value; ``None`` for point weights.

    Raises
    ------
    CompileError
        If a weight site is not bound in the run.
    """
    sites = function.latent_sites
    if not sites:
        return None
    drawn: dict[str, torch.Tensor] = {}
    for site in sites.values():
        value = env.get(site)
        if not isinstance(value, torch.Tensor):
            raise CompileError(
                f"the latent network {name!r} reads its weight {site!r}, which "
                f"the run does not bind; a program without value parameters "
                f"that uses the network draws it"
            )
        drawn[site] = value
    return drawn


def _let_callees(steps: Sequence[ProgramStep]) -> tuple[str, ...]:
    """The callees a body's lets and scores call, in first-use order.

    Parameters
    ----------
    steps : Sequence[ProgramStep]
        The body, a marginalization's scope included.

    Returns
    -------
    tuple[str, ...]
        Each called name once.
    """
    found: dict[str, None] = {}
    for step in steps:
        if isinstance(step, LetStep | ScoreStep):
            for callee in free_let_callees(step.value):
                found.setdefault(callee, None)
        elif isinstance(step, MarginalizeStep):
            for callee in _let_callees(step.scope):
                found.setdefault(callee, None)
    return tuple(found)


def _marginal_chain_callees(
    steps: Sequence[ProgramStep], module: Module
) -> tuple[str, ...]:
    """The callees the cells of a body's marginalized chains call.

    A marginalized chain evaluates its cell's lets in the scanning
    program rather than as a step program of its own, so the learned
    functions those lets call belong to the scanning program.

    Parameters
    ----------
    steps : Sequence[ProgramStep]
        The scanning program's body.
    module : Module
        The module, where the cells are declared.

    Returns
    -------
    tuple[str, ...]
        Each called name once, in first-use order.
    """
    cells = {
        statement.name: statement
        for statement in module.statements
        if isinstance(statement, ProgramDecl)
    }
    found: dict[str, None] = {}
    for step in steps:
        scan = scan_let_call(step.value) if isinstance(step, LetStep) else None
        if scan is None or not scan.marginal:
            continue
        cell = cells.get(scan.step)
        if cell is None:
            continue
        for callee in _let_callees(cell.draws):
            found.setdefault(callee, None)
    return tuple(found)


def _expected_call_arity(target: object) -> int | None:
    """Return the expected number of positional arguments for ``target``
    when invoked from a let-expression call site, or ``None`` when the
    arity cannot be determined statically.

    Resolution rules:

    * `MonadicProgram` with named ``params``: arity is
      ``len(params)`` (each param becomes one positional argument).
    * `MonadicProgram` without ``params``: arity is ``1`` (the
      packed program input).
    * `Morphism`: arity is ``1`` (the domain tensor).
    * `LearnedFunction`: one argument per factor of its domain.
    * Any other callable: use `inspect.signature` and count
      positional parameters without defaults; ``*args`` makes arity
      unknowable, return ``None``.
    """
    if isinstance(target, MonadicProgram):
        params = getattr(target, "_params", None)
        return len(params) if params else 1
    if isinstance(target, Morphism):
        return 1
    if isinstance(target, LearnedFunction):
        return len(target.factor_widths)
    try:
        sig = inspect.signature(target)  # type: ignore[arg-type]
    except TypeError, ValueError:
        return None
    positional_kinds = (
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
    )
    count = 0
    for p in sig.parameters.values():
        if p.kind is inspect.Parameter.VAR_POSITIONAL:
            return None
        if p.kind in positional_kinds and p.default is inspect.Parameter.empty:
            count += 1
    return count


def _flatten_type_axes(expr: ObjectExpr) -> tuple[str, ...]:
    """Flatten a `ObjectExpr` into the ordered sequence of axis
    type names it denotes.

    ``A`` is one axis ``A``.  ``(A * B)`` is two axes ``(A, B)``;
    nested products flatten left-to-right.  Coproducts and other
    non-product TypeExprs are not supported here; the inferred-
    wiring path raises a `ValueError` and points the user at
    the explicit ``wiring`` clause.
    """
    if isinstance(expr, TypeName):
        return (expr.name,)
    if isinstance(expr, ObjectProduct):
        out: list[str] = []
        for component in expr.components:
            out.extend(_flatten_type_axes(component))
        return tuple(out)
    raise ValueError(
        f"contraction signature contains a non-product / non-named axis "
        f"type {type(expr).__name__}; the type-driven wiring inference "
        "only handles named axes and products of named axes. Pass an "
        'explicit ``wiring "..."`` clause.'
    )


def _infer_wiring_from_signature(
    *,
    inputs: tuple[ContractionInput, ...],
    output_domain: ObjectExpr,
    output_codomain: ObjectExpr,
    shared_axes: tuple[str, ...],
) -> str:
    """Build an einsum-style wiring spec from the contraction's
    typed signature.

    Each input's axis sequence is the flattening of its
    ``input_domain -> input_codomain``.  The output's axis sequence
    is the flattening of ``output_domain -> output_codomain``.

    The inference rule:

    * Every axis name that appears in the output sequence is a
      *kept* axis (propagates from inputs to output).
    * Every axis name that appears in two or more input sequences
      but not in the output is a *contracted* axis (joined via the
      rule).
    * Every axis name that appears in exactly one input sequence
      and not in the output is *anomalous*: it would need to be
      summed out by the rule but no other input shares it.  We
      report that as an inference failure and direct the user to
      the explicit ``wiring`` clause.
    * Axes named in ``shared_axes`` are forced to propagate (kept)
      even if the default rule would have contracted them; this is
      the disambiguator for element-wise contractions where the
      same axis appears in two inputs and the output.

    The output spec is the standard numpy / torch einsum form:
    one letter per *distinct* axis name, joined with commas across
    inputs, then ``->``, then the kept axes' letters in the
    output's declared order.
    """
    input_axes = [
        _flatten_type_axes(inp.input_domain) + _flatten_type_axes(inp.input_codomain)
        for inp in inputs
    ]
    output_seq = _flatten_type_axes(output_domain) + _flatten_type_axes(output_codomain)
    shared = set(shared_axes)
    # An axis is kept iff it appears in the output OR was named in
    # the ``share`` clause.  Anything else that appears in ≥ 2 inputs
    # is contracted.
    kept: set[str] = set(output_seq) | shared
    appearances: dict[str, int] = {}
    for axes in input_axes:
        seen_in_this = set()
        for axis in axes:
            if axis in seen_in_this:
                continue
            seen_in_this.add(axis)
            appearances[axis] = appearances.get(axis, 0) + 1
    # An anomalous axis appears in exactly one input and is not in
    # the output / share list: there is nothing to contract it
    # against and nothing to project it to.
    anomalous = [axis for axis, n in appearances.items() if n == 1 and axis not in kept]
    if anomalous:
        raise ValueError(
            f"axes {sorted(anomalous)} appear in exactly one input and not in the "
            "output; the type-driven rule cannot decide what to do with them. "
            "Add them to the contraction's output type, list them in a "
            "``share`` clause, or pass an explicit ``wiring`` spec"
        )
    # Assign single letters to axes.  Standard einsum lower-case
    # alphabet; we keep insertion order so the generated string is
    # deterministic given the signature.
    letters_pool = "abcdefghijklmnopqrstuvwxyz"
    axis_to_letter: dict[str, str] = {}
    for axes in input_axes:
        for axis in axes:
            if axis in axis_to_letter:
                continue
            if len(axis_to_letter) >= len(letters_pool):
                raise ValueError(
                    "contraction has more distinct axis names than einsum "
                    "letters available; pass an explicit ``wiring`` spec"
                )
            axis_to_letter[axis] = letters_pool[len(axis_to_letter)]
    # Output axes preserve the declared order on the output type
    # (which is the order the user wrote them in source).
    output_letters = "".join(axis_to_letter[axis] for axis in output_seq)
    input_letter_groups = [
        "".join(axis_to_letter[axis] for axis in axes) for axes in input_axes
    ]
    return f"{', '.join(input_letter_groups)} -> {output_letters}"


# Closed option-key sets for the program surface. Each set lives next
# to the code that consumes it; `check_option_keys` rejects
# anything outside the set with a did-you-mean diagnostic at the
# offending entry's own line/col.
#
# * ``sample`` steps read the axis-role clause (``over`` / ``iid_over``),
#   which the parser lifts into the step's `AxisSpec`.
# * ``observe`` steps additionally read ``via`` (the per-observe
#   index map inside grouped marginalize blocks).
# * ``marginalize`` steps read the grouping plate (``over``) and the
#   pushforward ``reduction``.
# * ``program`` declarations read the ``effects`` capability row and
#   the posterior-block ``posterior_of`` model reference.
# * ``contraction`` declarations read the composition ``rule``, the
#   explicit einsum ``wiring`` escape hatch, and the ``share`` list.
_SAMPLE_STEP_OPTION_KEYS: frozenset[str] = frozenset({"over", "iid_over"})
_OBSERVE_STEP_OPTION_KEYS: frozenset[str] = frozenset(
    {"via", "over", "iid_over", "weights", *EVENT_OPTIONS}
)


def _observation_event(options, line: int, col: int) -> ObservationEvent | None:
    """Read checked scalar references for one recorded observation event."""
    fields = {}
    for key, (field, carrier) in EVENT_OPTIONS.items():
        option = find_option(options, key)
        if option is None:
            continue
        if isinstance(option.value, OptionName) and option.value.value not in {
            "true",
            "false",
        }:
            fields[field] = option.value.value
        elif isinstance(option.value, OptionNumber):
            value = option.value.value
            if carrier == "Int":
                if value not in {-1, 0, 1, 2}:
                    raise CompileError("cens requires codes -1, 0, 1, or 2", line, col)
                value = int(value)
            elif math.isnan(value):
                raise CompileError(f"{key} requires a non-NaN endpoint", line, col)
            fields[field] = value
        else:
            raise CompileError(f"{key} requires a value name or number", line, col)
    if "upper" in fields and "status" not in fields:
        raise CompileError("cens_upper requires a cens status", line, col)
    return ObservationEvent(**fields) if fields else None


def _rename_observation_event(event, value_subst, rename):
    """Preserve event references through existing template substitutions."""
    if event is None:
        return None
    return event.with_(
        **{
            field: value_subst.get(value, rename.get(value, value))
            for field in ("status", "upper", "lower_bound", "upper_bound")
            if isinstance(value := getattr(event, field), str)
        }
    )


def _observation_weights(options, line: int, col: int) -> str | float | None:
    """Read the named or constant power-likelihood weight of an observation."""
    option = find_option(options, "weights")
    if option is None:
        return None
    if isinstance(option.value, OptionName):
        return option.value.value
    if isinstance(option.value, OptionNumber):
        value = option.value.value
        if math.isfinite(value) and value >= 0:
            return value
        raise CompileError(
            "observation weights must be finite and nonnegative", line, col
        )
    raise CompileError("observation weights require a value name or number", line, col)


def _rename_observation_weights(
    weights: str | float | None,
    value_subst: dict[str, str | int | float],
    rename: dict[str, str],
) -> str | float | None:
    """Preserve observation-weight references through template specialization."""
    if isinstance(weights, str):
        return value_subst.get(weights, rename.get(weights, weights))
    return weights


_MARGINALIZE_STEP_OPTION_KEYS: frozenset[str] = frozenset({"over", "reduction"})
_PROGRAM_OPTION_KEYS: frozenset[str] = frozenset({"effects", "posterior_of"})
_CONTRACTION_OPTION_KEYS: frozenset[str] = frozenset({"rule", "wiring", "share"})


def _compile_parse_call(
    node: LetExprCall, arg_fns: list[Callable[[dict], object]]
) -> Callable[[dict], object]:
    """Compile ``parse(D, input[, Plate][, (lhs, probabilities)...])``.

    The first argument names a compiled deduction and the second is its
    input: a sentence, or with a plate object as the third argument, a
    corpus of sentences, one per row, whose goal weight is the semiring
    product of the sentences'. The remaining arguments bind production
    probabilities to a grammar normalized per left-hand side, each a pair
    of a left-hand side's label and a probability vector over its
    productions; the deduction checks that they cover its groups.

    Parameters
    ----------
    node : LetExprCall
        The call.
    arg_fns : list[Callable[[dict], object]]
        Its compiled arguments.

    Returns
    -------
    Callable[[dict], object]
        The evaluator, answering a `ChartView` for a sentence and a
        `CorpusChart` for a corpus.

    Raises
    ------
    CompileError
        If the call has fewer than two arguments, a binding is not a
        pair of a string label and a value, a label is bound twice, or
        (when evaluated) the first argument is no deduction.
    """
    if len(node.args) < 2:
        raise CompileError(
            "parse() takes a deduction and its input, then optionally a plate "
            "object and (left-hand side, probabilities) pairs"
        )
    rest = list(node.args[2:])
    corpus = bool(rest) and isinstance(rest[0], LetExprVar)
    if corpus:
        rest = rest[1:]
    labels: list[str] = []
    for argument in rest:
        if not (
            isinstance(argument, LetExprTuple)
            and len(argument.items) == 2
            and isinstance(argument.items[0], LetExprString)
        ):
            raise CompileError(
                'parse() binds production probabilities as ("<left-hand side>", '
                "<probabilities>) pairs after its input and optional plate",
                argument.line,
                argument.col,
            )
        label = argument.items[0].value
        if label in labels:
            raise CompileError(
                f"parse() binds the left-hand side {label!r} twice",
                argument.line,
                argument.col,
            )
        labels.append(label)
    pair_fns = arg_fns[len(node.args) - len(rest) :]
    target_fn, input_fn = arg_fns[0], arg_fns[1]

    def _parse(env: dict) -> object:
        system = target_fn(env)
        if not isinstance(system, DeductionSystem):
            raise CompileError(
                f"parse() first arg must be a DeductionSystem, "
                f"got {type(system).__name__}"
            )
        probabilities: dict[str, torch.Tensor] | None = None
        if labels:
            probabilities = {}
            for label, pair_fn in zip(labels, pair_fns, strict=True):
                pair = pair_fn(env)
                assert isinstance(pair, tuple) and len(pair) == 2
                value = pair[1]
                tensor = (
                    value if isinstance(value, torch.Tensor) else torch.tensor(value)
                )
                probabilities[label] = tensor.reshape(tensor.shape[-1:])
        source = input_fn(env)
        if corpus:
            assert isinstance(source, Sequence)
            return system.corpus(list(source), probabilities)
        return system(source, probabilities)

    return _parse


def _value_space(space: AnySpace) -> AnySpace | None:
    """The space a later step reads a drawn value at.

    Parameters
    ----------
    space : AnySpace
        The codomain of the draw.

    Returns
    -------
    AnySpace | None
        The space, or ``None`` for one whose width only the data fix, so
        that a reader takes the width from the value.
    """
    return None if isinstance(space, OpenSimplex) else space


class _ProgramsMixin:
    """Mixin: program / contraction / define compilation methods.

    The compiler base supplies every environment slot below; the
    annotations let the type checker verify each access from a
    mixin method.
    """

    _family_catalog: FamilyCatalog | None
    _distribution_families: Mapping[str, DistributionFamily]
    _algebra: CompositionRule
    _morphisms: dict
    _objects: dict[str, SetObject]
    _spaces: dict[str, ContinuousSpace]
    _output_expr: Expr | None
    _groups: dict[str, list[str]]
    _program_templates: dict[str, ProgramDecl]
    _program_decls: dict[str, ProgramDecl]
    _instantiated_program_contracts: dict[str, tuple[ProgramEntry, StaticSubstitution]]
    _call_refusals: dict[str, CompileError]
    _qiec_gaps: dict[str, ProgramGapError]
    _forms: FirstOrderForms | None
    _lowered_site_plates: dict[str, dict[str, PlateShape]]
    _lowered_value_extents: dict[str, dict[str, tuple[int, ...]]]
    _lowered_step_names: dict[str, dict[str, str]]
    _step_names_stack: list[dict[str, str]]
    _parameter_space_stack: list[dict[str, AnySpace]]
    _sampleable_context_stack: list[
        dict[tuple[str, str], tuple[ContinuousMorphism, str]]
    ]
    _value_extents_stack: list[dict[str, tuple[int, ...]]]
    _alignment_stack: list[dict[str, dict[tuple[str | int, ...], LawArgument]]]
    _site_plate_stack: list[dict[str, PlateShape]]
    _contractions: dict
    _transformations: dict
    _trans_singletons: dict
    _trans_constructors: dict
    _module: Module
    _latent_networks: dict[str, LearnedFunction]
    _scan_step_declarations: dict[str, ProgramDecl]
    _scan_step_programs: dict[str, MonadicProgram]
    _scan_initial_states: dict[str, torch.nn.Parameter]
    _shares: Module
    _site_ties: SiteTies | None
    _drawn_sites: dict[tuple[str, str], tuple[str, tuple[str, str]]]

    def _declared_site_ties(self) -> SiteTies:
        """The sharing the program's ``share`` statements declare.

        Returns
        -------
        SiteTies
            The tied sample sites and parameter owners.

        Raises
        ------
        CompileError
            At a ``share`` whose sides do not correspond.
        """
        if self._site_ties is None:
            try:
                self._site_ties = site_ties(self._shares)
            except ShareError as error:
                raise CompileError(
                    str(error), error.statement.line, error.statement.col
                ) from error
        return self._site_ties

    # ``_resolve_type``, ``_resolve_any_space``, ``_resolve_index_size``
    # come from `_ResolutionMixin` via the ``Compiler`` MRO.

    @property
    @abstractmethod
    def qiec_module(self) -> QiecModule | None:
        """The checked QIEC module, which the compiler lowers on first access.

        Returns
        -------
        QiecModule | None
            The module, or ``None`` when the source has no QIEC surface.
        """

    @property
    def _ungrouped_marg_bodies(
        self,
    ) -> dict[
        int,
        tuple[
            str,
            str,
            tuple[DrawArgName | DrawArgIndex | str, ...],
            tuple[ProgramStep, ...],
            ObjectExpr | None,
        ],
    ]:
        """Per-marker record of an ungrouped ``marginalize`` block's body.

        Keyed by ``id`` of the placeholder `GroupedMarginalizeStep`
        emitted for an ungrouped block, each entry carries the
        ``(latent_name, prior_family, prior_args, body_steps, index)`` the
        compile pass needs to build the block's integrated score
        closure. Populated lazily so the base compiler's ``__init__``
        stays agnostic to this mixin's state.
        """
        cache = self.__dict__.get("_ungrouped_marg_cache")
        if cache is None:
            cache = {}
            self.__dict__["_ungrouped_marg_cache"] = cache
        return cache

    def _ungrouped_block_reads(self, marker: GroupedMarginalizeStep) -> frozenset[str]:
        """The names an ungrouped block reads and does not bind.

        Parameters
        ----------
        marker : GroupedMarginalizeStep
            The placeholder of the block.

        Returns
        -------
        frozenset[str]
            The free names of its prior and its body, nested blocks
            included.
        """
        latent, _, prior, body, _ = self._ungrouped_marg_bodies[id(marker)]
        reads: set[str] = set(_arg_names(prior))
        bound = {latent}
        for step in body:
            if isinstance(step, LetStep | ScoreStep):
                reads |= _let_expr_reads(step.value) - bound
                bound.add(step.name)
            elif isinstance(step, GroupedMarginalizeStep):
                reads |= self._ungrouped_block_reads(step) - bound
            elif isinstance(step, DrawStep | VectorisedObserveStep):
                names = set(_arg_names(tuple(step.args or ())))
                if isinstance(step.weights, str):
                    names.add(step.weights)
                if step.event is not None:
                    names.update(step.event.names())
                if isinstance(step, VectorisedObserveStep):
                    names |= {
                        name
                        for name in (step.index_map_var, *(step.index_map_axes or ()))
                        if name is not None
                    }
                reads |= names - bound
        return frozenset(reads)

    def _surface_to_bind(self, step: ProgramStep) -> ProgramStep:
        """Normalize surface `SampleStep` / `ObserveStep`
        / `MarginalizeStep` nodes into `BindStep` IR.

        The surface grammar emits one node per step keyword for clarity;
        the compiler is structured around the unified `BindStep`
        with a ``mode`` discriminator. This translator is the seam: it
        is the only place the surface step kinds appear inside the
        compiler.

        Before normalising, sugar families are desugared to their
        canonical operator-algebra form (`TruncatedNormal` ->
        `Restrict(Normal, low, high)`, etc.) via
        [`desugar_step`][quivers.dsl.compiler.sugar.desugar_step], so
        downstream IR walks the single operator vocabulary.
        """
        if isinstance(step, SampleStep | ObserveStep | MarginalizeStep):
            template = self._program_templates.get(step.morphism)
            if template is not None:
                from quivers.dsl.program_templates import (
                    TemplateError,
                    validate_program_application,
                )

                try:
                    validate_program_application(
                        template, step.args or (), static_arguments=step.static_args
                    )
                except TemplateError as error:
                    raise CompileError(error.message, step.line, step.col) from error
            elif step.static_args:
                raise CompileError(
                    f"{step.morphism!r} accepts no static arguments",
                    step.line,
                    step.col,
                )
        if isinstance(step, CallStep):
            # A call reaching the step compiler is a scan's step program
            # calling its cell, which compiles to a call run in place.
            return step
        if isinstance(step, (SampleStep, ObserveStep)):
            step = desugar_step(step)
        if isinstance(step, SampleStep):
            check_option_keys(
                step.options,
                _SAMPLE_STEP_OPTION_KEYS,
                owner="sample step",
                line=step.line,
                col=step.col,
            )
            return BindStep(
                vars=step.vars,
                morphism=step.morphism,
                static_args=step.static_args,
                args=step.args,
                index=step.index,
                mode="sample",
                axes=step.axes,
                bindings=step.bindings,
                line=step.line,
                col=step.col,
            )
        if isinstance(step, ObserveStep):
            check_option_keys(
                step.options,
                _OBSERVE_STEP_OPTION_KEYS,
                owner="observe step",
                line=step.line,
                col=step.col,
            )
            if len(step.vars) != 1:
                # The runtime observe path (response clamping via the
                # observations dict, VectorisedObserve, grouped
                # marginalize capture) is single-response throughout;
                # a tuple pattern on observe has no runtime meaning.
                raise CompileError(
                    f"observe takes a single variable; got ({', '.join(step.vars)})",
                    step.line,
                    step.col,
                )
            # An observe's axis-role clause arrives as options; read it
            # as the axes a sample's clause gives.
            over = get_option_name_list(
                step.options, "over", line=step.line, col=step.col
            )
            iid_over = get_option_name_list(
                step.options, "iid_over", line=step.line, col=step.col
            )
            axes = step.axes
            if axes is None and (over or iid_over):
                axes = AxisSpec(
                    over=over, iid_over=iid_over, line=step.line, col=step.col
                )
            return BindStep(
                vars=step.vars,
                morphism=step.morphism,
                static_args=step.static_args,
                args=step.args,
                index=step.index,
                mode="score",
                weights=_observation_weights(step.options, step.line, step.col),
                event=_observation_event(step.options, step.line, step.col),
                axes=axes,
                via=step.via,
                via_axes=step.via_axes,
                line=step.line,
                col=step.col,
            )
        if isinstance(step, MarginalizeStep):
            check_option_keys(
                step.options,
                _MARGINALIZE_STEP_OPTION_KEYS,
                owner="marginalize step",
                line=step.line,
                col=step.col,
            )
            return BindStep(
                vars=(step.var,),
                morphism=step.morphism,
                static_args=step.static_args,
                args=step.args,
                index=step.index,
                mode="marginal",
                scope=tuple(
                    self._surface_to_bind(s) for s in _hoist_value_calls(step.scope)
                ),
                over=step.over,
                over_objs=step.over_objs,
                reduction=step.reduction,
                line=step.line,
                col=step.col,
            )
        return step

    def _expand_bind_steps(
        self, steps: tuple[ProgramStep, ...]
    ) -> tuple[ProgramStep, ...]:
        """Translate the surface `BindStep` IR into the
        compiler's internal step-IR (`DrawStep`,
        `PlateDrawStep`, `VectorisedObserveStep`,
        `GroupedMarginalizeStep`).

        The expansion is purely a syntactic refinement: each
        BindStep dispatches on its ``mode`` and ``index`` fields
        to one of the four internal step shapes. Marginalize binds
        additionally inline a synthesized sample step for the
        coordinate, followed by the scope's recursively-expanded
        steps, followed by a `GroupedMarginalizeStep` reduction.

        ``LetStep`` passes through unchanged. The expansion
        preserves the Kleisli-arrow denotation of the program body
        — it is a reorganisation of the surface IR, not a change
        of semantics.
        """
        out: list[ProgramStep] = []
        for raw in _hoist_value_calls(steps):
            step = self._surface_to_bind(raw)
            if isinstance(step, LetStep):
                out.append(step)
                continue
            if not isinstance(step, BindStep):
                # Pass-through for any internal-IR step that has
                # already been expanded (e.g., template-inlined
                # bodies that synthesized internal steps directly).
                out.append(step)
                continue
            # Only a program takes static arguments, and a program draw is
            # refused under an index annotation where it is written and is no
            # `marginalize` form, so only a plain draw carries them.
            assert not step.static_args or (
                step.index is None and step.mode != "marginal"
            ), step
            if step.mode == "sample":
                if step.index is None:
                    out.append(
                        DrawStep(
                            vars=step.vars,
                            morphism=step.morphism,
                            static_args=step.static_args,
                            args=step.args,
                            is_observed=False,
                            axes=step.axes,
                            bindings=step.bindings,
                            line=step.line,
                            col=step.col,
                        )
                    )
                else:
                    if len(step.vars) != 1:
                        raise CompileError(
                            "indexed sample bind must bind a single name",
                            step.line,
                            step.col,
                        )
                    # The per-row codomain for a plate-draw is taken
                    # from the family's natural codomain at compile
                    # time; the IR carries a `codomain` field that
                    # the compiler's PlateDrawStep handler resolves
                    # via the family's domain/codomain dimensions.
                    # Under the unified surface, the index annotation
                    # `: A` declares the index set; the per-row codomain
                    # is implicit (taken from the family). We supply a
                    # placeholder `TypeName("1")` which the family
                    # resolver interprets as "scalar per-row codomain"
                    # (Euclidean(1)); families that declare richer
                    # codomains override this.
                    out.append(
                        PlateDrawStep(
                            name=step.vars[0],
                            index=step.index,
                            codomain=TypeName(name="1", line=step.line, col=step.col),
                            morphism=step.morphism,
                            args=step.args,
                            axes=step.axes,
                            line=step.line,
                            col=step.col,
                        )
                    )
            elif step.mode == "score":
                if step.index is None:
                    out.append(
                        DrawStep(
                            vars=step.vars,
                            morphism=step.morphism,
                            static_args=step.static_args,
                            args=step.args,
                            is_observed=True,
                            axes=step.axes,
                            weights=step.weights,
                            event=step.event,
                            line=step.line,
                            col=step.col,
                        )
                    )
                else:
                    if len(step.vars) != 1:
                        raise CompileError(
                            "indexed observe bind must bind a single name",
                            step.line,
                            step.col,
                        )
                    out.append(
                        VectorisedObserveStep(
                            index_var=step.vars[0],
                            index_set=step.index,
                            morphism=step.morphism,
                            args=step.args,
                            response_var=step.vars[0],
                            weights=step.weights,
                            event=step.event,
                            index_map_var=step.via,
                            index_map_axes=step.via_axes,
                            axes=step.axes,
                            line=step.line,
                            col=step.col,
                        )
                    )
            elif step.mode == "marginal":
                if len(step.vars) != 1:
                    raise CompileError(
                        "marginalize bind must bind a single name",
                        step.line,
                        step.col,
                    )
                # Grouped form: `over G` (single plate) or
                # `over G * H` (product grouping plate). The
                # index map data lives on each observe inside the
                # body via that observe's `via <idx>` (or
                # `via product(...)`) clause; the header carries
                # only the grouping plate.
                has_over = step.over is not None or step.over_objs is not None
                has_grouping = has_over
                # Normalize the grouping plate into tuple form so
                # the downstream code handles single + product
                # uniformly.
                over_names: tuple[str, ...] | None = None
                if step.over_objs is not None:
                    over_names = step.over_objs
                elif step.over is not None:
                    over_names = (step.over,)
                # Resolve the per-class size from the latent's index
                # annotation when present. The grouped form requires
                # an explicit `: K` annotation so the prior's class
                # axis can be sized at compile time.
                class_size = 0
                if step.index is not None:
                    if isinstance(step.index, TypeName):
                        nm = step.index.name
                        if nm.isdigit():
                            class_size = int(nm)
                        elif nm in self._objects:
                            class_size = int(self._objects[nm].size)
                if has_over and class_size == 0:
                    raise CompileError(
                        "grouped marginalize requires an explicit class-set "
                        "annotation, as in `marginalize c : K <- "
                        "Categorical(probs=weights) [over=G]`, so the class "
                        "axis is sized at compile time",
                        step.line,
                        step.col,
                    )
                if over_names is not None:
                    for nm in over_names:
                        if nm not in self._objects:
                            raise CompileError(
                                f"grouped marginalize: `over` object "
                                f"{nm!r} is not a declared object",
                                step.line,
                                step.col,
                            )
                # Reduction defaults to logsumexp when unspecified.
                reduction = step.reduction or "logsumexp"
                if reduction not in ("logsumexp", "sum", "mean"):
                    raise CompileError(
                        f"grouped marginalize: unknown reduction "
                        f"{reduction!r}; expected one of logsumexp, "
                        f"sum, mean",
                        step.line,
                        step.col,
                    )
                # Extract the categorical prior's probability or logits tensor.
                probs_var: str | None = None
                probs_indices: tuple[str, ...] = ()
                parameterization: Literal["probs", "logits"] = "probs"
                if has_over:
                    if not step.args:
                        raise CompileError(
                            "grouped marginalize requires the latent's "
                            "categorical family to carry an explicit argument, "
                            "as in `marginalize c : K <- "
                            "Categorical(probs=weights) [over=G]`",
                            step.line,
                            step.col,
                        )
                    first = step.args[0]
                    if not isinstance(first, DrawArgNamed) or (
                        len(step.args) != 1
                        or first.parameter not in ("probs", "logits")
                    ):
                        raise CompileError(
                            "Categorical requires exactly one explicit "
                            "parameterization; use probs=... or logits=...",
                            step.line,
                            step.col,
                        )
                    parameterization = first.parameter
                    first = first.value
                    # `first` is a `DrawArg` tagged variant on the
                    # widened AST. A `DrawArgName` carries the
                    # identifier text and a `DrawArgIndex` a probs
                    # tensor gathered by enclosing latents; other
                    # variants (literal, nested distribution call,
                    # list literal) are not admissible as the probs
                    # argument.
                    if isinstance(first, DrawArgName):
                        probs_var = first.text
                    elif isinstance(first, DrawArgIndex):
                        probs_var = first.name
                        probs_indices = plain_indices(first)
                    elif isinstance(first, str):
                        probs_var = first
                    else:
                        raise CompileError(
                            "grouped marginalize: the categorical family's "
                            "first argument must be a named probs tensor, "
                            f"indexed or not (got literal {first!r})",
                            step.line,
                            step.col,
                        )
                # Introduce the coordinate. A *grouped* marginalize
                # block seeds the latent with the implicit
                # class-index vector ``torch.arange(K)`` so any
                # downstream let-step that references the latent
                # broadcasts across the class axis; the terminal
                # observe in the body (rewritten below) overwrites
                # that slot with the per-(N, K) log-likelihood the
                # marginalize step consumes. An *ungrouped* block
                # integrates the latent out analytically: the body
                # is re-scored at each value in the prior's support
                # and the per-class log-likelihoods are combined with
                # the log-prior under the reduction, so the block
                # emits a single integrated score step rather than a
                # live latent draw and a separately-scored observe.
                latent_name = step.vars[0]
                if not has_grouping:
                    ungrouped_scope = self._expand_bind_steps(
                        step.scope if step.scope is not None else ()
                    )
                    # Partition the body: deterministic lets, scores, the
                    # terminal observe and the blocks nested in the body
                    # drive the marginal score (they are re-evaluated at
                    # each value of the latent's support, and what they add
                    # is weighed inside the reduction), while any inner
                    # latent samples that do not participate in the
                    # marginal are emitted into the main IR and scored as
                    # ordinary latents. A nested block that reads nothing
                    # this one binds is a constant factor of a sum over
                    # the latent, so it is a block of its own.
                    marg_body: list[ProgramStep] = []
                    block_names = {
                        latent_name,
                        *(
                            scoped.name
                            for scoped in ungrouped_scope
                            if isinstance(scoped, LetStep | ScoreStep)
                        ),
                    }
                    for scoped in ungrouped_scope:
                        if (
                            isinstance(scoped, LetStep | ScoreStep)
                            or (isinstance(scoped, DrawStep) and scoped.is_observed)
                            or isinstance(scoped, VectorisedObserveStep)
                            or (
                                isinstance(scoped, GroupedMarginalizeStep)
                                and id(scoped) in self._ungrouped_marg_bodies
                                and (
                                    (step.reduction or "logsumexp") != "logsumexp"
                                    or block_names & self._ungrouped_block_reads(scoped)
                                )
                            )
                        ):
                            marg_body.append(scoped)
                        else:
                            out.append(scoped)
                    marker = GroupedMarginalizeStep(
                        var_name=latent_name,
                        class_size=0,
                        probs_var=None,
                        parameterization=parameterization,
                        over_obj=None,
                        over_objs=None,
                        body_ll_var=latent_name,
                        body_observes=None,
                        reduction=step.reduction,
                        line=step.line,
                        col=step.col,
                    )
                    self._ungrouped_marg_bodies[id(marker)] = (
                        latent_name,
                        step.morphism,
                        tuple(step.args or ()),
                        tuple(marg_body),
                        step.index,
                    )
                    out.append(marker)
                    continue
                out.append(
                    GroupedLatentInitStep(
                        latent_name=latent_name,
                        class_size=class_size,
                        line=step.line,
                        col=step.col,
                    )
                )
                # Scope's steps. For a grouped block, rewrite every
                # VectorisedObserveStep in the expanded body as a
                # GroupedBodyObserveStep that writes its per-row
                # per-class log-likelihood to a dedicated env slot.
                # The surrounding GroupedMarginalizeStep's runtime callable
                # collects each slot, pairs it with that observe's
                # `via <idx>` index map, and scatter-sums each
                # contribution into the shared `(|G|, K)`
                # accumulator before the reduction.
                scope_steps = step.scope if step.scope is not None else ()
                expanded_scope = list(self._expand_bind_steps(scope_steps))
                body_observes: list[GroupedObserveEntry] = []
                for j, scoped_step in enumerate(expanded_scope):
                    if isinstance(scoped_step, VectorisedObserveStep):
                        if (
                            scoped_step.index_map_var is None
                            and scoped_step.index_map_axes is None
                        ):
                            # An observe with no index map reads its rows
                            # by the identity, which exists only when its
                            # plate is the grouping object itself.
                            assert over_names is not None
                            self._check_identity_plate(
                                scoped_step,
                                grouping_factors(over_names, self._nominal_factors_of),
                                " * ".join(over_names),
                            )
                        ll_slot = f"_grouped_ll_{latent_name}_{len(body_observes)}"
                        expanded_scope[j] = GroupedBodyObserveStep(
                            response_var=scoped_step.response_var,
                            morphism=scoped_step.morphism,
                            args=scoped_step.args,
                            index_set=scoped_step.index_set,
                            index_var=scoped_step.index_var,
                            latent_name=latent_name,
                            class_size=class_size,
                            index_map_var=scoped_step.index_map_var,
                            index_map_axes=scoped_step.index_map_axes,
                            ll_slot=ll_slot,
                            weights=scoped_step.weights,
                            event=scoped_step.event,
                            line=scoped_step.line,
                            col=scoped_step.col,
                        )
                        body_observes.append(
                            GroupedObserveEntry(
                                ll_slot=ll_slot,
                                index_map_var=scoped_step.index_map_var,
                                index_map_axes=scoped_step.index_map_axes,
                            )
                        )
                    elif (
                        isinstance(scoped_step, GroupedMarginalizeStep)
                        and scoped_step.body_ll_var == scoped_step.var_name
                    ):
                        # A block directly inside this one. Its aggregates,
                        # one per position of its plate and class of this
                        # block, are a contribution to this block's units,
                        # bound under a slot of their own.
                        inner_groups = scoped_step.over_objs or (
                            (scoped_step.over_obj,)
                            if scoped_step.over_obj is not None
                            else None
                        )
                        if inner_groups is None:
                            raise CompileError(
                                "grouped marginalize: an inner marginalize "
                                "block nested in a grouped block must carry "
                                "its own grouping plate",
                                scoped_step.line,
                                scoped_step.col,
                            )
                        ll_slot = f"_grouped_ll_{latent_name}_{len(body_observes)}"
                        expanded_scope[j] = scoped_step.with_(body_ll_var=ll_slot)
                        body_observes.append(
                            GroupedObserveEntry(
                                ll_slot=ll_slot, inner_groups=inner_groups
                            )
                        )
                if not body_observes:
                    raise CompileError(
                        "grouped marginalize: the body must "
                        "contain at least one `observe` step "
                        "(or an inner grouped marginalize) "
                        "whose per-row log-likelihood produces "
                        "the per-group accumulator's "
                        "contribution",
                        step.line,
                        step.col,
                    )
                out.extend(expanded_scope)
                # Pushforward reduction. When grouped, the
                # GroupedMarginalizeStep carries the list of per-observe
                # (ll_slot, index map) entries the runtime callable
                # consumes.
                single_over = (
                    over_names[0]
                    if over_names is not None and len(over_names) == 1
                    else None
                )
                product_overs = (
                    over_names
                    if over_names is not None and len(over_names) > 1
                    else None
                )
                out.append(
                    GroupedMarginalizeStep(
                        var_name=step.vars[0],
                        class_size=class_size,
                        probs_var=probs_var,
                        probs_indices=probs_indices,
                        parameterization=parameterization,
                        over_obj=single_over,
                        over_objs=product_overs,
                        body_ll_var=step.vars[0],
                        body_observes=tuple(body_observes),
                        reduction=step.reduction,
                        line=step.line,
                        col=step.col,
                    )
                )
            else:
                raise CompileError(
                    f"unknown bind mode {step.mode!r}",
                    step.line,
                    step.col,
                )
        return tuple(out)

    @staticmethod
    def _infer_effects(steps: tuple[ProgramStep, ...]) -> set[str]:
        """Compute the effect set actually used by ``steps``.

        Each program step contributes:

        * `DrawStep` / `PlateDrawStep` (sample shape) -> ``Sample``
        * `DrawStep` (observed) / `VectorisedObserveStep` -> ``Score``
        * `GroupedMarginalizeStep` -> ``Marginal``
        * `LetStep` -> nothing (deterministic)
        """
        actual: set[str] = set()
        for step in steps:
            if isinstance(step, (DrawStep, PlateDrawStep)):
                if isinstance(step, DrawStep) and step.is_observed:
                    actual.add("Score")
                else:
                    actual.add("Sample")
            elif isinstance(step, VectorisedObserveStep):
                actual.add("Score")
            elif isinstance(step, GroupedMarginalizeStep):
                actual.add("Marginal")
        return actual

    def _verify_effects(
        self,
        decl: ProgramDecl,
        steps: tuple[ProgramStep, ...],
        scanned: set[str],
    ) -> None:
        """Verify the program body's effects against its declaration.

        When the declaration omits the ``effects=[...]`` option, the
        effect set is inferred from the body; no check is needed.
        When it is given, the compiler enforces that the body's
        actual effects are a subset of the declared set; a declared
        ``Pure`` rejects any of ``{Sample, Score, Marginal}``.

        Parameters
        ----------
        decl : ProgramDecl
            The program.
        steps : tuple[ProgramStep, ...]
            Its expanded steps.
        scanned : set[str]
            The effects the step programs its scans run perform.

        Raises
        ------
        CompileError
            If the body performs an effect the declaration omits.
        """
        declared = get_program_effects(
            decl.options,
            line=decl.line,
            col=decl.col,
        )
        if declared is None:
            return
        actual = self._infer_effects(steps) | scanned
        if "Pure" in declared and actual:
            raise CompileError(
                f"program {decl.name!r} is declared as Pure but body "
                f"uses effects {sorted(actual)}",
                decl.line,
                decl.col,
            )
        unaccounted = actual - declared - {"Pure"}
        if unaccounted:
            raise CompileError(
                f"program {decl.name!r} body uses effects {sorted(unaccounted)} "
                f"not listed in `! {{{', '.join(sorted(declared))}}}`",
                decl.line,
                decl.col,
            )

    def _expand_template_calls(
        self, steps: tuple[ProgramStep, ...], *, preserve_names: bool = False
    ) -> tuple[ProgramStep, ...]:
        """Inline parametric-program-template call sites in a step list.

        A ``let v <- program T[statics](values)`` step whose callee ``T`` is a
        registered program supplies static and runtime arguments in
        separate lists. For a parametric program, it instantiates the
        dependent kernel at those arguments. The body of
        ``T`` is substituted (formal parameters → actual arguments)
        and α-renamed (every locally-bound name is prefixed by
        ``v$``, except the return-variable which is renamed to ``v``
        directly so the call's binding receives the template's
        return value). The renamed step list replaces the call site.

        Recursive template calls (a template body that itself calls
        another template) are handled by post-expansion: after a
        template is inlined its expanded steps are themselves
        recursively expanded, with cycle detection.
        """
        expanded: list[ProgramStep] = []
        for step in steps:
            if (
                isinstance(step, DrawStep)
                and not step.is_observed
                and (
                    step.morphism in self._program_templates
                    or step.morphism in self._program_decls
                )
            ):
                tmpl = (
                    self._program_templates.get(step.morphism)
                    or self._program_decls[step.morphism]
                )
                # The inlined body runs the callee's calls and builds its
                # records and data values as compiling the callee does:
                # lowered to steps where they can be, else refused at the
                # call by `_instantiate_template`.
                tmpl = tmpl.with_(draws=self._inline_pure_calls(tmpl))
                try:
                    refuse_standalone_cell(tmpl, step.line)
                except StepResolutionError as error:
                    raise CompileError(error.detail, step.line, step.col) from error
                bind_name = step.vars[0] if len(step.vars) == 1 else step.vars
                inst = self._instantiate_template(
                    tmpl,
                    bind_name,
                    step.args or (),
                    step,
                    static_args=step.static_args,
                    preserve_names=preserve_names,
                )
                # Recursively expand any nested template calls in the
                # inlined body.
                expanded.extend(self._expand_template_calls(inst))
                continue
            if (
                isinstance(step, PlateDrawStep)
                and step.morphism in self._program_templates
            ):
                raise CompileError(
                    f"template {step.morphism!r} cannot be called from a "
                    f"plate-draw step; use a bare 'draw' inside the template "
                    f"body for the plate or wrap the call in a per-index "
                    f"helper",
                    step.line,
                    step.col,
                )
            expanded.append(step)
        return tuple(expanded)

    def _validate_template_static_types(self, template, bindings, node) -> None:
        """Check categorical static actuals against their declared carriers."""
        types = self._static_types(template, bindings)
        for parameter in template.type_params or ():
            if isinstance(parameter, ObjectParam):
                actual = self._resolve_any_space(types[parameter.name])
                if (
                    parameter.universe == "FinSet"
                    and (
                        not isinstance(actual, SetObject)
                        or isinstance(actual, ValueSet)
                    )
                    or parameter.universe == "Space"
                    and not isinstance(actual, ContinuousSpace)
                ):
                    raise CompileError(
                        f"static object parameter {parameter.name!r} requires {parameter.universe}",
                        node.line,
                        node.col,
                    )
            if not isinstance(parameter, MorphismParam):
                continue
            name = bindings.morphisms[parameter.name]
            declaration = self._program_decls.get(name) or self._program_templates.get(
                name
            )
            if declaration is None:
                declaration = next(
                    (
                        s
                        for s in self._module.statements
                        if isinstance(s, MorphismDecl) and name in s.names
                    ),
                    None,
                )
            actual = self._morphisms.get(name)
            if declaration is None and actual is None:
                raise CompileError(
                    f"morphism {name!r} passed as {parameter.name!r} is not declared",
                    node.line,
                    node.col,
                )
            for side in ("domain", "codomain"):
                expected = self._resolve_any_space(
                    self._rename_type(getattr(parameter, side), types)
                )
                received = (
                    self._resolve_any_space(getattr(declaration, side))
                    if declaration is not None
                    else getattr(actual, side)
                )
                if expected != received:
                    raise CompileError(
                        f"morphism parameter {parameter.name!r} has incompatible {side}: {name!r} does not inhabit its declared Mor type",
                        node.line,
                        node.col,
                    )

    def _static_types(
        self, template: ProgramDecl, bindings: TemplateBindings
    ) -> dict[str, ObjectExpr]:
        """The object each static parameter of an application stands for.

        An object parameter, and any static binder whose argument names a
        declared object, stands for that object. An index binder whose
        argument's size is a number here stands for the numeral of the
        size. Any other binder stands for no object.

        Parameters
        ----------
        template : ProgramDecl
            The program applied.
        bindings : TemplateBindings
            Its application.

        Returns
        -------
        dict[str, ObjectExpr]
            The object of each such parameter.
        """
        types: dict[str, ObjectExpr] = {
            name: TypeName(name=actual) for name, actual in bindings.objects.items()
        }
        indices = {
            binder.name
            for binder in template.binders
            if isinstance(binder, QiecIndexBinder)
        }
        for name, argument in bindings.statics.items():
            if isinstance(argument, QiecTypeName) and argument.name in self._objects:
                types[name] = TypeName(name=argument.name)
                continue
            size = self._static_size(argument) if name in indices else None
            if size is not None:
                types[name] = TypeName(name=str(size))
        return types

    def _static_name(
        self,
        argument: QiecStaticArgument,
        template: ProgramDecl,
        call_site: DrawStep | ExprMorphismCall,
    ) -> DrawArgName:
        """A static argument that names an object or a morphism.

        Parameters
        ----------
        argument : QiecStaticArgument
            The argument.
        template : ProgramDecl
            The program it is passed to, for the diagnostic.
        call_site : DrawStep or ExprMorphismCall
            The draw or application, for the location.

        Returns
        -------
        DrawArgName
            The name, as the positional parameters of a program with no
            static binders read it.

        Raises
        ------
        CompileError
            If the argument is not a name.
        """
        if not isinstance(argument, QiecTypeName):
            raise CompileError(
                f"program {template.name!r} takes objects and morphisms as its "
                f"static arguments, each by name, not "
                f"{static_argument_source(argument)}",
                call_site.line,
                call_site.col,
            )
        return DrawArgName(text=argument.name, line=argument.line, col=argument.col)

    def _static_size(self, argument: QiecStaticArgument) -> int | None:
        """The number a static argument met by an index binder denotes.

        A literal is its value, a name of a finite-set object its
        cardinality, and a sum or product the sum or product of its
        operands' numbers.

        Parameters
        ----------
        argument : QiecStaticArgument
            A size argument that `validate_program_application` admitted.

        Returns
        -------
        int or None
            The number, or ``None`` when a name in it is not a declared
            finite set, such as an index binder of the enclosing program,
            whose value the steps read at run time.
        """
        return self._index_size(static_as_index(argument))

    def _index_size(self, term: QiecIndexExpr) -> int | None:
        """The number an index term built from sizes denotes here.

        Parameters
        ----------
        term : QiecIndexExpr
            A literal, a name, or a ``nat_add`` or ``nat_mul`` of such
            terms.

        Returns
        -------
        int or None
            The number, or ``None`` when a name in it is not a declared
            finite set.

        Raises
        ------
        CompileError
            If the term applies an index constructor other than the two
            size formers, which no static size argument does.
        """
        if isinstance(term, QiecIndexLiteral):
            return term.value
        if isinstance(term, QiecIndexName):
            target = self._objects.get(term.name)
            return int(target.size) if isinstance(target, SetObject) else None
        if (
            isinstance(term, QiecIndexApplication)
            and term.constructor in ("nat_add", "nat_mul")
            and len(term.arguments) == 2
        ):
            left, right = (self._index_size(item) for item in term.arguments)
            if left is None or right is None:
                return None
            return left + right if term.constructor == "nat_add" else left * right
        assert isinstance(term, QiecIndexApplication | QiecShapeIndex)
        raise CompileError(
            "a static size is a literal, a name, or a sum or product of them",
            term.line,
            term.col,
        )

    def _program_sizes(self, type_subst: dict[str, ObjectExpr]) -> StaticSubstitution:
        """Bind the sizes shared by a template's checked contract and body."""
        return StaticSubstitution(
            indices=tuple(
                (
                    name,
                    IndexLiteral(
                        value=(
                            space.size if isinstance(space, SetObject) else space.dim
                        ),
                        sort=NAT,
                    ),
                )
                for name, value in type_subst.items()
                for space in (self._resolve_any_space(value),)
            )
        )

    def _instantiate_template(
        self,
        tmpl: ProgramDecl,
        bind_name: str | tuple[str, ...],
        args: tuple,
        call_site: DrawStep,
        *,
        static_args: tuple[QiecStaticArgument, ...] = (),
        preserve_names: bool = False,
    ) -> tuple[ProgramStep, ...]:
        """Realise one call site of a parametric program template.

        Categorical denotation: given the dependent kernel
        :math:`\\Pi (p_i : P_i).\\ \\mathbf{Kern}(\\mathrm{dom}(p),\\, \\mathrm{cod}(p))`
        carried by ``tmpl``, return the concrete Kern-morphism at
        ``args`` (a section of the family). The morphism is
        represented as the renamed step list whose internal latents
        contribute their own factors to the caller's joint kernel,
        with the return-variable renamed to ``bind_name`` so the
        call's binding receives the template's output value.

        Substitution + α-renaming together realise the categorical
        substitution lemma: substituting actuals for formals
        commutes with denotation up to renaming-equivalence.
        """
        if tmpl.name in self._call_refusals:
            # Keep the source computation's located refusal before freshening
            # its locals; generated aliases are not names the user can edit.
            self._refuse_computation_calls(tmpl.name, tmpl.draws)
        # The draw's bindings of the program's input labels: each free name
        # the program reads is the caller's name or number the draw binds.
        labels = call_site.bindings
        if (
            tmpl.value_parameters
            or tmpl.binders
            or isinstance(bind_name, tuple)
            or not tmpl.type_params
        ):
            binders = (bind_name,) if isinstance(bind_name, str) else bind_name
            prefix = "_".join(binders)
            from quivers.dsl.program_templates import (
                TemplateError,
                runtime_program_parameters,
                static_program_parameters,
                template_bindings,
            )

            arguments = tuple(
                argument
                if isinstance(argument, DrawArg)
                else DrawArgName(text=argument)
                if isinstance(argument, str)
                else DrawArgScalar(value=argument)
                for argument in args
            )
            bound = {
                argument.text: LetExprVar(name=argument.text)
                for argument in arguments
                if isinstance(argument, DrawArgName)
            }
            try:
                bindings = template_bindings(
                    tmpl,
                    arguments,
                    bound,
                    static_arguments=static_args,
                    labels=labels,
                )
                self._validate_template_static_types(tmpl, bindings, call_site)
                objects = dict(bindings.objects)
                for parameter, argument in zip(
                    static_program_parameters(tmpl), static_args, strict=True
                ):
                    if not isinstance(parameter, QiecIndexBinder):
                        continue
                    if (
                        isinstance(argument, QiecTypeName)
                        and argument.name in self._objects
                    ):
                        objects[parameter.name] = argument.name
                        continue
                    size = self._static_size(argument)
                    if size is not None:
                        object_name = (
                            f"__qvr_static${tmpl.name}${prefix}${parameter.name}${size}"
                        )
                        self._objects[object_name] = FinSet(
                            name=object_name, cardinality=size
                        )
                        objects[parameter.name] = object_name
                # Capture actuals once before substitution. Apart from preserving
                # argument evaluation, aliases make indexed tensor inputs usable
                # without copying or repeatedly evaluating their expressions.
                values = dict(bindings.values)
                captures = []
                for parameter in runtime_program_parameters(tmpl):
                    if isinstance(values[parameter.name], LetExprVar | LetExprLiteral):
                        continue
                    alias = f"{prefix}$arg${parameter.name}"
                    captures.append(LetStep(name=alias, value=values[parameter.name]))
                    values[parameter.name] = LetExprVar(name=alias)
                bindings = bindings.with_(objects=objects, values=values)
                sizes = self._program_sizes(
                    {name: TypeName(name=target) for name, target in objects.items()}
                )
                tmpl = tmpl.with_(draws=_specialize_terms(tmpl.draws, sizes))
                return self._expand_bind_steps(
                    (
                        *captures,
                        *instantiate_tied(
                            tmpl,
                            binders,
                            bindings,
                            self._declared_site_ties(),
                            self._drawn_sites,
                            preserve_names=preserve_names,
                        ),
                    )
                )
            except TemplateError as error:
                raise CompileError(
                    error.message, call_site.line, call_site.col
                ) from error

        assert isinstance(bind_name, str)
        type_params = tmpl.type_params or ()
        # A program with no static binders takes objects and morphisms as
        # its statics, each by name, positionally before its values.
        positional = (
            *(self._static_name(argument, tmpl, call_site) for argument in static_args),
            *args,
        )
        if len(positional) != len(type_params):
            raise CompileError(
                f"template {tmpl.name!r} expects {len(type_params)} arguments, "
                f"got {len(positional)}",
                call_site.line,
                call_site.col,
            )
        from quivers.dsl.program_templates import (
            TemplateError,
            static_program_parameters,
            template_bindings,
        )

        actuals = tuple(
            argument
            if isinstance(argument, DrawArg)
            else DrawArgName(text=argument)
            if isinstance(argument, str)
            else DrawArgScalar(value=argument)
            for argument in args
        )
        try:
            checked_bindings = template_bindings(
                tmpl,
                actuals,
                {},
                static_arguments=static_args,
                labels=labels,
            )
        except TemplateError as error:
            raise CompileError(error.message, call_site.line, call_site.col) from error
        self._validate_template_static_types(tmpl, checked_bindings, call_site)
        # Build the parameter-substitution environment.
        type_subst: dict[str, ObjectExpr] = {}
        morphisms: dict[str, str] = {}
        value_subst: dict[str, str | int | float] = {
            binding.label: binding.value.name
            if isinstance(binding.value, LetExprVar)
            else cast(LetExprLiteral, binding.value).value
            for binding in labels
        }
        for param, arg in zip(type_params, positional):
            if isinstance(param, ObjectParam):
                # `DrawArgName` carries the identifier text; a bare
                # `str` remains admissible for legacy synthetic
                # steps. Anything else is a literal or nested
                # distribution call, not a valid type-name argument.
                if isinstance(arg, DrawArgName):
                    arg = arg.text
                elif not isinstance(arg, str):
                    raise CompileError(
                        f"template {tmpl.name!r}: parameter {param.name!r} "
                        f"({param.universe}) requires a type-name argument, "
                        f"got {arg!r}",
                        call_site.line,
                        call_site.col,
                    )
                type_subst[param.name] = TypeName(
                    name=arg, line=call_site.line, col=call_site.col
                )
            elif isinstance(param, ScalarParam):
                # A scalar parameter admits either a numeric literal
                # (`DrawArgScalar`) or a bound-name reference
                # (`DrawArgName`). Legacy `str` / `float` values from
                # compiler-synthesized call sites are equally
                # admissible.
                if isinstance(arg, DrawArgName):
                    value_subst[param.name] = arg.text
                elif isinstance(arg, DrawArgScalar):
                    value_subst[param.name] = arg.value
                elif isinstance(arg, str):
                    value_subst[param.name] = arg
                else:
                    value_subst[param.name] = arg
            elif isinstance(param, MorphismParam):
                if isinstance(arg, DrawArgName):
                    arg = arg.text
                elif not isinstance(arg, str):
                    raise CompileError(
                        f"template {tmpl.name!r}: parameter {param.name!r} : "
                        f"Mor[...] expects a morphism name, got {arg!r}",
                        call_site.line,
                        call_site.col,
                    )
                if arg not in self._morphisms and arg not in self._program_templates:
                    raise CompileError(
                        f"template {tmpl.name!r}: parameter {param.name!r}: "
                        f"morphism {arg!r} is not declared",
                        call_site.line,
                        call_site.col,
                    )
                value_subst[param.name] = arg
                morphisms[param.name] = arg
            else:
                raise CompileError(
                    f"template {tmpl.name!r}: unknown parameter kind for "
                    f"{getattr(param, 'name', '?')!r}",
                    call_site.line,
                    call_site.col,
                )
        # The return variable (if a single identifier) receives the
        # call's binding name directly; other locals are namespaced.
        return_var = tmpl.return_vars[0] if len(tmpl.return_vars) == 1 else None
        # Expand the template body's BindStep IR into the
        # compiler's internal step shapes first (so the rename pass
        # operates on a uniform IR).
        substitution = self._program_sizes(type_subst)
        expanded_body = self._expand_bind_steps(
            _specialize_terms(tmpl.draws, substitution)
        )
        self._refuse_computation_calls(tmpl.name, expanded_body)
        # The names the body binds (latents drawn, plate draws, lets, observe
        # loop variables) are α-renamed to live in the caller's namespace. The
        # lets the expansion adds for computed draw arguments are among them.
        local_names = self._collect_template_local_names(tmpl) | {
            step.name for step in expanded_body if isinstance(step, LetStep)
        }
        rename: dict[str, str] = {}
        for nm in local_names:
            if nm == return_var:
                rename[nm] = bind_name
            else:
                rename[nm] = f"{bind_name}${nm}"
        # Walk the expanded body, applying parameter substitution +
        # α-renaming step by step.
        return tuple(
            self._rename_step(step, type_subst, value_subst, rename, morphisms)
            for step in expanded_body
        )

    def _inline_pure_calls(self, decl: ProgramDecl) -> tuple[ProgramStep, ...]:
        """Lower every call of a computation to compiled runtime steps.

        A call of a pure computation becomes let steps (its calls of pure
        computations inlined in turn, an ``if`` between pure branches as
        ``select``), by the analysis the transpile planner shares; a call
        of a computation whose only requests are the program's ``Random``
        and ``Score`` runs in place, its sites named ``y$label``; and
        ``traverse`` maps over its items, a drawing callee as plated
        draws (see `lower_calls`). A call that cannot be lowered is left
        in place, and its located refusal is kept under the program's
        name, which fitting the program or instantiating it raises.

        A let that builds a record or reads a field of a bound record is
        lowered from its checked form too, which holds the record as the
        product of its fields, and so is a let that builds a data value (a
        constructor, a variant, or an element of a positional sum), which
        the compiled runtime holds as its tag over its operands.

        Parameters
        ----------
        decl : ProgramDecl
            The program, whose steps are searched through marginalization
            scopes.

        Returns
        -------
        tuple[ProgramStep, ...]
            The steps with every lowerable call lowered.
        """
        program, steps = decl.name, decl.draws
        parameters = frozenset(
            parameter.name for parameter in decl.value_parameters
        ) | frozenset(decl.params or ())
        module = self._available_qiec_module()
        if module is not None and not module.gap:
            steps = _hoist_computation_calls(
                steps, frozenset(item.name for item in module.computations)
            )
        if (
            not _calls_a_computation(steps, getattr(self, "_deductions", None))
            and not has_structural_lets(steps, parameters)
            and (
                module is None
                or not (
                    draws_a_law(
                        steps, frozenset(item.name for item in module.computations)
                    )
                    or names_elements(module, program, steps)
                )
            )
        ):
            return steps
        forms = self._forms
        if module is None or forms is None or module.gap:
            return steps
        cards = {
            name: obj.cardinality
            for name, obj in self._objects.items()
            if isinstance(obj, FinSet)
        }
        applied = self._instantiated_program_contracts.get(program)
        if applied is not None and applied[0].name != program:
            # A template's application compiles the body lowered when the
            # template was declared, after `_compile_program_template_call`
            # refused any call left in it, so no step of it is lowered here.
            # The checked module has no program of its generated name to
            # lower one from.
            raise CompileError(
                f"the application of program {applied[0].name!r} has a step "
                "that was not lowered with its declaration",
                decl.line,
                decl.col,
            )
        lowered, refusal, site_plates, extents = lower_calls(
            program,
            steps,
            forms.of(program),
            cards,
            _names_in(steps) | parameters,
        )
        if refusal is not None:
            self._call_refusals[program] = refusal
        self._lowered_site_plates[program] = site_plates
        self._lowered_value_extents[program] = extents
        self._lowered_step_names[program] = _written_step_names(decl, lowered)
        return lowered

    def _draws_at_statics(self, steps: tuple[ProgramStep, ...]) -> bool:
        """Whether a body draws a declared distribution at written sizes.

        The compiled runtime builds a family from its arguments, whose
        shapes give a declared family's binders. A draw that writes the
        binders runs as the program's checked computation, whose laws carry
        them.

        Parameters
        ----------
        steps : tuple[ProgramStep, ...]
            The body, whose marginalization scopes are searched too.

        Returns
        -------
        bool
            Whether one does.
        """
        return any(
            isinstance(step, SampleStep | ObserveStep | MarginalizeStep)
            and (
                bool(step.static_args)
                and step.morphism not in self._program_templates
                and step.morphism in self._distribution_families
                or isinstance(step, MarginalizeStep)
                and self._draws_at_statics(step.scope)
            )
            for step in steps
        )

    def _draws_checked_tensors(
        self, steps: tuple[ProgramStep, ...], visited: frozenset[str]
    ) -> bool:
        """Whether a program these steps draw from runs only as checked.

        ``let x <- program sub(...)`` runs ``sub``'s body in place, so the
        drawing program runs as its checked computation when ``sub``, or a
        program ``sub`` draws from, does: it writes checked tensors, or ends
        in a computation, which has no compiled step.

        Parameters
        ----------
        steps : tuple[ProgramStep, ...]
            The body, whose marginalization scopes are searched too.
        visited : frozenset[str]
            The programs whose bodies enclose these steps.

        Returns
        -------
        bool
            Whether one does.
        """
        for step in steps:
            if isinstance(step, MarginalizeStep):
                if self._draws_checked_tensors(step.scope, visited):
                    return True
                continue
            if not (
                isinstance(step, SampleStep)
                and step.operation == "program"
                and step.morphism not in visited
            ):
                continue
            callee = self._program_templates.get(
                step.morphism
            ) or self._program_decls.get(step.morphism)
            if callee is None:
                continue
            name = callee.name
            if callee.return_computation is not None:
                return True
            if _writes_checked_tensors(
                callee,
                has_finite_arrow_type=self._has_finite_arrow_type,
                has_checked_arrow_operations=lambda name=name: (
                    self._has_checked_arrow_operations(name)
                ),
            ) or self._draws_checked_tensors(callee.draws, visited | {name}):
                return True
            if self._draws_at_statics(callee.draws):
                return True
        return False

    def _drawn_program_refusal(
        self,
        steps: tuple[ProgramStep, ...],
        visited: frozenset[str] = frozenset(),
    ) -> CompileError | None:
        """Why a body's draws from programs keep a call the runtime cannot run.

        A ``let x <- program sub(...)`` step inlines ``sub``'s body with
        its calls lowered as compiling ``sub`` lowers them. When a call
        stays (``sub`` itself runs as its checked computation), the
        inlined body has no compiled step for it, so the drawing program
        runs as its checked computation too, as a program that writes the
        call itself does.

        Parameters
        ----------
        steps : tuple[ProgramStep, ...]
            The body, whose marginalization scopes are searched too.
        visited : frozenset[str]
            The programs whose bodies enclose these steps, which are not
            searched again.

        Returns
        -------
        CompileError | None
            The located reason the first such call cannot be fit, or
            ``None`` when every drawn program's calls are lowered.
        """
        for step in steps:
            if isinstance(step, MarginalizeStep):
                found = self._drawn_program_refusal(step.scope, visited)
                if found is not None:
                    return found
                continue
            if not (
                isinstance(step, SampleStep)
                and step.operation == "program"
                and step.morphism not in visited
            ):
                continue
            callee = self._program_templates.get(
                step.morphism
            ) or self._program_decls.get(step.morphism)
            if callee is None:
                continue
            draws = callee.draws
            if _first_call_step(draws) is not None:
                draws = self._inline_pure_calls(callee)
            call = _first_call_step(draws)
            if call is not None:
                return self._call_refusals.get(callee.name) or CompileError(
                    f"program {callee.name!r} cannot be fit on the compiled "
                    f"runtime: `let {call.name} <- {call.call.callee}(...)` has "
                    f"no compiled step. The program still runs on the reference "
                    f"machine",
                    call.line,
                    call.col,
                )
            found = self._drawn_program_refusal(draws, visited | {callee.name})
            if found is not None:
                return found
        return None

    def _refuse_computation_calls(
        self, program: str, steps: tuple[ProgramStep, ...]
    ) -> None:
        """Refuse to instantiate a program that keeps a call of a computation.

        The runtime compiler instantiates a template's steps in place,
        and a call it could not lower to steps has no step to run as.

        Parameters
        ----------
        program : str
            The program instantiated.
        steps : tuple[ProgramStep, ...]
            Its steps, after its calls were lowered.

        Raises
        ------
        CompileError
            The refusal recorded when the call was lowered, located at
            the call and saying why it cannot be fit.
        """
        call = _first_call_step(steps)
        if call is None:
            return
        refusal = self._call_refusals.get(program)
        if refusal is not None:
            raise refusal
        raise CompileError(
            f"program {program!r} runs `let {call.name} <- {call.call.callee}"
            f"(...)`, which the runtime compiler cannot instantiate in place",
            call.line,
            call.col,
        )

    def _collect_template_local_names(self, tmpl: ProgramDecl) -> set[str]:
        """All names bound inside the template body (latents + lets).

        Walks the surface step IR (``SampleStep`` / ``ObserveStep`` /
        ``MarginalizeStep`` / ``LetStep``) and contributes every
        locally-bound name to the alpha-renaming set. Also handles
        the internal IR (``BindStep`` / ``DrawStep`` /
        ``PlateDrawStep`` / etc.) so the same routine can be called
        on already-expanded step lists.
        """
        out: set[str] = set()

        def _walk(steps):
            for step in steps:
                if isinstance(step, SampleStep):
                    out.update(step.vars)
                elif isinstance(step, ObserveStep):
                    out.update(step.vars)
                elif isinstance(step, MarginalizeStep):
                    out.add(step.var)
                    if step.scope:
                        _walk(step.scope)
                elif isinstance(step, BindStep):
                    out.update(step.vars)
                    if step.scope is not None:
                        _walk(step.scope)
                elif isinstance(step, (LetStep, ScoreStep, CallStep)):
                    out.add(step.name)
                # Internal IR (post-expand) — also covered, for the
                # case where _collect_local_names is invoked on
                # already-expanded steps.
                elif isinstance(step, DrawStep):
                    out.update(step.vars)
                elif isinstance(step, PlateDrawStep):
                    out.add(step.name)
                elif isinstance(step, VectorisedObserveStep):
                    out.add(step.index_var)
                    if step.response_var:
                        out.add(step.response_var)
                elif isinstance(step, GroupedMarginalizeStep):
                    out.add(step.var_name)
                    if step.body_ll_var is not None:
                        out.add(step.body_ll_var)
                elif isinstance(step, GroupedLatentInitStep):
                    out.add(step.latent_name)
                elif isinstance(step, GroupedBodyObserveStep):
                    out.add(step.index_var)
                    if step.response_var:
                        out.add(step.response_var)
                    if step.latent_name:
                        out.add(step.latent_name)

        _walk(tmpl.draws)
        return out

    def _rename_type(
        self, texpr: ObjectExpr, type_subst: dict[str, ObjectExpr]
    ) -> ObjectExpr:
        """Substitute object parameters inside a type expression."""
        from quivers.dsl.program_templates import (
            TemplateError,
            substitute_program_object,
        )

        try:
            return substitute_program_object(texpr, type_subst)
        except TemplateError as error:
            raise CompileError(
                error.message, getattr(texpr, "line", 0), getattr(texpr, "col", 0)
            ) from error

    def _rename_args(
        self,
        args: tuple | None,
        value_subst: dict[str, str | int | float],
        rename: dict[str, str],
    ) -> tuple | None:
        """Apply parameter substitution and alpha-renaming inside a
        draw-arg list. `args` is a tuple of `DrawArg` tagged variants
        (legacy bare `str` / `float` values also pass through). A
        `DrawArgName` whose `text` matches a substitution key is
        rewritten to the substituted value: a numeric substitute
        becomes `DrawArgScalar`, a string substitute becomes a
        `DrawArgName` with the new text.
        """
        if args is None:
            return None
        out: list = []
        for a in args:
            if isinstance(a, DrawArgNamed):
                renamed = self._rename_args((a.value,), value_subst, rename)
                assert renamed is not None
                out.append(a.with_(value=renamed[0]))
            elif isinstance(a, DrawArgDist):
                out.append(
                    a.with_(args=self._rename_args(a.args, value_subst, rename) or ())
                )
            elif isinstance(a, DrawArgList):
                out.append(
                    a.with_(items=self._rename_args(a.items, value_subst, rename) or ())
                )
            elif isinstance(a, DrawArgName):
                key = a.text
                if key in value_subst:
                    sub = value_subst[key]
                    if isinstance(sub, (int, float)) and not isinstance(sub, bool):
                        out.append(DrawArgScalar(value=sub, line=a.line, col=a.col))
                    else:
                        out.append(a.with_(text=str(sub)))
                elif key in rename:
                    out.append(a.with_(text=rename[key]))
                else:
                    out.append(a)
            elif isinstance(a, DrawArgIndex):
                # Rewrite the base name plus every index identifier
                # under the substitution / rename maps so both the
                # tensor and its indexing plate propagate through
                # template instantiation.
                new_name = a.name
                if new_name in value_subst:
                    sub = value_subst[new_name]
                    new_name = (
                        str(sub) if not isinstance(sub, (int, float)) else new_name
                    )
                elif new_name in rename:
                    new_name = rename[new_name]
                out.append(
                    a.with_(
                        name=new_name,
                        indices=tuple(
                            self._rename_let_expr(
                                index, {}, value_subst, rename, a.line, a.col
                            )
                            for index in a.indices
                        ),
                    )
                )
            elif isinstance(a, DrawArgValue):
                out.append(
                    a.with_(
                        value=self._rename_let_expr(
                            a.value, {}, value_subst, rename, a.line, a.col
                        )
                    )
                )
            elif isinstance(a, str):
                if a in value_subst:
                    out.append(value_subst[a])
                elif a in rename:
                    out.append(rename[a])
                else:
                    out.append(a)
            else:
                out.append(a)
        return tuple(out)

    def _rename_step(
        self,
        step: ProgramStep,
        type_subst: dict[str, ObjectExpr],
        value_subst: dict[str, str | int | float],
        rename: dict[str, str],
        morphisms: Mapping[str, str],
    ) -> ProgramStep:
        """Apply parameter substitution and alpha-renaming to a single step.

        Parameters
        ----------
        step : ProgramStep
            A step of the template's body.
        type_subst : dict[str, ObjectExpr]
            The object each object parameter takes.
        value_subst : dict[str, str | int | float]
            The actual each morphism and scalar parameter takes.
        rename : dict[str, str]
            The caller's name of each local the template binds.
        morphisms : Mapping[str, str]
            The declared morphism or program each morphism parameter takes,
            which a draw's statics read (`_rename_statics`).

        Returns
        -------
        ProgramStep
            The step in the caller's namespace.

        Raises
        ------
        CompileError
            If a draw's morphism is substituted by a number, or an object
            parameter a draw's statics name takes an object with no
            declared name.
        """
        if isinstance(step, DrawStep):
            new_vars = tuple(rename.get(v, v) for v in step.vars)
            new_morph = value_subst.get(step.morphism, step.morphism)
            if not isinstance(new_morph, str):
                raise CompileError(
                    f"draw step morphism {step.morphism!r} substituted to a "
                    f"non-string value {new_morph!r}",
                    step.line,
                    step.col,
                )
            return DrawStep(
                vars=new_vars,
                morphism=new_morph,
                static_args=_rename_statics(
                    step.static_args, type_subst, morphisms, step
                ),
                args=self._rename_args(step.args, value_subst, rename),
                is_observed=step.is_observed,
                weights=_rename_observation_weights(step.weights, value_subst, rename),
                event=_rename_observation_event(step.event, value_subst, rename),
                axes=step.axes,
                bindings=tuple(
                    binding.with_(
                        value=self._rename_let_expr(
                            binding.value,
                            type_subst,
                            value_subst,
                            rename,
                            binding.line,
                            binding.col,
                        )
                    )
                    for binding in step.bindings
                ),
                line=step.line,
                col=step.col,
            )
        if isinstance(step, PlateDrawStep):
            new_morph = value_subst.get(step.morphism, step.morphism)
            if not isinstance(new_morph, str):
                raise CompileError(
                    f"plate-draw step morphism {step.morphism!r} substituted "
                    f"to a non-string value {new_morph!r}",
                    step.line,
                    step.col,
                )
            return PlateDrawStep(
                name=rename.get(step.name, step.name),
                index=self._rename_type(step.index, type_subst),
                codomain=self._rename_type(step.codomain, type_subst),
                morphism=new_morph,
                args=self._rename_args(step.args, value_subst, rename),
                axes=step.axes,
                line=step.line,
                col=step.col,
            )
        if isinstance(step, LetStep):
            return LetStep(
                name=rename.get(step.name, step.name),
                value=self._rename_let_expr(
                    step.value, type_subst, value_subst, rename, step.line, step.col
                ),
                line=step.line,
                col=step.col,
            )
        if isinstance(step, ScoreStep):
            return step.with_(
                name=rename.get(step.name, step.name),
                value=self._rename_let_expr(
                    step.value, type_subst, value_subst, rename, step.line, step.col
                ),
            )
        if isinstance(step, VectorisedObserveStep):
            new_morph = value_subst.get(step.morphism, step.morphism)
            if not isinstance(new_morph, str):
                raise CompileError(
                    f"observe step morphism {step.morphism!r} substituted to "
                    f"a non-string value {new_morph!r}",
                    step.line,
                    step.col,
                )
            return VectorisedObserveStep(
                index_var=rename.get(step.index_var, step.index_var),
                index_set=self._rename_type(step.index_set, type_subst),
                morphism=new_morph,
                args=self._rename_args(step.args, value_subst, rename),
                response_var=rename.get(step.response_var, step.response_var),
                weights=_rename_observation_weights(step.weights, value_subst, rename),
                event=_rename_observation_event(step.event, value_subst, rename),
                index_map_var=rename.get(step.index_map_var, step.index_map_var)
                if step.index_map_var is not None
                else None,
                index_map_axes=step.index_map_axes,
                axes=step.axes,
                line=step.line,
                col=step.col,
            )
        if isinstance(step, GroupedMarginalizeStep):
            renamed_probs = (
                rename.get(step.probs_var, step.probs_var)
                if step.probs_var is not None
                else None
            )
            renamed_body_ll = (
                rename.get(step.body_ll_var, step.body_ll_var)
                if step.body_ll_var is not None
                else None
            )
            renamed_body_observes: tuple[GroupedObserveEntry, ...] | None = None
            if step.body_observes is not None:
                renamed_body_observes = tuple(
                    GroupedObserveEntry(
                        ll_slot=rename.get(entry.ll_slot, entry.ll_slot),
                        index_map_var=(
                            rename.get(entry.index_map_var, entry.index_map_var)
                            if entry.index_map_var is not None
                            else None
                        ),
                        index_map_axes=(
                            tuple(rename.get(v, v) for v in entry.index_map_axes)
                            if entry.index_map_axes is not None
                            else None
                        ),
                        inner_groups=entry.inner_groups,
                    )
                    for entry in step.body_observes
                )
            return GroupedMarginalizeStep(
                var_name=rename.get(step.var_name, step.var_name),
                class_size=step.class_size,
                probs_var=renamed_probs,
                probs_indices=tuple(rename.get(v, v) for v in step.probs_indices),
                parameterization=step.parameterization,
                over_obj=step.over_obj,
                over_objs=step.over_objs,
                body_ll_var=renamed_body_ll,
                body_observes=renamed_body_observes,
                reduction=step.reduction,
                line=step.line,
                col=step.col,
            )
        if isinstance(step, GroupedLatentInitStep):
            return GroupedLatentInitStep(
                latent_name=rename.get(step.latent_name, step.latent_name),
                class_size=step.class_size,
                line=step.line,
                col=step.col,
            )
        if isinstance(step, GroupedBodyObserveStep):
            return GroupedBodyObserveStep(
                response_var=rename.get(step.response_var, step.response_var),
                morphism=step.morphism,
                args=self._rename_args(step.args, value_subst, rename),
                index_set=self._rename_type(step.index_set, type_subst)
                if step.index_set is not None
                else None,
                index_var=rename.get(step.index_var, step.index_var),
                latent_name=rename.get(step.latent_name, step.latent_name),
                class_size=step.class_size,
                index_map_var=rename.get(step.index_map_var, step.index_map_var)
                if step.index_map_var is not None
                else None,
                index_map_axes=tuple(rename.get(v, v) for v in step.index_map_axes)
                if step.index_map_axes is not None
                else None,
                ll_slot=step.ll_slot,
                weights=_rename_observation_weights(step.weights, value_subst, rename),
                event=_rename_observation_event(step.event, value_subst, rename),
                line=step.line,
                col=step.col,
            )
        raise CompileError(
            f"unsupported step kind in template body: {type(step).__name__}",
            getattr(step, "line", 0),
            getattr(step, "col", 0),
        )

    def _rename_let_expr(
        self,
        expr: LetExprNode,
        type_subst: dict[str, ObjectExpr],
        value_subst: dict[str, str | int | float],
        rename: dict[str, str],
        line: int,
        col: int,
    ) -> LetExprNode:
        """Apply parameter substitution and alpha-renaming inside a let RHS.

        The rewrite is one capture-avoiding substitution over the whole
        expression: a scalar parameter becomes its literal or the
        caller's name, a template local becomes its renamed name
        wherever it occurs (a variable, the array of an index, a call
        argument, a method receiver, a collection item, a lambda or
        factor body), a morphism parameter called as ``f(...)`` becomes
        the morphism it takes, and an object parameter in a factor
        binder's index becomes the object it takes. A lambda parameter
        or factor binder shadows a parameter or local of the same name
        and is renamed if it would capture a substituted name.

        Parameters
        ----------
        expr : LetExprNode
            The let right-hand side from the template body.
        type_subst : dict[str, ObjectExpr]
            The object each object parameter takes.
        value_subst : dict[str, str | float]
            The value each scalar or morphism parameter takes: a
            number, or the name of a bound value or a morphism.
        rename : dict[str, str]
            The caller's name of each name the template binds.
        line : int
            The source line of the step holding the expression.
        col : int
            The source column of the step holding the expression.

        Returns
        -------
        LetExprNode
            The rewritten expression.

        Raises
        ------
        CompileError
            If a parameter that takes a number is called as a function.
        TypeError
            If the expression contains a let-expression variant the
            substitution does not cover; the message names it.
        """
        values: dict[str, LetExprNode] = {}
        callees: dict[str, str] = {}
        for name, target in rename.items():
            values[name] = LetExprVar(name=target)
            callees[name] = target
        for name, sub in value_subst.items():
            if isinstance(sub, str):
                values[name] = LetExprVar(name=sub)
                callees[name] = sub
            else:
                values[name] = LetExprLiteral(value=sub, integral=isinstance(sub, int))
        for callee in free_let_callees(expr):
            if callee in value_subst and callee not in callees:
                raise CompileError(
                    f"let-expression callee {callee!r} is a parameter that "
                    f"takes the number {value_subst[callee]!r}, not a function",
                    line,
                    col,
                )

        def substitute_objects(node: LetExprNode) -> LetExprNode:
            """Rename the objects a factor's binders range over.

            Parameters
            ----------
            node : LetExprNode
                The expression.

            Returns
            -------
            LetExprNode
                The expression, its factor binders' objects renamed.
            """
            if not isinstance(node, LetExprFactor):
                return node
            return node.with_(
                binders=tuple(
                    binder.with_(index=self._rename_type(binder.index, type_subst))
                    for binder in node.binders
                )
            )

        renamed = substitute_let_expr(expr, values, callees=callees)
        return map_let_expr(renamed, substitute_objects)

    def _compile_morphism_call(self, expr: ExprMorphismCall):
        """Compile ``callee(arg1, arg2, …)`` — currently used to
        invoke a `ContractionDecl` at a define-binding site.

        Resolves ``expr.callee`` against the registered
        contractions, validates that the argument count matches
        the contraction's expected arity, resolves each argument
        against the morphism scope, and runs the einsum-style
        contraction. Returns the result as an
        `ObservedMorphism` with the contraction's declared
        domain and codomain.
        """
        contraction = self._contractions.get(expr.callee)
        if contraction is None:
            # Fall through to parametric-program template
            # invocation: ``define applied = p(f)`` is the existing
            # surface and should keep working when ``p`` is a
            # parametric program rather than a contraction.
            if expr.callee in self._program_templates:
                return self._compile_program_template_call(expr)
            raise CompileError(
                f"morphism-call: undefined {expr.callee!r}; "
                f"contractions: {sorted(self._contractions)}; "
                f"program templates: {sorted(self._program_templates)}",
                expr.line,
                expr.col,
            )
        if expr.static_args:
            raise CompileError(
                f"contraction {expr.callee!r} accepts runtime morphism arguments in parentheses",
                expr.line,
                expr.col,
            )
        if len(expr.args) != len(contraction.input_types):
            raise CompileError(
                f"contraction {expr.callee!r}: expected "
                f"{len(contraction.input_types)} arguments "
                f"({', '.join(n for n, _, _ in contraction.input_types)}), "
                f"got {len(expr.args)}",
                expr.line,
                expr.col,
            )
        resolved_morphs: list = []
        for arg_name, (param_name, exp_dom, exp_cod) in zip(
            expr.args, contraction.input_types
        ):
            if arg_name not in self._morphisms:
                raise CompileError(
                    f"contraction {expr.callee!r}: argument "
                    f"{arg_name!r} (for parameter {param_name!r}) "
                    f"is not a declared morphism",
                    expr.line,
                    expr.col,
                )
            morph = self._morphisms[arg_name]
            # Light shape check: matching numel for domain / codomain.
            if _numel_shape(morph.domain.shape) != _numel_shape(
                exp_dom.shape
            ) or _numel_shape(morph.codomain.shape) != _numel_shape(exp_cod.shape):
                raise CompileError(
                    f"contraction {expr.callee!r}: argument {arg_name!r} "
                    f"has shape {tuple(morph.domain.shape)} -> "
                    f"{tuple(morph.codomain.shape)} but parameter "
                    f"{param_name!r} declares {tuple(exp_dom.shape)} -> "
                    f"{tuple(exp_cod.shape)}",
                    expr.line,
                    expr.col,
                )
            resolved_morphs.append(morph)
        # Run the wiring.
        tensors = [m.tensor for m in resolved_morphs]
        result_tensor = contraction.wiring.apply(*tensors)
        return ObservedMorphism(
            contraction.domain,
            contraction.codomain,
            result_tensor,
            algebra=contraction.algebra,
        )

    def _make_template_invoker(self, name: str):
        """Return a Python-callable wrapper around a parametric
        program template, suitable for attaching to a compiled
        `Program` so callers can write
        ``prog.<name>(n=3)`` to specialize static parameters while
        retaining runtime inputs, or ``prog.<name>(alpha=0.5, beta=0.1)``
        to partially apply runtime scalar values. Named partial application
        does not change a parameter's static or runtime stage.
        """
        tmpl = self._program_templates[name]
        from quivers.dsl.program_templates import (
            runtime_program_parameters,
            static_program_parameters,
        )

        static_parameters = static_program_parameters(tmpl)
        value_parameters = runtime_program_parameters(tmpl)
        parameters = (*static_parameters, *value_parameters)
        static_names = tuple(p.name for p in static_parameters)
        param_names = tuple(p.name for p in parameters)
        partial_static = bool(static_parameters)

        def _invoke(*args, **kwargs) -> Program:
            if partial_static and not args and not kwargs and static_names:
                raise CompileError(
                    f"cannot infer static arguments of {name!r}: {list(static_names)}; "
                    "provide explicit arguments or bind runtime data with checked shapes",
                    tmpl.line,
                    tmpl.col,
                )
            if args and kwargs:
                raise TypeError(
                    f"template {name!r}: pass either all positional or all "
                    f"keyword arguments, not both"
                )
            if kwargs:
                missing = [
                    n
                    for n in (static_names if partial_static else param_names)
                    if n not in kwargs
                ]
                extra = [k for k in kwargs if k not in param_names]
                if missing:
                    raise TypeError(f"template {name!r} missing arguments: {missing}")
                if extra:
                    raise TypeError(
                        f"template {name!r} got unexpected arguments: {extra}"
                    )
                ordered = tuple(kwargs.get(n, n) for n in param_names)
            else:
                if partial_static and len(args) == len(static_names):
                    args = (*args, *(p.name for p in value_parameters))
                if len(args) != len(param_names):
                    raise TypeError(
                        f"template {name!r} expects {len(param_names)} "
                        f"arguments, got {len(args)}"
                    )
                ordered = args
            for parameter, argument in zip(parameters, ordered, strict=True):
                if isinstance(parameter, QiecIndexBinder):
                    if (
                        isinstance(argument, bool)
                        or not isinstance(argument, Integral)
                        or argument < 0
                    ):
                        raise TypeError(
                            f"static extent {parameter.name!r} requires a nonnegative integer"
                        )
                    continue
                scalar_kind = (
                    parameter.scalar_kind
                    if isinstance(parameter, ScalarParam)
                    else (
                        parameter.type_expr.name
                        if isinstance(parameter, QiecValueParameter)
                        and isinstance(parameter.type_expr, QiecTypeName)
                        and parameter.type_expr.name in {"Real", "Nat"}
                        else None
                    )
                )
                if scalar_kind is None:
                    if not isinstance(argument, str):
                        if isinstance(parameter, QiecValueParameter):
                            raise TypeError(
                                f"runtime value {parameter.name!r} must be supplied as data through Model.bind"
                            )
                        raise TypeError(
                            f"static parameter {parameter.name!r} requires a declared name"
                        )
                    continue
                if (
                    partial_static
                    and isinstance(argument, str)
                    and argument == parameter.name
                ):
                    continue
                if isinstance(argument, bool) or not isinstance(argument, RealNumber):
                    raise TypeError(
                        f"template {name!r}: parameter {parameter.name!r} "
                        f"requires a {scalar_kind} number"
                    )
                if scalar_kind == "Nat" and (
                    not isinstance(argument, Integral) or argument < 0
                ):
                    raise TypeError(
                        f"template {name!r}: parameter {parameter.name!r} "
                        "requires a nonnegative integer"
                    )
            normalized = tuple(str(a) if not isinstance(a, str) else a for a in ordered)
            statics: tuple[QiecStaticArgument, ...] = tuple(
                QiecIndexLiteral(value=int(a), line=tmpl.line, col=tmpl.col)
                if isinstance(a, Integral) and not isinstance(a, bool)
                else QiecTypeName(name=str(a), line=tmpl.line, col=tmpl.col)
                for a in ordered[: len(static_parameters)]
            )
            call_expr = ExprMorphismCall(
                callee=name,
                static_args=statics,
                args=normalized[len(static_parameters) :],
                line=tmpl.line,
                col=tmpl.col,
            )
            morph = self._compile_program_template_call(call_expr)
            return Program(morph)

        _invoke.__name__ = name
        _invoke.__qualname__ = f"template:{name}"
        return _invoke

    def _compile_typed_program_application(
        self,
        expr: ExprMorphismCall,
        template: ProgramDecl,
        static_arguments: tuple[QiecStaticArgument, ...],
        arguments: tuple[DrawArg, ...],
    ):
        """Compile a typed application through its checked wrapper computation."""
        from quivers.dsl.program_templates import template_bindings

        bindings = template_bindings(
            template, arguments, {}, static_arguments=static_arguments
        )
        object_substitution = self._static_types(template, bindings)
        base = f"__tmpl_apply${expr.callee}${expr.line}${expr.col}"
        unique_name = base
        suffix = 0
        while unique_name in self._morphisms:
            suffix += 1
            unique_name = f"{base}#{suffix}"
        wrapper = ProgramDecl(
            name=unique_name,
            domain=self._rename_type(template.domain, object_substitution),
            codomain=self._rename_type(template.codomain, object_substitution),
            draws=(
                SampleStep(
                    vars=template.return_vars,
                    morphism=expr.callee,
                    operation="program",
                    static_args=static_arguments,
                    args=arguments,
                    line=expr.line,
                    col=expr.col,
                ),
            ),
            return_vars=template.return_vars,
            return_labels=template.return_labels,
            options=template.options,
            line=expr.line,
            col=expr.col,
        )
        source = self._qiec_source if self._qiec_source is not None else self._module
        checked = self._lower_qiec(
            source.with_(statements=(*source.statements, wrapper))
        )
        entry = next(
            (entry for entry in checked.entries if entry.name == unique_name), None
        )
        if entry is None:
            raise CompileError(
                f"typed application of {expr.callee!r} has no checked computation",
                expr.line,
                expr.col,
            )
        cached = self._forms
        self._forms = FirstOrderForms(checked, (unique_name,))
        self._instantiated_program_contracts[unique_name] = (
            entry,
            StaticSubstitution(),
        )
        try:
            self._compile_program(wrapper)
            target = self._morphisms.pop(unique_name)
            if isinstance(target, MonadicProgram | CheckedProgram):
                self._attach_program_contract(target, checked, entry)
        finally:
            self._instantiated_program_contracts.pop(unique_name, None)
            self._forms = cached
        return target

    def _compile_program_template_call(self, expr: ExprMorphismCall):
        """Instantiate a parametric program template at a define-binding
        site: ``define applied = p[Object](value)`` substitutes the static
        actuals and supplies the runtime values in their separate stages,
        builds a synthetic specialized
        `ProgramDecl`, and compiles it into a runtime
        `MonadicProgram` morphism.

        Realises the dependent-kernel application
        :math:`\\Pi (p:P).\\ \\mathbf{Kern}(\\mathrm{dom}(p),\\, \\mathrm{cod}(p))`
        at the supplied section: the result is the concrete
        Kern-morphism the template denotes at those parameters,
        materialised as a standalone morphism rather than inlined
        into an enclosing program.
        """
        tmpl = self._program_templates[expr.callee]
        from quivers.dsl.program_templates import (
            TemplateError,
            template_bindings,
            validate_program_application,
        )

        def argument(text: str) -> DrawArg:
            try:
                return DrawArgScalar(
                    value=float(text) if any(c in text for c in ".eE") else int(text),
                    line=expr.line,
                    col=expr.col,
                )
            except ValueError:
                return DrawArgName(text=text, line=expr.line, col=expr.col)

        static_arguments = expr.static_args
        runtime_arguments = tuple(argument(text) for text in expr.args)
        try:
            validate_program_application(
                tmpl, runtime_arguments, static_arguments=static_arguments
            )
        except TemplateError as error:
            raise CompileError(error.message, expr.line, expr.col) from error
        bindings = template_bindings(
            tmpl, runtime_arguments, {}, static_arguments=static_arguments
        )
        self._validate_template_static_types(tmpl, bindings, expr)
        for argument in runtime_arguments:
            if isinstance(argument, DrawArgName) and (
                argument.text in self._objects or argument.text in self._spaces
            ):
                raise CompileError(
                    f"object {argument.text!r} is static and cannot fill a runtime parameter",
                    expr.line,
                    expr.col,
                )
        drawn = SampleStep(
            vars=tmpl.return_vars, morphism=expr.callee, operation="program"
        )
        if (
            tmpl.binders
            or any(
                not isinstance(parameter.type_expr, QiecTypeName)
                or parameter.type_expr.name not in {"Real", "Nat"}
                for parameter in tmpl.value_parameters
            )
            or self._draws_checked_tensors((drawn,), frozenset())
        ):
            return self._compile_typed_program_application(
                expr, tmpl, static_arguments, runtime_arguments
            )
        type_params = tmpl.type_params or ()
        args = (
            *(self._static_name(a, tmpl, expr).text for a in expr.static_args),
            *expr.args,
        )
        if len(args) != len(type_params):
            raise CompileError(
                f"template {expr.callee!r} expects {len(type_params)} "
                f"arguments, got {len(args)}",
                expr.line,
                expr.col,
            )
        type_subst: dict[str, ObjectExpr] = {}
        value_subst: dict[str, str | int | float] = {}
        morphisms: dict[str, str] = {}
        for param, arg in zip(type_params, args):
            if isinstance(param, ObjectParam):
                type_subst[param.name] = TypeName(
                    name=arg, line=expr.line, col=expr.col
                )
            elif isinstance(param, ScalarParam):
                # ``arg`` arrives either as a numeric literal (from a
                # Python invocation) or as a bare identifier naming a
                # let-bound scalar in the caller's scope. Numeric
                # strings parse to floats; everything else stays as a
                # name reference for the caller's bound_vars to
                # resolve at draw-site time.
                if isinstance(arg, (int, float)):
                    value_subst[param.name] = arg
                elif isinstance(arg, str):
                    try:
                        value_subst[param.name] = (
                            float(arg) if any(c in arg for c in ".eE") else int(arg)
                        )
                    except ValueError:
                        value_subst[param.name] = arg
                else:
                    raise CompileError(
                        f"template {expr.callee!r}: parameter "
                        f"{param.name!r}: scalar argument has "
                        f"unsupported type {type(arg).__name__}",
                        expr.line,
                        expr.col,
                    )
            elif isinstance(param, MorphismParam):
                if arg not in self._morphisms and arg not in self._program_templates:
                    raise CompileError(
                        f"template {expr.callee!r}: parameter "
                        f"{param.name!r}: morphism {arg!r} is not "
                        f"declared",
                        expr.line,
                        expr.col,
                    )
                value_subst[param.name] = arg
                morphisms[param.name] = arg
            else:
                raise CompileError(
                    f"template {expr.callee!r}: unknown parameter kind "
                    f"for {getattr(param, 'name', '?')!r}",
                    expr.line,
                    expr.col,
                )
        # Substitute parameters through the template body. We do not
        # α-rename locals here: the synthetic program owns its own
        # scope, so the template's local names (return-var, latents,
        # let-bindings) need no further refresh.
        substitution = self._program_sizes(type_subst)
        expanded_body = self._expand_bind_steps(
            _specialize_terms(tmpl.draws, substitution)
        )
        self._refuse_computation_calls(expr.callee, expanded_body)
        empty_rename: dict[str, str] = {}
        substituted_body = tuple(
            self._rename_step(step, type_subst, value_subst, empty_rename, morphisms)
            for step in expanded_body
        )
        returned_parameters = tuple(
            LetStep(
                name=name,
                value=(
                    LetExprLiteral(value=value)
                    if isinstance(value, float | int)
                    else LetExprVar(name=value)
                ),
            )
            for name in tmpl.return_vars
            if name in value_subst
            for value in (value_subst[name],)
        )
        substituted_body = (*returned_parameters, *substituted_body)
        synth_domain = self._rename_type(tmpl.domain, type_subst)
        synth_codomain = self._rename_type(tmpl.codomain, type_subst)
        synth_name = f"__tmpl_call${expr.callee}${expr.line}${expr.col}"
        # Defensively dodge collisions if the same call site is
        # compiled twice for any reason.
        suffix = 0
        unique_name = synth_name
        while unique_name in self._morphisms:
            suffix += 1
            unique_name = f"{synth_name}#{suffix}"
        synth = ProgramDecl(
            name=unique_name,
            params=None,
            domain=synth_domain,
            codomain=synth_codomain,
            draws=substituted_body,
            return_vars=tmpl.return_vars,
            return_labels=tmpl.return_labels,
            options=tmpl.options,
            type_params=None,
            docs=(),
            line=expr.line,
            col=expr.col,
        )
        module = self.qiec_module
        entry = (
            next((e for e in module.entries if e.name == expr.callee), None)
            if module is not None
            else None
        )
        if entry is not None:
            remaining: dict[str, ProgramParameter] = {}
            for parameter in entry.parameters:
                supplied = value_subst.get(parameter.name)
                if isinstance(supplied, float | int):
                    continue
                parameter = parameter.with_(
                    name=supplied if isinstance(supplied, str) else parameter.name,
                    type=substitute_type(parameter.type, substitution),
                )
                previous = remaining.get(parameter.name)
                if previous is not None:
                    if previous.type != parameter.type:
                        raise CompileError(
                            f"runtime actual {parameter.name!r} fills parameters of incompatible types",
                            expr.line,
                            expr.col,
                        )
                    parameter = parameter.with_(
                        role="observation"
                        if "observation" in {previous.role, parameter.role}
                        else previous.role,
                        constraint=previous.constraint or parameter.constraint,
                    )
                remaining[parameter.name] = parameter
            entry = entry.with_(
                parameters=tuple(remaining.values()),
                telescope=tuple(
                    binder
                    for binder in entry.telescope
                    if binder.name not in type_subst
                ),
                sites=tuple(
                    site.with_(batch=plate.batch, event=plate.event)
                    for site in entry.sites
                    for plate in (
                        substitute_plate(
                            PlateShape(batch=site.batch, event=site.event), substitution
                        ),
                    )
                ),
            )
            self._instantiated_program_contracts[unique_name] = (entry, substitution)
        try:
            self._compile_program(synth)
        finally:
            self._instantiated_program_contracts.pop(unique_name, None)
        target = self._morphisms.pop(unique_name)
        if (
            entry is not None
            and module is not None
            and isinstance(target, MonadicProgram)
        ):
            self._attach_program_contract(target, module, entry)
            target.host_index_bounds = {
                name: tuple(substitute_static(bound, substitution) for bound in bounds)
                for name, bounds in target.host_index_bounds.items()
            }
        return target

    def _compile_contraction(self, decl: ContractionDecl) -> None:
        """Compile a ``contraction`` declaration into a callable
        registered under ``decl.name``.

        Categorically, a contraction is an n-ary operadic morphism:
        it takes ``len(decl.inputs)`` input morphisms, contracts
        them together under the named composition rule using the
        einsum-style wiring spec, and returns a fresh morphism
        with the declared ``domain -> codomain`` typing.

        The compiled callable accepts that many input morphisms (in
        the order declared in ``decl.inputs``) and returns an
        `ObservedMorphism` whose tensor is the contraction
        result. The callable is registered in the morphism table
        so the user can invoke it like any other morphism:
        ``define out = op_apply(arg1, arg2, kernel)``.
        """
        if decl.name in self._morphisms or decl.name in self._program_templates:
            raise CompileError(
                f"contraction {decl.name!r} already declared as a morphism or program",
                decl.line,
                decl.col,
            )
        check_option_keys(
            decl.options,
            _CONTRACTION_OPTION_KEYS,
            owner=f"contraction {decl.name!r}",
            line=decl.line,
            col=decl.col,
        )
        declared_rule = get_option_name(
            decl.options,
            "rule",
            line=decl.line,
            col=decl.col,
        )
        if declared_rule is None:
            raise CompileError(
                f"contraction {decl.name!r}: required option "
                f"``rule=<NAME>`` is missing",
                decl.line,
                decl.col,
            )
        rule_name = declared_rule.lower()
        if rule_name not in _ALGEBRA_REGISTRY:
            rule_entry = find_option(decl.options, "rule")
            ln = (
                rule_entry.line
                if rule_entry is not None and rule_entry.line
                else decl.line
            )
            cl = (
                rule_entry.col
                if rule_entry is not None and rule_entry.line
                else decl.col
            )
            raise CompileError(
                f"contraction {decl.name!r}: unknown rule "
                f"{declared_rule!r}; available: "
                f"{', '.join(sorted(_ALGEBRA_REGISTRY))}",
                ln,
                cl,
            )
        rule = _ALGEBRA_REGISTRY[rule_name]
        wiring_text = get_option_string(
            decl.options,
            "wiring",
            line=decl.line,
            col=decl.col,
        )
        shared_axes = get_option_name_list(
            decl.options,
            "share",
            line=decl.line,
            col=decl.col,
        )
        if wiring_text:
            # Explicit einsum escape hatch (still supported for
            # contractions the type-driven rule can't express:
            # diagonal extraction, reorderings, etc.).
            wiring_spec = wiring_text
        else:
            try:
                wiring_spec = _infer_wiring_from_signature(
                    inputs=decl.inputs,
                    output_domain=decl.domain,
                    output_codomain=decl.codomain,
                    shared_axes=shared_axes,
                )
            except ValueError as exc:
                raise CompileError(
                    f"contraction {decl.name!r}: cannot infer wiring "
                    f"from typed signature: {exc}. Pass an explicit "
                    f'``wiring "..."`` clause or a ``share`` clause to '
                    f"disambiguate.",
                    decl.line,
                    decl.col,
                ) from exc
        try:
            wiring = EinsumWiring(rule, wiring_spec)
        except ValueError as exc:
            raise CompileError(
                f"contraction {decl.name!r}: invalid wiring {wiring_spec!r}: {exc}",
                decl.line,
                decl.col,
            ) from exc
        expected_arity = wiring.input_arity
        if expected_arity != len(decl.inputs):
            raise CompileError(
                f"contraction {decl.name!r}: wiring spec declares "
                f"{expected_arity} inputs but the parameter list "
                f"has {len(decl.inputs)}",
                decl.line,
                decl.col,
            )
        # Resolve domain / codomain object refs.
        domain_obj = self._resolve_type(decl.domain)
        codomain_obj = self._resolve_type(decl.codomain)
        # Resolve each input's domain / codomain for validation.
        input_types = [
            (
                inp.name,
                self._resolve_type(inp.input_domain),
                self._resolve_type(inp.input_codomain),
            )
            for inp in decl.inputs
        ]
        self._contractions[decl.name] = _CompiledContraction(
            name=decl.name,
            wiring=wiring,
            domain=domain_obj,
            codomain=codomain_obj,
            input_types=input_types,
            algebra=rule,
        )

    def _compile_program(
        self, decl: ProgramDecl, *, step_program: bool = False
    ) -> MonadicProgram | None:
        """Compile a monadic program block into a MonadicProgram.

        A static application or observation that runs a scan is expanded
        first, as the checked elaboration expands it: into a
        ``let h = scan(step, xs)`` over a step program, which compiles
        to a [`Scan`][quivers.continuous.Scan] step. The step program
        draws a morphism cell at the site the scan's binding names, or
        runs a program cell through a [`Call`][quivers.continuous.Call].
        The step's sites are thus sites of this program, reached once
        per position, and a name a program cell reads without binding
        it is this program's binding of that name before the scan, else
        host data.

        A program with unresolved static parameters is retained as a
        template. Its static telescope and runtime input space denote
        a dependent kernel

        .. math::

            \\Pi (p_1 : P_1) \\ldots \\Pi (p_n : P_n).\\ \\mathbf{Kern}(\\mathrm{dom}(p),\\, \\mathrm{cod}(p))

        in the indexed family of Kleisli arrows over the parameter
        category. Typed runtime parameters alone do not require static
        specialization: their program can compile directly, with scalar
        partial-application metadata retained separately. A call such as
        ``let v <- program template[Object](value)`` substitutes static actuals,
        binds runtime values, and renames local latents under the call's
        binding name before composing its steps into the caller. Distinct
        call sites thus contribute distinct factors to the joint kernel.

        Parameters
        ----------
        decl : ProgramDecl
            The declaration.
        step_program : bool
            Whether the declaration is a scan's step program, which is
            compiled for the scan that runs it rather than registered,
            and whose calls of programs run in place.

        Returns
        -------
        MonadicProgram | None
            The step program when ``step_program`` is set, else ``None``:
            the program is registered under its name.

        Raises
        ------
        CompileError
            If the declaration does not compile.
        """
        check_option_keys(
            decl.options,
            _PROGRAM_OPTION_KEYS,
            owner=f"program {decl.name!r}",
            line=decl.line,
            col=decl.col,
        )
        if decl.binders:
            self._program_templates[decl.name] = decl
            return None
        if decl.type_params is not None:
            # Parametric program — store as a template; defer body
            # compilation until each call site instantiates it.
            if decl.name in self._morphisms or decl.name in self._program_templates:
                raise CompileError(
                    f"morphism {decl.name!r} already declared",
                    decl.line,
                    decl.col,
                )
            if decl.params is not None:
                raise CompileError(
                    f"parametric program {decl.name!r} cannot also take data parameters",
                    decl.line,
                    decl.col,
                )
            self._program_templates[decl.name] = decl.with_(
                draws=self._inline_pure_calls(decl)
            )
            if any(
                not isinstance(parameter, ScalarParam) for parameter in decl.type_params
            ):
                return None
        if decl.name in self._morphisms:
            raise CompileError(
                f"morphism {decl.name!r} already declared", decl.line, decl.col
            )
        if decl.value_parameters and decl.name not in self._program_templates:
            self._program_templates[decl.name] = decl
        domain = self._resolve_any_space(decl.domain)
        codomain = self._resolve_any_space(decl.codomain)
        if decl.params is not None:
            if isinstance(domain, (ProductSet, ProductSpace)):
                if len(decl.params) != len(domain.components):
                    raise CompileError(
                        f"program has {len(decl.params)} params but domain has {len(domain.components)} components",
                        decl.line,
                        decl.col,
                    )
            elif len(decl.params) != 1:
                raise CompileError(
                    f"program has {len(decl.params)} params but domain is not a product type",
                    decl.line,
                    decl.col,
                )
        decl, scan_effects = self._expand_cell_scans(decl)
        # Read before call lowering folds a let that rebinds the parameter.
        parameter_law = parameter_law_refusal(
            decl.name,
            decl.draws,
            frozenset(parameter.name for parameter in decl.value_parameters),
        )
        # Read before call lowering makes a tabulation in a record a value.
        ranges_over_open_axis = self._available_qiec_module() is not None and any(
            self._axis_is_open(binder.axis)
            for node in _authored_nodes(decl)
            if isinstance(node, LetExprTabulation | LetExprReduction)
            for binder in node.binders
        )
        decl = decl.with_(draws=self._inline_pure_calls(decl))
        sampleable_contexts: dict[tuple[str, str], tuple[ContinuousMorphism, str]] = {}
        decl = decl.with_(
            draws=self._latent_kernel_draws(
                decl.draws,
                sampleable_contexts,
                set(decl.params or ()) | {p.name for p in decl.value_parameters},
            )
        )
        if not step_program and parameter_law is not None:
            # The reason a user reads is that of the first step with no
            # compiled form, and at one draw the parameter is the cause.
            recorded = self._call_refusals.get(decl.name)
            if recorded is None or (parameter_law.line, parameter_law.col) <= (
                recorded.line,
                recorded.col,
            ):
                self._call_refusals[decl.name] = parameter_law
        if not step_program and decl.name not in self._call_refusals:
            drawn_refusal = self._drawn_program_refusal(
                decl.draws, frozenset({decl.name})
            )
            if drawn_refusal is not None:
                self._call_refusals[decl.name] = drawn_refusal
        if not step_program and (
            decl.return_computation is not None
            or any(_marginal_draw(step) is not None for step in decl.draws)
            or _calls_a_computation(decl.draws, getattr(self, "_deductions", None))
            or self._enumerates_jointly(decl.name)
            or ranges_over_open_axis
            or decl.name in self._call_refusals
            or self._draws_at_statics(decl.draws)
            or self._draws_checked_tensors(decl.draws, frozenset({decl.name}))
            or _uses_checked_tensors(
                decl,
                axis_is_open=self._axis_is_open,
                has_finite_arrow_type=self._has_finite_arrow_type,
                has_checked_arrow_operations=lambda: self._has_checked_arrow_operations(
                    decl.name
                ),
            )
        ):
            # Named calls, marginal draws, and draws whose law the compiled
            # runtime has no steps for execute their checked computation.
            self._bind_checked_program(decl, domain, codomain)
            return None
        bound_vars: dict[str, AnySpace | None] = {}
        if decl.params is not None:
            if isinstance(domain, (ProductSet, ProductSpace)):
                for pname, factor in zip(decl.params, domain.components):
                    bound_vars[pname] = factor
            else:
                bound_vars[decl.params[0]] = domain
        # First, expand the unified surface (BindStep) into the
        # internal IR (DrawStep / PlateDrawStep / VectorisedObserveStep /
        # GroupedMarginalizeStep) that the rest of the compiler consumes.
        # The expansion translates each BindStep based on its mode +
        # index annotation, and inlines marginalize scopes.
        ir_draws = self._expand_bind_steps(decl.draws)
        # Effect-set verification: walk the expanded IR and check
        # that the declared `!` capability set is consistent with
        # the body's actual effect usage.
        self._verify_effects(decl, ir_draws, scan_effects)
        # Then expand parametric-template call sites by inlining the
        # substituted + α-renamed template body. This realises the
        # dependent-kernel application: each call site is a section
        # of the family Π(p:P).Kern(dom(p), cod(p)) at the supplied
        # arguments, contributing its own factors to the parent's
        # joint kernel.
        from quivers.dsl.program_templates import _is_standalone_application

        self._drawn_sites = {}
        expanded_draws = self._expand_template_calls(
            ir_draws, preserve_names=_is_standalone_application(decl)
        )
        chains = self._chain_cells(decl, expanded_draws)
        chain_refusal = next(
            (chain.refusal for chain in chains.values() if chain.refusal is not None),
            None,
        )
        if chain_refusal is not None:
            if step_program:
                raise chain_refusal
            # A cell that calls a computation the compiled runtime has no
            # steps for is run by the program's checked computation.
            self._call_refusals[decl.name] = chain_refusal
            self._bind_checked_program(decl, domain, codomain)
            return None
        # The widths an inline family reads its parameters at come from
        # the checked types: of the host data the program reads, and of
        # each let as its operands type it.
        parameter_spaces = self._host_data_spaces(decl.name)
        for parameter in decl.value_parameters:
            bound_vars.setdefault(parameter.name, parameter_spaces.get(parameter.name))
        instantiated = self._instantiated_program_contracts.get(decl.name)
        entry = instantiated[0] if instantiated is not None else None
        if entry is not None:
            for parameter in entry.parameters:
                if parameter.name in decl.return_vars:
                    bound_vars.setdefault(
                        parameter.name, parameter_spaces.get(parameter.name)
                    )
        self._parameter_space_stack.append(parameter_spaces)
        self._sampleable_context_stack.append(sampleable_contexts)
        self._step_names_stack.append(self._lowered_step_names.get(decl.name, {}))
        self._value_extents_stack.append(
            {
                **self._checked_value_extents(decl.name, decl.draws),
                **self._lowered_value_extents.get(decl.name, {}),
            }
        )
        self._alignment_stack.append(self._checked_alignments(decl.name))
        checked_plates: dict[str, PlateShape] = {}
        # tooling's recovery pass and a module with a recorded lowering
        # gap have no checked draw sites. Their draws use the runtime's
        # reading. A checked module without a gap must account for the draw
        # through its entry or the instantiated template's entry.
        checked_module = self._available_qiec_module()
        native = checked_module is None
        if checked_module is not None:
            instantiated = self._instantiated_program_contracts.get(decl.name)
            checked_entry = (
                instantiated[0]
                if instantiated is not None
                else next(
                    (
                        entry
                        for entry in checked_module.entries
                        if entry.name == decl.name
                    ),
                    None,
                )
            )
            if checked_entry is None:
                native = checked_module.gap is not None
                if not native:
                    raise CompileError(
                        f"the checked module has no entry for program {decl.name!r}",
                        decl.line,
                        decl.col,
                    )

            else:
                for site in checked_entry.sites:
                    plate = PlateShape(batch=site.batch, event=site.event)
                    if instantiated is not None:
                        plate = substitute_plate(plate, instantiated[1])
                    checked_plates[site.name] = plate
        # a site a lowered call draws is the callee's, named in the program
        checked_plates.update(self._lowered_site_plates.get(decl.name, {}))
        self._site_plate_stack.append(checked_plates)
        steps: list[Step] = []
        # A grouped latent is an enumeration axis, even when its extent
        # coincides with an observation plate. Track its lexical uses,
        # including through deterministic bindings, independently of shape.
        grouped_dependencies: dict[str, frozenset[str]] = {}
        class_sizes: dict[str, int] = {}
        classwise_bindings: set[str] = set()
        marginal_steps = {
            step.var_name: step
            for step in expanded_draws
            if isinstance(step, GroupedMarginalizeStep)
            and (step.over_objs or step.over_obj)
        }
        open_blocks: list[GroupedBlock] = []
        group_shapes = {
            step.var_name: tuple(
                int(self._objects[name].size)
                for name in (
                    step.over_objs
                    or ((step.over_obj,) if step.over_obj is not None else ())
                )
            )
            for step in expanded_draws
            if isinstance(step, GroupedMarginalizeStep)
            and (step.over_objs or step.over_obj)
        }
        checked_extents = self._value_extents_stack[-1]
        group_data_dependencies = {
            name: frozenset(
                latent
                for latent, shape in group_shapes.items()
                if extents[: len(shape)] == shape
            )
            for name, extents in checked_extents.items()
        }
        for step in expanded_draws:
            if isinstance(step, PlateDrawStep | VectorisedObserveStep | DrawStep):
                step = self._stated_by_coordinates(step)
                step = self._law_draw_step(step, checked_plates)
                step = self._stated_by_rows(step, checked_plates)
            if isinstance(step, GroupedLatentInitStep):
                grouped_dependencies[step.latent_name] = frozenset((step.latent_name,))
                class_sizes[step.latent_name] = step.class_size
            elif isinstance(step, LetStep):
                reads = self._let_reads(step.value)
                grouped_dependencies[step.name] = frozenset().union(
                    *(grouped_dependencies.get(name, frozenset()) for name in reads)
                )
                group_data_dependencies[step.name] = _grouped_data_dependencies(
                    step.value,
                    group_shapes,
                    checked_extents,
                    group_data_dependencies,
                    grouped_dependencies,
                )
                if (
                    len(grouped_dependencies[step.name]) > 1
                    or grouped_dependencies[step.name]
                    & group_data_dependencies[step.name]
                ):
                    classwise_bindings.add(step.name)
            if isinstance(step, PlateDrawStep):
                # draw v : A -> B ~ Family(args).  By the natural iso
                # Kern(1, B^A) ≅ Kern(A, B), the plate variable IS a
                # Kern-morphism A → B; we realise it as a PlateDraw
                # whose codomain is the flat product space of
                # |A| copies of the per-row family's codomain.
                idx_space = self._resolve_plate_index(
                    step.index,
                    f"indexed sample {step.name!r}",
                    step.line,
                    step.col,
                )
                # The checked site fixes the draw's plate: its batch axes
                # are the value's leading axes, and the annotation is the
                # plate exactly when it leads them.
                if native:
                    batch, annotation_is_plate = self._native_draw_plate(
                        step, idx_space, bound_vars
                    )
                    clause_in_plate = False
                else:
                    checked_plate = self._checked_site_plate(
                        checked_plates, step.name, step.line, step.col
                    )
                    batch = self._plate_extents(
                        checked_plate.batch, step.name, step.line, step.col
                    )
                    annotation_is_plate = bool(checked_plate.batch) and (
                        checked_plate.batch[0].name == _axis_name(step.index)
                    )
                    if annotation_is_plate and self._is_scalar_with_clause(step):
                        # The site holds the clause's last axis as its event.
                        batch = (
                            *batch,
                            *self._plate_extents(
                                checked_plate.event, step.name, step.line, step.col
                            ),
                        )
                    clause_in_plate = step.axes is not None and (
                        step.axes.over[-1:]
                        == tuple(axis.name for axis in checked_plate.batch[1:])
                    )
                if step.name in bound_vars:
                    raise CompileError(
                        f"variable {step.name!r} already bound in program",
                        step.line,
                        step.col,
                    )
                step_axes = getattr(step, "axes", None)
                event_clause = (
                    step_axes.with_(iid_over=())
                    if step_axes is not None and step_axes.over
                    else None
                )
                annotated_event = self._annotation_is_event_axis(
                    step, annotation_is_plate
                )
                if annotated_event is not None:
                    family, step_args = self._resolve_draw_morphism(
                        DrawStep(
                            vars=(step.name,),
                            morphism=step.morphism,
                            args=step.args,
                            is_observed=False,
                            axes=AxisSpec(over=(annotated_event,)),
                            line=step.line,
                            col=step.col,
                        ),
                        bound_vars,
                        idx_space,
                        steps=steps,
                    )
                    if getattr(family.codomain, "dim", None) != idx_space.size:
                        raise CompileError(
                            f"{step.morphism} draw of {step.name!r} is one variate "
                            f"over {annotated_event!r} ({idx_space.size} entries), "
                            f"but the runtime builds this family at "
                            f"{getattr(family.codomain, 'dim', None)} entries; state "
                            f"the event's size through the family's own arguments",
                            step.line,
                            step.col,
                        )
                    morph = _plated(family, batch)
                    bound_vars[step.name] = _value_space(morph.codomain)
                    steps.append(
                        Draw(names=(step.name,), morphism=morph, args=step_args)
                    )
                    continue
                array = self._independent_over_axes(
                    step.morphism, step_axes, step.line, step.col
                )
                if array is None and annotation_is_plate:
                    array = self._scalar_over_axis(step.morphism, step_axes)
                    # The checked plate of a law's draw already holds the
                    # copies of the law along the clause's axis.
                    if array is not None and (
                        native or (self._reads_a_law(step) and not clause_in_plate)
                    ):
                        batch = (*batch, *array[0])
                if array is not None:
                    drawn = DrawStep(
                        vars=(step.name,),
                        morphism=step.morphism,
                        args=step.args,
                        is_observed=False,
                        axes=array[1],
                        line=step.line,
                        col=step.col,
                    )
                    entries = self._entry_arguments(
                        drawn, batch, bound_vars, steps, step.name
                    )
                    family, step_args = self._resolve_draw_morphism(
                        drawn if entries is None else entries,
                        bound_vars,
                        Euclidean(name=f"_{step.name}", dim=1),
                        plate_rows=(
                            math.prod(batch)
                            if entries is not None
                            else idx_space.size
                            if annotation_is_plate
                            else None
                        ),
                        batch_ndims=len(batch) if entries is None else 1,
                        steps=steps,
                    )
                    morph = _plated(family, batch)
                    bound_vars[step.name] = _value_space(morph.codomain)
                    steps.append(
                        Draw(names=(step.name,), morphism=morph, args=step_args)
                    )
                    continue
                # The per-row codomain `B` is either a declared object /
                # space or an integer literal interpreted as
                # `Euclidean(N)` — the standard convention for
                # continuous per-row families.
                if (
                    isinstance(step.codomain, TypeName)
                    and step.codomain.name.isdigit()
                    and step.codomain.name not in self._objects
                ):
                    cod_space = Euclidean(
                        name=f"_plate_codom_{step.name}",
                        dim=int(step.codomain.name),
                    )
                else:
                    cod_space = self._resolve_any_space(step.codomain)
                # An explicit ``[over=...]`` clause names the per-row
                # event axis; promote it over the placeholder
                # ``codomain`` so families like Dirichlet pick up the
                # correct simplex dimension.
                axes_cod = self._axes_codomain(event_clause)
                if axes_cod is not None:
                    cod_space = axes_cod
                # A matrix-valued family whose annotation is not its plate
                # draws `K x K` variates: the index annotation supplies
                # the matrix dimension `K`, unless an ``[over=...]``
                # clause states the event, which the annotation then
                # restates. Otherwise the annotation is the plate, and
                # each row draws a matrix whose shape the arguments or the
                # ``[over=...]`` axes fix.
                matrix_spec = self._matrix_family_spec(step.morphism)
                is_matrix_draw = (
                    matrix_spec is not None or step.morphism == "InverseWishart"
                ) and not annotation_is_plate
                if is_matrix_draw and axes_cod is None:
                    cod_space = idx_space
                # Synthesize a DrawStep so we can reuse the inline /
                # family-registry resolution logic. The synthetic step
                # carries the plate's per-row codomain so the family
                # is built at the right dimensionality.
                _synth = DrawStep(
                    vars=(step.name,),
                    morphism=step.morphism,
                    args=step.args,
                    is_observed=False,
                    axes=event_clause,
                    line=step.line,
                    col=step.col,
                )
                family, step_args = self._resolve_draw_morphism(
                    _synth,
                    bound_vars,
                    cod_space,
                    plate_rows=idx_space.size if annotation_is_plate else None,
                    batch_ndims=len(batch) if annotation_is_plate else None,
                    site=step.name,
                    steps=steps,
                )
                morph = _plated(family, batch)
                bound_vars[step.name] = _value_space(morph.codomain)
                steps.append(Draw(names=(step.name,), morphism=morph, args=step_args))
                continue
            if isinstance(step, GroupedLatentInitStep):
                # Initialise the latent's environment slot to
                # torch.arange(K) so any downstream let-step that
                # references the latent broadcasts across the class
                # axis.
                def _grouped_latent_init(
                    env: dict, _K: int = step.class_size
                ) -> torch.Tensor:
                    return torch.arange(_K, dtype=torch.long)

                if step.latent_name in bound_vars:
                    raise CompileError(
                        f"grouped marginalize: latent {step.latent_name!r} "
                        f"is already bound in scope",
                        step.line,
                        step.col,
                    )
                bound_vars[step.latent_name] = None
                steps.append(
                    Let(
                        name=step.latent_name,
                        value=_compiled_step(_grouped_latent_init, ()),
                    )
                )
                open_blocks.append(
                    self._open_grouped_block(
                        marginal_steps[step.latent_name],
                        open_blocks[-1] if open_blocks else None,
                        class_sizes,
                        grouped_dependencies,
                        bound_vars,
                    )
                )
                continue
            if isinstance(step, GroupedBodyObserveStep):
                # The captured observe inside a grouped marginalize
                # block: compute the family's per-row log-likelihood
                # against the supplied response data, broadcasting
                # any (K,)-shaped parameters across the class axis,
                # and store the resulting (N, K) tensor at this
                # observe's dedicated env slot.  The surrounding
                # GroupedMarginalizeStep collects each slot, pairs it with
                # the observe's index map, and scatter-sums each
                # contribution into the shared (|G|, K) accumulator.
                idx_space = self._resolve_plate_index(
                    step.index_set,
                    f"grouped observe {step.response_var!r}",
                    step.line,
                    step.col,
                )
                _synth = DrawStep(
                    vars=(step.index_var,),
                    morphism=step.morphism,
                    args=step.args,
                    is_observed=True,
                    line=step.line,
                    col=step.col,
                )
                family, step_args = self._resolve_draw_morphism(
                    _synth,
                    bound_vars,
                    codomain,
                    plate_rows=idx_space.size,
                    site=step.response_var,
                    steps=steps,
                )
                # Register the response variable so the runtime can
                # supply data via the observations dict.
                if step.response_var not in bound_vars:
                    bound_vars[step.response_var] = _value_space(family.codomain)
                resp_var = step.response_var
                ll_slot = step.ll_slot or step.latent_name
                num_rows = int(idx_space.size)
                argument_classes = tuple(
                    tuple(
                        latent
                        for latent in class_sizes
                        if any(
                            latent in grouped_dependencies.get(name, ())
                            for name in _arg_names((argument,))
                        )
                    )
                    for argument in step_args or ()
                )
                likelihood_classes = tuple(
                    latent
                    for latent in class_sizes
                    if latent == step.latent_name
                    or any(latent in axes for axes in argument_classes)
                )
                likelihood_sizes = tuple(
                    class_sizes[name] for name in likelihood_classes
                )
                group_arguments = tuple(
                    step.latent_name in group_data_dependencies.get(argument, ())
                    if isinstance(argument, str)
                    else checked_extents.get(argument.name, ())[
                        len(argument.indices) :
                    ][: len(group_shapes[step.latent_name])]
                    == group_shapes[step.latent_name]
                    for argument in step_args or ()
                )
                parameter_spec = cast(
                    tuple[tuple[str, object], ...],
                    getattr(family, "_param_spec", ()) or (),
                )
                parameter_ranks = cast(
                    tuple[int, ...], getattr(family, "_param_event_ranks", ())
                )
                variable_ranks = tuple(
                    rank
                    for (kind, _), rank in zip(
                        parameter_spec or (), parameter_ranks, strict=True
                    )
                    if kind == "var"
                )
                grouped_dependencies[ll_slot] = frozenset(likelihood_classes)
                block = open_blocks[-1]
                observation = GroupedObservation(
                    response=resp_var,
                    family=family,
                    arguments=step_args,
                    rows=num_rows,
                    row_axis=self._object_expr_text(step.index_set),
                    classes=likelihood_classes,
                    class_sizes=likelihood_sizes,
                    argument_classes=argument_classes,
                    variable_ranks=variable_ranks,
                    group_arguments=group_arguments,
                    group_sizes=block.sizes,
                    index_maps=(
                        step.index_map_axes
                        if step.index_map_axes is not None
                        else (step.index_map_var,)
                        if step.index_map_var is not None
                        else ()
                    ),
                    weights=step.weights,
                    event=step.event,
                )
                law = block.response_law(observation, class_sizes)

                def _row_class_scores(
                    env: dict[str, torch.Tensor],
                    _observation: GroupedObservation = observation,
                ) -> torch.Tensor:
                    """The log likelihood of each row at each class.

                    Parameters
                    ----------
                    env : dict[str, torch.Tensor]
                        The bindings.

                    Returns
                    -------
                    torch.Tensor
                        ``(rows, *classes)``.
                    """
                    return _observation.log_prob(env)

                if _draws_response(steps, resp_var):
                    # The response is a site of the run, whose density the
                    # block's score holds: given a value it is scored
                    # there, and given none it is drawn from its law.
                    steps.append(
                        Observe(
                            names=(resp_var,),
                            morphism=MarginalizedFactor(
                                family, 1 + len(_response_event(family))
                            ),
                            args=(),
                            law=law,
                        )
                    )
                bound_vars[ll_slot] = None
                steps.append(
                    Let(
                        name=ll_slot,
                        value=_compiled_step(
                            _row_class_scores,
                            observation.score_reads,
                            family.mapping_obstacle(),
                            (step.weights,) if isinstance(step.weights, str) else (),
                        ),
                        under=_under(
                            lambda env, run, _observation=observation: (
                                _observation.log_prob(env, conditions=run)
                            ),
                            observation.score_reads,
                        ),
                    )
                )
                block.add(
                    BlockEntry(
                        slot=ll_slot,
                        classes=likelihood_classes,
                        observation=observation,
                    )
                )
                continue
            if isinstance(step, VectorisedObserveStep):
                # observe r[n] ~ Family(args) for n in N — the batched-
                # likelihood kernel Φ → G_{≤1}(Φ) with score
                # ∏_n p_F(r_obs(n); θ(n, φ)). Realised as a
                # VectorisedObserve wrapping the per-row family;
                # threads through the existing _StepSpec(is_observed=True)
                # path. The response buffer is supplied at runtime
                # via the `observations` dict on the program.
                idx_space = self._resolve_plate_index(
                    step.index_set,
                    f"indexed observe {step.response_var!r}",
                    step.line,
                    step.col,
                )
                # Leading `over` axes beyond the family's event rank
                # index an independent array of observations per row,
                # as they do for a sample.
                array = self._independent_over_axes(
                    step.morphism, step.axes, step.line, step.col
                )
                if array is None:
                    array = self._scalar_over_axis(step.morphism, step.axes)
                array_shape = () if array is None else array[0]
                observed_plate = checked_plates.get(step.response_var)
                checked_batch = (
                    None
                    if observed_plate is None
                    else _literal_extents(
                        (*observed_plate.batch, *observed_plate.event)
                        if self._is_scalar_with_clause(step)
                        else observed_plate.batch
                    )
                )
                if checked_batch and len(checked_batch) > 1:
                    array_shape = checked_batch[1:]
                entry_batch = (idx_space.size, *array_shape)
                _synth = DrawStep(
                    vars=(step.index_var,),
                    morphism=step.morphism,
                    args=step.args,
                    is_observed=True,
                    axes=step.axes if array is None else array[1],
                    line=step.line,
                    col=step.col,
                )
                # Use the program's declared codomain as a fallback for
                # type inference on inline distributions; the family's
                # codomain is what actually matters. An array's entries
                # are drawn one variate each.
                entries = self._entry_arguments(
                    _synth,
                    entry_batch,
                    bound_vars,
                    steps,
                    step.response_var,
                )
                family, step_args = self._resolve_draw_morphism(
                    _synth if entries is None else entries,
                    bound_vars,
                    codomain
                    if array is None
                    else Euclidean(name=f"_{step.response_var}", dim=1),
                    plate_rows=(
                        idx_space.size if entries is None else math.prod(entry_batch)
                    ),
                    batch_ndims=len(entry_batch) if entries is None else 1,
                    site=step.response_var,
                    steps=steps,
                )
                if step.morphism in self._morphisms and checked_batch:
                    # A declared kernel already consumes its codomain axes.
                    # Scalar base laws expose those coordinates as checked
                    # batch axes, but they are not another array of kernels.
                    kernel_axes = max(
                        len(getattr(family.codomain, "event_shape", ()))
                        - family.support.event_dim,
                        0,
                    )
                    if kernel_axes:
                        array_shape = array_shape[:-kernel_axes]
                # Build a placeholder response of the right shape; the
                # actual values are supplied at fit time via the
                # `observations[response_var]` dict-entry. The buffer
                # only carries shape information here. Discrete
                # codomains (FinSet) carry one integer per row, so
                # the placeholder is (idx_size,); continuous
                # codomains take the codomain's event shape after
                # the row axis.
                resp_shape: tuple[int, ...]
                if isinstance(family.codomain, SetObject):
                    resp_shape = (idx_space.size,)
                elif hasattr(family.codomain, "dim"):
                    d = int(family.codomain.dim)
                    resp_shape = (idx_space.size,) if d == 1 else (idx_space.size, d)
                else:
                    resp_shape = (idx_space.size,) + tuple(family.codomain.shape)
                resp_shape = (resp_shape[0], *array_shape, *resp_shape[1:])
                placeholder = torch.zeros(*resp_shape)
                vec_obs = VectorisedObserve(
                    family,
                    placeholder,
                    array_shape=array_shape,
                    array_batch_ndims=(
                        len(array_shape)
                        if self._weighs_entries(step, array_shape)
                        else max(len(observed_plate.batch) - 1, 0)
                        if checked_batch and observed_plate is not None
                        else 0
                    ),
                    entry_rows=entries is not None,
                )
                # The step's response_var is the data column supplied
                # at fit time. We expose it as the bound name so the
                # runtime's observations[response_var] = data flow
                # automatically clamps the placeholder.
                if step.response_var not in bound_vars:
                    bound_vars[step.response_var] = _value_space(family.codomain)
                steps.append(
                    Observe(
                        names=(step.response_var,),
                        morphism=vec_obs,
                        args=step_args,
                        weights=step.weights,
                        event=step.event,
                    )
                )
                continue
            if isinstance(step, GroupedMarginalizeStep):
                # A block sums its latent out. An ungrouped one carries its
                # body, scored at each value of the latent; a grouped one
                # closes the block its latent opened, whose contributions
                # the body has bound.
                pending = self._ungrouped_marg_bodies.get(id(step))
                if pending is not None:
                    self._compile_ungrouped_marginalize(
                        step, pending, steps, bound_vars, codomain
                    )
                    continue
                if step.over_obj is not None or step.over_objs is not None:
                    over_tuple = step.over_objs or (cast(str, step.over_obj),)
                    assert step.body_observes is not None
                    is_product = len(over_tuple) > 1
                    # Verify each observe's index map: one name for a single
                    # plate, one per factor for a product plate. A name may be
                    # a bound latent or host data the run gives. An observe
                    # with neither reads its rows by the identity, its plate
                    # checked to be the grouping object where the body was
                    # read.
                    for entry in step.body_observes:
                        if entry.inner_groups is not None:
                            continue
                        map_axes = entry.index_map_axes
                        if entry.index_map_var is None and map_axes is None:
                            continue
                        if is_product and (
                            map_axes is None or len(map_axes) != len(over_tuple)
                        ):
                            raise CompileError(
                                "grouped marginalize: observe writing "
                                f"to slot {entry.ll_slot!r} must declare a "
                                f"`via product(...)` clause of arity "
                                f"{len(over_tuple)} matching the "
                                "product grouping plate",
                                step.line,
                                step.col,
                            )
                        if not is_product and map_axes is not None:
                            raise CompileError(
                                "grouped marginalize: `via product(...)` "
                                "on an observe requires the marginalize "
                                "header to declare a product grouping "
                                "plate `over G * H * ...`",
                                step.line,
                                step.col,
                            )
                    block = open_blocks.pop()
                    assert block.latent == step.var_name
                    axes = block.class_axes(class_sizes)
                    block.bind_classes({name: class_sizes[name] for name in axes})
                    enclosing = tuple(name for name in axes if name != step.var_name)
                    outer = block.parent
                    marg_name = (
                        f"_marg_{step.var_name}"
                        if outer is None
                        else cast(str, step.body_ll_var)
                    )
                    grouped_dependencies[marg_name] = frozenset(enclosing)
                    bound_vars[marg_name] = None
                    if outer is not None:
                        # A block inside another hands its aggregates, one
                        # per unit, to the block around it, which scores.
                        def _inner_weights(
                            env: dict[str, torch.Tensor],
                            _block: GroupedBlock = block,
                        ) -> torch.Tensor:
                            """The log weight of each unit at each enclosing class.

                            Parameters
                            ----------
                            env : dict[str, torch.Tensor]
                                The bindings.

                            Returns
                            -------
                            torch.Tensor
                                ``(units, *enclosing classes)``.
                            """
                            return _block.unit_weights(env)

                        outer.add(
                            BlockEntry(
                                slot=marg_name,
                                classes=enclosing,
                                block=block,
                                projection=block.projection,
                            )
                        )
                        steps.append(
                            Let(
                                name=marg_name,
                                value=_compiled_step(_inner_weights, block.reads),
                                under=_under(
                                    lambda env, run, _block=block: _block.unit_weights(
                                        env, conditions=run
                                    ),
                                    block.reads,
                                ),
                            )
                        )
                        continue

                    def _unit_score(
                        env: dict[str, torch.Tensor],
                        _block: GroupedBlock = block,
                    ) -> torch.Tensor:
                        """The block's score.

                        Parameters
                        ----------
                        env : dict[str, torch.Tensor]
                            The bindings.

                        Returns
                        -------
                        torch.Tensor
                            ``(1,)``.
                        """
                        return _block.score(env)

                    steps.append(
                        Score(
                            name=marg_name,
                            role="likelihood",
                            score=_compiled_step(_unit_score, block.reads),
                            units=block.factorization(),
                            under=_under(block.score, block.reads),
                        )
                    )
                    continue

                raise CompileError(
                    f"marginalize {step.var_name!r}: an ungrouped marginalize "
                    "block must reach compilation with its body captured "
                    "(see `_expand_bind_steps`); this step carries neither a "
                    "grouping plate nor a stashed body, which the current "
                    "surface does not admit (e.g. an ungrouped marginalize "
                    "inlined through a parametric template)",
                    step.line,
                    step.col,
                )
            if isinstance(step, CallStep):
                steps.append(self._compile_call(step, bound_vars))
                continue
            if isinstance(step, LetStep):
                if step.name in bound_vars:
                    raise CompileError(
                        f"variable {step.name!r} already bound in program",
                        step.line,
                        step.col,
                    )
                scan = scan_let_call(step.value)
                if scan is not None and scan.marginal:
                    steps.extend(
                        self._compile_marginal_chain(
                            step, scan, decl, bound_vars, chains[step.name], steps
                        )
                    )
                    continue
                if scan is not None and scan.step in self._scan_step_declarations:
                    steps.append(self._compile_scan(step, scan, decl, bound_vars))
                    continue
                # Sequences paired position by position are laid end to
                # end along the feature axis, after the position axis,
                # as per-row vectors bundled by a fan are.
                bundle = positions_let_call(step.value)
                if bundle is not None and not all(
                    isinstance(bound_vars.get(name), ContinuousSpace) for name in bundle
                ):
                    raise CompileError(
                        f"let {step.name!r} pairs {', '.join(bundle)} position by "
                        f"position, which are not all sequences of continuous "
                        f"states bound before it",
                        step.line,
                        step.col,
                    )
                if bundle is None:
                    bundle = _draw_bundle(step.value, bound_vars)
                if bundle is not None:
                    steps.append(Let(name=step.name, value=_concatenation(bundle)))
                    bound_vars[step.name] = ProductSpace(
                        components=tuple(
                            cast(ContinuousSpace, bound_vars[name]) for name in bundle
                        )
                    )
                    continue
                if isinstance(step.value, LetExprVar) and step.value.name in bound_vars:
                    # Alias of a variable bound earlier in the body:
                    # the binding copies the slot and inherits its
                    # type. A name that is *not* bound in the body is
                    # a host-data reference, and takes the compiled
                    # path below so that it resolves against the
                    # conditioning data exactly like the same name
                    # inside a compound expression.
                    bound_vars[step.name] = bound_vars[step.value.name]
                    steps.append(Let(name=step.name, value=step.value.name))
                elif isinstance(step.value, LetExprLiteral):
                    bound_vars[step.name] = None
                    steps.append(Let(name=step.name, value=step.value.value))
                else:
                    # Let-expressions inside a program body may
                    # reference compiled deductions by name (for
                    # `parse(D, ...)` calls), so we pass the
                    # compiler's deductions dict as the static
                    # `globals_` environment for variable
                    # resolution.
                    self._validate_let_expr_vars(step.value, bound_vars, step)
                    deductions_globals = self._let_globals()
                    self._reject_unknown_let_calls(
                        step.value,
                        deductions_globals,
                        bound_vars,
                        "let",
                        step.name,
                        step.line,
                        step.col,
                    )
                    reads = self._let_reads(step.value)
                    compiled_fn = self._compiled_let(
                        _checked_layout(
                            self._locate_let_failure(
                                self._compile_let_expr(
                                    step.value,
                                    globals_=deductions_globals,
                                ),
                                "let",
                                self._written_name(step.name),
                                step.line,
                                step.col,
                            ),
                            reads,
                            self._value_extents_stack[-1]
                            if self._value_extents_stack
                            else {},
                            step.name,
                        ),
                        reads,
                        step.value,
                    )
                    if step.name in classwise_bindings:
                        classes = tuple(
                            name
                            for name in class_sizes
                            if name in grouped_dependencies[step.name]
                        )
                        compiled_fn = self._compiled_let(
                            _classwise_let(
                                compiled_fn,
                                classes,
                                tuple(class_sizes[name] for name in classes),
                                {
                                    name: tuple(
                                        axis
                                        for axis in classes
                                        if axis in grouped_dependencies.get(name, ())
                                    )
                                    for name in reads
                                    if grouped_dependencies.get(name)
                                },
                            ),
                            reads,
                            step.value,
                        )
                    bound_vars[step.name] = None
                    let_space = _let_space(
                        step.value,
                        bound_vars,
                        parameter_spaces,
                        self._function_widths(),
                    )
                    if let_space is not None:
                        parameter_spaces[step.name] = let_space
                    steps.append(Let(name=step.name, value=compiled_fn))
                continue
            if isinstance(step, ScoreStep):
                # Score step: bind ``name`` to the value of the
                # expression (so downstream let/score/return can
                # reference it) AND add the value to ``log_joint``
                # via a `_ScoreSpec`. The compiled callable
                # signature is identical to a let binding's, so the
                # runtime tuple uses the ``morph=None, is_score=True``
                # slot the `MonadicProgram` constructor
                # already recognises.
                if step.name in bound_vars:
                    raise CompileError(
                        f"variable {step.name!r} already bound in program",
                        step.line,
                        step.col,
                    )
                self._validate_let_expr_vars(step.value, bound_vars, step)
                deductions_globals = self._let_globals()
                self._reject_unknown_let_calls(
                    step.value,
                    deductions_globals,
                    bound_vars,
                    "score",
                    step.name,
                    step.line,
                    step.col,
                )
                reads = self._let_reads(step.value)
                compiled_fn = self._compiled_let(
                    _checked_layout(
                        self._locate_let_failure(
                            self._compile_let_expr(
                                step.value,
                                globals_=deductions_globals,
                            ),
                            "score",
                            self._written_name(step.name),
                            step.line,
                            step.col,
                        ),
                        reads,
                        self._value_extents_stack[-1]
                        if self._value_extents_stack
                        else {},
                        step.name,
                    ),
                    reads,
                    step.value,
                )
                bound_vars[step.name] = None
                steps.append(Score(name=step.name, score=compiled_fn))
                continue
            draw = step
            for v in draw.vars:
                if v in bound_vars and not draw.is_observed:
                    raise CompileError(
                        f"variable {v!r} already bound in program", draw.line, draw.col
                    )
            # An argument naming nothing bound earlier is host data, as
            # a free name in a let is: the run reads it from the
            # bindings visible where the program runs, else from the
            # conditioning data.
            if (
                isinstance(draw, DrawStep)
                and len(draw.vars) == 1
                and get_inline_param_names(draw.morphism, self._family_catalog)
                is not None
                and (
                    not draw.is_observed
                    or self._observes_independent_axes(
                        draw, None if native else checked_plates
                    )
                )
            ):
                morph, step_args = self._checked_inline_draw(
                    draw,
                    bound_vars,
                    codomain,
                    None if native else checked_plates,
                    steps,
                )
            else:
                morph, step_args = self._resolve_draw_morphism(
                    draw, bound_vars, codomain, steps=steps
                )
            if len(draw.vars) == 1:
                bound_vars[draw.vars[0]] = _value_space(morph.codomain)
            elif isinstance(morph, MonadicProgram) and (not morph._return_is_single):
                if len(draw.vars) != len(morph._return_vars):
                    raise CompileError(
                        f"destructuring {len(draw.vars)} vars but sub-program returns {len(morph._return_vars)}",
                        draw.line,
                        draw.col,
                    )
                for v in draw.vars:
                    bound_vars[v] = None
            elif isinstance(morph.codomain, ProductSet):
                if len(draw.vars) != len(morph.codomain.components):
                    raise CompileError(
                        f"destructuring {len(draw.vars)} vars but codomain has {len(morph.codomain.components)} components",
                        draw.line,
                        draw.col,
                    )
                for v, factor in zip(draw.vars, morph.codomain.components):
                    bound_vars[v] = factor
            else:
                raise CompileError(
                    f"cannot destructure non-product codomain {morph.codomain!r}",
                    draw.line,
                    draw.col,
                )
            steps.append(
                Observe(
                    names=draw.vars,
                    morphism=morph,
                    args=step_args,
                    weights=draw.weights,
                    event=draw.event,
                )
                if draw.is_observed
                else Draw(names=draw.vars, morphism=morph, args=step_args)
            )
        for rv in decl.return_vars:
            if rv not in bound_vars:
                raise CompileError(
                    f"return variable {rv!r} not bound in program", decl.line, decl.col
                )
        self._parameter_space_stack.pop()
        self._sampleable_context_stack.pop()
        self._step_names_stack.pop()
        self._value_extents_stack.pop()
        self._site_plate_stack.pop()
        self._alignment_stack.pop()
        effect_set = get_program_effects(
            decl.options,
            line=decl.line,
            col=decl.col,
        ) or frozenset(self._infer_effects(expanded_draws) | scan_effects)
        try:
            prog = MonadicProgram(
                domain,
                codomain,
                steps,
                decl.return_vars,
                params=decl.params,
                return_labels=decl.return_labels,
                effect_set=effect_set,
            )
        except ValueError as error:
            # The steps are checked against the programs they call and scan
            # when the program is built; a mismatch is located at the program.
            raise CompileError(str(error), decl.line, decl.col) from error
        declared = {parameter.name for parameter in decl.value_parameters}
        if declared:
            prog._observed_host_inputs = frozenset(
                name
                for position, step in enumerate(steps)
                if isinstance(step, Observe)
                for name in step.names
                if name in declared
                and (
                    _reads_response(step, name)
                    or not _draws_response(steps[:position], name)
                )
            )
        # A learned function a let or score calls is evaluated through
        # the let globals, not drawn as a step, so the program holds it
        # as a submodule for its weights to reach the optimizer.
        for callee in (
            *_let_callees(expanded_draws),
            *_marginal_chain_callees(expanded_draws, self._module),
        ):
            function = self._morphisms.get(callee)
            if isinstance(function, LearnedFunction) and not function.latent_sites:
                prog.add_module(f"_function_{target_identifier(callee)}", function)
        if step_program:
            return prog
        # Posterior-block routing: `[posterior_of=M]` programs go to the
        # posterior registry rather than the morphism registry.
        posterior_model = get_program_posterior_model(
            decl.options,
            line=decl.line,
            col=decl.col,
        )
        if posterior_model is not None:
            if not hasattr(self, "_posteriors"):
                self._posteriors = {}
            if posterior_model not in self._morphisms:
                raise CompileError(
                    f"posterior block '[posterior_of={posterior_model}]' references "
                    f"undefined model {posterior_model!r}",
                    decl.line,
                    decl.col,
                )
            self._posteriors[decl.name] = prog
        else:
            self._morphisms[decl.name] = prog
        return None

    def _latent_kernel_draws(
        self,
        steps: tuple[ProgramStep, ...],
        contexts: dict[tuple[str, str], tuple[ContinuousMorphism, str]],
        bound_names: set[str],
    ) -> tuple[ProgramStep, ...]:
        """Draw through each latent-weight kernel at its drawn weights.

        A kernel declared ``[weights=latent]`` reads its network's
        weights from the run's sites rather than from its own
        parameters. Each ``sample`` or ``observe`` through one becomes a
        ``let`` that applies the network, at the drawn weights, to the
        step's arguments, followed by the same step drawn from the
        kernel's family with an identity parameter source over that
        network output, so the family reads the parameters the network
        writes exactly as the kernel would.

        Parameters
        ----------
        steps : tuple[ProgramStep, ...]
            A program body, marginalization scopes included.
        contexts : dict
            Scoped sampleable reference bindings, populated once per site.
        bound_names : set[str]
            Lexical values taking precedence over module sampleables.

        Returns
        -------
        tuple[ProgramStep, ...]
            The body with every such step rewritten.

        Raises
        ------
        CompileError
            If a draw through a latent-weight kernel names no argument,
            or an argument that is not a binding.
        """
        if not self._latent_networks:
            return steps
        rewritten: list[ProgramStep] = []
        latent_names = {
            id(self._morphisms[name]): name for name in self._latent_networks
        }
        bound_names = set(bound_names)
        occupied = (
            set(bound_names)
            | {name for step in steps for name in getattr(step, "vars", ())}
            | {step.name for step in steps if isinstance(step, LetStep)}
        )
        for step in steps:
            if isinstance(step, MarginalizeStep):
                rewritten.append(
                    step.with_(
                        scope=self._latent_kernel_draws(
                            step.scope, contexts, bound_names | {step.var}
                        )
                    )
                )
                continue
            if not isinstance(step, SampleStep | ObserveStep):
                rewritten.append(step)
                if isinstance(step, LetStep):
                    bound_names.add(step.name)
                continue
            site = step.vars[0] if step.vars else "value"
            references: dict[str, tuple[ContinuousMorphism, str]] = {}
            self._inline_sampleable_references(
                step.morphism, step.args or (), bound_names, references=references
            )
            raw_by_network: dict[tuple[str, tuple[str, ...]], str] = {}
            source_line, source_col = step.line, step.col

            def raw_network(name: str, inputs: tuple[str, ...]) -> str:
                """Emit one ordinary network evaluation per distinct context.

                Parameters
                ----------
                name : str
                    Canonical latent kernel name.
                inputs : tuple[str, ...]
                    Actual conditioning bindings, in domain-factor order.

                Returns
                -------
                str
                    Fresh raw parameter binding, shared by repeated aliases.
                """
                key = (name, inputs)
                if key not in raw_by_network:
                    stem = f"{name}__raw_{site}"
                    raw = stem
                    suffix = 0
                    while raw in occupied:
                        suffix += 1
                        raw = f"{stem}_{suffix}"
                    occupied.add(raw)
                    raw_by_network[key] = raw
                    rewritten.append(
                        LetStep(
                            name=raw,
                            value=LetExprCall(
                                func=f"{name}__network",
                                args=tuple(LetExprVar(name=value) for value in inputs),
                            ),
                            line=source_line,
                            col=source_col,
                        )
                    )
                return raw_by_network[key]

            for alias, reference in references.items():
                name = latent_names.get(id(reference[0]))
                if name is not None:
                    contexts[(site, alias)] = (
                        self._morphisms[f"{name}__family"],
                        raw_network(name, ("_x_input",)),
                    )
            bound_names.update(step.vars)
            network_name = latent_names.get(id(self._morphisms.get(step.morphism)))
            network = (
                self._latent_networks.get(network_name)
                if network_name is not None
                else None
            )
            if network is None:
                rewritten.append(step)
                continue
            refusal = latent_kernel_draw_refusal(step.morphism, step.args)
            if refusal is not None:
                raise CompileError(refusal, step.line, step.col)
            names = [
                argument.text
                for argument in (step.args or ())
                if isinstance(argument, DrawArgName)
            ]
            assert network_name is not None
            raw = raw_network(network_name, tuple(names))
            rewritten.append(
                step.with_(
                    morphism=f"{network_name}__family",
                    args=(DrawArgName(text=raw),),
                )
            )
        return tuple(rewritten)

    def _register_latent_kernel(self, name: str, kernel: ContinuousMorphism) -> None:
        """Split a latent-weight kernel into its network and its family.

        Parameters
        ----------
        name : str
            The kernel's name.
        kernel : ContinuousMorphism
            The compiled kernel, a conditional family over a parameter
            source.

        Raises
        ------
        CompileError
            If the kernel has no parameter source to split off.
        """
        source = getattr(kernel, "param_source", None)
        if not isinstance(source, torch.nn.Module) or not hasattr(source, "param_dim"):
            raise CompileError(
                f"kernel {name!r} declares latent weights, but its family has no "
                f"parameter source to draw them for"
            )
        width = int(cast(ParamSource, source).param_dim)
        raw_space = Euclidean(name=f"{name}__raw", dim=width)
        construct = cast(Callable[..., ContinuousMorphism], type(kernel))
        family = construct(
            raw_space, kernel.codomain, param_source=IdentitySource(width)
        )
        network = LearnedFunction(
            kernel.domain, raw_space, cast(ParamSource, source), latent=name
        )
        self._morphisms[f"{name}__family"] = family
        self._morphisms[f"{name}__network"] = network
        self._latent_networks[name] = network

    def _expand_cell_scans(self, decl: ProgramDecl) -> tuple[ProgramDecl, set[str]]:
        """Expand the steps of a program that run a scan.

        Parameters
        ----------
        decl : ProgramDecl
            The program.

        Returns
        -------
        tuple[ProgramDecl, set[str]]
            The program with each such step rewritten to its step
            program's scan, and the effects the step programs its scans
            run perform. Every step program the expansion declares is
            recorded for the scans that run it.

        Raises
        ------
        CompileError
            If the expansion fails.
        """
        try:
            draws, declared = expand_program_scans(decl, self._module)
        except StepResolutionError as error:
            raise self._refusal(error, decl.line, decl.col) from error
        if draws is decl.draws:
            return decl, set()
        self._scan_step_declarations.update(declared)
        effects: set[str] = set()
        for name in _scanned_step_programs(draws):
            cell = self._checked_callee(self._scan_step_declarations[name].draws)
            if cell is not None:
                # The cell runs as its checked computation, so the scan has
                # no compiled step program and the program runs checked too.
                refusal = cell.refusal
                self._call_refusals.setdefault(
                    decl.name,
                    refusal
                    if isinstance(refusal, CompileError)
                    else CompileError(str(refusal), decl.line, decl.col),
                )
                continue
            effects |= self._scan_step(name).effect_set or set()
        if _marginal_chains(draws):
            # A marginalized chain scores its observations with its
            # states summed out.
            effects |= {"Score", "Marginal"}
        return decl.with_(draws=draws), effects

    def _checked_callee(self, steps: tuple[ProgramStep, ...]) -> CheckedProgram | None:
        """The first program a body calls that runs as its checked computation.

        Parameters
        ----------
        steps : tuple[ProgramStep, ...]
            The body, whose marginalization scopes are searched too.

        Returns
        -------
        CheckedProgram | None
            The callee, or ``None`` when every call reaches a program with
            compiled steps or no program.
        """
        for step in steps:
            if isinstance(step, MarginalizeStep):
                found = self._checked_callee(step.scope)
                if found is not None:
                    return found
            elif isinstance(step, CallStep):
                callee = self._morphisms.get(step.call.callee)
                if isinstance(callee, CheckedProgram):
                    return callee
        return None

    def _scan_step(self, name: str) -> MonadicProgram:
        """The compiled step program of a scan.

        Parameters
        ----------
        name : str
            The step program's name.

        Returns
        -------
        MonadicProgram
            The step program, compiled once.
        """
        compiled = self._scan_step_programs.get(name)
        if compiled is None:
            compiled = self._compile_program(
                self._scan_step_declarations[name], step_program=True
            )
            assert compiled is not None
            self._scan_step_programs[name] = compiled
        return compiled

    def _compile_scan(
        self,
        step: LetStep,
        scan: ScanCall,
        decl: ProgramDecl,
        bound_vars: dict[str, AnySpace | None],
    ) -> Scan:
        """Compile ``let h = scan(step, xs)`` over a scan's step program.

        A scan with ``outputs=all`` binds its every state, which carries
        a position axis after the batch; the name is bound to the
        state's space, the space of each entry, as the sequence a later
        scan reads is.

        Parameters
        ----------
        step : LetStep
            The let.
        scan : ScanCall
            The scan: its step program, its sequence, its initial
            state's name when there is one (a binding of the program or
            host data, or a learned initial state's input), the names its
            input labels read, and its options.
        decl : ProgramDecl
            The program the let belongs to.
        bound_vars : dict[str, AnySpace | None]
            The names bound so far; gains the let's.

        Returns
        -------
        Scan
            The scan step.

        Raises
        ------
        CompileError
            If the sequence is neither bound nor the program's input.
        """
        step_name, source_name, init = scan.step, scan.sequence, scan.init
        body = self._scan_step(step_name)
        bindings = {binding.label: binding.name for binding in scan.bindings}
        # A latent network's weight sites are named by the network, not by
        # the program: the step reads the sites its scanning program draws.
        bindings.update(
            {
                site: site
                for layers in latent_weight_layout(
                    self._module, LEARNED_KERNEL_FAMILIES
                ).values()
                for weight, bias, _, _ in layers
                for site in (weight, bias)
                if site in bound_vars
            }
        )
        source: str | None
        if source_name in bound_vars:
            source = source_name
        elif decl.params is None and source_name == _input_name(decl):
            source = None
        else:
            raise CompileError(
                f"scan runs over {source_name!r}, which is neither bound nor the "
                f"program's input",
                step.line,
                step.col,
            )
        initial: torch.nn.Parameter | None = None
        initial_from: str | None = None
        if init is not None and not is_learned_scan_init(init):
            # The name the apply step binds the scan's initial state to:
            # a binding of the program, else host data.
            initial_from = init
        elif init is not None:
            initial = self._scan_initial_states.get(init)
            if initial is None:
                width = getattr(body.codomain, "dim")
                # torch's stubs type the constructor's result as the
                # tensor it wraps; it is the parameter itself.
                created = cast(
                    torch.nn.Parameter, torch.nn.Parameter(torch.zeros(int(width)))
                )
                self._scan_initial_states[init] = created
                initial = created
        bound_vars[step.name] = body.codomain
        return Scan(
            name=step.name,
            step=body,
            source=source,
            initial=initial,
            initial_from=initial_from,
            bindings=bindings,
            outputs=scan.outputs,
            reverse=scan.reverse,
        )

    def _chain_entry(
        self, chain: ChainCell, step: LetStep
    ) -> tuple[AnySpace | None, int | None]:
        """The space of a marginalized chain's entries and each entry's width.

        An entry of a declared object takes its space: a finite set's
        entries are indices, a real space's are rows of its width. An entry
        of a static binder of the cell is an index of the binder, whose
        extent the tables the cell reads by it fix, and has no space.

        Parameters
        ----------
        chain : ChainCell
            The chain's cell, lowered.
        step : LetStep
            The let that runs the chain, for the location of a refusal.

        Returns
        -------
        tuple[AnySpace | None, int | None]
            The entries' space, ``None`` for a binder, and the width of one
            entry, ``None`` for an index.

        Raises
        ------
        CompileError
            If the entry object is neither declared nor a static binder of
            the cell.
        """
        cell = chain.cell
        name = (
            cell.entry_object.name if isinstance(cell.entry_object, TypeName) else None
        )
        if name is not None:
            space = self._objects.get(name) or self._spaces.get(name)
            if space is not None:
                width = None if isinstance(space, SetObject) else int(_event_dim(space))
                return space, width
        if chain.row is not None and chain.row.parameters[0].type != INT:
            # An entry of a space the cell's binders size is read at the
            # type this chain runs it at.
            space = _checked_real_space(cell.entry, chain.row.parameters[0].type, False)
            if space is not None:
                return space, int(space.dim)
        binders = {
            parameter.name
            for parameter in static_program_parameters(chain.declaration)
            if isinstance(parameter, QiecIndexBinder)
        }
        if name is None or name not in binders:
            raise CompileError(
                f"the cell {cell.name!r} reads entries of an object that is "
                f"neither declared nor a static binder of the cell",
                step.line,
                step.col,
            )
        return None, None

    def _chain_cells(
        self, decl: ProgramDecl, steps: tuple[ProgramStep, ...]
    ) -> dict[str, ChainCell]:
        """Read and lower the cell of each marginalized chain of a program.

        Parameters
        ----------
        decl : ProgramDecl
            The program.
        steps : tuple[ProgramStep, ...]
            Its expanded steps.

        Returns
        -------
        dict[str, ChainCell]
            Each chain's cell, by the name the program binds the chain to.

        Raises
        ------
        CompileError
            If a chain runs a name that is no program, or a cell that is
            not a chain step whose states can be summed out.
        """
        chains = {
            step.name: (step, scan)
            for step in steps
            if isinstance(step, LetStep)
            and (scan := scan_let_call(step.value)) is not None
            and scan.marginal
        }
        if not chains:
            return {}
        programs = {
            statement.name: statement
            for statement in self._module.statements
            if isinstance(statement, ProgramDecl)
        }
        families = (
            self._family_catalog if self._family_catalog is not None else FAMILIES
        )
        affine = affine_functions(self._module)
        # The compiler's own module leaves out what only the checked module
        # elaborates, computations among it.
        computations = module_computations(self._qiec_source or self._module)
        module = self._available_qiec_module()
        if module is not None and module.gap:
            module = None
        checked = self._checked_program_body(decl.name)
        cards = {
            name: obj.cardinality
            for name, obj in self._objects.items()
            if isinstance(obj, FinSet)
        }
        cells: dict[str, ChainCell] = {}
        for name, (step, scan) in chains.items():
            declaration = programs.get(scan.step)
            if declaration is None:
                raise CompileError(
                    f"the marginalized chain runs {scan.step!r}, which is not a "
                    f"program",
                    step.line,
                    step.col,
                )
            try:
                cell = markov_cell(declaration)
                messages = chain_messages(
                    cell, families, _chain_start(scan), affine, computations
                )
                gaussian = (
                    gaussian_chain(cell, families, affine, computations)
                    if isinstance(messages, GaussianMessages)
                    else None
                )
            except StepResolutionError as error:
                raise self._refusal(error, step.line, step.col) from error
            row = (
                None
                if module is None or checked is None
                else chain_row(module, checked[0], checked[1], name)
            )
            if gaussian is not None:
                # The steps the checked row runs: what the filter reads.
                quantities = gaussian_row(cell, gaussian)
                cell = cell.with_(
                    prefix=quantities.prefix,
                    block=cell.block.with_(
                        scope=(
                            *(
                                inner
                                for inner in cell.block.scope
                                if isinstance(inner, ObserveStep)
                            ),
                            *quantities.scope,
                        )
                    ),
                )
            if module is not None:
                *prefix, block = _hoist_computation_calls(
                    (*cell.prefix, cell.block),
                    frozenset(item.name for item in module.computations),
                )
                cell = cell.with_(prefix=tuple(prefix), block=block)
            parts = (
                None
                if row is None or module is None
                else (row.parameters, row.body, *_program_helpers(module, row.body))
            )
            extents = {} if parts is None else _checked_local_extents(parts)
            if gaussian is None:
                # The computed arguments of a finite chain's draws are lets of
                # its cell; a Gaussian chain's are quantities of its filter.
                if parts is not None:
                    extents |= _hoisted_argument_extents((cell.block,), parts)
                *prefix, block = _hoist_value_calls((*cell.prefix, cell.block))
                assert isinstance(block, MarginalizeStep)
                cell = cell.with_(
                    prefix=tuple(
                        inner
                        for inner in prefix
                        if isinstance(inner, LetStep | CallStep)
                    ),
                    block=block.with_(scope=_hoist_value_calls(block.scope)),
                )
            lowered = lower_chain_cell(
                declaration,
                cell,
                gaussian,
                row,
                (
                    None
                    if row is None or module is None or self._forms is None
                    else self._forms.of(row.program)
                ),
                cards,
                _names_in((*cell.prefix, cell.block)),
                extents,
            )
            if row is not None and lowered.refusal is None:
                body = declaration.with_(
                    draws=(*lowered.cell.prefix, lowered.cell.block)
                )
                if _writes_checked_tensors(
                    body,
                    has_finite_arrow_type=self._has_finite_arrow_type,
                    has_checked_arrow_operations=partial(
                        self._has_checked_arrow_operations, row.program
                    ),
                ) or any(
                    isinstance(node, QiecConstructorValue)
                    for node in _authored_nodes(body)
                ):
                    lowered = lowered.with_(
                        refusal=CompileError(
                            f"the cell {declaration.name!r} of a marginalized chain "
                            f"tabulates values the compiled runtime holds one at a "
                            f"time. The program still runs on the reference machine",
                            step.line,
                            step.col,
                        )
                    )
            cells[name] = lowered
        return cells

    def _enumerates_jointly(self, program: str) -> bool:
        """Whether the checked program sums joint assignments of a latent vector.

        A grouped step combines row scores independently. A body that reads
        several entries together instead requires the joint handler, even
        when its tabulations have already lowered to native steps.

        Parameters
        ----------
        program : str
            The program's name.

        Returns
        -------
        bool
            Whether the program or one of its helpers installs that handler.
        """
        module = self._available_qiec_module()
        if module is None:
            return False
        joint = next(
            (
                item.id
                for item in module.handlers
                if item.name == ENUMERATE_JOINT_HANDLER
            ),
            None,
        )
        if joint is None or (checked := self._checked_program_body(program)) is None:
            return False
        _, body = checked
        return any(
            isinstance(node, Handle) and node.handler == joint
            for node in nodes((body, *_program_helpers(module, body)))
        )

    def _checked_program_body(
        self, program: str
    ) -> tuple[NamedComputation, Computation] | None:
        """The checked computation of a program at the statics it compiles at.

        Parameters
        ----------
        program : str
            The program's name.

        Returns
        -------
        tuple[NamedComputation, Computation] | None
            The computation and its body at those static arguments, or
            ``None`` when the module has no checked computation for the
            program or does not lower.
        """
        module = self._available_qiec_module()
        if module is None:
            return None
        instantiated = self._instantiated_program_contracts.get(program)
        entry = (
            instantiated[0]
            if instantiated is not None
            else next((e for e in module.entries if e.name == program), None)
        )
        computation = (
            None
            if entry is None
            else next(
                (c for c in module.computations if c.id == entry.computation), None
            )
        )
        if computation is None:
            return None
        return computation, (
            computation.body
            if instantiated is None
            else substitute_computation(computation.body, instantiated[1])
        )

    def _compile_marginal_chain(
        self,
        step: LetStep,
        scan: ScanCall,
        decl: ProgramDecl,
        bound_vars: dict[str, AnySpace | None],
        chain: ChainCell,
        steps: Sequence[Step],
    ) -> list[Step]:
        """Compile a marginalized chain to a score of its log marginal.

        The chain's cell returns the latent its block marginalizes, so
        every state of the chain is summed out. Within one run, the
        score evaluates the cell at every position ``t`` and every pair
        of a previous state ``i`` and a next state ``j``: the cell's lets
        at the entry and ``i``, the transition's log probability of
        ``j``, and the block's lets and observations at ``j``, giving
        the weights ``W_t[i, j]``. The forward algorithm then runs in
        log space from the first state's distribution ``p``::

            log_filter = log p
            table_t    = logsumexp_i(log_filter[i] + W_t[i, :])
            evidence_t = logsumexp(table_t)
            log_filter = table_t - evidence_t

        and the score is the sum of the evidences, the log marginal
        likelihood of the chain's observations.

        Parameters
        ----------
        step : LetStep
            The let binding the chain.
        scan : ScanCall
            The marginalized scan: the cell, the sequence, and the first
            state's distribution.
        decl : ProgramDecl
            The program the let belongs to.
        bound_vars : dict[str, AnySpace | None]
            The names bound so far; gains the let's.
        chain : ChainCell
            The chain's cell, lowered.
        steps : Sequence[Step]
            The steps compiled before the chain.

        Returns
        -------
        list[Step]
            One observation step per observed sequence the run may draw,
            whose law draws it from the chain, then the score step.

        Raises
        ------
        CompileError
            If the cell is not a chain step the forward algorithm sums
            out, its state is not a finite set, the sequence or the
            first state's distribution is not bound, or the transition
            does not name its parameterization.
        """
        cell, cell_decl = chain.cell, chain.declaration
        if chain.gaussian is not None:
            return self._compile_gaussian_chain(
                step, scan, decl, bound_vars, chain, chain.gaussian, steps
            )
        # The states are those the first state's distribution weighs: a
        # declared finite set's, or, over a static binder of the cell, as
        # many as the distribution's probabilities, read when a run starts.
        binders = {
            parameter.name
            for parameter in static_program_parameters(cell_decl)
            if isinstance(parameter, QiecIndexBinder)
        }
        # A nominal state can denote a family or record directly, without
        # an object binding. Its resolved set fixes its cardinality.
        state_space = (
            None
            if isinstance(cell.state_object, TypeName)
            and cell.state_object.name in binders
            else self._resolve_type(cell.state_object)
        )
        if isinstance(state_space, ValueSet):
            raise CompileError(
                f"the marginalized chain over {cell.name!r} sums the states of "
                f"an object that is neither a declared finite set nor a static "
                f"binder of the cell",
                step.line,
                step.col,
            )
        cardinality = state_space.size if state_space is not None else None
        entry_space, entry_width = self._chain_entry(chain, step)
        source_key: str
        if scan.sequence in bound_vars:
            source_key = scan.sequence
        elif decl.params is None and scan.sequence == _input_name(decl):
            source_key = "_x_input"
        else:
            raise CompileError(
                f"the marginalized chain runs over {scan.sequence!r}, which is "
                f"neither bound nor the program's input",
                step.line,
                step.col,
            )
        if scan.init is None or scan.init not in bound_vars:
            raise CompileError(
                f"the marginalized chain over {cell.name!r} starts from "
                f"{scan.init!r}, which the program does not bind before the scan",
                step.line,
                step.col,
            )
        # The cell reads the program only through its input labels, each
        # the name the apply step binds it to.
        aliases = {binding.label: binding.name for binding in scan.bindings}
        local_bv: dict[str, AnySpace | None] = {
            label: bound_vars[name]
            for label, name in aliases.items()
            if name in bound_vars
        }
        local_bv[cell.entry] = entry_space
        local_bv[cell.previous] = state_space
        local_bv[cell.latent] = None
        globals_ = self._let_globals()
        # The cell's lets and observations are typed by the row program
        # the checked module elaborates the cell to. There the latent
        # holds the weights of every next state; here it holds one state.
        extents = {**chain.extents, cell.latent: ()}
        self._value_extents_stack.append(extents)

        def compile_lets(lets: Sequence[LetStep]) -> tuple[tuple[str, Callable], ...]:
            compiled: list[tuple[str, Callable]] = []
            for let in lets:
                self._reject_unknown_let_calls(
                    let.value, globals_, local_bv, "let", let.name, let.line, let.col
                )
                reads = self._let_reads(let.value)
                compiled.append(
                    (
                        let.name,
                        self._compiled_let(
                            _checked_layout(
                                self._compile_let_expr(let.value, globals_=globals_),
                                reads,
                                extents,
                                let.name,
                            ),
                            reads,
                            let.value,
                        ),
                    )
                )
                local_bv[let.name] = None
            return tuple(compiled)

        prefix = compile_lets(cell.prefix)
        transition = cell.block
        parameterization = (
            transition.args[0].parameter
            if transition.args and isinstance(transition.args[0], DrawArgNamed)
            else None
        )
        if (
            transition.args is None
            or len(transition.args) != 1
            or (parameterization not in ("probs", "logits"))
        ):
            raise CompileError(
                f"the cell {cell.name!r} draws its next state {cell.latent!r} from "
                f"a Categorical with one parameter, probs=... or logits=...",
                transition.line,
                transition.col,
            )
        _, transition_args = self._resolve_draw_morphism(
            DrawStep(
                vars=(cell.latent,),
                morphism=transition.morphism,
                args=list(transition.args),
                is_observed=False,
                line=transition.line,
                col=transition.col,
            ),
            local_bv,
            None,
        )
        assert transition_args is not None and len(transition_args) == 1
        transition_arg = transition_args[0]
        body_lets: list[tuple[str, Callable]] = []
        emissions: list[
            tuple[ContinuousMorphism, tuple[StepArgument, ...] | None, str, bool]
        ] = []
        observed: list[str] = []
        reads: set[str] = set(_arg_names(transition_args))
        prefix_reads: dict[str, frozenset[str]] = {}
        for name, fn in prefix:
            declared = reads_of(fn)
            assert declared is not None
            prefix_reads[name] = declared
            reads |= declared
        body_reads: set[str] = set()
        # A score binds its value as a let does and adds it to the log
        # weight of the next state, as an observation's log density does.
        scored: list[str] = []
        for inner in transition.scope:
            if isinstance(inner, LetStep | ScoreStep):
                ((name, fn),) = compile_lets(
                    (
                        inner
                        if isinstance(inner, LetStep)
                        else LetStep(
                            name=inner.name,
                            value=inner.value,
                            line=inner.line,
                            col=inner.col,
                        ),
                    )
                )
                body_lets.append((name, fn))
                if isinstance(inner, ScoreStep):
                    scored.append(name)
                declared = reads_of(fn)
                assert declared is not None
                body_reads |= declared
                continue
            assert isinstance(inner, ObserveStep)
            response = inner.vars[0]
            if response != cell.entry and response in bound_vars:
                raise CompileError(
                    f"the cell {cell.name!r} observes {response!r} at every "
                    f"position, so the program cannot also bind {response!r}",
                    inner.line,
                    inner.col,
                )
            laid_out: list[Step] = []
            family, arguments = self._resolve_draw_morphism(
                DrawStep(
                    vars=(response,),
                    morphism=inner.morphism,
                    args=inner.args,
                    is_observed=True,
                    line=inner.line,
                    col=inner.col,
                ),
                local_bv,
                None,
                steps=laid_out,
            )
            for item in laid_out:
                assert isinstance(item, Let)
                body_lets.append((item.name, item.value))
                declared = reads_of(item.value)
                assert declared is not None
                body_reads |= declared
            emissions.append(
                (family, arguments, response, _shared_vector_parameter(family))
            )
            if arguments is not None:
                body_reads |= set(_arg_names(arguments))
            if response != cell.entry:
                observed.append(response)
        self._value_extents_stack.pop()
        reads |= body_reads
        by_previous = {cell.previous}
        for name, _ in prefix:
            if prefix_reads[name] & by_previous:
                by_previous.add(name)
        emission_reads_previous = bool(body_reads & by_previous)
        local_names = {cell.entry, cell.previous, cell.latent, "_x_input"}
        local_names |= {name for name, _ in prefix}
        local_names |= {name for name, _ in body_lets}
        chain_reads = {aliases.get(name, name) for name in reads - local_names} | {
            source_key,
            scan.init,
            *observed,
        }
        positions_reversed = scan.reverse
        init_name = scan.init

        def _first_states(
            env: dict[str, torch.Tensor],
        ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
            """The first state's log distribution and the states it weighs.

            Parameters
            ----------
            env : dict[str, torch.Tensor]
                The run's values, the first state's probabilities among
                them.

            Returns
            -------
            tuple[torch.Tensor, tuple[torch.Tensor, ...]]
                The normalized log probabilities, ``(K,)``, and the index
                of each state.

            Raises
            ------
            ValueError
                If the chain's states are a declared finite set and the
                probabilities weigh another number of states.
            """
            start = env[init_name].reshape(-1)
            count = int(start.shape[0])
            if cardinality is not None and count != cardinality:
                raise ValueError(
                    f"the marginalized chain over {cell.name!r} sums {cardinality} "
                    f"states, but {init_name!r} weighs {count}"
                )
            return (
                torch.log(start) - torch.log(start.sum()),
                tuple(torch.tensor(index) for index in range(count)),
            )

        def _log_emissions(
            env: dict[str, torch.Tensor],
            states: tuple[torch.Tensor, ...],
            given: frozenset[str] | None = None,
        ) -> torch.Tensor:
            """The block's log weight at each next state, ``(K,)``.

            Only the observations of ``given`` are scored, when it is
            given; every observation otherwise. Every score counts.
            """
            scores: list[torch.Tensor] = []
            for following in states:
                atom = dict(env)
                atom[cell.latent] = following
                for name, fn in body_lets:
                    atom[name] = fn(atom)
                score = torch.zeros(())
                for name in scored:
                    score = score + atom[name].sum()
                for family, arguments, response, shared in emissions:
                    if given is not None and response not in given:
                        continue
                    theta = _observation_parameter(
                        atom, arguments, shared, _variable_event_ranks(family)
                    )
                    score = score + family.log_prob(theta, atom[response]).sum()
                scores.append(score)
            return torch.stack(scores)

        def _chain_marginal(outer: dict[str, torch.Tensor]) -> torch.Tensor:
            env = dict(outer)
            for label, name in aliases.items():
                if name in outer:
                    env[label] = outer[name]
            sequence = env[source_key]
            entries = (
                sequence.reshape(-1)
                if entry_width is None
                else sequence.reshape(-1, entry_width)
            )
            length = int(entries.shape[0])
            sequences: dict[str, torch.Tensor] = {}
            for name in observed:
                values = env[name]
                if values.dim() > 0 and int(values.shape[0]) != length:
                    # Data every run shares arrive with the run's axis
                    # of one ahead of the positions.
                    values = values.reshape(values.shape[1:])
                if values.dim() == 0 or int(values.shape[0]) != length:
                    raise ValueError(
                        f"the marginalized chain over {cell.name!r} observes "
                        f"{name!r} at each of {length} positions, but its value "
                        f"has shape {tuple(env[name].shape)}"
                    )
                sequences[name] = values
            log_filter, states = _first_states(env)
            count = len(states)

            def log_link(values: tuple[torch.Tensor, ...]) -> torch.Tensor:
                """Evaluate the finite-state factors at one position.

                Parameters
                ----------
                values : tuple of torch.Tensor
                    The entry followed by observations in their declared order.

                Returns
                -------
                torch.Tensor
                    The log weights, indexed by previous and next state.
                """
                here = dict(env)
                here[cell.entry] = values[0]
                here.update(zip(sequences, values[1:], strict=True))
                rows: list[torch.Tensor] = []
                previous_envs: list[dict[str, torch.Tensor]] = []
                for previous in states:
                    row_env = dict(here)
                    row_env[cell.previous] = previous
                    for name, fn in prefix:
                        row_env[name] = fn(row_env)
                    previous_envs.append(row_env)
                    weights = _lookup_arg(row_env, transition_arg).reshape(count)
                    rows.append(
                        torch.log_softmax(weights, dim=-1)
                        if parameterization == "logits"
                        else torch.log(weights) - torch.log(weights.sum())
                    )
                emission_envs = (
                    previous_envs if emission_reads_previous else previous_envs[:1]
                )
                emissions_at = torch.stack(
                    [_log_emissions(row, states) for row in emission_envs]
                )
                return torch.stack(rows) + emissions_at

            data = (entries, *sequences.values())
            if positions_reversed:
                data = tuple(value.flip((0,)) for value in data)
            return _finite_evidence(log_filter, data, log_link).reshape(1)

        def _draw_finite(outer: dict[str, torch.Tensor], response: str) -> torch.Tensor:
            """One draw of ``response`` at every position, given what is bound.

            The states are drawn by forward filtering and backward sampling
            given the entry and the other bound observed sequences, then
            the response at each position from its observation given the
            drawn states.
            """
            env = dict(outer)
            for label, name in aliases.items():
                if name in outer:
                    env[label] = outer[name]
            sequence = env[source_key]
            entries = (
                sequence.reshape(-1)
                if entry_width is None
                else sequence.reshape(-1, entry_width)
            )
            length = int(entries.shape[0])
            sequences: dict[str, torch.Tensor] = {}
            for name in observed:
                if name == response or name not in env:
                    continue
                values = env[name]
                if values.dim() > 0 and int(values.shape[0]) != length:
                    values = values.reshape(values.shape[1:])
                sequences[name] = values
            given = frozenset({cell.entry, *sequences})
            log_filter, states = _first_states(env)
            count = len(states)
            log_filters = [log_filter]
            pairs: list[torch.Tensor] = []
            heres: list[dict[str, torch.Tensor]] = []
            order = list(
                range(length - 1, -1, -1) if positions_reversed else range(length)
            )
            for position in order:
                here = dict(env)
                here[cell.entry] = entries[position]
                for name, values in sequences.items():
                    here[name] = values[position]
                previous_envs: list[dict[str, torch.Tensor]] = []
                log_rows: list[torch.Tensor] = []
                for previous in states:
                    row_env = dict(here)
                    row_env[cell.previous] = previous
                    for name, fn in prefix:
                        row_env[name] = fn(row_env)
                    previous_envs.append(row_env)
                    weights = _lookup_arg(row_env, transition_arg).reshape(count)
                    log_rows.append(
                        torch.log_softmax(weights, dim=-1)
                        if parameterization == "logits"
                        else torch.log(weights) - torch.log(weights.sum())
                    )
                weights_at = torch.stack(
                    [
                        _log_emissions(row_env, states, given)
                        for row_env in previous_envs
                    ]
                )
                pair = torch.stack(log_rows) + weights_at
                table = torch.logsumexp(log_filter.unsqueeze(-1) + pair, dim=0)
                log_filter = table - torch.logsumexp(table, dim=0)
                log_filters.append(log_filter)
                pairs.append(pair)
                heres.append(here)
            # The state before the first visited position, then one per
            # visited position.
            path = finite_path(log_filters, pairs)
            draws: list[torch.Tensor] = [torch.empty(0)] * length
            for visit, position in enumerate(order):
                atom = dict(heres[visit])
                atom[cell.previous] = path[visit]
                for name, fn in prefix:
                    atom[name] = fn(atom)
                atom[cell.latent] = path[visit + 1]
                for name, fn in body_lets:
                    atom[name] = fn(atom)
                family, arguments, _, shared = next(
                    emission for emission in emissions if emission[2] == response
                )
                value = family.rsample(
                    _observation_parameter(
                        atom, arguments, shared, _variable_event_ranks(family)
                    )
                )
                draws[position] = (
                    value.reshape(value.shape[1:])
                    if value.dim() > 0 and int(value.shape[0]) == 1
                    else value
                )
            return torch.stack(draws)

        bound_vars[step.name] = None
        score = _compiled_step(
            _chain_marginal,
            chain_reads,
            _first_obstacle(
                *(fn for _, fn in (*prefix, *body_lets)),
                *(family for family, *_ in emissions),
            ),
            _shared_reads(fn for _, fn in (*prefix, *body_lets)),
        )
        # The states of a chain depend on one another, so the positions of
        # its responses are one unit.
        responses = {
            source_key if response == cell.entry else response: entry_width
            if response == cell.entry
            else None
            for _, _, response, _ in emissions
        }
        drawn = [
            self._chain_response_draw(
                name,
                family,
                chain_reads - {name},
                partial(_draw_finite, response=name),
                partial(gaussian_refuse_marginal, cell.name, name),
                1 + len(_response_event(family)),
            )
            for family, _, name, _ in emissions
            if name != cell.entry and _draws_response(steps, name)
        ]
        return [
            *drawn,
            Score(
                name=step.name,
                role="likelihood",
                score=score,
                units=UnitFactorization(
                    latent=cell.latent,
                    axes=(),
                    sizes=(),
                    weights=score,
                    raw_weights=score,
                    rows=tuple(
                        UnitRows(
                            response=name,
                            units=_single_unit(name, width),
                            one_row_per_unit=(
                                "The states of the chain depend on one another, so no "
                                "change that keeps the chain gives each position a log "
                                "likelihood of its own"
                            ),
                        )
                        for name, width in responses.items()
                    ),
                ),
            ),
        ]

    def _chain_response_draw(
        self,
        name: str,
        family: ContinuousMorphism,
        reads: Iterable[str],
        draw: Callable[[dict[str, torch.Tensor]], torch.Tensor],
        refusal: Callable[[], ChainLawRefused],
        value_rank: int,
    ) -> Observe:
        """The site of a chain's observed sequence, drawn from the chain when unbound.

        The chain's score holds the sequence's density, so the site scores
        nothing; a run given no value for it draws it with the chain's
        states, given the responses that are bound.

        Parameters
        ----------
        name : str
            The observed name.
        family : ContinuousMorphism
            Its observation's family, whose support the site keeps.
        reads : Iterable[str]
            The names the draw reads.
        draw : Callable[[dict[str, torch.Tensor]], torch.Tensor]
            From a run's values to one draw of the whole sequence.
        refusal : Callable[[], ChainLawRefused]
            The refusal of a per-row law, which the positions of a chain
            do not have.
        value_rank : int
            The number of axes of one run's sequence.

        Returns
        -------
        Observe
            The observation step.
        """
        names = frozenset(reads)

        def marginal(env: dict[str, torch.Tensor]) -> TorchDistribution:
            del env
            raise refusal()

        return Observe(
            names=(name,),
            morphism=MarginalizedFactor(family, value_rank),
            args=(),
            law=ResponseLaw(
                marginal=reading(marginal, names),
                draw=reading(draw, names),
            ),
        )

    def _compile_gaussian_chain(
        self,
        step: LetStep,
        scan: ScanCall,
        decl: ProgramDecl,
        bound_vars: dict[str, AnySpace | None],
        chain: ChainCell,
        terms: GaussianQuantities,
        steps: Sequence[Step],
    ) -> list[Step]:
        """Compile a chain with Gaussian messages to a score of its log marginal.

        The cell's transition is Gaussian with a location affine in the
        previous state, and each observation of its block is Gaussian
        with a location affine in the next state, so the chain is a
        linear-Gaussian state-space model whose log marginal likelihood
        the Kalman filter computes
        ([`log_marginal`][quivers.dsl.compiler.gaussian_chains.log_marginal]).

        Parameters
        ----------
        step : LetStep
            The let binding the chain.
        scan : ScanCall
            The marginalized scan.
        decl : ProgramDecl
            The program the let belongs to.
        bound_vars : dict[str, AnySpace | None]
            The names bound so far; gains the let's.
        chain : ChainCell
            The chain's cell, lowered.
        terms : GaussianQuantities
            The quantities the filter reads from the cell.
        steps : Sequence[Step]
            The steps compiled before the chain.

        Returns
        -------
        list[Step]
            One observation step per observed sequence the run may draw,
            whose law draws it from the chain, then the score step.

        Raises
        ------
        CompileError
            If the state is not a declared real space, the entries are not
            declared, the sequence or the initial state is not bound, or the
            cell is not linear-Gaussian.
        """
        cell = chain.cell
        state_space = (
            self._spaces.get(cell.state_object.name)
            if isinstance(cell.state_object, TypeName)
            else None
        )
        if state_space is None and chain.row is not None:
            # A state the cell's binders size is as wide as the type this
            # chain runs it at.
            state_space = _checked_real_space(
                cell.latent, chain.row.parameters[1].type, False
            )
        if not isinstance(state_space, ContinuousSpace):
            raise CompileError(
                f"the marginalized chain over {cell.name!r} carries Gaussian "
                f"messages over an object that is not a real space of known width",
                step.line,
                step.col,
            )
        width = int(_event_dim(state_space))
        entry_space, entry_width = self._chain_entry(chain, step)
        source_key: str
        if scan.sequence in bound_vars:
            source_key = scan.sequence
        elif decl.params is None and scan.sequence == _input_name(decl):
            source_key = "_x_input"
        else:
            raise CompileError(
                f"the marginalized chain runs over {scan.sequence!r}, which is "
                f"neither bound nor the program's input",
                step.line,
                step.col,
            )
        if scan.init is not None and scan.init not in bound_vars:
            raise CompileError(
                f"the marginalized chain over {cell.name!r} starts from "
                f"{scan.init!r}, which the program does not bind before the scan",
                step.line,
                step.col,
            )
        aliases = {binding.label: binding.name for binding in scan.bindings}
        local_bv: dict[str, AnySpace | None] = {
            label: bound_vars[name]
            for label, name in aliases.items()
            if name in bound_vars
        }
        local_bv[cell.entry] = entry_space
        local_bv[cell.previous] = state_space
        local_bv[cell.latent] = state_space
        globals_ = self._let_globals()
        extents = chain.extents
        reads: dict[str, frozenset[str]] = {}

        def compile_expression(name: str, value: LetExprNode, line: int, col: int):
            self._reject_unknown_let_calls(
                value, globals_, local_bv, "let", name, line, col
            )
            names = self._let_reads(value)
            function = self._compiled_let(
                _checked_layout(
                    self._compile_let_expr(value, globals_=globals_),
                    names,
                    extents,
                    name,
                ),
                names,
                value,
            )
            declared = reads_of(function)
            assert declared is not None
            closure = set(declared)
            for read in declared:
                closure |= reads.get(read, frozenset())
            reads[name] = frozenset(closure)
            return function

        prefix: list[tuple[str, Callable]] = []
        for let in cell.prefix:
            prefix.append(
                (let.name, compile_expression(let.name, let.value, let.line, let.col))
            )
            local_bv[let.name] = None
        body: list[tuple[str, Callable]] = []
        for inner in cell.block.scope:
            if isinstance(inner, LetStep):
                body.append(
                    (
                        inner.name,
                        compile_expression(
                            inner.name, inner.value, inner.line, inner.col
                        ),
                    )
                )
                local_bv[inner.name] = None
        observed: list[str] = []
        for inner in cell.block.scope:
            if isinstance(inner, ObserveStep):
                response = inner.vars[0]
                if response != cell.entry and response in bound_vars:
                    raise CompileError(
                        f"the cell {cell.name!r} observes {response!r} at every "
                        f"position, so the program cannot also bind {response!r}",
                        inner.line,
                        inner.col,
                    )
                if response != cell.entry:
                    observed.append(response)
        line, col = cell.block.line, cell.block.col

        def quantity(role: str) -> Callable:
            """One quantity of the filter, compiled."""
            return compile_expression(
                chain_quantity(role), terms.values[chain_quantity(role)], line, col
            )

        def term(role: str, form: SpreadForm) -> CompiledGaussianTerm:
            """The location and spread of one Gaussian draw, compiled."""
            return CompiledGaussianTerm(
                location=quantity(f"{role}_location"),
                spread=quantity(f"{role}_spread"),
                form=form,
            )

        transition = term("transition", terms.chain.transition.form)
        observations = tuple(
            CompiledObservation(
                response=item.response,
                term=term(f"observation_{index}", item.term.form),
                weight=None
                if item.weight is None
                else quantity(f"observation_{index}_weight"),
            )
            for index, item in enumerate(terms.chain.observations)
        )
        position = frozenset({cell.entry, *observed})
        transition_names = [
            name
            for name in terms.values
            if name.startswith(chain_quantity("transition"))
        ]
        observation_names = [
            name for name in terms.values if name not in transition_names
        ]
        program = GaussianChainProgram(
            cell=cell.name,
            entry=cell.entry,
            previous=cell.previous,
            latent=cell.latent,
            width=width,
            prefix=tuple(prefix),
            body=tuple(body),
            transition=transition,
            observations=observations,
            sequence=source_key,
            entry_width=entry_width,
            observed=tuple(observed),
            labels=aliases,
            initial=scan.init,
            reverse=scan.reverse,
            transition_varies=gaussian_varies(reads, transition_names, position),
            observation_varies=gaussian_varies(reads, observation_names, position),
        )
        local_names = {cell.entry, cell.previous, cell.latent, "_x_input"}
        local_names |= {name for name, _ in prefix}
        local_names |= {name for name, _ in body}
        local_names |= set(reads)
        external: set[str] = set()
        for names in reads.values():
            external |= names
        chain_reads = {aliases.get(name, name) for name in external - local_names} | {
            source_key,
            *observed,
            *((scan.init,) if scan.init is not None else ()),
        }

        def _chain_marginal(outer: dict[str, torch.Tensor]) -> torch.Tensor:
            return gaussian_log_marginal(program, outer)

        bound_vars[step.name] = None
        score = _compiled_step(
            _chain_marginal,
            chain_reads,
            _first_obstacle(*(fn for _, fn in (*prefix, *body))),
            _shared_reads(fn for _, fn in (*prefix, *body)),
        )
        responses = {
            source_key if item.response == cell.entry else item.response: entry_width
            if item.response == cell.entry
            else None
            for item in terms.chain.observations
        }
        drawn = [
            self._chain_response_draw(
                name,
                GaussianSequence(cell.name, name, state_space),
                chain_reads - {name},
                partial(gaussian_draw_response, program, response=name),
                partial(gaussian_refuse_marginal, cell.name, name),
                2,
            )
            for name in observed
            if _draws_response(steps, name)
        ]
        return [
            *drawn,
            Score(
                name=step.name,
                role="likelihood",
                score=score,
                units=UnitFactorization(
                    latent=cell.latent,
                    axes=(),
                    sizes=(),
                    weights=score,
                    raw_weights=score,
                    rows=tuple(
                        UnitRows(
                            response=name,
                            units=_single_unit(name, width_),
                            one_row_per_unit=(
                                "The states of the chain depend on one another, so no "
                                "change that keeps the chain gives each position a log "
                                "likelihood of its own"
                            ),
                        )
                        for name, width_ in responses.items()
                    ),
                ),
            ),
        ]

    def _compile_call(
        self, step: CallStep, bound_vars: dict[str, AnySpace | None]
    ) -> Call:
        """Compile ``let y <- p(a, b)`` of a program into a call run in place.

        Parameters
        ----------
        step : CallStep
            The call.
        bound_vars : dict[str, AnySpace | None]
            The names bound so far; gains the call's.

        Returns
        -------
        Call
            The call step.

        Raises
        ------
        CompileError
            If the callee is not a compiled program or an argument is
            not a bound name.
        """
        callee = self._morphisms.get(step.call.callee)
        if not isinstance(callee, MonadicProgram):
            raise CompileError(
                f"`let {step.name} <- {step.call.callee}(...)` calls a named "
                "computation, which only the QIEC route runs; execute the program "
                "through its checked module rather than the runtime compiler",
                step.line,
                step.col,
            )
        if isinstance(callee, CheckedProgram):
            # A compiled call runs the callee's steps in place, and a
            # checked program has none.
            raise CompileError(
                f"`let {step.name} <- {step.call.callee}(...)` calls a program "
                f"that runs as its checked computation, which no compiled step "
                f"runs: {callee.refusal}",
                step.line,
                step.col,
            )
        arguments: list[str] = []
        for argument in step.call.arguments:
            if not isinstance(argument, LetExprVar) or argument.name not in bound_vars:
                raise CompileError(
                    f"`let {step.name} <- {step.call.callee}(...)` passes an "
                    f"argument that is not a name bound earlier in the program",
                    step.line,
                    step.col,
                )
            arguments.append(argument.name)
        if step.name in bound_vars:
            raise CompileError(
                f"variable {step.name!r} already bound in program",
                step.line,
                step.col,
            )
        bound_vars[step.name] = callee.codomain
        try:
            return Call(name=step.name, program=callee, args=tuple(arguments))
        except ValueError as error:
            raise CompileError(str(error), step.line, step.col) from error

    def _has_finite_arrow_type(self) -> bool:
        """Whether the built-in short name is free of an authored QIEC family."""
        module = self.qiec_module
        return module is None or all(family.name != "Mor" for family in module.families)

    @abstractmethod
    def _has_checked_arrow_operations(self, program: str) -> bool:
        """Read whether a program's arrows or selections need its checked body."""
        ...

    def _refusal(self, error: StepResolutionError, line: int, col: int) -> CompileError:
        """The error a resolution failure raises in compilation.

        The checked lowering resolves every program step first, with the
        same resolution, and a failure there stops it at a program gap. A
        failure that is that gap raises the gap itself, located where the
        lowering located it, so the refusal is reported once.

        Parameters
        ----------
        error : StepResolutionError
            The failure.
        line : int
            The line of the step that ran the resolution.
        col : int
            Its column.

        Returns
        -------
        CompileError
            The checked module's gap when it is this failure, and otherwise
            the failure located at the construct it refuses, when it
            locates one, else at the step.
        """
        module = self._qiec_module
        if module is not None and module.gap == error.detail:
            return self._qiec_gaps[module.gap]
        if error.line:
            return CompileError(error.detail, error.line, error.col)
        return CompileError(error.detail, line, col)

    def _bind_checked_program(
        self,
        decl: ProgramDecl,
        domain: AnySpace,
        codomain: AnySpace,
    ) -> None:
        """Bind a program to its checked computation.

        Parameters
        ----------
        decl : ProgramDecl
            The program declaration.
        domain : AnySpace
            Its resolved domain.
        codomain : AnySpace
            Its resolved codomain.

        Raises
        ------
        CompileError
            If the source has no checked module, or the module has no
            entry for the program.
        ProgramGapError
            If the module's lowering stopped at a program gap, located at
            the step the gap names.
        """
        module = self.qiec_module
        if module is None:
            raise CompileError(
                f"program {decl.name!r} calls a named computation and must run "
                "as its checked computation, but the source has no checked module",
                decl.line,
                decl.col,
            )
        if module.gap:
            raise self._qiec_gaps[module.gap]
        if all(entry.name != decl.name for entry in module.entries):
            raise CompileError(
                f"program {decl.name!r} has no entry point in the checked module",
                decl.line,
                decl.col,
            )
        self._morphisms[decl.name] = CheckedProgram(
            domain,
            codomain,
            module,
            decl.name,
            refusal=self._call_refusals.get(decl.name),
            morphisms={
                name: morphism
                for name, morphism in self._morphisms.items()
                if isinstance(morphism, torch.nn.Module)
            },
        )

    def _open_grouped_block(
        self,
        step: GroupedMarginalizeStep,
        parent: GroupedBlock | None,
        class_sizes: Mapping[str, int],
        dependencies: Mapping[str, frozenset[str]],
        bound_vars: Mapping[str, AnySpace | None],
    ) -> GroupedBlock:
        """Describe a grouped block whose body is about to be compiled.

        Parameters
        ----------
        step : GroupedMarginalizeStep
            The block.
        parent : GroupedBlock or None
            The block around it.
        class_sizes : Mapping[str, int]
            The extent of each latent bound so far.
        dependencies : Mapping[str, frozenset[str]]
            The latents each binding depends on.
        bound_vars : Mapping[str, AnySpace | None]
            The names bound so far.

        Returns
        -------
        GroupedBlock
            The block, without its contributions.

        Raises
        ------
        CompileError
            If an object of the grouping plate is not declared, the class
            prior or one of its indices is not bound, or the plate lies in
            the enclosing block's in no way the compiler reads.
        """
        axes = step.over_objs or (cast(str, step.over_obj),)
        for name in axes:
            if name not in self._objects:
                raise CompileError(
                    f"grouped marginalize: `over` object {name!r} is not a "
                    "declared object",
                    step.line,
                    step.col,
                )
        if step.probs_var is None or step.probs_var not in bound_vars:
            raise CompileError(
                f"grouped marginalize: categorical prior {step.probs_var!r} is "
                "not bound in program scope",
                step.line,
                step.col,
            )
        for name in step.probs_indices:
            if name not in bound_vars:
                raise CompileError(
                    f"grouped marginalize: categorical prior {step.probs_var!r} "
                    f"is indexed by {name!r}, which is not bound in program scope",
                    step.line,
                    step.col,
                )
        sizes = tuple(int(self._objects[name].size) for name in axes)
        projection = None
        if parent is not None:
            projection = group_projection(axes, sizes, parent.axes, parent.sizes)
            if projection is None:
                raise CompileError(
                    f"grouped marginalize: an inner block grouped over {axes!r} "
                    f"(extent {math.prod(sizes)}) nests in a block grouped over "
                    f"{parent.axes!r} (extent {parent.units}), but the inner "
                    "plate must be an axis of the outer plate's extent or a "
                    "product with the outer plate as a factor",
                    step.line,
                    step.col,
                )
        return GroupedBlock(
            latent=step.var_name,
            class_count=step.class_size,
            axes=axes,
            sizes=sizes,
            prior=step.probs_var,
            prior_indices=step.probs_indices,
            prior_classes=tuple(
                name
                for name in class_sizes
                if name != step.var_name
                and any(
                    name in dependencies.get(binding, ())
                    for binding in (step.probs_var, *step.probs_indices)
                )
            ),
            parameterization=step.parameterization,
            reduction=cast(Reduction, step.reduction or "logsumexp"),
            parent=parent,
            projection=projection,
        )

    def _enumeration(
        self,
        step: GroupedMarginalizeStep,
        pending: tuple[
            str,
            str,
            tuple[DrawArgName | DrawArgIndex | str, ...],
            tuple[ProgramStep, ...],
            ObjectExpr | None,
        ],
        bound_vars: dict[str, AnySpace | None],
        codomain: SetObject | ContinuousSpace | None,
    ) -> _Enumeration:
        """Compile an ungrouped ``marginalize`` block and those nested in it.

        The block integrates the latent out analytically: for each
        value in the prior's finite support, the body's deterministic
        `let` steps are re-evaluated with the latent bound to that
        value and the terminal ``observe`` is scored against the
        clamped response, producing a per-row per-class log-likelihood
        ``(N, K)`` tensor. A ``score`` of the body adds its value to the
        log weight of the value of the latent it is computed at. Adding the per-class log-prior and reducing
        over the class axis (log-sum-exp by default) yields each row's
        marginal log-density; their sum is the block's single
        contribution to the joint. A block nested in the body is
        compiled the same way and runs at each value of this latent,
        where its marginal joins the likelihood.

        Supported priors are the finite-support discrete families the
        surface admits at a marginalize head: `Categorical` (support
        ``0 .. K-1`` with per-class prior ``probs[..., k]``) and
        `Bernoulli` (support ``{0, 1}`` with prior ``[1 - p, p]``). Any
        other family raises: a continuous family, a relaxation of a
        discrete one included, has no finite support, and its marginal
        is an integral rather than a sum.

        Parameters
        ----------
        step : GroupedMarginalizeStep
            The block's placeholder, which holds its reduction.
        pending : tuple
            The latent, its prior family and arguments, the body's steps
            and the latent's index.
        bound_vars : dict[str, AnySpace | None]
            The names bound around the block.
        codomain : SetObject or ContinuousSpace or None
            The program's codomain.

        Returns
        -------
        _Enumeration
            The block with the laws of its latent and its response, and
            the blocks nested in it.

        Raises
        ------
        CompileError
            If the prior has no finite support, the body holds a step no
            sum over atoms runs or more than one observation, or a block
            indexed by an object holds another block.
        """
        latent_name, prior_family, prior_args, body_steps, index = pending

        # Split the body into its deterministic `let` prefix and the
        # single terminal `observe`.
        local_bv: dict[str, AnySpace | None] = dict(bound_vars)
        local_bv[latent_name] = None
        # At each atom the latent is one value, so a let over it is typed
        # as its operands give and the observation reads it at that width.
        parameter_spaces = (
            self._parameter_space_stack[-1] if self._parameter_space_stack else {}
        )
        parameter_spaces[latent_name] = Euclidean(name=f"_{latent_name}", dim=1)
        deductions_globals = self._let_globals()
        body_lets: list[tuple[str, Callable]] = []
        potentials: list[str] = []
        inner: list[_Enumeration] = []
        observe_step: VectorisedObserveStep | DrawStep | None = None
        plates = self._site_plate_stack[-1] if self._site_plate_stack else {}
        for bstep in body_steps:
            if isinstance(bstep, VectorisedObserveStep | DrawStep):
                bstep = self._stated_by_rows(bstep, plates)
            if isinstance(bstep, LetStep | ScoreStep):
                form = "let" if isinstance(bstep, LetStep) else "score"
                self._reject_unknown_let_calls(
                    bstep.value,
                    deductions_globals,
                    local_bv,
                    form,
                    bstep.name,
                    bstep.line,
                    bstep.col,
                )
                body_reads = self._let_reads(bstep.value)
                fn = self._compiled_let(
                    _checked_layout(
                        self._locate_let_failure(
                            self._compile_let_expr(
                                bstep.value, globals_=deductions_globals
                            ),
                            form,
                            self._written_name(bstep.name),
                            bstep.line,
                            bstep.col,
                        ),
                        body_reads,
                        (
                            self._value_extents_stack[-1]
                            if self._value_extents_stack
                            else {}
                        ),
                        bstep.name,
                    ),
                    body_reads,
                    bstep.value,
                )
                body_lets.append((bstep.name, fn))
                if isinstance(bstep, ScoreStep):
                    potentials.append(bstep.name)
                local_bv[bstep.name] = None
                let_space = _let_space(
                    bstep.value, local_bv, parameter_spaces, self._function_widths()
                )
                if let_space is not None:
                    parameter_spaces[bstep.name] = let_space
            elif isinstance(bstep, VectorisedObserveStep):
                if observe_step is not None:
                    raise CompileError(
                        f"marginalize {latent_name!r}: an ungrouped "
                        "marginalize body admits exactly one observe step",
                        step.line,
                        step.col,
                    )
                observe_step = bstep
            elif isinstance(bstep, DrawStep) and bstep.is_observed:
                if observe_step is not None:
                    raise CompileError(
                        f"marginalize {latent_name!r}: an ungrouped "
                        "marginalize body admits exactly one observe step",
                        step.line,
                        step.col,
                    )
                observe_step = bstep
            elif (
                isinstance(bstep, GroupedMarginalizeStep)
                and (nested := self._ungrouped_marg_bodies.get(id(bstep))) is not None
            ):
                if index is not None and prior_family == "Bernoulli":
                    raise CompileError(
                        f"marginalize {latent_name!r}: a block that draws one "
                        f"value per element of {self._object_expr_text(index)!r} "
                        f"holds the block over {nested[0]!r}, which must be "
                        "grouped by the same object",
                        bstep.line,
                        bstep.col,
                    )
                inner.append(self._enumeration(bstep, nested, local_bv, codomain))
            else:
                raise CompileError(
                    f"marginalize {latent_name!r}: an ungrouped marginalize "
                    f"body admits only `let` bindings, scores and a single `observe` "
                    f"step; got {type(bstep).__name__}",
                    step.line,
                    step.col,
                )

        # Resolve the terminal observe's likelihood family and its
        # env-resolved argument references. A body with no observe
        # (the latent gates nothing observed) contributes only its
        # prior: the score reduces the log-prior over the support with
        # a zero likelihood.
        obs_family: ContinuousMorphism | None = None
        obs_args: tuple | None = None
        response_var: str | None = None
        batch: tuple[int, ...] = ()
        entries: DrawStep | None = None
        if observe_step is not None:
            batch, obs_synth = self._observation_batch(observe_step, plates)
            response_var = (
                observe_step.response_var
                if isinstance(observe_step, VectorisedObserveStep)
                else observe_step.vars[0]
            )
            laid_out: list[Step] = []
            entries = self._entry_arguments(
                obs_synth,
                batch,
                local_bv,
                laid_out,
                response_var,
                at_atom=index is not None,
            )
            obs_family, obs_args = self._resolve_draw_morphism(
                obs_synth if entries is None else entries,
                local_bv,
                Euclidean(name=f"_{response_var}", dim=1)
                if len(batch) > 1
                else codomain,
                plate_rows=(
                    None
                    if not batch
                    else math.prod(batch)
                    if entries is not None
                    else batch[0]
                ),
                batch_ndims=1 if entries is not None or not batch else len(batch),
                site=response_var,
                steps=laid_out,
            )
            body_lets.extend(
                (item.name, item.value) for item in laid_out if isinstance(item, Let)
            )

        # Resolve the prior family so the latent keeps a live, but
        # score-suppressed, draw: a forward trace still samples the
        # coordinate, while the block's integrated score step (not the
        # draw) carries the prior's density into the joint.
        prior_synth = DrawStep(
            vars=(latent_name,),
            morphism=prior_family,
            args=list(prior_args),
            is_observed=False,
            line=step.line,
            col=step.col,
        )
        prior_morph, prior_step_args = self._resolve_draw_morphism(
            prior_synth, local_bv, codomain
        )
        if prior_step_args is None or len(prior_step_args) != 1:
            raise CompileError(
                f"marginalize {latent_name!r}: the prior family "
                f"{prior_family!r} must carry exactly one named parameter "
                f"tensor argument",
                step.line,
                step.col,
            )
        prior_arg = prior_step_args[0]
        prior_parameterization = getattr(prior_args[0], "parameter", None)
        if prior_family == "Categorical" and prior_parameterization not in (
            "probs",
            "logits",
        ):
            raise CompileError(
                "Categorical requires exactly one explicit parameterization; "
                "use probs=... or logits=...",
                step.line,
                step.col,
            )

        # A single shared vector-valued likelihood parameter (e.g. a
        # `Categorical` row ``emission_rows[k]`` of shape ``(K_cat,)``)
        # must present a leading batch axis so the inline family reads
        # it as one distribution rather than ``K_cat`` scalar batches;
        # per-row scalar parameters (e.g. a Poisson rate of shape
        # ``(N,)``) need no such reshape. A vector-valued parameter is
        # the single ``var`` slot whose declared width exceeds one.
        shared_vector_theta = _shared_vector_parameter(obs_family)
        observation_weights = observe_step.weights if observe_step is not None else None
        observed_array_shape = batch[1:]

        _CATEGORICAL = prior_family == "Categorical"
        _BERNOULLI = prior_family == "Bernoulli"
        if not (_CATEGORICAL or _BERNOULLI):
            raise CompileError(
                f"marginalize {latent_name!r}: prior family {prior_family!r} "
                "has no finite support to sum over; a marginalize block sums "
                "its latent out over the atoms of a Categorical or a "
                "Bernoulli. A continuous latent's marginal is an integral "
                "over its support, which no finite sum computes: draw it with "
                "`sample` and let inference integrate it out, or draw a "
                "two-point latent from `Bernoulli`",
                step.line,
                step.col,
            )
        # A family with a fixed set of atoms has no alphabet for the index to
        # name, so the index replicates the latent, one per element. The
        # index of a class family names its classes, and the latent is one.
        unit_axes: tuple[str, ...] = ()
        unit_sizes: tuple[int, ...] = ()
        if _BERNOULLI and index is not None:
            plate = self._resolve_plate_index(
                index, f"marginalize {latent_name!r}", step.line, step.col
            )
            unit_axes = (self._object_expr_text(index),)
            unit_sizes = (int(plate.size),)
        observation: EnumeratedObservation | None = None
        if obs_family is not None and response_var is not None:
            assert observe_step is not None
            rows: int | None = (
                batch[0] if batch else unit_sizes[0] if unit_sizes else None
            )
            index_map: str | None = None
            if isinstance(observe_step, VectorisedObserveStep):
                rows = int(
                    self._resolve_plate_index(
                        observe_step.index_set,
                        f"indexed observe {response_var!r}",
                        step.line,
                        step.col,
                    ).size
                )
                if observe_step.index_map_axes is not None:
                    raise CompileError(
                        f"observation {response_var!r} maps its rows to a product "
                        f"of objects, and the block over {latent_name!r} is not "
                        "grouped over one",
                        observe_step.line,
                        observe_step.col,
                    )
                if unit_axes and observe_step.index_map_var is None:
                    # One latent per element of the annotated object groups
                    # the rows by that object.
                    assert index is not None
                    self._check_identity_plate(
                        observe_step,
                        nominal_factors(index, self._nominal_factors_of),
                        object_text(index),
                    )
                index_map = observe_step.index_map_var if unit_axes else None
            extents = self._value_extents_stack[-1] if self._value_extents_stack else {}
            unit_indexed = {
                name for name, shape in extents.items() if shape[:1] == unit_sizes
            }
            latent_dependent = {latent_name}
            for name, fn in body_lets:
                reads = reads_of(fn) or frozenset()
                if reads & unit_indexed:
                    unit_indexed.add(name)
                if reads & latent_dependent:
                    latent_dependent.add(name)
            arguments = set(_arg_names(obs_args or ()))
            observation = EnumeratedObservation(
                response=response_var,
                family=obs_family,
                arguments=obs_args,
                shared_vector=shared_vector_theta,
                row_axis=self._object_expr_text(observe_step.index_set)
                if isinstance(observe_step, VectorisedObserveStep)
                else (unit_axes[0] if unit_axes else None),
                placeholder=None
                if rows is None
                else torch.zeros(
                    rows, *observed_array_shape, *_response_event(obs_family)
                ),
                array_shape=observed_array_shape,
                entry_rows=entries is not None,
                index_map=index_map,
                unit_names=frozenset(arguments & unit_indexed),
                latent_names=frozenset(arguments & latent_dependent),
                units=math.prod(unit_sizes),
                weights=observation_weights,
                event=observe_step.event,
            )
        body_names = {latent_name, *(name for name, _ in body_lets)}
        body_reads: set[str] = set()
        for _, fn in body_lets:
            declared = reads_of(fn)
            assert declared is not None
            body_reads |= declared
        block = EnumeratedBlock(
            latent=latent_name,
            axes=unit_axes,
            sizes=unit_sizes,
            prior=prior_arg,
            binary=_BERNOULLI,
            parameterization=prior_parameterization,
            reduction=cast(Reduction, step.reduction or "logsumexp"),
            lets=tuple(body_lets),
            potentials=tuple(potentials),
            observation=observation,
            body_reads=frozenset(body_reads - body_names),
            inner=tuple(item.block for item in inner),
        )
        return _Enumeration(block=block, prior=prior_morph, inner=tuple(inner))

    def _compile_ungrouped_marginalize(
        self,
        step: GroupedMarginalizeStep,
        pending: tuple[
            str,
            str,
            tuple[DrawArgName | DrawArgIndex | str, ...],
            tuple[ProgramStep, ...],
            ObjectExpr | None,
        ],
        steps: list[Step],
        bound_vars: dict[str, AnySpace | None],
        codomain: SetObject | ContinuousSpace | None,
    ) -> None:
        """Compile an ungrouped ``marginalize`` block into its score steps.

        A block without a ``score`` in its body is one step, the
        observations' likelihood. One with a ``score`` is two whose sum is
        the block's log weight: what the block weighs without its
        observations, a potential of the prior, and what the observations
        change that by, which prior-only inference omits.

        The latents, the bodies' deterministic lets and the responses stay
        live, so a forward trace still samples them. A latent is a
        deterministic binding rather than a site, since the score holds its
        density, and a response is wrapped in a
        [`MarginalizedFactor`][quivers.continuous.morphisms.MarginalizedFactor],
        so neither adds its own factor to the joint.

        Parameters
        ----------
        step : GroupedMarginalizeStep
            The block's placeholder.
        pending : tuple
            The latent, its prior family and arguments, the body's steps
            and the latent's index.
        steps : list[Step]
            The compiled steps, to which the block's are added.
        bound_vars : dict[str, AnySpace | None]
            The names bound around the block, to which it adds its own.
        codomain : SetObject or ContinuousSpace or None
            The program's codomain.

        Raises
        ------
        CompileError
            If the block cannot be run at each atom of its latent.
        """
        enumeration = self._enumeration(step, pending, bound_vars, codomain)
        block = enumeration.block
        for live in enumeration.live_steps():
            steps.append(live)
            for name in (
                live.names if isinstance(live, Observe) else (cast(Let, live).name,)
            ):
                bound_vars[name] = None
        marg_name = f"_marg_{block.latent}"
        bound_vars[marg_name] = None

        def _enumerated_score(
            env: dict[str, torch.Tensor], _block: EnumeratedBlock = block
        ) -> torch.Tensor:
            """The block's observations' part of the score.

            Parameters
            ----------
            env : dict[str, torch.Tensor]
                The bindings.

            Returns
            -------
            torch.Tensor
                ``(1,)``.
            """
            return _block.score(env)

        def _enumerated_potential(
            env: dict[str, torch.Tensor], _block: EnumeratedBlock = block
        ) -> torch.Tensor:
            """The part of the block's score that its scores alone leave.

            Parameters
            ----------
            env : dict[str, torch.Tensor]
                The bindings.

            Returns
            -------
            torch.Tensor
                ``(1,)``.
            """
            return _block.potential_weights(env).sum().reshape(1)

        parts, shared = enumeration.scored_parts()
        if block.has_potential:
            potential_name = f"{marg_name}$potential"
            bound_vars[potential_name] = None
            steps.append(
                Score(
                    name=potential_name,
                    role="potential",
                    score=_compiled_step(
                        _enumerated_potential,
                        block.score_reads,
                        _first_obstacle(*parts),
                        shared,
                    ),
                )
            )
        if block.has_potential and not block.responses:
            return
        steps.append(
            Score(
                name=marg_name,
                role="likelihood",
                score=_compiled_step(
                    _enumerated_score,
                    block.score_reads,
                    _first_obstacle(*parts),
                    shared,
                ),
                units=block.factorization(),
                under=_under(block.score, block.score_reads),
            )
        )

    def _inline_sampleable_references(
        self, family, arguments, bound_names, *, references=None, site=None
    ):
        """Expand fixed declared sampleables through canonical source resolution.

        Parameters
        ----------
        family : str
            Consuming family, whose semantic parameter constraints identify
            sampleable positions.
        arguments : tuple
            Original structural draw arguments, retaining keyword order.
        bound_names : set[str]
            Lexical values that take precedence over module declarations.
        references : dict or None
            Optional destination for learned native kernels consuming the
            original program input rather than a fixed initializer.
        site : str or None
            Current draw site, selecting its scoped latent-network context.

        Returns
        -------
        tuple
            Arguments with fixed sampleable references replaced by their
            original initializer trees; numeric references remain lexical.

        Raises
        ------
        CompileError
            If a referenced declaration contains a recursive initializer.
        """
        record = self._distribution_families.get(
            FAMILY_ALIASES.get(family, family) or family
        )
        if record is None or not any(
            parameter.constraint == "sampleable" for parameter in record.parameters
        ):
            return arguments
        morphisms = morphism_table(self._module)
        aliases = build_let_table(self._module)

        def sampleable(value, seen):
            if isinstance(value, DrawArgList):
                return value.with_(
                    items=tuple(sampleable(item, seen) for item in value.items)
                )
            if isinstance(value, DrawArgDist):
                return value.with_(args=arguments_for(value.family, value.args, seen))
            if not isinstance(value, DrawArgName) or value.text in bound_names:
                return value
            if value.text not in morphisms and value.text not in aliases:
                return value
            resolved = resolve_step_dist(
                value.text,
                None,
                morphisms=morphisms,
                lets=aliases,
                family_registry=frozenset(self._distribution_families),
                target="native",
                native_kernel=True,
            )
            declaration = morphisms.get(resolved.original_morphism_name)
            initializer = declaration.init_family if declaration is not None else None
            # Bare family declarations contain learned kernels, whose input
            # context is retained by the ordinary named-morphism path.
            if initializer is None or not initializer.args:
                if references is not None:
                    native = self._morphisms.get(resolved.original_morphism_name)
                    if isinstance(native, ContinuousMorphism):
                        contexts = self._sampleable_context_stack
                        references[value.text] = (
                            contexts[-1].get((site, value.text), (native, "_x_input"))
                            if contexts and site is not None
                            else (native, "_x_input")
                        )
                return value
            name = resolved.original_morphism_name
            if name in seen:
                raise CompileError(
                    f"recursive sampleable initializer {name!r}", value.line, value.col
                )
            return DrawArgDist(
                family=initializer.family,
                args=arguments_for(initializer.family, initializer.args, (*seen, name)),
                line=value.line,
                col=value.col,
            )

        def arguments_for(current, args, seen):
            record = self._distribution_families.get(
                FAMILY_ALIASES.get(current, current) or current
            )
            if record is None or not any(
                parameter.constraint == "sampleable" for parameter in record.parameters
            ):
                return args
            bound = bind_family_arguments(
                current,
                args,
                get_inline_param_names(current, self._family_catalog) or (),
            )
            parameter_aliases = PARAMETER_ALIASES.get(current, {})
            values = []
            for name, argument in bound:
                semantic = parameter_aliases.get(name, name)
                parameter = record.parameter(semantic)
                if parameter.constraint == "sampleable":
                    argument = sampleable(argument, seen)
                elif isinstance(argument, DrawArgDist):
                    argument = argument.with_(
                        args=arguments_for(argument.family, argument.args, seen)
                    )
                values.append(DrawArgNamed(parameter=name, value=argument))
            return tuple(values)

        return arguments_for(family, arguments, ())

    def _resolve_draw_morphism(
        self,
        draw,
        bound_vars: dict[str, AnySpace | None],
        program_codomain: SetObject | ContinuousSpace | None,
        *,
        plate_rows: int | None = None,
        batch_ndims: int | None = None,
        coordinates: int | None = None,
        site: str | None = None,
        steps: list[Step] | None = None,
    ) -> tuple:
        """Resolve a draw step's morphism, handling both named morphisms
        and inline distribution families.

        Parameters
        ----------
        draw : DrawStep
            The draw step to resolve.
        bound_vars : dict
            Currently bound variable types.
        program_codomain : object
            The program's declared codomain (for type inference).
        plate_rows : int | None
            The rows of the plate an indexed observe scores the family
            over, one family per row; ``None`` for a draw of its own.
            A vector over the plate's rows filling a rank-0 parameter
            holds one entry per row, which the family reads at its row.
        batch_ndims : int or None
            Explicit row and independent array rank. None uses one axis
            for a plate and zero for an unplated construction.
        site : str or None
            The site the draw fills; the name it binds by default.
        steps : list[Step] or None
            The compiled steps, extended with the ones that lay out the
            arguments of a nested law; ``None`` where no step can precede the
            draw.

        Returns
        -------
        tuple of (morphism, step_args)
            The compiled morphism and the variable-only args for
            the step spec (None = use program input).

        Raises
        ------
        CompileError
            If the draw passes arguments to a latent morphism whose
            `~ Family(...)` prior fixes them.
        """
        prior = self._latent_priors.get(draw.morphism)
        if prior is not None:
            # A latent morphism declared `~ Family(args)` is drawn from as
            # that family, whose arguments the declaration fixes.
            refusal = prior_draw_refusal(draw.morphism, prior, draw.args)
            if refusal is not None:
                raise CompileError(refusal, draw.line, draw.col)
            return self._resolve_draw_morphism(
                draw.with_(morphism=prior.family, args=prior.args),
                bound_vars,
                program_codomain,
                plate_rows=plate_rows,
                site=site,
                steps=steps,
            )
        if draw.morphism in self._morphisms:
            morph = self._morphisms[draw.morphism]
            if isinstance(morph, LearnedFunction):
                raise CompileError(
                    learned_function_draw_message(draw.morphism), draw.line, draw.col
                )
            if isinstance(morph, Decoder):
                raise CompileError(
                    decoder_draw_message(draw.morphism), draw.line, draw.col
                )
            if isinstance(morph, Encoder):
                raise CompileError(
                    encoder_draw_message(draw.morphism), draw.line, draw.col
                )
            if isinstance(morph, torch.nn.Module) and any(
                isinstance(module, AttentionSource) for module in morph.modules()
            ):
                raise CompileError(
                    attention_draw_message(draw.morphism), draw.line, draw.col
                )
            if draw.args is not None:
                for a in draw.args:
                    # A named morphism consumes only identifier
                    # references: bare identifiers (`DrawArgName`),
                    # bracket-indexed references (`DrawArgIndex`),
                    # or legacy bare `str` values from compiler-
                    # synthesized steps. Numeric literals, nested
                    # distribution calls, and list literals are
                    # rejected.
                    if isinstance(a, (DrawArgName, DrawArgIndex)) or isinstance(a, str):
                        continue
                    raise CompileError(
                        f"literal argument {a!r} not allowed for "
                        f"named morphism {draw.morphism!r}",
                        draw.line,
                        draw.col,
                    )
            # A bracket-indexed reference becomes an `Indexed` step
            # argument, which the program gathers through at runtime.
            step_args: tuple[StepArgument, ...] | None
            if draw.args is None:
                step_args = None
            else:
                converted: list[StepArgument] = []
                for a in draw.args:
                    if isinstance(a, DrawArgName):
                        converted.append(a.text)
                    elif isinstance(a, DrawArgIndex):
                        converted.append(Indexed(name=a.name, indices=plain_indices(a)))
                    else:
                        converted.append(str(a))
                step_args = tuple(converted)
            return (morph, step_args)
        param_names = get_inline_param_names(draw.morphism, self._family_catalog)
        if param_names is not None:
            if draw.args is None:
                raise CompileError(
                    f"inline distribution {draw.morphism!r} requires arguments (e.g. {draw.morphism}(...))",
                    draw.line,
                    draw.col,
                )
            draw = self._nested_arguments(
                draw, draw.vars[0] if site is None else site, bound_vars, steps
            )
            sampleable_references = {}
            draw = draw.with_(
                args=self._inline_sampleable_references(
                    draw.morphism,
                    draw.args,
                    set(bound_vars)
                    | (
                        set(self._parameter_space_stack[-1])
                        if self._parameter_space_stack
                        else set()
                    ),
                    references=sampleable_references,
                    site=draw.vars[0] if draw.vars else "value",
                )
            )
            axes_override = self._axes_codomain(getattr(draw, "axes", None))
            try:
                inline_codomain = self._infer_inline_codomain(
                    draw.morphism,
                    draw.args,
                    draw.vars,
                    program_codomain if axes_override is None else axes_override,
                    event_axis=axes_override,
                    line=draw.line,
                    col=draw.col,
                )
                parameter_spaces = (
                    self._parameter_space_stack[-1]
                    if self._parameter_space_stack
                    else {}
                )
                value_extents = (
                    self._value_extents_stack[-1] if self._value_extents_stack else {}
                )
                variable_types = {
                    **{
                        name: space
                        for name, space in parameter_spaces.items()
                        if bound_vars.get(name) is None
                    },
                    **{k: v for k, v in bound_vars.items() if v is not None},
                }
                if plate_rows is not None:
                    per_row = _per_row_parameters(
                        draw.morphism,
                        draw.args,
                        param_names,
                        value_extents,
                        plate_rows,
                        self._family_catalog,
                    )
                    variable_types = {
                        **variable_types,
                        **{
                            name: Euclidean(
                                name=f"_{name}", dim=plate_rows, plate_rows=plate_rows
                            )
                            for name in per_row
                        },
                    }
                    value_extents = {
                        name: extents
                        for name, extents in value_extents.items()
                        if name not in per_row
                    }
                morph, var_args = make_inline_distribution(
                    draw.morphism,
                    draw.args,
                    inline_codomain,
                    value_extents=value_extents,
                    variable_types=variable_types,
                    sampleable_references=sampleable_references,
                    families=self._family_catalog,
                    batch_ndims=(
                        int(plate_rows is not None)
                        if batch_ndims is None
                        else batch_ndims
                    ),
                )
                broadcast = self._broadcast_codomain(
                    draw, morph, axes_override, coordinates
                )
                if broadcast is not None:
                    morph, var_args = make_inline_distribution(
                        draw.morphism,
                        draw.args,
                        broadcast,
                        value_extents=value_extents,
                        variable_types=variable_types,
                        sampleable_references=sampleable_references,
                        families=self._family_catalog,
                        batch_ndims=(
                            int(plate_rows is not None)
                            if batch_ndims is None
                            else batch_ndims
                        ),
                    )
            except UnsizedParameterError as exc:
                # An inline family the checked program cannot size is
                # refused at the draw; when the checked program itself
                # fails to lower, its located diagnostic says why first.
                _ = self.qiec_module
                raise CompileError(str(exc), draw.line, draw.col) from exc
            except ValueError:
                # When the checked program fails to lower, its located
                # diagnostic says why first.
                _ = self.qiec_module
                raise
            except TypeError as exc:
                # A family constructor rejecting the call site's
                # argument list (too few / too many parameters) is a
                # user error in the QVR source, so it is reported
                # against the draw step rather than escaping as a raw
                # ``TypeError`` from the builder's own signature. The
                # declared parameter list is appended only when the
                # call site's arity disagrees with it, since several
                # families (Dirichlet's flattened concentration
                # vector) legitimately take a different count.
                detail = f"call to {draw.morphism!r} failed: {exc}"
                if len(draw.args) != len(param_names):
                    detail += (
                        f"; {draw.morphism} takes {len(param_names)} "
                        f"argument(s) ({', '.join(param_names)}), and "
                        f"{len(draw.args)} were given"
                    )
                raise CompileError(detail, draw.line, draw.col) from exc
            if isinstance(morph, MixedInlineDistribution):
                morph.site = draw.vars[0]
            return (morph, var_args)
        registry = _get_family_registry()
        if draw.morphism in registry:
            raise CompileError(
                f"distribution family {draw.morphism!r} is not supported as an inline distribution; declare it as a continuous morphism instead",
                draw.line,
                draw.col,
            )
        raise CompileError(
            f"undefined morphism or distribution family {draw.morphism!r}",
            draw.line,
            draw.col,
        )

    def _broadcast_codomain(
        self,
        draw: DrawStep,
        morph: ContinuousMorphism,
        axes_override: AnySpace | None,
        coordinates: int | None = None,
    ) -> AnySpace | None:
        """The codomain of a scalar family drawn over an axis.

        A continuous scalar family whose axis-role clause names an axis
        draws one independent variate per element of it, whatever extents
        its parameters have. A scalar family whose parameters are vector-valued bindings, with
        no axis-role clause, draws one independent variate per entry of
        its parameters: its value has their broadcast extent, as the
        checked elaboration types the site.

        Parameters
        ----------
        draw : DrawStep
            The draw.
        morph : ContinuousMorphism
            The family built at the draw's scalar codomain.
        axes_override : AnySpace | None
            The space an axis-role clause names, if any.
        coordinates : int | None
            The entries of the draw's value, when the checked program gives
            them and no numeric parameter does.

        Returns
        -------
        AnySpace | None
            The codomain widened to the named axis or to the parameters'
            extent, or ``None`` when the draw is one variate per row.

        Raises
        ------
        CompileError
            If two parameters have different extents of more than one
            entry, which do not broadcast.
        """
        record = self._distribution_families.get(draw.morphism)
        spec = getattr(morph, "_param_spec", None)
        codomain = morph.codomain
        if (
            record is None
            or record.event_rank != 0
            or not isinstance(codomain, Euclidean | PositiveReals)
        ):
            return None
        if coordinates is not None and coordinates > 1:
            return type(codomain)(name=codomain.name, dim=coordinates)
        if codomain.dim != 1:
            return None
        if axes_override is not None:
            width = self._axis_event_size(axes_override)
            if record.discrete or width is None or width == 1:
                return None
            return codomain.with_(dim=width)
        if spec is None:
            return None
        extents = list(
            dict.fromkeys(
                int(w)
                for position, ((kind, w), rank) in enumerate(
                    zip(
                        spec,
                        getattr(morph, "_param_event_ranks", (0,) * len(spec)),
                        strict=True,
                    )
                )
                if position not in getattr(morph, "_context_parameters", ())
                and rank == 0
                and kind == "var"
                and w is not None
                and w > 1
            )
        )
        if not extents:
            return None
        if len(extents) > 1:
            raise CompileError(
                f"{draw.morphism} draw of {draw.vars[0]!r} reads parameters of "
                f"{' and '.join(map(str, extents))} entries, which do not "
                f"broadcast to one extent",
                draw.line,
                draw.col,
            )
        return codomain.with_(dim=extents[0])

    def _available_qiec_module(self) -> QiecModule | None:
        """Read optional checked metadata after preserving native diagnostics.

        Returns
        -------
        QiecModule | None
            Available checked metadata, or None when lowering rejected the
            source. Native declaration checks then report their own located
            diagnostics; compile still requires checked lowering before returning.
        """
        try:
            return self.qiec_module
        except QiecDiagnosticError:
            return None

    def _host_data_spaces(self, program: str) -> dict[str, AnySpace]:
        """The spaces the host data a program reads are checked at.

        Parameters
        ----------
        program : str
            The program's name.

        Returns
        -------
        dict[str, AnySpace]
            Each real-valued host datum of the program's checked entry
            as a Euclidean space: one coordinate for a scalar, and for a
            tensor its entries, read as rows of the plate its checked
            axes name when it ranges over one. Empty when the module has
            no checked entry for the program, or when the module does not
            lower: its diagnostic is then raised where `compile` reads
            the module, after the declarations' own diagnostics.
        """
        module = self._available_qiec_module()
        if module is None:
            return {}
        instantiated = self._instantiated_program_contracts.get(program)
        entry = (
            instantiated[0]
            if instantiated is not None
            else next((e for e in module.entries if e.name == program), None)
        )
        if entry is None:
            return {}
        plates = {axis.name for site in entry.sites for axis in site.batch}
        spaces: dict[str, AnySpace] = {}
        for parameter in entry.parameters:
            if parameter.role != "data":
                continue
            # A datum ranges over a plate when it fills a plated draw's
            # parameter one row at a time, or when it is a vector a let
            # reads along a plate's rows; a tensor over its own axes,
            # such as a Cholesky factor, is one value.
            space = _checked_real_space(
                parameter.name,
                parameter.type,
                parameter.per_row
                or (len(parameter.axes) == 1 and parameter.axes[0] in plates),
            )
            if space is not None:
                spaces[parameter.name] = space
        return spaces

    def _checked_value_extents(
        self, program: str, steps: tuple[ProgramStep, ...] = ()
    ) -> dict[str, tuple[int, ...]]:
        """The extents of the values a program binds, as its checked body types them.

        A gather ``mu[z]`` passed to a family reads, per index, the
        value left after the gathered axes; the extents say whether that
        is one entry of a vector or one row of a matrix, which a flat
        parameter space does not.

        Parameters
        ----------
        program : str
            The program's name.
        steps : tuple[ProgramStep, ...]
            The surface steps compiled from it. A draw argument one of them
            computes is held by a generated let, whose extents are those of
            the checked draw's argument.

        Returns
        -------
        dict[str, tuple[int, ...]]
            Each host datum's, site's, and let's extents by name. Empty
            when the module has no checked computation for the program,
            or when the module does not lower: its diagnostic is then
            raised where `compile` reads the module.
        """
        module = self._available_qiec_module()
        if module is None:
            return {}
        instantiated = self._instantiated_program_contracts.get(program)
        entry = (
            instantiated[0]
            if instantiated is not None
            else next((e for e in module.entries if e.name == program), None)
        )
        if entry is None:
            return {}
        computation = next(
            (c for c in module.computations if c.id == entry.computation), None
        )
        if computation is None:
            return {}
        parameters = computation.parameters
        body = computation.body
        if instantiated is not None:
            substitution = instantiated[1]
            parameters = tuple(
                local.with_(type=substitute_type(local.type, substitution))
                for local in parameters
            )
            body = substitute_computation(body, substitution)
        parts = (parameters, body, *_program_helpers(module, body))
        return {
            **_checked_local_extents(parts),
            **_hoisted_argument_extents(steps, parts),
        }

    def _checked_alignments(
        self, program: str
    ) -> dict[str, dict[tuple[str | int, ...], LawArgument]]:
        """The axis of its draw each axis of a parameter is, for every draw.

        The checked program lays each argument of a draw out over the draw's
        axes, so this reads the pairing the elaborator made and makes none.

        Parameters
        ----------
        program : str
            The program's name.

        Returns
        -------
        dict[str, dict[tuple[str | int, ...], LawArgument]]
            By draw and by path from its law to an argument, the argument.

        Raises
        ------
        CompileError
            If two terms of the checked program lay one draw's arguments out
            differently.
        """
        checked = self._checked_program_body(program)
        module = self._available_qiec_module()
        if checked is None or module is None:
            return {}
        _, body = checked
        found: dict[str, dict[tuple[str | int, ...], LawArgument]] = {}
        for name, laws in _checked_laws(
            (body, *_program_helpers(module, body))
        ).items():
            readings = [dict(law_arguments(law)) for law in laws]
            if any(reading != readings[0] for reading in readings[1:]):
                raise CompileError(
                    f"the checked program reads the parameters of {name!r} over its "
                    "axes in more than one way",
                    0,
                    0,
                )
            found[name] = readings[0]
        return found

    def _checked_site_plate(
        self, plates: Mapping[str, PlateShape], name: str, line: int, col: int
    ) -> PlateShape:
        """The plate the checked program gives a draw's site.

        Parameters
        ----------
        plates : Mapping[str, PlateShape]
            The plate of each site of the checked program.
        name : str
            The drawn variable.
        line : int
            The draw's source line, for diagnostics.
        col : int
            The draw's source column, for diagnostics.

        Returns
        -------
        PlateShape
            The site's plate.

        Raises
        ------
        QiecDiagnosticError
            If the checked program failed to lower, with its diagnostic.
        CompileError
            If the checked program has no site for the draw.
        """
        if name not in plates:
            # A checked program that fails to lower says why first.
            _ = self.qiec_module
            raise CompileError(
                f"the checked program has no site for the draw of {name!r}",
                line,
                col,
            )
        return plates[name]

    def _plate_extents(
        self, axes: tuple[PlateAxis, ...], name: str, line: int, col: int
    ) -> tuple[int, ...]:
        """The extents of a checked draw's batch axes.

        An axis the checked program sizes by a literal has that extent;
        one it sizes by a declared finite object, that object's size.

        Parameters
        ----------
        axes : tuple[PlateAxis, ...]
            The batch axes.
        name : str
            The drawn variable, for diagnostics.
        line : int
            The draw's source line, for diagnostics.
        col : int
            The draw's source column, for diagnostics.

        Returns
        -------
        tuple[int, ...]
            The extents, outermost first.

        Raises
        ------
        CompileError
            If an axis has neither a literal extent nor a finite object.
        """
        extents: list[int] = []
        for axis in axes:
            literal = _literal_extents((axis,))
            obj = self._objects.get(axis.name)
            if literal is not None:
                extents.extend(literal)
            elif isinstance(obj, SetObject):
                extents.append(int(obj.size))
            else:
                raise CompileError(
                    f"the draw of {name!r} is batched over {axis.name!r}, "
                    f"whose extent the checked program leaves open",
                    line,
                    col,
                )
        return tuple(extents)

    def _annotation_is_event_axis(
        self, step: PlateDrawStep, annotation_is_plate: bool
    ) -> str | None:
        """The object an index annotation names as a vector family's event axis.

        The checked elaboration decides what an annotation names: a draw
        whose checked batch does not lead with its annotation reads the
        annotation ``w : K`` as its event axis
        (``Dirichlet(concentration=1.0)`` annotated ``: K`` is one point
        of the ``K``-simplex, per element of any ``iid_over`` axes).

        Parameters
        ----------
        step : PlateDrawStep
            The annotated draw.
        annotation_is_plate : bool
            Whether the draw's checked batch leads with the annotation.

        Returns
        -------
        str | None
            The annotation's object name when it is the event axis of a
            family of event rank one; ``None`` when it is the plate, when
            the family has no event axis of rank one, or when the draw
            states its event axes.
        """
        record = self._distribution_families.get(step.morphism)
        axes = getattr(step, "axes", None)
        if (
            record is None
            or record.event_rank != 1
            or get_inline_param_names(step.morphism, self._family_catalog) is None
            or (axes is not None and axes.over)
            or not isinstance(step.index, TypeName)
            or annotation_is_plate
        ):
            return None
        return step.index.name

    def _checked_inline_draw(
        self,
        draw: DrawStep,
        bound_vars: dict[str, AnySpace | None],
        codomain: SetObject | ContinuousSpace | None,
        plates: Mapping[str, PlateShape] | None,
        steps: list[Step],
    ) -> tuple[ContinuousMorphism, tuple[StepArgument, ...] | None]:
        """Compile an unannotated inline draw at its checked site's plate.

        The checked site's batch axes lead the value, in the order the
        checked program reads them: the ``iid_over`` axes, then the
        ``over`` axes beyond the family's event rank, or else the axes
        an argument carries beyond its parameter's rank. The family is
        built once for one element of that batch, reading an argument
        over the batch one entry per element: ``Normal(loc=mu)`` with
        ``mu`` a vector draws one normal per entry of ``mu``, and
        ``Dirichlet(concentration=c)`` with ``c`` a ``(B, K)`` matrix
        one ``K``-simplex point per row of ``c``.

        Parameters
        ----------
        draw : DrawStep
            The draw, of one variable from an inline family.
        bound_vars : dict[str, AnySpace | None]
            The variables bound so far and their spaces.
        codomain : SetObject | ContinuousSpace | None
            The program's declared codomain, for type inference.
        plates : Mapping[str, PlateShape] | None
            The plate of each site of the checked program; ``None`` for
            a program the checked module holds no entry for, whose draw
            keeps the runtime's own reading (`_native_draw_plate`).
        steps : list[Step]
            The compiled steps, extended with those that lay out the draw's
            arguments.

        Returns
        -------
        tuple[ContinuousMorphism, tuple[StepArgument, ...] | None]
            The draw's morphism and its step arguments.

        Raises
        ------
        CompileError
            If the checked program has no site for the draw or leaves a
            batch axis's extent open.
        """
        if plates is None:
            batch, _ = self._native_draw_plate(draw, None, bound_vars)
            law_event: tuple[PlateAxis, ...] = ()
        else:
            plate = self._checked_site_plate(plates, draw.vars[0], draw.line, draw.col)
            law_event = plate.event
            batch = self._plate_extents(plate.batch, draw.vars[0], draw.line, draw.col)
        array = self._independent_over_axes(
            draw.morphism, draw.axes, draw.line, draw.col
        )
        stated = draw.axes is not None and bool(draw.axes.over or draw.axes.iid_over)
        if (
            array is None
            and len(batch) > 1
            and not stated
            and not self._reads_a_law(draw)
        ):
            # The arguments alone give the draw its independent axes.
            array = batch, None
        if array is not None:
            drawn = draw.with_(axes=array[1])
            entries = self._entry_arguments(
                drawn,
                batch,
                bound_vars,
                steps,
                draw.vars[0],
            )
            family, step_args = self._resolve_draw_morphism(
                drawn if entries is None else entries,
                bound_vars,
                Euclidean(name=f"_{draw.vars[0]}", dim=1),
                plate_rows=None if entries is None else math.prod(batch),
                batch_ndims=None if entries is None else 1,
                steps=steps,
            )
            return _plated(family, batch), step_args
        law = self._reads_a_law(draw)
        if (
            batch
            and not stated
            and not (law and law_event)
            and self._holds_batch_as_coordinates(draw)
        ):
            # a real scalar family holds the batch its arguments carry as
            # its own coordinates, one variate per entry, as it broadcasts
            # a vector binding: the value keeps the run's axis, so a draw
            # whose arguments vary by run (a scan cell's state) is one
            # variate per run and entry
            width = math.prod(batch)
            typed = {
                **bound_vars,
                **{
                    name: Euclidean(name=f"_{name}", dim=width)
                    for name in self._batched_arguments(draw, batch)
                },
            }
            family, step_args = self._resolve_draw_morphism(
                draw,
                typed,
                codomain,
                coordinates=width if law else None,
                steps=steps,
            )
            if not law and typed == bound_vars and family.codomain.dim == 1 != width:
                # No argument varies over the coordinates the annotation
                # states: each is one variate at the shared parameters.
                return _plated(family, batch), step_args
            if getattr(family.codomain, "dim", None) != width:
                raise CompileError(
                    f"{draw.morphism} draw of {draw.vars[0]!r} is one variate per "
                    f"entry of its {width}-entry arguments, but the runtime builds "
                    f"the family at {getattr(family.codomain, 'dim', None)} entries",
                    draw.line,
                    draw.col,
                )
            return family, step_args
        family, step_args = self._resolve_draw_morphism(
            draw.with_(
                axes=draw.axes.with_(iid_over=())
                if draw.axes is not None and draw.axes.over
                else None
            ),
            bound_vars,
            codomain,
            plate_rows=math.prod(batch) if batch else None,
            # A law with axes of its own is one variate per batch entry.
            batch_ndims=len(batch) if batch and law and law_event else None,
            steps=steps,
        )
        return _plated(family, batch), step_args

    def _native_draw_plate(
        self,
        step: PlateDrawStep | DrawStep,
        index: SetObject | None,
        bound_vars: Mapping[str, AnySpace | None],
    ) -> tuple[tuple[int, ...], bool]:
        """The batch a draw takes in a program with no checked entry.

        Such a program has no checked site to read, so the runtime reads
        the draw itself: the ``over`` axes beyond the family's event rank
        are independent axes; an annotation is the plate before them,
        except on a matrix family, whose annotation sizes the matrix, and
        on a vector family whose arguments fix no other event size, whose
        annotation is its event axis (`_annotation_fixes_the_event`).

        Parameters
        ----------
        step : PlateDrawStep | DrawStep
            The draw.
        index : SetObject | None
            The annotation's object; ``None`` for an unannotated draw.
        bound_vars : Mapping[str, AnySpace | None]
            The spaces of the names bound so far.

        Returns
        -------
        tuple[tuple[int, ...], bool]
            The batch extents, outermost first, and whether the
            annotation is the plate.

        Raises
        ------
        CompileError
            If a matrix-valued family names independent axes, or an axis
            names no finite object.
        """
        axes = getattr(step, "axes", None)
        array = self._independent_over_axes(step.morphism, axes, step.line, step.col)
        shape = () if array is None else array[0]
        if index is None or not isinstance(step, PlateDrawStep):
            return shape, False
        matrix = (
            self._matrix_family_spec(step.morphism) is not None
            or step.morphism == "InverseWishart"
        )
        if matrix or self._annotation_fixes_the_event(step, index, bound_vars):
            return (), False
        return (int(index.size), *shape), True

    def _annotation_fixes_the_event(
        self,
        step: PlateDrawStep,
        index: SetObject,
        bound_vars: Mapping[str, AnySpace | None],
    ) -> bool:
        """Whether an annotation names a vector family's event in a native draw.

        A vector family's draw annotated ``w : K`` with no axis-role
        clause is one variate over ``K`` unless its arguments fix an
        event of another size: ``Dirichlet(concentration=1.0)``
        annotated ``: K`` is one point of the ``K``-simplex, while
        ``Dirichlet(concentration=[1.0, 2.0, 3.0])`` annotated ``: Item``
        is one three-simplex point per item. An argument fixes the event
        when it is a list, whose length is the event's size, or a name
        bound to a vector.

        Parameters
        ----------
        step : PlateDrawStep
            The annotated draw.
        index : SetObject
            The annotation's object.
        bound_vars : Mapping[str, AnySpace | None]
            The spaces of the names bound so far.

        Returns
        -------
        bool
            Whether the annotation is the draw's event axis.
        """
        record = self._distribution_families.get(step.morphism)
        if (
            record is None
            or record.event_rank != 1
            or get_inline_param_names(step.morphism, self._family_catalog) is None
            or getattr(step, "axes", None) is not None
            or not isinstance(step.index, TypeName)
        ):
            return False
        sizes: set[int] = set()
        for argument in step.args or ():
            value = argument.value if isinstance(argument, DrawArgNamed) else argument
            if isinstance(value, DrawArgList) and value.items:
                sizes.add(len(value.items))
            elif isinstance(value, DrawArgName):
                space = bound_vars.get(value.text)
                if isinstance(space, Euclidean) and space.plate_rows is None:
                    if space.dim > 1:
                        sizes.add(space.dim)
                elif isinstance(space, ContinuousSpace) and not isinstance(
                    space, Euclidean
                ):
                    dim = getattr(space, "dim", None)
                    if isinstance(dim, int) and dim > 1:
                        sizes.add(dim)
        return not sizes or sizes == {int(index.size)}

    def _holds_batch_as_coordinates(self, draw: DrawStep) -> bool:
        """Whether a draw's family holds an argument batch as its coordinates.

        A real-valued scalar family's value is a vector of coordinates,
        so it draws one variate per entry of a batched argument by
        widening its codomain; any other family draws one variate per
        batch element as a plate.

        Parameters
        ----------
        draw : DrawStep
            The draw.

        Returns
        -------
        bool
            Whether the family is real-valued with event rank zero.
        """
        record = self._distribution_families.get(draw.morphism)
        return record is not None and record.event_rank == 0 and not record.discrete

    def _batched_arguments(self, draw: DrawStep, batch: tuple[int, ...]) -> set[str]:
        """The bindings a draw's arguments read whose leading axes are its batch.

        Parameters
        ----------
        draw : DrawStep
            The draw, from an inline family.
        batch : tuple[int, ...]
            The extents of the draw's checked batch axes.

        Returns
        -------
        set[str]
            The names of the bindings filling a parameter whose checked
            extents are the batch followed by the parameter's own rank.
        """
        record = self._distribution_families.get(draw.morphism)
        names = get_inline_param_names(draw.morphism, self._family_catalog)
        if record is None or names is None or draw.args is None:
            return set()
        extents = self._value_extents_stack[-1] if self._value_extents_stack else {}
        found: set[str] = set()
        for parameter, value in bind_family_arguments(draw.morphism, draw.args, names):
            if not isinstance(value, DrawArgName) or parameter not in (
                record.parameter_names
            ):
                continue
            checked = tuple(extents.get(value.text, ()))
            rank = record.parameter(parameter).rank
            if len(checked) == len(batch) + rank and checked[: len(batch)] == batch:
                found.add(value.text)
        return found

    def _independent_over_axes(
        self, family: str, axes: AxisSpec | None, line: int, col: int
    ) -> tuple[tuple[int, ...], AxisSpec | None] | None:
        """Split an ``[over=...]`` clause into independent axes and event axes.

        A family of event rank ``r`` drawn ``[over=[X1, ..., Xn]]`` with
        ``n > r`` draws an independent array over the leading
        ``n - r`` axes of one variate on the trailing ``r``: a
        ``Normal`` over ``[B, C]`` is a ``(|B|, |C|)`` array of
        independent normals, a ``Dirichlet`` over ``[B, K]`` one
        ``K``-simplex point per element of ``B``. The value holds every
        listed axis in order, after the plate of an index annotation.

        Parameters
        ----------
        family : str
            The family the step draws from.
        axes : AxisSpec | None
            The step's axis-role clause.
        line : int
            The step's source line, for diagnostics.
        col : int
            The step's source column, for diagnostics.

        Returns
        -------
        tuple[tuple[int, ...], AxisSpec | None] | None
            The extents of the independent axes and the clause naming
            the event axes alone (``None`` for a scalar family), or
            ``None`` when the clause names no independent axis beyond
            the single axis of a scalar family, which the family's own
            codomain carries.

        Raises
        ------
        CompileError
            If a matrix-valued family names independent axes, or an
            axis names no finite object.
        """
        record = self._distribution_families.get(family)
        if (
            axes is None
            or record is None
            or get_inline_param_names(family, self._family_catalog) is None
        ):
            return None
        rank = record.event_rank
        over = tuple(axes.over)
        independent = over[: max(0, len(over) - rank)]
        if not independent or (rank == 0 and len(over) == 1):
            return None
        if rank > 1 or self._matrix_family_spec(family) is not None:
            raise CompileError(
                f"matrix-valued family {family!r} draws one variate over its "
                f"event axes and takes no further independent axes, but "
                f"`over` lists {len(over)}: {', '.join(over)}",
                line,
                col,
            )
        sizes: list[int] = []
        for name in independent:
            obj = self._objects.get(name)
            if not isinstance(obj, SetObject):
                raise CompileError(
                    f"`over` axis {name!r} of a {family} draw must name a "
                    f"finite object to index an independent array",
                    line,
                    col,
                )
            sizes.append(int(obj.size))
        event = over[len(independent) :]
        return tuple(sizes), (axes.with_(over=event, iid_over=()) if event else None)

    def _stated_by_coordinates(
        self, step: PlateDrawStep | DrawStep | VectorisedObserveStep
    ) -> PlateDrawStep | DrawStep | VectorisedObserveStep:
        """State a site annotated with a space of coordinates as one draw.

        The annotation in ``x : Real 3 <- Normal(...)`` states the coordinates
        of the value. It names no elements to draw a value for, so the draw is
        the one with no annotation, whose checked site holds the coordinates.
        An observation with a weight for each coordinate scores each apart, so
        its coordinates are its rows.

        Parameters
        ----------
        step : PlateDrawStep | DrawStep | VectorisedObserveStep
            A draw or observation.

        Returns
        -------
        PlateDrawStep | DrawStep | VectorisedObserveStep
            The draw with no annotation, the observation whose rows are the
            coordinates, or the step as it is when its annotation names a
            finite object, or it reads its rows through an index map.
        """
        if isinstance(step, DrawStep):
            return step
        observed = isinstance(step, VectorisedObserveStep)
        annotation = step.index_set if observed else step.index
        space = self._resolve_any_space(annotation)
        if (observed and step.index_map_var) or isinstance(space, SetObject):
            return step
        if observed and self._weighs_entries(step, (space.dim,), rows=0):
            return step.with_(
                index_set=DiscreteConstructor(
                    constructor="FinSet",
                    args=(str(space.dim),),
                    line=step.line,
                    col=step.col,
                )
            )
        return DrawStep(
            vars=(step.response_var if observed else step.name,),
            morphism=step.morphism,
            args=step.args,
            is_observed=observed,
            axes=step.axes,
            weights=step.weights if observed else None,
            event=step.event if observed else None,
            line=step.line,
            col=step.col,
        )

    def _law_draw_step(
        self,
        step: PlateDrawStep | DrawStep | VectorisedObserveStep,
        plates: Mapping[str, PlateShape],
    ) -> PlateDrawStep | DrawStep | VectorisedObserveStep:
        """State a draw from a law with a clause as its checked site reads.

        An annotation that restates the clause is no plate of the site, so
        the draw is the one with no annotation. The checked program names an
        axis of the draw after the clause when the clause gives it, and an
        axis the law has keeps the law's name. The family built from the law
        draws such an axis itself, so the clause is dropped.

        Parameters
        ----------
        step : PlateDrawStep | DrawStep | VectorisedObserveStep
            A draw or observation.
        plates : Mapping[str, PlateShape]
            The plate of each site of the checked program.

        Returns
        -------
        PlateDrawStep | DrawStep | VectorisedObserveStep
            The step as it is, when it draws from no law or has no clause.
        """
        site = (
            step.name
            if isinstance(step, PlateDrawStep)
            else step.response_var
            if isinstance(step, VectorisedObserveStep)
            else ", ".join(step.vars)
        )
        plate = plates.get(site)
        if (
            plate is None
            or step.axes is None
            or not step.axes.over
            or not self._reads_a_law(step)
        ):
            return step
        over = step.axes.over
        axes = (*plate.batch, *plate.event)
        if tuple(axis.name for axis in axes[-len(over) :]) != over:
            iid = step.axes.iid_over
            step = step.with_(axes=step.axes.with_(over=()) if iid else None)
        if isinstance(step, DrawStep):
            return step
        annotation = _axis_name(
            step.index if isinstance(step, PlateDrawStep) else step.index_set
        )
        if len(axes) > len(over) or annotation != over[-1]:
            return step
        observed = isinstance(step, VectorisedObserveStep)
        return DrawStep(
            vars=(site,),
            morphism=step.morphism,
            args=step.args,
            is_observed=observed,
            axes=step.axes,
            weights=step.weights if observed else None,
            event=step.event if observed else None,
            line=step.line,
            col=step.col,
        )

    @staticmethod
    def _reads_a_law(draw: PlateDrawStep | DrawStep | VectorisedObserveStep) -> bool:
        """Whether a draw's family is built from another law.

        Such a family holds the law's own batch and is built whole, so its
        entries are not laid out as rows of numeric parameters.

        Parameters
        ----------
        draw : PlateDrawStep | DrawStep | VectorisedObserveStep
            The draw.

        Returns
        -------
        bool
            Whether an argument, or an entry of a list argument, is a law.
        """
        for argument in draw.args or ():
            value = argument.value if isinstance(argument, DrawArgNamed) else argument
            items = value.items if isinstance(value, DrawArgList) else (value,)
            if any(isinstance(item, DrawArgDist) for item in items):
                return True
        return False

    def _observes_independent_axes(
        self, draw: DrawStep, plates: Mapping[str, PlateShape] | None
    ) -> bool:
        """Whether an unannotated observation is an array of independent entries.

        A scalar family holds one axis of entries as its own coordinates.
        Entries over more axes, or of a family whose value has axes of its
        own, are one observation each. The checked site holds the axes, the
        ones an ``iid_over`` clause repeats included.

        Parameters
        ----------
        draw : DrawStep
            The observation, of one variable from an inline family.
        plates : Mapping[str, PlateShape] | None
            The plate of each site of the checked program, or ``None`` for a
            program the checked module holds no entry for.

        Returns
        -------
        bool
            Whether its entries are independent observations.

        Raises
        ------
        CompileError
            If the clause names no finite object, or the checked program has
            no site for the observation or leaves an axis's extent open.
        """
        axes = draw.axes
        if (
            self._independent_over_axes(draw.morphism, axes, draw.line, draw.col)
            is not None
        ):
            return True
        if plates is None or self._reads_a_law(draw):
            return False
        plate = self._checked_site_plate(plates, draw.vars[0], draw.line, draw.col)
        batch = self._plate_extents(plate.batch, draw.vars[0], draw.line, draw.col)
        record = self._distribution_families.get(draw.morphism)
        # A computed vector can have no native space until we read the
        # checked argument's extents. Treat its entries as coordinates,
        # just as for an unobserved draw from the same law.
        return len(batch) > 1 or (
            bool(batch)
            and record is not None
            and (
                record.event_rank > 0
                or (
                    axes is None
                    and self._holds_batch_as_coordinates(draw)
                    and bool(self._batched_arguments(draw, batch))
                )
            )
        )

    def _weighs_entries(
        self,
        step: VectorisedObserveStep,
        array_shape: tuple[int, ...],
        rows: int = 1,
    ) -> bool:
        """Whether an observation has a weight for each entry of its rows.

        Parameters
        ----------
        step : VectorisedObserveStep
            The observation.
        array_shape : tuple[int, ...]
            The extents of each row's independent entries.
        rows : int
            How many axes of the weights run over its rows.

        Returns
        -------
        bool
            Whether its weights name a value with those axes after the rows.
        """
        if not array_shape or not isinstance(step.weights, str):
            return False
        extents = self._value_extents_stack[-1].get(step.weights, ())
        return extents[rows:] == array_shape

    def _stated_by_rows(
        self,
        step: PlateDrawStep | VectorisedObserveStep | DrawStep,
        plates: Mapping[str, PlateShape],
    ) -> PlateDrawStep | VectorisedObserveStep | DrawStep:
        """State a step whose clause names all its site's axes by its rows.

        An observation's rows are the entries of its first axis, so
        ``v <- ... [over=[B, C]]`` is ``v : B <- ... [over=C]``, and so is
        ``v : C <- ... [over=[B, C]]``, whose annotation repeats an axis of the
        clause. One whose axes are all the family's event has no rows, and is
        the observation with no annotation. An annotation that is one more axis,
        as ``A`` is before that clause, already names the rows. A draw of a
        discrete scalar family has rows in the same way, since its value has no
        coordinates. A clause that names a real space, which has
        coordinates and no rows, is left as written.

        Parameters
        ----------
        step : PlateDrawStep | VectorisedObserveStep | DrawStep
            A draw or observation.
        plates : Mapping[str, PlateShape]
            The plate of each site of the checked program.

        Returns
        -------
        PlateDrawStep | VectorisedObserveStep | DrawStep
            The step annotated with its first axis or with none, or the step as
            it is.
        """
        site = (
            step.response_var
            if isinstance(step, VectorisedObserveStep)
            else step.name
            if isinstance(step, PlateDrawStep)
            else ", ".join(step.vars)
        )
        annotation = (
            step.index_set
            if isinstance(step, VectorisedObserveStep)
            else step.index
            if isinstance(step, PlateDrawStep)
            else None
        )
        observed = isinstance(step, VectorisedObserveStep) or (
            isinstance(step, DrawStep) and step.is_observed
        )
        record = self._distribution_families.get(step.morphism)
        if (
            site not in plates
            or record is None
            or step.axes is None
            or not step.axes.over
            or self._reads_a_law(step)
        ):
            return step
        clause = (*step.axes.iid_over, *step.axes.over)
        if (
            not all(isinstance(self._objects.get(axis), SetObject) for axis in clause)
            or (annotation is not None and _axis_name(annotation) not in clause)
            or (isinstance(step, VectorisedObserveStep) and step.index_map_var)
            or not (observed or (record.discrete and record.event_rank == 0))
        ):
            return step
        first = TypeName(name=clause[0], line=step.line, col=step.col)
        rest = step.axes.with_(over=clause[1:], iid_over=()) if clause[1:] else None
        if isinstance(step, PlateDrawStep) or not observed:
            return PlateDrawStep(
                name=site,
                index=first,
                codomain=TypeName(name="1", line=step.line, col=step.col),
                morphism=step.morphism,
                args=step.args,
                axes=rest,
                line=step.line,
                col=step.col,
            )
        if len(clause) == record.event_rank:
            return DrawStep(
                vars=(site,),
                morphism=step.morphism,
                args=step.args,
                is_observed=True,
                axes=step.axes,
                weights=step.weights,
                event=step.event,
                line=step.line,
                col=step.col,
            )
        return VectorisedObserveStep(
            index_var=step.index_var
            if isinstance(step, VectorisedObserveStep)
            else site,
            index_set=first,
            morphism=step.morphism,
            args=step.args,
            response_var=site,
            axes=rest,
            weights=step.weights,
            event=step.event,
            line=step.line,
            col=step.col,
        )

    def _is_scalar_with_clause(
        self, step: PlateDrawStep | VectorisedObserveStep
    ) -> bool:
        """Whether a step draws numbers over the finite axes of a clause.

        Every axis of such a site is an axis of independent entries, one the
        checked site holds as its event included. An axis that names a real
        space, as ``Latent : Real 2``, is the value's own coordinates.

        Parameters
        ----------
        step : PlateDrawStep | VectorisedObserveStep
            A draw or observation with an annotation.

        Returns
        -------
        bool
            Whether the family is an inline one of event rank zero and the
            step has an ``over`` clause whose axes are finite objects.
        """
        record = self._distribution_families.get(step.morphism)
        return (
            record is not None
            and record.event_rank == 0
            and step.axes is not None
            and bool(step.axes.over)
            and all(
                isinstance(self._objects.get(axis), SetObject)
                for axis in step.axes.over
            )
            and not self._reads_a_law(step)
        )

    def _observation_batch(
        self,
        step: VectorisedObserveStep | DrawStep,
        plates: Mapping[str, PlateShape],
    ) -> tuple[tuple[int, ...], DrawStep]:
        """The independent axes of an observation, and one entry's draw.

        Parameters
        ----------
        step : VectorisedObserveStep | DrawStep
            The observation.
        plates : Mapping[str, PlateShape]
            The plate of each site of the checked program, empty for a
            program its module refuses.

        Returns
        -------
        tuple[tuple[int, ...], DrawStep]
            The extents of its rows and of the array each row holds, empty
            for one observation, and the draw of one entry.

        Raises
        ------
        CompileError
            If an axis is no finite object of a known extent.
        """
        if isinstance(step, DrawStep):
            record = self._distribution_families.get(step.morphism)
            plate = plates.get(step.vars[0])
            if record is None or plate is None or self._reads_a_law(step):
                return (), step
            # Every axis of an array of numbers is an axis of entries.
            axes = (*plate.batch, *(() if record.event_rank else plate.event))
            if not axes:
                return (), step
            return self._plate_extents(
                axes, step.vars[0], step.line, step.col
            ), step.with_(axes=None)
        rows = self._resolve_plate_index(
            step.index_set,
            f"indexed observe {step.response_var!r}",
            step.line,
            step.col,
        ).size
        array = self._independent_over_axes(
            step.morphism, step.axes, step.line, step.col
        ) or self._scalar_over_axis(step.morphism, step.axes)
        plate = plates.get(step.response_var)
        held = (
            None
            if plate is None
            else _literal_extents(
                (*plate.batch, *plate.event)
                if self._is_scalar_with_clause(step)
                else plate.batch
            )
        )
        shape = held[1:] if held else ()
        return (int(rows), *shape), DrawStep(
            vars=(step.index_var,),
            morphism=step.morphism,
            args=step.args,
            is_observed=True,
            axes=step.axes if array is None else array[1],
            line=step.line,
            col=step.col,
        )

    def _scalar_over_axis(
        self, family: str, axes: AxisSpec | None
    ) -> tuple[tuple[int, ...], AxisSpec | None] | None:
        """The one axis a plated scalar draw repeats each row over.

        ``v : A <- sample Normal(...) [over=B]`` holds one row of
        independent draws over ``B`` for each element of ``A``, an array of
        two independent axes like any longer ``over`` clause.

        Parameters
        ----------
        family : str
            The family the step draws from.
        axes : AxisSpec | None
            The step's axis-role clause.

        Returns
        -------
        tuple[tuple[int, ...], AxisSpec | None] | None
            As `_independent_over_axes` gives them, or ``None`` when the
            family is not scalar or the clause names no single finite axis.
        """
        record = self._distribution_families.get(family)
        if (
            axes is None
            or len(axes.over) != 1
            or record is None
            or record.event_rank != 0
            or get_inline_param_names(family, self._family_catalog) is None
        ):
            return None
        axis = self._objects.get(axes.over[0])
        if not isinstance(axis, SetObject):
            return None
        return (int(axis.size),), None

    def _coordinate_widths(self, site: str, entries: int) -> tuple[int, ...]:
        """The extents of the coordinates each entry of a draw keeps.

        Parameters
        ----------
        site : str
            The site the draw fills.
        entries : int
            How many of the draw's axes index its entries.

        Returns
        -------
        tuple[int, ...]
            The extents of the axes after those.
        """
        plate = self._site_plate_stack[-1].get(site)
        if plate is None:
            return ()
        return _literal_extents((*plate.batch, *plate.event)[entries:]) or ()

    def _entry_arguments(
        self,
        draw: DrawStep,
        batch: tuple[int, ...],
        bound_vars: dict[str, AnySpace | None],
        steps: list[Step],
        site: str,
        *,
        at_atom: bool = False,
    ) -> DrawStep | None:
        """State a draw's tensor arguments one row per independent entry.

        A draw over several independent axes reads each argument at the
        entry's position on the axes the argument has, which are the ones
        the checked program pairs them with. An argument with such axes is
        laid out over all the
        draw's entries, in row-major order, by a step before the draw, so
        that the family is built for one entry and conditioned on one row of
        parameters per entry, as a draw over one plate is. The coordinates of
        a real space the clause names are part of each entry.

        Parameters
        ----------
        draw : DrawStep
            The draw, from an inline family.
        batch : tuple[int, ...]
            The extents of the draw's independent axes, outermost first.
        bound_vars : dict[str, AnySpace | None]
            The variables bound so far, extended with the laid-out arguments.
        steps : list[Step]
            The compiled steps, extended with the ones that lay them out.
        site : str
            The site the draw fills.
        at_atom : bool
            Whether the steps run at each atom of a latent the rows have.

        Returns
        -------
        DrawStep | None
            The draw reading the laid-out arguments, or ``None`` when it has
            one independent axis or no argument with an axis of its own.
        """
        names = get_inline_param_names(draw.morphism, self._family_catalog)
        record = self._distribution_families.get(draw.morphism)
        if (
            len(batch) < 2
            or names is None
            or record is None
            or draw.args is None
            or not self._value_extents_stack
        ):
            return None
        self._note_argument_extents(draw, site)
        extents = self._value_extents_stack[-1]
        # A scalar family over a real space holds it as coordinates, an axis
        # of the draw after the entries' own that each entry keeps.
        spaces = (
            tuple(
                axis
                for axis in draw.axes.over
                if not isinstance(self._objects.get(axis), SetObject)
            )
            if record.event_rank == 0 and draw.axes is not None
            else ()
        )
        kept = self._coordinate_widths(site, len(batch)) if spaces else ()
        axes = (*batch, *kept)
        ranks = {parameter.name: parameter.rank for parameter in record.parameters}
        # The checked construction holds the arguments in the order of the
        # family's surface names, under its own.
        checked = (
            dict(zip(names, record.parameter_names, strict=True))
            if len(names) == len(record.parameter_names)
            else {}
        )
        alignments = self._alignment_stack[-1].get(site, {})
        rows = math.prod(batch)
        laid: list[DrawArg] = []
        changed = False
        for position, argument in enumerate(draw.args):
            named = isinstance(argument, DrawArgNamed)
            written = argument.value if isinstance(argument, DrawArgNamed) else argument
            parameter = (
                argument.parameter
                if isinstance(argument, DrawArgNamed)
                else names[position]
                if position < len(names)
                else None
            )
            read = _argument_layout(written, extents)
            rank = (
                None
                if parameter is None
                else ranks.get(checked.get(parameter, parameter))
            )
            if read is None or parameter is None or rank is None:
                known = alignments.get((checked.get(parameter or "", parameter or ""),))
                if known is not None and known.layout is not None:
                    raise CompileError(
                        f"parameter {parameter!r} of {site!r} varies along some of the "
                        "draw's axes, and its extents here are open",
                        draw.line,
                        draw.col,
                    )
                laid.append(argument)
                continue
            source, shape = read
            leading = len(shape) - rank
            # An argument the checked program does not lay out has every axis of
            # the draw in order, or none.
            paired = alignments.get((checked.get(parameter, parameter),))
            layout = (
                paired.layout
                if paired is not None and paired.layout is not None
                else (None,) * len(axes)
                if leading == 0
                else tuple(range(leading))
                if leading == len(axes)
                else None
            )
            if layout is None:
                raise CompileError(
                    f"parameter {parameter!r} of {site!r} has {leading} of the draw's "
                    f"{len(axes)} axes, and the checked program does not say which",
                    draw.line,
                    draw.col,
                )
            held = {
                place: axis for place, axis in enumerate(layout) if axis is not None
            }
            if not any(place < len(batch) for place in held):
                # Every entry reads the whole argument.
                laid.append(argument)
                continue
            if len(held) != leading:
                raise CompileError(
                    f"parameter {parameter!r} of {site!r} has {leading} axes here, "
                    f"and the checked program pairs {len(held)}",
                    draw.line,
                    draw.col,
                )
            event = (*kept, *shape[leading:])
            laid_shape = (
                *(1 if axis is None else shape[axis] for axis in layout),
                *shape[leading:],
            )
            name = f"{draw.vars[0]}$entries${parameter}"
            reads = (
                (source,) if isinstance(source, str) else (source.name, *source.indices)
            )
            steps.append(
                Let(
                    name=name,
                    value=_compiled_step(
                        _entry_layout(
                            source,
                            laid_shape,
                            shape,
                            tuple(held.values()),
                            (*batch, *event),
                            rows,
                            event,
                            at_atom and 0 in held,
                        ),
                        reads,
                    ),
                )
            )
            extents[name] = (rows, *event)
            bound_vars[name] = Euclidean(
                name=f"_{name}", dim=rows * math.prod(event), plate_rows=rows
            )
            value = DrawArgName(text=name, line=draw.line, col=draw.col)
            laid.append(argument.with_(value=value) if named else value)
            changed = True
        return draw.with_(args=tuple(laid)) if changed else None

    def _note_argument_extents(self, draw: DrawStep, site: str) -> None:
        """Record the extents of each binding a draw's checked law gives them.

        A binding the program's inlined steps introduce, such as an argument
        computed at a call, has no checked local of its own name. It is the
        value of the checked law's argument, whose extents it has.

        Parameters
        ----------
        draw : DrawStep
            The draw, from an inline family.
        site : str
            The site it fills.
        """
        if not self._alignment_stack or not self._value_extents_stack:
            return
        held = self._alignment_stack[-1].get(site, {})
        extents = self._value_extents_stack[-1]

        def note(argument: DrawArg, path: tuple[str | int, ...]) -> None:
            """Record the binding an argument at a path reads."""
            if isinstance(argument, DrawArgList):
                for position, item in enumerate(argument.items):
                    note(item, (*path, position))
            elif isinstance(argument, DrawArgDist):
                within(argument.family, argument.args, path)
            elif isinstance(argument, DrawArgName) and argument.text not in extents:
                shape = held[path].shape if path in held else None
                if shape is not None:
                    extents[argument.text] = shape

        def within(
            family: str,
            arguments: tuple[DrawArg, ...],
            path: tuple[str | int, ...] | None,
        ) -> None:
            """Record the bindings a law's arguments read."""
            for argument, inner, _ in self._law_parameters(family, arguments, path):
                note(
                    argument.value if isinstance(argument, DrawArgNamed) else argument,
                    inner,
                )

        within(draw.morphism, tuple(draw.args or ()), None)

    def _law_parameters(
        self,
        family: str,
        arguments: tuple[DrawArg, ...],
        path: tuple[str | int, ...] | None,
    ) -> Iterator[tuple[DrawArg, tuple[str | int, ...], int]]:
        """Each argument of a law, its path from the measure, and its rank.

        Parameters
        ----------
        family : str
            The law's family.
        arguments : tuple[DrawArg, ...]
            Its arguments, as written.
        path : tuple[str | int, ...] or None
            The path to the law, or ``None`` for the draw's own, whose
            ``Normalize``, when written, is not on a path.

        Yields
        ------
        tuple[DrawArg, tuple[str | int, ...], int]
            The argument, its path, and the rank of its parameter. Nothing for
            a family whose surface and checked parameters differ in number.
        """
        names = get_inline_param_names(family, self._family_catalog)
        record = self._distribution_families.get(family)
        if names is None or record is None or len(record.parameters) != len(names):
            return
        for position, argument in enumerate(arguments):
            place = (
                names.index(argument.parameter)
                if isinstance(argument, DrawArgNamed) and argument.parameter in names
                else position
            )
            if place >= len(names):
                continue
            # The checked law holds the arguments under the record's names, in
            # the order of the surface ones.
            parameter = record.parameters[place]
            if path is None:
                inner = () if family == "Normalize" else (parameter.name,)
            else:
                inner = (*path, parameter.name)
            yield argument, inner, parameter.rank

    def _nested_arguments(
        self,
        draw: DrawStep,
        site: str,
        bound_vars: dict[str, AnySpace | None],
        steps: list[Step] | None,
    ) -> DrawStep:
        """Lay the arguments of a draw's nested laws out over their laws' axes.

        An argument the checked program pairs with some axes of its law is
        read, as one with every axis is, from a value over the enclosing plate
        and all the law's axes, which a step before the draw holds.

        Parameters
        ----------
        draw : DrawStep
            The draw, from an inline family.
        site : str
            The site it fills.
        bound_vars : dict[str, AnySpace | None]
            The variables bound so far, extended with the laid-out arguments.
        steps : list[Step] or None
            The compiled steps, extended with the ones that lay them out.

        Returns
        -------
        DrawStep
            The draw reading the laid-out arguments.

        Raises
        ------
        CompileError
            If a paired argument's axes are not those the checked program
            gives it, one of its law's extents is open, or no step can precede
            the draw.
        """
        self._note_argument_extents(draw, site)
        layouts = {
            path: layout
            for path, layout in (
                self._alignment_stack[-1].get(site, {}).items()
                if self._alignment_stack
                else ()
            )
            if layout.layout is not None
            # A written normalization is not on a path, so its measure's
            # parameters are at the paths of a draw's own.
            and (len(path) > 1 or draw.morphism == "Normalize")
        }
        if not layouts or not self._value_extents_stack or draw.args is None:
            return draw
        extents = self._value_extents_stack[-1]

        def refuse(message: str) -> CompileError:
            """A located refusal of the draw."""
            return CompileError(message, draw.line, draw.col)

        def laid(argument: DrawArg, path: tuple[str | int, ...], rank: int) -> DrawArg:
            """An argument at a path, reading the laid-out values."""
            if isinstance(argument, DrawArgNamed):
                return argument.with_(value=laid(argument.value, path, rank))
            if isinstance(argument, DrawArgDist):
                return argument.with_(args=within(argument.family, argument.args, path))
            if isinstance(argument, DrawArgList) and path not in layouts:
                return argument.with_(
                    items=tuple(
                        laid(item, (*path, position), rank)
                        for position, item in enumerate(argument.items)
                    )
                )
            if path not in layouts:
                return argument
            where = ".".join(str(key) for key in path)
            layout = layouts[path]
            assert layout.layout is not None
            read = _argument_layout(argument, extents)
            sizes = tuple(
                size.value for size in layout.sizes if isinstance(size, IndexLiteral)
            )
            order = tuple(axis for axis in layout.layout if axis is not None)
            if len(sizes) != len(layout.sizes):
                raise refuse(f"the law {where!r} of {site!r} is in has an open extent")
            if read is None or len(read[1]) != len(order) + rank:
                raise refuse(
                    f"parameter {where!r} of {site!r} has other axes here than the "
                    f"{len(order)} the checked program pairs"
                )
            if steps is None:
                raise refuse(
                    f"parameter {where!r} of {site!r} varies along some of its law's "
                    "axes, and no step can precede the draw to lay it out"
                )
            source, shape = read
            own = shape[len(order) :]
            # The draw has one row for each element of its plate.
            rows = math.prod(sizes[: layout.outer]) if layout.outer else sizes[0]
            entry = (*sizes[max(layout.outer, 1) :], *own)
            name = f"{site}$law${where}"
            steps.append(
                Let(
                    name=name,
                    value=_compiled_step(
                        _entry_layout(
                            source,
                            (
                                *(
                                    1 if axis is None else shape[axis]
                                    for axis in layout.layout
                                ),
                                *own,
                            ),
                            shape,
                            order,
                            (*sizes, *own),
                            rows,
                            entry,
                        ),
                        (source,)
                        if isinstance(source, str)
                        else (source.name, *source.indices),
                    ),
                )
            )
            extents[name] = (rows, *entry)
            bound_vars[name] = Euclidean(
                name=f"_{name}",
                dim=rows * math.prod(entry),
                plate_rows=rows if layout.outer else None,
            )
            return DrawArgName(text=name, line=draw.line, col=draw.col)

        def within(
            family: str,
            arguments: tuple[DrawArg, ...],
            path: tuple[str | int, ...] | None,
        ) -> tuple[DrawArg, ...]:
            """A law's arguments, reading the laid-out values."""
            replaced = {
                id(argument): laid(argument, inner, rank)
                for argument, inner, rank in self._law_parameters(
                    family, arguments, path
                )
            }
            return tuple(replaced.get(id(argument), argument) for argument in arguments)

        return draw.with_(args=within(draw.morphism, tuple(draw.args), None))

    def _axes_codomain(self, axes):
        """Translate an `AxisSpec`'s ``over`` clause into a
        codomain object that ``_infer_inline_codomain`` can consume.

        ``over=X`` -> the declared object ``X`` (so inline distributions
        whose event size depends on the program codomain pick up the
        named axis instead of the program's own codomain).
        ``over=[X, Y]`` -> a `ProductSet` / `ProductSpace`
        of the named axes.
        """
        if axes is None or not axes.over:
            return None
        comps = []
        for name in axes.over:
            if name in self._objects:
                comps.append(self._objects[name])
            elif name in self._spaces:
                comps.append(self._spaces[name])
            else:
                return None
        if len(comps) == 1:
            return comps[0]
        if any(isinstance(c, ContinuousSpace) for c in comps):
            return ProductSpace(components=tuple(comps))
        return ProductSet(components=tuple(comps))

    @staticmethod
    def _as_float(arg: object) -> float | None:
        """Extract a numeric literal from a draw-step argument. Handles
        both legacy bare `int` / `float` values and the tagged
        [`DrawArgScalar`][quivers.dsl.ast_nodes.DrawArgScalar]
        variant. Returns ``None`` for identifier references
        (`DrawArgName`, bare `str`) and nested distribution calls.
        """
        if isinstance(arg, (int, float)) and not isinstance(arg, bool):
            return float(arg)
        if isinstance(arg, DrawArgNamed):
            return _ProgramsMixin._as_float(arg.value)
        if isinstance(arg, DrawArgScalar):
            return float(arg.value)
        return None

    def _check_identity_plate(
        self,
        step: VectorisedObserveStep,
        grouping: tuple[str, ...] | None,
        grouping_text: str,
    ) -> None:
        """Check that an observe with no index map is plated over the grouping object.

        The rule is [reads_by_identity][quivers.dsl._grouping_plates.reads_by_identity],
        which the checked program's lowering applies as well.

        Parameters
        ----------
        step : VectorisedObserveStep
            The observation, which names no index map.
        grouping : tuple[str, ...] or None
            The grouping object's nominal factors; ``None`` when it names
            no object, so that no plate is it.
        grouping_text : str
            The grouping object as written.

        Raises
        ------
        CompileError
            If the observation's plate is not the grouping object.
        """
        self._resolve_plate_index(
            step.index_set,
            f"grouped observe {step.response_var!r}",
            step.line,
            step.col,
        )
        if grouping is not None and reads_by_identity(
            step.index_set, grouping, self._nominal_factors_of
        ):
            return
        raise CompileError(
            identity_refusal(
                step.response_var, object_text(step.index_set), grouping_text
            ),
            step.line,
            step.col,
        )

    def _nominal_factors_of(self, name: str) -> tuple[str, ...]:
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
        declared = self._objects.get(name)
        if not isinstance(declared, ProductSet):
            return (name,)
        factors: list[str] = []
        for component in declared.components:
            if (
                not isinstance(component, FinSet)
                or self._objects.get(component.name) != component
            ):
                return (name,)
            factors.append(component.name)
        return tuple(factors)

    def _resolve_plate_index(
        self,
        texpr: ObjectExpr,
        surface: str,
        line: int,
        col: int,
    ) -> SetObject:
        """Resolve an index annotation that has to name a plate extent.

        A plate ranges over the elements of a finite set, so the
        annotation in ``v : A <- F(...)`` (and in the indexed-observe
        and grouped-observe forms) must denote a `SetObject`.
        A continuous space has no elements to enumerate, so it is
        rejected here with the offending annotation named, rather than
        reaching the plate constructor and failing on a missing
        ``size`` field.
        """
        space = self._resolve_any_space(texpr)
        if isinstance(space, SetObject):
            return space
        raise CompileError(
            f"{surface}: the plate index {self._object_expr_text(texpr)!r} "
            f"resolves to the continuous space {space}, but a plate index "
            f"must be discrete; annotate the draw with a finite-set object "
            f"(``object N : FinSet k``) and give the per-row value space "
            f"through the family or an ``[over=...]`` axis",
            line,
            col,
        )

    @staticmethod
    def _object_expr_text(texpr: ObjectExpr) -> str:
        """Render an object expression back to its surface spelling for
        diagnostics. Named types print as their name, products as
        ``A * B``; anything else falls back to its node repr.
        """
        if isinstance(texpr, TypeName):
            return texpr.name
        if isinstance(texpr, ObjectProduct):
            return " * ".join(
                _ProgramsMixin._object_expr_text(c) for c in texpr.components
            )
        return str(texpr)

    @staticmethod
    def _matrix_family_spec(family: str) -> FamilySpec | None:
        """The `FamilySpec` of ``family`` when it draws a
        matrix-valued variate, else None.

        A matrix-valued family (LKJCholesky, Wishart) reads its matrix
        dimension ``K`` at construction time and produces a ``(K, K)``
        variate per draw, so its codomain cannot be inferred from the
        argument list the way a scalar family's can.
        """
        spec = FAMILY_REGISTRY.get(family)
        if spec is None or spec.output_kind != "matrix":
            return None
        return spec

    @staticmethod
    def _matrix_codomain(
        spec: FamilySpec,
        dim: int,
        var_name: str,
        line: int,
        col: int,
    ) -> CholeskyFactor | Covariance | HermitianCovariance | LowerTriangular:
        """The codomain manifold a matrix-valued family draws on.

        The family's ``support`` constraint, not its name, fixes the
        manifold: a correlation Cholesky factor lands on
        `CholeskyFactor`, a positive-definite
        variate on `Covariance`, a Hermitian positive-definite one on
        `HermitianCovariance`, a general
        lower-triangular one on `LowerTriangular`.
        A matrix family advertising some other support has no space to
        map onto, so it raises rather than defaulting to a Euclidean
        codomain whose ``dim`` would silently misconfigure the
        distribution.
        """
        support = spec.support
        if support is _constraints.corr_cholesky:
            return CholeskyFactor(name=f"_{var_name}", dim=dim)
        if support in (
            _constraints.positive_definite,
            _constraints.positive_semidefinite,
        ):
            return Covariance(name=f"_{var_name}", dim=dim)
        if support is _constraints.lower_cholesky:
            return LowerTriangular(name=f"_{var_name}", dim=dim)
        if support is hermitian_positive_definite:
            return HermitianCovariance(name=f"_{var_name}", dim=dim)
        raise CompileError(
            f"matrix-valued family {spec.name!r} advertises support "
            f"{support!r}, which no continuous space represents; the "
            f"compiler cannot give {var_name!r} a codomain",
            line,
            col,
        )

    @staticmethod
    def _axis_event_shape(space: object) -> tuple[int, ...] | None:
        """Read intrinsic named event axes without flattening their product.

        Parameters
        ----------
        space : object
            Explicit finite or continuous axis, possibly a product.

        Returns
        -------
        tuple[int, ...] or None
            Ordered axis extents, or None for an unresolved space.
        """
        if isinstance(space, (ProductSet, ProductSpace)):
            shapes = tuple(
                _ProgramsMixin._axis_event_shape(component)
                for component in space.components
            )
            if any(shape is None for shape in shapes):
                return None
            return tuple(
                extent for shape in shapes if shape is not None for extent in shape
            )
        if isinstance(space, SetObject):
            return (int(space.size),)
        if isinstance(space, ContinuousSpace):
            return (int(space.dim),)
        return None

    @staticmethod
    def _axis_event_size(space: object) -> int | None:
        """Cardinality of an explicit ``over=`` event axis, or None.

        A finite-set axis contributes its cardinality, a continuous
        axis its ``dim``, and a product axis the product of its
        components' sizes. Anything else yields None (no resolvable
        event width).

        The product test comes first because `ProductSet` is a
        `SetObject` variant and `ProductSpace` a
        `ContinuousSpace` variant: an axis
        ``[over=[A, B]]`` matches the single-factor branches too, and
        answering there would read a ``cardinality`` field a product
        set does not carry, or sum the component dims where the event
        width of a product axis is their product.
        """
        shape = _ProgramsMixin._axis_event_shape(space)
        return math.prod(shape) if shape is not None else None

    def _infer_inline_codomain(
        self,
        family: str,
        args: tuple,
        var_names: tuple[str, ...],
        program_codomain: object,
        event_axis: object | None = None,
        line: int = 0,
        col: int = 0,
    ):
        """Infer the codomain for an inline distribution.

        Parameters
        ----------
        family : str
            Distribution family name.
        args : tuple
            Arguments from the draw step.
        var_names : tuple[str, ...]
            Bound variable name(s).
        program_codomain : object
            The program's declared codomain.
        event_axis : object or None
            The object named by an explicit ``[over=...]`` clause,
            when present. A scalar-per-draw family paired with an
            event axis of cardinality ``K`` draws a ``K``-vector of
            independent variates per plate row, so its per-row codomain
            becomes ``K``-dimensional rather than scalar.
        line : int
            Source line of the draw step, for diagnostics.
        col : int
            Source column of the draw step, for diagnostics.

        Returns
        -------
        AnySpace
            The inferred codomain.
        """
        bound = bind_family_arguments(
            family, args, get_inline_param_names(family, self._family_catalog) or ()
        )
        argument_by_name = dict(bound)
        args = tuple(value for _, value in bound)
        event_size = (
            self._axis_event_size(event_axis) if event_axis is not None else None
        )
        checked_event = self._checked_event_extents(
            family, argument_by_name, var_names[0]
        )
        matrix_spec = self._matrix_family_spec(family)
        matrix_shape: tuple[int, ...] | None = None
        if matrix_spec is not None or family == "InverseWishart":
            matrix_shape = (
                self._axis_event_shape(event_axis)
                if event_axis is not None
                else checked_event
            )
            square_support = family == "InverseWishart" or (
                matrix_spec is not None
                and matrix_spec.support
                in (
                    _constraints.corr_cholesky,
                    _constraints.positive_definite,
                    _constraints.positive_semidefinite,
                    _constraints.lower_cholesky,
                    hermitian_positive_definite,
                )
            )
            if (
                square_support
                and matrix_shape is not None
                and (
                    len(matrix_shape) not in (1, 2)
                    or len(matrix_shape) == 2
                    and matrix_shape[0] != matrix_shape[1]
                )
            ):
                raise CompileError(
                    f"matrix-valued family {family!r} requires a square event, "
                    f"but {var_names[0]!r} names axes of shape {matrix_shape}",
                    line,
                    col,
                )
        if matrix_spec is not None:
            # A matrix-valued family takes its ``K x K`` shape from the
            # width in scope: the ``[over=...]`` axis when one is
            # written, else the extents the checked program gives the
            # draw.
            # None is optional, since the underlying distribution needs
            # ``K`` at construction and a scalar codomain would build it
            # at ``K = 1``.
            matrix_dim = matrix_shape[-1] if matrix_shape else None
            if matrix_dim is None or matrix_dim < 2:
                raise CompileError(
                    f"matrix-valued family {family!r} needs a matrix "
                    f"dimension of at least 2 to draw {var_names[0]!r}; "
                    f"annotate the draw with the dimension object "
                    f"(``{var_names[0]} : Dim <- {family}(...)``) or name "
                    f"it with ``[over=Dim]``",
                    line,
                    col,
                )
            return self._matrix_codomain(
                matrix_spec, matrix_dim, var_names[0], line, col
            )
        if family == "InverseWishart":
            # An inverse Wishart draws a K x K positive-definite matrix:
            # K is the ``[over=...]`` axis's size, else the extent the
            # checked program gives the draw.
            matrix_dim = matrix_shape[-1] if matrix_shape else None
            if matrix_dim is None or matrix_dim < 2:
                raise CompileError(
                    f"InverseWishart draw of {var_names[0]!r} needs a matrix "
                    f"dimension of at least 2: annotate the draw with the "
                    f"dimension object (``{var_names[0]} : Dim <- "
                    f"InverseWishart(...)``) or name it with ``[over=Dim]``",
                    line,
                    col,
                )
            return Covariance(name=f"_{var_names[0]}", dim=matrix_dim)
        if family == "MatrixNormal":
            # Preserve the declared rectangle independently of its entry count.
            shape = (
                self._axis_event_shape(event_axis)
                if event_axis is not None
                else checked_event
            )
            if shape is None or len(shape) != 2:
                raise CompileError(
                    f"MatrixNormal draw of {var_names[0]!r} fixes no matrix "
                    f"shape the compiled runtime can build it at: name its axes "
                    f"with ``[over=[Rows, Cols]]`` or give its 'loc' a fixed shape",
                    line,
                    col,
                )
            return Euclidean(
                name=f"_{var_names[0]}", dim=math.prod(shape), intrinsic_shape=shape
            )
        record = self._distribution_families.get(family)
        if (
            record is not None
            and checked_event
            and any(
                parameter.constraint == "bijection" for parameter in record.parameters
            )
        ):
            # A pushforward lives where its bijection maps: the image
            # shape the checked program gives the draw.
            return Euclidean(
                name=f"_{var_names[0]}",
                dim=math.prod(checked_event),
                intrinsic_shape=checked_event if len(checked_event) > 1 else None,
            )
        if self._family_catalog is not None and self._family_catalog.is_custom(family):
            shape = (
                checked_event
                if record is not None and record.event_rank
                else ((event_size,) if event_size is not None else ())
            )
            if record is not None and record.event_rank and shape is None:
                raise CompileError(
                    f"custom family {family!r} requires checked event dimensions",
                    line,
                    col,
                )
            return Euclidean(
                name=f"_{var_names[0]}",
                dim=math.prod(shape) if shape else 1,
                intrinsic_shape=shape if shape else None,
            )
        if (
            record is not None
            and record.event_rank == 1
            and record.support in ("real", "complex")
            and not record.discrete
        ):
            # A multivariate real or complex family samples a vector over
            # its event axis: the ``[over=...]`` axis when one is written,
            # else the extent the checked program gives the draw.
            width = (
                event_size
                if event_size is not None
                else checked_event[-1]
                if checked_event is not None
                else None
            )
            if width is None:
                # A checked program that fails to lower says why first.
                _ = self.qiec_module
                unsized = [
                    argument.text
                    for source in record.event_sources
                    if isinstance(argument := argument_by_name.get(source), DrawArgName)
                ]
                if unsized:
                    raise CompileError(
                        f"{family} draw of {var_names[0]!r} fixes no event size the "
                        "compiled runtime can build it at: the size of "
                        f"{' and '.join(map(repr, unsized))} is left to the data; "
                        "declare its type among the program's parameters, as "
                        f"`{unsized[0]} : Real[Fin 3]`",
                        line,
                        col,
                    )
                raise CompileError(
                    f"{family} draw of {var_names[0]!r} fixes no event size the "
                    f"compiled runtime can build it at: name its axis with "
                    f"``[over=K]``, annotate it (``{var_names[0]} : K <- "
                    f"{family}(...)``), or give its "
                    f"{' or '.join(map(repr, record.event_sources or record.parameter_names))}"
                    " a fixed size",
                    line,
                    col,
                )
            return Euclidean(name=f"_{var_names[0]}", dim=width)
        if (
            record is not None
            and record.event_rank == 1
            and record.support == "simplex"
        ):
            # A simplex family draws a point of the simplex over its event
            # axis: the ``[over=...]`` axis when one is written, else the
            # extent the checked program gives the parameter or the draw.
            width = (
                event_size
                if event_size is not None
                else checked_event[-1]
                if checked_event is not None
                else None
            )
            if width is None and any(
                isinstance(argument_by_name.get(source), DrawArgName)
                for source in record.event_sources
            ):
                # The parameter's length is the data's, and the draw's with it.
                return OpenSimplex(name=f"_{var_names[0]}")
            if width is None:
                raise CompileError(
                    f"{family} draw of {var_names[0]!r} fixes no simplex "
                    f"dimension: name its axis with ``[over=K]``, annotate "
                    f"it (``{var_names[0]} : K <- {family}(...)``), or give its "
                    f"{' or '.join(map(repr, record.event_sources or record.parameter_names))}"
                    " a fixed size",
                    line,
                    col,
                )
            return Simplex(name=f"_{var_names[0]}", dim=width)
        if event_size is not None and event_size > 1:
            if family in (
                "Normal",
                "LogitNormal",
                "Uniform",
                "TruncatedNormal",
                "LogGamma",
                "LogitBeta",
            ):
                return Euclidean(name=f"_{var_names[0]}", dim=event_size)
            if family in (
                "Exponential",
                "HalfCauchy",
                "HalfNormal",
                "LogNormal",
                "Gamma",
            ):
                return PositiveReals(name=f"_{var_names[0]}", dim=event_size)
        if family == "LogitNormal":
            return UnitInterval(f"_{var_names[0]}")
        elif family == "Bernoulli":
            return FinSet(name=f"_{var_names[0]}", cardinality=2)
        elif family == "Uniform":
            low_value = self._as_float(argument_by_name.get("low"))
            high_value = self._as_float(argument_by_name.get("high"))
            if low_value is not None and high_value is not None:
                low, high = (float(low_value), float(high_value))
                if low == 0.0 and high == 1.0:
                    return UnitInterval(f"_{var_names[0]}")
                return Euclidean(name=f"_{var_names[0]}", dim=1, low=low, high=high)
            return UnitInterval(f"_{var_names[0]}")
        elif family == "TruncatedNormal":
            low_value = self._as_float(argument_by_name.get("low"))
            high_value = self._as_float(argument_by_name.get("high"))
            if low_value is not None and high_value is not None:
                low, high = (float(low_value), float(high_value))
                return Euclidean(name=f"_{var_names[0]}", dim=1, low=low, high=high)
            return UnitInterval(f"_{var_names[0]}")
        elif family == "Normal":
            return Euclidean(name=f"_{var_names[0]}", dim=1)
        elif family == "Beta":
            return UnitInterval(f"_{var_names[0]}")
        elif family == "ZeroOneInflatedBeta":
            return UnitInterval(f"_{var_names[0]}")
        elif family in (
            "Exponential",
            "HalfCauchy",
            "HalfNormal",
            "LogNormal",
            "Gamma",
        ):
            return PositiveReals(name=f"_{var_names[0]}", dim=1)
        elif family == "OneHotCategorical" or (
            family == "Multinomial" and event_size is not None
        ):
            values = argument_by_name.get("probs", argument_by_name.get("logits"))
            width = (
                len(values.items)
                if isinstance(values, DrawArgList) and values.items
                else event_size
            )
            if width is None:
                raise CompileError(
                    f"OneHotCategorical draw of {var_names[0]!r} fixes no number "
                    f"of classes: give its probabilities as a list or name the "
                    f"classes' object with ``[over=K]``",
                    line,
                    col,
                )
            return Euclidean(name=f"_{var_names[0]}", dim=width)
        elif family == "Categorical":
            values = argument_by_name.get("probs", argument_by_name.get("logits"))
            checked = (
                self._value_extents_stack[-1].get(values.text)
                if isinstance(values, DrawArgName) and self._value_extents_stack
                else None
            )
            if isinstance(values, DrawArgList) and values.items:
                cardinality = len(values.items)
            elif checked:
                # The checked program fixed the vector's classes.
                cardinality = checked[-1]
            elif isinstance(program_codomain, FinSet):
                cardinality = int(program_codomain.cardinality)
            else:
                cardinality = 2
            return FinSet(name=f"_{var_names[0]}", cardinality=cardinality)
        else:
            return Euclidean(name=f"_{var_names[0]}", dim=1)

    def _checked_event_extents(
        self,
        family: str,
        arguments: Mapping[str, object],
        site: str,
    ) -> tuple[int, ...] | None:
        """The event extents the checked program gives an inline draw.

        Parameters
        ----------
        family : str
            The family's source name.
        arguments : Mapping[str, object]
            The draw's arguments by parameter name.
        site : str
            The name the draw binds.

        Returns
        -------
        tuple[int, ...] | None
            The trailing event-rank extents of the argument the family's
            event shape comes from, a list literal's length for a vector,
            else of the draw's own checked value; ``None`` when none is
            fixed or the family has no event axes.
        """
        record = self._distribution_families.get(family)
        if record is None:
            return None
        extents = self._value_extents_stack[-1] if self._value_extents_stack else {}
        if any(parameter.constraint == "bijection" for parameter in record.parameters):
            # A pushforward's event is the image of its bijection, which
            # the record cannot fix: the checked plate's own event axes,
            # the trailing extents of the site's checked value.
            own = extents.get(site)
            plates = self._site_plate_stack[-1] if self._site_plate_stack else {}
            plate = plates.get(site)
            if own is None or plate is None:
                return None
            rank = native_event_rank(plate)
            return tuple(own[len(own) - rank :]) if rank else ()
        if record.event_rank == 0:
            return None
        rank = record.event_rank
        for name in record.event_sources:
            argument = arguments.get(name)
            if isinstance(argument, DrawArgName):
                checked = extents.get(argument.text)
                if checked is not None and len(checked) >= rank:
                    return tuple(checked[len(checked) - rank :])
            if isinstance(argument, DrawArgList) and argument.items and rank == 1:
                return (len(argument.items),)
        own = extents.get(site)
        if own is not None and len(own) >= rank:
            return tuple(own[len(own) - rank :])
        return None

    def _written_name(self, step: str) -> str:
        """What the source calls the binding a step computes for.

        Parameters
        ----------
        step : str
            The step's name.

        Returns
        -------
        str
            The name written at the step's position, where the step is one a
            call was lowered to; otherwise its own.
        """
        if not self._step_names_stack:
            return step
        return self._step_names_stack[-1].get(step, step)

    @staticmethod
    def _locate_let_failure(
        fn: Callable[[dict[str, "LetValue"]], "LetValue"],
        kind: str,
        name: str,
        line: int,
        col: int,
    ) -> Callable[[dict[str, "LetValue"]], "LetValue"]:
        """Give a let / score body's evaluation failures a source location.

        The body is compiled to a closure that runs against the trace
        environment, so a name it cannot resolve is only discovered
        when the program runs, long after the parse position is out of
        reach. Wrapping the closure re-raises any unlocated
        `CompileError` against the binding that
        produced it, which is what makes the diagnostic for a free
        name in ``let w = z + 1.0`` say the same thing, in the same
        place, as the one for ``let w = z``. Runtime domain validation
        preserves ``ValueError`` and identifies the evaluated binding; a
        tensor kernel's ``KernelAbort`` is re-raised as it is, with the
        binding as a note, so its type and code survive.
        """

        def _run(env: dict[str, "LetValue"]) -> "LetValue":
            try:
                return fn(env)
            except CompileError as exc:
                if exc.line:
                    raise
                raise CompileError(f"{kind} {name!r}: {exc}", line, col) from exc
            except KernelAbort as exc:
                # A kernel's refusal keeps its type and stable code; the
                # binding is added as a note.
                exc.add_note(f"in {kind} {name!r} at {line}:{col}")
                raise
            except ValueError as exc:
                raise ValueError(f"{kind} {name!r} at {line}:{col}: {exc}") from exc

        return _run

    def _let_globals(self) -> "dict[str, LetValue]":
        """The names a program's let expressions resolve statically.

        Returns
        -------
        dict[str, LetValue]
            The compiled deductions, which ``parse(D, ...)`` reads; every
            learned function (``[role=function]``) by name, called as
            ``f(a, b)`` on one value per domain factor; and the
            index-size resolver ``factor`` binders read.
        """
        found: dict[str, LetValue] = dict(getattr(self, "_deductions", {}))
        for name, morphism in self._morphisms.items():
            if isinstance(morphism, LearnedFunction):
                found[name] = morphism
        found["__index_size__"] = self._resolve_index_size
        if self._family_catalog is not None:
            found[LET_FAMILIES_KEY] = self._family_catalog
        return found

    def _let_reads(self, expr: LetExprNode) -> frozenset[str]:
        """The bindings a let expression reads, latent network weights included.

        Parameters
        ----------
        expr : LetExprNode
            The expression.

        Returns
        -------
        frozenset[str]
            The expression's free names, and the weight sites of every
            latent learned function it calls.
        """
        reads = set(_let_expr_reads(expr))
        for callee in free_let_callees(expr):
            function = self._morphisms.get(callee)
            if isinstance(function, LearnedFunction):
                reads |= set(function.latent_sites.values())
        return frozenset(reads)

    def _compiled_let(
        self,
        function: CompiledFunction,
        reads: frozenset[str],
        expr: LetExprNode,
    ) -> CompiledFunction:
        """Declare a compiled let expression's reads and mapping.

        Parameters
        ----------
        function : CompiledFunction
            The compiled expression.
        reads : frozenset[str]
            The names it reads.
        expr : LetExprNode
            The expression.

        Returns
        -------
        CompiledFunction
            The same function. A ``filter`` keeps as many entries as its
            predicate accepts, so what an expression with one reads must
            be the same at every position.
        """
        return _compiled_step(
            function,
            reads,
            self._let_obstacle(expr),
            reads if "filter" in free_let_callees(expr) else (),
        )

    def _let_obstacle(self, expr: LetExprNode) -> str | None:
        """Why a let expression cannot be mapped over many positions.

        Parameters
        ----------
        expr : LetExprNode
            The expression.

        Returns
        -------
        str | None
            The reason: a learned function or deduction that does not
            declare its computation mappable. ``None`` when every
            operation of the expression maps.
        """
        for callee in free_let_callees(expr):
            function = self._morphisms.get(callee)
            if isinstance(function, LearnedFunction):
                obstacle = function.mapping_obstacle()
                if obstacle is not None:
                    return obstacle
        for name in free_let_names(expr):
            deduction = getattr(self, "_deductions", {}).get(name)
            if deduction is not None and not deduction.mappable:
                return f"deduction {name!r} does not declare its chart mappable"
        return None

    def _function_widths(self) -> dict[str, int]:
        """The codomain width of every learned function, by name.

        Returns
        -------
        dict[str, int]
            One entry per ``[role=function]`` morphism.
        """
        return {
            name: int(cast(ContinuousSpace, morphism.codomain).dim)
            for name, morphism in self._morphisms.items()
            if isinstance(morphism, LearnedFunction)
        }

    @staticmethod
    def _reject_unknown_let_calls(
        node: LetExprNode,
        globals_: Mapping[str, LetValue | frozenset[str]],
        bound: Collection[str],
        kind: str,
        name: str,
        line: int,
        col: int,
    ) -> None:
        """Refuse a let or score body that calls a name nothing defines.

        Parameters
        ----------
        node : LetExprNode
            The body.
        globals_ : Mapping[str, LetValue | frozenset[str]]
            The static globals the body is compiled with.
        bound : Collection[str]
            The names bound before the step.
        kind : str
            ``"let"`` or ``"score"``, for the message.
        name : str
            The binding's name.
        line : int
            The step's source line, used when the call has none.
        col : int
            The step's source column, used when the call has none.

        Raises
        ------
        CompileError
            If a call names no builtin, combinator, global, constructor,
            or earlier binding, located at the call.
        """
        call = _unknown_let_call(node, globals_, bound)
        if call is None:
            return
        raise CompileError(
            f"{kind} {name!r}: unknown function {call.func!r} in let expression; "
            f"it names no builtin, no constructor, and nothing bound earlier",
            call.line or line,
            call.col if call.line else col,
        )

    def _validate_let_expr_vars(
        self, node: LetExprNode, bound_vars: dict[str, AnySpace | None], step: LetStep
    ) -> None:
        """Validate that all variables in a let expression are bound.

        The validator tolerates references to compiled deductions
        (via ``self._deductions``) and lambdas that bind their own
        parameter — both of these are resolved at runtime by the
        let-expression evaluator's `globals_` channel and its
        lambda-environment extension.

        Free variables that match none of the above are treated as
        *host-data references*: the value is expected to arrive at
        runtime through [`quivers.inference.condition`][quivers.inference.condition]'s data
        dict (e.g. per-row index arrays for hierarchical regression).
        The runtime raises a clear ``KeyError`` if the data dict
        doesn't supply such a name.
        """
        deductions = getattr(self, "_deductions", {})

        # Inner walker carries a set of locally-bound names from
        # surrounding lambdas, so a lambda's `param` is treated as
        # in-scope inside its body.
        def _walk(node, locals_set: set[str]) -> None:
            if isinstance(node, LetExprVar):
                if node.name in bound_vars or node.name in deductions:
                    return
                if node.name in locals_set:
                    return
                # Otherwise the variable is a host-data reference; the
                # trace runtime resolves it against the conditioning
                # data dict at execution time.
                return
            if isinstance(node, LetExprBinOp):
                _walk(node.left, locals_set)
                _walk(node.right, locals_set)
            elif isinstance(node, LetExprUnaryOp):
                _walk(node.operand, locals_set)
            elif isinstance(node, LetExprTuple):
                for item in node.items:
                    _walk(item, locals_set)
            elif isinstance(node, LetExprCall):
                for arg in node.args:
                    _walk(arg, locals_set)
            elif isinstance(node, LetExprList):
                for item in node.items:
                    _walk(item, locals_set)
            elif isinstance(node, LetExprLambda):
                _walk(node.body, locals_set | {node.param})
            elif isinstance(node, LetExprMethodCall):
                _walk(node.receiver, locals_set)
                for arg in node.args:
                    _walk(arg, locals_set)
            elif isinstance(node, LetExprIndex):
                _walk(node.array, locals_set)
                for idx in node.indices:
                    _walk(idx, locals_set)
            elif isinstance(node, LetExprFactor):
                # Each binder's variable is in scope only inside
                # the factor's body / case values; the index type
                # expression itself is a ObjectExpr, not a let-expr,
                # so we don't walk it for variable references.
                inner = locals_set | {b.var for b in node.binders}
                if node.body is not None:
                    _walk(node.body, inner)
                for case in node.cases:
                    _walk(case.value, inner)
            # LetExprLiteral, LetExprString carry no variables.

        _walk(node, set())

    @staticmethod
    def _compile_let_expr(
        node: LetExprNode,
        globals_: "dict[str, LetValue] | None" = None,
    ) -> Callable[[dict[str, "LetValue"]], "LetValue"]:
        """Compile a let expression tree into a callable.

        The returned callable takes an environment dict mapping
        names to Python values (tensors, strings, lists, lambdas,
        chart views, structured tuples, ...) and returns the
        expression's value. The let-sublanguage is a small typed
        lambda calculus over heterogeneous values; the runtime
        evaluator preserves autograd through all tensor
        operations.

        Supported node kinds:

        * `LetExprLiteral`: numeric literal → tensor.
        * `LetExprString`: string literal → Python str.
        * `LetExprVar`: variable reference → env lookup.
        * `LetExprBinOp`: arithmetic over tensors.
        * `LetExprUnaryOp`: negation.
        * `LetExprList`: list literal → stacked tensor, or a Python
          list when an item is not a tensor.
        * `LetExprLambda`: closure over the let environment.
        * `LetExprMethodCall`: dispatch on receiver type.
        * `LetExprCall`: built-in or constructor mode.
        * `LetExprIndex`: tensor gather.
        * `QiecAnnotatedValue`: the value at its annotated type.

        A record, a field of one, an injection, a case, a tabulation, a
        reduction over named axes and a constructor are lowered from their
        checked forms before a program's step is compiled here. In a body
        that has none they are refused where they are written.
        """
        if isinstance(node, LetExprLiteral):
            # An integral literal is an integer tensor, so integer
            # arithmetic on it (division above all) stays integral.
            val = int(node.value) if node.integral else node.value

            def _literal(env: dict) -> torch.Tensor:
                # Reuse floating-context promotion without treating unrelated
                # integer index bindings as packed numeric parameters.
                tensors = tuple(
                    value for value in env.values() if isinstance(value, torch.Tensor)
                )
                floating = tuple(
                    value for value in tensors if value.is_floating_point()
                )
                reference = floating[0] if floating else tensors[0] if tensors else None
                if node.integral:
                    return torch.tensor(
                        val,
                        device=reference.device if reference is not None else None,
                    )
                return _real_tensor(val, *(floating or tensors[:1]))

            return _literal
        if isinstance(node, LetExprImaginary):
            magnitude = node.value

            def _imaginary(env: dict) -> torch.Tensor:
                # The imaginary unit times the magnitude, at the complex
                # counterpart of the working real precision.
                tensors = tuple(
                    value for value in env.values() if isinstance(value, torch.Tensor)
                )
                floating = tuple(
                    value for value in tensors if value.is_floating_point()
                )
                part = _real_tensor(magnitude, *(floating or tensors[:1]))
                return torch.complex(torch.zeros_like(part), part)

            return _imaginary
        if isinstance(node, QiecAnnotatedValue):
            inner = _ProgramsMixin._compile_let_expr(node.value, globals_=globals_)
            widened = _annotated_number_kind(node.type_expr)
            if widened is None:
                return inner

            def _annotated(env: dict) -> "LetValue":
                # The checker lowered the value at the annotated type, so
                # a number literal under a real or complex annotation is
                # that real or complex number.
                value = inner(env)
                if not isinstance(value, torch.Tensor):
                    return value
                floating = tuple(
                    item
                    for item in env.values()
                    if isinstance(item, torch.Tensor) and item.is_floating_point()
                )
                if not value.is_floating_point() and not value.is_complex():
                    value = value.to(_real_tensor(0.0, *floating[:1]).dtype)
                if widened == "Complex" and not value.is_complex():
                    value = torch.complex(value, torch.zeros_like(value))
                return value

            return _annotated
        if isinstance(node, LetExprString):
            val = node.value

            def _string(env: dict) -> str:
                return val

            return _string
        if isinstance(node, LetExprBool):
            flag = node.value

            def _bool(env: dict) -> torch.Tensor:
                return torch.tensor(flag)

            return _bool
        if isinstance(node, LetExprUnit):

            def _unit(env: dict) -> None:
                return None

            return _unit
        if isinstance(node, LetExprTuple):
            item_fns = [
                _ProgramsMixin._compile_let_expr(item, globals_=globals_)
                for item in node.items
            ]

            def _tuple(env: dict) -> tuple[object, ...]:
                return tuple(fn(env) for fn in item_fns)

            return _tuple
        if isinstance(node, LetExprVar):
            name = node.name
            globs = globals_ or {}
            constructors = globs.get(LET_CONSTRUCTORS_KEY, frozenset())
            bound_variables = globs.get(LET_BOUND_VARIABLES_KEY, frozenset())

            def _var(env: dict):
                if name in env:
                    return env[name]
                if name in bound_variables:
                    return variable_term(name)
                if name in constructors:
                    return atom_term(name)
                if name in globs and name not in LET_INTERNAL_KEYS:
                    return globs[name]
                raise CompileError(
                    f"undefined variable {name!r}: it is neither bound "
                    f"earlier in the program body nor supplied under that "
                    f"name in the conditioning data"
                )

            return _var
        if isinstance(node, LetExprList):
            item_fns = [
                _ProgramsMixin._compile_let_expr(it, globals_=globals_)
                for it in node.items
            ]

            def _list(env: dict) -> torch.Tensor | list[LetValue]:
                return _collection_value([fn(env) for fn in item_fns])

            return _list
        if isinstance(node, LetExprLambda):
            param = node.param
            body_fn = _ProgramsMixin._compile_let_expr(node.body, globals_=globals_)
            captured = tuple(sorted(_let_free_names(node)))

            def _lambda(env: dict) -> CapturingFunction:
                # A function closed over the let-env, the tensors it reads
                # named, so a kernel taking it reads them as parameters.
                names = tuple(
                    name for name in captured if isinstance(env.get(name), torch.Tensor)
                )

                def _closure(held: tuple[torch.Tensor, ...], arg: LetValue) -> LetValue:
                    extended = dict(env)
                    extended.update(zip(names, held, strict=True))
                    extended[param] = arg
                    return body_fn(extended)

                return CapturingFunction(
                    body=_closure, held=tuple(env[name] for name in names)
                )

            return _lambda
        if isinstance(node, LetExprBinOp):
            left_fn = _ProgramsMixin._compile_let_expr(node.left, globals_=globals_)
            right_fn = _ProgramsMixin._compile_let_expr(node.right, globals_=globals_)
            apply_operator = _LET_OPERATORS.get(node.op)
            if apply_operator is None:
                raise CompileError(f"unknown operator: {node.op}")
            left_scalar = _real_literal(node.left)
            right_scalar = _real_literal(node.right)
            string_op = STRING_PRIMITIVES.get(node.op)

            def _binop(env: dict) -> torch.Tensor | str:
                # A real literal beside a floating tensor applies as a
                # number, which takes the tensor's dtype exactly as a
                # dimensionless tensor of the literal would.
                if left_scalar is not None and right_scalar is None:
                    r = right_fn(env)
                    if isinstance(r, torch.Tensor) and r.is_floating_point():
                        return apply_operator(left_scalar, r)
                    l = left_fn(env)
                elif right_scalar is not None and left_scalar is None:
                    l = left_fn(env)
                    if isinstance(l, torch.Tensor) and l.is_floating_point():
                        return apply_operator(l, right_scalar)
                    r = right_fn(env)
                else:
                    l = left_fn(env)
                    r = right_fn(env)
                # Promote scalar / int values to tensors.
                if not isinstance(l, torch.Tensor):
                    # A pattern can compare the string payload of a constructor.
                    # The checked primitive takes the strings as they stand.
                    if (
                        isinstance(l, str)
                        and isinstance(r, str)
                        and string_op is not None
                    ):
                        return cast(
                            torch.Tensor | str,
                            IMPLEMENTATIONS[string_op](NumberDomain.default(), l, r),
                        )
                    l = _real_tensor(l, r)
                if not isinstance(r, torch.Tensor):
                    r = _real_tensor(r, l)
                # Broadcast mixed-dtype tensor scalars before the operation so
                # PyTorch preserves their precision when it promotes the operands.
                if l.dtype != r.dtype:
                    if l.ndim == 0 < r.ndim:
                        l = l.unsqueeze(0)
                    elif r.ndim == 0 < l.ndim:
                        r = r.unsqueeze(0)
                return apply_operator(l, r)

            return _binop
        if isinstance(node, LetExprUnaryOp):
            inner_fn = _ProgramsMixin._compile_let_expr(node.operand, globals_=globals_)
            if node.op == "not":

                def _not(env: dict):
                    v = inner_fn(env)
                    if isinstance(v, torch.Tensor):
                        return torch.logical_not(v)
                    return not v

                return _not

            def _neg(env: dict):
                v = inner_fn(env)
                if isinstance(v, torch.Tensor):
                    return -v
                return -v

            return _neg
        if isinstance(node, LetExprMethodCall):
            recv_fn = _ProgramsMixin._compile_let_expr(node.receiver, globals_=globals_)
            method = node.method
            arg_fns = [
                _ProgramsMixin._compile_let_expr(a, globals_=globals_)
                for a in node.args
            ]

            def _method(env: dict):
                receiver = recv_fn(env)
                args = [fn(env) for fn in arg_fns]
                if (
                    method == "goal_weight"
                    and not args
                    and isinstance(receiver, torch.Tensor)
                ):
                    # In a checked program a deduction's answer is its
                    # goal's inside weight, which ``goal_weight()`` reads.
                    return receiver
                fn = getattr(receiver, method, None)
                if fn is None:
                    raise CompileError(
                        f"object {type(receiver).__name__!r} has no method {method!r}"
                    )
                return fn(*args)

            return _method
        if isinstance(node, LetExprCall):
            func_name = node.func
            if node.arg_names and func_name not in TENSOR_KERNELS:
                raise CompileError(
                    f"named arguments of {func_name!r} require a checked distribution "
                    "family or tensor kernel"
                )
            arg_fns = [
                _ProgramsMixin._compile_let_expr(a, globals_=globals_)
                for a in node.args
            ]
            if node.arg_names:
                # A tensor kernel takes its operands positionally or by
                # name, and its static options by name as host literals.
                # The options are bound once, here, so a call only runs the
                # kernel on its operands.
                declared = tuple(
                    operand.name for operand in TENSOR_KERNELS[func_name].operands
                )
                positional = [
                    fn
                    for name, fn in zip(node.arg_names, arg_fns, strict=True)
                    if not name
                ]
                named_operands = {
                    name: fn
                    for name, fn in zip(node.arg_names, arg_fns, strict=True)
                    if name in declared
                }
                options: dict[str, bool | int | float | str] = {}
                for name, argument in zip(node.arg_names, node.args, strict=True):
                    if not name or name in declared:
                        continue
                    literal = literal_option(argument)
                    if literal is None:
                        raise CompileError(
                            f"{func_name}'s option {name!r} is static: write a literal"
                        )
                    options[name] = literal
                ordered = list(positional)
                for operand_name in declared[len(positional) :]:
                    if operand_name not in named_operands:
                        break
                    ordered.append(named_operands.pop(operand_name))
                if named_operands:
                    raise CompileError(
                        f"{func_name}'s operand(s) "
                        f"{', '.join(repr(name) for name in named_operands)} follow "
                        "an operand the call omits"
                    )
                return _applied(bound_kernel(func_name, options), tuple(ordered))

            # Built-in tensor operations.  Covers the standard
            # `torch.nn.functional` activation pool, common
            # elementwise transformations, and dim=-1 reductions.
            # Contractions, reductions over named axes, and matrix
            # products go through the typed contraction-declaration
            # surface (see § Operadic contractions in
            # docs/semantics/composition-rules.md).
            _TENSOR_BUILTINS = _LET_EXPR_BUILTINS

            # Compile-time arity check for calls into a user-injected
            # callable (program, morphism, encoder, decoder).  Builtins
            # and constructors deliberately accept variable arity, so
            # they are excluded from the check.
            _globs_for_check = globals_ or {}
            _higher_order_or_special = {
                "length",
                "map",
                "filter",
                "fold",
                "logsumexp_over",
                "logsumexp",
                "parse",
                "cholesky_quad_form",
            }
            if (
                func_name in _globs_for_check
                and func_name not in LET_INTERNAL_KEYS
                and func_name not in _TENSOR_BUILTINS
                and func_name not in _higher_order_or_special
                and func_name
                not in _globs_for_check.get(LET_CONSTRUCTORS_KEY, frozenset())
            ):
                _target_for_check = _globs_for_check[func_name]
                if callable(_target_for_check):
                    _arity = _expected_call_arity(_target_for_check)
                    if _arity is not None and _arity != len(arg_fns):
                        raise CompileError(
                            f"call to {func_name!r}: expected {_arity} "
                            f"positional argument(s), got {len(arg_fns)}"
                        )

            if (
                func_name in _TENSOR_BUILTINS
                and func_name not in _LET_SPECIAL_CALLS
                and not (func_name == "logsumexp" and len(arg_fns) > 1)
            ):
                # A builtin the call reaches directly: resolved here, once,
                # so a call evaluates its arguments and applies it.
                builtin = _builtin_applied(
                    func_name, _TENSOR_BUILTINS[func_name], tuple(arg_fns)
                )
                if (
                    func_name == "sum"
                    and len(node.args) == 1
                    and isinstance(product := node.args[0], LetExprBinOp)
                    and product.op == "*"
                    and isinstance(product.left, LetExprVar)
                    and isinstance(product.right, LetExprVar)
                    and product.left.name == product.right.name
                ):
                    operand = _ProgramsMixin._compile_let_expr(
                        product.left, globals_=globals_
                    )

                    def _sum_squares(env: dict) -> LetValue:
                        squares = _tiled_squared_row_sum(operand(env))
                        return builtin(env) if squares is None else squares

                    return _sum_squares
                return builtin

            if func_name == LOOP_CALL:
                # A pure loop compiled once to torch code: its step runs
                # with no interpretation, and a traced graph records the
                # whole loop as one call.
                text = node.args[0]
                extent = node.args[1]
                if not isinstance(text, LetExprString) or not isinstance(
                    extent, LetExprLiteral
                ):
                    raise CompileError("a compiled loop names its term and extent")
                loop = compiled_loop_text(text.value)
                steps = int(extent.value)
                reads = tuple(arg_fns[2:])

                def _loop(env: dict) -> LetValue:
                    return opaque_call(loop.run, steps, *(read(env) for read in reads))

                return _loop

            if func_name == DATA_CALL:
                # A data value, which has no tensor form, held as the checked
                # machine holds it, over the operands computed here.
                text = node.args[0]
                if not isinstance(text, LetExprString):
                    raise CompileError("a data value names its occurrence")
                term = load_term(text.value)
                if not isinstance(term, DataValue):
                    raise CompileError(
                        f"a data value is a constructor or a sum element, not "
                        f"{type(term).__name__}"
                    )
                if len(data_operands(term)) != len(arg_fns) - 1:
                    raise CompileError("a data value is called on each of its operands")
                operand_fns = tuple(arg_fns[1:])
                data = term

                def _data(env: dict) -> LetValue:
                    return _held_data(
                        data, tuple(cast(HeldValue, read(env)) for read in operand_fns)
                    )

                return _data
            if func_name in (VALUE_CALL, FUNCTION_CALL):
                # A pure value or function compiled once to torch code: a
                # comprehension is batched over its axis, a sum of products
                # is a contraction.
                text = node.args[0]
                if not isinstance(text, LetExprString):
                    raise CompileError("a compiled value names its term")
                compiled = _compiled_value(text.value)
                if len(compiled.free) != len(arg_fns) - 1:
                    raise CompileError(
                        "a compiled value is called on every local it reads"
                    )
                captured = tuple(arg_fns[1:])
                run = compiled.run

                if func_name == VALUE_CALL:

                    def _value(env: dict) -> LetValue:
                        return cast(LetValue, run(*(read(env) for read in captured)))

                    return _value

                def _compiled_function(
                    held: tuple[torch.Tensor, ...], argument: StructureValue
                ) -> StructureValue:
                    return cast(StructureValue, run(argument, *held))

                forms = compiled.at
                assert forms is not None, "a compiled function has a parameter"

                def _function_at(
                    precision: torch.dtype, uniform: bool
                ) -> Callable[
                    [tuple[torch.Tensor, ...], StructureValue], StructureValue
                ]:
                    fixed = forms(precision, uniform)

                    def _fixed_function(
                        held: tuple[torch.Tensor, ...], argument: StructureValue
                    ) -> StructureValue:
                        return cast(StructureValue, fixed(argument, *held))

                    return _fixed_function

                def _function(env: dict) -> CapturingFunction:
                    return CapturingFunction(
                        body=_compiled_function,
                        at=_function_at,
                        held=tuple(cast(torch.Tensor, read(env)) for read in captured),
                        affine_parameters=compiled.affine_parameters,
                        scalar_program=compiled.scalar_program,
                        body_is_compiled=True,
                    )

                return _function

            def _call(env: dict):
                # Higher-order combinators come first; they consume
                # raw closure args without eager evaluation of the
                # lambda body.
                if func_name == APPLY_CALL:
                    return arg_fns[0](env)(arg_fns[1](env))
                if func_name == INDEX_FOLD_CALL:
                    extent = int(arg_fns[0](env))
                    state = arg_fns[1](env)
                    step = arg_fns[2](env)
                    collect = bool(arg_fns[3](env))
                    states: list[LetValue] = []
                    for position in range(extent):
                        state = step(state)(position)
                        if collect:
                            states.append(state)
                    return _collection_value(states) if collect else state
                if func_name == CONDITIONAL_CALL:
                    condition = arg_fns[0](env)
                    if isinstance(condition, torch.Tensor):
                        if condition.dtype != torch.bool or condition.numel() != 1:
                            raise ValueError(
                                "a lazy conditional requires a scalar Boolean; use factor for rowwise branches"
                            )
                        return branch(condition, arg_fns[1], arg_fns[2], env)
                    if type(condition) is not bool:
                        raise ValueError("a lazy conditional requires a scalar Boolean")
                    return arg_fns[1 if condition else 2](env)
                if func_name == DISTRIBUTION_CALL:
                    family, event, plate, *pairs = [fn(env) for fn in arg_fns]
                    values = {
                        str(pairs[i]): pairs[i + 1] for i in range(0, len(pairs), 2)
                    }
                    return _raw_distribution_value(
                        str(family),
                        values,
                        tuple(int(v) for v in event),
                        tuple(int(v) for v in plate),
                        families=catalog
                        if isinstance(
                            catalog := _globs_for_check.get(LET_FAMILIES_KEY),
                            FamilyCatalog,
                        )
                        else None,
                    )
                if func_name == LOG_MASS_CALL:
                    return log_mass(arg_fns[0](env), batch_axes=int(arg_fns[1](env)))
                if func_name == LOG_PROB_CALL:
                    return _family_log_prob([fn(env) for fn in arg_fns])
                if func_name == "length":
                    val = arg_fns[0](env)
                    if isinstance(val, list):
                        return len(val)
                    if isinstance(val, torch.Tensor):
                        return val.shape[0]
                    if isinstance(val, tuple):
                        return len(val)
                    raise CompileError(
                        f"length() does not support {type(val).__name__}"
                    )
                if func_name in ("map", "filter"):
                    coll = arg_fns[0](env)
                    fn = arg_fns[1](env)
                    if func_name == "map":
                        return _collection_value([fn(x) for x in coll])
                    return [x for x in coll if fn(x)]
                if func_name == "fold":
                    # fold(list, init, accumulator_lambda)
                    coll = arg_fns[0](env)
                    init = arg_fns[1](env)
                    fn = arg_fns[2](env)
                    acc = init
                    for x in coll:
                        # The lambda takes one arg (the current
                        # element); inner closures handle accumulation
                        # via additional lambda nesting:
                        #   fold(xs, 0, x -> acc_so_far -> acc + x)
                        # ... this is awkward. Two-argument folds
                        # work better; we expose `fold` as taking a
                        # lambda whose body is itself a lambda
                        # (curried), invoked here as `fn(x)(acc)`.
                        if callable(fn):
                            step = fn(acc)
                            if callable(step):
                                acc = step(x)
                            else:
                                acc = step
                        else:
                            raise CompileError("fold's accumulator must be a lambda")
                    return acc
                if func_name == "logsumexp_over":
                    # logsumexp_over(list, lambda x -> log_weight_x)
                    coll = arg_fns[0](env)
                    fn = arg_fns[1](env)
                    if not isinstance(coll, list | tuple | torch.Tensor):
                        raise CompileError(
                            "logsumexp_over runs over a list, not "
                            f"{type(coll).__name__}"
                        )
                    if not callable(fn):
                        raise CompileError("logsumexp_over's weight must be a lambda")
                    if len(coll) == 0:
                        return _real_tensor(-math.inf)
                    weights = []
                    for x in coll:
                        w = fn(x)
                        if isinstance(w, torch.Tensor):
                            weights.append(w)
                        elif isinstance(w, int | float):
                            weights.append(_real_tensor(w, *weights))
                        else:
                            raise CompileError(
                                "logsumexp_over's weight must be a number, not "
                                f"{type(w).__name__}"
                            )
                    return torch.logsumexp(torch.stack(weights), dim=0)
                if func_name == "logsumexp" and len(arg_fns) > 1:
                    # logsumexp(a, b, ...) over an explicit list of args
                    coll = [fn(env) for fn in arg_fns]
                    coll = [
                        _real_tensor(c, *coll) if not isinstance(c, torch.Tensor) else c
                        for c in coll
                    ]
                    return torch.logsumexp(torch.stack(coll), dim=0)
                if func_name == "parse":
                    return _compile_parse_call(node, arg_fns)(env)
                if func_name == "subst":
                    # subst(term, var, value): capture-avoiding
                    # substitution on a structural term. Inside a
                    # deduction the binder constructors are known, so a
                    # binder shadows its own variable, binders are
                    # renamed apart from the value's free variables,
                    # and the result is level-canonical; elsewhere no
                    # constructor binds and every subterm equal to
                    # ``var`` is replaced.
                    if len(arg_fns) != 3:
                        raise CompileError(
                            "subst() takes exactly three arguments: term, var, value"
                        )
                    subst_binders = frozenset(
                        (globals_ or {}).get(LET_BINDERS_KEY, frozenset())
                    )
                    term = arg_fns[0](env)
                    var = arg_fns[1](env)
                    value = arg_fns[2](env)
                    return substitute(term, var, value, subst_binders)
                if func_name == "compose":
                    # compose(D1, D2) — build a deduction system
                    # whose ``axiom_injector`` chains the goal items
                    # of ``D1`` (run on the call-time input) into
                    # the axiom set of ``D2``. The resulting system
                    # shares ``D2``'s semiring, agenda, and goal.
                    if len(arg_fns) != 2:
                        raise CompileError(
                            "compose() takes exactly two arguments: "
                            "deduction systems D1 and D2"
                        )
                    d1 = arg_fns[0](env)
                    d2 = arg_fns[1](env)
                    if not (
                        isinstance(d1, DeductionSystem)
                        and isinstance(d2, DeductionSystem)
                    ):
                        raise CompileError(
                            f"compose(): both arguments must be "
                            f"DeductionSystem instances; got "
                            f"{type(d1).__name__}, {type(d2).__name__}"
                        )
                    first = cast(DeductionSystem, d1)
                    second = cast(DeductionSystem, d2)

                    def _composed_injector(inp, _d1=first, _d2=second):
                        # Run D1 to fixed point; lift each of its
                        # goal items (and their weights) into D2's
                        # axiom list. The implementation defers to
                        # ``D1.__call__`` so the composition picks
                        # up D1's tolerance / max_iterations / etc.
                        sub = _d1(inp)
                        d1_axioms = list(sub.goal_items)
                        # Then thread through D2's own axiom_injector,
                        # which may add additional D2-side axioms
                        # (lexicon entries, structural axioms, etc.).
                        d2_axioms = list(_d2.axiom_injector(inp))
                        return d1_axioms + d2_axioms

                    composed = second.with_(
                        mappable=first.mappable and second.mappable,
                        axiom_injector=_composed_injector,
                        modules={**first.modules, **second.modules},
                    )
                    return composed
                # Standard scalar / tensor builtins.
                if func_name in _TENSOR_BUILTINS:
                    args = [fn(env) for fn in arg_fns]
                    try:
                        return _TENSOR_BUILTINS[func_name](*args)
                    except TypeError as error:
                        raise CompileError(
                            f"builtin {func_name!r} does not accept "
                            f"{len(args)} argument(s): {error}"
                        ) from error
                if func_name == "cholesky_quad_form":
                    args = [fn(env) for fn in arg_fns]
                    # cholesky_quad_form is a tensor builtin; its
                    # operands are guaranteed to be tensors by the
                    # surface contract.  Narrow for the type
                    # checker without runtime cost.
                    L_flat = cast(torch.Tensor, args[0])
                    scale = cast(torch.Tensor, args[1])
                    K = scale.shape[-1]
                    L = L_flat.reshape(*L_flat.shape[:-1], K, K)
                    mask = torch.tril(torch.ones(K, K, device=L.device, dtype=L.dtype))
                    L = L * mask
                    R = L @ L.transpose(-1, -2)
                    D = scale.unsqueeze(-1) * torch.eye(
                        K, device=L.device, dtype=L.dtype
                    )
                    cov = D @ R @ D
                    return cov.reshape(*cov.shape[:-2], K * K)
                # User-defined callable (program, morphism, encoder,
                # decoder) injected via ``globals_``. A deterministic
                # program is a Dirac Kleisli arrow embedding Smooth
                # into Kleisli(Giry); calling it from an encoder body
                # composes the two Smooth pieces and stays in Smooth.
                globs_dict = globals_ or {}
                if func_name in globs_dict and func_name not in LET_INTERNAL_KEYS:
                    target = globs_dict[func_name]
                    if isinstance(target, LearnedFunction):
                        values = [fn(env) for fn in arg_fns]
                        drawn = _drawn_weights(target, env, func_name)
                        return target.apply_values(
                            *(torch.as_tensor(value) for value in values),
                            weights=drawn,
                        )
                    if callable(target):
                        args = [fn(env) for fn in arg_fns]
                        try:
                            return target(*args)
                        except TypeError as exc:
                            raise CompileError(
                                f"call to {func_name!r} failed: {exc}; "
                                f"check that argument count and types match "
                                f"the callee's signature"
                            ) from exc
                        except RuntimeError as exc:
                            # PyTorch tensor-shape errors surface as
                            # RuntimeError; re-raise with the call site
                            # named so the user knows which call broke.
                            raise CompileError(
                                f"call to {func_name!r} failed at runtime: {exc}"
                            ) from exc
                # Constructor mode: build a tuple ``(func_name, *args)``
                # only when ``func_name`` is in the user-declared
                # constructor set (passed via the deduction compiler's
                # internal let-expression environment).
                # The free term algebra over named constructor symbols
                # is thus fully under the user's control: no identifier
                # is silently treated as a constructor.
                constructors = globs_dict.get(LET_CONSTRUCTORS_KEY, frozenset())
                if func_name in constructors:
                    args = [fn(env) for fn in arg_fns]
                    if not args:
                        return atom_term(func_name)
                    return (func_name, *args)
                raise CompileError(
                    f"unknown function {func_name!r} in let expression; "
                    f"declare it as a constructor (e.g., in a deduction's "
                    f"`atoms` block) or use a registered builtin"
                )

            return _call
        if isinstance(node, LetExprFactor):
            # Multi-axis factor: build a finite-domain-indexed
            # tensor by evaluating the body once per tuple of index
            # values.  The dual of `let_index` (LetExprIndex): the
            # left adjoint of indexing in the indexed-family
            # category over FinSet.
            globs = globals_ or {}
            resolver = globs.get("__index_size__")
            if resolver is None:
                raise CompileError(
                    "factor expression compiled without an index-size "
                    "resolver in the let-expression globals; this is a "
                    "compiler integration bug — factor expressions must "
                    "be compiled through `_ProgramsMixin._compile_program`",
                    0,
                    0,
                )
            # Resolve each binder's index type to an integer
            # cardinality at compile time.  Duplicate binder names
            # within a single factor are rejected.
            sizes: list[int] = []
            binder_names: list[str] = []
            for b in node.binders:
                if b.var in binder_names:
                    raise CompileError(
                        f"factor binder name {b.var!r} repeated; each "
                        f"binder must bind a distinct identifier",
                        b.line,
                        b.col,
                    )
                binder_names.append(b.var)
                sizes.append(resolver(b.index))

            if node.cases:
                # Pattern-match form: single-binder, one body per
                # integer label, labels must cover {0, ..., size-1}.
                if len(node.binders) != 1:
                    raise CompileError(
                        f"factor pattern-match form requires exactly one "
                        f"binder; got {len(node.binders)}",
                        node.binders[0].line,
                        node.binders[0].col,
                    )
                size = sizes[0]
                seen_labels: dict[int, "LetFactorCase"] = {}
                for case in node.cases:
                    if not (0 <= case.label < size):
                        raise CompileError(
                            f"factor case label {case.label} out of range "
                            f"[0, {size}); index has cardinality {size}",
                            case.line,
                            case.col,
                        )
                    if case.label in seen_labels:
                        raise CompileError(
                            f"factor case label {case.label} appears more than once",
                            case.line,
                            case.col,
                        )
                    seen_labels[case.label] = case
                missing = sorted(set(range(size)) - set(seen_labels))
                if missing:
                    raise CompileError(
                        f"factor pattern-match must cover every index "
                        f"in [0, {size}); missing labels: {missing!r}",
                        node.binders[0].line,
                        node.binders[0].col,
                    )
                # Compile each case's value once.  Each compiled
                # function takes the current env plus the bound
                # index variable and returns a tensor; the runtime
                # body iterates labels 0..size-1 in order.
                case_fns = [
                    _ProgramsMixin._compile_let_expr(
                        seen_labels[i].value, globals_=globals_
                    )
                    for i in range(size)
                ]
                binder_var = node.binders[0].var

                def _eval_pattern(env: dict) -> LetValue:
                    """Evaluate each case at its label and lay the values out.

                    Parameters
                    ----------
                    env : dict
                        The environment the factor is evaluated in.

                    Returns
                    -------
                    LetValue
                        The tensor, or the nested lists, over the binder.
                    """
                    pieces = [
                        fn({**env, binder_var: torch.tensor(i)})
                        for i, fn in enumerate(case_fns)
                    ]
                    return _factor_value(pieces, (len(pieces),))

                return _eval_pattern

            # Uniform body form: a single body expression, evaluated
            # once per tuple of index values from the Cartesian
            # product of the binders.
            if node.body is None:
                raise CompileError(
                    "factor expression has neither a uniform body nor "
                    "a pattern-match block",
                    node.binders[0].line,
                    node.binders[0].col,
                )
            body_fn = _ProgramsMixin._compile_let_expr(node.body, globals_=globals_)
            # Closure-capture the binder names and sizes for the
            # runtime nested loop.
            local_binders = tuple(binder_names)
            local_sizes = tuple(sizes)

            def _eval_uniform(env: dict) -> LetValue:
                """Evaluate the body at each tuple of indices.

                Parameters
                ----------
                env : dict
                    The environment the factor is evaluated in.

                Returns
                -------
                LetValue
                    The tensor, or the nested lists, over the binders' axes.
                """
                # evaluate the body at each index tuple in lexicographic
                # order, then lay the values out over the binders' axes
                flat: list[LetValue] = []
                for tup in _cartesian_product(*(range(s) for s in local_sizes)):
                    extended = {
                        **env,
                        **{
                            name: torch.tensor(val)
                            for name, val in zip(local_binders, tup)
                        },
                    }
                    flat.append(body_fn(extended))
                return _factor_value(flat, local_sizes)

            return _eval_uniform
        if isinstance(node, LetExprIndex):
            # Indexed gather along the leading axis of the array.
            # Realises the Kleisli pullback ι^* v = v ∘ ι for a finite
            # index map ι : N → A and a plate variable v : A → B.
            arr_fn = _ProgramsMixin._compile_let_expr(node.array, globals_=globals_)
            idx_fns = [
                _ProgramsMixin._compile_let_expr(ix, globals_=globals_)
                for ix in node.indices
            ]

            def _index(env: dict) -> LetValue:
                arr = arr_fn(env)
                idx_tensors = [torch.as_tensor(fn(env)) for fn in idx_fns]
                while isinstance(arr, tuple):
                    # A record projection and an index of its tensor field
                    # can lower to a single gather. Consume just the static
                    # position of the field before reading its entries.
                    if not idx_tensors or idx_tensors[0].numel() != 1:
                        raise CompileError(
                            "a tuple component is selected by one integer"
                        )
                    arr = arr[int(idx_tensors.pop(0).reshape(()).item())]
                    if not idx_tensors:
                        return arr
                if isinstance(arr, list):
                    # a collection of items with no tensor form holds one
                    # nested list per axis, read one integer at a time
                    item: LetValue = arr
                    for position in idx_tensors:
                        if not isinstance(item, list) or position.numel() != 1:
                            raise CompileError(
                                "a collection of records, products, or text is "
                                "indexed by one integer per axis"
                            )
                        item = item[int(position.reshape(()).item())]
                    return item
                tensor = cast(torch.Tensor, arr)
                long_idx = tuple(
                    ix.to(torch.long) if ix.dtype != torch.long else ix
                    for ix in idx_tensors
                )
                return tensor[long_idx]

            return _index
        if isinstance(node, _CHECKED_FORMS):
            raise CompileError(
                f"`{let_expr_to_source(node)}` is evaluated from its checked type, "
                "which a step of a program has and this expression does not",
                node.line,
                node.col,
            )
        raise CompileError(f"unknown let expression node: {type(node).__name__}")

    def _compile_define(self, decl: DefineDecl) -> None:
        """Compile a ``define`` binding with optional where clause.

        The RHS is first classified by surface shape:

        * If it's an expression that denotes a transformation
          (bare reference to a registered trans singleton or
          define-bound trans, a constructor call against the
          transformation catalog, or ``t1 >>> t2``), the binding
          lands in `_transformations`.
        * Otherwise it's compiled as a morphism expression and
          lands in `_morphisms`.

        The two namespaces are disjoint: a name cannot be used as
        both a morphism and a transformation in the same module.
        Where-block entries compile first (innermost bindings feed
        the outer RHS) and are scoped to this binding: after the
        outer RHS compiles, the where-bound names are removed from
        the module namespaces. Each entry must itself be a
        `DefineDecl`.
        """
        where_names: list[str] = []
        for where_decl in decl.where:
            if not isinstance(where_decl, DefineDecl):
                raise CompileError(
                    f"define {decl.name!r}: where-block entries must be "
                    f"define bindings; got {type(where_decl).__name__}",
                    decl.line,
                    decl.col,
                )
            self._compile_define(where_decl)
            where_names.append(where_decl.name)
        if decl.name in self._morphisms or decl.name in self._transformations:
            raise CompileError(f"name {decl.name!r} already bound", decl.line, decl.col)
        if self._scans_marginalized_cell(decl.expr):
            # A marginalized chain is a draw of the program that samples
            # it, which compiles it; it has no morphism of its own.
            return
        try:
            if self._is_trans_expr(decl.expr):
                self._transformations[decl.name] = self._compile_trans_expr(decl.expr)
            else:
                self._morphisms[decl.name] = self._compile_expr(decl.expr)
        finally:
            for name in where_names:
                self._morphisms.pop(name, None)
                self._transformations.pop(name, None)

    def _scans_marginalized_cell(self, expr: Expr) -> bool:
        """Whether an expression names the cell of a marginalized chain.

        Parameters
        ----------
        expr : Expr
            A ``define``'s right-hand side.

        Returns
        -------
        bool
            ``True`` when the expression mentions a program that returns
            the latent it marginalizes, which only a scan drawn by a
            program runs; the expansion of that draw checks the form.
        """
        return bool(_expr_ident_names(expr) & chain_cells(self._module))

    def _is_trans_expr(self, expr) -> bool:
        """Return True iff ``expr`` denotes a transformation value.

        The classification is *purely structural* — based on the
        expression's surface shape — and is the criterion the
        define-binding logic uses to choose between the morphism and
        transformation namespaces.  An `ExprMorphismCall`
        whose callee is in `_trans_constructors` is a
        transformation; the same shape with a callee in
        `_contractions` is a morphism.
        """
        if isinstance(expr, ExprTransCompose):
            return True
        if isinstance(expr, ExprIdent):
            return (
                expr.name in self._trans_singletons
                or expr.name in self._transformations
                or expr.name in self._trans_constructors
            )
        if isinstance(expr, ExprMorphismCall):
            return expr.callee in self._trans_constructors
        return False


__all__ = []


def _rename_statics(
    statics: tuple[QiecStaticArgument, ...],
    type_subst: Mapping[str, ObjectExpr],
    morphisms: Mapping[str, str],
    step: DrawStep,
) -> tuple[QiecStaticArgument, ...]:
    """Substitute a program's static parameters into a draw's statics.

    The rule is the one every template application renames its body's
    statics by (`rename_template_statics`); a program instantiated here has
    object and morphism parameters, and no other static binder.

    Parameters
    ----------
    statics : tuple[QiecStaticArgument, ...]
        The draw's static arguments.
    type_subst : Mapping[str, ObjectExpr]
        The object each object parameter of the enclosing program takes.
    morphisms : Mapping[str, str]
        The declared morphism or program each morphism parameter takes.
    step : DrawStep
        The draw, for the location.

    Returns
    -------
    tuple[QiecStaticArgument, ...]
        The statics with every object and morphism parameter replaced by
        the declared name it takes.

    Raises
    ------
    CompileError
        If a parameter's object is not a declared name, which a static
        argument cannot spell.
    """
    if not statics:
        return statics
    objects: dict[str, str] = {}
    for name, target in type_subst.items():
        if not isinstance(target, TypeName):
            raise CompileError(
                f"object parameter {name!r} takes an object that is not a declared "
                "name, which the static arguments of a draw cannot spell",
                step.line,
                step.col,
            )
        objects[name] = target.name
    return rename_template_statics(
        statics, objects, morphisms, {}, line=step.line, col=step.col
    )
