"""The target plan of a program, derived from its checked kernel module.

A program is one named computation of the checked
[`QiecModule`][quivers.qiec.QiecModule], performing ``Random.sample`` and
``Score.add`` on the module's canonical instances, binding pure values,
and calling its marginalization helpers. A probabilistic-programming
target has statements for exactly those things: a draw, an observation,
a deterministic binding, a log-density increment, and an integration
scope. The plan pass reads the computation and recognizes each of them,
producing the [`IRProgram`][quivers.transpile.ir.IRProgram] body the
renderers consume: one [`IRSample`][quivers.transpile.ir.IRSample] per
``Random.sample`` request, one [`IRObserve`][quivers.transpile.ir.IRObserve]
per scored density at an observation, one
[`IRDeterministic`][quivers.transpile.ir.IRDeterministic] per pure binding,
one [`IRScore`][quivers.transpile.ir.IRScore] per other weight, and one
[`IRMarginalize`][quivers.transpile.ir.IRMarginalize] per helper call whose
answer is scored. The plan's inputs are the entry point's parameters,
typed by the module and constrained by how the body reads them.

The pass reads the source declarations only for what the module does
not carry: object cardinalities and bounds, the morphism a site draws
through (which fixes a class-index draw's alphabet and a structured
family's wire form), and the option blocks of structured families. A
construct the target vocabulary has no statement for, a call of a
deduction or a recurrence, is reported with the kind of the request or
call the plan cannot place, so a renderer never receives a body with a
hole in it.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from math import isfinite
from functools import cached_property
from typing import cast

from torch.distributions import Distribution

from quivers.dsl.modules.elaborate import name_writer
from quivers.dsl.ast_nodes.module import Spellings
from quivers.dsl.ast_nodes import (
    Expr,
    LetStep,
    MarginalizeStep,
    Module,
    ObserveStep,
    ProgramDecl,
    ProgramStep,
    SampleStep,
    TypeName,
)
from quivers.dsl.ast_nodes.let_expressions import (
    LetExprBinOp,
    LetExprCall,
    LetExprFactor,
    LetExprIndex,
    LetExprLiteral,
    LetExprNode,
    LetExprString,
    LetExprVar,
    LetFactorBinder,
    LetFactorCase,
)
from quivers.dsl.let_expr_traversal import let_expr_children
from quivers.transpile._resolve import build_let_table, build_morphism_table
from quivers.transpile._python_calls import PYTHON_TARGETS, python_call_renderable
from quivers.qiec import QiecModule, validate_module
from quivers.qiec.discharge import DischargedModule, discharge_module
from quivers.qiec.holes import hole_sites
from quivers.qiec._models import QiecModel
from quivers.qiec.effects import EffectRequest
from quivers.qiec.module import (
    NamedComputation,
    instance_names,
    program_computations,
)
from quivers.qiec.programs import ProgramEntry, ProgramParameter
from quivers.qiec.terms import (
    AffineMap,
    Bind,
    BijectorValue,
    Call,
    CallAddress,
    Comprehension,
    Computation,
    DistributionValue,
    Gather,
    Handle,
    HandlerReturnAddress,
    InstanceAddress,
    KernelMatrix,
    LetBinding,
    LetValue,
    LiteralValue,
    Local,
    LogDensity,
    NewInstance,
    Perform,
    PlateAxis,
    PlateShape,
    PrimitiveApplication,
    Projection,
    Return,
    SegmentSum,
    SiteValue,
    TableMap,
    TensorKernel,
    TensorValue,
    TupleValue,
    Value,
    WithTraceAddresses,
    Var,
    WeightSum,
)
from quivers.dsl._codomain_readings import observed_through_reading
from quivers.dsl.program_elaboration import (
    GAP_CODE,
    LEARNED_KERNEL_FAMILIES,
    MARGINAL_HANDLERS,
    marginal_helper_name,
)
from quivers.dsl.latent_weights import expand_latent_weights
from quivers.dsl.ast_nodes.theories import THEORY_STATEMENT_TYPES
from quivers.dsl.semirings import SemiringError, check_instance, declared_instances
from quivers.dsl.theories import TheoryError, TheoryLayer
from quivers.dsl.structure_terms import (
    module_structure_layer,
    structured_module,
)
from quivers.qiec.closed_kernels import closed_kernel_literals
from quivers.qiec.complex_laws import ComplexLawError, real_constructions
from quivers.qiec.complex_pairs import ComplexPairError, real_pairs
from quivers.qiec.elimination import (
    EliminationError,
    annotated_type,
    first_order_module,
    free_locals,
    nodes,
    rewrite,
)
from quivers.dsl.qiec_lowering import (
    QiecDiagnosticError,
    has_qiec_surface,
    lower_qvr_to_qiec,
)
from quivers.qiec.axes import product_components
from quivers.qiec.canonical import sampled_element, tensor_shape, tensor_type
from quivers.qiec.families import FAMILIES, GAUSSIAN_PROCESS_JITTER, DistributionFamily
from quivers.qiec.kernels import TENSOR_KERNELS
from quivers.qiec.tensor_kernels import KernelNative
from quivers.qiec.types import (
    INT,
    NAT,
    REAL,
    IndexLiteral,
    IndexTerm,
    IndexVariable,
    RecordType,
    StaticArgument,
    TypeExpr,
)
import didactic.api as dx

from quivers.transpile._native_laws import native_pushforward_law
from quivers.transpile._api import UnsupportedConstruct
from quivers.transpile._declared_draws import (
    BASE_LAWS,
    declared_family,
    declared_log_density,
    native_declared_law,
)
from quivers.transpile._pushforwards import (
    LinkMaps,
    apply,
    chain_forward,
    chain_inverse,
    link_maps,
    positions,
    pushforward_parts,
    reads_axes,
)
from quivers.qiec.declared_families import DeclaredFamily
from quivers.transpile._builtin_spellings import FINITE_POSITION, KEYWORD_CALL_TARGETS
from quivers.transpile.element_inputs import ElementLeaf, element_leaves
from quivers.transpile.qiec_ir import (
    capabilities_for_target,
    host_runtime_capability_diagnostics,
    outcome_target_scope,
)
from quivers.transpile._expand_composites import expand_composite_lets
from quivers.transpile._stan_measures import lower_normalized_interval
from quivers.transpile.family_meta import (
    FAMILY_META,
    FamilyMeta,
    class_index_outcome,
    marginalize_support,
)
from quivers.transpile.ir import (
    CSInterval,
    CSInteger,
    CSIntegerInterval,
    CSNonnegativeInteger,
    CSPositive,
    CSPositiveDefinite,
    CSReal,
    ConstraintSpec,
    Dim,
    DimDynamic,
    DimStatic,
    IRArg,
    IRArgBroadcast,
    IRArgFamilyRef,
    IRArgKernel,
    IRArgList,
    IRArgMatrix,
    IRArgNumber,
    IRArgRef,
    IRCall,
    IRDataInput,
    IRDeterministic,
    IRMarginalize,
    IRNativeLaw,
    IRNode,
    IRObserve,
    IRQiecValueExpr,
    IRProgram,
    IRReturn,
    IRSample,
    IRScore,
    LetAffineSource,
    LetExprAffineMap,
    Plate,
    StructuredDataArg,
    StructuredKernelArg,
    StructuredZeroVectorArg,
    from_constraint,
)
from quivers.transpile.lower import (
    _DATA_CONSTRAINT_FACTORY,
    _LowerCtx,
    _apply_declared_bounds,
    _arg_names_for,
    _codomain_alphabet,
    _wrap_for_constraint,
    axis_shape,
    _floor_expr,
    _resolve_arg_constraints,
    _resolve_support,
    _retarget_alphabet_arg,
    object_shapes,
    pick_program,
    scalar_carrier_constraint,
)
from quivers.transpile.qiec_ir import (
    IRQiecId,
    IRQiecModule,
    IRQiecStatic,
    _convert,
    lower_qiec_ir,
    project_for_target,
)
from quivers.transpile._law_resolution import resolve_laws
from quivers.transpile._pure_calls import (
    NATIVE_LOOP_TARGETS,
    _VALUE_TYPES,
    _TRANSPARENT,
    _LetFloater,
    _expression,
    _local_names,
    Callees,
    pure_call_bindings,
)
from quivers.qiec.names import (
    MODULE_SEPARATOR,
    TARGET_DRAW_SEPARATOR,
    TARGET_ESCAPE,
    split_module,
    target_identifier,
)


#: The targets that declare the range of an input with the input.
_DECLARED_RANGE_TARGETS: frozenset[str] = frozenset({"stan"})

#: The targets whose inputs are scalars and arrays of one carrier, which hold
#: no product.
_SINGLE_CARRIER_TARGETS: frozenset[str] = frozenset({"bugs", "jags", "stan"})


def _fresh_local(stem: str, taken: set[str]) -> str:
    """A name no binding has, recorded as taken.

    Parameters
    ----------
    stem : str
        The name wanted.
    taken : set[str]
        The names in use, extended in place.

    Returns
    -------
    str
        The stem, or the stem with underscores after it.
    """
    name = stem
    while name in taken:
        name += "_"
    taken.add(name)
    return name


class _TargetPreparation:
    """Retain one checked source and its projection within a target request.

    The projection and the discharged module are constructed here, never
    given by a caller. Both capability analysis and planning thus read the same
    checked module, while a separate request or revised source owns a separate
    preparation.

    Parameters
    ----------
    module : QiecModule
        The checked module corresponding to ``source``.
    source : Module
        The original parsed source, retained by identity for this request.
    target : str
        The selected target.
    """

    def __init__(
        self,
        module: QiecModule,
        source: Module,
        target: str,
        *,
        selected: str | None = None,
    ) -> None:
        self.checked = lower_qiec_ir(module)
        self.source = source
        self.target = target
        self.selected = selected
        self._projection: IRQiecModule | None = None

    @cached_property
    def module(self) -> QiecModule:
        """The checked source specialized for this target."""
        module = self.checked.module
        module = _select_outcome_scope(module, self.source, self.selected)
        first_order = _first_order(module, self.target)
        specialized = _target_core(resolve_laws(first_order), self.target)
        if specialized is module or specialized == module:
            return module
        validate_module(specialized)
        return specialized

    @cached_property
    def discharged(self) -> DischargedModule:
        """The module after checked handler discharge."""
        return discharge_module(self.module)

    @property
    def projection(self) -> IRQiecModule:
        """The target's structural projection of this request's module.

        Returns
        -------
        IRQiecModule
            The module as the target reads it, projected at most once
            during this preparation.
        """
        if self._projection is None:
            self._projection = project_for_target(
                self.module, self.discharged, self.target
            )
        return self._projection

    def checked_program_plan(self) -> IRProgram | None:
        """Derive the selected program's plan from this request's source.

        Returns
        -------
        IRProgram | None
            The plan, or ``None`` when the source declares no program.

        Raises
        ------
        UnsupportedConstruct
            If the program records an elaboration gap or cannot be planned.
        """
        if not any(
            isinstance(statement, ProgramDecl) for statement in self.source.statements
        ):
            return None
        if self.checked.module.gap:
            kind = self.checked.module.gap.partition("; ")[0]
            raise UnsupportedConstruct(f"qvr-{self.target}", [kind])
        expanded = expand_composite_lets(self.source, target=self.target)
        program = pick_program(expanded)
        return _Planner(self, expanded).plan(program)


class _Planner:
    """Derive one program's plan from the checked module.

    Parameters
    ----------
    preparation : _TargetPreparation
        The request's checked module, target, and owned projection.
    source : Module
        The expanded source, read for object cardinalities and bounds,
        morphism declarations, and the morphism each site draws
        through.
    """

    def __init__(self, preparation: _TargetPreparation, source: Module) -> None:
        self.preparation = preparation
        self.module = module = preparation.module
        self.source = source
        self.target = preparation.target
        self.computations = {item.name: item for item in module.computations}
        # Read off the source module: a target's own module holds an element
        # as its position and no longer says of which type.
        self.source_module = preparation.checked.module
        self.families: dict[str, DistributionFamily] = {
            **FAMILIES,
            **{item.name: item for item in module.distribution_families},
        }
        self.callees = Callees(preparation.discharged, module)
        self.entries = {entry.name: entry for entry in module.entries}
        # The programs and the helpers elaboration made for them: a target
        # renders these from a program's plan and carries none of them as a
        # function of its own.
        self.program_computations = program_computations(module)
        shapes = object_shapes(source)
        self.cards = {
            name: shape.extent
            for name, shape in shapes.items()
            if shape.extent is not None
        }
        self.morphisms = build_morphism_table(source)
        self.lets: dict[str, Expr] = build_let_table(source)
        self.shapes = shapes
        self.sentinel_cache: dict[tuple[str, tuple[str, ...]], Distribution] = {}
        self.marginal_names = {
            computation.name
            for computation in module.computations
            if _is_marginal_helper(computation)
        }

    # ------------------------------------------------------------------
    # entry

    def plan(self, program: ProgramDecl) -> IRProgram:
        """The plan of one program.

        Parameters
        ----------
        program : ProgramDecl
            The program's source declaration, which the expanded
            module's steps and the plan's name are read from.

        Returns
        -------
        IRProgram
            The plan: the entry point's inputs, the body derived from
            its computation, the object cardinalities, and the module.

        Raises
        ------
        UnsupportedConstruct
            If the module records no entry for the program, or the
            body performs a request or call the target vocabulary has
            no statement for.
        """
        entry = self.entries.get(program.name)
        computation = self.computations.get(program.name)
        if entry is None or computation is None:
            raise UnsupportedConstruct(
                f"qvr-{self.target}",
                [f"program:unelaborated:{program.name}"],
            )
        ctx = _LowerCtx(
            morphisms=self.morphisms,
            lets=self.lets,
            cards=dict(self.cards),
            family_set=frozenset(FAMILY_META),
            sentinel_cache=self.sentinel_cache,
            program=program,
            real_widths={
                name: shape.real_width
                for name, shape in self.shapes.items()
                if shape.real_width is not None
            },
            bounds={
                name: shape.bounds
                for name, shape in self.shapes.items()
                if shape.bounds.is_bounded
            },
            shapes=self.shapes,
        )
        walk = _ProgramWalk(self, entry, computation, program, ctx)
        body = walk.body()
        inputs = walk.inputs(body)
        body = (*walk.position_checks(inputs), *body)
        spelled = tuple(_spelled(item, self.target) for item in body)
        return IRProgram(
            name=program.name,
            inputs=tuple(_spelled(item, self.target) for item in inputs),
            body=spelled,
            module=self.preparation.projection,
            checked_qiec=self.preparation.checked.to_data(),
            cards={
                **_literal_extents(spelled),
                **{
                    (
                        target_name(name, target=self.target)
                        if self.target == "stan" and _stan_needs_escaping(name)
                        else name
                    ): extent
                    for name, extent in self.cards.items()
                },
            },
        )


class _ProgramWalk:
    """The derivation of one program's body and inputs.

    Parameters
    ----------
    planner : _Planner
        The planner, holding the module and the declaration tables.
    entry : ProgramEntry
        The program's entry point.
    computation : NamedComputation
        The program's computation.
    program : ProgramDecl
        The program's expanded source declaration.
    ctx : _LowerCtx
        The support tables the constraints are resolved against.
    """

    def __init__(
        self,
        planner: _Planner,
        entry: ProgramEntry,
        computation: NamedComputation,
        program: ProgramDecl,
        ctx: _LowerCtx,
    ) -> None:
        self.planner = planner
        self.entry = entry
        self.computation = computation
        self.program = program
        self.ctx = ctx
        self.site_steps: dict[str, SampleStep | ObserveStep | MarginalizeStep] = {}
        _collect_site_steps(program.draws, self.site_steps)
        from quivers._observation import EVENT_OPTIONS

        for step in self.site_steps.values():
            if isinstance(step, ObserveStep) and any(
                option.key in EVENT_OPTIONS for option in step.options
            ):
                raise UnsupportedConstruct(
                    f"qvr-{planner.target}",
                    [f"qiec:recorded-event-observe:{program.name}"],
                )
        self.factor_axes: dict[str, tuple[str, ...]] = {}
        _collect_factor_axes(program.draws, self.factor_axes)
        self.observed: dict[str, IRObserve] = {}
        self.observed_families = {
            site.name: site.family for site in entry.sites if site.kind == "observe"
        }
        self.structured_inputs: dict[str, tuple[ConstraintSpec, Plate]] = {}
        self.param_map_inputs: dict[str, Plate] = {}
        self.positions: dict[str, tuple[ElementLeaf, ...]] = element_leaves(
            planner.source_module, entry.name
        )
        self.bound_plates = ctx.bound_plates
        self.head_nodes: list[IRNode] = []
        self.axes: dict[str, tuple[str, ...]] = {
            parameter.name: parameter.axes for parameter in entry.parameters
        }
        self.data_parameters: dict[str, ProgramParameter] = {
            parameter.name: parameter
            for parameter in entry.parameters
            if parameter.role == "data"
        }
        self.local_types: dict[str, TypeExpr] = {}
        self.via: str | None = None
        # The components of every local bound to a tuple of bindings,
        # which the plan holds as the bindings themselves.
        self.tuples: dict[str, tuple[Value, ...]] = {}
        # Stan has no distribution object. A pure local construction is
        # substituted into its observations and mass queries before planning.
        self.measures: dict[str, DistributionValue] = {}
        self.floater = _LetFloater(
            _local_names(computation.body)
            | {parameter.name for parameter in computation.parameters}
            | set(self.site_steps),
            unroll_loops=planner.target not in NATIVE_LOOP_TARGETS,
        )

    # ------------------------------------------------------------------
    # body

    def body(self) -> tuple[IRNode, ...]:
        """The plan's body.

        Returns
        -------
        tuple[IRNode, ...]
            One node per statement the computation performs, in order.
        """
        return tuple(self._nodes(self.computation.body))

    def _nodes(self, computation: Computation) -> Iterator[IRNode]:
        """The nodes of a computation, one per bound statement.

        Parameters
        ----------
        computation : Computation
            A chain of binds ending in a return.

        Yields
        ------
        IRNode
            The statements in order.

        Raises
        ------
        UnsupportedConstruct
            If a computation form is not a statement of the target
            vocabulary.
        """
        node: Computation = computation
        pending_marginal: dict[str, IRMarginalize] = {}
        emitted: list[IRNode] = []
        while isinstance(node, Bind):
            first = node.first
            if isinstance(first, CallAddress | InstanceAddress | HandlerReturnAddress):
                node = node.then
                continue
            while isinstance(first, WithTraceAddresses):
                first = first.body
            if isinstance(first, Bind):
                # ``traverse`` and other finite sequencing forms elaborate to
                # a computation in the first position of the source binding.
                # Associate that nested bind into the surrounding chain before
                # recognizing target statements. This is the monad
                # associativity law; the inner local cannot occur in the
                # outer continuation, so extending its lexical scope here is
                # capture-free.
                node = Bind(
                    binder=first.binder,
                    first=first.first,
                    then=Bind(binder=node.binder, first=first.then, then=node.then),
                )
                continue
            binder = node.binder
            shared, first = self.floater.computation(first)
            for binding in shared:
                self.local_types[binding.binder.name] = binding.binder.type
                emitted.extend(self._deterministic(binding.binder, binding.value))
            self.local_types[binder.name] = binder.type
            if isinstance(first, Perform):
                request = first.request
                if request.effect.name == "Random":
                    emitted.extend(self._sample(request, binder))
                elif request.effect.name == "Score":
                    emitted.extend(
                        self._score(request, binder, pending_marginal, emitted)
                    )
                else:
                    raise UnsupportedConstruct(
                        f"qvr-{self.planner.target}",
                        [f"qiec:effect:{request.effect.name}:{self.program.name}"],
                    )
            elif isinstance(first, Return):
                emitted.extend(self._deterministic(binder, first.value))
            elif isinstance(first, Call):
                if first.name in self.planner.marginal_names:
                    pending_marginal[binder.name] = self._marginalize(first)
                    emitted.extend(self._flush_heads())
                else:
                    emitted.extend(self._call(binder, first))
            else:
                raise UnsupportedConstruct(
                    f"qvr-{self.planner.target}",
                    [f"qiec:computation:{type(first).__name__}:{self.program.name}"],
                )
            node = node.then
        if isinstance(node, Return):
            names = _returned_names(node.value)
            if names is not None:
                emitted.extend(self._returned_components(names))
                emitted.append(IRReturn(names=self._component_names(names)))
                yield from emitted
                return
        raise UnsupportedConstruct(
            f"qvr-{self.planner.target}",
            [f"qiec:computation:{type(node).__name__}:{self.program.name}"],
        )

    # ------------------------------------------------------------------
    # draws

    def _sample(self, request: EffectRequest, binder: Local) -> Iterator[IRNode]:
        """The node of a ``Random.sample`` request.

        Parameters
        ----------
        request : EffectRequest
            The request, carrying the site and its sampleable.
        binder : Local
            The local the draw binds.

        Yields
        ------
        IRNode
            The head bindings of a parameter map, then the sample.
        """
        site, distribution = _site_and_distribution(
            request, self.planner.target, resolve=self._resolved
        )
        yield from self._sample_law(distribution, site.label, binder)

    def _sample_law(
        self, distribution: DistributionValue, name: str, binder: Local
    ) -> Iterator[IRNode]:
        """The nodes of a draw from a law.

        Parameters
        ----------
        distribution : DistributionValue
            The law.
        name : str
            The site.
        binder : Local
            The local the draw binds.

        Yields
        ------
        IRNode
            The head bindings of a parameter map, then the draw.
        """
        declared = declared_family(self.planner.module, distribution.name)
        if declared is not None:
            if self.planner.target in {"pymc", "stan"}:
                yield from self._native_declared_site(
                    declared, distribution, name, binder
                )
            else:
                yield from self._declared_sample(declared, distribution, name, binder)
            return
        parts = pushforward_parts(distribution, self.planner.families)
        if parts is not None:
            if self.planner.target in {"pymc", "stan"}:
                yield from self._native_pushforward_site(
                    *parts, distribution, name, binder
                )
            else:
                yield from self._pushforward_sample(*parts, distribution, name, binder)
            return
        family, args, arg_names, plate, constraint = self._distribution(
            distribution, name
        )
        yield from self._flush_heads()
        node = IRSample(
            name=name,
            family=family,
            args=args,
            arg_names=arg_names,
            constraint=constraint,
            plate=plate,
        )
        self.bound_plates[name] = plate
        self.ctx.bound_kinds[name] = "sample"
        self.axes[name] = _dim_names(plate)
        if binder.name != name:
            self.bound_plates[binder.name] = plate
            self.axes[binder.name] = self.axes[name]
        yield node

    def _total(self, value: Value, point: TypeExpr, event_rank: int) -> LetExprNode:
        """A pointwise log density summed over the positions of its point.

        Parameters
        ----------
        value : Value
            The log density, pointwise over the point's axes beyond its
            trailing ``event_rank`` ones.
        point : TypeExpr
            The type of the point scored.
        event_rank : int
            The number of trailing axes one value of the law has.

        Returns
        -------
        LetExprNode
            The total: the density itself at one value, its sum over the
            positions where it carries the point's axes, and its product
            with their number where it reads no axes and so is the same at
            each.

        Raises
        ------
        UnsupportedConstruct
            If the point holds several values of a law with axes, which a
            pointwise expression cannot score one value at a time.
        """
        split = tensor_shape(point)
        batch = (len(split[1]) if split is not None else 0) - event_rank
        expression = self._expr(value)
        if batch == 0:
            return expression
        if event_rank:
            raise UnsupportedConstruct(
                f"qvr-{self.planner.target}", ["declared-law:batched-event"]
            )
        if reads_axes(value):
            return LetExprCall(func="sum", args=(expression,))
        return LetExprBinOp(
            op="*",
            left=expression,
            right=LetExprLiteral(
                value=positions(point, self.planner.cards, self.planner.target),
                integral=True,
            ),
        )

    def _native_declared_site(
        self,
        declared: DeclaredFamily,
        distribution: DistributionValue,
        name: str,
        binder: Local | None,
    ) -> Iterator[IRNode]:
        """Keep a declared law intact for a target with native callbacks.

        Parameters
        ----------
        declared : DeclaredFamily
            The declaration that defines the law.
        distribution : DistributionValue
            The law's actual arguments and plate.
        name : str
            The sampled or observed name.
        binder : Local | None
            The local a latent binds, or no binder for an observation.

        Yields
        ------
        IRNode
            The argument bindings and the complete law at the site.
        """
        law = native_declared_law(
            self.planner.preparation.projection, declared, self.planner.target
        )
        yield from self._native_site(
            law,
            distribution,
            name,
            binder,
            dict(distribution.arguments),
            declared.contract.parameter_names,
        )

    def _native_pushforward_site(
        self,
        base: DistributionValue,
        links: tuple[BijectorValue, ...],
        distribution: DistributionValue,
        name: str,
        binder: Local | None,
    ) -> Iterator[IRNode]:
        """Keep the forward map and exact change of variables of a law.

        Parameters
        ----------
        base : DistributionValue
            The base law.
        links : tuple[BijectorValue, ...]
            Its chain of bijections, in forward order.
        distribution : DistributionValue
            The construction of the outer law.
        name : str
            The sampled or observed site.
        binder : Local | None
            The local a latent binds, or no binder for an observation.

        Yields
        ------
        IRNode
            The argument bindings and target-native site.
        """
        planned = native_pushforward_law(
            self.planner.module,
            self.planner.families,
            base,
            links,
            distribution,
            self.floater.fresh(f"{name}_law"),
            self.floater,
            self.planner.callees,
            self.planner.target,
        )
        names = tuple(f"parameter_{index}" for index in range(len(planned.arguments)))
        yield from self._native_site(
            planned.law,
            distribution,
            name,
            binder,
            dict(zip(names, planned.arguments, strict=True)),
            names,
        )

    def _native_site(
        self,
        law: IRNativeLaw,
        distribution: DistributionValue,
        name: str,
        binder: Local | None,
        parameters: Mapping[str, Value],
        names: tuple[str, ...],
    ) -> Iterator[IRNode]:
        """Bind arguments and retain a checked law at its target site.

        Parameters
        ----------
        law : IRNativeLaw
            Checked density, sampler and intrinsic parameter ranks.
        distribution : DistributionValue
            The outer QIEC construction, which fixes the plate.
        name : str
            The sampled or observed name.
        binder : Local | None
            The local a latent binds, or no binder for an observation.
        parameters : Mapping[str, Value]
            The values the helper receives.
        names : tuple[str, ...]
            The argument order.

        Yields
        ------
        IRNode
            The argument bindings followed by the target-native site.
        """
        explicit = tuple(_axis_dim(axis) for axis in distribution.plate.event)
        event_rank = law.event_rank
        promoted = len(explicit) - event_rank
        event = explicit[promoted:] if promoted >= 0 else explicit
        if len(event) != event_rank:
            element = sampled_element(distribution.result_type)
            if element is not None:
                event = _typed_dims(element, ())[-event_rank:]
        plate = self._broadcast_axes(
            Plate(
                event_dims=event,
                batch_dims=(
                    *(_axis_dim(axis) for axis in distribution.plate.batch),
                    *explicit[: max(promoted, 0)],
                ),
            ),
            distribution,
        )
        args = tuple(
            self._arg(parameters[head], name, head, plate, "") for head in names
        )
        yield from self._flush_heads()
        if binder is None:
            yield IRObserve(
                name=name,
                family=distribution.name,
                args=args,
                arg_names=names,
                constraint=law.support,
                plate=plate,
                via=None,
                native_law=law,
            )
            return
        self.bound_plates[name] = plate
        self.ctx.bound_kinds[name] = "sample"
        self.axes[name] = _dim_names(plate)
        if binder.name != name:
            self.bound_plates[binder.name] = plate
            self.axes[binder.name] = self.axes[name]
        yield IRSample(
            name=name,
            family=distribution.name,
            args=args,
            arg_names=names,
            constraint=law.support,
            plate=plate,
            native_law=law,
        )

    def _declared_sample(
        self,
        declared: DeclaredFamily,
        distribution: DistributionValue,
        name: str,
        binder: Local,
    ) -> Iterator[IRNode]:
        """A latent draw from a declared family: a base draw and a score.

        The draw is from the base law of the declared support, and the
        score adds the declared log density less the base law's, so the
        joint density at the draw is the declared one.

        Parameters
        ----------
        declared : DeclaredFamily
            The declaration.
        distribution : DistributionValue
            The construction drawn from.
        name : str
            The site.
        binder : Local
            The local the draw binds.

        Yields
        ------
        IRNode
            The head bindings, the base draw, and the score.

        Raises
        ------
        UnsupportedConstruct
            If the declared support has no base law, or the family's
            values have axes.
        """
        base = BASE_LAWS.get(declared.contract.support)
        if base is None or declared.contract.event_rank:
            raise UnsupportedConstruct(
                f"qvr-{self.planner.target}",
                [
                    f"declared-law:latent:{declared.name}:"
                    f"{declared.contract.support}:{declared.contract.event_rank}"
                ],
            )
        drawn = distribution.with_(
            family=FAMILIES[base.family].id,
            name=base.family,
            arguments=tuple(
                (parameter, LiteralValue(value=number, type=REAL))
                for parameter, number in base.arguments
            ),
        )
        yield from self._sample_law(drawn, name, binder)
        point = Var(local=binder)
        density = declared_log_density(
            self.planner.module,
            declared,
            distribution,
            point,
            self.floater,
            self.planner.callees,
            self.planner.target,
        )
        yield IRScore(
            name=self.floater.fresh(f"{name}_declared"),
            expr=self._total(
                apply("sub_real", density, base.log_density(point)), binder.type, 0
            ),
        )

    def _chain(self, links: tuple[BijectorValue, ...]) -> tuple[LinkMaps, ...]:
        """The maps of a bijection chain.

        Parameters
        ----------
        links : tuple[BijectorValue, ...]
            The bijections in the order they apply.

        Returns
        -------
        tuple[LinkMaps, ...]
            Their maps.
        """
        return tuple(
            link_maps(
                self.planner.module,
                link,
                self.floater,
                self.planner.callees,
                self.planner.target,
            )
            for link in links
        )

    def _pushforward_sample(
        self,
        base: DistributionValue,
        links: tuple[BijectorValue, ...],
        distribution: DistributionValue,
        name: str,
        binder: Local,
    ) -> Iterator[IRNode]:
        """A latent draw from a pushforward: a base draw and its image.

        Parameters
        ----------
        base : DistributionValue
            The base law.
        links : tuple[BijectorValue, ...]
            The bijections in the order they apply.
        distribution : DistributionValue
            The pushforward, whose positions the base draw takes.
        name : str
            The site, which the image binds.
        binder : Local
            The local the draw binds.

        Yields
        ------
        IRNode
            The base draw under a site of its own, then the image.
        """
        chain = self._chain(links)
        drawn = Local(name=self.floater.fresh(f"{name}_base"), type=binder.type)
        self.local_types[drawn.name] = drawn.type
        yield from self._sample_law(_positioned(base, distribution), drawn.name, drawn)
        yield from self._deterministic(
            Local(name=name, type=binder.type), chain_forward(chain, Var(local=drawn))
        )

    def _observe_law(
        self, sampleable: Value, value: Var, binder: Local, via: str | None
    ) -> Iterator[IRNode] | None:
        """The nodes of an observation of a value under a law.

        Parameters
        ----------
        sampleable : Value
            The law, resolved.
        value : Var
            The value observed.
        binder : Local
            The local the unit answer binds.
        via : str | None
            The index map the observation reads its rows through.

        Returns
        -------
        Iterator[IRNode] | None
            The nodes; ``None`` when the law is not a family construction,
            so the observation is scored as a weight.

        Raises
        ------
        UnsupportedConstruct
            If a declared or pushed-forward law is observed through an
            index map.
        """
        if not isinstance(sampleable, DistributionValue):
            return None
        declared = declared_family(self.planner.module, sampleable.name)
        parts = pushforward_parts(sampleable, self.planner.families)
        if (declared is not None or parts is not None) and via is not None:
            raise UnsupportedConstruct(
                f"qvr-{self.planner.target}",
                [f"declared-law:index-map:{sampleable.name}"],
            )
        if declared is not None:
            if self.planner.target in {"pymc", "stan"}:
                return self._native_declared_site(
                    declared, sampleable, value.local.name, None
                )
            return self._declared_observation(declared, sampleable, value, binder)
        if parts is not None:
            if self.planner.target in {"pymc", "stan"}:
                return self._native_pushforward_site(
                    *parts, sampleable, value.local.name, None
                )
            return self._pushforward_observation(*parts, sampleable, value, binder)
        return self._family_observation(sampleable, value, via)

    def _declared_observation(
        self,
        declared: DeclaredFamily,
        distribution: DistributionValue,
        value: Var,
        binder: Local,
    ) -> Iterator[IRNode]:
        """An observation under a declared family: a score of its density.

        Parameters
        ----------
        declared : DeclaredFamily
            The declaration.
        distribution : DistributionValue
            The construction.
        value : Var
            The value observed.
        binder : Local
            The local the unit answer binds.

        Yields
        ------
        IRNode
            The head bindings, then the score.
        """
        density = declared_log_density(
            self.planner.module,
            declared,
            distribution,
            value,
            self.floater,
            self.planner.callees,
            self.planner.target,
        )
        expression = self._total(
            density, value.local.type, declared.contract.event_rank
        )
        yield from self._flush_heads()
        yield IRScore(name=binder.name, expr=expression)

    def _pushforward_observation(
        self,
        base: DistributionValue,
        links: tuple[BijectorValue, ...],
        distribution: DistributionValue,
        value: Var,
        binder: Local,
    ) -> Iterator[IRNode]:
        """An observation under a pushforward, pulled back to its base law.

        The value's preimage is bound and observed under the base law, and
        the log absolute Jacobian determinant of the inverse at the value
        is scored, so the total is the pushforward's density at the value.

        Parameters
        ----------
        base : DistributionValue
            The base law.
        links : tuple[BijectorValue, ...]
            The bijections in the order they apply.
        distribution : DistributionValue
            The pushforward, whose positions the base observation takes.
        value : Var
            The value observed.
        binder : Local
            The local the unit answer binds.

        Yields
        ------
        IRNode
            The preimage, its observation, and the Jacobian score.

        Raises
        ------
        UnsupportedConstruct
            If the base law is not a family construction.
        """
        preimage, log_det = chain_inverse(self._chain(links), value)
        pulled = Local(
            name=self.floater.fresh(f"{value.local.name}_base"), type=value.local.type
        )
        self.local_types[pulled.name] = pulled.type
        yield from self._deterministic(pulled, preimage)
        nodes = self._observe_law(
            _positioned(base, distribution), Var(local=pulled), binder, None
        )
        if nodes is None:
            raise UnsupportedConstruct(
                f"qvr-{self.planner.target}",
                [f"pushforward:base:{distribution.name}"],
            )
        yield from nodes
        yield IRScore(
            name=self.floater.fresh(f"{value.local.name}_jacobian"),
            expr=self._total(log_det, value.local.type, 0),
        )

    def _family_observation(
        self, sampleable: DistributionValue, value: Var, via: str | None
    ) -> Iterator[IRNode]:
        """An observation under a registered family.

        Parameters
        ----------
        sampleable : DistributionValue
            The construction.
        value : Var
            The value observed.
        via : str | None
            The index map the observation reads its rows through.

        Yields
        ------
        IRNode
            The head bindings, then the observation.
        """
        observation = value.local.name
        family, args, arg_names, plate, constraint = self._distribution(
            sampleable, observation, via=via
        )
        yield from self._flush_heads()
        node = IRObserve(
            name=observation,
            family=family,
            args=args,
            arg_names=arg_names,
            constraint=constraint,
            plate=plate,
            via=via,
        )
        self.observed[observation] = node
        self.bound_plates[observation] = plate
        yield node

    def _score(
        self,
        request: EffectRequest,
        binder: Local,
        pending_marginal: dict[str, IRMarginalize],
        emitted: list[IRNode],
    ) -> Iterator[IRNode]:
        """The node of a ``Score.add`` request.

        Parameters
        ----------
        request : EffectRequest
            The request, carrying the weight added.
        binder : Local
            The local the unit answer binds.
        pending_marginal : dict[str, IRMarginalize]
            The marginalization helpers called so far, by the local
            their answer is bound to.
        emitted : list[IRNode]
            The nodes emitted so far, whose last binding a score of
            that binding's value absorbs: ``score p = e`` is one
            statement binding ``p`` and adding it.

        Yields
        ------
        IRNode
            An observation, a marginalization scope, or a score.
        """
        (weight,) = request.arguments
        scored = weight
        if isinstance(scored, PrimitiveApplication) and scored.name in _TRANSPARENT:
            scored = scored.arguments[0]
        if (
            isinstance(scored, Var)
            and emitted
            and isinstance(emitted[-1], IRDeterministic)
            and emitted[-1].name == scored.local.name
        ):
            bound = emitted.pop()
            assert isinstance(bound, IRDeterministic)
            yield IRScore(name=bound.name, expr=bound.expr)
            return
        via: str | None = None
        density = weight
        if isinstance(density, WeightSum):
            density = density.value
        if isinstance(density, SegmentSum):
            index = density.index
            if not isinstance(index, Var):
                raise UnsupportedConstruct(
                    f"qvr-{self.planner.target}",
                    [f"qiec:index_map:{self.program.name}"],
                )
            via = index.local.name
            density = density.value
        if isinstance(density, PrimitiveApplication) and density.name == "scale_weight":
            raise UnsupportedConstruct(
                f"qvr-{self.planner.target}",
                [f"qiec:weighted-observe:{self.program.name}"],
            )
        through = observed_through_reading(density, self.observed_families)
        if through is not None:
            density = through
        if isinstance(density, LogDensity) and isinstance(density.value, Var):
            observed = self._observe_law(
                self._resolved(density.sampleable), density.value, binder, via
            )
            if observed is not None:
                yield from observed
                return
        if isinstance(weight, Var) and weight.local.name in pending_marginal:
            yield pending_marginal.pop(weight.local.name)
            return
        yield IRScore(name=binder.name, expr=self._expr(weight))

    def _deterministic(self, binder: Local, value: Value) -> Iterator[IRNode]:
        """The node of a pure binding.

        Parameters
        ----------
        binder : Local
            The bound local.
        value : Value
            The value bound.

        Yields
        ------
        IRNode
            The deterministic binding.
        """
        value = self._resolved(value)
        if self.planner.target == "stan" and isinstance(value, DistributionValue):
            self.measures[binder.name] = value
            return
        if isinstance(value, TupleValue):
            # A pair of bindings has no expression on any target; its
            # components are read back where the pair is projected.
            self.tuples[binder.name] = value.items
            return
        hoisted, value = _bound_kernel_operands(
            value, self.planner.target, binder.name, self._taken_names()
        )
        for local, kernel in hoisted:
            self.local_types[local.name] = local.type
            yield from self._deterministic(local, kernel)
        if hoisted:
            value = self._resolved(value)
        if isinstance(value, TensorKernel) and _computed_by_field(
            value, self.planner.target
        ):
            # A target whose calls have one result computes each field of a
            # record kernel by its own function, so each field is a binding
            # and the record a tuple of them, read back where projected.
            items: list[Value] = []
            for position, (label, type_) in enumerate(_record_fields(value)):
                local = Local(name=f"{binder.name}_{label}", type=type_)
                self.local_types[local.name] = local.type
                yield from self._deterministic(
                    local,
                    Projection(value=value, position=position, result_type=type_),
                )
                items.append(Var(local=local))
            self.tuples[binder.name] = tuple(items)
            return
        axes = self._factor_axes(binder.name, binder.type) or self._inferred_axes(
            binder.type, value
        )
        self.axes[binder.name] = axes
        plate = self._inferred_plate(binder.type, axes, value)
        self.bound_plates[binder.name] = plate
        self.ctx.bound_kinds[binder.name] = "deterministic"
        yield IRDeterministic(
            name=binder.name,
            expr=self._expr(value),
            constraint=scalar_carrier_constraint(binder.type),
            plate=plate,
        )

    def _returned_components(self, names: tuple[str, ...]) -> Iterator[IRNode]:
        """The bindings of the components of returned tuples.

        A returned name bound to a tuple has no binding of its own, so each
        component is bound as ``<name>_<k>``, a tuple component in turn by
        its own components.

        Parameters
        ----------
        names : tuple[str, ...]
            The returned names.

        Yields
        ------
        IRNode
            The component bindings.
        """
        for name in names:
            items = self.tuples.get(name)
            if items is None:
                continue
            bound: list[Var] = []
            for position, item in enumerate(items):
                type_ = annotated_type(item)
                assert type_ is not None
                local = Local(name=f"{name}_{position}", type=type_)
                self.local_types[local.name] = type_
                if isinstance(item, Var) and item.local.name in self.tuples:
                    self.tuples[local.name] = self.tuples[item.local.name]
                    yield from self._returned_components((local.name,))
                else:
                    yield from self._deterministic(local, item)
                bound.append(Var(local=local))
            self.tuples[name] = tuple(bound)

    def _component_names(self, names: tuple[str, ...]) -> tuple[str, ...]:
        """The returned names with each tuple's components in its place.

        Parameters
        ----------
        names : tuple[str, ...]
            The returned names, after `_returned_components` bound each
            tuple's components to names.

        Returns
        -------
        tuple[str, ...]
            The names a target exports.
        """
        flat: list[str] = []
        for name in names:
            items = self.tuples.get(name)
            if items is None:
                flat.append(name)
                continue
            flat.extend(
                self._component_names(
                    tuple(item.local.name for item in items if isinstance(item, Var))
                )
            )
        return tuple(flat)

    def _taken_names(self) -> set[str]:
        """The names the plan binds so far.

        Returns
        -------
        set[str]
            Every local the plan has typed and every binding it has placed.
        """
        return set(self.local_types) | set(self.bound_plates) | set(self.tuples)

    def _resolved(self, value: Value) -> Value:
        """A value with every tuple the plan holds read back.

        Parameters
        ----------
        value : Value
            The value.

        Returns
        -------
        Value
            The value with every local the plan holds as a tuple of
            bindings replaced by the tuple, and a projection of a tuple
            by its component.
        """
        if isinstance(value, Projection):
            inner = self._resolved(value.value)
            if isinstance(inner, TupleValue):
                return inner.items[value.position]
            return value.with_(value=inner)
        if isinstance(value, Var):
            if value.local.name in self.measures:
                return self.measures[value.local.name]
            items = self.tuples.get(value.local.name)
            if items is None:
                return value
            return TupleValue(items=items, result_type=value.local.type)
        if isinstance(value, LiteralValue):
            return value
        if isinstance(value, DistributionValue) and self.planner.target == "stan":
            return value.with_(
                arguments=tuple(
                    (name, self._resolved(argument))
                    for name, argument in value.arguments
                )
            )
        changes: dict[str, Value | tuple[Value, ...]] = {}
        for name in type(value).__field_specs__:
            current = getattr(value, name)
            if isinstance(current, _VALUE_TYPES):
                resolved = self._resolved(current)
                if resolved is not current:
                    changes[name] = resolved
            elif isinstance(current, tuple) and any(
                isinstance(item, _VALUE_TYPES) for item in current
            ):
                items = tuple(
                    self._resolved(item) if isinstance(item, _VALUE_TYPES) else item
                    for item in current
                )
                if any(a is not b for a, b in zip(items, current, strict=True)):
                    changes[name] = items
        return value.with_(**changes) if changes else value

    def _factor_axes(self, name: str, type_: TypeExpr) -> tuple[str, ...]:
        """The axis names a source ``factor`` binding states.

        ``let after = factor t : Step in ...`` names its axis ``Step``,
        which the checked comprehension keeps only as an extent. Two
        objects of one cardinality leave that extent ambiguous, so the
        source binder's object names the axis instead, and a value read
        off the binding inherits it.

        Parameters
        ----------
        name : str
            The bound name.
        type_ : TypeExpr
            The checked type of the bound value.

        Returns
        -------
        tuple[str, ...]
            One name per tensor axis when the binding is a source
            factor whose binder objects have the axes' extents, the
            trailing axes named as `_inferred_axes` names them; empty
            otherwise.
        """
        stated = self.factor_axes.get(name)
        shape = tensor_shape(type_)
        if stated is None or shape is None:
            return ()
        dimensions = tuple(shape[1])
        if len(stated) > len(dimensions):
            return ()
        for axis, size in zip(stated, dimensions, strict=False):
            if not isinstance(size, IndexLiteral) or self.ctx.cards.get(axis) != (
                size.value
            ):
                return ()
        rest = _typed_dims(type_, ())[len(stated) :]
        return (*stated, *(str(dim.name) for dim in rest))

    def _inferred_axes(self, type_: TypeExpr, value: Value) -> tuple[str, ...]:
        """The axis names of a bound value.

        Parameters
        ----------
        type_ : TypeExpr
            The value's type.
        value : Value
            The value, whose bindings' axes name its own when their
            extents agree.

        Returns
        -------
        tuple[str, ...]
            Per dimension: the name a referenced binding of the same
            extents gives it, else the one declared object of that
            cardinality, else the position.
        """
        shape = tensor_shape(type_)
        if shape is None:
            return ()
        wanted = tuple(shape[1])
        gathered = self._gathered_axes(value)
        if gathered is not None and len(gathered) == len(wanted):
            return gathered
        for name in _referenced(value):
            known = self.axes.get(name)
            if known is None or len(known) < len(wanted):
                continue
            local_type = self._type_of(name)
            local_shape = tensor_shape(local_type) if local_type is not None else None
            if local_shape is None:
                continue
            offset = len(local_shape[1]) - len(wanted)
            if offset >= 0 and tuple(local_shape[1][offset:]) == wanted:
                return tuple(known[offset:])
        names: list[str] = []
        for index, size in enumerate(wanted):
            if isinstance(size, IndexVariable):
                names.append(size.name)
                continue
            matching = [
                object_name
                for object_name, card in self.ctx.cards.items()
                if isinstance(size, IndexLiteral) and card == size.value
            ]
            names.append(matching[0] if len(matching) == 1 else f"axis{index}")
        return tuple(names)

    def _gathered_axes(self, value: Value) -> tuple[str, ...] | None:
        """The axis names of a gather, read off its operands.

        ``table[idx]`` reads, at each position of ``idx``, the slice of
        ``table`` left after its leading axis: its axes are ``idx``'s
        followed by ``table``'s after the first. A gather of a gather
        reads one more leading axis off its base.

        Parameters
        ----------
        value : Value
            The value.

        Returns
        -------
        tuple[str, ...] | None
            The gather's axis names, or ``None`` when the value is not a
            gather of named bindings.
        """
        if isinstance(value, Var):
            return self.axes.get(value.local.name)
        if not isinstance(value, Gather):
            return None
        base = self._gathered_axes(value.value)
        index = (
            self.axes.get(value.index.local.name, ())
            if isinstance(value.index, Var)
            else None
        )
        if base is None or index is None or not base:
            return None
        return (*index, *base[1:])

    def _inferred_plate(
        self, type_: TypeExpr, axes: tuple[str, ...], value: Value
    ) -> Plate:
        """The plate of a bound value.

        A value read off a binding with event dimensions keeps them
        as its own trailing event, ``Z[i]`` being one row of the
        event-shaped ``Z``; every other dimension is a batch.

        Parameters
        ----------
        type_ : TypeExpr
            The value's type.
        axes : tuple[str, ...]
            The dimensions' names.
        value : Value
            The value.

        Returns
        -------
        Plate
            The dimensions split into batch and event.
        """
        dims = _typed_dims(type_, axes)
        for name in _referenced(value):
            known = self.bound_plates.get(name)
            if known is None or not known.event_dims:
                continue
            count = len(known.event_dims)
            if len(dims) >= count and tuple(dims[len(dims) - count :]) == tuple(
                known.event_dims
            ):
                return Plate(
                    event_dims=tuple(dims[len(dims) - count :]),
                    batch_dims=tuple(dims[: len(dims) - count]),
                )
        return Plate(event_dims=(), batch_dims=dims)

    def _type_of(self, name: str) -> TypeExpr | None:
        """The type of a bound name.

        Parameters
        ----------
        name : str
            The name.

        Returns
        -------
        TypeExpr | None
            The entry parameter's or the computation local's type.
        """
        for parameter in self.entry.parameters:
            if parameter.name == name:
                return parameter.type
        return self.local_types.get(name)

    def _call(self, binder: Local, call: Call) -> Iterator[IRNode]:
        """The node of a call of one of the module's computations.

        A pure computation whose body is a chain of pure bindings is
        inlined: its result reads back as one let expression over the
        arguments, which every target's arithmetic carries. Any other
        computation is called as a host function, under the target's
        own draw and score primitives for the program's instances.

        Parameters
        ----------
        binder : Local
            The local the call's result binds.
        call : Call
            The call.

        Yields
        ------
        IRNode
            A deterministic binding for an inlined pure computation,
            else a call node.

        Raises
        ------
        UnsupportedConstruct
            If the callee performs on an instance other than the
            program's ``random`` and ``score``, is not a computation of
            the module, or is a program or a helper elaboration made for
            one, which no target carries as a function.
        """
        callee = self.planner.callees.get(call.name)
        if callee is None:
            raise UnsupportedConstruct(
                f"qvr-{self.planner.target}",
                [f"qiec:call:{call.name}:{self.program.name}"],
            )
        if call.name in self.planner.entries:
            # A program called as a computation keeps its own sites
            # under the callee's names, which no target's plan holds; a
            # draw from the program runs it in place under this
            # program's names instead.
            raise UnsupportedConstruct(
                f"qvr-{self.planner.target}",
                [
                    f"qiec:call:program:{call.name}:{self.program.name}: a "
                    f"program is called as a computation; draw from it with "
                    f"`let {binder.name} <- program {call.name}` to run it in place"
                ],
            )
        inlined = self._inlined(callee, call, binder)
        arguments_value = TupleValue(items=call.arguments, result_type=binder.type)
        axes = self._inferred_axes(binder.type, arguments_value)
        self.axes[binder.name] = axes
        plate = self._inferred_plate(binder.type, axes, arguments_value)
        self.bound_plates[binder.name] = plate
        if inlined is not None:
            shared, result = inlined
            nodes: list[IRNode] = []
            for binding in shared:
                self.local_types[binding.binder.name] = binding.binder.type
                nodes.extend(self._deterministic(binding.binder, binding.value))
            self.axes[binder.name] = axes
            self.bound_plates[binder.name] = plate
            if isinstance(result, TupleValue):
                self.tuples[binder.name] = result.items
                yield from nodes
                return
            self.ctx.bound_kinds[binder.name] = "deterministic"
            nodes.append(
                IRDeterministic(
                    name=binder.name,
                    expr=self._expr(result),
                    constraint=scalar_carrier_constraint(binder.type),
                    plate=plate,
                )
            )
            yield from nodes
            return
        if call.callee in self.planner.program_computations:
            # A helper elaboration made for a program, such as the loop of
            # `parse` over a corpus, is rendered from a program's plan or
            # not at all: no target defines it as a function of its own,
            # so a call made through the host runtime would name nothing.
            raise UnsupportedConstruct(
                f"qvr-{self.planner.target}",
                [
                    f"qiec:call:helper:{call.name}:{self.program.name}: the "
                    f"program calls {call.name!r}, a computation elaboration "
                    "made for a program, which no target defines as a function"
                ],
            )
        arguments = tuple(self._expr(argument) for argument in call.arguments)
        allowed = {self.entry.random_instance, self.entry.score_instance}
        for row_entry in call.effects.entries:
            if row_entry.instance not in allowed:
                raise UnsupportedConstruct(
                    f"qvr-{self.planner.target}",
                    [f"qiec:effect:{row_entry.effect.name}:{self.program.name}"],
                )
        self.ctx.bound_kinds[binder.name] = "call"
        yield IRCall(
            name=binder.name,
            callee=call.name,
            computation=IRQiecId(
                namespace=call.callee.namespace, digest=call.callee.digest
            ),
            static_arguments=tuple(
                _lower_static(argument) for argument in call.static_arguments
            ),
            arguments=arguments,
            random_instance=IRQiecId(
                namespace=self.entry.random_instance.namespace,
                digest=self.entry.random_instance.digest,
            ),
            score_instance=IRQiecId(
                namespace=self.entry.score_instance.namespace,
                digest=self.entry.score_instance.digest,
            ),
            plate=plate,
            constraint=scalar_carrier_constraint(binder.type),
        )

    def _inlined(
        self, callee: NamedComputation, call: Call, binder: Local
    ) -> tuple[tuple[LetBinding, ...], Value] | None:
        """A pure computation's result at the call, as shared bindings.

        A pure computation whose body is a chain of pure bindings is
        inlined: its parameters are bound to the call's arguments and
        each of its bindings to its value, as one
        [`LetValue`][quivers.qiec.LetValue] that the plan's floater
        hoists to statements of their own under fresh names. Each
        binding is thus stated once, however many times the body reads
        it, so the inlined code grows linearly in the computation's
        size.

        Parameters
        ----------
        callee : NamedComputation
            The computation called.
        call : Call
            The call.
        binder : Local
            The local the call's result binds.

        Returns
        -------
        tuple[tuple[LetBinding, ...], Value] | None
            The hoisted bindings and the result reading them, a product as
            the tuple of its components, or ``None`` when the computation performs an effect, takes
            static arguments, calls anything, or binds a value the
            expression language has no form for; such a call is made
            through the target's host runtime.
        """
        found = pure_call_bindings(
            callee,
            tuple(self._resolved(argument) for argument in call.arguments),
            binder.type,
            self.floater,
            self.planner.callees,
        )
        if found is None:
            return None
        hoisted, result = found
        try:
            expressions = [
                self._expr(item)
                for item in (
                    *(binding.value for binding in hoisted),
                    *_leaves(result),
                )
            ]
        except UnsupportedConstruct:
            return None
        if not all(self._renderable(item) for item in expressions):
            return None
        return hoisted, result

    def _renderable(self, expression: LetExprNode) -> bool:
        """Whether the target renders an inlined expression as a statement.

        An inlined call is stated only when every comprehension in it
        runs over a declared object, whose cardinality every renderer
        resolves, and every call in it is one the target spells; any
        other call is made through the target's host runtime instead.

        Parameters
        ----------
        expression : LetExprNode
            The expression.

        Returns
        -------
        bool
            Whether every comprehension axis is an object of the source
            and, on a Python target, every call has a spelling.
        """
        pending = [expression]
        while pending:
            node = pending.pop()
            if isinstance(node, IRQiecValueExpr):
                return False
            pending.extend(let_expr_children(node))
            if isinstance(node, LetExprFactor):
                for binder in node.binders:
                    index = binder.index
                    if not (
                        isinstance(index, TypeName) and index.name in self.planner.cards
                    ):
                        return False
            if (
                isinstance(node, LetExprCall)
                and self.planner.target in PYTHON_TARGETS
                and not python_call_renderable(
                    self.planner.target, node.func, len(node.args)
                )
            ):
                return False
        return True

    def _marginalize(self, call: Call) -> IRMarginalize:
        """The scope a marginalization helper's call denotes.

        Parameters
        ----------
        call : Call
            The call of the helper.

        Returns
        -------
        IRMarginalize
            The latent's draw and the scope's statements.

        Raises
        ------
        UnsupportedConstruct
            If the helper's body is not one enumerated draw over a
            collected scope, or reduces other than by log-sum-exp.
        """
        helper = self.planner.computations[call.name]
        handler_names = {
            handler.id: handler.name for handler in self.planner.module.handlers
        }
        body = helper.body
        # The helper allocates a Random instance for the latent, handles
        # it with the enumeration handler, draws the latent, allocates
        # a Weight instance, handles it with the collecting handler, and
        # scores the scope inside.
        if not isinstance(body, NewInstance):
            raise UnsupportedConstruct(
                f"qvr-{self.planner.target}", [f"marginalize:shape:{call.name}"]
            )
        handled = body.body
        if not isinstance(handled, Handle):
            raise UnsupportedConstruct(
                f"qvr-{self.planner.target}", [f"marginalize:shape:{call.name}"]
            )
        reduction = _MARGINAL_REDUCTIONS.get(handler_names.get(handled.handler, ""))
        if reduction is None:
            raise UnsupportedConstruct(
                f"qvr-{self.planner.target}", [f"marginalize:shape:{call.name}"]
            )
        if reduction != "logsumexp":
            raise UnsupportedConstruct(
                "qvr-lower",
                [f"marginalize:reduction:{reduction}"],
            )
        draw = handled.computation
        if not (
            isinstance(draw, Bind)
            and isinstance(draw.first, Perform)
            and draw.first.request.effect.name == "Random"
        ):
            raise UnsupportedConstruct(
                f"qvr-{self.planner.target}", [f"marginalize:shape:{call.name}"]
            )
        site, distribution = _site_and_distribution(
            draw.first.request, self.planner.target
        )
        latent = site.label
        family, args, arg_names, plate, constraint = self._distribution(
            distribution, latent, marginalized=True
        )
        constraint = self._enumerated_support(
            latent, family, args, arg_names, constraint
        )
        self.bound_plates[latent] = plate
        self.ctx.bound_kinds[latent] = "marginalize"
        self.axes[latent] = _dim_names(plate)
        self.local_types[latent] = draw.binder.type
        collected = draw.then
        if not isinstance(collected, NewInstance) or not isinstance(
            collected.body, Handle
        ):
            raise UnsupportedConstruct(
                f"qvr-{self.planner.target}", [f"marginalize:shape:{call.name}"]
            )
        scope = tuple(self._scope_nodes(collected.body.computation))
        node = IRMarginalize(
            latent=latent,
            family=family,
            args=args,
            arg_names=arg_names,
            constraint=constraint,
            plate=plate,
            reduction="logsumexp",
            scope=scope,
        )
        return node

    def _enumerated_support(
        self,
        latent: str,
        family: str,
        args: tuple[IRArg, ...],
        arg_names: tuple[str, ...],
        constraint: ConstraintSpec,
    ) -> ConstraintSpec:
        """The support a marginalized latent is enumerated over.

        A family whose support is an integer range sized by its
        arguments (Categorical's ``0 .. K - 1``) has that range read
        off a placeholder instance, which is exact for literal
        arguments but not for a reference to a bound name, whose
        placeholder has no size of its own. The latent's atoms are
        the elements of its declared index object, so a declared
        index sizes the range; without one, the width of the
        probability argument does, read off the referenced binding's
        plate. A range neither determines is refused rather than
        enumerated at a placeholder size.

        Parameters
        ----------
        latent : str
            The latent.
        family : str
            Its family.
        args : tuple[IRArg, ...]
            The family's arguments.
        arg_names : tuple[str, ...]
            Their names.
        constraint : ConstraintSpec
            The support read off the placeholder instance.

        Returns
        -------
        ConstraintSpec
            The support, with an integer range's bounds taken from
            the latent's index object or its probability argument.

        Raises
        ------
        UnsupportedConstruct
            If the range depends on a referenced argument and neither
            the declared index nor that argument's plate sizes it.
        """
        if not isinstance(constraint, CSIntegerInterval):
            return constraint
        if all(isinstance(arg, IRArgNumber | IRArgList) for arg in args):
            return constraint
        step = self.site_steps.get(latent)
        if isinstance(step, MarginalizeStep) and step.index is not None:
            size = axis_shape(step.index, dict(self.planner.cards))
            if size is not None:
                return CSIntegerInterval(lower=0, upper=size - 1)
        named = dict(zip(arg_names, args, strict=True))
        width_arg = named.get("probs", named.get("logits"))
        width: int | None = None
        if isinstance(width_arg, IRArgList):
            width = len(width_arg.elements)
        elif isinstance(width_arg, IRArgBroadcast) and width_arg.target_shape:
            width = width_arg.target_shape[-1]
        elif isinstance(width_arg, IRArgRef):
            bound = self.bound_plates.get(width_arg.name)
            if bound is not None:
                axes = (*bound.batch_dims, *bound.event_dims)
                if axes and isinstance(axes[-1], DimStatic):
                    width = axes[-1].size
        if width is None:
            raise UnsupportedConstruct(
                f"qvr-{self.planner.target}",
                [
                    f"marginalize:unknown-cardinality:{family}: the support "
                    f"of `{latent}` depends on an argument whose size is not "
                    f"static, and the latent declares no index object"
                ],
            )
        return CSIntegerInterval(lower=0, upper=width - 1)

    def _scope_nodes(self, computation: Computation) -> Iterator[IRNode]:
        """The statements of a marginalization scope.

        Parameters
        ----------
        computation : Computation
            The scope's computation, whose weights are added on the
            scope's ``Weight`` instance.

        Yields
        ------
        IRNode
            The scope's statements, without its unit return.
        """
        node: Computation = computation
        pending: dict[str, IRMarginalize] = {}
        emitted: list[IRNode] = []
        while isinstance(node, Bind):
            first = node.first
            if isinstance(first, CallAddress | InstanceAddress | HandlerReturnAddress):
                node = node.then
                continue
            while isinstance(first, WithTraceAddresses):
                first = first.body
            if isinstance(first, Bind):
                node = Bind(
                    binder=first.binder,
                    first=first.first,
                    then=Bind(binder=node.binder, first=first.then, then=node.then),
                )
                continue
            self.local_types[node.binder.name] = node.binder.type
            if isinstance(first, Perform):
                if first.request.effect.name == "Random":
                    emitted.extend(self._sample(first.request, node.binder))
                elif first.request.effect.name in ("Weight", "Score"):
                    emitted.extend(
                        self._score(first.request, node.binder, pending, emitted)
                    )
                else:
                    raise UnsupportedConstruct(
                        f"qvr-{self.planner.target}",
                        [
                            f"qiec:effect:{first.request.effect.name}:{self.program.name}"
                        ],
                    )
            elif isinstance(first, Return):
                emitted.extend(self._deterministic(node.binder, first.value))
            elif isinstance(first, Call) and first.name in self.planner.marginal_names:
                pending[node.binder.name] = self._marginalize(first)
                emitted.extend(self._flush_heads())
            elif isinstance(first, Call):
                emitted.extend(self._call(node.binder, first))
            else:
                raise UnsupportedConstruct(
                    f"qvr-{self.planner.target}",
                    [f"qiec:computation:{type(first).__name__}:{self.program.name}"],
                )
            node = node.then
        if not isinstance(node, Return):
            raise UnsupportedConstruct(
                f"qvr-{self.planner.target}",
                [f"qiec:computation:{type(node).__name__}:{self.program.name}"],
            )
        yield from emitted

    def _flush_heads(self) -> Iterator[IRNode]:
        """The head bindings queued by the last distribution read.

        Yields
        ------
        IRNode
            The deterministic bindings, in order.
        """
        nodes = tuple(self.head_nodes)
        self.head_nodes.clear()
        yield from nodes

    # ------------------------------------------------------------------
    # distributions

    def _distribution(
        self,
        distribution: DistributionValue,
        site: str,
        *,
        marginalized: bool = False,
        via: str | None = None,
    ) -> tuple[str, tuple[IRArg, ...], tuple[str, ...], Plate, ConstraintSpec]:
        """Read a construction as a family call.

        Parameters
        ----------
        distribution : DistributionValue
            The construction.
        site : str
            The site drawn or scored, which names the head bindings of
            a mapped kernel.
        marginalized : bool
            Whether the site is a marginalized latent, whose plate
            keeps only the grouping axes.
        via : str | None
            The index map an observation reads its arguments through;
            the plan states it on the observation rather than on the
            arguments, so a gather by it is stripped.

        Returns
        -------
        tuple[str, tuple[IRArg, ...], tuple[str, ...], Plate, ConstraintSpec]
            The family, its arguments and their names, the plate, and
            the support.

        Raises
        ------
        UnsupportedConstruct
            If the family is outside the target vocabulary or an
            argument has no wire form.
        """
        if self.planner.target == "stan":
            resolved = self._resolved(distribution)
            assert isinstance(resolved, DistributionValue)
            distribution = lower_normalized_interval(resolved, site)
            if distribution != resolved and distribution.name == "TruncatedNormal":
                bounds: list[tuple[str, Value]] = []
                for name, value in distribution.arguments:
                    if name in {"low", "high"} and isinstance(
                        value, PrimitiveApplication
                    ):
                        # Intersected limits are a scalar min or max. Bind
                        # them before passing the limits to the density.
                        local = Local(
                            name=self.floater.fresh(f"{site}_{name}"),
                            type=value.result_type,
                        )
                        self.local_types[local.name] = local.type
                        self.head_nodes.extend(self._deterministic(local, value))
                        value = Var(local=local)
                    bounds.append((name, value))
                distribution = distribution.with_(arguments=tuple(bounds))
        family = distribution.name
        meta = FAMILY_META.get(family)
        if meta is None:
            raise UnsupportedConstruct(
                "qvr-lower",
                [f"family:{family}: not in FAMILY_META registry"],
            )
        step = self.site_steps.get(site)
        morphism = step.morphism if step is not None else ""
        plate = self._broadcast_axes(
            _plate_of(distribution.plate, marginalized, meta, distribution, self),
            distribution,
        )
        named = {name: value for name, value in distribution.arguments}
        self.via = via
        lowering = meta.structured_lowering
        if lowering is not None and lowering.always_apply:
            args, arg_names = self._structured_args(distribution, site, plate)
        else:
            args, arg_names = self._arguments(distribution, site, plate, meta, morphism)
        self.via = None
        if (
            family == "Categorical"
            and arg_names == ("logits",)
            and self.planner.target
            not in {"ir", "pyro", "numpyro", "pymc", "edward2", "stan"}
        ):
            raise UnsupportedConstruct(
                f"qvr-{self.planner.target}",
                [
                    "family:Categorical:logits: the target only exposes the "
                    "probability parameterization; apply softmax in QVR and "
                    "pass the result as probs"
                ],
            )
        args, arg_names = self._parameterization(
            family, args, arg_names, marginalized=marginalized
        )
        support = _resolve_support(meta, args, self.ctx, arg_names)
        try:
            symbolic_support = from_constraint(support)
        except ValueError as error:
            raise UnsupportedConstruct(
                f"qvr-{self.planner.target}",
                [f"family:{family}:support:{type(support).__name__}: {error}"],
            ) from error
        constraint = _apply_declared_bounds(symbolic_support, plate, self.ctx, site)
        if (
            self.planner.target == "stan"
            and family == "TruncatedNormal"
            and isinstance(step, SampleStep | MarginalizeStep)
        ):
            limits = dict(zip(arg_names, args, strict=True))
            low, high = limits["low"], limits["high"]
            if (
                isinstance(low, IRArgNumber)
                and isinstance(high, IRArgNumber)
                and isfinite(low.value)
                and isfinite(high.value)
                and low.value < high.value
            ):
                constraint = CSInterval(lower=low.value, upper=high.value)
        args, constraint = self._class_index(
            morphism, meta, args, arg_names, constraint, site
        )
        del named
        return family, args, arg_names, plate, constraint

    def _broadcast_axes(self, plate: Plate, distribution: DistributionValue) -> Plate:
        """Name a broadcast plate's axes after the argument it is read off.

        An unplated scalar family whose parameter is filled by a tensor
        binding, ``Normal(loc=z, scale=0.5)`` with ``z`` a vector, is
        replicated once per entry of ``z``; the checked program names
        those batch axes after the binding, ``z``, ``z_1``, and so on.
        The entry at each position is the entry of ``z`` there, so the
        plate's axes are ``z``'s own axes, which the plan already names
        (``Feat`` for a ``z`` read off a draw over ``Feat``). Naming them
        so lets a target that visits the plate one position at a time
        read the binding at the position it visits.

        Parameters
        ----------
        plate : Plate
            The site's plate as the checked program states it.
        distribution : DistributionValue
            The construction, whose arguments name the broadcast axes.

        Returns
        -------
        Plate
            The plate with every broadcast axis renamed to the axis of
            the binding it is read off, or `plate` unchanged when its
            axes are not a binding's broadcast or the binding's axes
            are unnamed or repeat a name.
        """
        if plate.event_dims or not plate.batch_dims:
            return plate
        names = tuple(dim.name for dim in plate.batch_dims)
        for _, value in distribution.arguments:
            if not isinstance(value, Var):
                continue
            stem = value.local.name
            stated = tuple(
                stem if index == 0 else f"{stem}_{index}" for index in range(len(names))
            )
            known = self.axes.get(stem)
            if (
                names != stated
                or known is None
                or len(known) != len(names)
                or len(set(known)) != len(known)
                or any(name in self.ctx.cards for name in stated)
            ):
                continue
            return Plate(
                event_dims=(),
                batch_dims=tuple(
                    _renamed_dim(dim, axis)
                    for dim, axis in zip(plate.batch_dims, known, strict=True)
                ),
            )
        return plate

    def _arguments(
        self,
        distribution: DistributionValue,
        site: str,
        plate: Plate,
        meta: FamilyMeta,
        morphism: str,
    ) -> tuple[tuple[IRArg, ...], tuple[str, ...]]:
        """The wire arguments of a family call.

        Parameters
        ----------
        distribution : DistributionValue
            The construction.
        site : str
            The site the call is at.
        plate : Plate
            The site's plate.
        meta : FamilyMeta
            The family's transpile metadata.
        morphism : str
            The morphism the site draws through, if any.

        Returns
        -------
        tuple[tuple[IRArg, ...], tuple[str, ...]]
            The arguments in the family's constructor order and their
            names.
        """
        pre: list[IRArg] = []
        names: list[str] = []
        for name, value in distribution.arguments:
            pre.append(self._arg(value, site, name, plate, morphism))
            names.append(name)
            self._tensor_parameter_input(meta, name, value, plate)
        if distribution.name in _FACTOR_FAMILIES and "scale_tril" in names:
            self._factor_scale(distribution.name, pre, names)
        if distribution.name == "MatrixNormal":
            for axis in ("row", "col"):
                if axis + "_scale_tril" in names:
                    self._factor_scale(
                        distribution.name,
                        pre,
                        names,
                        parameter=axis + "_scale_tril",
                        covariance=axis + "_covariance",
                    )
        if distribution.name == "InverseWishart" and "scale_tril" in names:
            self._inverse_wishart_scale(pre, names)
        ordered = _arg_names_for(meta, tuple(pre), self.ctx)
        if set(ordered) >= set(names) and len(ordered) >= len(names):
            order = {name: index for index, name in enumerate(ordered)}
            pairs = sorted(
                zip(names, pre, strict=True), key=lambda item: order[item[0]]
            )
            names = [name for name, _ in pairs]
            pre = [arg for _, arg in pairs]
        constraints = _resolve_arg_constraints(meta, tuple(pre), self.ctx, tuple(names))
        event_axes = tuple(
            dim.name for dim in plate.event_dims if isinstance(dim, DimStatic)
        )
        step = self.site_steps.get(site)
        axes_index = step.index if step is not None else None
        out = tuple(
            _wrap_for_constraint(
                arg, constraints.get(name), event_axes, axes_index, self.ctx
            )
            for arg, name in zip(pre, names, strict=True)
        )
        return out, tuple(names)

    def _parameterization(
        self,
        family: str,
        args: tuple[IRArg, ...],
        arg_names: tuple[str, ...],
        *,
        marginalized: bool = False,
    ) -> tuple[tuple[IRArg, ...], tuple[str, ...]]:
        """Hand an alternative parameterization to the target as it reads it.

        A target whose library has the parameterization the source wrote
        receives it unchanged, under the keyword the renderer spells it
        with. A literal precision matrix reaches a target without a
        precision parameterization inverted, as the covariance it is the
        inverse of. A marginalized latent given on the logit scale its
        family's marginalize support weighs its atoms from reaches every
        target unchanged: no target draws it, and every renderer weighs
        the atoms from the logits in log space. Any other alternative a
        target has no spelling for is refused by name.

        Parameters
        ----------
        family : str
            The family.
        args : tuple[IRArg, ...]
            The call's wire arguments.
        arg_names : tuple[str, ...]
            The parameter each argument fills.
        marginalized : bool
            Whether the call is a marginalized latent's prior.

        Returns
        -------
        tuple[tuple[IRArg, ...], tuple[str, ...]]
            The arguments and names the target receives.

        Raises
        ------
        UnsupportedConstruct
            If the target has no spelling for the parameterization.
        """
        target = self.planner.target
        meta = FAMILY_META.get(family)
        support = marginalize_support(meta) if meta is not None else None
        for position, name in enumerate(arg_names):
            natives = _NATIVE_ALTERNATIVES.get((family, name))
            if natives is None or target in natives:
                continue
            if marginalized and support is not None and support.logit_arg == name:
                continue
            argument = args[position]
            if name == "precision_matrix" and isinstance(argument, IRArgMatrix):
                inverse = _literal_inverse(argument)
                if inverse is not None:
                    return (
                        tuple(
                            inverse if index == position else item
                            for index, item in enumerate(args)
                        ),
                        tuple(
                            "covariance_matrix" if index == position else item
                            for index, item in enumerate(arg_names)
                        ),
                    )
            raise UnsupportedConstruct(
                f"qvr-{target}",
                [
                    f"family:{family}:{name}: {target} has no {family} "
                    f"parameterized by its {name}"
                    + _ALTERNATIVE_REFUSAL_REASONS.get(
                        (family, name, target),
                        "; write the matrix as a literal, which is inverted "
                        "into the covariance"
                        if name == "precision_matrix"
                        else "; write the probability the logits name as probs",
                    )
                ],
            )
        return args, arg_names

    def _tensor_parameter_input(
        self, meta: FamilyMeta, parameter: str, value: Value, plate: Plate
    ) -> None:
        """Declare a host tensor filling a family's whole tensor parameter.

        A datum that is one value of a vector or matrix parameter, such as
        a multivariate normal's host mean or Cholesky factor, is declared
        over the parameter's own axes as event axes, so a target reads it
        as one vector or matrix rather than an array of scalars.

        Parameters
        ----------
        meta : FamilyMeta
            The family's transpile metadata.
        parameter : str
            The family parameter the value fills.
        value : Value
            The value.
        plate : Plate
            The sample's axes, including any explicit event axes.
        """
        record = FAMILIES.get(meta.qvr_name)
        if not isinstance(value, Var) or record is None:
            return
        datum = self.data_parameters.get(value.local.name)
        if (
            datum is None
            or datum.per_row
            or parameter not in record.parameter_names
            or record.parameter(parameter).rank == 0
        ):
            return
        dims = _typed_dims(datum.type, datum.axes)
        if len(dims) != record.parameter(parameter).rank:
            return
        lowering = meta.structured_lowering
        declared = next(
            (
                spec
                for spec in (() if lowering is None else lowering.args)
                if isinstance(spec, StructuredDataArg) and spec.arg_name == parameter
            ),
            None,
        )
        if declared is None:
            self.structured_inputs.setdefault(
                datum.name, (CSReal(), Plate(event_dims=dims, batch_dims=()))
            )
            return
        if meta.event_rank and len(plate.event_dims) >= meta.event_rank:
            axes = plate.event_dims[-meta.event_rank :]
            dims = tuple(axes[position] for position in declared.axis_indices)
        existing = self.structured_inputs.get(datum.name)
        if existing is None or not isinstance(existing[0], CSPositiveDefinite):
            self.structured_inputs[datum.name] = (
                _DATA_CONSTRAINT_FACTORY[declared.constraint_kind](),
                Plate(event_dims=dims, batch_dims=()),
            )

    def _inverse_wishart_scale(self, pre: list[IRArg], names: list[str]) -> None:
        """Hand an inverse Wishart's scale to the target as it reads it.

        A source's ``InverseWishart(df, scale_tril=L)`` draws the inverse
        of a ``Wishart(df, scale_tril=L)`` draw: in the conventional
        ``IW(df, Psi)`` the scale is ``Psi = (L L^T)^-1``. Stan, NumPyro,
        and Turing take ``Psi`` itself, under ``scale_matrix``; Pyro's
        grafted class takes the Cholesky factor of ``Psi``, under
        ``scale_tril``. A literal factor is converted here, in place.

        Parameters
        ----------
        pre : list[IRArg]
            The call's wire arguments, rewritten in place.
        names : list[str]
            The parameter each argument fills, rewritten in place.

        Raises
        ------
        UnsupportedConstruct
            If the factor is not a literal, or is singular.
        """
        position = names.index("scale_tril")
        factor = pre[position]
        scale = None
        if isinstance(factor, IRArgMatrix) and all(
            isinstance(entry, IRArgNumber)
            for row in factor.rows
            for entry in row.elements
        ):
            rows = [
                [cast(IRArgNumber, entry).value for entry in row.elements]
                for row in factor.rows
            ]
            product = [
                [sum(a * b for a, b in zip(left, right, strict=True)) for right in rows]
                for left in rows
            ]
            scale = _literal_inverse(_matrix_literal(product))
        if scale is None:
            raise UnsupportedConstruct(
                f"qvr-{self.planner.target}",
                [
                    "family:InverseWishart:scale_tril: the InverseWishart's "
                    "scale_tril is a Cholesky factor known only at run time; "
                    "write it as a matrix literal"
                ],
            )
        if self.planner.target == "pyro":
            cholesky = _literal_cholesky(scale)
            if cholesky is None:
                raise UnsupportedConstruct(
                    "qvr-pyro",
                    [
                        "family:InverseWishart:scale_tril: the scale the factor "
                        "names is not positive definite"
                    ],
                )
            pre[position] = cholesky
            return
        pre[position] = scale
        names[position] = "scale_matrix"

    def _factor_scale(
        self,
        family: str,
        pre: list[IRArg],
        names: list[str],
        *,
        parameter: str = "scale_tril",
        covariance: str = "covariance_matrix",
    ) -> None:
        """Hand a Cholesky factor to the target as it reads it.

        A source writes the scale of a Wishart or the covariance of a
        multivariate normal as its lower Cholesky factor ``L``; most
        targets take the matrix ``L L^T`` itself, and no target's plan
        can size a factor known only at run time. A literal factor is
        multiplied out here, in place, so every target receives the
        matrix under ``covariance_matrix``.

        Parameters
        ----------
        family : str
            Gaussian or Wishart family whose matrix factor is lowered.
        pre : list[IRArg]
            The call's wire arguments, rewritten in place.
        names : list[str]
            The parameter each argument fills, rewritten in place.
        parameter, covariance : str
            Authored factor slot and corresponding covariance slot.

        Raises
        ------
        UnsupportedConstruct
            If the factor is not a literal.
        """
        position = names.index(parameter)
        factor = pre[position]
        if isinstance(factor, IRArgMatrix) and all(
            isinstance(entry, IRArgNumber)
            for row in factor.rows
            for entry in row.elements
        ):
            rows = [
                [cast(IRArgNumber, entry).value for entry in row.elements]
                for row in factor.rows
            ]
            scale = [
                [sum(a * b for a, b in zip(left, right, strict=True)) for right in rows]
                for left in rows
            ]
            pre[position] = IRArgMatrix(
                rows=tuple(
                    IRArgList(elements=tuple(IRArgNumber(value=v) for v in row))
                    for row in scale
                )
            )
            names[position] = covariance
            return
        runtime_targets = (
            _RUNTIME_FACTOR_TARGETS if parameter == "scale_tril" else frozenset({"ir"})
        )
        if self.planner.target in runtime_targets:
            # The target's library takes the factor itself.
            return
        raise UnsupportedConstruct(
            f"qvr-{self.planner.target}",
            [
                f"family:{family}:{parameter}: the {family}'s {parameter} is a "
                f"Cholesky factor known only at run time, which "
                f"{self.planner.target} has no Cholesky parameterization of "
                f"{family} to take; write it as a matrix literal"
            ],
        )

    def _arg(
        self, value: Value, site: str, head: str, plate: Plate, morphism: str
    ) -> IRArg:
        """The wire form of one family argument.

        Parameters
        ----------
        value : Value
            The argument.
        site : str
            The site the call is at.
        head : str
            The family parameter the argument fills.
        plate : Plate
            The site's plate.
        morphism : str
            The morphism the site draws through, if any.

        Returns
        -------
        IRArg
            A literal, a reference, a list, a matrix, a broadcast, a
            kernel, or a reference to a head binding the argument is
            computed by.

        Raises
        ------
        UnsupportedConstruct
            If the argument has no wire form.
        """
        if isinstance(value, PrimitiveApplication) and value.name in _TRANSPARENT:
            return self._arg(value.arguments[0], site, head, plate, morphism)
        if isinstance(value, Var):
            return IRArgRef(name=value.local.name, indices=())
        if isinstance(value, LiteralValue) and isinstance(value.value, int | float):
            return IRArgNumber(value=value.value)
        if not isinstance(value, AffineMap) and _reads_affine_map(value):
            return self._computed_head(value, site, head, plate, morphism)
        if isinstance(value, Comprehension):
            spread = _spread_literal(value)
            if spread is not None:
                literal, shape = spread
                return IRArgBroadcast(
                    value=IRArgNumber(value=literal), target_shape=shape
                )
            # A normalized product of measures retains its coordinate-wise
            # construction inside comprehensions. Diagnose that unsupported
            # distribution argument through the same path as a scalar one;
            # the comprehension is not a numeric broadcast to erase.
            body = value.body
            while isinstance(body, Comprehension):
                body = body.body
            if isinstance(body, DistributionValue):
                return self._arg(body, site, head, plate, morphism)
        if isinstance(value, TensorValue):
            if value.items and all(
                isinstance(item, TensorValue) for item in value.items
            ):
                return IRArgMatrix(
                    rows=tuple(
                        IRArgList(
                            elements=tuple(
                                self._arg(entry, site, head, plate, morphism)
                                for entry in row.items
                            )
                        )
                        for row in value.items
                        if isinstance(row, TensorValue)
                    )
                )
            return IRArgList(
                elements=tuple(
                    self._arg(item, site, head, plate, morphism) for item in value.items
                )
            )
        if isinstance(value, Gather):
            if (
                self.via is not None
                and isinstance(value.index, Var)
                and value.index.local.name == self.via
            ):
                return self._arg(value.value, site, head, plate, morphism)
            base = self._arg(value.value, site, head, plate, morphism)
            index = self._arg(value.index, site, head, plate, morphism)
            if isinstance(base, IRArgRef):
                return IRArgRef(name=base.name, indices=(*base.indices, index))
        if isinstance(value, KernelMatrix):
            return self._kernel(
                value.kernel,
                value.length_scale,
                value.amplitude,
                value.inputs,
                value.jitter,
                site,
                plate,
                morphism,
            )
        if isinstance(value, AffineMap):
            return self._affine_head(value, site, head, plate, morphism)
        if isinstance(value, TableMap):
            raise UnsupportedConstruct(
                f"qvr-{self.planner.target}",
                [f"param-source:table:{morphism}"],
            )
        if isinstance(value, TensorKernel):
            # A kernel reads its operands whole and its result is read
            # whole, so an argument that applies one is bound to a name of
            # its own, which the family reads.
            local = Local(
                name=self.floater.fresh(f"{site}_{head}"), type=value.result_type
            )
            self.local_types[local.name] = local.type
            self.head_nodes.extend(self._deterministic(local, value))
            return IRArgRef(name=local.name, indices=())
        if isinstance(value, DistributionValue):
            raise UnsupportedConstruct(
                "qvr-lower",
                [
                    f"nested-distribution-arg:{value.name}: a "
                    "distribution-valued draw argument is not "
                    "representable in this backend's IR"
                ],
            )
        raise UnsupportedConstruct(
            f"qvr-{self.planner.target}",
            [f"qiec:argument:{type(value).__name__}:{site}:{head}"],
        )

    def _computed_head(
        self, value: Value, site: str, head: str, plate: Plate, morphism: str
    ) -> IRArg:
        """Bind a parameter computed from a parameter map's rows and refer to it.

        A learned kernel's parameter is its map's rows under a transform,
        or a matrix assembled from them, such as a Cholesky factor whose
        diagonal passes through a softplus. Each row block the value
        reads is bound as a head, and the value over those bindings is
        bound as one deterministic the family reads.

        Parameters
        ----------
        value : Value
            The parameter, reading at least one row block of a map.
        site : str
            The site whose argument the parameter fills.
        head : str
            The family parameter it fills.
        plate : Plate
            The site's plate.
        morphism : str
            The morphism carrying the map.

        Returns
        -------
        IRArg
            A reference to the parameter's binding.

        Raises
        ------
        UnsupportedConstruct
            If a row block's map is not a program input, or the value
            has no expression form on the target.
        """

        def floated(term: Value) -> Value:
            """The term with each row block it reads bound as a head.

            Parameters
            ----------
            term : Value
                A subterm of the parameter.

            Returns
            -------
            Value
                The subterm reading each block through its binding.
            """
            if isinstance(term, AffineMap):
                block = self.floater.fresh(f"{site}_{head}_block")
                reference = self._affine_head(
                    term, site, block.removeprefix(f"{site}_"), plate, morphism
                )
                assert isinstance(reference, IRArgRef)
                if term.result_type != REAL:
                    self.local_types[reference.name] = term.result_type
                    return Var(local=Local(name=reference.name, type=term.result_type))
                # A one-row block binds a one-element vector on the wire;
                # the scalar is its element.
                vector = tensor_type(REAL, (IndexLiteral(value=1, sort=NAT),))
                self.local_types[reference.name] = vector
                return Gather(
                    value=Var(local=Local(name=reference.name, type=vector)),
                    index=LiteralValue(value=0, type=INT),
                    result_type=REAL,
                )
            if isinstance(term, PrimitiveApplication):
                return term.with_(
                    arguments=tuple(floated(item) for item in term.arguments)
                )
            if isinstance(term, TensorValue):
                return term.with_(items=tuple(floated(item) for item in term.items))
            if isinstance(term, Gather):
                return term.with_(value=floated(term.value), index=floated(term.index))
            if isinstance(term, LetValue):
                return term.with_(
                    bindings=tuple(
                        binding.with_(value=floated(cast(Value, binding.value)))
                        for binding in term.bindings
                    ),
                    body=floated(term.body),
                )
            if isinstance(term, Comprehension):
                return term.with_(body=floated(term.body))
            return term

        body = floated(value)
        local = Local(name=self.floater.fresh(f"{site}_{head}"), type=value.result_type)
        self.local_types[local.name] = local.type
        self.head_nodes.extend(self._deterministic(local, body))
        return IRArgRef(name=local.name, indices=())

    def _affine_head(
        self, value: AffineMap, site: str, head: str, plate: Plate, morphism: str
    ) -> IRArg:
        """Bind one head of a parameter map and refer to it.

        Parameters
        ----------
        value : AffineMap
            The head.
        site : str
            The site whose argument the head fills.
        head : str
            The family parameter the head fills.
        plate : Plate
            The site's plate.
        morphism : str
            The morphism carrying the map.

        Returns
        -------
        IRArg
            A reference to the head's binding.

        Raises
        ------
        UnsupportedConstruct
            If the map's weight or bias is not a program input, or a
            source is not a binding.
        """
        if not isinstance(value.weight, Var) or not isinstance(value.bias, Var):
            raise UnsupportedConstruct(
                f"qvr-{self.planner.target}",
                [f"param-source:linear:map:{morphism}"],
            )
        sources: list[LetAffineSource] = []
        for source in value.sources:
            if not isinstance(source, Var):
                raise UnsupportedConstruct(
                    f"qvr-{self.planner.target}",
                    [f"param-source:linear:argument:{morphism}"],
                )
            shape = tensor_shape(source.local.type)
            width = (
                int(shape[1][0].value)
                if shape is not None
                and len(shape[1]) == 1
                and isinstance(shape[1][0], IndexLiteral)
                else 1
            )
            sources.append(
                LetAffineSource(value=LetExprVar(name=source.local.name), width=width)
            )
        weight_shape = tensor_shape(value.weight.local.type)
        bias_shape = tensor_shape(value.bias.local.type)
        if weight_shape is not None and bias_shape is not None:
            self.param_map_inputs[value.weight.local.name] = Plate(
                event_dims=(),
                batch_dims=tuple(
                    _dim(size, f"{morphism}_param_{axis}")
                    for size, axis in zip(weight_shape[1], ("row", "col"), strict=False)
                ),
            )
            self.param_map_inputs[value.bias.local.name] = Plate(
                event_dims=(),
                batch_dims=(_dim(bias_shape[1][0], f"{morphism}_param_row"),),
            )
        transform = value.transform
        name = f"{site}_{head}"
        if transform == "identity":
            self.head_nodes.append(
                IRDeterministic(
                    name=name,
                    expr=LetExprAffineMap(
                        weight=LetExprVar(name=value.weight.local.name),
                        bias=LetExprVar(name=value.bias.local.name),
                        sources=tuple(sources),
                        row_offset=value.row_offset,
                        rows=value.rows,
                        transform="identity",
                    ),
                    constraint=CSReal(),
                    plate=plate,
                )
            )
            return IRArgRef(name=name, indices=())
        if transform != "exp_floor":
            raise UnsupportedConstruct(
                f"qvr-{self.planner.target}",
                [f"param-source:linear:transform:{transform}:{morphism}"],
            )
        raw = f"{name}_raw"
        axis = plate.batch_dims[-1] if plate.batch_dims else None
        axis_name = axis.name if isinstance(axis, DimStatic) else morphism
        self.head_nodes.append(
            IRDeterministic(
                name=raw,
                expr=LetExprAffineMap(
                    weight=LetExprVar(name=value.weight.local.name),
                    bias=LetExprVar(name=value.bias.local.name),
                    sources=tuple(sources),
                    row_offset=value.row_offset,
                    rows=value.rows,
                    transform="exp",
                ),
                constraint=CSReal(),
                plate=plate,
            )
        )
        self.head_nodes.append(
            IRDeterministic(
                name=name,
                expr=LetExprFactor(
                    binders=(
                        LetFactorBinder(
                            var=f"_{axis_name.lower()}_i",
                            index=TypeName(name=axis_name),
                        ),
                    ),
                    cases=tuple(
                        LetFactorCase(label=index, value=_floor_expr(raw, index))
                        for index in range(value.rows)
                    ),
                ),
                constraint=CSPositive(),
                plate=plate,
            )
        )
        return IRArgRef(name=name, indices=())

    def _structured_args(
        self, distribution: DistributionValue, site: str, plate: Plate
    ) -> tuple[tuple[IRArg, ...], tuple[str, ...]]:
        """Build the wire arguments a family's structured recipe declares.

        Parameters
        ----------
        distribution : DistributionValue
            The construction.
        site : str
            The site the call is at.
        plate : Plate
            The site's plate.

        Returns
        -------
        tuple[tuple[IRArg, ...], tuple[str, ...]]
            The arguments and the constructor names they fill.
        """
        meta = FAMILY_META[distribution.name]
        assert meta.structured_lowering is not None
        named = dict(distribution.arguments)
        args: list[IRArg] = []
        names: list[str] = []
        for spec in meta.structured_lowering.args:
            arg_name = str(spec.arg_name)
            if isinstance(spec, StructuredZeroVectorArg):
                args.append(self._zero_vector(distribution, plate))
                names.append(arg_name)
                continue
            if isinstance(spec, StructuredKernelArg):
                kernel = self._structured_kernel(spec, distribution, site, plate)
                args.append(kernel)
                names.append(arg_name)
                continue
            value = named.get(arg_name)
            if value is None:
                raise UnsupportedConstruct(
                    f"qvr-{self.planner.target}",
                    [f"family:{distribution.name}:structured_arg:{arg_name}"],
                )
            arg = self._arg(value, site, arg_name, plate, "")
            if isinstance(spec, StructuredDataArg):
                self._tensor_parameter_input(meta, arg_name, value, plate)
            args.append(arg)
            names.append(arg_name)
        return tuple(args), tuple(names)

    def _zero_vector(
        self, distribution: DistributionValue, plate: Plate
    ) -> IRArgBroadcast:
        """The all-zero vector over a draw's event axes.

        Parameters
        ----------
        distribution : DistributionValue
            The construction.
        plate : Plate
            The site's plate.

        Returns
        -------
        IRArgBroadcast
            Zero broadcast to the event shape.

        Raises
        ------
        UnsupportedConstruct
            If an event axis has no static extent.
        """
        sizes = tuple(
            dim.size for dim in plate.event_dims if isinstance(dim, DimStatic)
        )
        if not sizes or len(sizes) != len(plate.event_dims):
            raise UnsupportedConstruct(
                f"qvr-{self.planner.target}",
                [f"family:{distribution.name}:structured_arg:event-extent"],
            )
        return IRArgBroadcast(value=IRArgNumber(value=0.0), target_shape=sizes)

    def _structured_kernel(
        self,
        spec: StructuredKernelArg,
        distribution: DistributionValue,
        site: str,
        plate: Plate,
    ) -> IRArgKernel:
        """The covariance a structured kernel argument builds.

        The kernel reads the construction's length scale, amplitude and
        input locations under the names the spec declares, and its
        locations run along the draw's one event axis.

        Parameters
        ----------
        spec : StructuredKernelArg
            The family's kernel argument.
        distribution : DistributionValue
            The construction.
        site : str
            The site the call is at.
        plate : Plate
            The site's plate.

        Returns
        -------
        IRArgKernel
            The kernel argument, with the jitter every machine adds.

        Raises
        ------
        UnsupportedConstruct
            If the construction omits an argument the kernel reads, or
            the draw's event axis is not the axis of its locations.
        """
        named = dict(distribution.arguments)
        values: list[Value] = []
        for role in (spec.length_scale, spec.amplitude, spec.inputs):
            value = named.get(role)
            if value is None:
                raise UnsupportedConstruct(
                    f"qvr-{self.planner.target}",
                    [f"family:{distribution.name}:structured_arg:{role}"],
                )
            values.append(value)
        length_scale, amplitude, inputs = values
        kernel = self._kernel(
            spec.kernel,
            length_scale,
            amplitude,
            inputs,
            GAUSSIAN_PROCESS_JITTER,
            site,
            plate,
            "",
        )
        event = plate.event_dims
        if len(event) != 1 or not (
            isinstance(event[0], DimStatic) and event[0].size == kernel.grid_size
        ):
            raise UnsupportedConstruct(
                f"qvr-{self.planner.target}",
                [f"family:{distribution.name}:structured_arg:{spec.inputs}"],
            )
        return kernel

    def _kernel(
        self,
        kernel: str,
        length_scale: Value,
        amplitude: Value,
        inputs: Value,
        jitter: float,
        site: str,
        plate: Plate,
        morphism: str,
    ) -> IRArgKernel:
        """The wire form of a kernel covariance.

        Parameters
        ----------
        kernel : str
            The kernel's name.
        length_scale : Value
            The positive length scale.
        amplitude : Value
            The positive amplitude.
        inputs : Value
            The input locations: a vector of one-feature locations, or
            a matrix with one row of features per location.
        jitter : float
            The diagonal added to the covariance.
        site : str
            The site the call is at.
        plate : Plate
            The site's plate.
        morphism : str
            The morphism the site draws through, if any.

        Returns
        -------
        IRArgKernel
            The kernel, its hyperparameters and inputs in wire form.

        Raises
        ------
        UnsupportedConstruct
            If the inputs' type states no static number of locations or
            of features.
        """
        inputs = _unit_axis_source(inputs)
        type_ = annotated_type(inputs)
        shape = tensor_shape(type_) if type_ is not None else None
        extents = (
            tuple(
                size.value
                if isinstance(size, IndexLiteral) and isinstance(size.value, int)
                else None
                for size in shape[1]
            )
            if shape is not None
            else ()
        )
        if len(extents) not in (1, 2) or None in extents:
            raise UnsupportedConstruct(
                f"qvr-{self.planner.target}",
                [f"kernel:{kernel}:input-shape:{site}"],
            )
        grid_size = cast(int, extents[0])
        features = cast(int, extents[1]) if len(extents) == 2 else 1
        return IRArgKernel(
            length_scale=self._arg(length_scale, site, "length_scale", plate, morphism),
            amplitude=self._arg(amplitude, site, "amplitude", plate, morphism),
            inputs=self._arg(inputs, site, "inputs", plate, morphism),
            grid_size=grid_size,
            features=features,
            jitter=jitter,
        )

    def _class_index(
        self,
        morphism: str,
        meta: FamilyMeta,
        args: tuple[IRArg, ...],
        arg_names: tuple[str, ...],
        constraint: ConstraintSpec,
        site: str,
    ) -> tuple[tuple[IRArg, ...], ConstraintSpec]:
        """Restate a class-index draw's alphabet from its codomain.

        Parameters
        ----------
        morphism : str
            The morphism the site draws through, if any.
        meta : FamilyMeta
            The family's metadata.
        args : tuple[IRArg, ...]
            The arguments.
        arg_names : tuple[str, ...]
            Their names.
        constraint : ConstraintSpec
            The support read off the family.
        site : str
            The site.

        Returns
        -------
        tuple[tuple[IRArg, ...], ConstraintSpec]
            The arguments with the alphabet widened and the support
            over the codomain's elements.
        """
        outcome = class_index_outcome(meta)
        if outcome is None or not morphism:
            return args, constraint
        alphabet = _codomain_alphabet(morphism, self.ctx)
        if alphabet is None:
            return args, constraint
        width = alphabet.size
        if width < 2:
            raise UnsupportedConstruct(
                "qvr-lower",
                [
                    f"class-index:{site}:codomain-width:{width}: a "
                    f"{meta.qvr_name} draw through {morphism!r} "
                    f"needs a codomain naming at least two classes"
                ],
            )
        arg_dim = DimStatic(size=width - outcome.extent_offset, name=alphabet.name)
        out = list(args)
        for index, name in enumerate(arg_names):
            if name in outcome.alphabet_args:
                out[index] = _retarget_alphabet_arg(out[index], arg_dim, site, self.ctx)
        return tuple(out), CSIntegerInterval(lower=0, upper=width - 1)

    # ------------------------------------------------------------------
    # pure expressions

    def _expr(self, value: Value) -> LetExprNode:
        """A pure value as a let expression.

        Parameters
        ----------
        value : Value
            The value.

        Returns
        -------
        LetExprNode
            The expression the renderers translate.
        """
        return _expression(
            self._resolved(value) if self.measures else value,
            self.ctx.cards,
            self.planner.target,
            self.program.name,
        )

    # ------------------------------------------------------------------
    # inputs

    def inputs(self, body: tuple[IRNode, ...]) -> tuple[IRDataInput, ...]:
        """The plan's inputs.

        Parameters
        ----------
        body : tuple[IRNode, ...]
            The derived body, whose observations fix their inputs'
            supports and plates.

        Returns
        -------
        tuple[IRDataInput, ...]
            One input per entry-point parameter, grouped by role as
            the targets declare them: the program's domain, its
            scalars, index maps, observations, parameter maps, and
            data.
        """
        groups: dict[str, list[IRDataInput]] = {
            "domain": [],
            "scalar": [],
            "index_map": [],
            "observation": [],
            "map": [],
            "data": [],
        }
        for parameter in self.entry.parameters:
            node = self._input(parameter, body)
            if parameter.role in ("weight", "bias", "table"):
                groups["map"].append(node)
            elif parameter.role in ("kernel-input",):
                groups["data"].append(node)
            else:
                groups[parameter.role].append(node)
        return tuple(
            node
            for role in ("domain", "scalar", "index_map", "observation", "map", "data")
            for node in groups[role]
        )

    def _input(
        self, parameter: ProgramParameter, body: tuple[IRNode, ...]
    ) -> IRDataInput:
        """One input.

        Parameters
        ----------
        parameter : ProgramParameter
            The entry-point parameter.
        body : tuple[IRNode, ...]
            The derived body.

        Returns
        -------
        IRDataInput
            The input, typed by the parameter and constrained by its
            role and use.
        """
        name = parameter.name
        if parameter.role == "observation" and name in self.observed:
            node = self.observed[name]
            return IRDataInput(name=name, constraint=node.constraint, plate=node.plate)
        if parameter.role == "index_map":
            # The map sends each row of the observation's plate to a
            # group of the enclosing block's grouping plate, so it is
            # indexed by the rows and bounded by the groups.
            upper = None
            batch: tuple[Dim, ...] = ()
            for node in _walk(body):
                if not isinstance(node, IRMarginalize):
                    continue
                observe = next(
                    (
                        inner
                        for inner in node.scope
                        if isinstance(inner, IRObserve) and inner.via == name
                    ),
                    None,
                )
                if observe is None:
                    continue
                batch = observe.plate.batch_dims
                groups = node.plate.batch_dims
                if len(groups) == 1 and isinstance(groups[0], DimStatic):
                    upper = groups[0].size
                break
            constraint: ConstraintSpec = (
                CSNonnegativeInteger()
                if upper is None
                else CSIntegerInterval(lower=0, upper=max(upper - 1, 0))
            )
            return IRDataInput(
                name=name,
                constraint=constraint,
                plate=Plate(event_dims=(), batch_dims=batch),
            )
        if name in self.structured_inputs:
            constraint, plate = self.structured_inputs[name]
            return IRDataInput(name=name, constraint=constraint, plate=plate)
        if name in self.param_map_inputs:
            return IRDataInput(
                name=name, constraint=CSReal(), plate=self.param_map_inputs[name]
            )
        dims = _typed_dims(parameter.type, parameter.axes)
        if (
            parameter.per_row
            and len(dims) > 1
            and self.planner.target not in _PER_ROW_VECTOR_TARGETS
        ):
            raise UnsupportedConstruct(
                f"qvr-{self.planner.target}",
                [
                    f"data:per-row-vector-parameter:{name}: the input fills a "
                    f"vector-valued family parameter with one vector per row of "
                    f"a plate, which {self.planner.target} has no rendering for"
                ],
            )
        if parameter.role == "domain":
            # The program's input is one value of its domain: the
            # factor's width is the input's event.
            plate = Plate(event_dims=dims, batch_dims=())
            return IRDataInput(
                name=name,
                constraint=_apply_declared_bounds(CSReal(), plate, self.ctx, name),
                plate=plate,
            )
        plate = Plate(event_dims=(), batch_dims=dims)
        constraint = (
            CSNonnegativeInteger()
            if parameter.constraint == "nonnegative"
            else self._position_constraint(parameter)
        )
        return IRDataInput(name=name, constraint=constraint, plate=plate)

    def _position_constraint(self, parameter: ProgramParameter) -> ConstraintSpec:
        """The support of an input, a position's being its type's range.

        Parameters
        ----------
        parameter : ProgramParameter
            The entry-point parameter, at its erased type.

        Returns
        -------
        ConstraintSpec
            The interval of a parameter each entry of which is a position,
            and the scalar carrier of any other.

        Raises
        ------
        UnsupportedConstruct
            If the program leaves the number of positions open, or the
            target cannot declare or check the positions a product holds.
        """
        name, target = parameter.name, self.planner.target
        leaves = self.positions.get(name, ())
        for leaf in leaves:
            if leaf.size is None:
                raise UnsupportedConstruct(
                    f"qvr-{target}",
                    [
                        f"data:open-position:{name}: the input is an element of "
                        f"{leaf.type}, whose number of elements the program leaves "
                        f"to its data, so its range cannot be declared"
                    ],
                )
        components = product_components(parameter.type)
        if components is None:
            if leaves and not leaves[0].path:
                return CSIntegerInterval(lower=0, upper=cast(int, leaves[0].size) - 1)
            if leaves:
                raise UnsupportedConstruct(
                    f"qvr-{target}",
                    [
                        f"data:array-of-products:{name}: each entry of the input is "
                        f"a product; declare one array parameter for each component"
                    ],
                )
            return scalar_carrier_constraint(parameter.type)
        if target in _SINGLE_CARRIER_TARGETS or any(
            len(leaf.path) > 1 for leaf in leaves
        ):
            raise UnsupportedConstruct(
                f"qvr-{target}",
                [
                    f"data:product-parameter:{name}: {target} has no declaration of "
                    f"an input that holds {len(components)} components; declare one "
                    f"parameter for each component"
                ],
            )
        if all(scalar_carrier_constraint(item) == CSInteger() for item in components):
            return CSInteger()
        return scalar_carrier_constraint(parameter.type)

    def position_checks(
        self, inputs: tuple[IRDataInput, ...]
    ) -> tuple[IRDeterministic, ...]:
        """The checks that each input's positions are in their types' ranges.

        Stan declares the range with the input. Every other target reads its
        data unchecked, where a position out of range selects no element: an
        array indexed from its end answers ``-1``, and a comparison with each
        position but the last answers any other number with the last case.

        Parameters
        ----------
        inputs : tuple[IRDataInput, ...]
            The plan's inputs.

        Returns
        -------
        tuple[IRDeterministic, ...]
            One check per position, bound to a name nothing reads.
        """
        if self.planner.target in _DECLARED_RANGE_TARGETS:
            return ()
        taken = _local_names(self.computation.body) | {item.name for item in inputs}
        checks: list[IRDeterministic] = []
        for item in inputs:
            for leaf in self.positions.get(item.name, ()):
                if leaf.size is None:
                    continue
                value: LetExprNode = LetExprVar(name=item.name)
                for index in leaf.path:
                    value = LetExprIndex(
                        array=value,
                        indices=(LetExprLiteral(value=float(index), integral=True),),
                    )
                checks.append(
                    IRDeterministic(
                        name=_fresh_local("_".join((item.name, "in", "range")), taken),
                        expr=LetExprCall(
                            func=FINITE_POSITION,
                            args=(
                                value,
                                LetExprLiteral(value=0.0, integral=True),
                                LetExprLiteral(
                                    value=float(leaf.size - 1), integral=True
                                ),
                            ),
                        ),
                        constraint=CSInteger(),
                        plate=item.plate,
                    )
                )
        return tuple(checks)


# ---------------------------------------------------------------------------
# module-level helpers


def _collect_site_steps(
    steps: Sequence[ProgramStep],
    out: dict[str, SampleStep | ObserveStep | MarginalizeStep],
) -> None:
    """Index a program's draws by the site each binds.

    Parameters
    ----------
    steps : Sequence[ProgramStep]
        The steps, searched through marginalization scopes.
    out : dict[str, SampleStep | ObserveStep | MarginalizeStep]
        The index, extended in place.
    """
    for step in steps:
        if isinstance(step, SampleStep):
            for name in step.vars:
                out[name] = step
        elif isinstance(step, ObserveStep):
            for name in step.vars:
                out[name] = step
        elif isinstance(step, MarginalizeStep):
            out[step.var] = step
            _collect_site_steps(step.scope, out)


def _collect_factor_axes(
    steps: Sequence[ProgramStep], out: dict[str, tuple[str, ...]]
) -> None:
    """Index a program's ``factor`` lets by the objects their binders range over.

    Parameters
    ----------
    steps : Sequence[ProgramStep]
        The steps, searched through marginalization scopes.
    out : dict[str, tuple[str, ...]]
        The index, extended in place: each let whose value is a
        ``factor`` over named objects, mapped to those objects in
        binder order.
    """
    for step in steps:
        if isinstance(step, LetStep) and isinstance(step.value, LetExprFactor):
            indices = tuple(binder.index for binder in step.value.binders)
            if all(isinstance(index, TypeName) for index in indices):
                out[step.name] = tuple(cast(TypeName, index).name for index in indices)
        elif isinstance(step, MarginalizeStep):
            _collect_factor_axes(step.scope, out)


def _positioned(
    base: DistributionValue, pushforward: DistributionValue
) -> DistributionValue:
    """A pushforward's base law at the pushforward's positions.

    Parameters
    ----------
    base : DistributionValue
        The base law.
    pushforward : DistributionValue
        The pushforward.

    Returns
    -------
    DistributionValue
        The base law plated as the pushforward is, when the pushforward
        carries the plate; the base law itself when it does.

    Raises
    ------
    UnsupportedConstruct
        If both carry a plate.
    """
    if pushforward.plate.empty:
        return base
    if not base.plate.empty:
        raise UnsupportedConstruct("qvr-lower", [f"pushforward:plate:{base.name}"])
    return base.with_(plate=pushforward.plate, result_type=pushforward.result_type)


def _site_and_distribution(
    request: EffectRequest,
    target: str,
    *,
    resolve: Callable[[Value], Value] | None = None,
) -> tuple[SiteValue, DistributionValue]:
    """The site and construction of a sample request.

    Parameters
    ----------
    request : EffectRequest
        The request.
    target : str
        The transpile target, for the diagnostic.
    resolve : callable or None
        Read back a bound local distribution for a static target.

    Returns
    -------
    tuple[SiteValue, DistributionValue]
        The site and the family construction drawn from.

    Raises
    ------
    UnsupportedConstruct
        If the request's arguments are not a site and a construction.
    """
    if len(request.arguments) == 2:
        site, value = request.arguments
        if resolve is not None and target == "stan":
            value = resolve(value)
        if isinstance(site, SiteValue) and isinstance(value, DistributionValue):
            return site, value
    raise UnsupportedConstruct(f"qvr-{target}", ["qiec:sample:unstructured"])


def _returned_names(value: Value) -> tuple[str, ...] | None:
    """The names a return value lists.

    Parameters
    ----------
    value : Value
        The returned value.

    Returns
    -------
    tuple[str, ...] | None
        The bound names, or ``None`` when the value is not a binding
        or a tuple of bindings.
    """
    if isinstance(value, Var):
        return (value.local.name,)
    if isinstance(value, TupleValue) and all(
        isinstance(item, Var) for item in value.items
    ):
        return tuple(item.local.name for item in value.items if isinstance(item, Var))
    return None


_MARGINAL_REDUCTIONS: dict[str, str] = {
    handler: reduction for (_, reduction), handler in MARGINAL_HANDLERS.items()
}
"""Each marginalization's enumeration handler, with the reduction it applies."""


def _dim_names(plate: Plate) -> tuple[str, ...]:
    """The axis names of a plate, batch dimensions first.

    Parameters
    ----------
    plate : Plate
        The plate.

    Returns
    -------
    tuple[str, ...]
        One name per dimension.
    """
    return tuple(str(dim.name) for dim in (*plate.batch_dims, *plate.event_dims))


#: The targets that render a family parameter filled by host data holding
#: one vector per row of the draw's plate: their array libraries read the
#: per-row matrix and broadcast it against the plate as the checked
#: program does. Every other target refuses such a program.
_PER_ROW_VECTOR_TARGETS: frozenset[str] = frozenset({"edward2", "numpyro", "pyro"})


def _dim(size: IndexTerm, name: str) -> Dim:
    """A plate dimension from an index term.

    Parameters
    ----------
    size : IndexTerm
        The extent.
    name : str
        The axis's name.

    Returns
    -------
    Dim
        A static dimension for a literal extent, a dynamic one for a
        variable.
    """
    if isinstance(size, IndexLiteral) and isinstance(size.value, int):
        return DimStatic(size=size.value, name=name)
    if isinstance(size, IndexVariable):
        return DimDynamic(size_name=size.name, name=name)
    raise UnsupportedConstruct("qvr-lower", [f"axis:unknown-cardinality:{name}"])


def _renamed_dim(dim: Dim, name: str) -> Dim:
    """A plate dimension of the same extent under another name.

    Parameters
    ----------
    dim : Dim
        The dimension.
    name : str
        The new name.

    Returns
    -------
    Dim
        The dimension, named ``name``.

    Raises
    ------
    TypeError
        If ``dim`` is neither a static nor a dynamic dimension.
    """
    if isinstance(dim, DimStatic):
        return DimStatic(size=dim.size, name=name)
    if isinstance(dim, DimDynamic):
        return DimDynamic(size_name=dim.size_name, name=name)
    raise TypeError(f"unknown plate dimension {type(dim).__name__}")


def _axis_dim(axis: PlateAxis) -> Dim:
    """A plate dimension from a plate axis.

    Parameters
    ----------
    axis : PlateAxis
        The axis.

    Returns
    -------
    Dim
        The dimension, named after the axis.
    """
    return _dim(axis.size, axis.name)


def _plate_of(
    plate: PlateShape,
    marginalized: bool,
    meta: FamilyMeta,
    distribution: DistributionValue,
    walk: _ProgramWalk,
) -> Plate:
    """The IR plate of a construction.

    Parameters
    ----------
    plate : PlateShape
        The construction's plate.
    marginalized : bool
        Whether the construction is a marginalized latent's.
    meta : FamilyMeta
        The family's metadata.
    distribution : DistributionValue
        The construction.
    walk : _ProgramWalk
        The walk, for the support tables.

    Returns
    -------
    Plate
        Batch and event dimensions named after the axes.
    """
    del marginalized, walk
    event = tuple(_axis_dim(axis) for axis in plate.event)
    record = FAMILIES.get(distribution.name)
    if not plate.event and record is not None and record.name in _SAMPLE_EVENT_FAMILIES:
        # A multivariate normal's or a Wishart's own event axes are those
        # of its sample, which an unplated construction's type states.
        sampled = sampled_element(distribution.result_type)
        dims = _typed_dims(sampled, ()) if sampled is not None else ()
        if len(dims) >= record.event_rank:
            event = dims[len(dims) - record.event_rank :]
    if meta.qvr_name == "LKJCholesky" and len(event) == 2 and event[0] == event[1]:
        # A correlation factor is square over one axis, which the
        # plan states once.
        event = event[:1]
    return Plate(
        event_dims=event,
        batch_dims=tuple(_axis_dim(axis) for axis in plate.batch),
    )


def _typed_dims(type_: TypeExpr, axes: tuple[str, ...]) -> tuple[Dim, ...]:
    """The dimensions a tensor type states.

    Parameters
    ----------
    type_ : TypeExpr
        The type.
    axes : tuple[str, ...]
        The dimensions' names, when known.

    Returns
    -------
    tuple[Dim, ...]
        One dimension per tensor axis, named by ``axes`` or by
        position; none for a scalar.
    """
    shape = tensor_shape(type_)
    if shape is None:
        return ()
    return tuple(
        _dim(size, axes[index] if index < len(axes) else f"axis{index}")
        for index, size in enumerate(shape[1])
    )


def _element_type(type_: TypeExpr) -> TypeExpr:
    """The element of a tensor type, or the type itself.

    Parameters
    ----------
    type_ : TypeExpr
        The type.

    Returns
    -------
    TypeExpr
        The scalar type.
    """
    shape = tensor_shape(type_)
    return shape[0] if shape is not None else type_


#: The families whose ``scale_tril`` factor a target receives multiplied
#: out, as the matrix it names the factor of.
_FACTOR_FAMILIES: frozenset[str] = frozenset({"MultivariateNormal", "Wishart"})

#: The targets whose libraries take a multivariate normal's and a
#: Wishart's Cholesky factor itself, so a factor known only at run time
#: reaches them as written: Stan's `multi_normal_cholesky` and a Wishart
#: scale `multiply_lower_tri_self_transpose(L)`, the `scale_tril=` of
#: NumPyro and Pyro, and PyMC's `chol=` with a Wishart scale `L @ L.T`.
_RUNTIME_FACTOR_TARGETS: frozenset[str] = frozenset(
    {"ir", "numpyro", "pymc", "pyro", "stan"}
)

_EVERY_TARGET: frozenset[str] = frozenset(
    {
        "ir",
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
    }
)

#: The targets whose library takes each alternative parameterization as
#: written, keyed by family and parameter. Every other target receives a
#: literal precision matrix inverted and refuses anything else.
#: Why a target refuses an alternative parameterization, where the
#: general advice does not apply.
_ALTERNATIVE_REFUSAL_REASONS: dict[tuple[str, str, str], str] = {
    ("Bernoulli", "logits", "bugs"): (
        "; its `dbern` takes a probability, whose complement "
        "`1 - ilogit(l)` keeps none of its digits once the probability "
        "rounds to within an ulp of one, and the mass written from the "
        "logits needs a zeros-trick carrier BUGS has no data block to "
        "bind, so no stable spelling exists"
    ),
}

_NATIVE_ALTERNATIVES: dict[tuple[str, str], frozenset[str]] = {
    ("Bernoulli", "logits"): frozenset(
        {
            "ir",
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
        }
    ),
    ("Binomial", "logits"): frozenset(
        {"ir", "edward2", "numpyro", "pymc", "pyro", "stan", "turing"}
    ),
    ("Geometric", "logits"): frozenset({"ir", "edward2", "numpyro", "pyro"}),
    ("ContinuousBernoulli", "logits"): frozenset({"ir"}),
    ("NegativeBinomial", "logits"): frozenset({"ir", "edward2", "pyro"}),
    ("MultivariateNormal", "covariance_matrix"): _EVERY_TARGET,
    ("MultivariateNormal", "precision_matrix"): frozenset(
        {"ir", "bugs", "jags", "numpyro", "pymc", "pyro", "stan"}
    ),
    ("Wishart", "covariance_matrix"): _EVERY_TARGET,
    ("Wishart", "precision_matrix"): frozenset({"ir", "numpyro", "pyro"}),
}


def _matrix_literal(rows: list[list[float]]) -> IRArgMatrix:
    """A literal matrix argument from its rows of numbers.

    Parameters
    ----------
    rows : list[list[float]]
        The rows.

    Returns
    -------
    IRArgMatrix
        The literal.
    """
    return IRArgMatrix(
        rows=tuple(
            IRArgList(elements=tuple(IRArgNumber(value=value) for value in row))
            for row in rows
        )
    )


def _literal_cholesky(matrix: IRArgMatrix) -> IRArgMatrix | None:
    """The lower Cholesky factor of a literal positive-definite matrix.

    Parameters
    ----------
    matrix : IRArgMatrix
        The matrix, square and symmetric with numeric entries.

    Returns
    -------
    IRArgMatrix | None
        Its lower Cholesky factor in double precision, or ``None`` when
        an entry is not a number or the matrix is not positive definite.
    """
    if not all(
        isinstance(entry, IRArgNumber) for row in matrix.rows for entry in row.elements
    ):
        return None
    rows = [
        [cast(IRArgNumber, entry).value for entry in row.elements]
        for row in matrix.rows
    ]
    size = len(rows)
    factor = [[0.0] * size for _ in range(size)]
    for i in range(size):
        for j in range(i + 1):
            partial = rows[i][j] - sum(factor[i][k] * factor[j][k] for k in range(j))
            if i == j:
                if partial <= 0.0:
                    return None
                factor[i][j] = partial**0.5
            else:
                factor[i][j] = partial / factor[j][j]
    return _matrix_literal(factor)


def _literal_inverse(matrix: IRArgMatrix) -> IRArgMatrix | None:
    """The inverse of a literal matrix, by Gauss-Jordan elimination.

    Parameters
    ----------
    matrix : IRArgMatrix
        The matrix, square with numeric entries.

    Returns
    -------
    IRArgMatrix | None
        Its inverse in double precision, or ``None`` when an entry is not
        a number, the matrix is not square, or it is singular.
    """
    if not all(
        isinstance(entry, IRArgNumber) for row in matrix.rows for entry in row.elements
    ):
        return None
    rows = [
        [cast(IRArgNumber, entry).value for entry in row.elements]
        for row in matrix.rows
    ]
    size = len(rows)
    if any(len(row) != size for row in rows):
        return None
    work = [
        [*row, *(1.0 if column == index else 0.0 for column in range(size))]
        for index, row in enumerate(rows)
    ]
    for column in range(size):
        pivot = max(range(column, size), key=lambda row: abs(work[row][column]))
        if work[pivot][column] == 0.0:
            return None
        work[column], work[pivot] = work[pivot], work[column]
        lead = work[column][column]
        work[column] = [value / lead for value in work[column]]
        for row in range(size):
            if row != column and work[row][column] != 0.0:
                factor = work[row][column]
                work[row] = [
                    value - factor * pivot_value
                    for value, pivot_value in zip(work[row], work[column], strict=True)
                ]
    return IRArgMatrix(
        rows=tuple(
            IRArgList(elements=tuple(IRArgNumber(value=value) for value in row[size:]))
            for row in work
        )
    )


def _unit_axis_source(value: Value) -> Value:
    """The vector a value lifts by a trailing axis of extent one.

    A family parameter that declares ``unit_trailing_axis`` reads a
    value one rank short as having a trailing axis of extent one; the
    elaboration writes that reading as the comprehension whose entry at
    ``i`` is the one-element tensor holding the value's entry at ``i``.
    A target reads the vector itself.

    Parameters
    ----------
    value : Value
        The argument.

    Returns
    -------
    Value
        The lifted vector for such a comprehension, else the value.
    """
    if not isinstance(value, Comprehension):
        return value
    body = value.body
    if not (isinstance(body, TensorValue) and len(body.items) == 1):
        return value
    entry = body.items[0]
    if (
        isinstance(entry, Gather)
        and isinstance(entry.index, Var)
        and entry.index.local.name == value.binder.name
        and value.binder not in free_locals(entry.value)
    ):
        return entry.value
    return value


#: The families an unplated construction of which is planned over its
#: sample's own event axes, as an ``[over=...]`` clause would name them.
_SAMPLE_EVENT_FAMILIES: frozenset[str] = frozenset(
    {"MultivariateNormal", "LowRankMVN", "Wishart", "GP"}
)


def _reads_affine_map(value: Value) -> bool:
    """Whether a value reads a row block of a parameter map.

    Parameters
    ----------
    value : Value
        The value.

    Returns
    -------
    bool
        ``True`` when an `AffineMap` occurs in it, under primitives,
        tensors, gathers, lets and comprehensions.
    """
    if isinstance(value, AffineMap):
        return True
    if isinstance(value, PrimitiveApplication):
        return any(_reads_affine_map(item) for item in value.arguments)
    if isinstance(value, TensorValue):
        return any(_reads_affine_map(item) for item in value.items)
    if isinstance(value, Gather):
        return _reads_affine_map(value.value) or _reads_affine_map(value.index)
    if isinstance(value, LetValue):
        return _reads_affine_map(value.body) or any(
            _reads_affine_map(binding.value) for binding in value.bindings
        )
    if isinstance(value, Comprehension):
        return _reads_affine_map(value.body)
    return False


def _is_marginal_helper(computation: NamedComputation) -> bool:
    """Whether a computation is the helper a ``marginalize`` step generates.

    Elaboration records the helper of ``marginalize z`` in program ``p``
    at the origin ``("programs", p, "marginals", z)`` and names it
    ``marginal_helper_name(p, z)``.

    Parameters
    ----------
    computation : NamedComputation
        A computation of the checked module.

    Returns
    -------
    bool
        Whether its origin is a marginalization's and its name is exactly
        the helper that marginalization generates.
    """
    path = computation.origin.structural_path
    if not (
        len(path) == 4
        and path[0] == "programs"
        and path[2] == "marginals"
        and isinstance(path[1], str)
        and isinstance(path[3], str)
    ):
        return False
    return split_module(computation.name)[1] == marginal_helper_name(path[1], path[3])


def _literal_extents(root: object) -> dict[str, int]:
    """The axes a plan's factors range over by a literal extent.

    A comprehension over an extent no declared object has, such as a
    tabulation over a finite type, reads back as a factor whose axis is the
    extent's numeral, and that numeral is its own cardinality.

    Parameters
    ----------
    root : object
        IR nodes.

    Returns
    -------
    dict[str, int]
        Each numeral axis name of a factor binder, with its value.
    """
    found: dict[str, int] = {}
    stack: list[object] = [root]
    while stack:
        node = stack.pop()
        if isinstance(node, tuple):
            stack.extend(node)
        elif isinstance(node, LetFactorBinder):
            if isinstance(node.index, TypeName) and node.index.name.isdigit():
                found[node.index.name] = int(node.index.name)
        elif isinstance(node, dx.Model):
            stack.extend(getattr(node, name) for name in type(node).__field_specs__)
    return found


def _spread_literal(value: Comprehension) -> tuple[int | float, tuple[int, ...]] | None:
    """A literal spread over a vector, as the literal and the shape.

    A single literal a construction spreads over a vector parameter,
    ``Dirichlet(1.0)`` over an axis, is a comprehension of the literal,
    which is a broadcast on the wire.

    Parameters
    ----------
    value : Comprehension
        The comprehension.

    Returns
    -------
    tuple[int | float, tuple[int, ...]] | None
        The literal and the shape, or ``None`` when the body is not a
        literal or a spread itself, or an extent is open.
    """
    if not isinstance(value.extent, IndexLiteral) or not isinstance(
        value.extent.value, int
    ):
        return None
    body = value.body
    if isinstance(body, LiteralValue) and isinstance(body.value, int | float):
        return body.value, (value.extent.value,)
    if isinstance(body, Comprehension):
        inner = _spread_literal(body)
        if inner is not None:
            literal, shape = inner
            return literal, (value.extent.value, *shape)
    return None


def _lower_static(argument: StaticArgument) -> IRQiecStatic:
    """A static argument as structural IR.

    Parameters
    ----------
    argument : StaticArgument
        The argument.

    Returns
    -------
    IRQiecStatic
        Its IR form.
    """
    lowered = _convert(argument)
    assert isinstance(lowered, IRQiecStatic)
    return lowered


def _referenced(value: Value) -> Iterator[str]:
    """The bindings a value reads, in order of appearance.

    Parameters
    ----------
    value : Value
        The value.

    Yields
    ------
    str
        Each referenced local's name.
    """
    if isinstance(value, Var):
        yield value.local.name
        return
    for name in type(value).__field_specs__:
        field = getattr(value, name)
        if isinstance(field, tuple):
            for item in field:
                if isinstance(item, QiecModel):
                    yield from _referenced(item)  # type: ignore[arg-type]
        elif isinstance(field, QiecModel):
            yield from _referenced(field)  # type: ignore[arg-type]


def _leaves(value: Value) -> tuple[Value, ...]:
    """The values a tuple holds, at any depth of nesting.

    Parameters
    ----------
    value : Value
        The value.

    Returns
    -------
    tuple[Value, ...]
        The components of a tuple and of the tuples in it, or the value
        itself when it is no tuple.
    """
    if isinstance(value, TupleValue):
        return tuple(leaf for item in value.items for leaf in _leaves(item))
    return (value,)


def _walk(body: tuple[IRNode, ...]) -> Iterator[IRNode]:
    """Every node of a body, descending into scopes.

    Parameters
    ----------
    body : tuple[IRNode, ...]
        The body.

    Yields
    ------
    IRNode
        The nodes in order.
    """
    for node in body:
        yield node
        if isinstance(node, IRMarginalize):
            yield from _walk(node.scope)


def checked_module(
    module: Module, *, target: str, require_target_runtime: bool = True
) -> QiecModule | None:
    """Elaborate and check a module at the lowering boundary.

    A source with nothing to elaborate takes no checking path. Otherwise
    the elaboration constructs the complete
    :class:`~quivers.qiec.QiecModule` and ``validate_module`` independently
    checks its nominal declarations, static scopes, effect rows, and every
    computation type. Capability analysis is deliberately separate: the
    lowering always retains the complete typed module, and a selected
    renderer uses
    :func:`quivers.transpile.qiec_ir.analyze_qiec_capabilities` to determine
    whether it can preserve each feature.

    Parameters
    ----------
    module : Module
        The parsed module.
    target : str
        The transpile target, for diagnostics.
    require_target_runtime : bool
        Whether to reject host-only runtime capabilities before deriving a
        target plan. Disable this only when retaining the checked QIEC graph
        for reference execution without a target-oriented plan.

    Returns
    -------
    QiecModule | None
        The checked module, or ``None`` when the source has nothing to
        elaborate.

    Raises
    ------
    UnsupportedConstruct
        If a program uses a form the elaboration does not admit; the
        construct is reported the way a renderer reports one it cannot
        emit.
    QiecDiagnosticError
        If a QIEC declaration is rejected.
    """
    checked = _checked_source(module, target, require_target_runtime)
    if require_target_runtime and checked is not None and not checked.gap:
        preparation = _TargetPreparation(checked, module, target)
        _refuse_host_runtime_calls(module, preparation.module, target)
    return checked


def _checked_source(
    module: Module, target: str, require_target_runtime: bool
) -> QiecModule | None:
    """Elaborate without applying target transformations or capability checks."""
    if require_target_runtime and not has_qiec_surface(module):
        _check_theory_layer(module, None)
        return None
    try:
        qiec_module: QiecModule = lower_qvr_to_qiec(module)
    except QiecDiagnosticError as error:
        if error.code == GAP_CODE:
            # A program using a chart or a network morphism has no
            # elaboration yet. Record the gap on the partial module so a
            # checked-only plan can preserve it and target lowering can
            # report it before projecting the module.
            partial = lower_qvr_to_qiec(module, elaborate_programs=False)
            _check_theory_layer(module, partial)
            _refuse_holes(partial, target, module.spellings)
            validate_module(partial)
            return partial.with_(gap=error.message)
        if error.code != "qiec-program" and error.program is None:
            raise
        raise UnsupportedConstruct(
            f"qvr-{target}", [_elaboration_kind(error.code, error.message)]
        ) from error
    _check_theory_layer(module, qiec_module)
    _refuse_holes(qiec_module, target, module.spellings)
    validate_module(qiec_module)
    return qiec_module


def _check_theory_layer(source: Module, checked: QiecModule | None) -> None:
    """Check a module's theories, views, models, and semiring instances at the boundary.

    They denote no run-time code, so every target renders the module
    without them; their checks still hold for what is transpiled.

    Parameters
    ----------
    source : Module
        The parsed module.
    checked : QiecModule or None
        Its checked core, whose types and computations interpret models.

    Raises
    ------
    QiecDiagnosticError
        With code ``qiec-theory``, at the first declaration the theory layer
        refuses, or ``qiec-semiring``, at the first semiring instance that
        does not satisfy its theory.
    """
    layer = TheoryLayer()
    for statement in source.statements:
        if isinstance(statement, THEORY_STATEMENT_TYPES):
            layer.add(statement)
    if not layer.declarations:
        return
    try:
        layer.check(checked)
    except TheoryError as error:
        raise QiecDiagnosticError(
            error.message,
            code="qiec-theory",
            file="<source>",
            line=error.line,
            column=error.col,
        ) from error
    for instance in declared_instances(source.statements).values():
        theory = layer.theories.get(instance.theory)
        try:
            if theory is None:
                raise SemiringError(
                    f"semiring {instance.name!r} instantiates {instance.theory!r}, "
                    "which is not a theory in scope",
                    instance.line,
                    instance.col,
                )
            check_instance(instance, theory)
        except SemiringError as error:
            raise QiecDiagnosticError(
                error.message,
                code="qiec-semiring",
                file="<source>",
                line=error.line,
                column=error.col,
            ) from error


def _refuse_holes(module: QiecModule, target: str, spellings: Spellings | None) -> None:
    """Refuse a module with typed holes for every target.

    A hole is a stuck term with no compiled form, so no target can render
    one; the refusal lists every hole of the module.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    target : str
        The target, named in the refusal.
    spellings : Spellings | None
        How the source's scopes write the names a goal mentions.

    Raises
    ------
    UnsupportedConstruct
        With one ``hole:<name>`` kind per hole, explained by its goal and
        position.
    """
    holes = hole_sites(module, name_writer(spellings), instance_names(module))
    if holes:
        raise UnsupportedConstruct(
            f"qvr-{target}", [f"hole:{hole.name}: {hole.render()}" for hole in holes]
        )


def _first_order(module: QiecModule, target: str) -> QiecModule:
    """The first-order module a target reads.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    target : str
        The target, named in a refusal.

    Returns
    -------
    QiecModule
        The module with its rows and functions eliminated.

    Raises
    ------
    UnsupportedConstruct
        If the module has no first-order form, naming the computation.
    """
    try:
        return first_order_module(module)
    except EliminationError as error:
        raise UnsupportedConstruct(
            f"qvr-{target}", [f"first-order:{error.computation}"]
        ) from error


def _target_core(module: QiecModule, target: str) -> QiecModule:
    """The first-order module in the numbers and kernels a target computes.

    Parameters
    ----------
    module : QiecModule
        The checked first-order module.
    target : str
        The target.

    Returns
    -------
    QiecModule
        The module with each complex family drawn through the real family
        its coordinates follow, its complex values pairs of reals where
        the target has no complex numbers, and each kernel the target
        does not compute that reads no operand folded to its literal
        value.

    Raises
    ------
    UnsupportedConstruct
        If a complex family's real construction or a complex form's
        lowering to pairs of reals cannot be stated, naming it.
    """
    try:
        constructed = real_constructions(module)
    except ComplexLawError as error:
        kinds = [f"{error.kind}: {error.reason}"]
        raise UnsupportedConstruct(f"qvr-{target}", kinds) from error
    return closed_kernel_literals(
        _draws_named_by_site(_real_pairs(constructed, target)),
        lambda kernel: isinstance(
            TENSOR_KERNELS[kernel].spelling(target), KernelNative
        ),
    )


def _draws_named_by_site(module: QiecModule) -> QiecModule:
    """A module in which each draw is bound under its site's name.

    A target has one namespace for a program's sites and its bindings, and
    names a draw by its site. The core keeps the two apart: a step whose
    draw is read at another type binds the draw under a generated name and
    the value read under the step's own, which is also the site's. Here
    the draw's binder takes the site's name and the binding that had it a
    fresh one. Bound names carry no meaning, so the module denotes what it
    did.

    Parameters
    ----------
    module : QiecModule
        The checked first-order module.

    Returns
    -------
    QiecModule
        The module, each computation with such a draw renamed.
    """
    return module.with_(
        computations=tuple(
            _with_draws_named(computation) for computation in module.computations
        )
    )


def _with_draws_named(computation: NamedComputation) -> NamedComputation:
    """A computation with each draw's binder named by its site.

    Parameters
    ----------
    computation : NamedComputation
        The computation.

    Returns
    -------
    NamedComputation
        The computation itself when every draw's binder has its site's
        name or no other binding has it.
    """
    names = _local_names(computation.body) | {
        parameter.name for parameter in computation.parameters
    }
    renamed: dict[str, str] = {}
    for node in nodes(computation.body):
        if not isinstance(node, Bind):
            continue
        first = node.first
        while isinstance(first, WithTraceAddresses):
            first = first.body
        if not isinstance(first, Perform) or first.request.effect.name != "Random":
            continue
        site = next(
            (item for item in first.request.arguments if isinstance(item, SiteValue)),
            None,
        )
        if site is None or site.label == node.binder.name or site.label not in names:
            continue
        fresh = f"{site.label}_read"
        while fresh in names:
            fresh += "_"
        names.add(fresh)
        renamed[node.binder.name] = site.label
        renamed[site.label] = fresh
    if not renamed:
        return computation

    def rule(original: object, rebuilt: object) -> object:
        """Rename a local.

        Parameters
        ----------
        original : object
            The node before rewriting.
        rebuilt : object
            The node over its rewritten children.

        Returns
        -------
        object
            The renamed local, or the node.
        """
        if isinstance(rebuilt, Local) and rebuilt.name in renamed:
            return rebuilt.with_(name=renamed[rebuilt.name])
        return rebuilt

    return computation.with_(body=rewrite(computation.body, rule))


def _real_pairs(module: QiecModule, target: str) -> QiecModule:
    """The module a target reads, its complex values pairs of reals where
    the target has no complex numbers.

    Parameters
    ----------
    module : QiecModule
        The checked first-order module.
    target : str
        The target.

    Returns
    -------
    QiecModule
        The module itself for a target that declares complex numbers,
        else its rewrite with every complex value a pair of reals.

    Raises
    ------
    UnsupportedConstruct
        If a complex form has no lowering to pairs of reals, naming it.
    """
    if capabilities_for_target(target).supports("complex"):
        return module
    try:
        return real_pairs(module)
    except ComplexPairError as error:
        kinds = [f"{error.kind}: {error.reason}"]
        raise UnsupportedConstruct(f"qvr-{target}", kinds) from error


def _select_outcome_scope(
    module: QiecModule, source: Module, selected: str | None = None
) -> QiecModule:
    """Restrict the native chart capability check to the selected export."""
    if not module.entries:
        return module
    return outcome_target_scope(module, selected or pick_program(source).name)


#: A diagnostic that leads with a structured kind, `family:X: ...` or
#: `let:call:unknown:x; ...`, spells its own kind.
_STRUCTURED_LEAD = re.compile(r"^[a-z][a-z-]*:[^\s]")


def _elaboration_kind(code: str, message: str) -> str:
    """The refusal kind an elaboration diagnostic reports as.

    Parameters
    ----------
    code : str
        The diagnostic's code.
    message : str
        Its message.

    Returns
    -------
    str
        The message when it leads with a structured kind, with a
        ``<kind>; <explanation>`` message read as
        ``<kind>: <explanation>``; else
        ``program:elaboration:<code>: <message>``, whose explanation
        is the message.
    """
    if _STRUCTURED_LEAD.match(message):
        # A step-resolution failure reads `<kind>; <explanation>`
        # (`StepResolutionError.detail`); the refusal form is
        # `<kind>: <explanation>`.
        structured, separator, rest = message.partition("; ")
        if separator and " " not in structured:
            return f"{structured}: {rest}"
        return message
    return f"program:elaboration:{code}: {message}"


def _refuse_host_runtime_calls(
    source: Module, qiec_module: QiecModule, target: str
) -> None:
    """Refuse computations that require an unavailable host runtime.

    A deduction needs the search runtime. A structural encoder, decoder,
    or loss needs its neural attachment. Neither belongs to a target's
    probabilistic runtime, so the boundary reports the exact computation
    and capability before target-specific lowering. A source construct no
    target lowers, such as a scan over a sequence, is refused first, under
    its own kind, since the checked computations it elaborates to are
    refused only as its consequence.

    Parameters
    ----------
    source : Module
        The source the checked module was elaborated from.
    qiec_module : QiecModule
        The checked module.
    target : str
        The transpile target, for the diagnostic.

    Raises
    ------
    UnsupportedConstruct
        If the source has a construct no target lowers, or a reachable
        computation needs search or a neural attachment.
    """
    expand_composite_lets(source, target=target)
    kinds = [
        diagnostic.kind
        for diagnostic in host_runtime_capability_diagnostics(qiec_module, target)
    ]
    if kinds:
        raise UnsupportedConstruct(f"qvr-{target}", kinds)


class Lower(dx.Mapping[Module, IRProgram]):
    """Map a parsed [`Module`][quivers.dsl.ast_nodes.Module] to an
    [`IRProgram`][quivers.transpile.ir.IRProgram].

    The lowering elaborates the module through the QIEC route first;
    the program's plan is then derived from its checked computation.
    A module without a program lowers to its checked computations
    alone. Stateless: every table is derived from the input module on
    each call.
    """

    def forward(
        self, module: Module, *, target: str = "ir", optimize: bool = True
    ) -> IRProgram:
        """Lower a parsed module to the transpile IR.

        Parameters
        ----------
        module : Module
            The parsed module.
        target : str
            The transpile target the lowering serves, named in the
            diagnostics the QIEC boundary raises.
        optimize : bool
            Whether to derive the target-oriented probabilistic plan. When
            false, retain only the checked QIEC graph so reference execution
            can test semantics before target-plan recognition or rewriting.

        Returns
        -------
        IRProgram
            The lowered program with its checked kernel module.

        Raises
        ------
        UnsupportedConstruct
            If the module has no program and no QIEC surface, uses a
            construct the elaboration does not admit, or falls in a
            gap of the elaboration.
        QiecDiagnosticError
            If a QIEC declaration is rejected.
        """
        plan, _ = self._forward_prepared(module, target=target, optimize=optimize)
        return plan

    def _forward_prepared(
        self, module: Module, *, target: str, optimize: bool
    ) -> tuple[IRProgram, _TargetPreparation]:
        """Return the lowered IR and the checked preparation that owns it.

        Parameters
        ----------
        module : Module
            The parsed module before target transformations.
        target : str
            The target whose projection the preparation reads.
        optimize : bool
            Whether to derive the target's probabilistic statement plan.

        Returns
        -------
        tuple[IRProgram, _TargetPreparation]
            The plan and its canonical checked target preparation.

        Raises
        ------
        UnsupportedConstruct
            If the input has no supported target elaboration.
        QiecDiagnosticError
            If a QIEC declaration is rejected.
        """
        qiec_module = _checked_source(module, target, optimize)
        if qiec_module is None:
            # A source with nothing to elaborate has no program either;
            # report the established precise ``program:absent`` error.
            pick_program(module)
            raise UnsupportedConstruct(f"qvr-{target}", ["program:absent"])
        if not optimize:
            preparation = _TargetPreparation(qiec_module, module, target)
            name = (
                qiec_module.entries[0].name
                if len(qiec_module.entries) == 1
                else qiec_module.module
            )
            plan = IRProgram(
                name=name,
                inputs=(),
                body=(),
                checked_qiec=preparation.checked.to_data(),
            )
            return plan, preparation
        if qiec_module.gap:
            kind = qiec_module.gap.partition("; ")[0]
            raise UnsupportedConstruct(f"qvr-{target}", [kind])
        module = _core_source(qiec_module, module)
        preparation = _TargetPreparation(qiec_module, module, target)
        # Resolving a pure law can turn a traversal of the law's arguments
        # into the family's batched draw. Check the operations left to render.
        _refuse_host_runtime_calls(module, preparation.module, target)
        has_program = any(
            isinstance(statement, ProgramDecl) for statement in module.statements
        )
        if not has_program:
            projection = preparation.projection
            plan = IRProgram(
                name=projection.module,
                inputs=(),
                body=(),
                module=projection,
                checked_qiec=preparation.checked.to_data(),
            )
            return plan, preparation
        plan = preparation.checked_program_plan()
        assert plan is not None
        return plan, preparation


TARGET_NAME_SEPARATOR = TARGET_DRAW_SEPARATOR
"""How a target spells the ``$`` of a name a program draw renamed.

``theta$z`` is the site of the local ``z`` of a program drawn under
``theta``; no target language admits ``$`` in an identifier, so targets
spell it ``theta____z``.
"""


def target_name(name: str, *, target: str | None = None) -> str:
    """Spell a source name for a rendering target.

    Parameters
    ----------
    name : str
        The name, as the reference machine labels it.
    target : str or None, optional
        The rendering target. None uses the common spelling.

    Returns
    -------
    str
        An injective identifier that `quivers.qiec.names.source_name`
        reads back. The common spelling encodes qualifiers and draw
        separators. Stan also escapes a letter in its reserved ``target``
        identifier.
    """
    if target == "stan" and name == "target":
        # The common encoding never escapes ASCII letters.
        return f"t{TARGET_ESCAPE}U61Z{TARGET_ESCAPE}rget"
    return target_identifier(name)


def _stan_needs_escaping(name: str) -> bool:
    """Whether a name is reserved or contains an authored escape delimiter."""
    return name == "target" or TARGET_ESCAPE in name


def _needs_spelling(name: str, stan_binding: bool) -> bool:
    """Whether a plan field needs target spelling."""
    return (
        "$" in name
        or MODULE_SEPARATOR in name
        or (stan_binding and _stan_needs_escaping(name))
    )


def _spelled[NodeT: dx.Model](node: NodeT, target: str) -> NodeT:
    """Spell names recursively while preserving string literals.

    Parameters
    ----------
    node : NodeT
        The node to spell.
    target : str
        The rendering target.

    Returns
    -------
    NodeT
        The node with qualified, draw-renamed, and reserved names rewritten.
    """
    if isinstance(node, LetExprString):
        return node
    changes: dict[str, str | dx.Model | tuple[str | dx.Model, ...]] = {}
    for field in type(node).__field_specs__:
        current = getattr(node, field)
        stan_binding = (
            target == "stan"
            and field
            in {
                "name",
                "names",
                "latent",
                "via",
                "param",
                "var",
                "size_name",
                "length_scale",
                "amplitude",
                "inputs",
            }
            and not isinstance(node, IRArgFamilyRef)
        )
        if isinstance(current, str):
            if _needs_spelling(current, stan_binding):
                changes[field] = target_name(current, target=target)
        elif isinstance(current, dx.Model):
            spelled = _spelled(current, target)
            if spelled is not current:
                changes[field] = spelled
        elif isinstance(current, tuple) and current:
            items = tuple(
                target_name(item, target=target)
                if isinstance(item, str) and _needs_spelling(item, stan_binding)
                else _spelled(item, target)
                if isinstance(item, dx.Model)
                else item
                for item in current
            )
            if any(a is not b for a, b in zip(items, current, strict=True)):
                changes[field] = items
    if not changes:
        return node
    return node.with_(**changes)


def program_plan(
    module: QiecModule, source: Module, program: ProgramDecl, target: str
) -> IRProgram:
    """Derive a program's plan from its checked module.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    source : Module
        The expanded source module.
    program : ProgramDecl
        The program.
    target : str
        The transpile target.

    Returns
    -------
    IRProgram
        The plan.
    """
    source = _core_source(module, source)
    program = next(
        statement
        for statement in source.statements
        if isinstance(statement, ProgramDecl) and statement.name == program.name
    )
    return _Planner(
        _TargetPreparation(module, source, target, selected=program.name), source
    ).plan(program)


def checked_program_plan(
    module: QiecModule, source: Module, target: str
) -> IRProgram | None:
    """Derive a target plan from an existing checked module.

    This is the target-planning half of [`Lower.forward`][quivers.transpile.plan.Lower.forward]
    for callers such as the CLI and language server that already hold the checked
    QIEC module. Reusing it avoids parsing and elaborating the source a second time.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    source : Module
        The parsed source module.
    target : str
        The transpile target.

    Returns
    -------
    IRProgram | None
        The target plan, or ``None`` when the source declares no program.

    Raises
    ------
    UnsupportedConstruct
        If the program falls in an elaboration gap or its checked computation
        cannot be represented by the target plan.
    """
    return _TargetPreparation(
        module, _core_source(module, source), target
    ).checked_program_plan()


def _core_source(module: QiecModule, source: Module) -> Module:
    """The source a plan reads, with its structure statements from the checked core.

    Every object, program, morphism, and other structure statement a plan
    reads is the statement the checked module's structure declaration
    decodes to, so a plan is derived from the checked core and nothing
    else; the source contributes only its QIEC declarations, which the
    checked module elaborates itself.

    Parameters
    ----------
    module : QiecModule
        The checked module lowered from ``source``.
    source : Module
        The parsed source.

    Returns
    -------
    Module
        The source, with its latent-weight heads expanded as the checked
        module expands them, and each structure statement replaced by its
        decoded structure declarations.

    Raises
    ------
    LatentWeightsError
        If a latent-weight head does not expand, which the checked module's
        own lowering would already have refused.
    StructureEncodingError
        If the checked module's structure declarations do not decode to the
        source's structure statements, so the module was not lowered from
        this source.
    """
    expanded = expand_latent_weights(source, LEARNED_KERNEL_FAMILIES)
    return structured_module(expanded, module_structure_layer(module))


def _computed_by_field(kernel: TensorKernel, target: str) -> bool:
    """Whether a target computes each field of a record kernel on its own.

    Parameters
    ----------
    kernel : TensorKernel
        A kernel application.
    target : str
        The transpile target.

    Returns
    -------
    bool
        True when the kernel returns a record and the target's spelling
        names a function for each of its fields; a target that refuses the
        kernel is left to refuse it where the call is spelled.
    """
    spec = TENSOR_KERNELS[kernel.kernel]
    spelling = spec.spelling(target)
    return bool(spec.outputs and isinstance(spelling, KernelNative) and spelling.fields)


def _record_fields(kernel: TensorKernel) -> tuple[tuple[str, TypeExpr], ...]:
    """The fields of a record kernel's result, in label order.

    A checked module types the result as a record; a first-order module
    types it as the product of the fields' types in label order.

    Parameters
    ----------
    kernel : TensorKernel
        An application of a kernel that returns a record.

    Returns
    -------
    tuple[tuple[str, TypeExpr], ...]
        Each field's label and type.

    Raises
    ------
    TypeError
        If the result type is neither a closed record nor a product with
        one component per field.
    """
    labels = tuple(sorted(TENSOR_KERNELS[kernel.kernel].outputs))
    type_ = kernel.result_type
    if isinstance(type_, RecordType) and type_.row.tail is None:
        types = tuple(field.type for field in type_.row.fields)
    else:
        types = product_components(type_) or ()
    if len(types) != len(labels):
        raise TypeError(
            f"{kernel.kernel} returns the record {{{', '.join(labels)}}}, not {type_!r}"
        )
    return tuple(zip(labels, types, strict=True))


def _bound_kernel_operands(
    value: Value, target: str, stem: str, taken: set[str]
) -> tuple[tuple[tuple[Local, TensorKernel | Projection], ...], Value]:
    """Bind the kernel applications a value nests to names of their own.

    A target whose calls take operands whole and return one result (Stan,
    Turing) computes a kernel only as the whole value of a binding, so
    every kernel application inside another value is bound first, inner
    applications before outer ones, in A-normal form. On a target that
    computes kernels inside expressions, only the operands of a function
    that states its operands' ranks are bound, so each such operand is a
    name whose type states its rank. An application under a binder the
    value introduces stays in place. A field read from a record is bound
    as well where such a function takes it, since the record's binding
    states the rank of the whole record and not of its field.

    Parameters
    ----------
    value : Value
        A binding's value.
    target : str
        The transpile target.
    stem : str
        The binding's name, which the new names extend.
    taken : set[str]
        The names in use, extended in place with the new ones.

    Returns
    -------
    tuple[tuple[tuple[Local, TensorKernel | Projection], ...], Value]
        Each new binding in the order it is computed, and the value reading
        the new names.
    """
    whole = (
        value.value
        if isinstance(value, Projection) and isinstance(value.value, TensorKernel)
        else value
    )
    scope = set(free_locals(value))
    positional = target not in KEYWORD_CALL_TARGETS
    hoisted: list[tuple[Local, TensorKernel | Projection]] = []

    def bound(kernel: TensorKernel | Projection, original: object) -> Value:
        # The original term's locals decide, since the rebuilt one may
        # already read names bound here.
        if not set(free_locals(cast(Value, original))) <= scope:
            return kernel
        part = kernel.kernel if isinstance(kernel, TensorKernel) else "field"
        name = f"{stem}_{part}"
        suffix = 1
        while name in taken:
            suffix += 1
            name = f"{stem}_{part}_{suffix}"
        taken.add(name)
        local = Local(name=name, type=kernel.result_type)
        hoisted.append((local, kernel))
        return Var(local=local)

    def rule(original: object, rebuilt: object) -> object:
        if not isinstance(rebuilt, TensorKernel):
            return rebuilt
        if positional:
            return rebuilt if original is whole else bound(rebuilt, original)
        spelling = TENSOR_KERNELS[rebuilt.kernel].spelling(target)
        if not (
            isinstance(spelling, KernelNative)
            and spelling.ranks
            and isinstance(original, TensorKernel)
        ):
            return rebuilt
        arguments = tuple(
            bound(argument, before)
            if isinstance(argument, TensorKernel | Projection)
            else argument
            for argument, before in zip(
                rebuilt.arguments, original.arguments, strict=True
            )
        )
        return rebuilt.with_(arguments=arguments)

    rewritten = rewrite(value, rule)
    return tuple(hoisted), cast(Value, rewritten)


__all__ = [
    "Lower",
    "TARGET_NAME_SEPARATOR",
    "checked_program_plan",
    "checked_module",
    "program_plan",
    "target_name",
]
