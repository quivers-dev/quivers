"""Compiler: transform a quivers DSL AST into a trainable Program."""

from __future__ import annotations

from collections.abc import Iterable
from fractions import Fraction
from typing import TYPE_CHECKING, cast

import didactic.api as dx
import torch.nn as nn
from quivers.dsl.plated_programs import PlatedDrawError, expand_plated_draws
from quivers.dsl.composite_lets import ModelBindError, validate_model_binds
from quivers.dsl.markov_chains import chain_cells
from quivers.continuous.deterministic import LearnedFunction
from quivers.core.algebras import PRODUCT_FUZZY, Algebra
from quivers.continuous.morphisms import AnySpace, ContinuousMorphism
from quivers.continuous.programs import MonadicProgram
from quivers.effects.checked_program import CheckedProgram
from quivers.core.objects import SetObject
from quivers.program import Program
from quivers.dsl.ast_nodes import (
    BundleDecl,
    CategoryDecl,
    CompositionDecl,
    ContractionDecl,
    DecoderDecl,
    DeductionDecl,
    DefineDecl,
    EncoderDecl,
    ExportDecl,
    Expr,
    ExprIdent,
    LossDecl,
    Module,
    ModelDecl,
    MorphismDecl,
    MorphismInitFamily,
    ProgramDecl,
    QiecComputationDecl,
    RuleDecl,
    SchemaDecl,
    SemiringDecl,
    SyntaxDecl,
    JudgmentDecl,
    Statement,
    TheoryDecl,
    ViewDecl,
    ObjectDecl,
    TypeAbstractAlphabet,
    ObjectExpr,
)
from quivers.dsl.deduction_composition import CompositionError, compose_deductions
from quivers.dsl.latent_weights import LatentWeightsError, expand_latent_weights
from quivers.dsl.theories import TheoryError, TheoryLayer
from quivers.dsl.compiler._axis_layouts import LawArgument
from quivers.dsl.compiler._call_lowering import FirstOrderForms, ProgramForms
from quivers.dsl.compiler._deduction_positions import position_slots
from quivers.dsl.semirings import (
    SEMIRING_THEORY,
    CheckedSemiring,
    SemiringError,
    check_instance,
    convergent,
    declared_instances,
    deduction_semiring,
    require_convergence,
)
from quivers.dsl.structure_terms import (
    StructureEncodingError,
    StructureLayer,
    module_structure_layer,
    structure_layer,
    structured_module,
)
from quivers.dsl.program_elaboration import LEARNED_KERNEL_FAMILIES
from quivers.dsl.static_parameters import check_initializers
from quivers.dsl.compiler._prelude import (
    CompileError,
    ProgramGapError,
    _CompiledContraction,
    _build_default_trans_constructors,
    _build_default_trans_singletons,
)
from quivers.dsl.compiler._checked_lowerings import checked_lowerings, lowering_key
from quivers.dsl.compiler.declarations import _DeclarationsMixin, _type_names
from quivers.dsl.compiler.programs import _ProgramsMixin
from quivers.dsl.compiler.structural import _StructuralMixin
from quivers.dsl.compiler.deductions import _DeductionsMixin
from quivers.dsl.compiler.resolution import _ResolutionMixin
from quivers.dsl.compiler.expressions import _ExpressionsMixin
from quivers.dsl.program_elaboration import GAP_CODE
from quivers.dsl._effect_law_declarations import (
    AssumedEffectInterchange,
    AssumedEffectLaw,
    _authored_bernoulli_completions,
    _authored_checkpoint_derivatives,
    _authored_derivative_rules,
    _authored_effect_interchanges,
    _authored_effect_law_obligations,
    _authored_implicit_derivatives,
)
from quivers.dsl._site_estimator_declarations import _authored_site_estimators
from quivers.dsl.ast_nodes.linking import ShareDecl
from quivers.dsl.modules.elaborate import name_writer
from quivers.dsl.modules.parsed import interpret_parsed
from quivers.dsl.modules.sites import SiteTies
from quivers.dsl.qiec_lowering import (
    CheckedQvrQiec,
    QiecDiagnosticError,
    _check_named_law_calls,
    has_qiec_surface,
    _lower_qvr_with_companions,
    non_qiec_projection,
    _module_name,
)
from quivers.dsl.lexical import LexicalError, expand_lexical
from quivers.qiec import (
    ClosedInterpretationBinding,
    PackedBooleanInterpretationBinding,
    PlateShape,
    QiecModule,
)
from quivers.qiec.bernoulli_completion import (
    BernoulliCompletion,
    plan_bernoulli_completion,
)
from quivers.qiec.contracts import SiteEstimator
from quivers.qiec.checkpointing import (
    ExactCheckpointCertificate,
    _certify_checkpoint_gradient,
)
from quivers.qiec.derivative_rule_schema import RationalDerivativeDeclaration
from quivers.qiec.differentiation import (
    ExactImplicitCertificate,
    _certify_implicit_gradient,
)
from quivers.qiec.effect_law_schema import (
    EffectLawBundle,
    EffectLawEvidence,
    EffectLawObligation,
)
from quivers.qiec.effect_plan import EffectPlan, checked_effect_plan
from quivers.qiec.abstract_families import hides_constructors
from quivers.qiec.holes import HoleError, refuse_holes
from quivers.qiec.handler_interchange import FiniteHandlerInterchange
from quivers.continuous.declared_bijections import declared_bijector_catalog_entry
from quivers.continuous.declared_laws import DeclaredLawFactory
from quivers.family_catalog import FamilyCatalog
from quivers.qiec.families import FAMILIES
from quivers.qiec.elimination import nodes
from quivers.qiec.numbers import number_kind
from quivers.qiec.terms import PlateAxis
from quivers.qiec.programs import ProgramEntry
from quivers.qiec.axes import product_components
from quivers.qiec.canonical import tensor_shape
from quivers.qiec.types import STRING, IndexLiteral, IndexVariable, TypeExpr
from quivers.qiec.entries import EntryPoint, entry_point, entry_points
from quivers.qiec.execution import ExecutionDiagnostic, ExecutionFailure
from quivers.qiec.module import declaration_registry, instance_names
from quivers.qiec.program_runtime import passed_data_notes, program_computation
from quivers.qiec.relation_cascades import RelationCascadeSpec
from quivers.qiec.relation_composition import ComposedRelationSpec
from quivers.qiec.relation_transforms import (
    BinaryRelationTransformSpec,
    UnaryRelationTransformSpec,
)
from quivers.qiec.relations import RationalRelationSpec
from quivers.qiec.string_graphs import StringFactorGraphSpec
from quivers.qiec.names import target_identifier

if TYPE_CHECKING:
    from quivers.dsl.meta.phase import GeneratedDeclaration


def _plate_axes(
    batch: tuple[PlateAxis, ...],
) -> tuple[tuple[str, int | None], ...]:
    """A checked site's batch axes as ``(plate, extent)`` pairs.

    Parameters
    ----------
    batch : tuple[PlateAxis, ...]
        The site's batch axes, outermost first.

    Returns
    -------
    tuple[tuple[str, int | None], ...]
        One pair per axis: its extent when the program fixes it as a
        number, ``None`` when the program leaves it to its data or its
        static arguments.
    """
    return tuple(
        (
            axis.name,
            axis.size.value
            if isinstance(axis.size, IndexLiteral) and isinstance(axis.size.value, int)
            else None,
        )
        for axis in batch
    )


def _output_types(
    module: QiecModule, entry: ProgramEntry
) -> tuple[tuple[str, TypeExpr], ...]:
    """The checked type of each name a program returns, in return order.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    entry : ProgramEntry
        The program's entry in it.

    Returns
    -------
    tuple[tuple[str, TypeExpr], ...]
        Each returned name with its type: the computation's result for a
        single name, and the result product's factors for several.
    """
    computation = next(
        item for item in module.computations if item.id == entry.computation
    )
    result = computation.type.result
    names = entry.return_names
    if len(names) == 1:
        return ((names[0], result),)
    # several names return the product of their types, in order
    factors = product_components(result)
    assert factors is not None, result
    return tuple(zip(names, factors, strict=True))


def _held_types(forms: ProgramForms, entry: ProgramEntry) -> dict[str, TypeExpr]:
    """The types a program's compiled steps hold its structured data at.

    Parameters
    ----------
    forms : ProgramForms
        The program's forms.
    entry : ProgramEntry
        The program's entry in it.

    Returns
    -------
    dict[str, TypeExpr]
        For each parameter whose elements are not numbers or text, its type
        in the program's erased computation, where an element of a finite
        type is the ``Int`` of its position. Empty for a program whose
        parameters are all numbers and text.
    """
    structured = {
        parameter.name
        for parameter in entry.parameters
        if (element := _element_type(parameter.type)) != STRING
        and number_kind(element) is None
    }
    if not structured:
        return {}
    held = program_computation(
        forms.translated(forms.holds_positions(entry.name)), entry.name
    )
    return {
        parameter.name: parameter.type
        for parameter in held.parameters
        if parameter.name in structured
    }


def _element_type(type_: TypeExpr) -> TypeExpr:
    """A tensor's element type, or a type itself when it is no tensor.

    Parameters
    ----------
    type_ : TypeExpr
        The type.

    Returns
    -------
    TypeExpr
        The element type.
    """
    split = tensor_shape(type_)
    return type_ if split is None else split[0]


def _object_names(statement: Statement) -> frozenset[str]:
    """The names a statement's object positions hold.

    Parameters
    ----------
    statement : Statement
        A statement.

    Returns
    -------
    frozenset[str]
        Every name an object expression of the statement mentions: those
        of its domain and codomain, and of the index of each of its steps.
    """
    names: set[str] = set()
    pending: list[dx.Model] = [statement]
    while pending:
        node = pending.pop()
        if isinstance(node, ObjectExpr):
            names.update(name.name for name in _type_names(node))
            continue
        for field in type(node).__field_specs__:
            value = getattr(node, field)
            items = value if isinstance(value, tuple) else (value,)
            pending.extend(item for item in items if isinstance(item, dx.Model))
    return frozenset(names)


class Compiler(
    _DeclarationsMixin,
    _ProgramsMixin,
    _StructuralMixin,
    _DeductionsMixin,
    _ResolutionMixin,
    _ExpressionsMixin,
):
    """Compile a quivers DSL AST into a Program.

    The compiler maintains three environments:

    - objects: name -> SetObject (discrete finite sets)
    - spaces: name -> ContinuousSpace
    - morphisms: name -> Morphism or ContinuousMorphism (any morphism-like)

    It processes statements in order and compiles the output
    expression into a Program wrapping the morphism DAG.

    Parameters
    ----------
    module : Module
        The parsed AST, or the module of a flat program. A parsed module that
        declares modules, functors, signatures or type names is interpreted
        first (`quivers.dsl.modules.parsed.interpret_parsed`); one that
        imports another module is refused, since it does not say where that
        module is found.
    lower_qiec : bool
        Whether to lower the checked QIEC projection. Tooling sets this to
        ``False`` only for its classic-compiler recovery pass after QIEC has
        already produced a diagnostic.
    families : FamilyCatalog or None
        Immutable custom family contracts and native implementations.
    members : Iterable[str]
        Generated relation and string-graph members to declare although the
        module does not write their names, such as the entry a caller runs.
    """

    def __init__(
        self,
        module: Module,
        *,
        module_name: str | None = None,
        file_path: str = "<source>",
        lower_qiec: bool = True,
        families: FamilyCatalog | None = None,
        members: Iterable[str] = (),
    ) -> None:
        module = interpret_parsed(module)
        self._family_catalog = families
        self._source_family_catalog = families
        self._members = tuple(members)
        self._distribution_families = families if families is not None else FAMILIES
        _check_named_law_calls(module, self._distribution_families, file_path)
        check_initializers(module, self._distribution_families, file_path)
        try:
            validate_model_binds(module)
        except ModelBindError as error:
            raise CompileError(
                error.explanation, error.step.line, error.step.col
            ) from error
        self._forms: FirstOrderForms | None = None
        # Each program gap a lowering stopped at, by the message the
        # checked module records, located at its step.
        self._qiec_gaps: dict[str, ProgramGapError] = {}
        self._closed_interpretations: tuple[ClosedInterpretationBinding, ...] = ()
        self._packed_interpretations: tuple[
            PackedBooleanInterpretationBinding, ...
        ] = ()
        self._qiec_generated_declarations: tuple[GeneratedDeclaration, ...] = ()
        self._qiec_local_arrow_programs: tuple[str, ...] | None = None
        self._assumed_effect_claims: (
            tuple[tuple[AssumedEffectLaw, ...], tuple[AssumedEffectInterchange, ...]]
            | None
        ) = None
        self._deferred_statements: tuple[Statement, ...] = ()
        # The QIEC projection is lowered on first use, after the
        # statements' own checks when `compile` drives it, so a source
        # error the statement compiler names is reported by it.
        self._qiec_source: Module | None = None
        self._qiec_module_name = module_name
        self._qiec_file_path = file_path
        self._structures = StructureLayer()
        self._theory_layer = TheoryLayer()
        self._semirings: dict[str, CheckedSemiring] = {}
        try:
            module = compose_deductions(module, file_path=file_path)
        except CompositionError as error:
            raise CompileError(
                str(error), error.line, error.col, code="qiec-deduction"
            ) from error
        try:
            lexical = expand_lexical(
                module,
                module_name=module_name or _module_name(file_path),
                file_path=file_path,
            )
        except LexicalError as error:
            raise CompileError(error.message, error.line, error.col) from error
        module = lexical.module
        self._refinements = lexical.refinements
        self._agenda_plans = lexical.plans
        self._chart_item_readers = {}
        try:
            module = expand_latent_weights(module, LEARNED_KERNEL_FAMILIES)
        except LatentWeightsError as error:
            raise CompileError(str(error), error.line, error.col) from error
        try:
            module = expand_plated_draws(module)
        except PlatedDrawError as error:
            raise CompileError(error.detail, error.line, error.col) from error
        self._shares = module
        structured = self._read_structures(module)
        if lower_qiec and has_qiec_surface(module):
            self._qiec_source = module
            module = non_qiec_projection(structured)
        else:
            module = structured
        self._module = module
        self._site_ties: SiteTies | None = None
        self._drawn_sites: dict[tuple[str, str], tuple[str, tuple[str, str]]] = {}
        self._algebra: Algebra = PRODUCT_FUZZY
        self._categories: list[str] = []
        self._rules: dict = {}
        self._bundles: dict[str, tuple[str, ...]] = {}
        self._aliases: dict[str, ObjectExpr] = {}
        self._alias_names: set[str] = set()
        # Built-in transformation catalog: singletons looked up by
        # bare name (``expectation``, ``log_prob``, …) and
        # constructors invoked with arguments (``softmax(B)``,
        # ``bayes_invert(prior)``).  Disjoint from
        # `_transformations`, which holds user define-bound
        # transformations defined inside the module.
        self._trans_singletons: dict = _build_default_trans_singletons()
        self._trans_constructors: dict = _build_default_trans_constructors()
        # User-defined transformations bound via ``define t = …``.
        # Disjoint from `_morphisms`: a ``define`` whose RHS
        # resolves to a transformation lands here; a ``define`` whose
        # RHS resolves to a morphism lands in ``_morphisms``.
        self._transformations: dict = {}
        self._objects: dict[str, SetObject] = {}
        self._spaces: dict = {}
        self._morphisms: dict = {}
        # The `~ Family(...)` prior of each `role=parameter` morphism that
        # declares one: a draw from the morphism draws from this family,
        # as the reference machine and every transpile target read it.
        self._latent_priors: dict[str, MorphismInitFamily] = {}
        self._groups: dict[str, list[str]] = {}
        self._output_expr: Expr | None = None
        # Parametric-program templates: dependent kernels Π(p:P).Kern(dom(p),cod(p))
        # stored as their unsubstituted AST decl. Instantiated at each call
        # site by parameter substitution + α-renaming of internal latents.
        self._program_templates: dict[str, ProgramDecl] = {}
        self._instantiated_program_contracts = {}
        # The located refusal of the first call each program keeps
        # because it cannot be lowered to compiled runtime steps.
        self._call_refusals: dict[str, CompileError] = {}
        self._lowered_site_plates: dict[str, dict[str, PlateShape]] = {}
        self._lowered_value_extents: dict[str, dict[str, tuple[int, ...]]] = {}
        # The written name of each step a call was lowered to, by program,
        # and those of the programs being compiled, innermost last.
        self._lowered_step_names: dict[str, dict[str, str]] = {}
        self._step_names_stack: list[dict[str, str]] = []
        # Every ``program`` declaration of the module by name, parametric
        # or not: the scope model a program's sites are addressed through.
        self._program_decls: dict[str, ProgramDecl] = {}
        # The parameter spaces of the program being compiled, innermost
        # last: its host data and its lets, by name.
        self._parameter_space_stack: list[dict[str, AnySpace]] = []
        # Nested latent kernels use the ordinary raw-network binding at
        # each site; the scoped context is compile-time metadata only.
        self._sampleable_context_stack: list[
            dict[tuple[str, str], tuple[ContinuousMorphism, str]]
        ] = []
        # The checked extents of the values the program being compiled
        # binds, innermost last, by name.
        self._value_extents_stack: list[dict[str, tuple[int, ...]]] = []
        # The axis of its draw each axis of a parameter is, innermost program
        # last, by draw and by parameter, as the checked program lays them out.
        self._alignment_stack: list[
            dict[str, dict[tuple[str | int, ...], LawArgument]]
        ] = []
        # The checked plate of each site of the program being compiled,
        # innermost last, by name.
        self._site_plate_stack: list[dict[str, PlateShape]] = []
        # Operadic contraction declarations. Each entry is callable
        # from the DSL at define-binding sites; the value records the
        # compiled `EinsumWiring` plus the declared domain /
        # codomain typing for shape-checking at invocation time.
        self._contractions: dict[str, "_CompiledContraction"] = {}
        # The step programs the expansion of a scan over a program cell
        # declares, their compiled forms, and the learned initial state
        # of each scan that declares one, shared by name as the checked
        # elaboration shares its `weight` input.
        self._scan_step_declarations: dict[str, ProgramDecl] = {}
        self._scan_step_programs: dict[str, MonadicProgram] = {}
        self._scan_initial_states: dict[str, nn.Parameter] = {}
        # The network of each latent-weight kernel, which a draw through
        # the kernel applies at the run's drawn weights.
        self._latent_networks: dict[str, LearnedFunction] = {}

    @property
    def categories(self) -> list[str]:
        """The declared category atoms."""
        return list(self._categories)

    @property
    def rules(self) -> dict:
        """The compiled rule schemas from ``rule`` declarations."""
        return dict(self._rules)

    @property
    def objects(self) -> dict[str, SetObject]:
        """The compiled object environment."""
        return dict(self._objects)

    @property
    def spaces(self) -> dict:
        """The compiled space environment."""
        return dict(self._spaces)

    @property
    def morphisms(self) -> dict:
        """The compiled morphism environment."""
        return dict(self._morphisms)

    @property
    def algebra(self) -> Algebra:
        """The active algebra."""
        return self._algebra

    @property
    def programs(self) -> dict[str, ProgramDecl]:
        """Every declared program, by name.

        A program with typed parameters (a template) and one without
        both appear: each is a scope whose parameters and sites are
        addressed by ``program::site`` paths. A program without typed
        parameters also compiles to a morphism, listed in `morphisms`.
        """
        return dict(getattr(self, "_program_decls", {}))

    @property
    def deductions(self) -> dict:
        """Declared deduction systems (``deduction NAME : ...``)."""
        return dict(getattr(self, "_deductions", {}))

    @property
    def syntaxes(self) -> dict:
        """Declared binding signatures (``syntax NAME``)."""
        return dict(getattr(self, "_signatures", {}))

    @property
    def encoders(self) -> dict:
        """Declared encoders (``encoder NAME : Sig``)."""
        return dict(getattr(self, "_encoders", {}))

    @property
    def decoders(self) -> dict:
        """Declared decoders (``decoder NAME : Sig``)."""
        return dict(getattr(self, "_decoders", {}))

    @property
    def losses(self) -> dict:
        """Declared loss heads (``loss NAME : ... [on=...]``).

        Keyed by entry name; values are the registered :class:`LossEntry`
        records. Empty when no ``loss`` decl appears in the module.
        """
        reg = getattr(self, "_loss_registry", None)
        if reg is None:
            return {}
        return {entry.name: entry for entry in reg.entries}

    @property
    def bundles(self) -> dict[str, tuple[str, ...]]:
        """Declared bundle aliases (``bundle NAME = R1 | R2 | ...``)."""
        return dict(self._bundles)

    @property
    def contractions(self) -> dict:
        """Declared tensor-network contractions
        (``contraction NAME : ... [wiring=...]``)."""
        return dict(getattr(self, "_contractions", {}))

    @property
    def transformations(self) -> dict:
        """User-declared transformation constructors / singletons."""
        return dict(self._transformations)

    @property
    def _qiec_module(self) -> QiecModule | None:
        """The checked module the compiler reads, which its forms are of.

        Returns
        -------
        QiecModule | None
            The module, or ``None`` before the source is lowered.
        """
        return None if self._forms is None else self._forms.module

    @_qiec_module.setter
    def _qiec_module(self, module: QiecModule | None) -> None:
        """Read another checked module, whose first-order forms are its own.

        Parameters
        ----------
        module : QiecModule | None
            The module, or ``None`` to lower the source again when it is read.
        """
        self._forms = (
            None
            if module is None
            else FirstOrderForms(module, tuple(item.name for item in module.entries))
        )

    @property
    def qiec_module(self) -> QiecModule | None:
        """The checked QIEC module, or ``None`` when the source has no QIEC surface.

        Returns
        -------
        QiecModule | None
            The module, lowered on first access.

        Raises
        ------
        QiecDiagnosticError
            If the source's QIEC surface fails to lower, other than by a
            program gap, which the module records instead.
        """
        if self._qiec_source is not None and self._qiec_module is None:
            checked = self._lower_qiec_with_companions(self._qiec_source)
            self._qiec_module = checked.module
            self._admit_declared_families(checked.module)
            self._closed_interpretations = checked.closed_interpretations
            self._packed_interpretations = checked.packed_interpretations
            self._qiec_generated_declarations = checked.generated_declarations
            self._qiec_local_arrow_programs = checked.local_arrow_programs
            self._assumed_effect_claims = (
                checked.assumed_effect_laws,
                checked.assumed_effect_interchanges,
            )
        return self._qiec_module

    @property
    def assumed_effect_laws(self) -> tuple[AssumedEffectLaw, ...]:
        """The effect laws the source takes as assumed.

        Returns
        -------
        tuple[AssumedEffectLaw, ...]
            One record per law marked ``assumed`` and handler its method
            cannot decide it for, located at the law; empty for a source
            with no QIEC surface.

        Raises
        ------
        QiecDiagnosticError
            If the source's QIEC surface fails to lower.
        """
        return self._assumed_effect_records()[0]

    @property
    def assumed_effect_interchanges(self) -> tuple[AssumedEffectInterchange, ...]:
        """The handler interchanges the source takes as assumed.

        Returns
        -------
        tuple[AssumedEffectInterchange, ...]
            One record per interchange marked ``assumed`` that the finite
            method cannot decide, located at its declaration; empty for a
            source with no QIEC surface.

        Raises
        ------
        QiecDiagnosticError
            If the source's QIEC surface fails to lower.
        """
        return self._assumed_effect_records()[1]

    def _assumed_effect_records(
        self,
    ) -> tuple[tuple[AssumedEffectLaw, ...], tuple[AssumedEffectInterchange, ...]]:
        """The records of the source's assumed laws and interchanges.

        Returns
        -------
        tuple
            The assumed laws and the assumed interchanges.

        Raises
        ------
        QiecDiagnosticError
            If the source's QIEC surface fails to lower.
        """
        if self._assumed_effect_claims is None and self._qiec_source is not None:
            if self._qiec_module is None:
                self.qiec_module
            else:
                # A caller reused the checked core without its source
                # companions; the records are its open source's.
                checked = self._lower_qiec_with_companions(
                    getattr(self, "_qiec_open_source", None) or self._qiec_source
                )
                self._assumed_effect_claims = (
                    checked.assumed_effect_laws,
                    checked.assumed_effect_interchanges,
                )
        return self._assumed_effect_claims or ((), ())

    @property
    def theory_layer(self) -> TheoryLayer:
        """The module's theories, views, and models.

        Returns
        -------
        TheoryLayer
            The layer, checked once `compile`, `check`, or `compile_env`
            has run.
        """
        return self._theory_layer

    def _has_checked_arrow_operations(self, program: str) -> bool:
        if self._available_qiec_module() is None:
            return False
        if self._qiec_local_arrow_programs is None and self._qiec_source is not None:
            if self._qiec_module is None:
                self.qiec_module
            else:
                # A caller reused the checked core without its source
                # companions; a module specialized at its data's sizes has
                # the same arrow programs as its open source.
                checked = self._lower_qiec_with_companions(
                    getattr(self, "_qiec_open_source", None) or self._qiec_source
                )
                self._qiec_local_arrow_programs = checked.local_arrow_programs
        return program in (self._qiec_local_arrow_programs or ())

    @property
    def qiec_generated_declarations(self) -> tuple[GeneratedDeclaration, ...]:
        """Return generated declarations retained by the cached QIEC check."""
        return self._qiec_generated_declarations

    @property
    def relation_specs(self) -> dict[str, RationalRelationSpec]:
        """Return the checked authored relation specifications in this source.

        Returns
        -------
        dict[str, RationalRelationSpec]
            Topologies and live weight identities keyed by source name.
        """
        return {
            name: relation
            for name, relation in self._authored_relation_specs().items()
            if isinstance(relation, RationalRelationSpec)
        }

    @property
    def composed_relation_specs(self) -> dict[str, ComposedRelationSpec]:
        """Return checked binary compositions keyed by their authored names.

        Returns
        -------
        dict[str, ComposedRelationSpec]
            Ordered operand specifications and original weight identities.
        """
        return {
            name: relation
            for name, relation in self._authored_relation_specs().items()
            if isinstance(relation, ComposedRelationSpec)
        }

    @property
    def transformed_relation_specs(
        self,
    ) -> dict[
        str,
        UnaryRelationTransformSpec | BinaryRelationTransformSpec | RelationCascadeSpec,
    ]:
        """Return checked sparse transformations by their authored names.

        Returns
        -------
        dict[str, UnaryRelationTransformSpec | BinaryRelationTransformSpec | RelationCascadeSpec]
            Ordered original operands and selected sparse operations, including cascades.
        """
        return {
            name: relation
            for name, relation in self._authored_relation_specs().items()
            if isinstance(
                relation,
                UnaryRelationTransformSpec
                | BinaryRelationTransformSpec
                | RelationCascadeSpec,
            )
        }

    @property
    def string_graph_specs(self) -> dict[str, StringFactorGraphSpec]:
        """Return checked string graphs by their authored names.

        Returns
        -------
        dict[str, StringFactorGraphSpec]
            Ordered observations and factor scopes with original relation identities.
        """
        from quivers.dsl._string_graph_specs import authored_string_graph_specs

        source = self._checked_structures()
        if source is None:
            return {}
        return authored_string_graph_specs(
            source, self._authored_relation_specs(), self._qiec_file_path
        )

    def _checked_structures(self) -> Module | None:
        """The source with its structure statements read from the checked module.

        Returns
        -------
        Module or None
            The source whose relations, objects, and other structure
            statements are those the checked module records, or None when
            the source has no checked module.

        Raises
        ------
        CompileError
            If the checked module's structure terms do not decode to the
            source's structure statements.
        """
        module = self.qiec_module
        if self._qiec_source is None or module is None:
            return None
        try:
            return structured_module(self._qiec_source, module_structure_layer(module))
        except StructureEncodingError as error:
            raise CompileError(str(error), 0, 0) from error

    def _authored_relation_specs(
        self,
    ) -> dict[
        str,
        RationalRelationSpec
        | ComposedRelationSpec
        | UnaryRelationTransformSpec
        | BinaryRelationTransformSpec
        | RelationCascadeSpec,
    ]:
        from quivers.dsl._relation_specs import authored_relation_specs

        source = self._checked_structures()
        if source is None:
            return {}
        module_name = self._qiec_module_name
        if module_name is None:
            module_name = _module_name(self._qiec_file_path)
        return authored_relation_specs(source, module_name, self._qiec_file_path)

    def entry_points(self) -> tuple[EntryPoint, ...]:
        """The executable entry points of the checked module.

        Returns
        -------
        tuple[EntryPoint, ...]
            Every ``program`` and ``define`` computation, in declaration
            order; empty when the source has no checked module.
        """
        module = self.qiec_module
        if module is None:
            return ()
        return entry_points(module)

    def entry(self, name: str) -> EntryPoint:
        """One entry point of the checked module, by name.

        Parameters
        ----------
        name : str
            The entry's source name.

        Returns
        -------
        EntryPoint
            The entry.

        Raises
        ------
        ExecutionFailure
            With code ``qiec-run-module`` if the source has no checked
            module, or ``qiec-run-computation`` for an unknown name.
        """
        module = self.qiec_module
        if module is None:
            raise ExecutionFailure(
                ExecutionDiagnostic(
                    code="qiec-run-module",
                    message="the source has no checked module and no entry points",
                    computation=name,
                )
            )
        if module.gap and not any(point.name == name for point in entry_points(module)):
            raise ExecutionFailure(
                ExecutionDiagnostic(
                    code="qiec-program-gap",
                    message=f"entry point {name!r} was not lowered: {module.gap}",
                    computation=name,
                )
            )
        return entry_point(module, name)

    def authored_checkpointed_gradient(
        self,
        name: str,
        arguments: tuple[int | Fraction, ...],
        *,
        max_work: int = 65_536,
        fuel: int = 65_536,
    ) -> ExactCheckpointCertificate:
        """Differentiate a named source iteration using checkpoint replay.

        Parameters
        ----------
        name : str
            The module-local checkpoint derivative declaration.
        arguments : tuple of int or Fraction
            The exact initial state and shared parameters in declared order.
        max_work : int
            The bound on transition evaluations, including replay.
        fuel : int
            The reference step budget per transition evaluation.

        Returns
        -------
        ExactCheckpointCertificate
            The checked source identities, derived step count and measured result.

        Raises
        ------
        ValueError
            If the declaration is absent or the request arguments are malformed.
        QiecDiagnosticError
            If the source fails the checkpoint call-chain check.
        JvpUnsupported
            If a reached transition fails the regular scalar derivative check.
        JvpLimit
            If evaluation exhausts a resource limit.
        """
        module = self.qiec_module
        if self._qiec_source is not None and module is not None:
            claims = _authored_checkpoint_derivatives(
                self._qiec_source, module, self._qiec_file_path
            )
            if name in claims:
                primal, transition, steps = claims[name]
                return _certify_checkpoint_gradient(
                    module,
                    primal,
                    transition,
                    steps,
                    arguments,
                    max_work=max_work,
                    fuel=fuel,
                )
        raise ValueError(f"unknown authored checkpoint derivative `{name}`")

    def authored_implicit_gradient(
        self,
        name: str,
        arguments: tuple[int | Fraction, ...],
        *,
        max_work: int = 65_536,
        fuel: int = 65_536,
    ) -> ExactImplicitCertificate:
        """Check a named source computation's implicit derivative.

        Parameters
        ----------
        name : str
            The module-local implicit derivative claim.
        arguments : tuple of int or Fraction
            The exact point in the primal's parameter order.
        max_work : int
            The arithmetic budget for the rational composition proof.
        fuel : int
            The reference evaluator step budget per run.

        Returns
        -------
        ExactImplicitCertificate
            The named definitions, strict domain, and local derivative.

        Raises
        ------
        ValueError
            If the claim is missing or the request arguments are malformed.
        QiecDiagnosticError
            If a definition in the declaration fails nominal resolution.
        ImplicitRootError
            If the identity is false or the reached root is singular.
        JvpUnsupported
            If an exact rational proof or a regular scalar evaluation is unavailable.
        JvpLimit
            If the proof or evaluation exhausts a bound.
        """
        module = self.qiec_module
        if self._qiec_source is not None and module is not None:
            claims = _authored_implicit_derivatives(
                self._qiec_source, module, self._qiec_file_path
            )
            if name in claims:
                primal, residual = claims[name]
                return _certify_implicit_gradient(
                    module, primal, residual, arguments, max_work=max_work, fuel=fuel
                )
        raise ValueError(f"unknown authored implicit derivative `{name}`")

    def authored_derivative_rule(self, name: str) -> RationalDerivativeDeclaration:
        """Resolve a source claim's scalar derivative actions by checked identity.

        Parameters
        ----------
        name : str
            The module-local name in the authored effect law declaration.

        Returns
        -------
        RationalDerivativeDeclaration
            The named primal and actions in the checked source. Use the
            derivative checker or an effect plan request to check the formulas.

        Raises
        ------
        ValueError
            If the checked source has no derivative declaration of this name.
        QiecDiagnosticError
            If the source fails to lower or names an unknown computation.
        """
        module = self.qiec_module
        if self._qiec_source is not None and module is not None:
            rules = _authored_derivative_rules(
                self._qiec_source, module, self._qiec_file_path
            )
            if name in rules:
                return rules[name]
        raise ValueError(f"unknown authored derivative rule `{name}`")

    def authored_bernoulli_completion(
        self,
        name: str,
        arguments: tuple[int | Fraction, ...],
        direction: tuple[int | Fraction, ...],
        *,
        completed_module: QiecModule | None = None,
        fuel: int = 65_536,
    ) -> BernoulliCompletion:
        """Check a named source completion at an exact point and direction.

        Parameters
        ----------
        name : str
            The named completion in the checked source.
        arguments, direction : tuple of int or Fraction
            The original computation's arguments and an exact direction.
        completed_module : QiecModule or None
            An optional completed graph to verify against the declaration.
        fuel : int
            The step limit for each ordinary replay.

        Returns
        -------
        BernoulliCompletion
            The completed graph and the exact original, extended and
            projected addressed histories at the requested point.

        Raises
        ------
        ValueError
            If the completion does not exist or the arguments are invalid.
        QiecDiagnosticError
            If the parsed source or completion fails to lower.
        JvpUnsupported
            If the point or completed graph leaves the checked fragment.
        JvpLimit
            If the exact replay exhausts its bound.
        """
        module, source = self.qiec_module, self._qiec_source
        if module is not None and source is not None:
            claims = _authored_bernoulli_completions(
                source, module, self._qiec_file_path
            )
            if name in claims:
                computation, auxiliaries = claims[name]
                return plan_bernoulli_completion(
                    module,
                    computation,
                    arguments,
                    direction,
                    auxiliaries,
                    completed_module=completed_module,
                    fuel=fuel,
                )
        raise ValueError(f"unknown authored Bernoulli completion `{name}`")

    def authored_site_estimators(self, computation: str) -> tuple[SiteEstimator, ...]:
        """Return the explicit estimator policies for one lexical computation.

        Parameters
        ----------
        computation : str
            The name of the authored computation containing the sample requests.

        Returns
        -------
        tuple of SiteEstimator
            The policies in source order, bound to the original static
            sites. A computation with no assignments has an empty tuple.
            The estimator planner checks which sites execute at its point.

        Raises
        ------
        ValueError
            If the source has no authored computation of this name.
        QiecDiagnosticError
            If the checked source or an estimator assignment fails to lower.
        """
        module, source = self.qiec_module, self._qiec_source
        if (
            module is not None
            and source is not None
            and any(
                isinstance(item, QiecComputationDecl) and item.name == computation
                for item in source.statements
            )
        ):
            return _authored_site_estimators(source, module, self._qiec_file_path).get(
                computation, ()
            )
        raise ValueError(f"unknown authored site-estimator computation `{computation}`")

    def effect_plan(
        self,
        name: str,
        *,
        obligations: tuple[EffectLawObligation, ...] = (),
        interchanges: tuple[FiniteHandlerInterchange, ...] = (),
        law_evidence: tuple[EffectLawEvidence, ...] = (),
        max_assignments: int = 65_536,
        max_work: int = 65_536,
        fuel: int = 65_536,
    ) -> EffectPlan:
        """Report checked effect analysis for one of the source's entry points.

        Parameters
        ----------
        name : str
            The program or computation entry point's name.
        obligations : tuple[EffectLawObligation, ...]
            The additional nominal equations to check alongside this source's
            authored laws. The source's laws are reported as compilation
            decided them; the limits below apply to these additional ones.
        interchanges : tuple[FiniteHandlerInterchange, ...]
            The additional finite handler interchanges to check after
            those declared in the source.
        law_evidence : tuple[EffectLawEvidence, ...]
            Claimed tests or assumptions bound to the requested obligations.
        max_assignments : int
            The domain size limit per finite obligation.
        max_work : int
            The work limit per scalar obligation.
        fuel : int
            The step limit per side and assignment in an exact interpreter.

        Returns
        -------
        EffectPlan
            The entry's carrier reports, separately checked obligations,
            and the stages and obstacles of the ordinary discharge result.
            For a program, retains the matching parsed source for target
            reports on the public export.

        Raises
        ------
        ExecutionFailure
            If the source does not have the named checked entry point.
        ValueError
            If a requested resource limit is invalid.
        """
        entry = self.entry(name)
        module = self.qiec_module
        assert module is not None
        if entry.kind == "program":
            root = next(
                item.computation for item in module.entries if item.name == name
            )
        else:
            root = next(item.id for item in module.computations if item.name == name)
        authored: tuple[tuple[str, FiniteHandlerInterchange], ...] = ()
        declared: tuple[EffectLawObligation, ...] = ()
        if self._qiec_source is not None:
            authored = _authored_effect_interchanges(
                self._qiec_source, module, self._qiec_file_path
            )
            declared = _authored_effect_law_obligations(
                self._qiec_source, module, self._qiec_file_path
            )
            obligations = (*declared, *obligations)
        plan = checked_effect_plan(
            EffectLawBundle(module=module, obligations=obligations),
            root,
            interchanges=(*(statement for _, statement in authored), *interchanges),
            law_evidence=law_evidence,
            max_assignments=max_assignments,
            max_work=max_work,
            fuel=fuel,
            authored=frozenset(declared),
            interchange_names=tuple(name for name, _ in authored),
        )
        if entry.kind == "program" and self._qiec_source is not None:
            return plan._with_program_source(self._qiec_source)
        return plan

    def _lower_qiec(self, module: Module) -> QiecModule:
        """Lower the source's QIEC surface to a checked module.

        Parameters
        ----------
        module : Module
            The parsed source, QIEC surface included.

        Returns
        -------
        QiecModule
            The checked module; when a program falls in a gap of the
            elaboration, the module of the other declarations with the
            gap recorded.

        Raises
        ------
        QiecDiagnosticError
            If the surface fails to lower other than by a program gap.
        """
        return self._lower_qiec_with_companions(module).module

    def _admit_declared_families(self, module: QiecModule) -> None:
        """Add the families and bijectors a checked module declares to the catalog.

        Each declared family is built at runtime by a
        [`DeclaredLawFactory`][quivers.continuous.declared_laws.DeclaredLawFactory]
        over the checked module, and each declared bijector by
        [`declared_bijector_catalog_entry`][quivers.continuous.declared_bijections.declared_bijector_catalog_entry]. The source catalog, which lowering reads,
        keeps only the families given at construction, since the module
        declares the rest itself.

        Parameters
        ----------
        module : QiecModule
            The checked module.
        """
        if not module.declared_families and not module.declared_bijectors:
            return
        catalog = (
            self._source_family_catalog
            if self._source_family_catalog is not None
            else FamilyCatalog()
        )
        for family in module.declared_families:
            catalog = catalog.with_family(
                family.contract, DeclaredLawFactory(module, family)
            )
        for bijector in module.declared_bijectors:
            catalog = catalog.with_bijector(
                declared_bijector_catalog_entry(module, bijector)
            )
        self._family_catalog = catalog
        self._distribution_families = catalog

    def _lower_qiec_with_companions(self, module: Module) -> CheckedQvrQiec:
        """Keep source interpretation contracts alongside the checked module.

        A lowering is a function of the program, its names, the tables it
        reads, and the compiler, so without a compilation-local family
        catalog (which holds native code by identity) it comes from the
        provider of checked lowerings (`checked_lowerings`), which a command
        backs with the project cache.

        Parameters
        ----------
        module : Module
            The program lowered.

        Returns
        -------
        CheckedQvrQiec
            The checked module with its source companions.

        Raises
        ------
        QiecDiagnosticError
            If the program fails to lower other than by a program gap.
        """

        def lower() -> CheckedQvrQiec:
            """Lower the program.

            Returns
            -------
            CheckedQvrQiec
                The checked module with its source companions.
            """
            return _lower_qvr_with_companions(
                module,
                module_name=self._qiec_module_name,
                file_path=self._qiec_file_path,
                families=self._source_family_catalog,
                members=self._members,
            )

        try:
            if self._source_family_catalog is not None:
                return lower()
            key = lowering_key(
                module,
                module_name=self._qiec_module_name,
                file_path=self._qiec_file_path,
                members=self._members,
                elaborate_programs=True,
            )
            return checked_lowerings().lowered(key, lower)
        except QiecDiagnosticError as error:
            if error.code != GAP_CODE:
                raise
            self._qiec_gaps[error.message] = ProgramGapError(
                error.message
                if error.program is None
                else f"in program {error.program!r}: {error.message}",
                error.line,
                error.column,
            )
            try:
                checked = _lower_qvr_with_companions(
                    module,
                    module_name=self._qiec_module_name,
                    file_path=self._qiec_file_path,
                    elaborate_programs=False,
                    families=self._source_family_catalog,
                    members=self._members,
                )
            except QiecDiagnosticError as unrouted:
                # A define that calls the program has no computation to
                # route to once programs are set aside; the program's own
                # gap is why, so it is the error reported.
                if unrouted.code == "qiec-route":
                    raise error from unrouted
                raise
            return checked.with_(module=checked.module.with_(gap=error.message))

    def compile(self) -> Program:
        """Compile the module into a trainable Program.

        Returns
        -------
        Program
            The compiled nn.Module wrapping the morphism DAG.

        Raises
        ------
        CompileError
            On semantic errors (undefined names, type mismatches, etc.), and
            for a module with typed holes, which has no compiled form; the
            message lists every hole.
        """
        self._specialize_data_objects()
        checked = self.qiec_module
        if checked is not None:
            try:
                refuse_holes(
                    checked,
                    action="compilation to PyTorch",
                    write=name_writer(self._module.spellings),
                    names=instance_names(checked),
                )
            except HoleError as error:
                first = next(
                    (hole.origin for hole in error.holes if hole.origin is not None),
                    None,
                )
                line = 0 if first is None else first.line or 0
                column = 0 if first is None else first.column or 0
                raise CompileError(str(error), line, column) from error
        return self._build_program()

    def check(self) -> None:
        """Compile the module to check it, without keeping a Program.

        Every check `compile` makes is made, but no compiled program
        leaves the call, so a module with typed holes is checked around
        them: a hole is well typed at its goal, and only a compiled form
        has nowhere to put it. Likewise an object whose size data gives,
        with no data bound, is checked at its open size in the checked
        core, and only a compiled form needs the size.

        Raises
        ------
        CompileError
            On semantic errors, as `compile` raises them.
        """
        alphabets = {
            name
            for statement in self._module.statements
            if isinstance(statement, ObjectDecl)
            and isinstance(statement.init, TypeAbstractAlphabet)
            for name in statement.names
        } | self._abstract_families()
        # Without data, an abstract alphabet or family of a signature's
        # checking program and an object whose size data gives have no
        # shape: their open sizes stay in the checked entry telescopes, and
        # the checked core checks the declarations over them, as
        # `compile_env` does.
        bound = bool(getattr(self, "_data_bindings", {}))
        if bound:
            self._specialize_data_objects()
        deferred = (
            self._inferred_dependency_projection(alphabets)
            if alphabets or not bound
            else frozenset()
        )
        if not bound and not deferred:
            self._specialize_data_objects()
        if deferred:
            from quivers.dsl.latent_weights import _references
            from quivers.dsl.program_elaboration import _object_table

            objects = _object_table(self._module.statements)
            cells = chain_cells(self._module)
            module = self.qiec_module
            entries = (
                set() if module is None else {entry.name for entry in module.entries}
            )
            references = _references(self._module)
            applied: set[str] = set()
            frontier = sorted(entries.intersection(references))
            while frontier:
                found = references.get(frontier.pop(), frozenset()) - applied
                applied |= found
                frontier.extend(sorted(found))
            for index in sorted(deferred):
                statement = self._module.statements[index]
                if isinstance(statement, ObjectDecl) and all(
                    name in objects for name in statement.names
                ):
                    continue
                if isinstance(statement, ProgramDecl) and statement.name in entries:
                    continue
                # A composite has no entry of its own, and neither has the
                # cell of a marginalized chain: the core checks each at its
                # applications, in the body of a program it has checked.
                if (
                    isinstance(statement, DefineDecl)
                    or (isinstance(statement, ProgramDecl) and statement.name in cells)
                ) and statement.name in applied:
                    continue
                if (
                    isinstance(statement, ExportDecl)
                    and isinstance(statement.expr, ExprIdent)
                    and statement.expr.name in entries
                ):
                    continue
                if module is not None and module.gap:
                    raise self._qiec_gaps[module.gap]
                raise CompileError(
                    "declarations over an abstract alphabet or an object whose "
                    "size data gives require checked elaboration",
                    statement.line,
                    statement.col,
                )

        self._build_program(defer=deferred)

    def _abstract_families(self) -> frozenset[str]:
        """The types a checking program states without their values.

        Returns
        -------
        frozenset[str]
            The name of each abstract family of a functor parameter or
            sealed module. An object named by one has a shape only at an
            application, so the checked core alone checks a program over
            it. Empty for a program that runs.
        """
        if not self._module.checking or self.qiec_module is None:
            return frozenset()
        return frozenset(
            family.name
            for family in self.qiec_module.families
            if hides_constructors(family)
        )

    def _build_program(self, *, defer: frozenset[int] = frozenset()) -> Program:
        """Compile every concrete statement and assemble the Program.

        Parameters
        ----------
        defer : frozenset[int]
            Statements whose abstract alphabets make them meaningful only
            in the checked module.

        Returns
        -------
        Program
            The compiled program.

        Raises
        ------
        CompileError
            On semantic errors.
        """
        # data bound to one entry size exactly the open objects it reaches;
        # an open object it does not reach, and every declaration that
        # depends on one, is not part of this binding's runtime
        deferred = defer
        if getattr(self, "_data_entry", None) is not None:
            deferred |= self._inferred_dependency_projection()
        self._check_statements(deferred)
        qiec_module = self.qiec_module
        if (
            qiec_module is not None
            and qiec_module.structures != self._structures.structures
        ):
            raise CompileError(
                "the compiled structure declarations differ from the checked "
                "module's: the runtime must be built from the checked core",
                0,
                0,
            )
        program = self._compile_exports()
        # Attach the compiler's deduction and posterior registries to
        # the Program so downstream callers can reach them after
        # `quivers.dsl.load(...)`.
        program.deductions = getattr(self, "_deductions", {})
        program._chart_item_readers = dict(self._chart_item_readers)
        program.posteriors = getattr(self, "_posteriors", {})
        program.syntaxes = getattr(self, "_signatures", {})
        program.theories = getattr(self, "_theories", {})
        program.judgments = getattr(self, "_judgments", {})
        program.refinements = dict(self._refinements)
        program.theory_layer = self._theory_layer
        program.semirings = dict(self._semirings)
        program.encoders = getattr(self, "_encoders", {})
        program.decoders = getattr(self, "_decoders", {})
        program.losses = getattr(self, "_loss_registry", None)
        # Structural components are ordinary PyTorch modules. Register them
        # under stable source-derived names as well as exposing the ergonomic
        # dictionaries above, so ``Program.parameters()``, ``state_dict()``,
        # optimizers, and checkpointing see every learned tensor.
        for role, components in (
            ("encoder", program.encoders),
            ("decoder", program.decoders),
        ):
            for name, component in components.items():
                if isinstance(component, nn.Module):
                    program.add_module(
                        f"_qvr_{role}_{target_identifier(name)}", component
                    )
        # Preserve the checked projection on the compiled container.  A
        # QIEC-only source thus becomes an inspection/evaluation container;
        # its computation graph is never misrepresented as a PyTorch morphism.
        object.__setattr__(program, "qiec", qiec_module)
        if qiec_module is not None:
            self._attach_host_data_types(qiec_module)
        # Wire the loss registry into every compiled deduction so the
        # agenda's rule-firing and chart-completion paths can fire
        # rule-attached and chart-attached losses automatically.
        if program.losses is not None:
            for name, system in program.deductions.items():
                system.losses[name] = program.losses
        return program

    def _compile_exports(self) -> Program:
        """Resolve retained exports without recompiling their declarations.

        Called after ordinary compilation or symbolic environment analysis.
        Deferred statements have not entered the export registry, so their
        generic expressions remain available for later specialization.

        Returns
        -------
        Program
            A container for the retained primary and secondary exports.

        Raises
        ------
        CompileError
            If a retained export names an unknown value or has an invalid type.
        """
        if self._output_expr is None:
            # A module may declare only structural artifacts
            # (signatures, encoders, decoders, losses) with no
            # exported morphism; the returned Program is a container
            # carrying those artifacts.
            program = Program(None)
        elif isinstance(
            self._output_expr, ExprIdent
        ) and self._output_expr.name in getattr(self, "_program_templates", {}):
            # A scalar value interface also has a runtime root. Static
            # interfaces remain families until their arguments are known;
            # both expose named partial application beside the runtime root.
            tmpl_name = self._output_expr.name
            program = Program(self._morphisms.get(tmpl_name))
            invoker = self._make_template_invoker(tmpl_name)
            program.templates = {tmpl_name: invoker}
            # Convenience: ``program.<name>(...)`` works directly.
            object.__setattr__(program, tmpl_name, invoker)
        else:
            root_morphism = self._compile_expr(self._output_expr)
            program = Program(root_morphism)
        # Exports after the first become named accessors on the compiled
        # Program: ``export a`` then ``export b`` makes ``a`` the primary
        # morphism (``program.morphism`` / ``program(...)``) and
        # ``program.b`` the compiled form of the second.
        self._attach_secondary_exports(program)
        return program

    def _specialize_data_objects(self) -> None:
        """Specialize the module at the sizes its data give its open objects.

        The sizes of ``FinSet _`` objects are solved from the bound data.
        The checked module is specialized by substitution
        (`specialize_data_extents`): it is checked once with its objects
        open, and binding data does not elaborate it again, so its size and
        its check time do not depend on the data. The structure statements
        the runtime is built from are rewritten with the sizes. A program's
        own static binders solved from data, and an object binder captured
        by a nested binder, are specialized by elaborating the rewritten
        source instead.
        """
        from quivers.dsl._data_inference import (
            _specialize_program_parameters,
            data_object_extents,
            has_inferred_objects,
            specialize_data_extents,
            with_data_object_extents,
        )

        source = self._qiec_source if self._qiec_source is not None else self._module
        data = getattr(self, "_data_bindings", {})
        entry = getattr(self, "_data_entry", None)
        checked = (
            self.qiec_module
            if self._qiec_source is not None
            and self._qiec_source is source
            and has_inferred_objects(source)
            else self._qiec_module
        )
        reused = (source, checked) if checked is not None else None
        extents = data_object_extents(
            source,
            data,
            entry_name=entry,
            checked_source=reused,
            families=self._source_family_catalog,
        )
        written = with_data_object_extents(source, extents)
        resolved = _specialize_program_parameters(
            written, data, entry_name=entry, families=self._source_family_catalog
        )
        if resolved is source:
            return
        if (
            checked is not None
            and extents
            and resolved is written
            and self._qiec_source is not None
        ):
            module_name = self._qiec_module_name or _module_name(self._qiec_file_path)
            specialized = specialize_data_extents(
                checked,
                extents,
                structure_layer(written, module_name=module_name).structures,
            )
            if specialized is not None:
                self._qiec_module = specialized
                self._admit_declared_families(specialized)
                self._qiec_open_source = source
                self._qiec_source = resolved
                self._module = non_qiec_projection(self._read_structures(resolved))
                return
        self._qiec_module = None
        self._closed_interpretations = ()
        self._packed_interpretations = ()
        self._qiec_generated_declarations = ()
        self._qiec_local_arrow_programs = None
        self._assumed_effect_claims = None
        if self._qiec_source is not None:
            self._qiec_source = resolved
            self._module = non_qiec_projection(self._read_structures(resolved))
        else:
            self._module = self._read_structures(resolved)

    def _read_structures(self, module: Module) -> Module:
        """Read a module's structure statements through their structure terms.

        The runtime is built from the statements the structure layer
        decodes to, which is the layer the checked module records, so every
        object, program, deduction, relation, and loss the runtime builds
        is a function of the checked core.

        Parameters
        ----------
        module : Module
            The module, with its latent-weight heads expanded.

        Returns
        -------
        Module
            The module with each structure statement replaced by its decoded
            structure declarations.

        Raises
        ------
        CompileError
            If a statement holds a value no structure term represents.
        """
        module_name = self._qiec_module_name
        if module_name is None:
            module_name = _module_name(self._qiec_file_path)
        try:
            self._structures = structure_layer(module, module_name=module_name)
            return structured_module(module, self._structures)
        except StructureEncodingError as error:
            raise CompileError(str(error), 0, 0) from error

    def _reuse_checked_source(
        self,
        source: Module,
        checked: QiecModule,
        closed_interpretations: tuple[ClosedInterpretationBinding, ...] = (),
        packed_interpretations: tuple[PackedBooleanInterpretationBinding, ...] = (),
    ) -> bool:
        """Seed the lazy checked cache only when source expansion kept its identity.

        A module a program gap stopped is lowered again instead, so the
        compiler holds the gap's location.

        Parameters
        ----------
        source : Module
            The source the checked module was lowered from.
        checked : QiecModule
            The checked module.
        closed_interpretations : tuple[ClosedInterpretationBinding, ...]
            Its closed interpretation bindings.
        packed_interpretations : tuple[PackedBooleanInterpretationBinding, ...]
            Its packed Boolean interpretation bindings.

        Returns
        -------
        bool
            Whether the cache was seeded.
        """
        if self._qiec_source is not source or checked.gap:
            return False
        expected = (
            self._source_family_catalog.definitions
            if self._source_family_catalog is not None
            else ()
        )
        if checked.distribution_families != expected:
            return False
        self._qiec_module = checked
        self._admit_declared_families(checked)
        self._closed_interpretations = closed_interpretations
        self._packed_interpretations = packed_interpretations
        self._qiec_generated_declarations = ()
        self._qiec_local_arrow_programs = None
        self._assumed_effect_claims = None
        return True

    def _attach_host_data_types(self, module: QiecModule) -> None:
        """Give each compiled program the checked types of its host data.

        A program's checked entry types every free name its steps read
        (its ``data`` parameters) and every group map (its ``index map``
        parameters); the compiled program refuses a run whose supplied
        data do not inhabit those types, so it computes only the model
        the checked module describes. An input that fills a parameter of
        a plated draw directly may also be supplied without its plate
        axis, as one value every row shares.

        Parameters
        ----------
        module : QiecModule
            The checked module.
        """
        compiled = {
            **getattr(self, "_posteriors", {}),
            **self._morphisms,
        }
        for entry in module.entries:
            target = compiled.get(entry.name)
            if not isinstance(target, MonadicProgram | CheckedProgram):
                continue
            self._attach_program_contract(target, module, entry)

    def _attach_program_contract(
        self,
        target: MonadicProgram | CheckedProgram,
        module: QiecModule,
        entry: ProgramEntry,
    ) -> None:
        from quivers.dsl._data_inference import external_index_bounds

        forms = self._forms
        assert forms is not None and forms.module is module, "the module compiled"
        target.input_contract = entry
        if isinstance(target, MonadicProgram):
            target.host_output_types = _output_types(module, entry)
            if not isinstance(target, CheckedProgram):
                target.host_held_types = _held_types(forms.of(entry.name), entry)
        target.host_index_bounds = external_index_bounds(module, entry)
        target.host_data_types = {
            parameter.name: parameter.type
            for parameter in entry.parameters
            if parameter.role in ("data", "index_map", "observation", "scalar")
        }
        target.host_data_shared = frozenset(
            parameter.name for parameter in entry.parameters if parameter.per_row
        )
        target.site_plates = {
            site.name: _plate_axes(site.batch) for site in entry.sites
        }
        target.host_data_notes = passed_data_notes(module, entry.name)
        target.host_entry = program_computation(module, entry.name)
        target.host_registry = declaration_registry(module)

    def _attach_secondary_exports(self, program: "Program") -> None:
        """Expose every export after the first as a named attribute.

        The first export is the module's primary output (already wrapped
        as ``program``). Each later ``export <name>`` is compiled and
        attached under its name so callers reach it via
        ``program.<name>``: a program module exporting both a plain
        composite and its probabilistic-program surface makes the
        composite the callable primary while keeping the program body
        reachable by name for tracing.

        Attachment goes through ``object.__setattr__`` so a
        morphism-valued export is stored as a plain attribute rather than
        an ``nn`` submodule, which would otherwise fold its parameters
        into the primary's optimiser view. Names colliding with an
        existing Program attribute (``morphism``, ``domain``, ...) are
        skipped so a secondary export never shadows the public surface.
        """
        exports = getattr(self, "_exports", [])
        templates = getattr(self, "_program_templates", {})
        for expr in exports[1:]:
            if not isinstance(expr, ExprIdent):
                continue
            name = expr.name
            if hasattr(program, name):
                continue
            if name in templates:
                value: object = self._make_template_invoker(name)
            else:
                value = self._compile_expr(expr)
            object.__setattr__(program, name, value)

    @property
    def deferred_statements(self) -> tuple[Statement, ...]:
        """Authored declarations awaiting finite-object specialization.

        Returns
        -------
        tuple[Statement, ...]
            Uncompiled declarations in source order, retaining their authored
            types. No finite cardinalities are invented for these declarations.
        """
        return self._deferred_statements

    def _inferred_dependency_projection(
        self, symbolic_objects: set[str] | None = None
    ) -> frozenset[int]:
        """Defer unresolved objects and their transitive runtime dependents.

        The original source and checked QIEC module stay intact. Existing
        morphism-expression dependency analysis supplies value edges; checked
        entry telescopes supply program extent dependencies.

        Parameters
        ----------
        symbolic_objects : set[str] or None
            Abstract alphabets and families in a signature's checking
            program.

        Returns
        -------
        frozenset[int]
            Source statement positions awaiting runtime specialization.
        """
        from quivers.dsl._data_inference import _inferred_objects
        from quivers.dsl.latent_weights import _references
        from quivers.dsl.step_resolution import _expr_ident_names
        from quivers.dsl.program_templates import static_program_parameters

        inferred = set(_inferred_objects(self._module))
        if symbolic_objects is not None:
            inferred.update(symbolic_objects)

        if not inferred:
            return frozenset()
        symbolic = frozenset(symbolic_objects or ())
        graph = _references(self._module)
        checked = self.qiec_module
        entries = {} if checked is None else {e.name: e for e in checked.entries}
        # Call lowering erases the whole module, including the abstract
        # siblings of a concrete application. Check the entries in the
        # typed core until the run-time module has fixed those sizes.
        if (
            symbolic
            and self._module.checking
            and checked is not None
            and any(
                isinstance(term, IndexVariable) and term.size_of is not None
                for term in nodes(checked)
            )
        ):
            inferred.update(entries)
        object_names = {
            name
            for statement in self._module.statements
            if isinstance(statement, ObjectDecl)
            for name in statement.names
        }
        dependencies: list[set[str]] = []
        declared: list[tuple[str, ...]] = []
        for statement in self._module.statements:
            names = (
                statement.names
                if isinstance(statement, ObjectDecl | MorphismDecl | CategoryDecl)
                else (cast(str, statement.name),)
                if hasattr(statement, "name")
                else ()
            )
            declared.append(names)
            references: set[str] = set().union(*(graph.get(name, ()) for name in names))
            if isinstance(statement, ProgramDecl) and statement.name in entries:
                # Value-input names occupy a different namespace from axes;
                # checked telescopes, not spelling collisions, fix extent use.
                references.difference_update(
                    p.name for p in entries[statement.name].parameters
                )
                authored = {
                    cast(str, p.name) for p in static_program_parameters(statement)
                }
                references.update(
                    binder.name
                    for binder in entries[statement.name].telescope
                    if binder.name not in authored
                )
                references.update(
                    symbolic.intersection(_object_names(statement)) - authored
                )
            else:
                pending: list[object] = [statement]
                while pending:
                    node = pending.pop()
                    if isinstance(node, ObjectExpr):
                        references.update(name.name for name in _type_names(node))
                        for arg in getattr(node, "args", ()):
                            if isinstance(arg, str) and arg in object_names:
                                references.add(arg)
                    if isinstance(node, Expr):
                        references.update(_expr_ident_names(node))
                        name = getattr(node, "object_name", None)
                        if name is not None:
                            references.add(name)
                    if isinstance(node, tuple):
                        pending.extend(node)
                    elif isinstance(node, dx.Model):
                        pending.extend(
                            getattr(node, name)
                            for name in type(node).__field_specs__
                            if name not in {"docs", "line", "col"}
                        )
                if isinstance(statement, SchemaDecl):
                    references.difference_update(
                        name for group in statement.parameters for name in group.names
                    )
                elif isinstance(statement, RuleDecl):
                    references.difference_update(statement.variables)
            dependencies.append(references)
        blocked = set(inferred)
        deferred = {i for i, names in enumerate(declared) if set(names) & blocked}
        dependents: dict[str, list[int]] = {}
        for i, references in enumerate(dependencies):
            for name in references:
                dependents.setdefault(name, []).append(i)
        pending_names = list(blocked)
        while pending_names:
            name = pending_names.pop()
            for i in dependents.get(name, ()):
                if i in deferred:
                    continue
                deferred.add(i)
                for defined in declared[i]:
                    if defined not in blocked:
                        blocked.add(defined)
                        pending_names.append(defined)
        return frozenset(deferred)

    def compile_env(self, *, defer_unresolved: bool = False) -> dict:
        """Compile all statements and return the full environment.

        Useful for inspection without requiring an output declaration.

        Parameters
        ----------
        defer_unresolved : bool
            Retain unresolved finite objects and their dependent declarations
            symbolically, compiling independent declarations for inspection.
            False requires data to specialize every inferred object.

        Returns
        -------
        dict
            Combined environment of every declared atom: the active
            algebra, objects, spaces, morphisms, rules, programs
            (parametric templates), deductions, signatures, encoders,
            decoders, losses, bundles, contractions, transformations.

        Raises
        ------
        CompileError
            On semantic errors, as `check` raises them: the statements are
            checked by the same pass.
        """
        deferred = (
            self._inferred_dependency_projection() if defer_unresolved else frozenset()
        )
        if not deferred:
            self._specialize_data_objects()
        self._check_statements(deferred)
        env: dict = {}
        env["__algebra__"] = self._algebra
        qiec_module = self.qiec_module
        if qiec_module is not None:
            self._attach_host_data_types(qiec_module)
            env["__qiec__"] = qiec_module
        for name, obj in self._objects.items():
            env[name] = obj
        for name, space in self._spaces.items():
            env[name] = space
        for name, morph in self._morphisms.items():
            env[name] = morph
        for name, rule in self._rules.items():
            env[name] = rule
        for name, tmpl in getattr(self, "_program_templates", {}).items():
            env[name] = tmpl
        for name, system in getattr(self, "_deductions", {}).items():
            env[name] = system
        for name, sig in getattr(self, "_signatures", {}).items():
            env[name] = sig
        for name, enc in getattr(self, "_encoders", {}).items():
            env[name] = enc
        for name, dec in getattr(self, "_decoders", {}).items():
            env[name] = dec
        reg = getattr(self, "_loss_registry", None)
        if reg is not None:
            for entry in reg.entries:
                env[entry.name] = entry
        for name, bundle in self._bundles.items():
            env[name] = bundle
        for name, contr in getattr(self, "_contractions", {}).items():
            env[name] = contr
        for statement in self._deferred_statements:
            names = getattr(statement, "names", ()) or (
                (statement.name,) if hasattr(statement, "name") else ()
            )
            for name in names:
                env.setdefault(name, statement)
        return env

    def _check_statements(self, deferred: frozenset[int]) -> None:
        """Compile every statement not deferred and check what spans them.

        This is the statement half of the module's well-formedness, made
        once for every route that compiles or checks it: each statement's
        own checks, then the judgments and lexicons over the compiled
        statements, the theories, views, and models against the checked
        core, and the semiring instances against their theories.

        Parameters
        ----------
        deferred : frozenset[int]
            The indices of the statements meaningful only in the checked
            module, which are recorded and not compiled.

        Raises
        ------
        CompileError
            At the first statement, judgment, lexicon, theory, view, model,
            or semiring refused.
        """
        self._deferred_statements = tuple(
            statement
            for index, statement in enumerate(self._module.statements)
            if index in deferred
        )
        compiled: list[Statement] = []
        for index, stmt in enumerate(self._module.statements):
            if index in deferred:
                if isinstance(stmt, ProgramDecl):
                    self._program_decls[stmt.name] = stmt
                continue
            self._compile_statement(stmt)
            compiled.append(stmt)
        self._finish_object_languages(tuple(compiled))
        self._finish_theories()
        self._finish_semirings()

    def _finish_semirings(self) -> None:
        """Check the semiring instances and what each deduction's semiring owes.

        Every ``semiring`` instance is checked against the laws of its
        theory. A deduction whose rules may derive an item from itself must
        run in an instance whose theory guarantees the fixpoint, be generic
        over such a theory, or declare how its iteration stops.

        Raises
        ------
        CompileError
            At the first instance or deduction refused.
        """
        statements = self._module.statements
        instances = declared_instances(statements)
        try:
            for decl in instances.values():
                theory = self._theory_layer.theories.get(decl.theory)
                if theory is None:
                    raise SemiringError(
                        f"semiring {decl.name!r} instantiates {decl.theory!r}, "
                        "which is not a theory in scope",
                        decl.line,
                        decl.col,
                    )
                self._semirings[decl.name] = check_instance(decl, theory)
            for stmt in statements:
                if not isinstance(stmt, DeductionDecl):
                    continue
                system = getattr(self, "_deductions", {}).get(stmt.name)
                if system is None:
                    continue
                choice = deduction_semiring(stmt, instances)
                if choice.theory is not None:
                    value = self._theory_layer.theories.get(choice.theory)
                    if value is None or SEMIRING_THEORY not in (
                        value.name,
                        *value.closure,
                    ):
                        assert stmt.semiring is not None
                        raise SemiringError(
                            f"deduction {stmt.name!r} is generic over "
                            f"{choice.theory!r}, which is not a theory that "
                            f"includes {SEMIRING_THEORY}",
                            stmt.semiring.line,
                            stmt.semiring.col,
                        )
                    guaranteed, label = convergent(value), choice.theory
                elif choice.instance is not None:
                    checked = self._semirings[choice.instance]
                    guaranteed = checked.convergent
                    label = f"{choice.instance} (an instance of {checked.theory})"
                else:
                    guaranteed, label = False, "the log semiring"
                require_convergence(
                    stmt,
                    position_slots(stmt),
                    convergent=guaranteed,
                    semiring=label,
                )
        except SemiringError as error:
            raise CompileError(error.message, error.line, error.col) from error

    def _finish_theories(self) -> None:
        """Check the module's theories, views, and models.

        Runs once every statement is compiled, against the checked QIEC
        core, whose types and computations interpret the models.

        Raises
        ------
        CompileError
            At the first theory, view, model, or inclusion the theory layer
            refuses.
        """
        if not self._theory_layer.declarations:
            return
        try:
            self._theory_layer.check(self.qiec_module)
        except TheoryError as error:
            raise CompileError(error.message, error.line, error.col) from error

    def _compile_statement(self, stmt: Statement) -> None:
        """Dispatch to the appropriate statement compiler."""
        if isinstance(stmt, CompositionDecl):
            self._compile_composition(stmt)
        elif isinstance(stmt, CategoryDecl):
            self._compile_category(stmt)
        elif isinstance(stmt, RuleDecl):
            self._compile_rule(stmt)
        elif isinstance(stmt, SchemaDecl):
            self._compile_schema(stmt)
        elif isinstance(stmt, ObjectDecl):
            self._compile_type(stmt)
        elif isinstance(stmt, BundleDecl):
            self._compile_bundle(stmt)
        elif isinstance(stmt, MorphismDecl):
            self._compile_morphism(stmt)
        elif isinstance(stmt, ProgramDecl):
            self._program_decls[stmt.name] = stmt
            if stmt.name in chain_cells(self._module):
                # The cell of a marginalized chain has no value of its
                # own; the scan that runs it compiles it.
                return
            self._compile_program(stmt)
        elif isinstance(stmt, ContractionDecl):
            self._compile_contraction(stmt)
        elif isinstance(stmt, DefineDecl):
            self._compile_define(stmt)
        elif isinstance(stmt, ExportDecl):
            self._compile_export(stmt)
        elif isinstance(stmt, DeductionDecl):
            self._compile_deduction(stmt)
        elif isinstance(stmt, SyntaxDecl):
            self._compile_signature(stmt)
        elif isinstance(stmt, JudgmentDecl):
            self._compile_judgment(stmt)
        elif isinstance(stmt, EncoderDecl):
            self._compile_encoder(stmt)
        elif isinstance(stmt, DecoderDecl):
            self._compile_decoder(stmt)
        elif isinstance(stmt, LossDecl):
            self._compile_loss(stmt)
        elif isinstance(stmt, TheoryDecl | ViewDecl | ModelDecl):
            self._theory_layer.add(stmt)
        elif isinstance(stmt, SemiringDecl):
            # An instance is checked against its theory once the theory
            # layer is (`_finish_semirings`).
            pass
        elif isinstance(stmt, ShareDecl):
            # A share ties sites and parameters where programs draw from
            # programs; checking it here reports a mismatch at the share.
            self._declared_site_ties()
        else:
            raise CompileError(f"unknown statement type: {type(stmt).__name__}")


__all__ = ["Compiler"]
