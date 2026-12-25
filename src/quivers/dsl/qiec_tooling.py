"""Shared QIEC analysis and symbol metadata for interactive tooling.

The runtime compiler and the QIEC lowerer are deliberately separate pipelines.
This module is the small adapter used by ``qvr check``, the REPL, and the LSP:
it lowers and validates QIEC declarations, while continuing to compile the
other QVR declarations in the same source module with their compiler.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Literal

import re

import didactic.api as dx

from quivers._values import HeldValue, OPAQUE_BY_IDENTITY, OPAQUE_BY_VALUE
from quivers.qiec._models import QiecModel
from quivers.dsl._relation_specs import text_relation_members, text_relations
from quivers.dsl._string_graph_members import (
    generating_string_graphs,
    string_graph_members,
)
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.ast_nodes.module import Spellings
from quivers.dsl.modules.elaborate import written_refusal
from quivers.qiec._relation_layout import relation_layout
from quivers.dsl.ast_nodes import LetExprLambda, Module, ProgramDecl, Statement
from quivers.dsl.ast_nodes.program_steps import CallStep, MarginalizeStep
from quivers.dsl.ast_nodes.qiec import (
    QiecCallComputation,
    QiecWeightedTotal,
    QiecComputationDecl,
    QiecInterpretationDecl,
    QiecRelationComposeDecl,
    QiecRelationDecl,
    QiecRelationScoreDecl,
    QiecRelationTransformDecl,
    QiecStringGraphDecl,
    QiecStringGraphScoreDecl,
    QiecSequenceComputation,
    QiecPureBinding,
    QiecInstanceComputation,
    QiecHandlerReturnClause,
    QiecHandlerOperationClause,
    QiecHandleComputation,
    QiecAsPattern,
    QiecBinderPattern,
    QiecCaseComputation,
    QiecConstructorPattern,
    QiecLocalBinding,
    QiecNamePattern,
    QiecOrPattern,
    QiecPattern,
    QiecPatternBind,
    QiecPatternBinding,
    QiecPatternSynonymDecl,
    QiecRecordPattern,
    QiecTuplePattern,
    QiecTypeName,
    QiecIfComputation,
    QiecBindComputation,
    QiecEffectDecl,
    QiecEffectInstanceDecl,
    QiecFamilyDecl,
    QiecHandlerDecl,
    QiecScopedOperationDecl,
    QiecIndexDecl,
    QiecIndexMapDecl,
)
from quivers.dsl.compiler import Compiler, CompileError
from quivers.dsl._effect_law_declarations import (
    AssumedEffectInterchange,
    AssumedEffectLaw,
)
from quivers.dsl.compiler._prelude import ProgramGapError
from quivers.dsl.program_elaboration import GAP_CODE
from quivers.dsl._data_inference import has_inferred_objects
from quivers.dsl.deduction_composition import CompositionError, compose_deductions
from quivers.dsl.emit import module_to_source, static_argument_to_source
from quivers.dsl.meta.provenance import GeneratedDeclaration
from quivers.dsl.meta.provenance import MetaProvenance
from quivers.dsl.qiec_lowering import (
    QIEC_STATEMENT_TYPES,
    _call_operand,
    _contextual_rule_call,
    has_qiec_surface,
    non_qiec_projection,
)
from quivers.qiec import QiecModule
from quivers.qiec.builtins import BUILTIN_EFFECTS
from quivers.qiec.effects import EffectDef, OperationDef
from quivers.qiec.families import FAMILIES
from quivers.qiec.invariants import InternalInvariantError
from quivers.qiec.kinds import ArrowKind, EffectBinder, IndexBinder, TypeBinder
from quivers.qiec.names import member_name
from quivers.qiec.types import FunctionType, TypeExpr, render_static


type QiecBindingKind = Literal[
    "index",
    "index-map",
    "index-constructor",
    "family",
    "constructor",
    "pattern",
    "effect",
    "operation",
    "instance",
    "handler",
    "computation",
    "relation",
    "string-graph",
    "local",
    "parameter",
    "scoped-instance",
    "branch-binder",
]


QIEC_DIAGNOSTIC_CODES = frozenset(
    {
        "qiec-route",
        "qiec-kind",
        "qiec-type",
        "qiec-unbound",
        "qiec-duplicate",
        "qiec-malformed",
        "qiec-foreign",
        "qiec-forward-shape",
        "qiec-reverse-shape",
        "qiec-index",
        "qiec-row",
        "qiec-coverage",
        "qiec-skolem-escape",
        "qiec-handler",
        "qiec-scoped-operation",
        "qiec-handler-body",
        "qiec-unhandled-effect",
        "qiec-backend",
        "qiec-builtin:host-only",
        "qiec-call",
        "qiec-call-arity",
        "qiec-collection:filter:dynamic-shape",
        "qiec-recursion",
        "qiec-resumption",
        "qiec-instance-escape",
        "qiec-program-gap",
        "qiec-deduction-outcomes",
        "qiec-interpretation",
        "qiec-reindexed-proof",
        "qiec-relation-score",
        "qiec-relation-declaration",
        "qiec-string-graph-declaration",
        "qiec-string-graph-score",
        "qiec-static-assert",
        "qiec-rule-assert",
        "qiec-splice",
        "qiec-deriving",
        "qiec-phase",
        "qiec-meta",
        "qiec-meta-name",
        "qiec-hole",
        "qiec-hole-goal",
        "qiec-hole-fill",
        "qiec-axis",
        "qiec-theory",
        "qiec-ambiguous",
        "qiec-arrow",
        "qiec-bijector",
        "qiec-capability",
        "qiec-chain-entry",
        "qiec-collection:filter:arguments",
        "qiec-cumulative",
        "qiec-declared-law",
        "qiec-deduction",
        "qiec-deduction-linear-goal",
        "qiec-deduction-rule-guard",
        "qiec-deduction-rule-weight",
        "qiec-distribution",
        "qiec-effect-checkpoint-derivative",
        "qiec-effect-completion",
        "qiec-effect-derivative",
        "qiec-effect-implicit-derivative",
        "qiec-effect-interchange",
        "qiec-effect-law",
        "qiec-elaboration",
        "qiec-forward-comparison-use",
        "qiec-forward-limit",
        "qiec-function",
        "qiec-ir",
        "qiec-json",
        "qiec-lexicon",
        "qiec-linearity",
        "qiec-lowering",
        "qiec-module-graph",
        "qiec-notation",
        "qiec-pattern",
        "qiec-primitive",
        "qiec-program",
        "qiec-pullback-observation",
        "qiec-pullback-source",
        "qiec-pure-application",
        "qiec-redundant",
        "qiec-relation-signature",
        "qiec-relation-word",
        "qiec-reverse-compile-limit",
        "qiec-reverse-limit",
        "qiec-reverse-multishot-limit",
        "qiec-reverse-multishot-shape",
        "qiec-reverse-sink-limit",
        "qiec-row-open",
        "qiec-row-overlap",
        "qiec-run-argument",
        "qiec-parameter",
        "qiec-run-arity",
        "qiec-run-cache",
        "qiec-run-computation",
        "qiec-run-config",
        "qiec-run-data",
        "qiec-run-evaluation",
        "qiec-run-fuel",
        "qiec-run-module",
        "qiec-run-provider",
        "qiec-run-result",
        "qiec-run-resume",
        "qiec-run-site",
        "qiec-run-static",
        "qiec-run-type",
        "qiec-run-unhandled",
        "qiec-run-validator",
        "qiec-semiring",
        "qiec-share",
        "qiec-simplex",
        "qiec-site-estimator",
        "qiec-static",
        "qiec-structural-law",
        "qiec-structure",
        "qiec-tunnel",
        "qiec-unreachable",
        "qiec-value",
        "qiec-weighted-total",
    }
)


class QiecToolingDiagnostic(dx.Model):
    """A frontend-neutral QIEC diagnostic."""

    message: str
    code: str
    line: int = 0
    col: int = 0


class QiecBinding(QiecModel):
    """One source-level name exposed to completion and navigation."""

    name: str
    kind: QiecBindingKind
    declaration: HeldValue = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    owner: Statement = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    scope: tuple[int, int] | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )
    """The 1-based line range the binding is visible over.

    ``None`` for a module-level declaration, which is visible throughout.
    A local binder carries the span of the region that may refer to it,
    so a tool can offer it at a position inside that region and nowhere
    else.
    """
    provenance: MetaProvenance | None = None
    """The checked splice or deriving site for a generated name."""

    @property
    def is_local(self) -> bool:
        """Whether this binding is confined to part of one declaration.

        Returns
        -------
        bool
            True when the binding carries a lexical scope, which is how
            a caller distinguishes a name that may be offered anywhere in
            the module from one that may not.
        """
        return self.scope is not None

    def covers(self, line: int) -> bool:
        """Whether this binding is visible at a source line.

        Parameters
        ----------
        line : int
            1-based line number.

        Returns
        -------
        bool
            True for a module-level binding at any line, and for a local
            binding only inside its own span. A tool that offers a local
            outside its span is offering a name that does not resolve.
        """
        if self.scope is None:
            return True
        start, end = self.scope
        return start <= line <= end

    @property
    def qualified_name(self) -> str:
        """Return the declaration-qualified identity of this binding.

        Signature members are scoped by their owning index, family, or effect.
        Top-level declarations already have a module-level identity, so their
        qualified spelling is just their authored name.

        Returns
        -------
        str
            ``Owner.member`` for a signature member, and the bare name
            for a top-level declaration.
        """

        if self.declaration is self.owner:
            return self.name
        owner_name = getattr(self.owner, "name", None)
        if isinstance(owner_name, str):
            return f"{owner_name}.{self.name}"
        return self.name

    @property
    def semantic_kind(self) -> str:
        """The token class a highlighter should give this binding.

        Returns
        -------
        str
            One of ``"type"``, ``"function"``, or ``"variable"``. The
            mapping is coarser than `kind` on purpose: an editor theme
            colours by role, and an index, a family, and an effect all
            read as types at a use site.
        """
        if self.kind in {"index", "family", "effect", "relation", "string-graph"}:
            return "type"
        if self.kind == "instance":
            return "variable"
        if self.kind in {"index-constructor", "constructor", "pattern", "operation"}:
            return "function"
        if self.kind in {"handler", "computation", "index-map"}:
            return "function"
        if self.kind == "branch-binder":
            return "variable"
        return "variable"


class ToolingAnalysis(QiecModel):
    """The two elaboration products needed by user-facing tools.

    ``assumed_effect_laws`` and ``assumed_effect_interchanges`` are the
    records of the laws and interchanges the source takes as assumed, empty
    when its QIEC surface did not lower.
    """

    compiler: Compiler = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    env: dict[str, HeldValue] = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    non_qiec_module: Module = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    qiec_module: QiecModule | None = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    qiec_diagnostics: tuple[QiecToolingDiagnostic, ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    compile_error: CompileError | None = dx.field(
        opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    assumed_effect_laws: tuple[AssumedEffectLaw, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    assumed_effect_interchanges: tuple[AssumedEffectInterchange, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )


def is_qiec_statement(statement: Statement) -> bool:
    """Return whether ``statement`` belongs to the QIEC surface.

    Parameters
    ----------
    statement : Statement
        The parsed statement to classify.

    Returns
    -------
    bool
        True for a QIEC declaration. This is the split the tooling layer
        works from: QIEC statements go to the lowerer and everything else
        to the existing compiler.
    """

    return isinstance(statement, QIEC_STATEMENT_TYPES)


def analyze_module(
    module: Module,
    *,
    module_name: str,
    file_path: str | None = None,
    compile_categorical: bool = True,
    members: Iterable[str] = (),
) -> ToolingAnalysis:
    """Run the QIEC lowerer and existing compiler without conflating them.

    QIEC failures are returned as stable diagnostics. Existing compiler errors
    remain separately typed so callers can retain their established diagnostic
    code and presentation.

    Parameters
    ----------
    module : Module
        The parsed module, carrying both QIEC and ordinary declarations.
    module_name : str
        Name the QIEC lowerer derives stable identities from. Two modules
        of the same name produce the same identities, so this must match
        what the rest of the pipeline uses.
    file_path : str or None
        Path recorded on diagnostics, or None when the source has no file.
    compile_categorical : bool
        Also compile ordinary declarations. A caller with an independently
        established family-shape error may disable this pass while retaining
        QIEC diagnostics from the shared analyzer.
    members : Iterable[str]
        Generated relation and string-graph members to declare beyond those
        the module names, such as a member a tool is asked to run.

    Returns
    -------
    ToolingAnalysis
        The compiler, its environment, the non-QIEC projection, the
        lowered QIEC module when lowering succeeded, the QIEC
        diagnostics, and the compiler error when one occurred. A refused
        half does not raise: a tool needs whichever half succeeded even
        when the other failed. An exception that is no refusal
        (`refusal_code`) does.
    """

    qiec_module: QiecModule | None = None
    qiec_diags: list[QiecToolingDiagnostic] = []
    assumed_laws: tuple[AssumedEffectLaw, ...] = ()
    assumed_interchanges: tuple[AssumedEffectInterchange, ...] = ()
    non_qiec_module = non_qiec_projection(module)
    try:
        compiler = Compiler(
            module,
            module_name=module_name,
            file_path=file_path or "<source>",
            members=members,
        )
        qiec_module = compiler.qiec_module
        assumed_laws = compiler.assumed_effect_laws
        assumed_interchanges = compiler.assumed_effect_interchanges
    except Exception as error:
        if not has_qiec_surface(module) or refusal_code(error) is None:
            raise
        qiec_diags.append(qiec_diagnostic(error, module.spellings))
        # Composing deductions generates QIEC declarations of its own (a
        # signature's item family, inclusions, and folds), so the ordinary
        # declarations are those of the composed program.
        try:
            composed = compose_deductions(module)
        except CompositionError as composition:
            raise CompileError(
                str(composition), composition.line, composition.col
            ) from composition
        compiler = Compiler(non_qiec_projection(composed), lower_qiec=False)
    compile_error: CompileError | None = None
    try:
        env = (
            compiler.compile_env(defer_unresolved=has_inferred_objects(module))
            if compile_categorical
            else {}
        )
        if compile_categorical:
            compiler._compile_exports()
    except CompileError as error:
        compile_error = error.with_message(written_refusal(error, module.spellings))
        env = {}
    # A program gap is one diagnostic at its step: the compile error when
    # compiling stopped at it, and a QIEC diagnostic otherwise.
    if (
        qiec_module is not None
        and qiec_module.gap
        and not isinstance(compile_error, ProgramGapError)
    ):
        gap = compiler._qiec_gaps[qiec_module.gap]
        qiec_diags.append(
            QiecToolingDiagnostic(
                message=written_refusal(gap, module.spellings),
                code=GAP_CODE,
                line=gap.line,
                col=gap.col,
            )
        )
    for name, declaration in qiec_surface_values(module).items():
        env.setdefault(name, declaration)
    return ToolingAnalysis(
        compiler=compiler,
        env=env,
        non_qiec_module=non_qiec_module,
        qiec_module=qiec_module,
        qiec_diagnostics=tuple(qiec_diags),
        compile_error=compile_error,
        assumed_effect_laws=assumed_laws,
        assumed_effect_interchanges=assumed_interchanges,
    )


def compile_error_code(error: CompileError) -> str:
    """The diagnostic code a compile error is reported under.

    Parameters
    ----------
    error : CompileError
        The error the compiler raised.

    Returns
    -------
    str
        The program-gap code for a gap the compiler stopped at, and
        ``"compile"`` for any other error.
    """
    return GAP_CODE if isinstance(error, ProgramGapError) else error.code


KERNEL_CODE = re.compile(r"kernel:[a-z0-9_]+(:[a-z0-9_-]+)?")
"""The codes of the tensor kernels' own rules, ``kernel:KERNEL:PART``, and
``kernel:unknown`` for a name no kernel has."""

INTERNAL_CODE = "internal-error"
"""The code a tool reports an `InternalInvariantError` under: a defect of
Quivers, which no change to the program is asked to repair."""


def is_published_code(code: str) -> bool:
    """Whether a code is one a refusal of a program may carry.

    Parameters
    ----------
    code : str
        A diagnostic code.

    Returns
    -------
    bool
        True for a member of `QIEC_DIAGNOSTIC_CODES`, a tensor kernel's
        code, and ``compile``.
    """
    return (
        code in QIEC_DIAGNOSTIC_CODES
        or code == "compile"
        or KERNEL_CODE.fullmatch(code) is not None
    )


def refusal_code(error: Exception) -> str | None:
    """The code an exception met while checking a module is reported under.

    Parameters
    ----------
    error : Exception
        The exception.

    Returns
    -------
    str | None
        The published code it carries, the compile code of a compile
        error, or the internal code of a broken invariant; None for any
        other exception, which is no refusal and is raised.
    """
    if isinstance(error, InternalInvariantError):
        return INTERNAL_CODE
    if isinstance(error, CompileError):
        return compile_error_code(error)
    code = getattr(error, "code", None)
    return code if isinstance(code, str) and is_published_code(code) else None


def target_diagnostics(
    checked: QiecModule, source: Module, target: str
) -> tuple[QiecToolingDiagnostic, ...]:
    """Check a target against an already checked source module.

    Capability diagnostics take precedence over target-plan refusals. The
    authoritative transpile preflights perform both checks; this adapter only
    translates their results into the diagnostic record shared by tools.
    It neither parses nor elaborates the source again. A request-local
    preparation shares the checked module's structural projection between
    capability checking and planning.

    Parameters
    ----------
    checked : QiecModule
        The checked QIEC projection of ``source``.
    source : Module
        The corresponding parsed source module.
    target : str
        The transpile target.

    Returns
    -------
    tuple[QiecToolingDiagnostic, ...]
        Capability failures with their source origins, or plan refusals with
        the original structured kinds and messages. An empty tuple means
        these preflights admitted the module; rendering may impose further
        restrictions.
    """
    from quivers.transpile._api import UnsupportedConstruct
    from quivers.transpile.plan import _TargetPreparation
    from quivers.transpile.qiec_ir import (
        analyze_qiec_capabilities,
        host_runtime_capability_diagnostics,
    )

    try:
        preparation = _TargetPreparation(checked, source, target)
        capabilities = host_runtime_capability_diagnostics(preparation.module, target)
        if not capabilities:
            capabilities = analyze_qiec_capabilities(preparation.projection, target)
        if capabilities:
            return tuple(
                QiecToolingDiagnostic(
                    message=diagnostic.message,
                    code=diagnostic.kind,
                    line=(diagnostic.origin.line or 0) if diagnostic.origin else 0,
                    col=(diagnostic.origin.column or 0) if diagnostic.origin else 0,
                )
                for diagnostic in capabilities
            )
        preparation.checked_program_plan()
    except UnsupportedConstruct as error:
        return tuple(
            QiecToolingDiagnostic(message=str(error), code=kind) for kind in error.kinds
        )
    return ()


def qiec_diagnostic(
    error: Exception, spellings: Spellings | None
) -> QiecToolingDiagnostic:
    """The diagnostic of a refusal the lowerer or the kernel raised.

    Parameters
    ----------
    error : Exception
        The exception raised by the lowerer or the kernel.
    spellings : Spellings | None
        How the analyzed module's scopes write the names a refusal
        mentions (`Module.spellings`).

    Returns
    -------
    QiecToolingDiagnostic
        A diagnostic under the code the refusal carries (`refusal_code`).
        A QIEC refusal's message names each item as its line's scope
        writes it (`written_refusal`).

    Raises
    ------
    Exception
        The exception itself, when it is no refusal.
    """
    code = refusal_code(error)
    if code is None:
        raise error
    return QiecToolingDiagnostic(
        message=written_refusal(error, spellings)
        if isinstance(error, QiecDiagnosticError | CompileError)
        else str(getattr(error, "message", "") or error),
        code=code,
        line=max(0, int(getattr(error, "line", 0) or 0)),
        col=max(
            0,
            int(getattr(error, "col", None) or getattr(error, "column", 0) or 0),
        ),
    )


def qiec_bindings(
    module: Module, *, generated: tuple[GeneratedDeclaration, ...] = ()
) -> tuple[QiecBinding, ...]:
    """Return authored and generated top-level names and signature members.

    Parameters
    ----------
    module : Module
        The parsed module to read.
    generated : tuple of GeneratedDeclaration
        The checked generated declarations visible in this source.

    Returns
    -------
    tuple[QiecBinding, ...]
        Authored names in source order, followed by generated names in
        splice order. Each declaration appears with the members it owns.
        Names local to a body come from
        [`qiec_local_bindings`][quivers.dsl.qiec_tooling.qiec_local_bindings]
        instead.
    """

    declarations: list[tuple[Statement, MetaProvenance | None]] = [
        (statement, None) for statement in module.statements
    ]
    declarations.extend(
        (item.statement, item.provenance)
        for item in generated
        if isinstance(item.statement, Statement)
    )
    out: list[QiecBinding] = []
    try:
        generating = text_relations(module, "source", "<source>", read_tables=False)
    except QiecDiagnosticError:
        generating = {}
    graphs = generating_string_graphs(module.statements)
    for statement, provenance in declarations:
        if isinstance(statement, QiecIndexDecl):
            out.append(
                QiecBinding(
                    name=statement.name,
                    kind="index",
                    declaration=statement,
                    owner=statement,
                    provenance=provenance,
                )
            )
            out.extend(
                QiecBinding(
                    name=constructor.name,
                    kind="index-constructor",
                    declaration=constructor,
                    owner=statement,
                    provenance=provenance,
                )
                for constructor in statement.constructors
            )
        elif isinstance(statement, QiecIndexMapDecl):
            out.append(
                QiecBinding(
                    name=statement.name,
                    kind="index-map",
                    declaration=statement,
                    owner=statement,
                    provenance=provenance,
                )
            )
        elif isinstance(statement, QiecFamilyDecl):
            out.append(
                QiecBinding(
                    name=statement.name,
                    kind="family",
                    declaration=statement,
                    owner=statement,
                    provenance=provenance,
                )
            )
            out.extend(
                QiecBinding(
                    name=constructor.name,
                    kind="constructor",
                    declaration=constructor,
                    owner=statement,
                    provenance=provenance,
                )
                for constructor in statement.constructors
            )
        elif isinstance(statement, QiecPatternSynonymDecl):
            out.append(
                QiecBinding(
                    name=statement.name,
                    kind="pattern",
                    declaration=statement,
                    owner=statement,
                    provenance=provenance,
                )
            )
        elif isinstance(statement, QiecEffectDecl):
            out.append(
                QiecBinding(
                    name=statement.name,
                    kind="effect",
                    declaration=statement,
                    owner=statement,
                    provenance=provenance,
                )
            )
            out.extend(
                QiecBinding(
                    name=operation.name,
                    kind="operation",
                    declaration=operation,
                    owner=statement,
                    provenance=provenance,
                )
                for operation in statement.operations
            )
        elif isinstance(statement, QiecEffectInstanceDecl):
            out.append(
                QiecBinding(
                    name=statement.name,
                    kind="instance",
                    declaration=statement,
                    owner=statement,
                    provenance=provenance,
                )
            )
        elif isinstance(statement, QiecHandlerDecl | QiecScopedOperationDecl):
            out.append(
                QiecBinding(
                    name=statement.name,
                    kind="handler",
                    declaration=statement,
                    owner=statement,
                    provenance=provenance,
                )
            )
        elif isinstance(
            statement,
            QiecRelationDecl | QiecRelationComposeDecl | QiecRelationTransformDecl,
        ):
            out.append(
                QiecBinding(
                    name=statement.name,
                    kind="relation",
                    declaration=statement,
                    owner=statement,
                    provenance=provenance,
                )
            )
            if statement.name in generating:
                relation = generating[statement.name]
                alphabets = relation.alphabets
                outputs = relation_layout(relation.spec).input_tapes < len(alphabets)
                out.extend(
                    QiecBinding(
                        name=member_name(statement.name, name),
                        kind=kind,
                        declaration=statement,
                        owner=statement,
                        provenance=provenance,
                    )
                    for name, kind in text_relation_members(
                        len(alphabets),
                        outputs,
                        isinstance(statement, QiecRelationDecl),
                    )
                )
        elif isinstance(statement, QiecStringGraphDecl):
            out.append(
                QiecBinding(
                    name=statement.name,
                    kind="string-graph",
                    declaration=statement,
                    owner=statement,
                    provenance=provenance,
                )
            )
            if statement.name in graphs:
                out.extend(
                    QiecBinding(
                        name=member_name(statement.name, *name.split(".")),
                        kind=kind,
                        declaration=statement,
                        owner=statement,
                        provenance=provenance,
                    )
                    for name, kind in string_graph_members(graphs[statement.name])
                )
        elif isinstance(
            statement,
            QiecComputationDecl
            | QiecInterpretationDecl
            | QiecRelationScoreDecl
            | QiecStringGraphScoreDecl,
        ):
            out.append(
                QiecBinding(
                    name=statement.name,
                    kind="computation",
                    declaration=statement,
                    owner=statement,
                    provenance=provenance,
                )
            )
    return tuple(out)


def _computation_span(node: object) -> tuple[int, int]:
    """The 1-based line range a computation subtree occupies.

    Parameters
    ----------
    node : object
        A computation, clause, or any node carrying `line`, together with
        whatever it nests.

    Returns
    -------
    tuple[int, int]
        The smallest and largest line found. A node whose subtree records
        no position yields ``(0, 0)``, which `QiecBinding.covers` then
        treats as covering nothing rather than everything.
    """
    lines: list[int] = []

    def visit(value: object) -> None:
        """Record a node's line and descend into its fields.

        Parameters
        ----------
        value : object
            A node, a sequence of nodes, or a leaf. Anything without a
            position and without fields contributes nothing.
        """
        if isinstance(value, tuple | list):
            for item in value:
                visit(item)
            return
        line = getattr(value, "line", None)
        if isinstance(line, int) and line > 0:
            lines.append(line)
        dump = getattr(value, "model_dump", None)
        if dump is None:
            return
        # `model_dump` gives the field names; the values are read off the
        # node itself so nested models are visited rather than the plain
        # dictionaries a dump would produce.
        for name in dump():
            if name in ("line", "col", "kind"):
                continue
            visit(getattr(value, name, None))

    visit(node)
    if not lines:
        return (0, 0)
    return (min(lines), max(lines))


def _walk_computation_bindings(
    computation: object,
    owner: Statement,
    out: list[QiecBinding],
) -> None:
    """Collect the binders a computation introduces, with their scopes.

    A binder's scope is the span of the region that may refer to it, not
    the span of the construct that introduces it. A `let` is visible in
    its continuation, a scoped instance and a case branch's names in
    their bodies, so each scope is taken from the sub-node the name
    reaches rather than from the binding form itself.

    Parameters
    ----------
    computation : object
        The computation to walk. Anything that is not a recognised
        computation form is ignored, so this is safe to call on a clause
        body that may be absent.
    owner : Statement
        The declaration the binders belong to, recorded on each binding.
    out : list[QiecBinding]
        Accumulator, appended to in source order.
    """
    if isinstance(computation, QiecPureBinding | QiecBindComputation):
        out.append(
            QiecBinding(
                name=computation.binder.name,
                kind="local",
                declaration=computation.binder,
                owner=owner,
                scope=_computation_span(computation.then),
            )
        )
        if isinstance(computation, QiecBindComputation):
            _walk_computation_bindings(computation.first, owner, out)
        _walk_computation_bindings(computation.then, owner, out)
        return
    if isinstance(computation, QiecInstanceComputation):
        out.append(
            QiecBinding(
                name=computation.name,
                kind="scoped-instance",
                declaration=computation,
                owner=owner,
                scope=_computation_span(computation.body),
            )
        )
        _walk_computation_bindings(computation.body, owner, out)
        return
    if isinstance(computation, QiecSequenceComputation):
        _walk_computation_bindings(computation.first, owner, out)
        _walk_computation_bindings(computation.then, owner, out)
        return
    if isinstance(computation, QiecHandleComputation):
        _walk_computation_bindings(computation.body, owner, out)
        return
    if isinstance(computation, QiecIfComputation):
        _walk_computation_bindings(computation.then, owner, out)
        _walk_computation_bindings(computation.otherwise, owner, out)
        return
    if isinstance(computation, QiecCaseComputation):
        for branch in computation.branches:
            span = _computation_span(branch.body)
            out.extend(
                QiecBinding(
                    name=field.name,
                    kind="branch-binder",
                    declaration=field,
                    owner=owner,
                    scope=span,
                )
                for field in pattern_bound_names(branch.pattern)
                if isinstance(field, QiecLocalBinding)
            )
            _walk_computation_bindings(branch.body, owner, out)
        return
    if isinstance(computation, QiecPatternBinding | QiecPatternBind):
        out.extend(
            QiecBinding(
                name=field.name,
                kind="local",
                declaration=field,
                owner=owner,
                scope=_computation_span(computation.then),
            )
            for field in pattern_bound_names(computation.pattern)
            if isinstance(field, QiecLocalBinding)
        )
        if isinstance(computation, QiecPatternBind):
            _walk_computation_bindings(computation.first, owner, out)
        _walk_computation_bindings(computation.then, owner, out)
        return


def pattern_bound_names(
    pattern: QiecPattern,
) -> tuple[QiecLocalBinding | QiecTypeName, ...]:
    """The names a pattern may bind, as the parser sees them.

    A bare name in a pattern is a variable unless the matched type
    declares a nullary constructor of that name, which only elaboration
    can tell; tools offer every bare name as a possible binder.

    Parameters
    ----------
    pattern : QiecPattern
        The pattern.

    Returns
    -------
    tuple[QiecLocalBinding | QiecTypeName, ...]
        The value names as local bindings (with their annotations) and the
        static names as type names, in source order.
    """
    if isinstance(pattern, QiecNamePattern):
        return (
            QiecLocalBinding(
                name=pattern.name,
                type_expr=pattern.type_expr,
                line=pattern.line,
                col=pattern.col,
            ),
        )
    if isinstance(pattern, QiecConstructorPattern):
        return (
            *pattern.static_binders,
            *(name for item in pattern.arguments for name in pattern_bound_names(item)),
        )
    if isinstance(pattern, QiecBinderPattern):
        return (
            *(
                QiecLocalBinding(name=name, line=pattern.line, col=pattern.col)
                for name in pattern.binders
            ),
            *pattern_bound_names(pattern.body),
        )
    if isinstance(pattern, QiecTuplePattern):
        return tuple(
            name for item in pattern.items for name in pattern_bound_names(item)
        )
    if isinstance(pattern, QiecRecordPattern):
        names: list[QiecLocalBinding | QiecTypeName] = []
        for field in pattern.fields:
            if field.pattern is None:
                names.append(
                    QiecLocalBinding(name=field.label, line=field.line, col=field.col)
                )
            else:
                names.extend(pattern_bound_names(field.pattern))
        return tuple(names)
    if isinstance(pattern, QiecOrPattern):
        return pattern_bound_names(pattern.alternatives[0])
    if isinstance(pattern, QiecAsPattern):
        return (
            *pattern_bound_names(pattern.pattern),
            QiecLocalBinding(name=pattern.name, line=pattern.line, col=pattern.col),
        )
    return ()


def qiec_local_bindings(module: Module) -> tuple[QiecBinding, ...]:
    """Every binder local to a declaration body, in source order.

    These are the names a tool may offer only inside part of a file:
    `let` bindings, a handler clause's parameters, a scoped instance, and
    the names a case branch binds. Each carries the line range it is
    visible over, so a caller filters with
    [`QiecBinding.covers`][quivers.dsl.qiec_tooling.QiecBinding.covers].

    Parameters
    ----------
    module : Module
        The parsed module to traverse.

    Returns
    -------
    tuple[QiecBinding, ...]
        The local bindings. A module with no QIEC computation or handler
        declarations yields nothing.
    """
    out: list[QiecBinding] = []
    for statement in module.statements:
        if isinstance(statement, QiecComputationDecl):
            out.extend(
                QiecBinding(
                    name=parameter.name,
                    kind="parameter",
                    declaration=parameter,
                    owner=statement,
                    scope=_computation_span(statement.body),
                )
                for parameter in statement.parameters
            )
            _walk_computation_bindings(statement.body, statement, out)
        elif isinstance(statement, QiecHandlerDecl):
            out.extend(
                QiecBinding(
                    name=parameter.name,
                    kind="parameter",
                    declaration=parameter,
                    owner=statement,
                    scope=_computation_span(statement.clauses),
                )
                for parameter in statement.parameters
            )
            for clause in statement.clauses:
                if isinstance(clause, QiecHandlerReturnClause):
                    span = _computation_span(clause.body)
                    out.append(
                        QiecBinding(
                            name=clause.binder.name,
                            kind="parameter",
                            declaration=clause.binder,
                            owner=statement,
                            scope=span,
                        )
                    )
                    _walk_computation_bindings(clause.body, statement, out)
                    continue
                if not isinstance(clause, QiecHandlerOperationClause):
                    continue
                if clause.body is None:
                    continue
                span = _computation_span(clause.body)
                out.extend(
                    QiecBinding(
                        name=parameter.name,
                        kind="parameter",
                        declaration=parameter,
                        owner=statement,
                        scope=span,
                    )
                    for parameter in clause.parameters
                )
                _walk_computation_bindings(clause.body, statement, out)
    return tuple(out)


def qiec_binding_map(
    module: Module, *, generated: tuple[GeneratedDeclaration, ...] = ()
) -> dict[str, QiecBinding]:
    """Return unambiguous source identities for QIEC bindings.

    Every signature member is available through ``Owner.member``. A bare
    member spelling remains available when exactly one declaration owns that
    spelling and it does not collide with a top-level declaration. This keeps
    the convenient ``:type get`` form for a single effect while preventing a
    later ``Writer.get`` from silently replacing ``Reader.get``.

    Parameters
    ----------
    module : Module
        The parsed module to read.
    generated : tuple of GeneratedDeclaration
        The checked generated declarations visible in this source.

    Returns
    -------
    dict[str, QiecBinding]
        Spelling to binding. A member owned by two declarations appears
        only under its qualified spellings, so a lookup never silently
        resolves to one of two equally good answers.
    """

    bindings = qiec_bindings(module, generated=generated)
    out = {
        binding.name: binding
        for binding in bindings
        if binding.declaration is binding.owner
    }
    members_by_name: dict[str, list[QiecBinding]] = {}
    for binding in bindings:
        if binding.declaration is binding.owner:
            continue
        out[binding.qualified_name] = binding
        members_by_name.setdefault(binding.name, []).append(binding)
    for name, members in members_by_name.items():
        if name not in out and len(members) == 1:
            out[name] = members[0]
    return out


def qiec_binding_candidates(
    module: Module, name: str, *, generated: tuple[GeneratedDeclaration, ...] = ()
) -> tuple[QiecBinding, ...]:
    """Return every binding matching an authored or qualified spelling.

    Parameters
    ----------
    module : Module
        The parsed module to search.
    name : str
        A bare member name or a qualified ``Owner.member`` spelling.
    generated : tuple of GeneratedDeclaration
        The checked generated declarations visible in this source.

    Returns
    -------
    tuple[QiecBinding, ...]
        Matching bindings. A qualified spelling yields at most one. A
        bare spelling yields every owner that declares it, which is what
        lets a caller report an ambiguity rather than resolve it
        arbitrarily.
    """

    if "." in name:
        exact = qiec_binding_map(module, generated=generated).get(name)
        return (exact,) if exact is not None else ()
    return tuple(
        binding
        for binding in qiec_bindings(module, generated=generated)
        if binding.name == name
    )


def qiec_env_kinds(
    module: Module, *, generated: tuple[GeneratedDeclaration, ...] = ()
) -> dict[str, str]:
    """Return semantic-token classifications for QIEC names.

    Parameters
    ----------
    module : Module
        The parsed module to classify.
    generated : tuple of GeneratedDeclaration
        The checked generated declarations visible in this source.

    Returns
    -------
    dict[str, str]
        Spelling to token class, for the language server's semantic
        token legend. Only unambiguous spellings appear, since the map it
        is built from omits the rest.
    """

    return {
        name: binding.semantic_kind
        for name, binding in qiec_binding_map(module, generated=generated).items()
    }


def qiec_surface_values(
    module: Module, *, generated: tuple[GeneratedDeclaration, ...] = ()
) -> dict[str, object]:
    """Expose QIEC declarations in the shared inspection environment.

    Parameters
    ----------
    module : Module
        The parsed module to expose.
    generated : tuple of GeneratedDeclaration
        The checked generated declarations visible in this source.

    Returns
    -------
    dict[str, object]
        Spelling to the authored or generated declaration's source AST node.
    """

    return {
        name: binding.declaration
        for name, binding in qiec_binding_map(module, generated=generated).items()
    }


def _render_binder(binder: TypeBinder | IndexBinder | EffectBinder) -> str:
    """Render one static binder in the surface spelling.

    Parameters
    ----------
    binder : TypeBinder | IndexBinder | EffectBinder
        The binder.

    Returns
    -------
    str
        ``name : Type`` for a type binder (an arrow kind rendered as
        ``Type -> Type``), ``name : Sort`` for an index binder, and
        ``name : Effect`` for an effect binder.
    """
    if isinstance(binder, TypeBinder):
        kind = binder.kind
        rendered = "Type"
        while isinstance(kind, ArrowKind):
            rendered = f"Type -> {rendered}"
            kind = kind.codomain
        return f"{binder.name} : {rendered}"
    if isinstance(binder, IndexBinder):
        return f"{binder.name} : {render_static(binder.sort)}"
    return f"{binder.name} : Effect"


def _render_telescope(
    binders: tuple[TypeBinder | IndexBinder | EffectBinder, ...],
) -> str:
    """Render a static telescope as a bracketed binder list.

    Parameters
    ----------
    binders : tuple[TypeBinder | IndexBinder | EffectBinder, ...]
        The binders, in order.

    Returns
    -------
    str
        ``[a : Type, n : Nat]``, or the empty string for no binders.
    """
    if not binders:
        return ""
    return "[" + ", ".join(_render_binder(binder) for binder in binders) + "]"


def render_operation(operation: OperationDef) -> str:
    """Render one operation of an effect interface as its declaration line.

    Parameters
    ----------
    operation : OperationDef
        The operation.

    Returns
    -------
    str
        ``name[binders] : Arg, Arg -> Result``, the arguments separated by
        commas as the surface writes them, or ``name : Result`` for an
        operation with no arguments. An argument that is a function type is
        parenthesized, as is the result of an operation with no arguments
        when it is one, since the first arrow ends the arguments.
    """
    head = f"{operation.name}{_render_telescope(operation.telescope)}"
    result = render_static(operation.result_type)
    if not operation.arguments:
        return f"{head} : {_arity_entry(operation.result_type)}"
    arguments = ", ".join(
        _arity_entry(argument.type) for argument in operation.arguments
    )
    return f"{head} : {arguments} -> {result}"


def _arity_entry(type_: TypeExpr) -> str:
    """Render one entry of an operation's arity.

    Parameters
    ----------
    type_ : TypeExpr
        The entry's type.

    Returns
    -------
    str
        The type, parenthesized when it is a function type.
    """
    rendered = render_static(type_)
    return f"({rendered})" if isinstance(type_, FunctionType) else rendered


def render_effect(effect: EffectDef) -> str:
    """Render an effect interface as its declaration.

    Parameters
    ----------
    effect : EffectDef
        The interface.

    Returns
    -------
    str
        The ``effect`` header line followed by one indented line per
        operation.
    """
    lines = [f"effect {effect.ref.name}{_render_telescope(effect.telescope)}"]
    lines.extend(
        f"    {render_operation(operation)}" for operation in effect.operations
    )
    return "\n".join(lines)


#: The prelude's effect interfaces by name, which any module may
#: instantiate and handle without declaring them.
PRELUDE_EFFECTS: dict[str, EffectDef] = {
    effect.ref.name: effect for effect in BUILTIN_EFFECTS
}


def prelude_effect(name: str) -> EffectDef | None:
    """The prelude interface of a name, if the prelude declares one.

    Parameters
    ----------
    name : str
        The interface's name.

    Returns
    -------
    EffectDef | None
        The interface, or ``None`` for a name the prelude does not
        declare.
    """
    return PRELUDE_EFFECTS.get(name)


def instance_effect_name(module: Module, instance: str) -> str | None:
    """The interface a module-level instance declaration instantiates.

    Parameters
    ----------
    module : Module
        The parsed module.
    instance : str
        The instance's name.

    Returns
    -------
    str | None
        The interface's name, or ``None`` when the module declares no
        such instance.
    """
    for statement in module.statements:
        if isinstance(statement, QiecEffectInstanceDecl) and statement.name == instance:
            return statement.effect.name
    return None


def effect_operation_names(module: Module, effect: str) -> tuple[str, ...]:
    """The operations of an interface, declared in the module or by the prelude.

    Parameters
    ----------
    module : Module
        The parsed module.
    effect : str
        The interface's name.

    Returns
    -------
    tuple[str, ...]
        The operation names in declaration order; empty for an unknown
        interface. A module's own declaration shadows the prelude's.
    """
    for statement in module.statements:
        if isinstance(statement, QiecEffectDecl) and statement.name == effect:
            return tuple(operation.name for operation in statement.operations)
    prelude = PRELUDE_EFFECTS.get(effect)
    if prelude is None:
        return ()
    return tuple(operation.name for operation in prelude.operations)


class CallSite(dx.Model):
    """One call of a named computation in a body.

    Parameters
    ----------
    callee
        The computation called.
    owner
        The name of the declaration the call sits in.
    line
        The call's 1-based line.
    col
        The call's 0-based column, at the callee's name.
    static_arguments
        The call's static arguments in source form, in order.
    argument_count
        The number of value arguments passed.
    """

    callee: str
    owner: str
    line: int
    col: int
    static_arguments: tuple[str, ...] = ()
    argument_count: int = 0


def _collect_calls(
    node: object,
    owner: str,
    out: list[CallSite],
    computations: frozenset[str],
    constructors: frozenset[str],
    macros: frozenset[str] = frozenset(),
) -> None:
    """Collect the calls a computation or a program step tree makes.

    Parameters
    ----------
    node : object
        A computation, a program step, or a tuple of either.
    owner : str
        The declaration the calls belong to.
    out : list[CallSite]
        Accumulator, appended to in source order.
    computations : frozenset[str]
        Module computation names that direct operands may call.
    constructors : frozenset[str]
        Module constructor names, which a direct operand's head is read as
        before a computation (`quivers.qiec.names.value_reading`).
    macros : frozenset[str]
        Lexically bound pure macros that shadow operand calls.
    """
    if isinstance(node, tuple):
        for item in node:
            _collect_calls(item, owner, out, computations, constructors, macros)
        return
    if isinstance(node, QiecWeightedTotal):
        out.extend(
            CallSite(
                callee=name,
                owner=owner,
                line=node.line,
                col=column,
                static_arguments=(),
                argument_count=2,
            )
            for name, column in (
                (node.addition, node.addition_col),
                (node.action, node.action_col),
            )
        )
        return
    if isinstance(node, QiecCallComputation):
        if node.callee not in computations and (lifted := _contextual_rule_call(node)):
            operation, _, _ = lifted
            _collect_calls(operation, owner, out, computations, constructors, macros)
            return
        out.append(
            CallSite(
                callee=node.callee,
                owner=owner,
                line=node.line,
                col=node.col,
                static_arguments=tuple(
                    static_argument_to_source(argument)
                    for argument in node.static_arguments
                ),
                argument_count=len(node.arguments),
            )
        )
        for value in node.arguments:
            operand = _call_operand(
                value, computations, constructors.__contains__, FAMILIES, macros
            )
            if operand is not None:
                _collect_calls(
                    QiecCallComputation(
                        callee=operand.func,
                        arguments=operand.args,
                        line=operand.line,
                        col=operand.col,
                    ),
                    owner,
                    out,
                    computations,
                    constructors,
                    macros,
                )
        return
    if isinstance(node, CallStep):
        _collect_calls(node.call, owner, out, computations, constructors, macros)
        return
    if isinstance(node, MarginalizeStep):
        _collect_calls(node.scope, owner, out, computations, constructors, macros)
        return
    if isinstance(node, QiecPureBinding | QiecBindComputation):
        if isinstance(node, QiecBindComputation):
            _collect_calls(node.first, owner, out, computations, constructors, macros)
        elif isinstance(node.value, LetExprLambda):
            macros = macros | {node.binder.name}
        _collect_calls(node.then, owner, out, computations, constructors, macros)
        return
    if isinstance(node, QiecSequenceComputation):
        _collect_calls(node.first, owner, out, computations, constructors, macros)
        _collect_calls(node.then, owner, out, computations, constructors, macros)
        return
    if isinstance(node, QiecInstanceComputation | QiecHandleComputation):
        _collect_calls(node.body, owner, out, computations, constructors, macros)
        return
    if isinstance(node, QiecIfComputation):
        _collect_calls(node.then, owner, out, computations, constructors, macros)
        _collect_calls(node.otherwise, owner, out, computations, constructors, macros)
        return
    if isinstance(node, QiecPatternBinding):
        _collect_calls(node.then, owner, out, computations, constructors, macros)
        return
    if isinstance(node, QiecPatternBind):
        _collect_calls(node.first, owner, out, computations, constructors, macros)
        _collect_calls(node.then, owner, out, computations, constructors, macros)
        return
    if isinstance(node, QiecCaseComputation):
        for branch in node.branches:
            _collect_calls(branch.body, owner, out, computations, constructors, macros)


def call_sites(module: Module) -> tuple[CallSite, ...]:
    """Every call of a named computation in a module.

    Parameters
    ----------
    module : Module
        The parsed module.

    Returns
    -------
    tuple[CallSite, ...]
        The calls in computation bodies, handler clause bodies, and
        program bodies, in source order. A recursive call is a call whose
        callee is its owner.
    """
    out: list[CallSite] = []
    computations = frozenset(
        statement.name
        for statement in module.statements
        if isinstance(
            statement, QiecComputationDecl | QiecInterpretationDecl | ProgramDecl
        )
    )
    constructors = frozenset(
        constructor.name
        for statement in module.statements
        if isinstance(statement, QiecFamilyDecl)
        for constructor in statement.constructors
    )
    for statement in module.statements:
        if isinstance(statement, QiecComputationDecl):
            _collect_calls(
                statement.body, statement.name, out, computations, constructors
            )
        elif isinstance(statement, QiecHandlerDecl):
            for clause in statement.clauses:
                _collect_calls(
                    getattr(clause, "body", None),
                    statement.name,
                    out,
                    computations,
                    constructors,
                )
        elif isinstance(statement, ProgramDecl):
            _collect_calls(
                statement.draws, statement.name, out, computations, constructors
            )
    return tuple(out)


def call_site_at(module: Module, line: int, col: int) -> CallSite | None:
    """The call whose callee name covers a source position.

    Parameters
    ----------
    module : Module
        The parsed module.
    line : int
        The 0-based line.
    col : int
        The 0-based column.

    Returns
    -------
    CallSite | None
        The call, or ``None`` when no callee name covers the position.
    """
    for site in call_sites(module):
        if site.line - 1 == line and site.col <= col <= site.col + len(site.callee):
            return site
    return None


def instantiated_call_signature(module: Module, site: CallSite) -> str | None:
    """Render the signature a call instantiates its callee at.

    Parameters
    ----------
    module : Module
        The parsed module.
    site : CallSite
        The call.

    Returns
    -------
    str | None
        The callee's declaration line with each static binder replaced
        by the call's argument for it, and the ``define`` keyword and
        the trailing ``=`` removed: ``identity[Int](value : Int) : Int !{}``
        for ``identity[Int](7)``. ``None`` when the callee is not a
        computation of the module (a program called by name renders
        through its own signature).
    """
    declaration = next(
        (
            statement
            for statement in module.statements
            if isinstance(statement, QiecComputationDecl)
            and statement.name == site.callee
        ),
        None,
    )
    if declaration is None:
        return None
    rendered = module_to_source(Module(statements=(declaration,)))
    header = rendered.splitlines()[0].strip()
    header = header.removeprefix("define ").removesuffix(" =").rstrip()
    binders = tuple(binder.name for binder in declaration.binders)
    for binder, argument in zip(binders, site.static_arguments):
        header = re.sub(rf"\b{re.escape(binder)}\b", argument, header)
    if declaration.binders:
        # The telescope is instantiated, so the binder list gives way to
        # the arguments the call supplies.
        telescope = "[" + ", ".join(site.static_arguments) + "]"
        header = re.sub(
            r"^(\w+)\[[^\]]*\]", lambda m: f"{m.group(1)}{telescope}", header
        )
    return header


def qualified_operation_signature(module: Module, spelling: str) -> str | None:
    """Render an operation addressed through its interface or an instance.

    Parameters
    ----------
    module : Module
        The parsed module.
    spelling : str
        ``Effect.op`` or ``instance.op``, where the interface is the
        module's own or the prelude's.

    Returns
    -------
    str | None
        The operation's declaration line under the given spelling, with
        an instance's static arguments substituted for the interface's
        binders (``cell.get : Int`` for ``instance cell :
        State[Int]``), or ``None`` when nothing of that spelling exists.
    """
    owner, _, member = spelling.partition(".")
    effect_name = owner
    arguments: tuple[str, ...] = ()
    instance = next(
        (
            statement
            for statement in module.statements
            if isinstance(statement, QiecEffectInstanceDecl) and statement.name == owner
        ),
        None,
    )
    if instance is not None:
        effect_name = instance.effect.name
        arguments = tuple(
            static_argument_to_source(argument)
            for argument in instance.effect.arguments
        )
    declared = next(
        (
            statement
            for statement in module.statements
            if isinstance(statement, QiecEffectDecl) and statement.name == effect_name
        ),
        None,
    )
    if declared is not None:
        operation = next(
            (item for item in declared.operations if item.name == member), None
        )
        if operation is None:
            return None
        rendered = module_to_source(Module(statements=(declared,)))
        line = next(
            (
                text.strip()
                for text in rendered.splitlines()[1:]
                if re.match(rf"\s*{re.escape(member)}\b", text)
            ),
            None,
        )
        if line is None:
            return None
        binders = tuple(binder.name for binder in declared.binders)
    else:
        prelude = PRELUDE_EFFECTS.get(effect_name)
        if prelude is None:
            return None
        operation = next(
            (item for item in prelude.operations if item.name == member), None
        )
        if operation is None:
            return None
        line = render_operation(operation)
        binders = tuple(binder.name for binder in prelude.telescope)
    for binder, argument in zip(binders, arguments):
        line = re.sub(rf"\b{re.escape(binder)}\b", argument, line)
    return f"{spelling}{line[len(member) :]}"


def root_module_name(module: Module, file_path: str | Path | None) -> str:
    """The module name the root of a program's identities derive from.

    Parameters
    ----------
    module : Module
        The flat program.
    file_path : str or pathlib.Path or None
        The root's file, as `qiec_module_name` takes it.

    Returns
    -------
    str
        The root's module path when the program imports modules, and
        otherwise the name `qiec_module_name` gives its file.
    """
    if module.imported is not None:
        return module.imported.sources[0]
    return qiec_module_name(file_path)


def qiec_module_name(file_path: str | Path | None) -> str:
    """Derive a deterministic source module name for editor/CLI entry points.

    The name enters every stable identity the lowerer derives, so it has
    to depend on the path alone and not on how the path was spelled.

    Parameters
    ----------
    file_path : str or pathlib.Path or None
        The source path, possibly a ``file://`` URI, or None for input
        that has no file, such as a REPL line.

    Returns
    -------
    str
        The path's stem, ``"repl"`` when there is no path, and
        ``"module"`` when the path has an empty stem.
    """

    if file_path is None:
        return "repl"
    raw = str(file_path)
    if raw.startswith("file://"):
        raw = raw.removeprefix("file://")
    stem = Path(raw).stem
    return stem or "module"


__all__ = []
