"""AST -> ``.qvr`` source emit.

Walks a [`quivers.dsl.ast_nodes.Module`][quivers.dsl.ast_nodes.Module]
and produces canonical ``.qvr`` source text.

The emit is a one-way printer, not a panproto `ParseEmitLens`:
quivers' AST is already the resolved form. The printer's contract is
*semantic*: the emitted source, re-parsed by `quivers.dsl.loads`,
produces a `Module` that compiles to the same program as the
original AST. The printer is additionally a *canonical fixed point*:
``emit(parse(emit(ast))) == emit(ast)`` byte for byte.

Canonical formatting conventions:

* 4-space indentation per nesting level.
* One blank line between top-level statements; a single trailing
  newline at end of file.
* Option blocks, constructor brace options, lists, and tuples are
  always emitted inline.
* Doc comments are emitted as ``#! text`` lines directly above the
  declaration they document.
* Numeric option values and draw-arg scalars render integral floats
  as ``X.0``; constructor keyword arguments render ``int`` values
  without a decimal point and ``float`` values in ``repr`` form.
* Convenience fields that mirror option-block entries (``axes``,
  ``via``, ``over``, ``reduction`` on program steps; ``level`` on
  ``composition`` rides its own option block) are not re-emitted
  from the mirror: the option block is the single surface source.
"""

from __future__ import annotations

from itertools import groupby
import json
import math
import re
from collections.abc import Mapping

from quivers.dsl._grammar_introspection import DECLARATION_KEYWORDS
from quivers.dsl.ast_nodes.axes import (
    LetAxisBinder,
    LetExprReduction,
    LetExprTabulation,
    QiecFinType,
    QiecTensorType,
)
from quivers.dsl.ast_nodes.holes import LetExprHole, QiecTypeHole
from quivers.dsl.ast_nodes.program_steps import ApplyBinding
from quivers.dsl.ast_nodes.meta import (
    DerivingDecl,
    MetaDecl,
    SpliceDecl,
    StaticAssertDecl,
)
from quivers.dsl.ast_nodes.judgments import JudgmentDecl
from quivers.dsl.ast_nodes.semirings import DeductionSemiring, SemiringDecl
from quivers.dsl.ast_nodes.theories import (
    ModelDecl,
    TheoryBinderDecl,
    TheoryDecl,
    TheoryExpr,
    TheoryHiding,
    TheoryInputDecl,
    TheoryInstantiation,
    TheoryRef,
    TheoryRenaming,
    TheorySortDecl,
    TheorySum,
    ViewDecl,
)
from quivers.dsl.ast_nodes.modules import ImportDecl, OpenDecl
from quivers.dsl.ast_nodes.linking import HoleDecl, LinkDecl, ShareDecl
from quivers.dsl.ast_nodes.module_language import (
    MODULE_LANGUAGE_STATEMENT_TYPES,
    AlphabetSpec,
    RelationSpec,
    DeductionSpec,
    ImplicitDecl,
    ModuleApplication,
    ModuleDecl,
    ModuleExpr,
    ModulePath,
    ModuleSeal,
    ModuleSpec,
    DistributionSpec,
    ProgramSpec,
    QiecComputationSpec,
    QiecFamilySpec,
    AlphabetSharing,
    LawDecl,
    SharingConstraint,
    SignatureConstraint,
    SignatureDecl,
    SignatureExpr,
    SignatureInclude,
)
from quivers.dsl.ast_nodes.qiec import (
    QiecModuleAlphabetSharing,
    QiecModuleConstraint,
    QiecModuleSharing,
)
from quivers.dsl.ast_nodes.qiec import DerivingClass
from quivers.dsl.ast_nodes.deduction_modules import (
    DeductionSignatureDecl,
    LexiconDecl,
)
from quivers.dsl.ast_nodes.deduction_parts import (
    DeductionExtension,
    RuleAssertion,
    RuleInstantiation,
    SchemaCondition,
    SchemaConstraint,
    SchemaMembership,
)
from quivers.dsl.ast_nodes.deduction_parts import (
    DataSlot,
    ItemSlot,
    NatSlot,
    DeductionFormers,
    SortedAtom,
)
from quivers.dsl.ast_nodes.declarations import (
    RETURNED_VALUE,
    BundleDecl,
    CategoryDecl,
    CompositionDecl,
    CompositionRuleEntry,
    ContractionDecl,
    DecoderDecl,
    DeductionDecl,
    DefineDecl,
    EncoderDecl,
    ExportDecl,
    LexiconCategory,
    LexiconCategoryFixed,
    LexiconCategoryPolymorphic,
    LexiconCategoryRestricted,
    LexiconCategoryWildcard,
    LexiconEntry,
    LossDecl,
    MorphismDecl,
    MorphismParam,
    ObjectDecl,
    ObjectParam,
    OptionCall,
    OptionEntry,
    OptionFlag,
    OptionList,
    OptionName,
    OptionNumber,
    OptionString,
    OptionTuple,
    OptionValue,
    ProgramDecl,
    ProgramParam,
    RuleDecl,
    ScalarParam,
    SchemaDecl,
    SequentRule,
    SyntaxDecl,
    Statement,
    TypeEnumSet,
    TypeFreeMonoid,
    TypeFreeResiduated,
    TypeFromExpr,
    ObjectOfType,
    TypeOfValues,
    TypeInitializer,
)
from quivers.dsl.ast_nodes.expressions import (
    Expr,
    ExprCap,
    ExprChangeBase,
    ExprChartFold,
    ExprCompose,
    ExprCup,
    ExprCurry,
    ExprDagger,
    ExprFan,
    ExprFreeze,
    ExprFromData,
    ExprIdent,
    ExprIdentity,
    ExprMarginalize,
    ExprMorphismCall,
    ExprParser,
    ExprRepeat,
    ExprScan,
    ExprStack,
    ExprTensorProduct,
    ExprTrace,
    ExprTransCompose,
)
from quivers.dsl.ast_nodes.rows import (
    LetExprCaseValue,
    LetExprInjection,
    LetExprProjection,
    LetExprRecord,
    QiecRecordDecl,
    QiecRecordType,
    QiecRowField,
    QiecRowKind,
    QiecRowPredicate,
    QiecVariantType,
)
from quivers.dsl.ast_nodes.let_expressions import (
    LetExprBinOp,
    LetExprBool,
    LetExprTuple,
    LetExprUnit,
    LetExprCall,
    LetExprFactor,
    LetExprIndex,
    LetExprLambda,
    LetExprList,
    LetExprLiteral,
    LetExprImaginary,
    LetExprMethodCall,
    LetExprNode,
    LetExprString,
    LetExprUnaryOp,
    LetExprVar,
)
from quivers.dsl.ast_nodes.module import Module
from quivers.dsl.ast_nodes.notation import (
    NotationAntiquote,
    NotationAtom,
    NotationDecl,
    NotationGroup,
    NotationItem,
    OpenNotationDecl,
    QiecQuotation,
    QiecQuotationPattern,
)
from quivers.structural.patterns import PatternSyntax
from quivers.dsl.ast_nodes.experiments import (
    ExperimentDataDependency,
    ExperimentDataExperiment,
    ExperimentDataFile,
    ExperimentDataSource,
    ExperimentDecl,
)
from quivers.dsl.ast_nodes.testing import TestDecl, TestExpect, TestLet
from quivers.dsl.ast_nodes.lexical import AtomFeatures, CategoryBinder
from quivers.dsl.ast_nodes.objects import (
    ContinuousConstructor,
    DiscreteConstructor,
    ObjectCoproduct,
    ObjectEffectApply,
    ObjectExpr,
    ObjectProduct,
    ObjectSlash,
    ObjectSequence,
    ObjectSpine,
    ObjectFeatures,
    ObjectInstantiation,
    ObjectNegated,
    ObjectOffset,
    ObjectScope,
    ObjectText,
    TypeName,
)
from quivers.dsl.ast_nodes.program_steps import (
    BindStep,
    DrawArg,
    DrawArgDist,
    DrawArgIndex,
    DrawArgList,
    DrawArgName,
    DrawArgNamed,
    DrawArgScalar,
    DrawArgValue,
    DrawStep,
    GroupedBodyObserveStep,
    GroupedLatentInitStep,
    GroupedMarginalizeStep,
    CallStep,
    LetStep,
    ReportStep,
    MarginalizeStep,
    ObserveStep,
    PlateDrawStep,
    ProgramStep,
    ReturnStep,
    SampleStep,
    ScoreStep,
    VectorisedObserveStep,
)
from quivers.dsl.ast_nodes.qiec import (
    OptionType,
    QiecBindComputation,
    QiecBinder,
    QiecBijectorDecl,
    QiecCaseBranch,
    QiecCaseComputation,
    QiecIfComputation,
    QiecComputation,
    QiecComputationDecl,
    QiecDistributionDecl,
    QiecInterpretationDecl,
    QiecRelationComposeDecl,
    QiecRelationTransformDecl,
    QiecRelationArc,
    QiecRelationBinder,
    QiecRelationDecl,
    QiecRelationGuard,
    QiecRelationGuardAll,
    QiecRelationGuardAny,
    QiecRelationGuardCompare,
    QiecRelationGuardMember,
    QiecRelationGuardNot,
    QiecRelationItem,
    QiecRelationMark,
    QiecRelationSchema,
    QiecRelationStateRef,
    QiecRelationStates,
    QiecRelationTable,
    QiecRelationTerm,
    QiecRelationWeight,
    QiecRelationScoreDecl,
    QiecStringGraphDecl,
    QiecStringGraphScoreDecl,
    QiecAnnotatedValue,
    QiecAsPattern,
    QiecBinderPattern,
    QiecConstructorPattern,
    QiecConstructorValue,
    QiecLiteralPattern,
    QiecNamePattern,
    QiecOrPattern,
    QiecPattern,
    QiecPatternBind,
    QiecPatternBinding,
    QiecPatternSynonymDecl,
    QiecRecordPattern,
    QiecTuplePattern,
    QiecWildcardPattern,
    QiecContextSort,
    QiecEffectBinder,
    QiecEffectDecl,
    QiecEffectInstanceDecl,
    QiecBernoulliCompletionDecl,
    QiecEffectLawDecl,
    QiecCheckpointDerivativeDecl,
    QiecImplicitDerivativeDecl,
    QiecRationalDerivativeDecl,
    QiecSiteEstimatorsDecl,
    QiecScopedOperationDecl,
    QiecHandlerInterchangeDecl,
    QiecEffectRef,
    QiecEffectRequest,
    QiecEffectRow,
    QiecFamilyConstructor,
    QiecFamilyDecl,
    QiecFunctionType,
    QiecHandleComputation,
    QiecHandlerClause,
    QiecCallComputation,
    QiecHandlerOperationClause,
    QiecHandlerReturnClause,
    QiecInstanceComputation,
    QiecPureBinding,
    QiecResumeComputation,
    QiecWeightedTotal,
    QiecHandlerApplication,
    QiecHandlerDecl,
    QiecIndexApplication,
    QiecIndexBinder,
    QiecIndexConstructor,
    QiecIndexDecl,
    QiecIndexExpr,
    QiecIndexLiteral,
    QiecIndexMapDecl,
    QiecIndexName,
    QiecIndexSort,
    QiecNatSort,
    QiecPerformComputation,
    QiecProductType,
    QiecSumType,
    QiecReturnComputation,
    QiecSequenceComputation,
    QiecShapeIndex,
    QiecShapeSort,
    QiecTypeApplication,
    QiecTypeBinder,
    QiecStaticArgument,
    QiecTypeExpr,
    QiecFiniteKind,
    QiecTypeKind,
    QiecTypeName,
    QiecUserIndexSort,
    QiecValue,
)
from quivers.dsl.ast_nodes.structural import (
    ArgumentDecl,
    ConstructorDecl,
    EdgeKindDecl,
    EncoderInitRule,
    EncoderMessageRule,
    EncoderRule,
    EncoderUpdateRule,
    EncoderVarInit,
    SortDecl,
    VertexKindDecl,
)


class EmitError(Exception):
    """Raised when an AST value has no valid ``.qvr`` surface form."""


_INDENT = "    "


def module_to_source(module: Module) -> str:
    """Serialize a `Module` AST to canonical ``.qvr`` source.

    Parameters
    ----------
    module : Module
        The module to print.

    Returns
    -------
    str
        The canonical source, ending in a single newline.

    Raises
    ------
    EmitError
        If a node in ``module`` has no valid ``.qvr`` surface form.
    """
    declared = [test for test in module.tests if not test.subject]
    entries = [
        (getattr(stmt, "line", 0), 0, index, _emit_statement(stmt, 0))
        for index, stmt in enumerate(module.statements)
    ]
    entries.extend(
        (test.line, 1, index, _emit_test(test)) for index, test in enumerate(declared)
    )
    entries.extend(
        (experiment.line, 1, index, _emit_experiment(experiment))
        for index, experiment in enumerate(module.experiments)
    )
    entries.sort(key=lambda entry: (entry[0] or _LAST, entry[1], entry[2]))
    return "\n\n".join(entry[3] for entry in entries) + "\n"


_LAST = 1 << 62
"""The sort position of a node with no source line: after every located one."""


def _emit_experiment_string(value: str) -> str:
    """A string literal denoting ``value``, escaping quotes and backslashes."""
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _emit_data_source(source: ExperimentDataSource) -> str:
    """The source a data clause reads, as it is written after ``<-``.

    Parameters
    ----------
    source : ExperimentDataSource
        The clause's source.

    Returns
    -------
    str
        ``dependency "NAME"``, ``experiment NAME`` with its ``select``
        option when it has one, or the file's path followed by its pin.

    Raises
    ------
    EmitError
        If the source is none of a file, a dependency, and an experiment.
    """
    if isinstance(source, ExperimentDataExperiment):
        select = "" if source.select is None else f" [select={source.select}]"
        return f"experiment {source.experiment}{select}"
    if isinstance(source, ExperimentDataDependency):
        return f"dependency {_emit_experiment_string(source.name)}"
    if isinstance(source, ExperimentDataFile):
        pin = "" if source.pin is None else " " + source.pin.render()
        return _emit_experiment_string(source.path) + pin
    raise EmitError(f"emit: no surface for the data source {source!r}")


def _emit_experiment_value(text: str) -> str:
    """The literal an experiment writes for a value kept as JSON text."""
    value = json.loads(text)

    def literal(item: object) -> str:
        if isinstance(item, bool):
            return "true" if item else "false"
        if isinstance(item, int | float):
            return json.dumps(item)
        if isinstance(item, str):
            return _emit_experiment_string(item)
        if isinstance(item, list):
            return "[" + ", ".join(literal(element) for element in item) + "]"
        raise EmitError(f"emit: an experiment value is a literal, not {item!r}")

    return literal(value)


def _emit_experiment(experiment: ExperimentDecl) -> str:
    """Emit an ``experiment`` declaration, its clauses in canonical order.

    Parameters
    ----------
    experiment : ExperimentDecl
        The declaration.

    Returns
    -------
    str
        Its source, doc comment first.
    """
    pad = _pad(1)
    lines = [*_doc_lines(experiment.docs, 0), f"experiment {experiment.name}"]
    lines.append(f"{pad}program {experiment.program}")
    for data in experiment.data:
        lines.append(f"{pad}data {data.name} <- {_emit_data_source(data.source)}")
    for fixed in experiment.fixed:
        lines.append(f"{pad}fix {fixed.name} = {_emit_experiment_value(fixed.value)}")
    options = ", ".join(
        f"{item.name} = {_emit_experiment_value(item.value)}"
        for item in experiment.infer.options
    )
    lines.append(
        f"{pad}infer {experiment.infer.method}" + (f"({options})" if options else "")
    )
    lines.append(f"{pad}seed {experiment.seed}")
    for sweep in experiment.sweeps:
        values = ", ".join(_emit_experiment_value(value) for value in sweep.values)
        lines.append(f"{pad}sweep {sweep.name} in [{values}]")
    for binding in experiment.bindings:
        binder = binding.binder.name
        if binding.binder.type_expr is not None:
            binder += f" : {_emit_qiec_type(binding.binder.type_expr)}"
        if isinstance(binding.rhs, QiecReturnComputation):
            lines.append(f"{pad}let {binder} = {_emit_qiec_value(binding.rhs.value)}")
        else:
            lines.append(
                f"{pad}let {binder} <- {_emit_qiec_inline_computation(binding.rhs)}"
            )
    if experiment.reference is not None:
        pin = (
            ""
            if experiment.reference.pin is None
            else " " + experiment.reference.pin.render()
        )
        lines.append(
            f"{pad}reference {_emit_experiment_string(experiment.reference.path)}{pin}"
        )
    if experiment.tolerances:
        lines.append(
            f"{pad}tolerance "
            + ", ".join(
                f"{item.name} = {_emit_experiment_value(item.value)}"
                for item in experiment.tolerances
            )
        )
    for link in experiment.links:
        lines.append(f"{pad}link {link.hole} = {link.module}")
    for handler in experiment.handlers:
        lines.append(
            f"{pad}handle {handler.instance} with "
            f"{_emit_qiec_handler_application(handler.handler)}"
        )
    return "\n".join(lines)


def _emit_test(test: TestDecl, indent: int = 0) -> str:
    """Emit a ``test``, ``property``, or ``example`` declaration.

    A doc-comment example is not emitted here: it is part of the doc
    comment of the declaration it documents, which keeps its lines.

    Parameters
    ----------
    test : TestDecl
        The declaration.
    indent : int
        The depth of the body that declares it, 0 for a file.

    Returns
    -------
    str
        Its source, doc comment first.
    """
    header = f"{test.kind} {_emit_string(test.name)}{_emit_options(test.options)}"
    if test.binders:
        binders = ", ".join(
            f"{binder.name} : {_emit_qiec_type(binder.type)}"
            + (
                " in ["
                + ", ".join(_emit_let_expr(item) for item in binder.domain)
                + "]"
                if binder.domain
                else ""
            )
            for binder in test.binders
        )
        header += f" forall ({binders})"
    lines = [*_doc_lines(test.docs, indent), f"{_pad(indent)}{header} ="]
    step_pad = _pad(indent + 1)
    for step in test.steps:
        if isinstance(step, TestLet):
            lines.append(f"{step_pad}let {step.name} = {_emit_let_expr(step.value)}")
        elif isinstance(step, TestExpect):
            suffix = ""
            if step.exact:
                suffix = " exactly"
            elif step.tolerance is not None:
                suffix = f" within {_emit_let_expr(step.tolerance)}"
            lines.append(f"{step_pad}expect {_emit_let_expr(step.subject)}{suffix}")
        else:
            raise EmitError(f"emit: unknown test step {type(step).__name__}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------


def _pad(indent: int) -> str:
    return _INDENT * indent


def _doc_lines(docs: tuple[str, ...], indent: int) -> list[str]:
    return [f"{_pad(indent)}#! {doc.rstrip()}" for doc in docs]


def _emit_number(value: int | float) -> str:
    if isinstance(value, int):
        return str(value)
    if not math.isfinite(value):
        raise EmitError(f"emit: non-finite numeric literal {value!r}")
    if value == int(value) and abs(value) < 1e16:
        return f"{value:.1f}"
    return repr(value)


def _emit_string(value: str) -> str:
    # The parser stores a string's inner text verbatim: it strips the
    # surrounding quotes but leaves every escape sequence exactly as it
    # appeared in source. Re-wrapping in quotes therefore reproduces the
    # source string, and re-escaping here would double every backslash
    # and quote on each round-trip.
    return f'"{value}"'


def _emit_names(names: tuple[str, ...]) -> str:
    if not names:
        raise EmitError("emit: declaration with an empty name list")
    return ", ".join(names)


# ---------------------------------------------------------------------------
# option block
# ---------------------------------------------------------------------------


def _emit_options(options: tuple[OptionEntry, ...]) -> str:
    if not options:
        return ""
    return " [" + ", ".join(_emit_option_entry(e) for e in options) + "]"


def _emit_pragma(options: tuple[OptionEntry, ...]) -> str:
    if not options:
        return ""
    return " #[" + ", ".join(_emit_option_entry(e) for e in options) + "]"


def _emit_option_entry(entry: OptionEntry) -> str:
    if isinstance(entry.value, OptionFlag):
        return entry.key
    return f"{entry.key}={_emit_option_value(entry.value)}"


def _emit_option_value(value: OptionValue) -> str:
    if isinstance(value, OptionName):
        return value.value
    if isinstance(value, OptionNumber):
        return _emit_number(value.value)
    if isinstance(value, OptionString):
        return _emit_string(value.value)
    if isinstance(value, OptionList):
        return "[" + ", ".join(_emit_option_value(v) for v in value.items) + "]"
    if isinstance(value, OptionTuple):
        return "(" + ", ".join(_emit_option_value(v) for v in value.items) + ")"
    if isinstance(value, OptionCall):
        args = ", ".join(_emit_option_value(v) for v in value.args)
        return f"{value.func}({args})"
    if isinstance(value, OptionType):
        return _emit_qiec_type(value.type)
    if isinstance(value, OptionFlag):
        raise EmitError("emit: OptionFlag is only valid as a bare option key")
    raise EmitError(f"emit: unknown OptionValue kind {type(value).__name__!r}")


# ---------------------------------------------------------------------------
# relation declarations
# ---------------------------------------------------------------------------


def _emit_relation_term(term: QiecRelationTerm, required: int = 0) -> str:
    if term.form == "eps":
        return "eps"
    if term.form == "integer":
        return str(term.value)
    if term.form == "symbol":
        return _quote(term.name)
    if term.form == "binary":
        left, right = term.arguments
        precedence = 1 if term.name in ("+", "-") else 2
        text = f"{_emit_relation_term(left, precedence)} {term.name} {_emit_relation_term(right, precedence + 1)}"
        return f"({text})" if precedence < required else text
    if term.form == "call":
        return (
            term.name + "(" + ", ".join(map(_emit_relation_term, term.arguments)) + ")"
        )
    if term.form == "vector":
        return _emit_relation_indices(term.arguments)
    if term.form == "component":
        return term.name + _emit_relation_indices(term.arguments)
    if term.value:
        operator = "+" if term.value > 0 else "-"
        text = f"{term.name} {operator} {abs(term.value)}"
        return f"({text})" if required > 1 else text
    return term.name


def _emit_relation_indices(terms: tuple[QiecRelationTerm, ...]) -> str:
    return "[" + ", ".join(map(_emit_relation_term, terms)) + "]"


def _emit_relation_state(state: QiecRelationStateRef) -> str:
    if state.number is not None:
        return str(state.number)
    if state.indices:
        return state.name + _emit_relation_indices(state.indices)
    return state.name


def _emit_relation_weight(weight: QiecRelationWeight) -> str:
    if weight.constant is not None:
        return weight.constant
    if weight.indices:
        return weight.name + _emit_relation_indices(weight.indices)
    return weight.name


def _emit_relation_binder(binder: QiecRelationBinder) -> str:
    domain = binder.domain
    text = (
        domain.object or f"{domain.lower or domain.low}..{domain.upper or domain.high}"
    )
    if domain.width is not None:
        text += f"[Fin {domain.width}]"
    return f"{binder.name} : {text}"


_GUARD_PRECEDENCE: dict[type[QiecRelationGuard], int] = {
    QiecRelationGuardAny: 1,
    QiecRelationGuardAll: 2,
    QiecRelationGuardNot: 3,
}
"""How tightly each connective binds; a comparison or membership binds tightest."""


def _emit_relation_guard(guard: QiecRelationGuard, required: int = 0) -> str:
    precedence = _GUARD_PRECEDENCE.get(type(guard), 4)
    if isinstance(guard, QiecRelationGuardAny | QiecRelationGuardAll):
        operator = "||" if isinstance(guard, QiecRelationGuardAny) else "&&"
        text = (
            f"{_emit_relation_guard(guard.left, precedence)} {operator} "
            f"{_emit_relation_guard(guard.right, precedence + 1)}"
        )
    elif isinstance(guard, QiecRelationGuardNot):
        text = f"not {_emit_relation_guard(guard.operand, precedence)}"
    elif isinstance(guard, QiecRelationGuardMember):
        text = f"{_emit_relation_term(guard.element)} in {guard.object}"
    elif isinstance(guard, QiecRelationGuardCompare):
        text = (
            f"{_emit_relation_term(guard.left)} {guard.operator} "
            f"{_emit_relation_term(guard.right)}"
        )
    else:
        raise EmitError(f"emit: unknown relation guard {type(guard).__name__!r}")
    return f"({text})" if precedence < required else text


def _emit_relation_item(item: QiecRelationItem, indent: int) -> list[str]:
    pad = _pad(indent)
    if isinstance(item, QiecRelationMark):
        return [
            f"{pad}{item.boundary} {_emit_relation_state(item.state)} "
            f"[weight={_emit_relation_weight(item.weight)}]"
        ]
    if isinstance(item, QiecRelationArc):
        labels = ", ".join(map(_emit_relation_term, item.labels))
        return [
            f"{pad}arc {_emit_relation_state(item.source)} -> "
            f"{_emit_relation_state(item.target)} [labels=({labels}), "
            f"weight={_emit_relation_weight(item.weight)}]"
        ]
    if isinstance(item, QiecRelationStates):
        states = ", ".join(
            name
            + (
                "["
                + ", ".join(_emit_relation_binder(binder) for binder in binders)
                + "]"
                if binders
                else ""
            )
            for name, binders in zip(item.names, item.binders, strict=True)
        )
        return [f"{pad}state {states}"]
    if isinstance(item, QiecRelationSchema):
        head = "for " + ", ".join(
            _emit_relation_binder(binder) for binder in item.binders
        )
        if item.guard is not None:
            head += f" when {_emit_relation_guard(item.guard)}"
        lines = [f"{pad}{head}"]
        for entry in item.body:
            lines.extend(_emit_relation_item(entry, indent + 1))
        return lines
    if isinstance(item, QiecRelationTable):
        return [f"{pad}{item.form}{_emit_options(item.options)}"]
    raise EmitError(f"emit: unknown relation entry {type(item).__name__!r}")


def _emit_relation_recipe(
    stmt: QiecRelationComposeDecl | QiecRelationTransformDecl,
    lifted: Mapping[str, QiecRelationComposeDecl | QiecRelationTransformDecl],
) -> str:
    """Render a recipe, writing each lifted operand back as its recipe.

    Parameters
    ----------
    stmt : QiecRelationComposeDecl | QiecRelationTransformDecl
        The recipe.
    lifted : Mapping[str, QiecRelationComposeDecl | QiecRelationTransformDecl]
        The recipes its declaration lifted from nested operands, by name.

    Returns
    -------
    str
        The recipe expression.
    """

    def operand(name: str) -> str:
        nested = lifted.get(name)
        return name if nested is None else _emit_relation_recipe(nested, lifted)

    if isinstance(stmt, QiecRelationComposeDecl):
        return f"compose({operand(stmt.left)}, {operand(stmt.right)})"
    arguments = [operand(stmt.source)]
    if stmt.other is not None:
        arguments.append(operand(stmt.other))
    if stmt.operation == "project":
        arguments.append(f"({', '.join(map(str, stmt.positions))})")
    else:
        arguments.extend(map(str, stmt.positions))
    if stmt.word is not None:
        arguments.append(f"({', '.join(map(str, stmt.word))})")
    if stmt.keep_shared:
        arguments.append("keep_shared=true")
    if stmt.namespace is not None:
        arguments.append(_quote(stmt.namespace))
    return f"{stmt.operation}({', '.join(arguments)})"


def _emit_relation_decl(stmt: QiecRelationDecl, indent: int) -> str:
    lines = _doc_lines(stmt.docs, indent)
    header = f"relation {stmt.name}"
    if stmt.template is not None:
        actuals = ", ".join(map(str, stmt.actuals))
        lines.append(f"{_pad(indent)}{header} = {stmt.template}[{actuals}]")
        return "\n".join(lines)
    if stmt.parameters:
        header += "[" + ", ".join(f"{name} : Nat" for name in stmt.parameters) + "]"
    header += f" [algebra={stmt.algebra}"
    if stmt.n_states is not None:
        header += f", states={stmt.n_states}"
    header += "]"
    if stmt.source is not None:
        header += f" from {_quote(stmt.source)}"
        if stmt.pin is not None:
            header += f" {stmt.pin}"
    lines.append(f"{_pad(indent)}{header}")
    pad = _pad(indent + 1)
    lines.extend(f"{pad}{tape.direction} {tape.alphabet}" for tape in stmt.tapes)
    for item in stmt.body:
        lines.extend(_emit_relation_item(item, indent + 1))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# type expressions
# ---------------------------------------------------------------------------

_OBJECT_PREC_COPRODUCT = 1
_OBJECT_PREC_SLASH = 2
_OBJECT_PREC_PRODUCT = 3
_OBJECT_PREC_ATOM = 4


def _object_prec(t: ObjectExpr) -> int:
    if isinstance(t, ObjectCoproduct | ObjectOffset):
        return _OBJECT_PREC_COPRODUCT
    if isinstance(t, ObjectSlash | ObjectSpine):
        return _OBJECT_PREC_SLASH
    if isinstance(t, ObjectProduct):
        return _OBJECT_PREC_PRODUCT
    return _OBJECT_PREC_ATOM


def _emit_object_child(t: ObjectExpr, min_prec: int) -> str:
    text = _emit_object_expr(t)
    if _object_prec(t) < min_prec:
        return f"({text})"
    return text


def _emit_object_expr(t: ObjectExpr) -> str:
    if isinstance(t, TypeName):
        return t.name
    if isinstance(t, ObjectProduct):
        return " * ".join(
            _emit_object_child(c, _OBJECT_PREC_PRODUCT) for c in t.components
        )
    if isinstance(t, ObjectCoproduct):
        first, *rest = t.components
        text = _emit_object_child(first, _OBJECT_PREC_COPRODUCT + 1)
        for item in rest:
            taken = isinstance(item, ObjectNegated)
            term = _emit_object_child(
                item.value if taken else item, _OBJECT_PREC_COPRODUCT + 1
            )
            text += f" {'-' if taken else '+'} {term}"
        return text
    if isinstance(t, ObjectNegated):
        return f"-{_emit_object_child(t.value, _OBJECT_PREC_ATOM)}"
    if isinstance(t, ObjectSlash):
        left = _emit_object_child(t.result, _OBJECT_PREC_SLASH)
        right = _emit_object_child(t.argument, _OBJECT_PREC_SLASH + 1)
        return f"{left} {t.direction} {right}"
    if isinstance(t, ObjectSpine):
        head = _emit_object_child(t.head, _OBJECT_PREC_SLASH)
        return f"{head} |{t.slash} {t.argument} ... {t.length}"
    if isinstance(t, ObjectSequence):
        return f"{t.argument} ... {t.length}"
    if isinstance(t, ObjectOfType):
        return static_argument_to_source(t.type_expr)
    if isinstance(t, ObjectFeatures):
        features = ", ".join(_emit_object_expr(f) for f in t.features)
        return f"{t.atom}[{features}]"
    if isinstance(t, ObjectScope):
        return f"{' '.join(t.names)}. {_emit_object_expr(t.body)}"
    if isinstance(t, ObjectInstantiation):
        if not t.values:
            return t.variable
        values = ", ".join(_emit_object_expr(value) for value in t.values)
        return f"{t.variable}[{values}]"
    if isinstance(t, ObjectText):
        return _emit_string(t.value)
    if isinstance(t, ObjectOffset):
        return f"{t.variable} + {t.offset}"
    if isinstance(t, ObjectEffectApply):
        if not t.args:
            raise EmitError(f"emit: effect apply {t.effect!r} with no arguments")
        args = ", ".join(_emit_object_expr(a) for a in t.args)
        return f"{t.effect}({args})"
    if isinstance(t, DiscreteConstructor):
        if t.kwargs:
            raise EmitError(
                "emit: discrete constructor "
                f"{t.constructor!r} does not admit keyword options"
            )
        return " ".join((t.constructor, *t.args))
    if isinstance(t, ContinuousConstructor):
        head = " ".join((t.constructor, *t.args))
        if t.kwargs:
            opts = ", ".join(
                f"{k}={_emit_constructor_kwarg(v)}" for k, v in t.kwargs.items()
            )
            return f"{head} {{{opts}}}"
        return head
    raise EmitError(f"emit: unknown ObjectExpr kind {type(t).__name__!r}")


def _emit_constructor_kwarg(value: float | int | str) -> str:
    if isinstance(value, bool):
        raise EmitError("emit: boolean constructor keyword values have no surface")
    if isinstance(value, str):
        return value
    if isinstance(value, int):
        return str(value)
    if not math.isfinite(value):
        raise EmitError(f"emit: non-finite constructor keyword value {value!r}")
    return repr(value)


_SYMBOL_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*")


def _emit_symbol(symbol: str) -> str:
    """Write a symbol bare when it reads as a name, otherwise quoted."""
    if _SYMBOL_NAME.fullmatch(symbol):
        return symbol
    return _quote(symbol)


def _quote(text: str) -> str:
    """Write decoded text as a string literal, escaping quotes and backslashes."""
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _emit_type_init(init: TypeInitializer) -> str:
    if isinstance(init, TypeEnumSet):
        return "{" + ", ".join(map(_emit_symbol, init.elements)) + "}"
    if isinstance(init, TypeFreeMonoid):
        return f"FreeMonoid({init.generators}, max_length={init.max_length})"
    if isinstance(init, TypeFreeResiduated):
        body = init.generators
        if init.depth != 1:
            body = f"{body}, depth={init.depth}"
        if init.ops and init.ops != ("slash",):
            body = body + ", ops=[" + ", ".join(init.ops) + "]"
        return f"FreeResiduated({body})"
    if isinstance(init, TypeFromExpr):
        return _emit_object_expr(init.expr)
    if isinstance(init, TypeOfValues):
        return _emit_qiec_type(init.type_expr)
    raise EmitError(f"emit: unknown TypeInitializer kind {type(init).__name__!r}")


# ---------------------------------------------------------------------------
# value (morphism) expressions
# ---------------------------------------------------------------------------

_EXPR_PREC_COMPOSE = 1
_EXPR_PREC_TENSOR = 2
_EXPR_PREC_POSTFIX = 3
_EXPR_PREC_ATOM = 4

_COMPOSE_OPS = (">>", "<<")

_POSTFIX_KINDS = (
    ExprChangeBase,
    ExprCurry,
    ExprDagger,
    ExprFreeze,
    ExprMarginalize,
    ExprTrace,
)


def _expr_prec(e: Expr) -> int:
    if isinstance(e, (ExprCompose, ExprTransCompose)):
        return _EXPR_PREC_COMPOSE
    if isinstance(e, ExprTensorProduct):
        return _EXPR_PREC_TENSOR
    if isinstance(e, _POSTFIX_KINDS):
        return _EXPR_PREC_POSTFIX
    return _EXPR_PREC_ATOM


def _emit_expr_child(e: Expr, min_prec: int) -> str:
    text = _emit_expr(e)
    if _expr_prec(e) < min_prec:
        return f"({text})"
    return text


def _emit_expr(e: Expr) -> str:
    if isinstance(e, ExprIdent):
        return e.name
    if isinstance(e, ExprIdentity):
        return f"identity({e.object_name})"
    if isinstance(e, ExprFromData):
        return f"from_data({_emit_string(e.key)})"
    if isinstance(e, ExprCup):
        return f"cup({e.object_name})"
    if isinstance(e, ExprCap):
        return f"cap({e.object_name})"
    if isinstance(e, ExprCompose):
        if e.op not in _COMPOSE_OPS:
            raise EmitError(f"emit: unknown compose operator {e.op!r}")
        left = _emit_expr_child(e.left, _EXPR_PREC_COMPOSE)
        right = _emit_expr_child(e.right, _EXPR_PREC_COMPOSE + 1)
        return f"{left} {e.op} {right}"
    if isinstance(e, ExprTransCompose):
        left = _emit_expr_child(e.left, _EXPR_PREC_COMPOSE)
        right = _emit_expr_child(e.right, _EXPR_PREC_COMPOSE + 1)
        return f"{left} >>> {right}"
    if isinstance(e, ExprTensorProduct):
        left = _emit_expr_child(e.left, _EXPR_PREC_TENSOR)
        right = _emit_expr_child(e.right, _EXPR_PREC_TENSOR + 1)
        return f"{left} @ {right}"
    if isinstance(e, ExprFreeze):
        return f"{_emit_expr_child(e.inner, _EXPR_PREC_POSTFIX)}.freeze"
    if isinstance(e, ExprDagger):
        return f"{_emit_expr_child(e.inner, _EXPR_PREC_POSTFIX)}.dagger"
    if isinstance(e, ExprTrace):
        inner = _emit_expr_child(e.inner, _EXPR_PREC_POSTFIX)
        return f"{inner}.trace({e.object_name})"
    if isinstance(e, ExprChangeBase):
        inner = _emit_expr_child(e.inner, _EXPR_PREC_POSTFIX)
        return f"{inner}.change_base({_emit_expr(e.phi)})"
    if isinstance(e, ExprMarginalize):
        if not e.names:
            raise EmitError("emit: .marginalize(...) requires at least one name")
        inner = _emit_expr_child(e.inner, _EXPR_PREC_POSTFIX)
        return f"{inner}.marginalize({', '.join(e.names)})"
    if isinstance(e, ExprCurry):
        inner = _emit_expr_child(e.inner, _EXPR_PREC_POSTFIX)
        return f"{inner}.curry_{e.direction}"
    if isinstance(e, ExprFan):
        if not e.exprs:
            raise EmitError("emit: fan(...) requires at least one expression")
        return "fan(" + ", ".join(_emit_expr(x) for x in e.exprs) + ")"
    if isinstance(e, ExprRepeat):
        if e.count is None:
            return f"repeat({_emit_expr(e.expr)})"
        return f"repeat({_emit_expr(e.expr)}, {e.count})"
    if isinstance(e, ExprStack):
        return f"stack({_emit_expr(e.expr)}, {e.count})"
    if isinstance(e, ExprScan):
        options = [_emit_expr(e.expr)]
        if e.init != "zeros":
            options.append(f"init={e.init}")
        if e.outputs != "last":
            options.append(f"outputs={e.outputs}")
        if e.reverse:
            options.append("reverse=true")
        return f"scan({', '.join(options)})"
    if isinstance(e, ExprParser):
        return _emit_parser_expr(e)
    if isinstance(e, ExprChartFold):
        return _emit_chart_fold_expr(e)
    if isinstance(e, ExprMorphismCall):
        return (
            f"{e.callee}"
            + (
                "[" + ", ".join(map(_emit_qiec_static_argument, e.static_args)) + "]"
                if e.static_args
                else ""
            )
            + f"({', '.join(e.args)})"
        )
    raise EmitError(f"emit: unknown Expr kind {type(e).__name__!r}")


def _emit_parser_expr(e: ExprParser) -> str:
    args: list[str] = []
    if e.rules:
        args.append("rules=[" + ", ".join(e.rules) + "]")
    if e.categories:
        args.append("categories=[" + ", ".join(e.categories) + "]")
    if e.terminal is not None:
        args.append(f"terminal={e.terminal}")
    if e.start != "S":
        args.append(f"start={e.start}")
    if e.depth != 1:
        args.append(f"depth={e.depth}")
    if e.constructors is not None:
        args.append("constructors=[" + ", ".join(e.constructors) + "]")
    return "parser(" + ", ".join(args) + ")"


def _emit_chart_fold_expr(e: ExprChartFold) -> str:
    args: list[str] = [f"lex={_emit_expr(e.lex)}"]
    if e.binary is not None:
        args.append(f"binary={_emit_expr(e.binary)}")
    if e.unary is not None:
        args.append(f"unary={_emit_expr(e.unary)}")
    if e.start != "S":
        args.append(f"start={e.start}")
    if e.depth != 1:
        args.append(f"depth={e.depth}")
    if e.effect_depth != 0:
        args.append(f"effect_depth={e.effect_depth}")
    return "chart_fold(" + ", ".join(args) + ")"


# ---------------------------------------------------------------------------
# let-arithmetic
# ---------------------------------------------------------------------------


def _emit_let_expr(e: LetExprNode) -> str:
    """Emit a pure expression in canonical form.

    Every binary operation is parenthesized, so the emitted text never
    depends on operator precedence to re-parse as the same tree.

    Parameters
    ----------
    e : LetExprNode
        The expression node.

    Returns
    -------
    str
        Canonical source for the expression.

    Raises
    ------
    EmitError
        If the node is of an unknown kind, or a receiver position holds
        something other than a variable.
    """
    if isinstance(e, QiecConstructorValue | QiecAnnotatedValue):
        return _emit_qiec_value(e)
    if isinstance(e, QiecQuotation):
        if "\n" in e.source:
            return e.source
        return _emit_quotation(e.items)
    if isinstance(e, LetExprHole):
        if e.type_expr is None:
            return f"?{e.name}"
        return f"(?{e.name} : {_emit_qiec_type(e.type_expr)})"
    if isinstance(e, LetExprVar):
        return e.name
    if isinstance(e, LetExprLiteral):
        if e.integral and e.value == int(e.value):
            return str(int(e.value))
        return _emit_number(e.value)
    if isinstance(e, LetExprImaginary):
        return f"{_emit_number(e.value)}i"
    if isinstance(e, LetExprBool):
        return "true" if e.value else "false"
    if isinstance(e, LetExprUnit):
        return "unit"
    if isinstance(e, LetExprTuple):
        return "(" + ", ".join(_emit_let_expr(item) for item in e.items) + ")"
    if isinstance(e, LetExprString):
        return _emit_string(e.value)
    if isinstance(e, LetExprList):
        return "[" + ", ".join(_emit_let_expr(item) for item in e.items) + "]"
    if isinstance(e, LetExprBinOp):
        precedence = _OPERATOR_PRECEDENCE[e.op]
        left = _emit_let_operand(e.left, precedence, right_side=False)
        right = _emit_let_operand(e.right, precedence, right_side=True)
        return f"{left} {e.op} {right}"
    if isinstance(e, LetExprUnaryOp):
        if e.op == "not":
            return f"not {_emit_let_atom(e.operand)}"
        return f"-{_emit_let_atom(e.operand)}"
    if isinstance(e, LetExprCall):
        arguments = tuple(_emit_let_expr(argument) for argument in e.args)
        if e.arg_names:
            arguments = tuple(
                f"{name}={argument}" if name else argument
                for name, argument in zip(e.arg_names, arguments, strict=True)
            )
        return f"{e.func}(" + ", ".join(arguments) + ")"
    if isinstance(e, LetExprIndex):
        base = _emit_let_receiver(e.array, context="indexed access")
        return f"{base}[" + ", ".join(_emit_let_expr(i) for i in e.indices) + "]"
    if isinstance(e, LetExprMethodCall):
        base = _emit_let_atom(e.receiver)
        args = ", ".join(_emit_let_expr(a) for a in e.args)
        return f"{base}.{e.method}({args})"
    if isinstance(e, LetExprLambda):
        return f"{e.param} -> {_emit_let_expr(e.body)}"
    if isinstance(e, LetExprRecord):
        fields = ", ".join(
            f"{field.label} = {_emit_let_expr(field.value)}" for field in e.fields
        )
        if e.base is None:
            return "{" + fields + "}"
        return "{" + f"{_emit_let_atom(e.base)} with {fields}" + "}"
    if isinstance(e, LetExprProjection):
        return f"{_emit_let_atom(e.record)}.{e.label}"
    if isinstance(e, LetExprInjection):
        if e.payload is None:
            return f"<{e.label}>"
        return f"<{e.label} = {_emit_injection_payload(e.payload)}>"
    if isinstance(e, LetExprCaseValue):
        branches = ", ".join(
            branch.label
            + _emit_positions(branch.positions)
            + ("" if branch.binder is None else f"({branch.binder})")
            + " => "
            + _emit_let_expr(branch.body)
            for branch in e.branches
        )
        return "case { " + branches + " }"
    if isinstance(e, LetExprFactor):
        return _emit_let_factor(e)
    if isinstance(e, LetExprTabulation):
        return f"for {_emit_axis_binders(e.binders)}. {_emit_let_expr(e.body)}"
    if isinstance(e, LetExprReduction):
        return (
            f"{e.operator} over {_emit_axis_binders(e.binders)}. "
            f"{_emit_let_expr(e.body)}"
        )
    raise EmitError(f"emit: unknown LetExprNode kind {type(e).__name__!r}")


def _emit_injection_payload(e: LetExprNode) -> str:
    """Emit the payload of an injection ``<l = v>``.

    The grammar admits a name, a literal, a tuple, a string, a Boolean,
    the unit value, or a record there; anything else is parenthesized.

    Parameters
    ----------
    e : LetExprNode
        The payload.

    Returns
    -------
    str
        Its source.
    """
    text = _emit_let_expr(e)
    if isinstance(
        e,
        LetExprVar
        | LetExprLiteral
        | LetExprImaginary
        | LetExprTuple
        | LetExprString
        | LetExprBool
        | LetExprUnit
        | LetExprRecord,
    ) and not text.startswith("-"):
        return text
    return f"({text})"


def _emit_axis_binders(binders: tuple[LetAxisBinder, ...]) -> str:
    """Emit the ``name : T`` binders of a tabulation or a reduction.

    Parameters
    ----------
    binders : tuple[LetAxisBinder, ...]
        The binders.

    Returns
    -------
    str
        The binders, comma-separated.
    """
    return ", ".join(f"{b.name} : {_emit_qiec_type(b.axis)}" for b in binders)


#: Binding strength of each binary operator, as the grammar ranks them.
_OPERATOR_PRECEDENCE: dict[str, int] = {
    "||": 1,
    "&&": 2,
    "==": 3,
    "!=": 3,
    "<": 3,
    "<=": 3,
    ">": 3,
    ">=": 3,
    ">>": 4,
    "<<": 4,
    "@": 5,
    "+": 6,
    "-": 6,
    "++": 6,
    "*": 7,
    "/": 7,
    "%": 7,
    "\\": 7,
}


def let_expr_to_source(expression: LetExprNode) -> str:
    """The surface text of a let expression.

    Parameters
    ----------
    expression : LetExprNode
        The expression.

    Returns
    -------
    str
        Its text.
    """
    return _emit_let_expr(expression)


def _emit_let_operand(e: LetExprNode, precedence: int, *, right_side: bool) -> str:
    """Emit a binary-operator operand with the parentheses it needs.

    A nested operation is parenthesized when it binds more loosely than
    the enclosing operator, or equally on the right of a left-associative
    operator; the low-binding prefix forms (lambda, factor) are always
    wrapped, since their bodies would otherwise absorb the operator.

    Parameters
    ----------
    e : LetExprNode
        The operand.
    precedence : int
        The enclosing operator's binding strength.
    right_side : bool
        Whether the operand is the right one, where equal precedence
        needs parentheses to keep the authored association.

    Returns
    -------
    str
        The operand's source, parenthesized only when the tree requires.
    """
    text = _emit_let_expr(e)
    if isinstance(
        e, (LetExprLambda, LetExprFactor, LetExprTabulation, LetExprReduction)
    ):
        return f"({text})"
    if isinstance(e, LetExprBinOp):
        inner = _OPERATOR_PRECEDENCE[e.op]
        if inner < precedence or (inner == precedence and right_side):
            return f"({text})"
    return text


def _emit_let_atom(e: LetExprNode) -> str:
    """Emit in an atom-only position (the operand of unary minus)."""
    text = _emit_let_expr(e)
    if isinstance(
        e,
        LetExprUnaryOp
        | LetExprBinOp
        | LetExprLambda
        | LetExprFactor
        | LetExprTabulation
        | LetExprReduction,
    ):
        return f"({text})"
    if isinstance(e, LetExprLiteral) and text.startswith("-"):
        return f"({text})"
    return text


def _emit_let_receiver(e: LetExprNode, *, context: str) -> str:
    if isinstance(e, LetExprVar):
        return e.name
    raise EmitError(
        f"emit: {context} requires a variable receiver, got {type(e).__name__!r}"
    )


def _emit_let_factor(e: LetExprFactor) -> str:
    if not e.binders:
        raise EmitError("emit: factor expression with no binders")
    binders = ", ".join(f"{b.var} : {_emit_object_expr(b.index)}" for b in e.binders)
    if e.cases:
        cases = ", ".join(f"{c.label} => {_emit_let_expr(c.value)}" for c in e.cases)
        return f"factor {binders} in {{{cases}}}"
    if e.body is None:
        raise EmitError("emit: factor expression with neither body nor cases")
    return f"factor {binders} in {_emit_let_expr(e.body)}"


# ---------------------------------------------------------------------------
# draw arguments
# ---------------------------------------------------------------------------


def _emit_draw_arg(arg: DrawArg) -> str:
    rendered: str
    if isinstance(arg, DrawArgNamed):
        return f"{arg.parameter}={_emit_draw_arg(arg.value)}"
    if isinstance(arg, DrawArgName):
        rendered = arg.text
    elif isinstance(arg, DrawArgIndex):
        if not arg.indices:
            raise EmitError(
                f"emit: bracket index {arg.name!r} has no indices; "
                f"a DrawArgIndex must carry at least one index",
            )
        rendered = f"{arg.name}[" + ", ".join(map(_emit_let_expr, arg.indices)) + "]"
    elif isinstance(arg, DrawArgScalar):
        rendered = _emit_number(arg.value)
    elif isinstance(arg, DrawArgValue):
        rendered = _emit_let_expr(arg.value)
    elif isinstance(arg, DrawArgDist):
        rendered = (
            f"{arg.family}(" + ", ".join(_emit_draw_arg(a) for a in arg.args) + ")"
        )
    elif isinstance(arg, DrawArgList):
        rendered = "[" + ", ".join(_emit_draw_arg(a) for a in arg.items) + "]"
    else:
        raise EmitError(f"emit: unknown DrawArg kind {type(arg).__name__!r}")
    return rendered


def _emit_draw_args(args: tuple[DrawArg, ...] | None) -> str:
    if not args:
        return ""
    return "(" + ", ".join(_emit_draw_arg(a) for a in args) + ")"


def draw_call_to_source(
    head: str,
    args: tuple[DrawArg, ...] | None,
    *,
    static_args: tuple[QiecStaticArgument, ...] = (),
) -> str:
    """A draw's right-hand side as QVR source.

    Parameters
    ----------
    head : str
        The family or morphism drawn from.
    args : tuple[DrawArg, ...] or None
        The draw's runtime arguments, keyword or positional.
    static_args : tuple[QiecStaticArgument, ...]
        Static specialization arguments, written in square brackets.

    Returns
    -------
    str
        ``head`` followed by its parenthesized arguments as written,
        as in ``Dirichlet(concentration=1.0)``. Static arguments precede
        the value list, including an empty list in ``head[Object]()``.
        A call without either argument list emits ``head`` alone.

    Raises
    ------
    EmitError
        If an argument has no source spelling.
    """
    static = (
        "["
        + ", ".join(_emit_qiec_static_argument(argument) for argument in static_args)
        + "]"
        if static_args
        else ""
    )
    runtime = _emit_draw_args(args) if args else "()" if static_args else ""
    return f"{head}{static}{runtime}"


# ---------------------------------------------------------------------------
# program steps
# ---------------------------------------------------------------------------


def _emit_var_pattern(names: tuple[str, ...]) -> str:
    if not names:
        raise EmitError("emit: variable pattern with no names")
    if len(names) == 1:
        return names[0]
    return "(" + ", ".join(names) + ")"


def _emit_return_pattern(
    names: tuple[str, ...],
    labels: tuple[str, ...] | None,
) -> str:
    if labels is None:
        return _emit_var_pattern(names)
    if len(labels) != len(names):
        raise EmitError("emit: labelled return with mismatched label/var arity")
    pairs = ", ".join(f"{lab}: {var}" for lab, var in zip(labels, names))
    # one labelled output keeps its comma: ``(a: x)`` is the value ``a``
    # checked against the type ``x``
    return f"({pairs},)" if len(labels) == 1 else f"({pairs})"


def _emit_draw_head(
    keyword: str,
    binder: str,
    index: ObjectExpr | None,
    morphism: str,
    args: tuple[DrawArg, ...] | None,
    options: tuple[OptionEntry, ...],
    indent: int,
    static_args: tuple[QiecStaticArgument, ...] = (),
    operation: str = "",
) -> str:
    static = (
        "[" + ", ".join(_emit_qiec_static_argument(a) for a in static_args) + "]"
        if static_args
        else ""
    )
    if index is not None:
        binder = f"{binder} : {_emit_object_expr(index)}"
    operand = f"{operation} {morphism}" if operation else morphism
    return (
        f"{_pad(indent)}{keyword} {binder} <- {operand}{static}"
        f"{_emit_draw_args(args) if args else '()' if static_args else ''}{_emit_options(options)}"
    )


def _emit_apply_bindings(bindings: tuple[ApplyBinding, ...]) -> str:
    """Emit the bracket block of bindings of an apply step, a draw, or a call.

    Parameters
    ----------
    bindings : tuple[ApplyBinding, ...]
        The bindings.

    Returns
    -------
    str
        `` [label = value, ...]``, a binding to the name spelled like its
        label written as the pun ``label``; empty without bindings.
    """
    if not bindings:
        return ""
    entries = [
        binding.label
        if isinstance(binding.value, LetExprVar) and binding.value.name == binding.label
        else f"{binding.label} = {_emit_let_expr(binding.value)}"
        for binding in bindings
    ]
    return f" [{', '.join(entries)}]"


def _emit_program_step(step: ProgramStep, indent: int) -> list[str]:
    """Emit one program step as its source lines.

    Parameters
    ----------
    step : ProgramStep
        The step.
    indent : int
        The indentation level of its first line.

    Returns
    -------
    list[str]
        The lines, without newlines.

    Raises
    ------
    EmitError
        If a step marked annotated is a report step or binds a value that
        is not an annotated value.
    """
    if isinstance(step, SampleStep):
        binder = _emit_var_pattern(step.vars)
        return [
            _emit_draw_head(
                "let",
                binder,
                step.index,
                step.morphism,
                step.args,
                step.options,
                indent,
                step.static_args,
                operation=step.operation,
            )
            + _emit_apply_bindings(step.bindings)
        ]
    if isinstance(step, ObserveStep):
        binder = _emit_var_pattern(step.vars)
        return [
            _emit_draw_head(
                "observe",
                binder,
                step.index,
                step.morphism,
                step.args,
                step.options,
                indent,
                step.static_args,
            )
        ]
    if isinstance(step, MarginalizeStep):
        if not step.scope:
            raise EmitError("emit: marginalize step with an empty scope")
        lines = [
            _emit_draw_head(
                "marginalize",
                step.var,
                step.index,
                step.morphism,
                step.args,
                step.options,
                indent,
                step.static_args,
            )
        ]
        for inner in step.scope:
            lines.extend(_emit_program_step(inner, indent + 1))
        return lines
    if isinstance(step, LetStep):
        keyword = "report" if isinstance(step, ReportStep) else "let"
        if not step.annotated:
            return [
                f"{_pad(indent)}{keyword} {step.name} = {_emit_let_expr(step.value)}"
            ]
        if isinstance(step, ReportStep) or not isinstance(
            step.value, QiecAnnotatedValue
        ):
            raise EmitError(
                f"emit: {keyword} {step.name!r} states its type, which only a let "
                "step whose value is an annotated value does"
            )
        return [
            f"{_pad(indent)}let {step.name} : {_emit_qiec_type(step.value.type_expr)}"
            f" = {_emit_let_expr(step.value.value)}"
        ]
    if isinstance(step, CallStep):
        return [
            f"{_pad(indent)}let {step.name} <- {_emit_qiec_inline_computation(step.call)}"
            + _emit_apply_bindings(step.bindings)
        ]
    if isinstance(step, ScoreStep):
        return [f"{_pad(indent)}score {step.name} = {_emit_let_expr(step.value)}"]
    if isinstance(step, ReturnStep):
        if step.value is not None:
            return [f"{_pad(indent)}return {_emit_let_expr(step.value)}"]
        pattern = _emit_return_pattern(step.vars, step.labels)
        return [f"{_pad(indent)}return {pattern}"]
    if isinstance(step, BindStep):
        return _emit_bind_step(step, indent)
    if isinstance(step, DrawStep):
        keyword = "observe" if step.is_observed else "sample"
        binder = _emit_var_pattern(step.vars)
        return [
            _emit_draw_head(
                keyword,
                binder,
                None,
                step.morphism,
                step.args,
                (),
                indent,
                static_args=step.static_args,
            )
        ]
    if isinstance(step, PlateDrawStep):
        return [
            _emit_draw_head(
                "sample",
                step.name,
                step.index,
                step.morphism,
                step.args,
                (),
                indent,
            )
        ]
    if isinstance(step, VectorisedObserveStep):
        return [
            _emit_draw_head(
                "observe",
                step.response_var,
                step.index_set,
                step.morphism,
                step.args,
                (),
                indent,
            )
        ]
    if isinstance(step, GroupedBodyObserveStep):
        return [
            _emit_draw_head(
                "observe",
                step.response_var,
                step.index_set,
                step.morphism,
                step.args,
                (),
                indent,
            )
        ]
    if isinstance(step, (GroupedMarginalizeStep, GroupedLatentInitStep)):
        raise EmitError(
            f"emit: {type(step).__name__} is compiler-internal IR with no "
            "surface form; emit the surface MarginalizeStep it was lowered from"
        )
    raise EmitError(f"emit: unknown ProgramStep kind {type(step).__name__!r}")


def _emit_bind_step(step: BindStep, indent: int) -> list[str]:
    binder = _emit_var_pattern(step.vars)
    if step.mode == "sample":
        return [
            _emit_draw_head(
                "sample",
                binder,
                step.index,
                step.morphism,
                step.args,
                (),
                indent,
                static_args=step.static_args,
            )
        ]
    if step.mode == "score":
        return [
            _emit_draw_head(
                "observe",
                binder,
                step.index,
                step.morphism,
                step.args,
                (),
                indent,
                static_args=step.static_args,
            )
        ]
    if not step.scope:
        raise EmitError("emit: marginal bind step with an empty scope")
    lines = [
        _emit_draw_head(
            "marginalize",
            step.vars[0],
            step.index,
            step.morphism,
            step.args,
            (),
            indent,
            static_args=step.static_args,
        )
    ]
    for inner in step.scope:
        lines.extend(_emit_program_step(inner, indent + 1))
    return lines


# ---------------------------------------------------------------------------
# top-level statements
# ---------------------------------------------------------------------------


def _emit_statement(stmt: Statement, indent: int) -> str:
    if isinstance(stmt, MetaDecl | StaticAssertDecl | SpliceDecl | DerivingDecl):
        return _emit_meta_statement(stmt, indent)
    if isinstance(stmt, (*MODULE_LANGUAGE_STATEMENT_TYPES, QiecFamilySpec)):
        return _emit_module_language(stmt, indent)
    if isinstance(stmt, QiecIndexDecl):
        return _emit_qiec_index_decl(stmt, indent)
    if isinstance(stmt, QiecIndexMapDecl):
        return _emit_qiec_index_map_decl(stmt, indent)
    if isinstance(stmt, QiecFamilyDecl):
        return _emit_qiec_family_decl(stmt, indent)
    if isinstance(stmt, QiecPatternSynonymDecl):
        return _emit_qiec_pattern_synonym(stmt, indent)
    if isinstance(stmt, QiecEffectDecl):
        return _emit_qiec_effect_decl(stmt, indent)
    if isinstance(stmt, QiecEffectInstanceDecl):
        return _emit_qiec_effect_instance_decl(stmt, indent)
    if isinstance(stmt, QiecCheckpointDerivativeDecl):
        return _with_docs(
            stmt.docs,
            indent,
            f"effect_law {stmt.name} [primal={stmt.primal}, checkpoint={stmt.transition}]",
        )
    if isinstance(stmt, QiecImplicitDerivativeDecl):
        return _with_docs(
            stmt.docs,
            indent,
            f"effect_law {stmt.name} [primal={stmt.primal}, residual={stmt.residual}]",
        )
    if isinstance(stmt, QiecRationalDerivativeDecl):
        options = [f"primal={stmt.primal}"]
        if stmt.jvp is not None:
            options.append(f"jvp={stmt.jvp}")
        if stmt.vjp is not None:
            options.append(f"vjp=[{', '.join(stmt.vjp)}]")
        return _with_docs(
            stmt.docs, indent, f"effect_law {stmt.name} [{', '.join(options)}]"
        )
    if isinstance(stmt, QiecBernoulliCompletionDecl):
        sites = ", ".join(_emit_string(label) for label in stmt.sites)
        probabilities = ", ".join(_emit_number(value) for value in stmt.probabilities)
        return _with_docs(
            stmt.docs,
            indent,
            f"effect_law {stmt.name} [completion={stmt.computation}, "
            f"sites=[{sites}], probabilities=[{probabilities}]]",
        )
    if isinstance(stmt, QiecSiteEstimatorsDecl):
        lines = _doc_lines(stmt.docs, indent)
        lines.append(f"{_pad(indent)}effect_law for {stmt.computation}")
        for row in stmt.estimators:
            lines.append(
                f"{_pad(indent + 1)}estimator {row.name} at {_emit_string(row.site)}"
                f" = {row.estimator}"
            )
        return "\n".join(lines)
    if isinstance(stmt, QiecHandlerInterchangeDecl):
        lines = _doc_lines(stmt.docs, indent)
        lines.append(
            f"{_pad(indent)}effect_law {stmt.name} "
            f"[interchange=[{stmt.left}, {stmt.right}]"
            f"{', assumed' if stmt.assumed else ''}]"
        )
        return "\n".join(lines)
    if isinstance(stmt, QiecScopedOperationDecl):
        effects = (
            f", body_effects=[{', '.join(stmt.body_effects)}]"
            if stmt.body_effects
            else ""
        )
        return _with_docs(
            stmt.docs,
            indent,
            f"scoped_operation {stmt.name} [instance={stmt.instance}, "
            f"elaborator={stmt.elaborator}{effects}]",
        )
    if isinstance(stmt, QiecEffectLawDecl):
        lines = _doc_lines(stmt.docs, indent)
        operations = ", ".join(stmt.operations)
        handlers = f", handlers=[{', '.join(stmt.handlers)}]" if stmt.handlers else ""
        method = "" if stmt.method == "finite" else f", method={stmt.method}"
        assumed = ", assumed" if stmt.assumed else ""
        lines.append(
            f"{_pad(indent)}effect_law {stmt.name} [instance={stmt.instance}, "
            f"operations=[{operations}], left={stmt.left}, right={stmt.right}"
            f"{handlers}{method}{assumed}]"
        )
        return "\n".join(lines)
    if isinstance(stmt, QiecHandlerDecl):
        return _emit_qiec_handler_decl(stmt, indent)
    if isinstance(stmt, QiecInterpretationDecl):
        lines = _doc_lines(stmt.docs, indent)
        head = f"interpret {stmt.name}{_emit_options(stmt.options)} : {stmt.deduction} -> {_emit_qiec_type(stmt.carrier)}"
        lines.append(f"{_pad(indent)}{head}")
        lines.extend(
            f"{_pad(indent + 1)}{clause.constructor_kind} {clause.constructor} = {clause.operation}"
            for clause in stmt.clauses
        )
        return "\n".join(lines)
    if isinstance(stmt, QiecRelationDecl):
        return _emit_relation_decl(stmt, indent)
    if isinstance(stmt, QiecRelationComposeDecl | QiecRelationTransformDecl):
        lifted = {
            item.name: item
            for item in stmt.nested
            if isinstance(item, QiecRelationComposeDecl | QiecRelationTransformDecl)
        }
        text = f"relation {stmt.name} = {_emit_relation_recipe(stmt, lifted)}"
        return _with_docs(stmt.docs, indent, text)
    if isinstance(stmt, QiecStringGraphDecl):
        lines = _doc_lines(stmt.docs, indent)
        lines.append(f"{_pad(indent)}string_graph {stmt.name}")
        pad = _pad(indent + 1)
        for variable in stmt.variables:
            observed = ""
            if variable.observed is not None:
                # a name is written quoted, which reads as the same symbol
                # whether or not the name is an identifier
                word = ", ".join(
                    str(symbol) if isinstance(symbol, int) else _quote(symbol)
                    for symbol in variable.observed
                )
                observed = f" [observed=({word})]"
            lines.append(
                f"{pad}variable {variable.name} : {variable.alphabet}{observed}"
            )
        lines.extend(
            f"{pad}factor {factor.relation}({', '.join(factor.scope)})"
            for factor in stmt.factors
        )
        return "\n".join(lines)
    if isinstance(stmt, QiecRelationScoreDecl | QiecStringGraphScoreDecl):
        result = _emit_qiec_type(stmt.result_type)
        operand = (
            stmt.relation if isinstance(stmt, QiecRelationScoreDecl) else stmt.graph
        )
        text = f"define {stmt.name} : {result} = {stmt.operation}({operand or ''})"
        return _with_docs(stmt.docs, indent, text)
    if isinstance(stmt, QiecComputationDecl):
        return _emit_qiec_computation_decl(stmt, indent)
    if isinstance(stmt, QiecDistributionDecl | QiecBijectorDecl):
        return _emit_qiec_law_decl(stmt, indent)
    if isinstance(stmt, QiecRecordDecl):
        text = (
            f"record {stmt.name}{_emit_qiec_telescope(stmt.binders)} "
            f"{_emit_qiec_row_type(stmt.type)}"
        )
        return _with_docs(stmt.docs, indent, text)
    if isinstance(stmt, CompositionDecl):
        return _emit_composition(stmt, indent)
    if isinstance(stmt, CategoryDecl):
        return _with_docs(stmt.docs, indent, f"category {_emit_names(stmt.names)}")
    if isinstance(stmt, RuleDecl):
        return _emit_rule(stmt, indent)
    if isinstance(stmt, SchemaDecl):
        return _emit_schema(stmt, indent)
    if isinstance(stmt, ObjectDecl):
        text = f"object {_emit_names(stmt.names)} : {_emit_type_init(stmt.init)}"
        return _with_docs(stmt.docs, indent, text)
    if isinstance(stmt, MorphismDecl):
        return _emit_morphism(stmt, indent)
    if isinstance(stmt, BundleDecl):
        text = f"bundle {stmt.name} : [" + ", ".join(stmt.rules) + "]"
        return _with_docs(stmt.docs, indent, text)
    if isinstance(stmt, ContractionDecl):
        return _emit_contraction(stmt, indent)
    if isinstance(stmt, DefineDecl):
        return _emit_define(stmt, indent)
    if isinstance(stmt, ExportDecl):
        exported = _emit_expr(stmt.expr)
        if isinstance(stmt.expr, ExprIdent) and stmt.expr.name in DECLARATION_KEYWORDS:
            # ``export WORD`` would start an exported declaration.
            exported = f"({exported})"
        return _with_docs(stmt.docs, indent, f"export {exported}")
    if isinstance(stmt, DeductionDecl):
        return _emit_deduction(stmt, indent)
    if isinstance(stmt, DeductionSignatureDecl):
        return _emit_deduction_signature(stmt, indent)
    if isinstance(stmt, LexiconDecl):
        return _emit_lexicon_module(stmt, indent)
    if isinstance(stmt, SyntaxDecl):
        return _emit_syntax(stmt, indent)
    if isinstance(stmt, NotationDecl):
        return _emit_notation_decl(stmt, indent)
    if isinstance(stmt, OpenNotationDecl):
        return f"{_pad(indent)}open notation {stmt.target}"
    if isinstance(stmt, JudgmentDecl):
        return _emit_judgment(stmt, indent)
    if isinstance(stmt, TheoryDecl):
        return _emit_theory(stmt, indent)
    if isinstance(stmt, ViewDecl):
        return _emit_view(stmt, indent)
    if isinstance(stmt, ModelDecl):
        return _emit_model(stmt, indent)
    if isinstance(stmt, SemiringDecl):
        return _emit_semiring(stmt, indent)
    if isinstance(stmt, EncoderDecl):
        return _emit_encoder(stmt, indent)
    if isinstance(stmt, DecoderDecl):
        return _emit_decoder(stmt, indent)
    if isinstance(stmt, LossDecl):
        return _emit_loss(stmt, indent)
    if isinstance(stmt, ProgramDecl):
        return _emit_program(stmt, indent)
    if isinstance(stmt, ImportDecl):
        prefix = "export import" if stmt.reexport else "import"
        return _with_docs(stmt.docs, indent, f"{prefix} {_imported(stmt)}")
    if isinstance(stmt, OpenDecl):
        return f"{_pad(indent)}open {stmt.module}{_selection(stmt.items, stmt.hidden)}"
    if isinstance(stmt, HoleDecl):
        return _with_docs(stmt.docs, indent, f"hole {stmt.path} : {stmt.signature}")
    if isinstance(stmt, LinkDecl):
        return _with_docs(stmt.docs, indent, f"link {stmt.hole} = {stmt.module}")
    if isinstance(stmt, ShareDecl):
        return _with_docs(stmt.docs, indent, f"share {stmt.site} with {stmt.target}")
    raise EmitError(f"emit: unknown Statement kind {type(stmt).__name__!r}")


# ---------------------------------------------------------------------------
# QIEC declarations and terms
# ---------------------------------------------------------------------------


def _emit_qiec_index_sort(sort: QiecIndexSort) -> str:
    if isinstance(sort, QiecNatSort):
        return "Nat"
    if isinstance(sort, QiecShapeSort):
        return "Shape" if sort.rank is None else f"Shape[{sort.rank}]"
    if isinstance(sort, QiecContextSort):
        return f"Context[{sort.signature}]"
    if isinstance(sort, QiecUserIndexSort):
        return f"{sort.name}[{', '.join(sort.scopes)}]" if sort.scopes else sort.name
    raise EmitError(f"emit: unknown QIEC index sort {type(sort).__name__!r}")


def _emit_qiec_kind(kind) -> str:
    if isinstance(kind, QiecTypeKind):
        return "Type"
    if isinstance(kind, QiecFiniteKind):
        return "FinSet"
    if isinstance(kind, QiecRowKind):
        return "Row"
    raise EmitError(f"emit: QIEC kind {type(kind).__name__!r} has no surface form")


def _emit_qiec_binder(binder: QiecBinder) -> str:
    if isinstance(binder, QiecTypeBinder):
        return f"{binder.name} : {_emit_qiec_kind(binder.binder_kind)}"
    if isinstance(binder, QiecIndexBinder):
        return f"{binder.name} : {_emit_qiec_index_sort(binder.sort)}"
    if isinstance(binder, QiecEffectBinder):
        return f"{binder.name} : Effect"
    if isinstance(binder, QiecRowPredicate):
        left = _emit_row_operand(binder.left)
        if binder.larger is not None:
            return f"{left} <= {_emit_row_operand(binder.larger)}"
        if binder.right is None or binder.result is None:
            raise EmitError("emit: a row combination needs both parts and a result")
        return (
            f"{left} ++ {_emit_row_operand(binder.right)} ~ "
            f"{_emit_row_operand(binder.result)}"
        )
    raise EmitError(f"emit: unknown QIEC binder {type(binder).__name__!r}")


def _emit_row_operand(row: QiecRecordType) -> str:
    """Emit an operand of a row predicate: a row variable, or a row in braces.

    Parameters
    ----------
    row : QiecRecordType
        The operand.

    Returns
    -------
    str
        ``r`` for a bare row variable, ``{l : T | r}`` otherwise.
    """
    if not row.fields and row.tail is not None:
        return row.tail
    return _emit_qiec_row_type(row)


def _emit_row_entries(fields: tuple[QiecRowField, ...], tail: str | None) -> str:
    """Emit the entries and tail of a row, without its brackets.

    Parameters
    ----------
    fields : tuple[QiecRowField, ...]
        The labelled entries; an entry with no type is a bare label.
    tail : str or None
        The row variable, or None for a closed row.

    Returns
    -------
    str
        ``l : T, m | r``, with `` = EXPR`` after an entry that has a default.
    """
    entries = ", ".join(
        (
            field.label
            if field.type is None
            else f"{field.label} : {_emit_qiec_type(field.type)}"
        )
        + ("" if field.default is None else f" = {_emit_let_expr(field.default)}")
        for field in fields
    )
    if tail is None:
        return entries
    return f"{entries} | {tail}" if entries else f"| {tail}"


def _emit_qiec_row_type(type_expr: QiecRecordType | QiecVariantType) -> str:
    """Emit a record type in braces or a variant type in angle brackets.

    Parameters
    ----------
    type_expr : QiecRecordType or QiecVariantType
        The type.

    Returns
    -------
    str
        Its source.
    """
    entries = _emit_row_entries(type_expr.fields, type_expr.tail)
    if isinstance(type_expr, QiecVariantType):
        return f"<{entries}>"
    return "{" + entries + "}"


def _emit_qiec_telescope(binders: tuple[QiecBinder, ...]) -> str:
    if not binders:
        return ""
    return "[" + ", ".join(_emit_qiec_binder(binder) for binder in binders) + "]"


def _emit_qiec_index_telescope(binders: tuple[QiecIndexBinder, ...]) -> str:
    if not binders:
        return ""
    return "(" + ", ".join(_emit_qiec_binder(binder) for binder in binders) + ")"


_INDEX_INFIX: dict[str, tuple[str, int]] = {"nat_add": ("+", 1), "nat_mul": ("*", 2)}
"""The infix spelling and precedence of each size function: ``nat_add(a, b)``
is written ``a + b`` and ``nat_mul(a, b)`` is ``a * b``, ``*`` binding
tighter, both grouping to the left."""

_INDEX_PREC_ATOM = 3


def _emit_qiec_index(index: QiecIndexExpr, minimum: int = 0) -> str:
    """Emit an index term.

    Parameters
    ----------
    index : QiecIndexExpr
        The term.
    minimum : int
        The least precedence the position admits without parentheses:
        ``_INDEX_PREC_ATOM`` for the extent of ``Fin``, 0 where any term
        stands.

    Returns
    -------
    str
        The term's source, size arithmetic written infix.

    Raises
    ------
    EmitError
        If an application has no arguments or the term is of unknown kind.
    """
    if isinstance(index, QiecIndexName):
        return index.name
    if isinstance(index, QiecIndexLiteral):
        return str(index.value)
    if isinstance(index, QiecIndexApplication):
        if not index.arguments:
            raise EmitError(
                f"emit: QIEC index application {index.constructor!r} has no arguments"
            )
        infix = _INDEX_INFIX.get(index.constructor)
        if infix is not None and len(index.arguments) == 2:
            operator, precedence = infix
            left, right = index.arguments
            text = (
                f"{_emit_qiec_index(left, precedence)} {operator} "
                f"{_emit_qiec_index(right, precedence + 1)}"
            )
            return f"({text})" if precedence < minimum else text
        arguments = ", ".join(_emit_qiec_index(arg) for arg in index.arguments)
        return f"{index.constructor}({arguments})"
    if isinstance(index, QiecShapeIndex):
        return "[" + ", ".join(_emit_qiec_index(dim) for dim in index.dimensions) + "]"
    raise EmitError(f"emit: unknown QIEC index term {type(index).__name__!r}")


_QIEC_TYPE_PREC_FUNCTION = 1
_QIEC_TYPE_PREC_SUM = 2
_QIEC_TYPE_PREC_PRODUCT = 3
_QIEC_TYPE_PREC_ATOM = 4


def _qiec_type_prec(type_expr: QiecStaticArgument) -> int:
    if isinstance(type_expr, QiecFunctionType):
        return _QIEC_TYPE_PREC_FUNCTION
    if isinstance(type_expr, QiecSumType):
        return _QIEC_TYPE_PREC_SUM
    if isinstance(type_expr, QiecProductType):
        return _QIEC_TYPE_PREC_PRODUCT
    return _QIEC_TYPE_PREC_ATOM


def _emit_qiec_type_child(type_expr: QiecStaticArgument, minimum: int) -> str:
    text = _emit_qiec_static_argument(type_expr)
    return f"({text})" if _qiec_type_prec(type_expr) < minimum else text


def _emit_item_slot(slot: ItemSlot) -> str:
    """Render one slot of a deduction's item constructor.

    Parameters
    ----------
    slot : ItemSlot
        A position, item, or data slot.

    Returns
    -------
    str
        ``Nat``, ``Item``, or the data type as an arity entry: a function
        type is parenthesized, a product is one slot.
    """
    if isinstance(slot, DataSlot):
        return _emit_qiec_type_child(slot.type, _QIEC_TYPE_PREC_SUM)
    return "Nat" if isinstance(slot, NatSlot) else "Item"


def _emit_qiec_type(type_expr: QiecTypeExpr) -> str:
    if isinstance(type_expr, QiecTypeHole):
        return f"?{type_expr.name}"
    if isinstance(type_expr, QiecTypeName):
        return type_expr.name
    if isinstance(type_expr, QiecTypeApplication):
        if not type_expr.static_arguments and not type_expr.indices:
            raise EmitError(
                f"emit: QIEC type application {type_expr.constructor!r} "
                "requires a static argument or index"
            )
        head = type_expr.constructor
        if type_expr.static_arguments:
            arguments = ", ".join(
                _emit_qiec_static_argument(argument)
                for argument in type_expr.static_arguments
            )
            head += f"[{arguments}]"
        if type_expr.indices:
            indices = ", ".join(_emit_qiec_index(index) for index in type_expr.indices)
            head += f"({indices})"
        return head
    if isinstance(type_expr, QiecProductType):
        if len(type_expr.components) < 2:
            raise EmitError("emit: QIEC product type requires at least two components")
        # a component that is itself a product was parenthesized, and keeps
        # its parentheses so that it stays one component
        return " * ".join(
            _emit_qiec_type_child(component, _QIEC_TYPE_PREC_PRODUCT + 1)
            for component in type_expr.components
        )
    if isinstance(type_expr, QiecSumType):
        if len(type_expr.summands) < 2:
            raise EmitError("emit: QIEC sum type requires at least two summands")
        return " + ".join(
            _emit_qiec_type_child(summand, _QIEC_TYPE_PREC_SUM + 1)
            for summand in type_expr.summands
        )
    if isinstance(type_expr, QiecRecordType | QiecVariantType):
        return _emit_qiec_row_type(type_expr)
    if isinstance(type_expr, QiecFunctionType):
        parameter = _emit_qiec_type_child(
            type_expr.parameter, _QIEC_TYPE_PREC_FUNCTION + 1
        )
        # A row after a nested arrow would attach to the nearer arrow, so
        # an arrow result is parenthesized whenever either arrow has a row.
        nested = isinstance(type_expr.result, QiecFunctionType) and (
            type_expr.row is not None or type_expr.result.row is not None
        )
        result = (
            f"({_emit_qiec_type(type_expr.result)})"
            if nested
            else _emit_qiec_type_child(type_expr.result, _QIEC_TYPE_PREC_FUNCTION)
        )
        if type_expr.row is None:
            return f"{parameter} -> {result}"
        return f"{parameter} -> {result} {_emit_qiec_row(type_expr.row)}"
    if isinstance(type_expr, QiecFinType):
        return f"Fin {_emit_qiec_index(type_expr.extent, _INDEX_PREC_ATOM)}"
    if isinstance(type_expr, QiecTensorType):
        element = _emit_qiec_type(type_expr.element)
        if not isinstance(type_expr.element, QiecTensorType):
            element = f"({element})"
        axes = ", ".join(_emit_qiec_type(axis) for axis in type_expr.axes)
        return f"{element}[{axes}]"
    raise EmitError(f"emit: unknown QIEC type {type(type_expr).__name__!r}")


def _emit_qiec_effect_ref(effect: QiecEffectRef) -> str:
    if not effect.arguments:
        return effect.name
    arguments = ", ".join(
        _emit_qiec_static_argument(argument) for argument in effect.arguments
    )
    return f"{effect.name}[{arguments}]"


def static_argument_to_source(argument: QiecStaticArgument) -> str:
    """Emit one static argument of an effect or type application.

    Parameters
    ----------
    argument : QiecStaticArgument
        A type, an effect written as type syntax, or an index literal.

    Returns
    -------
    str
        The argument's source form, as the module emitter writes it.
    """
    return _emit_qiec_static_argument(argument)


def _emit_qiec_static_argument(argument: QiecStaticArgument) -> str:
    """Emit one static argument.

    Parameters
    ----------
    argument : QiecStaticArgument
        A type, an effect written as type syntax, or an index literal.

    Returns
    -------
    str
        The argument's source form.
    """
    if isinstance(argument, QiecIndexLiteral):
        return _emit_qiec_index(argument)
    return _emit_qiec_type(argument)


def _emit_qiec_static_arguments(arguments: tuple[QiecStaticArgument, ...]) -> str:
    """Emit a bracketed static argument list, or nothing when empty.

    Parameters
    ----------
    arguments : tuple[QiecStaticArgument, ...]
        The static arguments.

    Returns
    -------
    str
        ``[a, b]`` for a non-empty list, and the empty string otherwise,
        so a caller can concatenate it unconditionally.
    """
    if not arguments:
        return ""
    return (
        "["
        + ", ".join(_emit_qiec_static_argument(argument) for argument in arguments)
        + "]"
    )


def _emit_qiec_row(row: QiecEffectRow) -> str:
    entries = ", ".join(entry.instance for entry in row.entries)
    if row.tail is None:
        if row.lacks:
            raise EmitError("emit: QIEC row lacks constraints require an open tail")
        return f"!{{{entries}}}"
    tail = row.tail
    if row.lacks:
        tail += " lacks " + ", ".join(row.lacks)
    separator = " | " if entries else "| "
    return f"!{{{entries}{separator}{tail}}}"


def _emit_qiec_index_constructor(constructor: QiecIndexConstructor) -> str:
    if not constructor.arguments:
        return constructor.name
    arguments = ", ".join(
        _emit_qiec_index_sort(argument) for argument in constructor.arguments
    )
    return f"{constructor.name}({arguments})"


def _emit_qiec_index_decl(decl: QiecIndexDecl, indent: int) -> str:
    if not decl.constructors:
        raise EmitError(f"emit: index {decl.name!r} has no constructors")
    constructors = " | ".join(
        _emit_qiec_index_constructor(constructor) for constructor in decl.constructors
    )
    return _with_docs(decl.docs, indent, f"index {decl.name} = {constructors}")


def _emit_qiec_index_map_decl(decl: QiecIndexMapDecl, indent: int) -> str:
    if not decl.clauses:
        raise EmitError(f"emit: index map {decl.name!r} has no clauses")
    lines = _doc_lines(decl.docs, indent)
    lines.append(
        f"{_pad(indent)}index map {decl.name} : "
        f"{_emit_qiec_index_sort(decl.source)} -> {_emit_qiec_index_sort(decl.target)}"
    )
    for clause in decl.clauses:
        parameters = f"({', '.join(clause.parameters)})" if clause.parameters else ""
        lines.append(
            f"{_pad(indent + 1)}{clause.constructor}{parameters} => "
            f"{_emit_qiec_index(clause.body)}"
        )
    return "\n".join(lines)


def _emit_qiec_arity(arguments: tuple[QiecTypeExpr, ...], result: QiecTypeExpr) -> str:
    """Emit the arity of a constructor or operation.

    Parameters
    ----------
    arguments : tuple[QiecTypeExpr, ...]
        The argument types, one per argument.
    result : QiecTypeExpr
        The result type.

    Returns
    -------
    str
        ``A, B -> T``, the arguments separated by commas, or ``T`` for a
        constant. An argument that is a function type is parenthesized, as
        is the type of a constant that is one, since the first arrow ends
        the arguments; a product argument ``A * B`` is one argument.
    """
    if not arguments:
        return _emit_qiec_type_child(result, _QIEC_TYPE_PREC_SUM)
    entries = ", ".join(
        _emit_qiec_type_child(argument, _QIEC_TYPE_PREC_SUM) for argument in arguments
    )
    return f"{entries} -> {_emit_qiec_type(result)}"


def _emit_qiec_family_constructor(
    constructor: QiecFamilyConstructor, indent: int
) -> str:
    head = f"{_pad(indent)}constructor {constructor.name}"
    head += _emit_qiec_telescope(constructor.binders)
    return head + " : " + _emit_qiec_arity(constructor.arguments, constructor.result)


def _emit_qiec_family_decl(decl: QiecFamilyDecl, indent: int) -> str:
    if not decl.constructors:
        raise EmitError(f"emit: family {decl.name!r} has no constructors")
    lines = _doc_lines(decl.docs, indent)
    head = f"family {decl.name}{_emit_qiec_telescope(decl.parameters)}"
    head += _emit_qiec_index_telescope(decl.indices)
    head += f" : {_emit_qiec_kind(decl.result_kind)}"
    head += _emit_deriving_clause(decl.deriving)
    lines.append(f"{_pad(indent)}{head}")
    lines.extend(
        _emit_qiec_family_constructor(constructor, indent + 1)
        for constructor in decl.constructors
    )
    return "\n".join(lines)


def _emit_qiec_operation(operation, indent: int) -> str:
    head = f"{_pad(indent)}{operation.name}"
    head += _emit_qiec_telescope(operation.binders)
    return head + " : " + _emit_qiec_arity(operation.arguments, operation.result)


def _emit_qiec_effect_decl(decl: QiecEffectDecl, indent: int) -> str:
    if not decl.operations:
        raise EmitError(f"emit: effect {decl.name!r} has no operations")
    lines = _doc_lines(decl.docs, indent)
    lines.append(
        f"{_pad(indent)}effect {decl.name}{_emit_qiec_telescope(decl.binders)}"
    )
    lines.extend(
        _emit_qiec_operation(operation, indent + 1) for operation in decl.operations
    )
    return "\n".join(lines)


def _emit_qiec_effect_instance_decl(decl: QiecEffectInstanceDecl, indent: int) -> str:
    text = f"instance {decl.name} : {_emit_qiec_effect_ref(decl.effect)}"
    return _with_docs(decl.docs, indent, text)


def _emit_qiec_handler_decl(decl: QiecHandlerDecl, indent: int) -> str:
    if not decl.clauses:
        raise EmitError(f"emit: handler {decl.name!r} has no clauses")
    options = [f"coverage={decl.coverage}"]
    options.append(f"forwards={'unknown' if decl.forwards_unknown else 'none'}")
    if decl.introduced.entries or decl.introduced.tail is not None:
        options.append(f"introduces={_emit_qiec_row(decl.introduced)}")
    options.append(f"implementation={decl.implementation}")
    head = f"handler {decl.name}{_emit_qiec_telescope(decl.binders)}"
    head += f" for {_emit_qiec_effect_ref(decl.effect)}"
    head += f" : {_emit_qiec_type_child(decl.input_type, _QIEC_TYPE_PREC_ATOM)}"
    head += f" -> {_emit_qiec_type(decl.output_type)}"
    if decl.parameters:
        parameters = ", ".join(
            f"{parameter.name} : {_emit_qiec_type(parameter.type_expr)}"
            for parameter in decl.parameters
        )
        head += f" with ({parameters})"
    head += " [" + ", ".join(options) + "]"
    lines = _doc_lines(decl.docs, indent)
    lines.append(f"{_pad(indent)}{head}")
    for clause in decl.clauses:
        lines.extend(_emit_qiec_handler_clause(clause, indent + 1))
    return "\n".join(lines)


def _emit_qiec_handler_clause(clause: QiecHandlerClause, indent: int) -> list[str]:
    """Emit one handler clause, of either shape.

    Parameters
    ----------
    clause : QiecHandlerClause
        The return clause or operation clause to emit.
    indent : int
        Indentation level of the clause header. A body, where present,
        is emitted one level deeper.

    Returns
    -------
    list[str]
        The clause's lines. An operation clause without a body is one
        line; every other form opens an indented block.

    Raises
    ------
    EmitError
        If the clause is of an unknown class.
    """
    pad = _pad(indent)
    if isinstance(clause, QiecHandlerReturnClause):
        binding = clause.binder.name
        if clause.binder.type_expr is not None:
            binding += f" : {_emit_qiec_type(clause.binder.type_expr)}"
        return [
            f"{pad}return {binding} =>",
            *_emit_qiec_computation(clause.body, indent + 1),
        ]
    if not isinstance(clause, QiecHandlerOperationClause):
        raise EmitError(f"emit: unknown QIEC handler clause {type(clause).__name__!r}")
    header = f"{pad}{clause.operation}{_emit_qiec_telescope(clause.binders)}"
    if clause.parameters:
        parameters = ", ".join(
            parameter.name
            if parameter.type_expr is None
            else f"{parameter.name} : {_emit_qiec_type(parameter.type_expr)}"
            for parameter in clause.parameters
        )
        header += f"({parameters})"
    grade: str = clause.grade
    if grade == "interval":
        lower, upper = clause.bounds
        grade = f"[{lower}, {upper}]"
    header += f" resumes {grade}"
    if clause.body is None:
        return [header]
    return [f"{header} =>", *_emit_qiec_computation(clause.body, indent + 1)]


def _emit_qiec_value(value: QiecValue) -> str:
    """Emit a QIEC value: a constructor application or a pure expression.

    Parameters
    ----------
    value : QiecValue
        The value node.

    Returns
    -------
    str
        Canonical source for the value.

    Raises
    ------
    EmitError
        If the node is not a value form.
    """
    if isinstance(value, QiecConstructorValue):
        static = ", ".join(
            _emit_qiec_static_argument(argument) for argument in value.static_arguments
        )
        fields = tuple(_emit_qiec_value(field) for field in value.fields)
        if value.field_names:
            fields = tuple(
                f"{name}={field}" if name else field
                for name, field in zip(value.field_names, fields, strict=True)
            )
        return f"{value.constructor}[{static}](" + ", ".join(fields) + ")"
    if isinstance(value, QiecAnnotatedValue):
        return f"({_emit_qiec_value(value.value)} : {_emit_qiec_type(value.type_expr)})"
    return _emit_let_expr(value)


def _emit_positions(positions: tuple[int, ...]) -> str:
    """Emit the static positions of an injection, as in ``inj[1]``.

    Parameters
    ----------
    positions : tuple[int, ...]
        The positions.

    Returns
    -------
    str
        ``[k, ...]``, or nothing when there are none.
    """
    if not positions:
        return ""
    return "[" + ", ".join(str(position) for position in positions) + "]"


def _emit_qiec_pattern(pattern: QiecPattern) -> str:
    """Emit a pattern.

    Parameters
    ----------
    pattern : QiecPattern
        The pattern.

    Returns
    -------
    str
        Canonical source for the pattern. An or-pattern below the top
        level, and an as-pattern whose inner pattern is an or-pattern,
        are parenthesized, so the emitted text parses to the same tree.

    Raises
    ------
    EmitError
        If the node is not a pattern form.
    """
    if isinstance(pattern, QiecQuotationPattern):
        if "\n" in pattern.source:
            return pattern.source
        return _emit_quotation(pattern.items)
    if isinstance(pattern, QiecWildcardPattern):
        return "_"
    if isinstance(pattern, QiecNamePattern):
        if pattern.type_expr is None:
            return pattern.name
        return f"{pattern.name} : {_emit_qiec_type(pattern.type_expr)}"
    if isinstance(pattern, QiecConstructorPattern):
        text = pattern.constructor
        if pattern.static_binders:
            text += (
                "[" + ", ".join(binder.name for binder in pattern.static_binders) + "]"
            )
        text += _emit_positions(pattern.positions)
        if pattern.arguments or not (pattern.static_binders or pattern.positions):
            text += (
                "("
                + ", ".join(
                    _emit_qiec_nested_pattern(item) for item in pattern.arguments
                )
                + ")"
            )
        return text
    if isinstance(pattern, QiecBinderPattern):
        return f"{' '.join(pattern.binders)}. {_emit_qiec_nested_pattern(pattern.body)}"
    if isinstance(pattern, QiecLiteralPattern):
        return _emit_let_expr(pattern.value)
    if isinstance(pattern, QiecTuplePattern):
        return "(" + ", ".join(_emit_qiec_pattern(item) for item in pattern.items) + ")"
    if isinstance(pattern, QiecRecordPattern):
        items = [
            field.label
            if field.pattern is None
            else f"{field.label} = {_emit_qiec_pattern(field.pattern)}"
            for field in pattern.fields
        ]
        if pattern.open:
            items.append("..")
        return "{" + ", ".join(items) + "}"
    if isinstance(pattern, QiecOrPattern):
        return " | ".join(_emit_qiec_alternative(item) for item in pattern.alternatives)
    if isinstance(pattern, QiecAsPattern):
        inner = _emit_qiec_pattern(pattern.pattern)
        if isinstance(pattern.pattern, QiecOrPattern | QiecAsPattern):
            inner = f"({inner})"
        return f"{inner} as {pattern.name}"
    raise EmitError(f"emit: unknown QIEC pattern {type(pattern).__name__!r}")


def _emit_qiec_alternative(pattern: QiecPattern) -> str:
    """Emit one alternative of an or-pattern.

    Parameters
    ----------
    pattern : QiecPattern
        The alternative.

    Returns
    -------
    str
        The alternative, parenthesized when it is itself an or-pattern or
        an annotated name.
    """
    text = _emit_qiec_pattern(pattern)
    if isinstance(pattern, QiecOrPattern) or (
        isinstance(pattern, QiecNamePattern) and pattern.type_expr is not None
    ):
        return f"({text})"
    return text


def _emit_qiec_nested_pattern(pattern: QiecPattern) -> str:
    """Emit a pattern in an argument or item position.

    Parameters
    ----------
    pattern : QiecPattern
        The pattern.

    Returns
    -------
    str
        The pattern; every form is admitted in these positions as written.
    """
    return _emit_qiec_pattern(pattern)


def _emit_qiec_request(request: QiecEffectRequest) -> str:
    static = ""
    if request.static_arguments:
        static = (
            "["
            + ", ".join(
                _emit_qiec_static_argument(argument)
                for argument in request.static_arguments
            )
            + "]"
        )
    arguments = ", ".join(_emit_qiec_value(arg) for arg in request.arguments)
    return f"{request.instance}.{request.operation}{static}({arguments})"


def _emit_qiec_handler_application(handler: QiecHandlerApplication) -> str:
    head = handler.name
    if handler.static_arguments:
        arguments = ", ".join(
            _emit_qiec_static_argument(argument)
            for argument in handler.static_arguments
        )
        head += f"[{arguments}]"
    if handler.values:
        values = ", ".join(_emit_qiec_value(value) for value in handler.values)
        head += f"({values})"
    return head


def _emit_qiec_computation(computation: QiecComputation, indent: int) -> list[str]:
    pad = _pad(indent)
    if isinstance(computation, QiecWeightedTotal):
        responses = ", ".join(_emit_qiec_value(item) for item in computation.responses)
        return [
            f"{pad}resume [{responses}] "
            f"using ({computation.addition}, {computation.action})"
        ]
    if isinstance(computation, QiecReturnComputation):
        return [f"{pad}return {_emit_qiec_value(computation.value)}"]
    if isinstance(computation, QiecPerformComputation):
        return [f"{pad}perform {_emit_qiec_request(computation.request)}"]
    if isinstance(computation, QiecBindComputation):
        binding = computation.binder.name
        if computation.binder.type_expr is not None:
            binding += f" : {_emit_qiec_type(computation.binder.type_expr)}"
        first = _emit_qiec_inline_computation(computation.first)
        return [
            f"{pad}let {binding} <- {first}",
            *_emit_qiec_computation(computation.then, indent),
        ]
    if isinstance(computation, QiecSequenceComputation):
        first = _emit_qiec_inline_computation(computation.first)
        return [f"{pad}{first}", *_emit_qiec_computation(computation.then, indent)]
    if isinstance(computation, QiecHandleComputation):
        head = _emit_qiec_handler_application(computation.handler)
        return [
            f"{pad}handle {computation.instance} with {head} in",
            *_emit_qiec_computation(computation.body, indent + 1),
        ]
    if isinstance(computation, QiecPatternBinding):
        return [
            f"{pad}let {_emit_qiec_destructuring(computation.pattern)} = "
            f"{_emit_qiec_value(computation.value)}",
            *_emit_qiec_computation(computation.then, indent),
        ]
    if isinstance(computation, QiecPatternBind):
        first = _emit_qiec_inline_computation(computation.first)
        return [
            f"{pad}let {_emit_qiec_destructuring(computation.pattern)} <- {first}",
            *_emit_qiec_computation(computation.then, indent),
        ]
    if isinstance(computation, QiecPureBinding):
        binding = computation.binder.name
        if computation.binder.type_expr is not None:
            binding += f" : {_emit_qiec_type(computation.binder.type_expr)}"
        value = _emit_qiec_value(computation.value)
        return [
            f"{pad}let {binding} = {value}",
            *_emit_qiec_computation(computation.then, indent),
        ]
    if isinstance(computation, QiecCallComputation | QiecResumeComputation):
        return [f"{pad}{_emit_qiec_inline_computation(computation)}"]
    if isinstance(computation, QiecInstanceComputation):
        effect = _emit_qiec_effect_ref(computation.effect)
        return [
            f"{pad}with instance {computation.name} : {effect} in",
            *_emit_qiec_computation(computation.body, indent + 1),
        ]
    if isinstance(computation, QiecIfComputation):
        return [
            f"{pad}if {_emit_qiec_value(computation.condition)} then",
            *_emit_qiec_computation(computation.then, indent + 1),
            f"{pad}else",
            *_emit_qiec_computation(computation.otherwise, indent + 1),
        ]
    if isinstance(computation, QiecCaseComputation):
        head = f"{pad}case {_emit_qiec_value(computation.scrutinee)}"
        if computation.motive is not None:
            motive = "motive"
            if computation.motive.indices:
                motive += " " + _emit_qiec_index_telescope(computation.motive.indices)
            motive += f" => {_emit_qiec_type(computation.motive.result_type)}"
            head += f" {motive}"
        lines = [head]
        for branch in computation.branches:
            lines.extend(_emit_qiec_case_branch(branch, indent + 1))
        return lines
    raise EmitError(f"emit: unknown QIEC computation {type(computation).__name__!r}")


def _emit_qiec_inline_computation(computation: QiecComputation) -> str:
    """Emit a one-line computation.

    Parameters
    ----------
    computation : QiecComputation
        The computation to emit. Only the inline forms are legal here:
        an effect request, a call, or a resumption.

    Returns
    -------
    str
        The emitted line, without indentation.

    Raises
    ------
    EmitError
        If the computation is a block form. A `handle`, `case`, `with
        instance`, or binding opens an indented body and cannot sit on
        the right of a `let ... <-` or at the head of a sequence.
    """
    if isinstance(computation, QiecPerformComputation):
        return f"perform {_emit_qiec_request(computation.request)}"
    if isinstance(computation, QiecCallComputation):
        static = _emit_qiec_static_arguments(computation.static_arguments)
        arguments = ", ".join(
            _emit_qiec_value(argument) for argument in computation.arguments
        )
        return f"{computation.callee}{static}({arguments})"
    if isinstance(computation, QiecResumeComputation):
        value = "" if computation.value is None else _emit_qiec_value(computation.value)
        if not computation.parameters:
            return f"resume({value})"
        parameters = ", ".join(
            _emit_qiec_value(parameter) for parameter in computation.parameters
        )
        return f"resume({value}) with ({parameters})"
    raise EmitError(
        f"emit: {type(computation).__name__!r} is a block computation and "
        f"cannot appear inline; only a request, a call, or a resumption can"
    )


def _emit_qiec_case_branch(branch: QiecCaseBranch, indent: int) -> list[str]:
    head = _emit_qiec_pattern(branch.pattern)
    if branch.guard is not None:
        head += f" if {_emit_qiec_value(branch.guard)}"
    return [
        f"{_pad(indent)}{head} =>",
        *_emit_qiec_computation(branch.body, indent + 1),
    ]


def _emit_qiec_destructuring(pattern: QiecPattern) -> str:
    """Emit the pattern of a destructuring ``let``.

    Parameters
    ----------
    pattern : QiecPattern
        The pattern.

    Returns
    -------
    str
        The pattern, parenthesized unless its form may start a ``let``.
    """
    text = _emit_qiec_pattern(pattern)
    if isinstance(
        pattern,
        QiecWildcardPattern
        | QiecConstructorPattern
        | QiecTuplePattern
        | QiecRecordPattern,
    ):
        return text
    return f"({text})"


def _emit_qiec_pattern_synonym(decl: QiecPatternSynonymDecl, indent: int) -> str:
    """Emit a pattern synonym declaration.

    Parameters
    ----------
    decl : QiecPatternSynonymDecl
        The declaration.
    indent : int
        The indentation level.

    Returns
    -------
    str
        The declaration's source.
    """
    head = f"pattern {decl.name}"
    if decl.static_binders:
        head += "[" + ", ".join(binder.name for binder in decl.static_binders) + "]"
    if decl.parameters:
        head += "(" + ", ".join(decl.parameters) + ")"
    return _with_docs(decl.docs, indent, f"{head} = {_emit_qiec_pattern(decl.pattern)}")


def _emit_qiec_computation_decl(decl: QiecComputationDecl, indent: int) -> str:
    rendered = [
        f"{parameter.name} : {_emit_qiec_type(parameter.type_expr)}"
        for parameter in decl.parameters
    ]
    for binder in sorted(decl.module_parameters, key=lambda item: item.position):
        signature = (
            _emit_deduction_bound(binder.core, binder.semiring)
            if binder.core
            else binder.signature
        )
        text = f"module {binder.name} : {signature}" + "".join(
            _emit_sharing_constraint(item) for item in binder.constraints
        )
        rendered.insert(binder.position, "{" + text + "}" if binder.implicit else text)
    parameters = ", ".join(rendered)
    head = f"define {decl.name}{_emit_qiec_telescope(decl.binders)}"
    head += f"({parameters}) : {_emit_qiec_type(decl.result_type)}"
    head += f" {_emit_qiec_row(decl.effects)} ="
    lines = _doc_lines(decl.docs, indent)
    lines.append(f"{_pad(indent)}{head}")
    lines.extend(_emit_qiec_computation(decl.body, indent + 1))
    if decl.locals:
        lines.append(f"{_pad(indent)}where")
        lines.extend(
            _emit_qiec_computation_decl(local, indent + 1) for local in decl.locals
        )
    return "\n".join(lines)


def _emit_qiec_law_decl(
    decl: QiecDistributionDecl | DistributionSpec | QiecBijectorDecl, indent: int
) -> str:
    """Emit a declared distribution or bijector and its computations.

    Parameters
    ----------
    decl : QiecDistributionDecl, DistributionSpec, or QiecBijectorDecl
        The declaration and its members.
    indent : int
        The indentation level of the declaration.

    Returns
    -------
    str
        The declaration in canonical QVR syntax.
    """
    if isinstance(decl, QiecDistributionDecl | DistributionSpec):
        keyword, result = "distribution", decl.result_type
    else:
        keyword = "bijector"
        result = QiecFunctionType(parameter=decl.domain_type, result=decl.codomain_type)
    parameters = ", ".join(
        f"{p.name} : {_emit_qiec_type(p.type_expr)}" for p in decl.parameters
    )
    head = (
        f"{keyword} {decl.name}{_emit_qiec_telescope(decl.binders)}"
        f"({parameters}){_emit_options(decl.options)} : {_emit_qiec_type(result)}"
    )
    return "\n".join(
        [_with_docs(decl.docs, indent, head)]
        + [
            _emit_statement(member, indent + 1)
            if isinstance(member, QiecComputationSpec)
            else _emit_qiec_computation_decl(member, indent + 1)
            for member in decl.members
        ]
    )


def _emit_deduction_bound(core: str, semiring: DeductionSemiring | None) -> str:
    if semiring is None:
        return f"Deduction extends {core}"
    return f"Deduction{_emit_deduction_semiring(semiring)} extends {core}"


def _emit_signature_expr(signature: SignatureExpr) -> str:
    if signature.core:
        return _emit_deduction_bound(signature.core, signature.semiring)
    return signature.base + "".join(
        _emit_sharing_constraint(item) for item in signature.constraints
    )


def _emit_sharing_constraint(
    item: SignatureConstraint | QiecModuleConstraint,
) -> str:
    """Emit one sharing constraint, with its leading space.

    Parameters
    ----------
    item : SignatureConstraint or QiecModuleConstraint
        A ``with family`` or ``with alphabet`` constraint.

    Returns
    -------
    str
        `` with family T = U`` or `` with alphabet A = B``.

    Raises
    ------
    EmitError
        If the constraint is of neither form.
    """
    if isinstance(item, AlphabetSharing | QiecModuleAlphabetSharing):
        return f" with alphabet {item.name} = {item.alphabet}"
    if isinstance(item, SharingConstraint | QiecModuleSharing):
        return f" with family {item.name} = {_emit_qiec_type(item.type_expr)}"
    raise EmitError(f"emit: unknown sharing constraint {type(item).__name__}")


def _emit_module_expr(expr: ModuleExpr) -> str:
    if isinstance(expr, ModulePath):
        return expr.name
    if isinstance(expr, ModuleApplication):
        arguments = ", ".join(_emit_module_expr(item) for item in expr.arguments)
        return f"{expr.functor}({arguments})"
    if isinstance(expr, ModuleSeal):
        inner = _emit_module_expr(expr.module)
        if isinstance(expr.module, ModuleSeal):
            inner = f"({inner})"
        return f"{inner} :> {_emit_signature_expr(expr.signature)}"
    raise EmitError(f"emit: unknown module expression {type(expr).__name__!r}")


def _emit_module_decl(decl: ModuleDecl, indent: int, prefix: str = "") -> str:
    head = f"{prefix}module {decl.name}"
    if decl.parameters:
        head += (
            "("
            + ", ".join(
                f"{item.name} : {_emit_signature_expr(item.signature)}"
                for item in decl.parameters
            )
            + ")"
        )
    if decl.signature is not None:
        head += (" :> " if decl.sealed else " : ") + _emit_signature_expr(
            decl.signature
        )
    lines = _doc_lines(decl.docs, indent)
    if decl.definition is not None:
        lines.append(f"{_pad(indent)}{head} = {_emit_module_expr(decl.definition)}")
        return "\n".join(lines)
    declared = [test for test in decl.tests if not test.subject]
    if not decl.body and not declared:
        raise EmitError(
            f"emit: module {decl.name!r} has neither a body nor a definition"
        )
    lines.append(f"{_pad(indent)}{head}")
    entries = [
        (getattr(item, "line", 0) or _LAST, _emit_statement(item, indent + 1))
        for item in decl.body
    ]
    entries.extend(
        (test.line or _LAST, _emit_test(test, indent + 1)) for test in declared
    )
    if declared:
        entries.sort(key=lambda entry: entry[0])
    lines.extend(text for _, text in entries)
    return "\n".join(lines)


def _emit_law(law: LawDecl) -> str:
    """A signature's law as its line of source.

    Parameters
    ----------
    law : LawDecl
        The law.

    Returns
    -------
    str
        ``name : lhs = rhs``, with its guard and tolerance.
    """
    text = f"{law.name} : {_emit_let_expr(law.left)} = {_emit_let_expr(law.right)}"
    if law.guard is not None:
        text += f" when {_emit_let_expr(law.guard)}"
    if law.tolerance is not None:
        text += f" within {_emit_let_expr(law.tolerance)}"
    return text


def _emit_module_language(stmt: Statement, indent: int) -> str:
    if isinstance(stmt, SignatureDecl):
        lines = _doc_lines(stmt.docs, indent)
        if stmt.definition is not None:
            lines.append(
                f"{_pad(indent)}signature {stmt.name} = "
                f"{_emit_signature_expr(stmt.definition)}"
            )
            return "\n".join(lines)
        if not stmt.items:
            raise EmitError(f"emit: signature {stmt.name!r} has no items")
        lines.append(f"{_pad(indent)}signature {stmt.name}")
        lines.extend(_emit_statement(item, indent + 1) for item in stmt.items)
        if stmt.equations:
            lines.append(f"{_pad(indent + 1)}equations")
            lines.extend(
                f"{_pad(indent + 2)}{_emit_law(law)}" for law in stmt.equations
            )
        return "\n".join(lines)
    if isinstance(stmt, ModuleDecl):
        return _emit_module_decl(stmt, indent)
    if isinstance(stmt, ImplicitDecl):
        return _emit_module_decl(stmt.declaration, indent, "implicit ")
    if isinstance(stmt, RelationSpec):
        lines = _doc_lines(stmt.docs, indent)
        lines.append(f"{_pad(indent)}relation {stmt.name} [algebra={stmt.algebra}]")
        pad = _pad(indent + 1)
        lines.extend(f"{pad}{tape.direction} {tape.alphabet}" for tape in stmt.tapes)
        if (
            isinstance(stmt.weights, QiecTypeName)
            or stmt.weights.fields
            or stmt.weights.tail is not None
        ):
            lines.append(f"{pad}weights : {_emit_qiec_type(stmt.weights)}")
        return "\n".join(lines)
    if isinstance(stmt, AlphabetSpec):
        decoding = " [decoding=unique]" if stmt.uniquely_decodable else ""
        return _with_docs(stmt.docs, indent, f"alphabet {stmt.name}{decoding}")
    if isinstance(stmt, QiecFamilySpec):
        head = f"family {stmt.name}{_emit_qiec_telescope(stmt.parameters)}"
        head += _emit_qiec_index_telescope(stmt.indices)
        head += f" : {_emit_qiec_kind(stmt.result_kind)}"
        if stmt.definition is not None:
            head += f" = {_emit_qiec_type(stmt.definition)}"
        return _with_docs(stmt.docs, indent, head)
    if isinstance(stmt, QiecComputationSpec):
        parameters = ", ".join(
            f"{parameter.name} : {_emit_qiec_type(parameter.type_expr)}"
            for parameter in stmt.parameters
        )
        return _with_docs(
            stmt.docs,
            indent,
            f"define {stmt.name}{_emit_qiec_telescope(stmt.binders)}({parameters}) : "
            f"{_emit_qiec_type(stmt.result_type)} {_emit_qiec_row(stmt.effects)}",
        )
    if isinstance(stmt, DistributionSpec):
        return _emit_qiec_law_decl(stmt, indent)
    if isinstance(stmt, ProgramSpec):
        head = _emit_program_header(stmt)
        return _with_docs(
            stmt.docs, indent, f"{head} returns {_emit_qiec_type(stmt.result_type)}"
        )
    if isinstance(stmt, ModuleSpec):
        return _with_docs(
            stmt.docs,
            indent,
            f"module {stmt.name} : {_emit_signature_expr(stmt.signature)}",
        )
    if isinstance(stmt, SignatureInclude):
        return f"{_pad(indent)}include {_emit_signature_expr(stmt.signature)}"
    if isinstance(stmt, DeductionSpec):
        return _with_docs(
            stmt.docs,
            indent,
            f"deduction {stmt.name} : {_emit_object_expr(stmt.domain)} -> "
            f"{_emit_object_expr(stmt.codomain)}",
        )
    raise EmitError(f"emit: unknown module-language statement {type(stmt).__name__!r}")


def _selection(items: tuple[str, ...] | None, hidden: tuple[str, ...]) -> str:
    if items is not None:
        return " (" + ", ".join(items) + ")"
    if hidden:
        return " hiding (" + ", ".join(hidden) + ")"
    return ""


def _imported(imported: ImportDecl) -> str:
    text = imported.path
    if imported.alias is not None:
        text += f" as {imported.alias}"
    return text + _selection(imported.items, imported.hidden)


def _with_docs(docs: tuple[str, ...], indent: int, text: str) -> str:
    lines = _doc_lines(docs, indent)
    lines.append(f"{_pad(indent)}{text}")
    return "\n".join(lines)


def _emit_deriving_class(item: DerivingClass) -> str:
    arguments = ", ".join(
        _emit_qiec_static_argument(argument) for argument in item.static_arguments
    )
    morphisms = ", ".join(item.morphisms)
    if not arguments and not morphisms:
        return item.name
    inside = arguments
    if morphisms:
        inside = f"{inside} via {morphisms}" if inside else f"via {morphisms}"
    return f"{item.name}[{inside}]"


def _emit_deriving_clause(classes: tuple[DerivingClass, ...]) -> str:
    if not classes:
        return ""
    return " deriving (" + ", ".join(_emit_deriving_class(c) for c in classes) + ")"


def _emit_meta_statement(
    stmt: MetaDecl | StaticAssertDecl | SpliceDecl | DerivingDecl, indent: int
) -> str:
    if isinstance(stmt, MetaDecl):
        if isinstance(stmt.declaration, ImportDecl):
            imported = stmt.declaration
            return _with_docs(
                imported.docs, indent, f"meta import {_imported(imported)}"
            )
        inner = _emit_statement(stmt.declaration, indent)
        docs = len(stmt.declaration.docs)
        lines = inner.split("\n")
        lines[docs] = f"{_pad(indent)}meta {lines[docs].lstrip()}"
        return "\n".join(lines)
    if isinstance(stmt, StaticAssertDecl):
        return _with_docs(
            stmt.docs, indent, f"static assert {_emit_qiec_value(stmt.condition)}"
        )
    if isinstance(stmt, SpliceDecl):
        arguments = ", ".join(_emit_qiec_value(value) for value in stmt.arguments)
        return (
            f"{_pad(indent)}${stmt.generator}"
            f"{_emit_qiec_static_arguments(stmt.static_arguments)}({arguments})"
        )
    clause = _emit_deriving_clause(stmt.classes).lstrip()
    return _with_docs(stmt.docs, indent, f"{clause} for {stmt.family}")


def _emit_composition(decl: CompositionDecl, indent: int) -> str:
    head = f"composition {decl.name}"
    if decl.level is not None:
        head = f"{head} [level={decl.level}]"
    lines = _doc_lines(decl.docs, indent)
    lines.append(f"{_pad(indent)}{head}")
    for entry in decl.body:
        lines.append(_emit_composition_entry(entry, indent + 1))
    return "\n".join(lines)


def _emit_composition_entry(entry: CompositionRuleEntry, indent: int) -> str:
    key = entry.key
    if entry.params:
        key = f"{key}(" + ", ".join(entry.params) + ")"
    return f"{_pad(indent)}{key} = {_emit_let_expr(entry.body)}"


def _emit_rule(decl: RuleDecl, indent: int) -> str:
    if not decl.variables:
        raise EmitError(f"emit: rule {decl.name!r} requires at least one variable")
    premises = ", ".join(_emit_object_expr(p) for p in decl.premises)
    text = (
        f"rule {decl.name}[" + ", ".join(decl.variables) + "] : "
        f"{premises} |- {_emit_object_expr(decl.conclusion)}"
    )
    return _with_docs(decl.docs, indent, text)


def _emit_schema(decl: SchemaDecl, indent: int) -> str:
    if not decl.parameters:
        raise EmitError(f"emit: schema {decl.name!r} requires at least one parameter")
    params = ", ".join(
        f"{' '.join(p.names)} : {_emit_object_expr(p.type_expr)}"
        for p in decl.parameters
    )
    text = (
        f"schema {decl.name}[{params}] : "
        f"{_emit_object_expr(decl.domain)} -> {_emit_object_expr(decl.codomain)}"
    )
    return _with_docs(decl.docs, indent, text)


def _emit_morphism(decl: MorphismDecl, indent: int) -> str:
    head = (
        f"morphism {_emit_names(decl.names)} : "
        f"{_emit_object_expr(decl.domain)} -> {_emit_object_expr(decl.codomain)}"
        f"{_emit_options(decl.options)}"
    )
    if decl.init_family is not None and decl.init_expr is not None:
        raise EmitError(
            f"emit: morphism {decl.names!r} carries both init_family and init_expr"
        )
    if decl.init_family is not None:
        args = ", ".join(_emit_draw_arg(arg) for arg in decl.init_family.args)
        head = f"{head} ~ {decl.init_family.family}({args})"
    elif decl.init_expr is not None:
        head = f"{head} ~ {_emit_expr(decl.init_expr)}"
    return _with_docs(decl.docs, indent, head)


def _emit_contraction(decl: ContractionDecl, indent: int) -> str:
    if not decl.inputs:
        raise EmitError(f"emit: contraction {decl.name!r} requires at least one input")
    inputs = ", ".join(
        f"{i.name} : {_emit_object_expr(i.input_domain)} -> "
        f"{_emit_object_expr(i.input_codomain)}"
        for i in decl.inputs
    )
    text = (
        f"contraction {decl.name}({inputs}) : "
        f"{_emit_object_expr(decl.domain)} -> {_emit_object_expr(decl.codomain)}"
        f"{_emit_options(decl.options)}"
    )
    return _with_docs(decl.docs, indent, text)


def _emit_define(decl: DefineDecl, indent: int) -> str:
    lines = _doc_lines(decl.docs, indent)
    head = f"{_pad(indent)}define {decl.name} = {_emit_expr(decl.expr)}"
    if decl.where:
        lines.append(f"{head} where")
        for nested in decl.where:
            if not isinstance(nested, DefineDecl):
                raise EmitError(
                    "emit: a define where-block admits only nested defines, "
                    f"got {type(nested).__name__!r}"
                )
            lines.append(_emit_define(nested, indent + 1))
    else:
        lines.append(head)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# deduction
# ---------------------------------------------------------------------------


def _emit_deduction(decl: DeductionDecl, indent: int) -> str:
    if decl.origins or decl.rule_origins or decl.cores:
        raise EmitError(
            f"emit: deduction {decl.name!r} is a composed deduction; emit the "
            "declarations it was composed from"
        )
    if any(entry.weights for entry in decl.lexicon) or any(
        rule.weight_source is not None for rule in decl.rules
    ):
        raise EmitError(
            f"emit: deduction {decl.name!r} is an expanded deduction; emit the "
            "declaration it was expanded from"
        )
    lines = _doc_lines(decl.docs, indent)
    lines.append(
        f"{_pad(indent)}deduction {decl.name}{_emit_deduction_semiring(decl.semiring)} : "
        f"{_emit_object_expr(decl.domain)} -> {_emit_object_expr(decl.codomain)}"
        f"{_emit_options(decl.options)}{_emit_deriving_clause(decl.deriving)}"
    )
    body_start = len(lines)
    pad1 = _pad(indent + 1)
    if decl.refines:
        lines.append(f"{pad1}refines {decl.refines}")
    if decl.sorts:
        lines.append(f"{pad1}sorts")
        lines.extend(_emit_sort_decl(sort, indent + 2) for sort in decl.sorts)
    if decl.atoms:
        lines.append(_emit_atoms(decl, indent + 1))
    lines.extend(_emit_sorted_atoms(decl.sorted_atoms, indent + 1))
    lines.extend(_emit_formers(decl.formers, indent + 1))
    for constructor in decl.item_constructors:
        fields = ", ".join(map(_emit_item_slot, constructor.slots))
        lines.append(
            f"{pad1}constructor {constructor.name} : {fields} -> "
            f"{constructor.result}{_emit_options(constructor.options)}"
        )
    if decl.binders:
        lines.append(f"{pad1}binders " + ", ".join(decl.binders))
    lines.extend(_emit_lexical_declarations(decl, indent + 1))
    if decl.extends:
        lines.append(_emit_extends(decl.extends, indent + 1))
    if decl.lexicons:
        lines.append(
            f"{pad1}lexicon "
            + ", ".join(
                item.name + _emit_weight_mode(item.weights) for item in decl.lexicons
            )
        )
    for rule in decl.rules:
        lines.append(_emit_sequent_rule(rule, indent + 1))
    if decl.instantiations:
        lines.append(_emit_instantiations(decl.instantiations, indent + 1))
    if decl.lexicon:
        lines.append(f"{pad1}lexicon")
        for entry in decl.lexicon:
            lines.append(_emit_lexicon_entry(entry, indent + 2))
    if decl.lexicon_from_file is not None:
        lines.append(
            f"{pad1}lexicon from {_emit_string(decl.lexicon_from_file)}"
            f"{_emit_options(decl.lexicon_from_file_options)}"
        )
    lines.extend(_emit_rule_assertions(decl.assertions, indent + 1))
    if len(lines) == body_start:
        raise EmitError(f"emit: deduction {decl.name!r} has an empty body")
    return "\n".join(lines)


def _emit_sequent_rule(rule: SequentRule, indent: int) -> str:
    premises = ", ".join(_emit_object_expr(p) for p in rule.premises)
    return (
        f"{_pad(indent)}rule {rule.name}{_emit_qiec_telescope(rule.parameters)} : "
        f"{premises + ' ' if premises else ''}|- "
        f"{_emit_object_expr(rule.conclusion)}"
        f"{' when ' + _emit_qiec_value(rule.guard) if rule.guard is not None else ''}"
        f"{_emit_pragma(rule.options)}"
    )


def _emit_schema_constraints(constraints: tuple[SchemaConstraint, ...]) -> str:
    if not constraints:
        return ""
    rendered: list[str] = []
    for constraint in constraints:
        if isinstance(constraint, SchemaCondition):
            rendered.append(_emit_let_expr(constraint.condition))
        elif isinstance(constraint, SchemaMembership):
            domain = (
                constraint.domain
                if constraint.domain
                else "{" + ", ".join(constraint.elements) + "}"
            )
            rendered.append(f"{constraint.parameter} in {domain}")
        else:
            raise EmitError(
                f"emit: unknown schema constraint {type(constraint).__name__!r}"
            )
    return "[" + ", ".join(rendered) + "]"


def _emit_extends(extends: tuple[DeductionExtension, ...], indent: int) -> str:
    return f"{_pad(indent)}extends " + ", ".join(
        item.name
        + _emit_schema_constraints(item.constraints)
        + _emit_weight_mode(item.weights)
        for item in extends
    )


def _emit_weight_mode(weights: str) -> str:
    """An ``extends`` or ``lexicon`` entry's weight mode, empty when unweighted."""
    return "" if weights == "unweighted" else f" {weights}"


def _emit_instantiations(
    instantiations: tuple[RuleInstantiation, ...], indent: int
) -> str:
    rendered = [
        item.schema
        + _emit_schema_constraints(item.constraints)
        + (
            f" where {_emit_let_expr(item.condition)}"
            if item.condition is not None
            else ""
        )
        for item in instantiations
    ]
    return f"{_pad(indent)}rules " + ", ".join(rendered)


def _emit_rule_assertions(
    assertions: tuple[RuleAssertion, ...], indent: int
) -> list[str]:
    """The ``static assert`` lines of a deduction body.

    Parameters
    ----------
    assertions : tuple[RuleAssertion, ...]
        The assertions, in source order.
    indent : int
        The indentation level.

    Returns
    -------
    list[str]
        One statement per assertion.
    """
    return [
        _with_docs(
            item.docs, indent, f"static assert {_emit_qiec_value(item.condition)}"
        )
        for item in assertions
    ]


def _emit_deduction_signature(decl: DeductionSignatureDecl, indent: int) -> str:
    lines = _doc_lines(decl.docs, indent)
    lines.append(
        f"{_pad(indent)}deduction signature {decl.name}"
        f"{_emit_deriving_clause(decl.deriving)}"
    )
    body_start = len(lines)
    pad1 = _pad(indent + 1)
    if decl.sorts:
        lines.append(f"{pad1}sorts")
        lines.extend(_emit_sort_decl(sort, indent + 2) for sort in decl.sorts)
    if decl.atoms:
        lines.append(_emit_atoms(decl, indent + 1))
    lines.extend(_emit_sorted_atoms(decl.sorted_atoms, indent + 1))
    lines.extend(_emit_formers(decl.formers, indent + 1))
    for constructor in decl.item_constructors:
        fields = ", ".join(map(_emit_item_slot, constructor.slots))
        lines.append(
            f"{pad1}constructor {constructor.name} : {fields} -> "
            f"{constructor.result}{_emit_options(constructor.options)}"
        )
    if decl.binders:
        lines.append(f"{pad1}binders " + ", ".join(decl.binders))
    lines.extend(_emit_lexical_declarations(decl, indent + 1))
    if decl.extends:
        lines.append(_emit_extends(decl.extends, indent + 1))
    for rule in decl.rules:
        lines.append(_emit_sequent_rule(rule, indent + 1))
    if decl.instantiations:
        lines.append(_emit_instantiations(decl.instantiations, indent + 1))
    lines.extend(_emit_rule_assertions(decl.assertions, indent + 1))
    if len(lines) == body_start:
        raise EmitError(f"emit: deduction signature {decl.name!r} has an empty body")
    return "\n".join(lines)


def _emit_atoms(decl: DeductionDecl | DeductionSignatureDecl, indent: int) -> str:
    """The ``atoms`` line of a deduction or a signature, featured atoms with features.

    Parameters
    ----------
    decl : DeductionDecl or DeductionSignatureDecl
        The declaration.
    indent : int
        The line's indentation level.

    Returns
    -------
    str
        The line.
    """
    featured = {item.atom: item for item in decl.features}
    return f"{_pad(indent)}atoms " + ", ".join(
        _emit_atom_features(featured[atom]) if atom in featured else atom
        for atom in decl.atoms
    )


def _emit_formers(blocks: tuple[DeductionFormers, ...], indent: int) -> list[str]:
    """Print each block and its clauses in source order."""
    lines: list[str] = []
    for block in blocks:
        lines.append(f"{_pad(indent)}formers {block.sort}")
        for clause in block.clauses:
            lhs = clause.constructor
            if clause.parameters:
                lhs += "(" + ", ".join(clause.parameters) + ")"
            lines.append(f"{_pad(indent + 1)}{lhs} => {_emit_object_expr(clause.body)}")
    return lines


def _emit_sorted_atoms(atoms: tuple[SortedAtom, ...], indent: int) -> list[str]:
    """The ``atoms`` lines of the atoms declared with a sort.

    Parameters
    ----------
    atoms : tuple[SortedAtom, ...]
        The atoms, in declaration order.
    indent : int
        The lines' indentation level.

    Returns
    -------
    list of str
        One line per run of atoms of one sort.
    """
    return [
        f"{_pad(indent)}atoms {', '.join(item.atom for item in run)} : {sort}"
        for sort, run in groupby(atoms, key=lambda item: item.sort)
    ]


def _emit_lexical_declarations(
    decl: DeductionDecl | DeductionSignatureDecl, indent: int
) -> list[str]:
    """The category sets, semantics, templates and lexical rules of a body.

    Parameters
    ----------
    decl : DeductionDecl or DeductionSignatureDecl
        The declaration.
    indent : int
        The lines' indentation level.

    Returns
    -------
    list of str
        One line per category set, template and lexical rule, and the
        ``semantics`` block's lines.
    """
    pad = _pad(indent)
    lines: list[str] = []
    for category_set in decl.category_sets:
        members = ", ".join(_emit_object_expr(m) for m in category_set.members)
        lines.append(f"{pad}categories {category_set.name} = {members}")
    if decl.semantics is not None:
        lines.append(f"{pad}semantics {decl.semantics.judgment}")
        for clause in decl.semantics.clauses:
            lines.append(
                f"{_pad(indent + 1)}{_emit_object_expr(clause.category)} => "
                f"{_emit_object_expr(clause.type_expr)}"
            )
    for template in decl.templates:
        category = _emit_category_schema(template.binders, template.category)
        lines.append(
            f"{pad}template {template.name}({template.parameter}) : {category} = "
            f"{_emit_let_expr(template.lf)}{_emit_pragma(template.options)}"
        )
    for lexical_rule in decl.lexical_rules:
        lines.append(
            f"{pad}lexical rule {lexical_rule.name} : "
            f"{_emit_object_expr(lexical_rule.premise)} |- "
            f"{_emit_object_expr(lexical_rule.conclusion)}"
            f"{_emit_pragma(lexical_rule.options)}"
        )
    return lines


def _emit_lexicon_module(decl: LexiconDecl, indent: int) -> str:
    lines = _doc_lines(decl.docs, indent)
    lines.append(f"{_pad(indent)}lexicon {decl.name} for {decl.signature}")
    if decl.atoms:
        lines.append(f"{_pad(indent + 1)}atoms " + ", ".join(decl.atoms))
    lines.extend(_emit_sorted_atoms(decl.sorted_atoms, indent + 1))
    if not decl.entries and not decl.atoms and not decl.sorted_atoms:
        raise EmitError(f"emit: lexicon {decl.name!r} has an empty body")
    lines.extend(_emit_lexicon_entry(entry, indent + 1) for entry in decl.entries)
    return "\n".join(lines)


def _emit_lexicon_entry(entry: LexiconEntry, indent: int) -> str:
    if not entry.words:
        raise EmitError("emit: lexicon entry with no words")
    words = ", ".join(_emit_string(w) for w in entry.words)
    category = _emit_lexicon_category(entry.category)
    form = f" = {_emit_let_expr(entry.lf)}" if entry.lf is not None else ""
    return f"{_pad(indent)}{words} : {category}{form}{_emit_pragma(entry.options)}"


def _emit_lexicon_category(category: LexiconCategory) -> str:
    if isinstance(category, LexiconCategoryWildcard):
        return "*"
    if isinstance(category, LexiconCategoryRestricted):
        return "{" + ", ".join(category.atoms) + "}"
    if isinstance(category, LexiconCategoryFixed):
        return _emit_object_expr(category.category)
    if isinstance(category, LexiconCategoryPolymorphic):
        return _emit_category_schema(category.binders, category.category)
    raise EmitError(f"emit: unknown LexiconCategory kind {type(category).__name__!r}")


def _emit_category_schema(
    binders: tuple[CategoryBinder, ...], category: ObjectExpr
) -> str:
    if not binders:
        return _emit_object_expr(category)
    bound = ", ".join(f"{b.name} in {b.set_name}" for b in binders)
    return f"∀ {bound}. {_emit_object_expr(category)}"


def _emit_atom_features(item: AtomFeatures) -> str:
    features = ", ".join(
        f"{f.name} : {f.set_name}" if f.name else f.set_name for f in item.features
    )
    return f"{item.atom}[{features}]"


# ---------------------------------------------------------------------------
# syntax
# ---------------------------------------------------------------------------


def _emit_syntax(decl: SyntaxDecl, indent: int) -> str:
    lines = _doc_lines(decl.docs, indent)
    head = f"syntax {decl.name}"
    if decl.params:
        head = f"{head}(" + ", ".join(decl.params) + ")"
    if decl.extends:
        head = f"{head} extends " + ", ".join(decl.extends)
    lines.append(f"{_pad(indent)}{head}")
    body_start = len(lines)
    pad1 = _pad(indent + 1)
    if decl.sorts:
        lines.append(f"{pad1}sorts")
        for sort in decl.sorts:
            lines.append(_emit_sort_decl(sort, indent + 2))
    if decl.constructors:
        lines.append(f"{pad1}constructors")
        for ctor in decl.constructors:
            lines.append(_emit_constructor_decl(ctor, indent + 2))
    if decl.equations or decl.assume_terminating:
        lines.append(f"{pad1}equations{_emit_options(decl.equation_options)}")
        pad2 = _pad(indent + 2)
        for equation in decl.equations:
            relation = "~>" if equation.oriented else "="
            lines.append(
                f"{pad2}{equation.name} : {_emit_object_term(equation.left)} "
                f"{relation} {_emit_object_term(equation.right)}"
            )
        if decl.assume_terminating:
            lines.append(f"{pad2}assume terminating")
    if decl.vertex_kinds:
        lines.append(f"{pad1}vertex_kinds")
        for vk in decl.vertex_kinds:
            lines.append(_emit_vertex_kind_decl(vk, indent + 2))
    if decl.edge_kinds:
        lines.append(f"{pad1}edge_kinds")
        for ek in decl.edge_kinds:
            lines.append(_emit_edge_kind_decl(ek, indent + 2))
    if len(lines) == body_start:
        raise EmitError(f"emit: syntax {decl.name!r} has an empty body")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# notation
# ---------------------------------------------------------------------------


def _emit_notation_items(items: tuple[NotationItem, ...]) -> str:
    """Emit a quotation's token tree, keeping where its tokens touched.

    Parameters
    ----------
    items : tuple[NotationItem, ...]
        The token tree.

    Returns
    -------
    str
        The tokens, separated by a space where the source separated them.
    """
    text = ""
    previous_end: int | None = None
    for item in items:
        if isinstance(item, NotationAtom):
            piece = item.text
        elif isinstance(item, NotationGroup):
            closer = {"(": ")", "[": "]", "{": "}"}[item.opener]
            piece = item.opener + _emit_notation_items(item.items) + closer
        elif isinstance(item, NotationAntiquote):
            if item.value is not None:
                piece = f"$({_emit_let_expr(item.value)})"
            else:
                piece = f"${item.name}"
        else:
            raise EmitError(f"emit: {type(item).__name__} is not a quotation token")
        if text and (previous_end is None or item.start != previous_end):
            text += " "
        text += piece
        previous_end = item.end if item.end else None
    return text


def _emit_quotation(items: tuple[NotationItem, ...]) -> str:
    """Emit ``[| ... |]``.

    Parameters
    ----------
    items : tuple[NotationItem, ...]
        The quotation's token tree.

    Returns
    -------
    str
        The quotation.
    """
    return f"[| {_emit_notation_items(items)} |]"


def _emit_notation_decl(decl: NotationDecl, indent: int) -> str:
    lines = _doc_lines(decl.docs, indent)
    lines.append(f"{_pad(indent)}notation {decl.name} for {decl.syntax}")
    pad1 = _pad(indent + 1)
    for production in decl.productions:
        shape = " ".join(
            _emit_string(item.token) if item.token is not None else str(item.hole)
            for item in production.items
        )
        lines.append(
            f"{pad1}{production.name} : {shape}{_emit_options(production.options)} "
            f"=> {_emit_object_term(production.template)}"
        )
    for relation in decl.relations:
        lines.append(f"{pad1}{relation.left} {relation.relation} {relation.right}")
    return "\n".join(lines)


def _emit_object_term(term: PatternSyntax) -> str:
    """Render a written second-order term.

    Parameters
    ----------
    term : PatternSyntax
        The term as the parser read it.

    Returns
    -------
    str
        Its source text.

    Raises
    ------
    EmitError
        If an abstraction does not have exactly one body.
    """
    if term.kind == "name":
        return term.name
    if term.kind == "leaf":
        if isinstance(term.leaf, str):
            return json.dumps(term.leaf, ensure_ascii=False)
        return str(term.leaf)
    if term.kind == "apply":
        return (
            f"{term.name}(" + ", ".join(_emit_object_term(a) for a in term.args) + ")"
        )
    if term.kind == "instance":
        return (
            f"{term.name}[" + ", ".join(_emit_object_term(a) for a in term.args) + "]"
        )
    if term.kind == "abstract":
        if len(term.args) != 1:
            raise EmitError("emit: an abstraction has exactly one body")
        return " ".join(term.names) + ". " + _emit_object_term(term.args[0])
    entries = ", ".join(
        f"{name} : {_emit_object_term(value)}"
        for name, value in zip(term.names, term.args, strict=True)
    )
    return f"({term.name}, {entries})"


def _emit_judgment(decl: JudgmentDecl, indent: int) -> str:
    """Render a ``judgment`` declaration.

    Parameters
    ----------
    decl : JudgmentDecl
        The declaration.
    indent : int
        Its indentation level.

    Returns
    -------
    str
        Its source text.

    Raises
    ------
    EmitError
        If it has no rules.
    """
    if not decl.rules:
        raise EmitError(f"emit: judgment {decl.name!r} has no rules")
    lines = _doc_lines(decl.docs, indent)
    arguments = ", ".join(
        f"{a.name} : {a.sort}"
        + (f"[{a.argument}]" if a.argument is not None else "")
        + f" {a.mode}"
        for a in decl.arguments
    )
    lines.append(
        f"{_pad(indent)}judgment {decl.name}({arguments}){_emit_options(decl.options)}"
    )
    pad1 = _pad(indent + 1)
    for rule in decl.rules:
        head = f"rule {rule.name}"
        if rule.schematic:
            head += "[" + ", ".join(rule.schematic) + "]"
        premises = ", ".join(_emit_object_term(p) for p in rule.premises)
        body = f"{premises} |- " if premises else "|- "
        lines.append(
            f"{pad1}{head} : {body}{_emit_object_term(rule.conclusion)}"
            f"{_emit_pragma(rule.options)}"
        )
    return "\n".join(lines)


def _emit_theory_expr(expression: TheoryExpr, nested: bool = False) -> str:
    """Render a theory expression.

    Parameters
    ----------
    expression : TheoryExpr
        The expression.
    nested : bool
        Whether it is an operand of a larger expression, where a sum,
        renaming, or hiding is parenthesized.

    Returns
    -------
    str
        Its source text.

    Raises
    ------
    EmitError
        If the expression is of an unknown form.
    """
    if isinstance(expression, TheoryRef):
        return expression.name
    if isinstance(expression, TheoryInstantiation):
        arguments = ", ".join(
            f"{a.parameter} := {a.theory}" + (f" via {a.view}" if a.view else "")
            for a in expression.arguments
        )
        return f"{expression.theory}[{arguments}]"
    if isinstance(expression, TheoryRenaming):
        renames = ", ".join(f"{r.source} => {r.target}" for r in expression.renames)
        text = f"{_emit_theory_expr(expression.theory, True)} renaming ({renames})"
    elif isinstance(expression, TheoryHiding):
        text = (
            f"{_emit_theory_expr(expression.theory, True)} hiding "
            f"({', '.join(expression.names)})"
        )
    elif isinstance(expression, TheorySum):
        text = " + ".join(_emit_theory_expr(s, True) for s in expression.summands)
        if expression.shared:
            text += " over " + ", ".join(expression.shared)
    else:
        raise EmitError(
            f"emit: unknown theory expression {type(expression).__name__!r}"
        )
    return f"({text})" if nested else text


def _emit_theory_binder(binder: TheoryBinderDecl) -> str:
    """Render ``a b : Ob``.

    Parameters
    ----------
    binder : TheoryBinderDecl
        The binder.

    Returns
    -------
    str
        Its source text.
    """
    return f"{' '.join(binder.names)} : {_emit_object_term(binder.sort)}"


def _emit_theory_sort(sort: TheorySortDecl) -> str:
    """Render ``Ob`` or ``Hom(a b : Ob)``.

    Parameters
    ----------
    sort : TheorySortDecl
        The sort.

    Returns
    -------
    str
        Its source text.
    """
    if not sort.parameters:
        return sort.name
    return (
        f"{sort.name}("
        + ", ".join(_emit_theory_binder(b) for b in sort.parameters)
        + ")"
    )


def _emit_theory_input(written: TheoryInputDecl) -> str:
    """Render one input of an operation.

    Parameters
    ----------
    written : TheoryInputDecl
        The input.

    Returns
    -------
    str
        ``S``, ``(x : S)``, or ``{x : S}``.
    """
    sort = _emit_object_term(written.sort)
    if not written.names:
        return sort
    body = f"{' '.join(written.names)} : {sort}"
    return "{" + body + "}" if written.implicit else f"({body})"


def _emit_theory(decl: TheoryDecl, indent: int) -> str:
    """Render a ``theory`` declaration.

    Parameters
    ----------
    decl : TheoryDecl
        The declaration.
    indent : int
        Its indentation level.

    Returns
    -------
    str
        Its source text.
    """
    lines = _doc_lines(decl.docs, indent)
    head = f"theory {decl.name}"
    if decl.parameters:
        head += "[" + ", ".join(f"{p.name} : {p.theory}" for p in decl.parameters) + "]"
    if decl.value is not None:
        head += f" = {_emit_theory_expr(decl.value)}"
    lines.append(f"{_pad(indent)}{head}")
    pad1 = _pad(indent + 1)
    for include in decl.includes:
        lines.append(
            f"{pad1}include {_emit_theory_expr(include.theory)}"
            f"{_emit_options(include.options)}"
        )
    if decl.sorts:
        lines.append(
            f"{pad1}sorts " + ", ".join(_emit_theory_sort(s) for s in decl.sorts)
        )
    if decl.operations:
        lines.append(f"{pad1}operations")
        pad2 = _pad(indent + 2)
        for operation in decl.operations:
            inputs = ", ".join(_emit_theory_input(i) for i in operation.inputs)
            arrow = f"{inputs} -> " if inputs else ""
            lines.append(
                f"{pad2}{operation.name} : {arrow}{_emit_object_term(operation.output)}"
            )
    if decl.equations or decl.assume_terminating:
        lines.append(f"{pad1}equations{_emit_options(decl.equation_options)}")
        pad2 = _pad(indent + 2)
        for equation in decl.equations:
            relation = "~>" if equation.oriented else "="
            lines.append(
                f"{pad2}{equation.name} : {_emit_object_term(equation.left)} "
                f"{relation} {_emit_object_term(equation.right)}"
            )
        if decl.assume_terminating:
            lines.append(f"{pad2}assume terminating")
    return "\n".join(lines)


def _emit_view(decl: ViewDecl, indent: int) -> str:
    """Render a ``view`` declaration.

    Parameters
    ----------
    decl : ViewDecl
        The declaration.
    indent : int
        Its indentation level.

    Returns
    -------
    str
        Its source text.
    """
    lines = _doc_lines(decl.docs, indent)
    lines.append(f"{_pad(indent)}view {decl.name} : {decl.domain} -> {decl.codomain}")
    pad1 = _pad(indent + 1)
    for mapping in decl.mappings:
        lines.append(
            f"{pad1}{_emit_object_term(mapping.source)} => "
            f"{_emit_object_term(mapping.target)}"
        )
    if decl.assumptions:
        lines.append(f"{pad1}assume " + ", ".join(a.equation for a in decl.assumptions))
    return "\n".join(lines)


def _emit_deduction_semiring(parameter: DeductionSemiring | None) -> str:
    """Render the semiring parameter of a deduction header.

    Parameters
    ----------
    parameter : DeductionSemiring or None
        The parameter, ``None`` for a header without one.

    Returns
    -------
    str
        ``[S = I]``, ``[S : T]``, or nothing.
    """
    if parameter is None:
        return ""
    if parameter.instance is not None:
        return f"[{parameter.name} = {parameter.instance}]"
    return f"[{parameter.name} : {parameter.theory}]"


def _emit_semiring(decl: SemiringDecl, indent: int) -> str:
    """Render a ``semiring`` declaration.

    Parameters
    ----------
    decl : SemiringDecl
        The declaration.
    indent : int
        Its indentation level.

    Returns
    -------
    str
        Its source text.
    """
    lines = _doc_lines(decl.docs, indent)
    lines.append(
        f"{_pad(indent)}semiring {decl.name} : {decl.theory} = algebra "
        f"{decl.algebra} on {decl.carrier}"
    )
    if decl.assumptions:
        lines.append(
            f"{_pad(indent + 1)}assume "
            + ", ".join(a.equation for a in decl.assumptions)
        )
    return "\n".join(lines)


def _emit_model(decl: ModelDecl, indent: int) -> str:
    """Render a ``model`` declaration.

    Parameters
    ----------
    decl : ModelDecl
        The declaration.
    indent : int
        Its indentation level.

    Returns
    -------
    str
        Its source text.

    Raises
    ------
    EmitError
        If the declaration is neither interpreted nor constructed.
    """
    lines = _doc_lines(decl.docs, indent)
    if decl.construction is not None:
        lines.append(
            f"{_pad(indent)}model {decl.name} = {decl.construction} {decl.source} "
            f"along {decl.view}"
        )
        return "\n".join(lines)
    if decl.theory is None:
        raise EmitError(
            f"emit: model {decl.name!r} has neither a theory nor a construction"
        )
    lines.append(f"{_pad(indent)}model {decl.name} of {decl.theory}")
    pad1 = _pad(indent + 1)
    for interpretation in decl.interpretations:
        lines.append(f"{pad1}{interpretation.symbol} = {interpretation.value}")
    return "\n".join(lines)


def _emit_sort_decl(sort: SortDecl, indent: int) -> str:
    extended = "" if sort.extends is None else f" extends {sort.extends}"
    return (
        f"{_pad(indent)}{sort.name} : {sort.kind}{extended}"
        f"{_emit_options(sort.options)}"
    )


def _emit_constructor_decl(ctor: ConstructorDecl, indent: int) -> str:
    if ctor.arguments:
        domain = ", ".join(_emit_constructor_argument(a) for a in ctor.arguments)
        return f"{_pad(indent)}{ctor.name} : {domain} -> {ctor.codomain}"
    return f"{_pad(indent)}{ctor.name} : {ctor.codomain}"


def _emit_constructor_argument(argument: ArgumentDecl) -> str:
    if argument.label is not None:
        if argument.binds:
            raise EmitError(
                f"emit: argument {argument.label!r} is labeled and binds variables"
            )
        return f"({argument.label} : {argument.sort})"
    if not argument.binds:
        return argument.sort
    binds = ", ".join(
        f"{v.name} : {v.sort}"
        + (f" : {v.annotation}" if v.annotation is not None else "")
        for v in argument.binds
    )
    return f"({binds}).{argument.sort}"


def _emit_vertex_kind_decl(vk: VertexKindDecl, indent: int) -> str:
    return f"{_pad(indent)}{vk.name} : {vk.kind}{_emit_options(vk.options)}"


def _emit_edge_kind_decl(ek: EdgeKindDecl, indent: int) -> str:
    arrow = "->" if ek.directed else "--"
    return f"{_pad(indent)}{ek.name} : {ek.src} {arrow} {ek.tgt}"


# ---------------------------------------------------------------------------
# encoder / decoder / loss
# ---------------------------------------------------------------------------


def _emit_encoder(decl: EncoderDecl, indent: int) -> str:
    lines = _doc_lines(decl.docs, indent)
    head = f"encoder {decl.name} : {decl.signature}"
    if decl.sig_args:
        head = f"{head}(" + ", ".join(decl.sig_args) + ")"
    lines.append(f"{_pad(indent)}{head}{_emit_options(decl.options)}")
    pad1 = _pad(indent + 1)
    for dim in decl.dims:
        lines.append(f"{pad1}dim {dim.sort} = {dim.dim}")
    if decl.iterations is not None:
        lines.append(f"{pad1}iterations {decl.iterations}")
    for op_rule in decl.op_rules:
        lines.append(_emit_encoder_op_rule(op_rule, indent + 1))
    for init_rule in decl.init_rules:
        lines.append(_emit_encoder_init_rule(init_rule, indent + 1))
    for message_rule in decl.message_rules:
        lines.append(_emit_encoder_message_rule(message_rule, indent + 1))
    for update_rule in decl.update_rules:
        lines.append(_emit_encoder_update_rule(update_rule, indent + 1))
    for var_init in decl.var_inits:
        lines.append(_emit_encoder_var_init(var_init, indent + 1))
    if decl.readout is not None:
        lines.append(f"{pad1}readout |-> {_emit_let_expr(decl.readout)}")
    return "\n".join(lines)


def _emit_encoder_op_rule(rule: EncoderRule, indent: int) -> str:
    head = f"op {rule.op}"
    if rule.args:
        head = f"{head}(" + ", ".join(rule.args) + ")"
    if rule.mode == "recurrent":
        if rule.state_var is None:
            raise EmitError(f"emit: recurrent op {rule.op!r} missing its state var")
        head = f"{head} recurrent {rule.state_var}"
    elif rule.mode == "attention":
        if rule.prefix_var is None:
            raise EmitError(f"emit: attention op {rule.op!r} missing its prefix var")
        head = f"{head} attention {rule.prefix_var}"
    return f"{_pad(indent)}{head} |-> {_emit_let_expr(rule.body)}"


def _emit_encoder_init_rule(rule: EncoderInitRule, indent: int) -> str:
    return f"{_pad(indent)}init {rule.kind}({rule.arg}) |-> {_emit_let_expr(rule.body)}"


def _emit_encoder_message_rule(rule: EncoderMessageRule, indent: int) -> str:
    return (
        f"{_pad(indent)}message [{rule.edge_kind}]({rule.src}, {rule.tgt}) |-> "
        f"{_emit_let_expr(rule.body)}"
    )


def _emit_encoder_update_rule(rule: EncoderUpdateRule, indent: int) -> str:
    return (
        f"{_pad(indent)}update [{rule.vertex_kind}]"
        f"({rule.self_var}, {rule.msgs_var}) |-> {_emit_let_expr(rule.body)}"
    )


def _emit_encoder_var_init(rule: EncoderVarInit, indent: int) -> str:
    head = f"var_init {rule.var_sort}"
    if rule.annot_sort is not None:
        head = f"{head} from {rule.annot_sort}"
        if rule.ty is not None:
            head = f"{head} as {rule.ty}"
    elif rule.ty is not None:
        raise EmitError(
            f"emit: var_init for {rule.var_sort!r} names a ty binding "
            "without an annotation sort"
        )
    return f"{_pad(indent)}{head} |-> {_emit_let_expr(rule.body)}"


def _emit_decoder(decl: DecoderDecl, indent: int) -> str:
    lines = _doc_lines(decl.docs, indent)
    head = f"decoder {decl.name} : {decl.signature}"
    if decl.sig_args:
        head = f"{head}(" + ", ".join(decl.sig_args) + ")"
    lines.append(f"{_pad(indent)}{head}{_emit_options(decl.options)}")
    body_start = len(lines)
    pad1 = _pad(indent + 1)
    for dim in decl.dims:
        lines.append(f"{pad1}dim {dim.sort} = {dim.dim}")
    for keyword, arg, body in (
        ("structure", decl.structure_arg, decl.structure),
        ("primitive", decl.primitive_arg, decl.primitive),
        ("factor", decl.factor_arg, decl.factor),
        ("binder_select", decl.binder_select_arg, decl.binder_select),
    ):
        if body is None:
            continue
        if arg is None:
            raise EmitError(
                f"emit: decoder {decl.name!r} {keyword} rule missing its argument"
            )
        lines.append(f"{pad1}{keyword} ({arg}) |-> {_emit_let_expr(body)}")
    if decl.recursive_default:
        lines.append(f"{pad1}body |-> recursive")
    if len(lines) == body_start:
        raise EmitError(f"emit: decoder {decl.name!r} has an empty body")
    return "\n".join(lines)


def _emit_loss(decl: LossDecl, indent: int) -> str:
    lines = _doc_lines(decl.docs, indent)
    lines.append(f"{_pad(indent)}loss {decl.name}{_emit_options(decl.options)}")
    lines.append(f"{_pad(indent + 1)}{_emit_let_expr(decl.body)}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# program
# ---------------------------------------------------------------------------


def _emit_program_header(decl: ProgramDecl | ProgramSpec) -> str:
    """Emit the header shared by program declarations and specifications.

    Parameters
    ----------
    decl : ProgramDecl or ProgramSpec
        The program declaration or signature item.

    Returns
    -------
    str
        The header before its body or return-type annotation.
    """
    static_parameters = sorted(
        (
            *decl.binders,
            *(p for p in decl.type_params or () if not isinstance(p, ScalarParam)),
        ),
        key=lambda parameter: (parameter.line, parameter.col),
    )
    static = [
        _emit_program_param(parameter)
        if isinstance(parameter, ProgramParam)
        else _emit_qiec_binder(parameter)
        for parameter in static_parameters
    ]
    prefix = "[" + ", ".join(static) + "]" if static else ""
    params = ""
    if decl.params:
        params = "(" + ", ".join(decl.params) + ")"
    elif decl.value_parameters:
        params = (
            "("
            + ", ".join(
                f"{p.name} : {_emit_qiec_type(p.type_expr)}"
                for p in decl.value_parameters
            )
            + ")"
        )
    elif decl.type_params:
        scalars = [
            _emit_program_param(p)
            for p in decl.type_params
            if isinstance(p, ScalarParam)
        ]
        if scalars:
            params = "(" + ", ".join(scalars) + ")"
    return (
        f"program {decl.name}{prefix}{params} : "
        f"{_emit_object_expr(decl.domain)} -> {_emit_object_expr(decl.codomain)}"
        f"{_emit_options(decl.options)}"
    )


def _emit_program(decl: ProgramDecl, indent: int) -> str:
    lines = _doc_lines(decl.docs, indent)
    lines.append(f"{_pad(indent)}{_emit_program_header(decl)}")
    draws = decl.draws
    if decl.return_value is not None:
        # the final let binds the returned value, which `return` writes
        binding = draws[-1] if draws else None
        if not (isinstance(binding, LetStep) and binding.name == RETURNED_VALUE):
            raise EmitError(
                f"emit: program {decl.name!r} returns a value without its final "
                f"binding of {RETURNED_VALUE!r}"
            )
        draws = draws[:-1]
    for step in draws:
        lines.extend(_emit_program_step(step, indent + 1))
    if decl.return_computation is not None:
        lines.extend(_emit_qiec_computation(decl.return_computation, indent + 1))
        return "\n".join(lines)
    returned = ReturnStep(
        vars=() if decl.return_value is not None else decl.return_vars,
        labels=decl.return_labels,
        value=decl.return_value,
    )
    if not returned.vars and returned.value is None:
        raise EmitError(f"emit: program {decl.name!r} has no return step")
    lines.extend(_emit_program_step(returned, indent + 1))
    return "\n".join(lines)


def _emit_program_param(param: ProgramParam) -> str:
    if isinstance(param, ObjectParam):
        return f"{param.name} : {param.universe}"
    if isinstance(param, ScalarParam):
        return f"{param.name} : {param.scalar_kind}"
    if isinstance(param, MorphismParam):
        return (
            f"{param.name} : Mor[{_emit_object_expr(param.domain)}, "
            f"{_emit_object_expr(param.codomain)}]"
        )
    raise EmitError(f"emit: unknown ProgramParam kind {type(param).__name__!r}")


__all__ = ["EmitError", "module_to_source", "static_argument_to_source"]
