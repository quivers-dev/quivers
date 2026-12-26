"""Tree walkers for the typed QIEC surface declarations and terms."""

from __future__ import annotations

from collections.abc import Callable
import re
from typing import Literal, cast

from quivers.dsl.ast_nodes.qiec import (
    DerivingClass,
    OptionType,
    QiecBindComputation,
    QiecBinder,
    QiecCaseBranch,
    QiecCaseComputation,
    QiecIfComputation,
    QiecCaseMotive,
    QiecComputation,
    QiecBijectorDecl,
    QiecComputationDecl,
    QiecDistributionDecl,
    QiecInterpretationClause,
    QiecInterpretationDecl,
    QiecRelationArc,
    QiecRelationComposeDecl,
    QiecRelationBinder,
    QiecRelationDecl,
    QiecRelationDomain,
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
    QiecRelationTape,
    QiecRelationTransformDecl,
    QiecRelationScoreDecl,
    QiecStringGraphDecl,
    QiecStringGraphFactor,
    QiecStringGraphVariable,
    QiecStringGraphScoreDecl,
    QiecAnnotatedValue,
    QiecAsPattern,
    QiecBinderPattern,
    QiecConstructorPattern,
    QiecConstructorValue,
    QiecContextSort,
    QiecEffectBinder,
    QiecEffectDecl,
    QiecEffectInstanceDecl,
    QiecBernoulliCompletionDecl,
    QiecEffectLawDecl,
    QiecCheckpointDerivativeDecl,
    QiecImplicitDerivativeDecl,
    QiecRationalDerivativeDecl,
    QiecSiteEstimatorDecl,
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
    QiecHandlerApplication,
    QiecCallComputation,
    QiecHandlerClause,
    QiecHandlerOperationClause,
    QiecHandlerReturnClause,
    QiecInstanceComputation,
    QiecPureBinding,
    QiecResumeComputation,
    QiecHandlerDecl,
    QiecIndexApplication,
    QiecIndexBinder,
    QiecIndexConstructor,
    QiecIndexDecl,
    QiecIndexExpr,
    QiecIndexLiteral,
    QiecIndexMapClause,
    QiecIndexMapDecl,
    QiecIndexName,
    QiecIndexSort,
    QiecLiteralPattern,
    QiecLocalBinding,
    QiecModuleBinder,
    QiecModuleAlphabetSharing,
    QiecModuleConstraint,
    QiecModuleSharing,
    QiecNamePattern,
    QiecNatSort,
    QiecOrPattern,
    QiecPattern,
    QiecPatternBind,
    QiecPatternBinding,
    QiecPatternSynonymDecl,
    QiecRecordFieldPattern,
    QiecRecordPattern,
    QiecTuplePattern,
    QiecWildcardPattern,
    QiecOperationDecl,
    QiecPerformComputation,
    QiecProductType,
    QiecSumType,
    QiecResumptionGrade,
    QiecReturnComputation,
    QiecRowEntry,
    QiecSequenceComputation,
    QiecShapeIndex,
    QiecShapeSort,
    QiecStaticArgument,
    QiecTypeApplication,
    QiecTypeBinder,
    QiecTypeExpr,
    QiecFiniteKind,
    QiecTypeKind,
    QiecTypeName,
    QiecUserIndexSort,
    QiecValue,
    QiecWeightedTotal,
    QiecValueParameter,
)
from quivers.dsl.ast_nodes._shared import (
    OptionEntry,
    OptionFlag,
    OptionList,
    OptionName,
    OptionNumber,
    OptionString,
)
from quivers.dsl.ast_nodes.holes import LetExprHole, QiecTypeHole
from quivers.dsl.ast_nodes.rows import (
    LetExprCaseBranch,
    LetExprCaseValue,
    LetExprInjection,
    LetExprRecord,
    LetExprRecordField,
    QiecRecordDecl,
    QiecRecordType,
    QiecRowField,
    QiecRowKind,
    QiecRowPredicate,
    QiecVariantType,
)
from quivers.dsl.parser._helpers import _field_text, _required_field
from quivers.dsl.parser.expressions import (
    _QIEC_STATIC_WALKERS,
    _QIEC_VALUE_WALKERS,
    _walk_let_arguments,
    _walk_let_arith,
    _symbol_reference,
)
from quivers.dsl.parser.options import OPTION_VALUE_WALKERS, _walk_option_block
from quivers.dsl.parser._registry import ParseError, _Tree
from quivers.dsl.parser.names import split_request_target
from quivers.dsl.parser.notation import walk_quotation_pattern
from quivers.dsl.parser.semirings import walk_deduction_semiring
from quivers.qiec.names import split_module


_QIEC_STATEMENT_KINDS = frozenset(
    {
        "index_decl",
        "index_map_decl",
        "indexed_family_decl",
        "effect_decl",
        "effect_instance_decl",
        "effect_law_decl",
        "effect_law_owner_decl",
        "scoped_operation_decl",
        "handler_decl",
        "computation_decl",
        "distribution_decl",
        "bijector_decl",
        "typed_hole_decl",
        "record_decl",
        "pattern_synonym_decl",
        "interpretation_decl",
        "relation_decl",
        "relation_compose_decl",
        "relation_transform_decl",
        "score_binding_decl",
        "string_graph_decl",
    }
)


def _walk_qiec_statement(t: _Tree, vid: str):
    """Walk one QIEC declaration selected by the statement dispatcher."""
    kind = t.kind(vid)
    line, col = t.line_col(vid)
    docs = _docs(t, vid)
    if kind == "effect_law_owner_decl":
        return _walk_site_estimators(t, vid, docs, line, col)
    if kind == "index_decl":
        return QiecIndexDecl(
            name=_field_text(t, vid, "name"),
            constructors=tuple(
                _walk_index_constructor(t, child)
                for child in t.fields(vid, "constructors")
            ),
            docs=docs,
            line=line,
            col=col,
        )
    if kind == "index_map_decl":
        return QiecIndexMapDecl(
            name=_field_text(t, vid, "name"),
            source=_walk_user_index_sort(t, _required_field(t, vid, "source")),
            target=_walk_user_index_sort(t, _required_field(t, vid, "target")),
            clauses=tuple(
                _walk_index_map_clause(t, child) for child in t.fields(vid, "clauses")
            ),
            docs=docs,
            line=line,
            col=col,
        )
    if kind == "indexed_family_decl":
        parameters = _walk_telescope_field(t, vid, "parameters")
        indices = _walk_index_telescope_field(t, vid, "indices")
        return QiecFamilyDecl(
            name=_field_text(t, vid, "name"),
            parameters=parameters,
            indices=indices,
            result_kind=_walk_kind(t, _required_field(t, vid, "kind")),
            constructors=tuple(
                _walk_family_constructor(t, child)
                for child in t.fields(vid, "constructors")
            ),
            docs=docs,
            line=line,
            col=col,
            deriving=walk_deriving_field(t, vid),
        )
    if kind == "effect_decl":
        return QiecEffectDecl(
            name=_field_text(t, vid, "name"),
            binders=_walk_telescope_field(t, vid, "binders"),
            operations=tuple(
                _walk_operation(t, child) for child in t.fields(vid, "operations")
            ),
            docs=docs,
            line=line,
            col=col,
        )
    if kind == "effect_instance_decl":
        return QiecEffectInstanceDecl(
            name=_field_text(t, vid, "name"),
            effect=_walk_effect_ref(t, _required_field(t, vid, "effect")),
            docs=docs,
            line=line,
            col=col,
        )
    if kind == "scoped_operation_decl":
        return _walk_scoped_operation(t, vid, docs, line, col)
    if kind == "effect_law_decl":
        return _walk_effect_law(t, vid, docs, line, col)
    if kind == "handler_decl":
        (
            coverage,
            forwards,
            introduced,
            implementation,
            duplicate_options,
        ) = _walk_handler_options(t, t.field(vid, "options"))
        return QiecHandlerDecl(
            name=_field_text(t, vid, "name"),
            binders=_walk_telescope_field(t, vid, "binders"),
            effect=_walk_effect_ref(t, _required_field(t, vid, "effect")),
            input_type=_walk_type(t, _required_field(t, vid, "input")),
            output_type=_walk_type(t, _required_field(t, vid, "output")),
            introduced=introduced,
            coverage=coverage,
            forwards_unknown=forwards,
            implementation=implementation,
            parameters=tuple(
                _walk_value_parameter(t, child) for child in t.fields(vid, "parameters")
            ),
            clauses=tuple(
                _walk_handler_clause(t, child) for child in t.fields(vid, "clauses")
            ),
            duplicate_options=duplicate_options,
            docs=docs,
            line=line,
            col=col,
        )
    if kind == "interpretation_decl":
        clauses = []
        for child in t.fields(vid, "clauses"):
            clause_line, clause_col = t.line_col(child)
            clauses.append(
                QiecInterpretationClause(
                    constructor_kind=cast(
                        Literal["rule", "axiom"],
                        _field_text(t, child, "constructor_kind"),
                    ),
                    constructor=_field_text(t, child, "constructor"),
                    operation=_field_text(t, child, "operation"),
                    line=clause_line,
                    col=clause_col,
                )
            )
        options = t.field(vid, "options")
        return QiecInterpretationDecl(
            name=_field_text(t, vid, "name"),
            deduction=_field_text(t, vid, "deduction"),
            carrier=_walk_type(t, _required_field(t, vid, "carrier")),
            clauses=tuple(clauses),
            options=_walk_option_block(t, options) if options else (),
            docs=docs,
            line=line,
            col=col,
        )
    if kind == "relation_decl":
        return _walk_relation_decl(t, vid, docs, line, col)
    if kind == "relation_compose_decl":
        name = _field_text(t, vid, "name")
        nested: list[QiecRelationComposeDecl | QiecRelationTransformDecl] = []
        left = _relation_operand(t, _required_field(t, vid, "left"), name, nested)
        right = _relation_operand(t, _required_field(t, vid, "right"), name, nested)
        return QiecRelationComposeDecl(
            name=name,
            left=left,
            right=right,
            nested=tuple(nested),
            docs=docs,
            line=line,
            col=col,
        )
    if kind == "relation_transform_decl":
        name = _field_text(t, vid, "name")
        nested = []
        recipe = _relation_recipe(
            t, _required_field(t, vid, "recipe"), name, nested, (line, col)
        )
        return recipe.with_(name=name, nested=tuple(nested), docs=docs)
    if kind == "score_binding_decl":
        name = _field_text(t, vid, "name")
        result_type = _walk_type(t, _required_field(t, vid, "result"))
        relation_operation = t.field(vid, "relation_operation")
        if relation_operation is not None:
            relation = t.field(vid, "relation")
            return QiecRelationScoreDecl(
                name=name,
                result_type=result_type,
                operation=cast(
                    Literal[
                        "pair_weight",
                        "conditional_log_prob",
                        "path_entropy",
                        "expected_path_cost",
                    ],
                    t.text(relation_operation),
                ),
                relation=None if relation is None else t.text(relation),
                docs=docs,
                line=line,
                col=col,
            )
        graph = t.field(vid, "graph")
        return QiecStringGraphScoreDecl(
            name=name,
            result_type=result_type,
            operation=cast(
                Literal["tree_partition", "tree_log_prob"],
                _field_text(t, vid, "graph_operation"),
            ),
            graph=None if graph is None else t.text(graph),
            docs=docs,
            line=line,
            col=col,
        )
    if kind == "string_graph_decl":
        variables = []
        for child in t.fields(vid, "variables"):
            observed = t.field(child, "observed")
            variables.append(
                QiecStringGraphVariable(
                    name=_field_text(t, child, "name"),
                    alphabet=_field_text(t, child, "alphabet"),
                    observed=None
                    if observed is None
                    else tuple(
                        _observed_symbol(t, word)
                        for word in t.fields(observed, "symbols")
                    ),
                )
            )
        return QiecStringGraphDecl(
            name=_field_text(t, vid, "name"),
            variables=tuple(variables),
            factors=tuple(
                QiecStringGraphFactor(
                    relation=_field_text(t, child, "relation"),
                    scope=tuple(t.text(name) for name in t.fields(child, "scope")),
                )
                for child in t.fields(vid, "factors")
            ),
            docs=docs,
            line=line,
            col=col,
        )
    if kind == "computation_decl":
        return QiecComputationDecl(
            name=_field_text(t, vid, "name"),
            binders=_walk_telescope_field(t, vid, "binders"),
            parameters=tuple(
                _walk_value_parameter(t, child)
                for child in t.fields(vid, "parameters")
                if t.kind(child) not in _MODULE_PARAMETER_KINDS
            ),
            result_type=_walk_type(t, _required_field(t, vid, "result")),
            effects=_walk_effect_row(t, _required_field(t, vid, "row")),
            body=_walk_computation(t, _required_field(t, vid, "body")),
            module_parameters=walk_module_binders(t, vid),
            docs=docs,
            line=line,
            col=col,
            locals=tuple(
                cast(QiecComputationDecl, _walk_qiec_statement(t, child))
                for child in t.fields(vid, "locals")
            ),
        )
    if kind in ("distribution_decl", "bijector_decl"):
        parameters = tuple(
            _walk_value_parameter(t, child)
            for child in t.fields(vid, "parameters")
            if t.kind(child) not in _MODULE_PARAMETER_KINDS
        )
        options_vid = t.field(vid, "options")
        options = _walk_option_block(t, options_vid) if options_vid else ()
        members = tuple(
            cast(QiecComputationDecl, _walk_qiec_statement(t, child))
            for child in t.fields(vid, "members")
        )
        if kind == "distribution_decl":
            return QiecDistributionDecl(
                name=_field_text(t, vid, "name"),
                binders=_walk_telescope_field(t, vid, "binders"),
                parameters=parameters,
                result_type=_walk_type(t, _required_field(t, vid, "result")),
                options=options,
                members=members,
                docs=docs,
                line=line,
                col=col,
            )
        arrow = _required_field(t, vid, "type")
        return QiecBijectorDecl(
            name=_field_text(t, vid, "name"),
            binders=_walk_telescope_field(t, vid, "binders"),
            parameters=parameters,
            domain_type=_walk_type(t, _required_field(t, arrow, "parameter")),
            codomain_type=_walk_type(t, _required_field(t, arrow, "result")),
            options=options,
            members=members,
            docs=docs,
            line=line,
            col=col,
        )
    if kind == "typed_hole_decl":
        # A declaration hole is the define whose body returns the hole of
        # the declaration's own name; its row defaults to the empty one.
        name = _hole_name(t, vid)
        row = t.field(vid, "row")
        return QiecComputationDecl(
            name=name,
            binders=_walk_telescope_field(t, vid, "binders"),
            parameters=tuple(
                _walk_value_parameter(t, child)
                for child in t.fields(vid, "parameters")
                if t.kind(child) not in _MODULE_PARAMETER_KINDS
            ),
            result_type=_walk_type(t, _required_field(t, vid, "result")),
            effects=(
                QiecEffectRow(line=line, col=col)
                if row is None
                else _walk_effect_row(t, row)
            ),
            body=QiecReturnComputation(
                value=LetExprHole(name=name, line=line, col=col),
                line=line,
                col=col,
            ),
            module_parameters=walk_module_binders(t, vid),
            docs=docs,
            line=line,
            col=col,
        )
    if kind == "record_decl":
        return QiecRecordDecl(
            name=_field_text(t, vid, "name"),
            binders=_walk_telescope_field(t, vid, "binders"),
            type=cast(QiecRecordType, _walk_type(t, _required_field(t, vid, "type"))),
            docs=docs,
            line=line,
            col=col,
        )
    if kind == "pattern_synonym_decl":
        return QiecPatternSynonymDecl(
            name=_field_text(t, vid, "name"),
            static_binders=_walk_static_binders(t, vid),
            parameters=tuple(t.text(child) for child in t.fields(vid, "parameters")),
            pattern=_walk_pattern(t, _required_field(t, vid, "pattern")),
            docs=docs,
            line=line,
            col=col,
        )
    raise ParseError(f"unexpected QIEC statement kind {kind!r} at {vid}")


def _walk_scoped_operation(
    t: _Tree, vid: str, docs: tuple[str, ...], line: int, col: int
) -> QiecScopedOperationDecl:
    """Read the selected instance, elaborator and closed body row."""
    keys = ("instance", "elaborator", "body_effects")
    options: dict[str, OptionEntry] = {}
    for entry in _walk_option_block(t, _required_field(t, vid, "options")):
        if entry.key not in keys or entry.key in options:
            raise ParseError(
                f"unexpected or duplicate scoped operation option {entry.key!r} "
                f"at line {entry.line}, col {entry.col}"
            )
        options[entry.key] = entry
    if not {"instance", "elaborator"} <= set(options):
        raise ParseError(
            f"scoped operation needs instance and elaborator at line {line}, col {col}"
        )
    instance = options["instance"].value
    elaborator = options["elaborator"].value
    if "body_effects" not in options:
        # Without a static body row, the declaration elaborates every
        # request to the instance: its operations are higher-order.
        if not isinstance(instance, OptionName) or not isinstance(
            elaborator, OptionName
        ):
            raise ParseError(
                f"scoped operation instance and elaborator need names at line {line}, col {col}"
            )
        return QiecScopedOperationDecl(
            name=_field_text(t, vid, "name"),
            instance=instance.value,
            elaborator=elaborator.value,
            body_effects=(),
            docs=docs,
            line=line,
            col=col,
        )
    body = options["body_effects"].value
    if not isinstance(instance, OptionName) or not isinstance(elaborator, OptionName):
        raise ParseError(
            f"scoped operation instance and elaborator need names at line {line}, col {col}"
        )
    if not isinstance(body, OptionList) or not all(
        isinstance(item, OptionName) for item in body.items
    ):
        raise ParseError(
            f"scoped operation body_effects needs an identifier list at line {line}, col {col}"
        )
    instances = tuple(item.value for item in body.items if isinstance(item, OptionName))
    if len(set(instances)) != len(instances):
        raise ParseError(
            f"scoped operation body_effects repeats an instance at line {line}, col {col}"
        )
    return QiecScopedOperationDecl(
        name=_field_text(t, vid, "name"),
        instance=instance.value,
        elaborator=elaborator.value,
        body_effects=instances,
        docs=docs,
        line=line,
        col=col,
    )


def _walk_site_estimators(
    t: _Tree, vid: str, docs: tuple[str, ...], line: int, col: int
) -> QiecSiteEstimatorsDecl:
    """Collect ordered site assignments and their lexical computation owner."""
    rows = []
    for row in t.fields(vid, "estimators"):
        row_line, row_col = t.line_col(row)
        rows.append(
            QiecSiteEstimatorDecl(
                name=_field_text(t, row, "name"),
                site=_field_text(t, row, "site")[1:-1],
                estimator=_field_text(t, row, "method"),
                line=row_line,
                col=row_col,
            )
        )
    return QiecSiteEstimatorsDecl(
        computation=_field_text(t, vid, "owner"),
        estimators=tuple(rows),
        docs=docs,
        line=line,
        col=col,
    )


def _walk_effect_law(
    t: _Tree, vid: str, docs: tuple[str, ...], line: int, col: int
) -> (
    QiecEffectLawDecl
    | QiecBernoulliCompletionDecl
    | QiecHandlerInterchangeDecl
    | QiecCheckpointDerivativeDecl
    | QiecImplicitDerivativeDecl
    | QiecRationalDerivativeDecl
):
    """Read a nominal claim from the shared effect law option block.

    Parameters
    ----------
    t : _Tree
        The indexed parsed source tree.
    vid : str
        The effect law vertex.
    docs : tuple of str
        Doc comments attached to the declaration.
    line, col : int
        The declaration's source location.

    Returns
    -------
    Statement
        The equation, interchange, derivative claim or completion.

    Raises
    ------
    ParseError
        If the options do not describe one valid claim.
    """
    keys = ("instance", "operations", "left", "right")
    derivative_keys = ("primal", "jvp", "vjp")
    completion_keys = ("completion", "sites", "probabilities")
    options: dict[str, OptionEntry] = {}
    for entry in _walk_option_block(t, _required_field(t, vid, "options")):
        if entry.key not in (
            *keys,
            *derivative_keys,
            *completion_keys,
            "handlers",
            "method",
            "assumed",
            "interchange",
            "residual",
            "checkpoint",
        ):
            raise ParseError(
                f"unexpected effect law option {entry.key!r} at line "
                f"{entry.line}, col {entry.col}"
            )
        if entry.key in options:
            raise ParseError(
                f"duplicate effect law option {entry.key!r} at line "
                f"{entry.line}, col {entry.col}"
            )
        options[entry.key] = entry
    assumed = options.pop("assumed", None)
    if assumed is not None:
        if not isinstance(assumed.value, OptionFlag):
            raise ParseError(
                f"effect law option 'assumed' takes no value at line "
                f"{assumed.line}, col {assumed.col}"
            )
        if not (
            set(options) <= {*keys, "handlers", "method"}
            or set(options) == {"interchange"}
        ):
            raise ParseError(
                "only an equation between two computations or an interchange "
                f"may be assumed, at line {assumed.line}, col {assumed.col}"
            )

    def name(key: str) -> str:
        """Read one identifier-valued law option."""
        entry = options[key]
        if not isinstance(entry.value, OptionName):
            raise ParseError(
                f"effect law option {key!r} needs an identifier at line "
                f"{entry.line}, col {entry.col}"
            )
        return entry.value.value

    def names(key: str) -> tuple[str, ...]:
        """Read a nonempty list of distinct names."""
        entry = options[key]
        value = entry.value
        if isinstance(value, OptionList):
            identifiers = tuple(
                item.value for item in value.items if isinstance(item, OptionName)
            )
            if identifiers and len(set(identifiers)) == len(value.items):
                return identifiers
        raise ParseError(
            f"effect law option {key!r} needs a nonempty distinct identifier list at "
            f"line {entry.line}, col {entry.col}"
        )

    if any(key in options for key in completion_keys):
        if set(options) != set(completion_keys):
            raise ParseError(
                "an effect law completion needs only completion, sites, and "
                f"probabilities at line {line}, col {col}"
            )
        sites = options["sites"].value
        probabilities = options["probabilities"].value
        site_items = sites.items if isinstance(sites, OptionList) else ()
        probability_items = (
            probabilities.items if isinstance(probabilities, OptionList) else ()
        )
        if not (
            len(site_items) == 2
            and isinstance(site_items[0], OptionString)
            and isinstance(site_items[1], OptionString)
            and len(probability_items) == 2
            and isinstance(probability_items[0], OptionNumber)
            and isinstance(probability_items[1], OptionNumber)
        ):
            raise ParseError(
                "an effect law completion needs two literal sites and two "
                f"numeric probabilities at line {line}, col {col}"
            )
        return QiecBernoulliCompletionDecl(
            name=_field_text(t, vid, "name"),
            computation=name("completion"),
            sites=(site_items[0].value, site_items[1].value),
            probabilities=(probability_items[0].value, probability_items[1].value),
            docs=docs,
            line=line,
            col=col,
        )

    if "checkpoint" in options:
        if set(options) != {"primal", "checkpoint"}:
            raise ParseError(
                "an effect law checkpoint derivative needs only primal and checkpoint "
                f"at line {line}, col {col}"
            )
        return QiecCheckpointDerivativeDecl(
            name=_field_text(t, vid, "name"),
            primal=name("primal"),
            transition=name("checkpoint"),
            docs=docs,
            line=line,
            col=col,
        )

    if "residual" in options:
        if set(options) != {"primal", "residual"}:
            raise ParseError(
                "an effect law implicit derivative needs only primal and residual "
                f"at line {line}, col {col}"
            )
        return QiecImplicitDerivativeDecl(
            name=_field_text(t, vid, "name"),
            primal=name("primal"),
            residual=name("residual"),
            docs=docs,
            line=line,
            col=col,
        )

    if any(key in options for key in derivative_keys):
        if (
            set(options).difference(derivative_keys)
            or "primal" not in options
            or not ("jvp" in options or "vjp" in options)
        ):
            raise ParseError(
                "an effect law derivative needs primal and at least one of jvp or "
                f"vjp, with no other options, at line {line}, col {col}"
            )
        vjp = None
        if (entry := options.get("vjp")) is not None:
            value = entry.value
            items = value.items if isinstance(value, OptionList) else None
            if items is None or not all(isinstance(item, OptionName) for item in items):
                raise ParseError(
                    "effect law option 'vjp' needs an ordered identifier list "
                    f"at line {entry.line}, col {entry.col}"
                )
            vjp = tuple(item.value for item in items if isinstance(item, OptionName))
        return QiecRationalDerivativeDecl(
            name=_field_text(t, vid, "name"),
            primal=name("primal"),
            jvp=name("jvp") if "jvp" in options else None,
            vjp=vjp,
            docs=docs,
            line=line,
            col=col,
        )

    if "interchange" in options:
        if len(options) != 1:
            raise ParseError(
                f"an effect law interchange takes only its interchange option "
                f"at line {line}, col {col}"
            )
        sides = names("interchange")
        if len(sides) != 2:
            raise ParseError(
                f"an effect law interchange needs exactly two wrapper names "
                f"at line {line}, col {col}"
            )
        return QiecHandlerInterchangeDecl(
            name=_field_text(t, vid, "name"),
            left=sides[0],
            right=sides[1],
            docs=docs,
            line=line,
            col=col,
            assumed=assumed is not None,
        )

    missing = tuple(key for key in keys if key not in options)
    if missing:
        raise ParseError(
            f"missing effect law options {', '.join(missing)} at line {line}, col {col}"
        )

    method = name("method") if "method" in options else "finite"
    if method not in ("finite", "polynomial", "rational"):
        entry = options["method"]
        raise ParseError(
            f"effect law method {method!r} must be finite, polynomial, or rational "
            f"at line {entry.line}, col {entry.col}"
        )
    return QiecEffectLawDecl(
        name=_field_text(t, vid, "name"),
        instance=name("instance"),
        operations=names("operations"),
        left=name("left"),
        right=name("right"),
        handlers=names("handlers") if "handlers" in options else (),
        docs=docs,
        line=line,
        col=col,
        method=cast(Literal["finite", "polynomial", "rational"], method),
        assumed=assumed is not None,
    )


_RELATION_ESCAPE = re.compile(r"\\(.)")


def _relation_string(t: _Tree, vid: str) -> str:
    return _RELATION_ESCAPE.sub(lambda match: match.group(1), t.text(vid)[1:-1])


def _walk_relation_term(t: _Tree, vid: str) -> QiecRelationTerm:
    kind = t.kind(vid)
    if kind == "integer":
        return QiecRelationTerm(form="integer", value=int(t.text(vid)))
    if kind == "string":
        return QiecRelationTerm(form="symbol", name=_relation_string(t, vid))
    if kind == "relation_term_group":
        return _walk_relation_term(t, _required_field(t, vid, "term"))
    if kind in ("relation_offset", "relation_product"):
        a, b = ("base", "offset") if kind == "relation_offset" else ("left", "right")
        operator = _field_text(t, vid, "operator")
        left = _walk_relation_term(t, _required_field(t, vid, a))
        right = _walk_relation_term(t, _required_field(t, vid, b))
        if (
            kind == "relation_offset"
            and left.form == "name"
            and not left.value
            and right.form == "integer"
        ):
            return left.with_(value=-right.value if operator == "-" else right.value)
        return QiecRelationTerm(form="binary", name=operator, arguments=(left, right))
    if kind == "relation_call":
        return QiecRelationTerm(
            form="call",
            name=_field_text(t, vid, "function"),
            arguments=tuple(
                _walk_relation_term(t, child) for child in t.fields(vid, "arguments")
            ),
        )
    if kind == "relation_vector":
        return QiecRelationTerm(
            form="vector",
            arguments=tuple(
                _walk_relation_term(t, child) for child in t.fields(vid, "elements")
            ),
        )
    if kind == "relation_component":
        return QiecRelationTerm(
            form="component",
            name=_field_text(t, vid, "vector"),
            arguments=(_walk_relation_term(t, _required_field(t, vid, "index")),),
        )
    if kind == "relation_label":
        named = [
            child
            for child in t.positional(vid)
            if t.kind(child) in _RELATION_LABEL_KINDS
        ]
        if not named:
            return QiecRelationTerm(form="eps")
        return _walk_relation_term(t, named[0])
    if kind != "identifier":
        raise AssertionError(f"unexpected relation term {kind!r}")
    return QiecRelationTerm(form="name", name=t.text(vid))


_RELATION_LABEL_KINDS = frozenset({"integer", "identifier", "string"})


def _observed_symbol(t: _Tree, vid: str) -> int | str:
    """Read one symbol of a string graph variable's fixed word.

    Parameters
    ----------
    t : _Tree
        The parse.
    vid : str
        The symbol's vertex.

    Returns
    -------
    int or str
        The symbol's index, or its name.
    """
    kind = t.kind(vid)
    if kind == "integer":
        return int(t.text(vid))
    if kind == "string":
        return _relation_string(t, vid)
    return t.text(vid)


def _walk_relation_state(t: _Tree, vid: str) -> QiecRelationStateRef:
    kind = t.kind(vid)
    if kind == "integer":
        return QiecRelationStateRef(number=int(t.text(vid)))
    if kind == "identifier":
        return QiecRelationStateRef(name=t.text(vid))
    return QiecRelationStateRef(
        name=_field_text(t, vid, "name"),
        indices=tuple(
            _walk_relation_term(t, item) for item in t.fields(vid, "indices")
        ),
    )


def _walk_relation_weight(t: _Tree, vid: str) -> QiecRelationWeight:
    kind = t.kind(vid)
    if kind == "signed_number":
        return QiecRelationWeight(constant=t.text(vid).replace(" ", ""))
    if kind == "identifier":
        return QiecRelationWeight(name=t.text(vid))
    return QiecRelationWeight(
        name=_field_text(t, vid, "name"),
        indices=tuple(
            _walk_relation_term(t, item) for item in t.fields(vid, "indices")
        ),
    )


def _walk_relation_binder(t: _Tree, vid: str) -> QiecRelationBinder:
    line, col = t.line_col(vid)
    domain = _required_field(t, vid, "domain")
    if t.kind(domain) == "relation_range":
        low = _field_text(t, domain, "low")
        high = _field_text(t, domain, "high")
        value = QiecRelationDomain(
            low=int(low) if low.isdecimal() else 0,
            high=int(high) if high.isdecimal() else 0,
            lower=None if low.isdecimal() else low,
            upper=None if high.isdecimal() else high,
        )
    elif t.kind(domain) == "relation_vector_domain":
        width = _field_text(t, domain, "extent")
        value = QiecRelationDomain(
            object=_field_text(t, domain, "alphabet"),
            width=int(width) if width.isdecimal() else width,
        )
    else:
        value = QiecRelationDomain(object=t.text(domain))
    return QiecRelationBinder(
        name=_field_text(t, vid, "name"), domain=value, line=line, col=col
    )


def _walk_relation_guard(t: _Tree, vid: str) -> QiecRelationGuard:
    kind = t.kind(vid)
    line, col = t.line_col(vid)
    if kind == "relation_guard_group":
        return _walk_relation_guard(t, _required_field(t, vid, "guard"))
    if kind == "relation_guard_not":
        return QiecRelationGuardNot(
            operand=_walk_relation_guard(t, _required_field(t, vid, "operand"))
        )
    if kind in ("relation_guard_and", "relation_guard_or"):
        sides = (
            _walk_relation_guard(t, _required_field(t, vid, "left")),
            _walk_relation_guard(t, _required_field(t, vid, "right")),
        )
        if kind == "relation_guard_and":
            return QiecRelationGuardAll(left=sides[0], right=sides[1])
        return QiecRelationGuardAny(left=sides[0], right=sides[1])
    if kind == "relation_guard_member":
        return QiecRelationGuardMember(
            element=_walk_relation_term(t, _required_field(t, vid, "element")),
            object=_field_text(t, vid, "set"),
            line=line,
            col=col,
        )
    if kind != "relation_guard_compare":
        raise AssertionError(f"unexpected relation guard {kind!r}")
    return QiecRelationGuardCompare(
        left=_walk_relation_term(t, _required_field(t, vid, "left")),
        right=_walk_relation_term(t, _required_field(t, vid, "right")),
        operator=cast(
            Literal["==", "!=", "<", "<=", ">", ">="],
            _field_text(t, vid, "operator"),
        ),
        line=line,
        col=col,
    )


def _walk_relation_item(t: _Tree, vid: str) -> QiecRelationItem:
    kind = t.kind(vid)
    line, col = t.line_col(vid)
    if kind == "relation_boundary_decl":
        return QiecRelationMark(
            boundary=cast(Literal["initial", "final"], _field_text(t, vid, "boundary")),
            state=_walk_relation_state(t, _required_field(t, vid, "state")),
            weight=_walk_relation_weight(t, _required_field(t, vid, "weight")),
            line=line,
            col=col,
        )
    if kind == "relation_arc_decl":
        return QiecRelationArc(
            source=_walk_relation_state(t, _required_field(t, vid, "source")),
            target=_walk_relation_state(t, _required_field(t, vid, "target")),
            labels=tuple(
                _walk_relation_term(t, label) for label in t.fields(vid, "labels")
            ),
            weight=_walk_relation_weight(t, _required_field(t, vid, "weight")),
            line=line,
            col=col,
        )
    if kind == "relation_state_decl":
        states = t.fields(vid, "states")
        return QiecRelationStates(
            names=tuple(_field_text(t, state, "name") for state in states),
            binders=tuple(
                tuple(
                    _walk_relation_binder(t, binder)
                    for binder in t.fields(state, "binders")
                )
                for state in states
            ),
            line=line,
            col=col,
        )
    if kind == "relation_schema":
        guard = t.field(vid, "guard")
        return QiecRelationSchema(
            binders=tuple(
                _walk_relation_binder(t, binder) for binder in t.fields(vid, "binders")
            ),
            guard=None if guard is None else _walk_relation_guard(t, guard),
            body=tuple(
                _walk_relation_item(t, item) for item in t.fields(vid, "entries")
            ),
            line=line,
            col=col,
        )
    if kind == "relation_table_decl":
        return QiecRelationTable(
            form=cast(Literal["entries", "arcs"], _field_text(t, vid, "form")),
            options=_walk_option_block(t, _required_field(t, vid, "options")),
            line=line,
            col=col,
        )
    raise AssertionError(f"unexpected relation record {kind!r}")


def _walk_relation_tape(t: _Tree, vid: str) -> QiecRelationTape:
    return QiecRelationTape(
        direction=cast(Literal["input", "output"], _field_text(t, vid, "direction")),
        alphabet=_field_text(t, vid, "alphabet"),
    )


def _walk_relation_decl(
    t: _Tree, vid: str, docs: tuple[str, ...], line: int, col: int
) -> QiecRelationDecl:
    template = t.field(vid, "template")
    if template is not None:
        return QiecRelationDecl(
            name=_field_text(t, vid, "name"),
            algebra="markov",
            template=t.text(template),
            actuals=tuple(
                int(t.text(child)) if t.kind(child) == "integer" else t.text(child)
                for child in t.fields(vid, "actuals")
            ),
            docs=docs,
            line=line,
            col=col,
        )
    parameters = []
    for child in t.fields(vid, "parameters"):
        name = _field_text(t, child, "name")
        if _field_text(t, child, "sort") != "Nat" or name in parameters:
            raise ParseError(
                f"line {t.line_col(child)[0]}: relation parameters must be distinct Nat binders, got {name!r}"
            )
        parameters.append(name)
    tapes: list[QiecRelationTape] = []
    body: list[QiecRelationItem] = []
    for child in t.fields(vid, "entries"):
        if t.kind(child) == "relation_tape_decl":
            tapes.append(_walk_relation_tape(t, child))
        else:
            body.append(_walk_relation_item(t, child))
    states = t.field(vid, "states")
    source = t.field(vid, "source")
    pin = t.field(vid, "pin")
    return QiecRelationDecl(
        name=_field_text(t, vid, "name"),
        algebra=cast(Literal["markov", "logprob"], _field_text(t, vid, "algebra")),
        parameters=tuple(parameters),
        n_states=None if states is None else int(t.text(states)),
        tapes=tuple(tapes),
        body=tuple(body),
        source=None if source is None else _relation_string(t, source),
        pin=None if pin is None else t.text(pin),
        docs=docs,
        line=line,
        col=col,
    )


def walk_deriving_clause(t: _Tree, vid: str) -> tuple[DerivingClass, ...]:
    """Walk a ``deriving (...)`` clause into its classes.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The ``deriving_clause`` vertex.

    Returns
    -------
    tuple[DerivingClass, ...]
        The classes in source order, each with its static arguments and the
        names after ``via``.
    """
    classes: list[DerivingClass] = []
    for item in t.fields(vid, "classes"):
        line, col = t.line_col(item)
        classes.append(
            DerivingClass(
                name=_field_text(t, item, "name"),
                static_arguments=_walk_static_arguments(t, item, "arguments"),
                morphisms=tuple(t.text(name) for name in t.fields(item, "morphisms")),
                line=line,
                col=col,
            )
        )
    return tuple(classes)


def walk_deriving_field(t: _Tree, vid: str) -> tuple[DerivingClass, ...]:
    """Walk the optional ``deriving`` field of a declaration header.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The declaration vertex.

    Returns
    -------
    tuple[DerivingClass, ...]
        The header clause's classes, or an empty tuple without a clause.
    """
    clause = t.field(vid, "deriving")
    return () if clause is None else walk_deriving_clause(t, clause)


def _docs(t: _Tree, vid: str) -> tuple[str, ...]:
    group = t.field(vid, "docs")
    if group is None:
        return ()
    result: list[str] = []
    for child in t.positional(group):
        if t.kind(child) != "doc_comment":
            continue
        text = t.text(child)
        body = text[2:] if text.startswith("#!") else text
        result.append((body[1:] if body.startswith(" ") else body).rstrip())
    return tuple(result)


def _walk_kind(t: _Tree, vid: str):
    line, col = t.line_col(vid)
    kind = t.kind(vid)
    if kind == "qiec_type_kind":
        return QiecTypeKind(line=line, col=col)
    if kind == "qiec_finite_kind":
        return QiecFiniteKind(line=line, col=col)
    if kind == "qiec_row_kind":
        return QiecRowKind()
    raise ParseError(f"unexpected QIEC kind {kind!r} at {vid}")


def _walk_index_sort(t: _Tree, vid: str) -> QiecIndexSort:
    kind = t.kind(vid)
    if kind == "qiec_index_sort":
        children = t.positional(vid)
        if len(children) != 1:
            raise ParseError(f"malformed QIEC index sort at {vid}")
        return _walk_index_sort(t, children[0])
    if kind == "qiec_user_index_sort":
        return _walk_user_index_sort(t, vid)
    line, col = t.line_col(vid)
    if kind == "qiec_nat_sort":
        return QiecNatSort(line=line, col=col)
    if kind == "qiec_shape_sort":
        rank_vid = t.field(vid, "rank")
        return QiecShapeSort(
            rank=int(t.text(rank_vid)) if rank_vid is not None else None,
            line=line,
            col=col,
        )
    if kind == "qiec_context_sort":
        return QiecContextSort(
            signature=_field_text(t, vid, "signature"), line=line, col=col
        )
    raise ParseError(f"unexpected QIEC index sort {kind!r} at {vid}")


def _walk_user_index_sort(t: _Tree, vid: str) -> QiecUserIndexSort:
    line, col = t.line_col(vid)
    return QiecUserIndexSort(
        name=_field_text(t, vid, "name"),
        scopes=tuple(t.text(bound) for bound in t.fields(vid, "scope")),
        line=line,
        col=col,
    )


def _walk_index_map_clause(t: _Tree, vid: str) -> QiecIndexMapClause:
    line, col = t.line_col(vid)
    return QiecIndexMapClause(
        constructor=_field_text(t, vid, "constructor"),
        parameters=tuple(t.text(child) for child in t.fields(vid, "parameters")),
        body=_walk_index(t, _required_field(t, vid, "body")),
        line=line,
        col=col,
    )


_INDEX_OPERATORS: dict[str, str] = {"+": "nat_add", "*": "nat_mul"}
"""The size function each infix operator of an index term applies."""


def _walk_index(t: _Tree, vid: str) -> QiecIndexExpr:
    """Walk an index term.

    Infix size arithmetic is the application of the size function it
    spells: ``n + 1`` is ``nat_add(n, 1)`` and ``2 * n`` is
    ``nat_mul(2, n)``, grouped as written, and a parenthesized term is the
    term itself.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        An index-term vertex.

    Returns
    -------
    QiecIndexExpr
        The index expression.

    Raises
    ------
    ParseError
        If the vertex is not an index term.
    """
    line, col = t.line_col(vid)
    kind = t.kind(vid)
    if kind == "qiec_index_name":
        return QiecIndexName(name=_field_text(t, vid, "name"), line=line, col=col)
    if kind == "qiec_index_literal":
        return QiecIndexLiteral(
            value=int(_field_text(t, vid, "value")), line=line, col=col
        )
    if kind == "qiec_index_application":
        return QiecIndexApplication(
            constructor=_field_text(t, vid, "constructor"),
            arguments=tuple(
                _walk_index(t, child) for child in t.fields(vid, "arguments")
            ),
            line=line,
            col=col,
        )
    if kind == "qiec_shape_index":
        return QiecShapeIndex(
            dimensions=tuple(
                _walk_index(t, child) for child in t.fields(vid, "dimensions")
            ),
            line=line,
            col=col,
        )
    if kind == "qiec_index_paren":
        return _walk_index(t, _required_field(t, vid, "term"))
    if kind == "qiec_index_binary":
        operator = t.consts(vid).get("field:op")
        if operator not in _INDEX_OPERATORS:
            raise ParseError(f"unexpected index operator {operator!r} at {vid}")
        return QiecIndexApplication(
            constructor=_INDEX_OPERATORS[operator],
            arguments=(
                _walk_index(t, _required_field(t, vid, "left")),
                _walk_index(t, _required_field(t, vid, "right")),
            ),
            line=line,
            col=col,
        )
    raise ParseError(f"unexpected QIEC index term {kind!r} at {vid}")


def _walk_row_operand(t: _Tree, vid: str) -> QiecRecordType:
    """Walk an operand of a row predicate.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The operand vertex: a name or a row in braces.

    Returns
    -------
    QiecRecordType
        The row in braces, or the row ``{| r}`` of a bare variable ``r``.
    """
    if t.kind(vid) == "qiec_record_type":
        return cast(QiecRecordType, _walk_type(t, vid))
    line, col = t.line_col(vid)
    return QiecRecordType(tail=t.text(vid), line=line, col=col)


def _walk_binder(t: _Tree, vid: str) -> QiecBinder:
    line, col = t.line_col(vid)
    kind = t.kind(vid)
    if kind == "qiec_row_predicate":
        right = t.field(vid, "right")
        result = t.field(vid, "result")
        larger = t.field(vid, "larger")
        return QiecRowPredicate(
            left=_walk_row_operand(t, _required_field(t, vid, "left")),
            right=None if right is None else _walk_row_operand(t, right),
            result=None if result is None else _walk_row_operand(t, result),
            larger=None if larger is None else _walk_row_operand(t, larger),
            line=line,
            col=col,
        )
    name = _field_text(t, vid, "name")
    if kind == "qiec_type_binder":
        return QiecTypeBinder(
            name=name,
            binder_kind=_walk_kind(t, _required_field(t, vid, "kind")),
            line=line,
            col=col,
        )
    if kind == "qiec_index_binder":
        return QiecIndexBinder(
            name=name,
            sort=_walk_index_sort(t, _required_field(t, vid, "sort")),
            line=line,
            col=col,
        )
    if kind == "qiec_effect_binder":
        return QiecEffectBinder(name=name, line=line, col=col)
    raise ParseError(f"unexpected QIEC binder {kind!r} at {vid}")


def _walk_telescope_field(t: _Tree, parent: str, field: str) -> tuple[QiecBinder, ...]:
    telescope = t.field(parent, field)
    if telescope is None:
        return ()
    return tuple(_walk_binder(t, child) for child in t.fields(telescope, "binders"))


def _walk_index_telescope_field(
    t: _Tree, parent: str, field: str
) -> tuple[QiecIndexBinder, ...]:
    telescope = t.field(parent, field)
    if telescope is None:
        return ()
    return tuple(
        cast(QiecIndexBinder, _walk_binder(t, child))
        for child in t.fields(telescope, "binders")
    )


def _walk_static_arguments(
    t: _Tree, parent: str, field: str
) -> tuple[QiecStaticArgument, ...]:
    """Walk the static arguments under a field of a node.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    parent : str
        The node holding the arguments.
    field : str
        The field they sit under.

    Returns
    -------
    tuple[QiecStaticArgument, ...]
        The arguments in order: type syntax, or an index literal.

    Raises
    ------
    ParseError
        If a child under the field is not a static argument wrapper.
    """
    return tuple(
        _walk_static_argument(t, wrapper) for wrapper in t.fields(parent, field)
    )


def _walk_static_argument(t: _Tree, vid: str) -> QiecStaticArgument:
    """Walk one static argument.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        A ``qiec_static_argument`` vertex.

    Returns
    -------
    QiecStaticArgument
        Its type syntax, which may be a product or sum with index-literal
        operands, or its index literal.

    Raises
    ------
    ParseError
        If the vertex is not a static argument wrapper.
    """
    if t.kind(vid) != "qiec_static_argument":
        raise ParseError(f"unexpected static argument wrapper at {vid}")
    return _walk_static_operand(t, _required_field(t, vid, "value"), True)


def _hole_name(t: _Tree, vid: str) -> str:
    """Read the name of a typed hole, which is one identifier segment.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        A ``let_hole``, ``qiec_type_hole``, or ``typed_hole_decl`` vertex.

    Returns
    -------
    str
        The name, without the ``?``. A declaration's hole read through a
        linked view has the declaration's name, module path included.

    Raises
    ------
    ParseError
        If the name in its module is dotted: a hole is named, not qualified.
    """
    name = _field_text(t, vid, "name")
    if "." in split_module(name)[1]:
        line, col = t.line_col(vid)
        raise ParseError(
            f"line {line}, col {col}: hole name {name!r} is qualified; a hole "
            "is named by one identifier, as in ?" + name.replace(".", "_")
        )
    return name


def _walk_hole_value(t: _Tree, vid: str) -> LetExprHole:
    """Walk ``?name`` or ``?name : T``.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The ``let_hole`` vertex.

    Returns
    -------
    LetExprHole
        The hole, with its written goal type if any.
    """
    line, col = t.line_col(vid)
    type_vid = t.field(vid, "type")
    return LetExprHole(
        name=_hole_name(t, vid),
        type_expr=None if type_vid is None else _walk_type(t, type_vid),
        line=line,
        col=col,
    )


_QIEC_TYPE_WALKERS: dict[str, Callable[[_Tree, str], QiecTypeExpr]] = {}
"""Walkers for type forms whose parser modules register them on import,
such as the tensor axis forms of `quivers.dsl.parser.axes`."""


def _walk_option_type(t: _Tree, vid: str) -> OptionType:
    """Walk an option value that is an applied type.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        An ``option_type`` vertex.

    Returns
    -------
    OptionType
        The type application, located at its head.
    """
    line, col = t.line_col(vid)
    return OptionType(
        type=QiecTypeApplication(
            constructor=_field_text(t, vid, "constructor"),
            static_arguments=_walk_static_arguments(t, vid, "arguments"),
            indices=tuple(_walk_index(t, child) for child in t.fields(vid, "indices")),
            line=line,
            col=col,
        )
    )


OPTION_VALUE_WALKERS["option_type"] = _walk_option_type


def _walk_static_operand(t: _Tree, vid: str, static: bool) -> QiecStaticArgument:
    """Walk a static argument, or an operand of a product or sum.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The operand vertex: type syntax or an index literal.
    static : bool
        Whether the operand is part of a static argument, where an index
        literal is the size it denotes.

    Returns
    -------
    QiecStaticArgument
        The type, or the index literal.

    Raises
    ------
    ParseError
        If the operand is an index literal outside a static argument,
        where a type is expected.
    """
    if t.kind(vid) != "qiec_index_literal":
        return _walk_type(t, vid, static=static)
    if not static:
        line, col = t.line_col(vid)
        raise ParseError(
            f"line {line}, col {col}: the integer {t.text(vid)} is a size, but "
            "a type is expected here; a size is an operand of '*' or '+' only "
            "in a static argument such as f[2 * n]"
        )
    return cast(QiecIndexLiteral, _walk_index(t, vid))


def _chain_operands(t: _Tree, vid: str, static: bool) -> tuple[QiecStaticArgument, ...]:
    """Collect the operands of an unparenthesized chain of one former.

    ``A * B * C`` parses as ``(A * B) * C`` with no parenthesis node, and
    has three components; a written parenthesis is a ``qiec_type_paren``
    node, so ``(A * B) * C`` has two, the first a product. The same holds
    for ``+``.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        A ``qiec_product_type`` or ``qiec_sum_type`` vertex.
    static : bool
        Whether the chain is part of a static argument.

    Returns
    -------
    tuple[QiecStaticArgument, ...]
        The operands, in written order.
    """
    kind = t.kind(vid)
    operands: list[QiecStaticArgument] = []
    for side in ("left", "right"):
        operand = _required_field(t, vid, side)
        if t.kind(operand) == kind:
            operands.extend(_chain_operands(t, operand, static))
        else:
            operands.append(_walk_static_operand(t, operand, static))
    return tuple(operands)


def _walk_type(t: _Tree, vid: str, *, static: bool = False) -> QiecTypeExpr:
    """Walk type syntax.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        A type vertex.
    static : bool
        Whether the type is part of a static argument, where an operand of
        a product or sum may be an index literal.

    Returns
    -------
    QiecTypeExpr
        The type expression.

    Raises
    ------
    ParseError
        If the vertex is not type syntax, or an index literal stands where
        a type is expected.
    """
    line, col = t.line_col(vid)
    kind = t.kind(vid)
    registered = _QIEC_TYPE_WALKERS.get(kind)
    if registered is not None:
        return registered(t, vid)
    if kind == "qiec_type_hole":
        return QiecTypeHole(name=_hole_name(t, vid), line=line, col=col)
    if kind == "qiec_type_paren":
        return _walk_type(t, _required_field(t, vid, "type"), static=static)
    if kind == "qiec_type_name":
        return QiecTypeName(name=_field_text(t, vid, "name"), line=line, col=col)
    if kind == "qiec_type_application":
        return QiecTypeApplication(
            constructor=_field_text(t, vid, "constructor"),
            static_arguments=_walk_static_arguments(t, vid, "arguments"),
            indices=tuple(_walk_index(t, child) for child in t.fields(vid, "indices")),
            line=line,
            col=col,
        )
    if kind == "qiec_product_type":
        return QiecProductType(
            components=_chain_operands(t, vid, static), line=line, col=col
        )
    if kind == "qiec_sum_type":
        return QiecSumType(summands=_chain_operands(t, vid, static), line=line, col=col)
    if kind == "qiec_function_type":
        return QiecFunctionType(
            parameter=_walk_type(t, _required_field(t, vid, "parameter")),
            result=_walk_type(t, _required_field(t, vid, "result")),
            line=line,
            col=col,
        )
    if kind == "qiec_effectful_function_type":
        function = _walk_type(t, _required_field(t, vid, "function"))
        if not isinstance(function, QiecFunctionType):
            raise ParseError(f"an effect row follows a non-function type at {vid}")
        return function.with_(
            row=_walk_effect_row(t, _required_field(t, vid, "row")),
            line=line,
            col=col,
        )
    if kind in ("qiec_record_type", "qiec_variant_type"):
        fields = tuple(
            QiecRowField(
                label=_field_text(t, child, "label"),
                type=(
                    None
                    if (field_type := t.field(child, "type")) is None
                    else _walk_type(t, field_type)
                ),
                default=(
                    None
                    if (default := t.field(child, "default")) is None
                    else _walk_let_arith(t, default)
                ),
                line=t.line_col(child)[0],
                col=t.line_col(child)[1],
            )
            for child in t.fields(vid, "fields")
        )
        tail_vid = t.field(vid, "tail")
        tail = None if tail_vid is None else t.text(tail_vid)
        if kind == "qiec_record_type":
            return QiecRecordType(fields=fields, tail=tail, line=line, col=col)
        return QiecVariantType(fields=fields, tail=tail, line=line, col=col)
    raise ParseError(f"unexpected QIEC type expression {kind!r} at {vid}")


def _walk_effect_ref(t: _Tree, vid: str) -> QiecEffectRef:
    line, col = t.line_col(vid)
    return QiecEffectRef(
        name=_field_text(t, vid, "name"),
        arguments=_walk_static_arguments(t, vid, "arguments"),
        line=line,
        col=col,
    )


def _walk_effect_row(t: _Tree, vid: str) -> QiecEffectRow:
    if t.kind(vid) == "qiec_effect_row":
        return _walk_effect_row(t, _required_field(t, vid, "row"))
    if t.kind(vid) != "qiec_effect_row_literal":
        raise ParseError(f"unexpected QIEC effect row at {vid}")
    line, col = t.line_col(vid)
    entries = tuple(
        QiecRowEntry(
            instance=_field_text(t, child, "name"),
            line=t.line_col(child)[0],
            col=t.line_col(child)[1],
        )
        for child in t.fields(vid, "entries")
    )
    tail_vid = t.field(vid, "tail")
    return QiecEffectRow(
        entries=entries,
        tail=t.text(tail_vid) if tail_vid is not None else None,
        lacks=tuple(t.text(child) for child in t.fields(vid, "lacks")),
        line=line,
        col=col,
    )


def _walk_index_constructor(t: _Tree, vid: str) -> QiecIndexConstructor:
    line, col = t.line_col(vid)
    return QiecIndexConstructor(
        name=_field_text(t, vid, "name"),
        arguments=tuple(
            _walk_index_sort(t, child) for child in t.fields(vid, "arguments")
        ),
        line=line,
        col=col,
    )


def _walk_family_constructor(t: _Tree, vid: str) -> QiecFamilyConstructor:
    line, col = t.line_col(vid)
    return QiecFamilyConstructor(
        name=_field_text(t, vid, "name"),
        binders=_walk_telescope_field(t, vid, "binders"),
        arguments=tuple(_walk_type(t, child) for child in t.fields(vid, "arguments")),
        result=_walk_type(t, _required_field(t, vid, "result")),
        line=line,
        col=col,
    )


def _walk_operation(t: _Tree, vid: str) -> QiecOperationDecl:
    line, col = t.line_col(vid)
    return QiecOperationDecl(
        name=_field_text(t, vid, "name"),
        binders=_walk_telescope_field(t, vid, "binders"),
        arguments=tuple(_walk_type(t, child) for child in t.fields(vid, "arguments")),
        result=_walk_type(t, _required_field(t, vid, "result")),
        line=line,
        col=col,
    )


def _walk_handler_options(
    t: _Tree, vid: str | None
) -> tuple[str, bool, QiecEffectRow, str, tuple[str, ...]]:
    """Read a handler's bracketed option list.

    Parameters
    ----------
    t : _Tree
        The parsed tree.
    vid : str or None
        Vertex of the option list, or None when the declaration carries
        none, in which case every option takes its default.

    Returns
    -------
    tuple[str, bool, QiecEffectRow, str, tuple[str, ...]]
        Coverage, whether unknown operations are forwarded, the
        introduced row, the implementation, and the names of any options
        given more than once. Duplicates are reported rather than
        rejected here, so the caller can raise one diagnostic carrying
        the declaration's position.
    """
    coverage = "total"
    forwards_unknown = False
    introduced = QiecEffectRow()
    implementation = "authored"
    if vid is None:
        return coverage, forwards_unknown, introduced, implementation, ()
    seen: set[str] = set()
    duplicates: list[str] = []
    for entry in t.fields(vid, "entries"):
        constants = t.consts(entry)
        if value := constants.get("field:coverage"):
            if "coverage" in seen and "coverage" not in duplicates:
                duplicates.append("coverage")
            seen.add("coverage")
            coverage = value
        if value := constants.get("field:forwards"):
            if "forwards" in seen and "forwards" not in duplicates:
                duplicates.append("forwards")
            seen.add("forwards")
            forwards_unknown = value == "unknown"
        introduced_vid = t.field(entry, "introduced")
        if introduced_vid is not None:
            if "introduces" in seen and "introduces" not in duplicates:
                duplicates.append("introduces")
            seen.add("introduces")
            introduced = _walk_effect_row(t, introduced_vid)
        if value := constants.get("field:implementation"):
            if "implementation" in seen and "implementation" not in duplicates:
                duplicates.append("implementation")
            seen.add("implementation")
            implementation = value
    return coverage, forwards_unknown, introduced, implementation, tuple(duplicates)


def _walk_handler_clause(t: _Tree, vid: str) -> QiecHandlerClause:
    """Walk one handler clause, of either shape.

    Parameters
    ----------
    t : _Tree
        The parsed tree.
    vid : str
        Vertex of the clause.

    Returns
    -------
    QiecHandlerClause
        A return clause or an operation clause. An operation clause
        without a body is a signature, which the checker admits only for
        a handler declared `implementation=foreign`.

    Raises
    ------
    ParseError
        If the clause is of an unknown kind or its grade cannot be read.
    """
    line, col = t.line_col(vid)
    kind = t.kind(vid)
    if kind == "qiec_handler_return_clause":
        return QiecHandlerReturnClause(
            binder=_walk_local(t, _required_field(t, vid, "binder")),
            body=_walk_computation(t, _required_field(t, vid, "body")),
            line=line,
            col=col,
        )
    if kind != "qiec_handler_operation_clause":
        raise ParseError(f"unexpected QIEC handler clause {kind!r} at {vid}")
    grade_vid = _required_field(t, vid, "grade")
    grade: QiecResumptionGrade
    bounds: tuple[int, ...] = ()
    if t.kind(grade_vid) == "qiec_resumption_interval":
        grade = "interval"
        try:
            bounds = (
                int(_field_text(t, grade_vid, "lower")),
                int(_field_text(t, grade_vid, "upper")),
            )
        except ValueError as error:
            raise ParseError("resumption interval needs two integer bounds") from error
    else:
        token = t.text(grade_vid)
        if token not in {"0", "aff", "1", "omega"}:
            raise ParseError(f"unknown resumption grade {token!r} at {vid}")
        grade = cast(QiecResumptionGrade, token)
    body_vid = t.field(vid, "body")
    parameters = tuple(_walk_local(t, child) for child in t.fields(vid, "parameters"))
    if body_vid is None:
        body = None
    elif t.kind(body_vid) == "qiec_weighted_total":
        body = _walk_weighted_total(t, body_vid, parameters)
    else:
        body = _walk_computation(t, body_vid)
    return QiecHandlerOperationClause(
        operation=_field_text(t, vid, "operation"),
        grade=grade,
        bounds=bounds,
        binders=_walk_telescope_field(t, vid, "binders"),
        parameters=parameters,
        body=body,
        line=line,
        col=col,
    )


def _walk_weighted_total(
    t: _Tree, vid: str, parameters: tuple[QiecLocalBinding, ...]
) -> QiecWeightedTotal:
    """Elaborate a whole-clause resumption list in parameter order."""
    weights = tuple(parameter.name for parameter in parameters)
    responses = tuple(_walk_value(t, child) for child in t.fields(vid, "responses"))
    index = "_total_index"
    while index in weights:
        index = "_" + index
    line, col = t.line_col(vid)
    return QiecWeightedTotal(
        index=index,
        count=len(responses),
        weights=weights,
        weight_index=index,
        responses=responses,
        response_index=index,
        addition=_field_text(t, vid, "addition"),
        action=_field_text(t, vid, "action"),
        addition_col=t.line_col(_required_field(t, vid, "addition"))[1],
        action_col=t.line_col(_required_field(t, vid, "action"))[1],
        line=line,
        col=col,
    )


_MODULE_PARAMETER_KINDS = frozenset(
    {"qiec_module_parameter", "qiec_implicit_module_parameter"}
)


def _walk_module_constraint(t: _Tree, vid: str) -> QiecModuleConstraint:
    """Walk one sharing constraint of a module parameter's signature.

    Parameters
    ----------
    t : _Tree
        The tree.
    vid : str
        A ``sharing_constraint`` vertex.

    Returns
    -------
    QiecModuleConstraint
        A ``with alphabet`` constraint when the vertex has an ``alphabet``
        field, else a ``with family`` constraint.

    Raises
    ------
    ParseError
        If a ``with family`` constraint lacks its type.
    """
    line, col = t.line_col(vid)
    alphabet = t.field(vid, "alphabet")
    if alphabet is not None:
        return QiecModuleAlphabetSharing(
            name=_field_text(t, vid, "name"),
            alphabet=t.text(alphabet),
            line=line,
            col=col,
        )
    return QiecModuleSharing(
        name=_field_text(t, vid, "name"),
        type_expr=_walk_type(t, _required_field(t, vid, "type")),
        line=line,
        col=col,
    )


def walk_module_binders(t: _Tree, vid: str) -> tuple[QiecModuleBinder, ...]:
    """Walk the module parameters among a declaration's parameters.

    Parameters
    ----------
    t : _Tree
        The tree.
    vid : str
        The declaration.

    Returns
    -------
    tuple[QiecModuleBinder, ...]
        Each module parameter, with its position among all parameters.

    Raises
    ------
    ParseError
        If a module parameter lacks its name or signature.
    """
    binders: list[QiecModuleBinder] = []
    for position, child in enumerate(t.fields(vid, "parameters")):
        if t.kind(child) not in _MODULE_PARAMETER_KINDS:
            continue
        line, col = t.line_col(child)
        signature = _required_field(t, child, "signature")
        core = t.field(signature, "core")
        binders.append(
            QiecModuleBinder(
                name=_field_text(t, child, "name"),
                signature=_field_text(t, signature, "base") if core is None else "",
                core=t.text(core) if core is not None else "",
                semiring=walk_deduction_semiring(t, t.field(signature, "semiring")),
                constraints=tuple(
                    _walk_module_constraint(t, item)
                    for item in t.fields(signature, "constraints")
                ),
                implicit=t.kind(child) == "qiec_implicit_module_parameter",
                position=position,
                line=line,
                col=col,
            )
        )
    return tuple(binders)


def _walk_value_parameter(t: _Tree, vid: str) -> QiecValueParameter:
    line, col = t.line_col(vid)
    if t.kind(vid) in _MODULE_PARAMETER_KINDS:
        raise ParseError(
            f"line {line}, col {col}: a module parameter belongs to a computation "
            "(`define`), which static interpretation specializes at each module "
            "argument"
        )
    return QiecValueParameter(
        name=_field_text(t, vid, "name"),
        type_expr=_walk_type(t, _required_field(t, vid, "type")),
        line=line,
        col=col,
    )


def _walk_local(t: _Tree, vid: str) -> QiecLocalBinding:
    line, col = t.line_col(vid)
    type_vid = t.field(vid, "type")
    return QiecLocalBinding(
        name=_field_text(t, vid, "name"),
        type_expr=_walk_type(t, type_vid) if type_vid is not None else None,
        line=line,
        col=col,
    )


def _walk_binding_head(
    t: _Tree, vid: str, rhs_field: Literal["value", "first", "call"]
) -> tuple[QiecLocalBinding, str]:
    """Read the local and RHS of either surface's lexical binding."""
    binder_vid = t.field(vid, "binder")
    if binder_vid is not None:
        binding = _walk_local(t, binder_vid)
    else:
        name_vid = t.field(vid, "name") or _required_field(t, vid, "vars")
        line, col = t.line_col(name_vid)
        if t.kind(name_vid) != "identifier" or t.field(vid, "index") is not None:
            raise ParseError(
                f"line {line}, column {col}: an addressed call binds one bare local"
            )
        binding = QiecLocalBinding(name=t.text(name_vid), line=line, col=col)
    return binding, _required_field(t, vid, rhs_field)


def _walk_value(t: _Tree, vid: str) -> QiecValue:
    """Walk a QIEC value, which is a node of the shared expression tree.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The value vertex.

    Returns
    -------
    QiecValue
        The expression node the pure-expression walker produces.

    Raises
    ------
    ParseError
        If the vertex is not a value form.
    """
    kind = t.kind(vid)
    if kind.startswith(("let_", "qiec_")) or kind in (
        "arrow_compose_expr",
        "integer",
        "float",
        "signed_number",
        "string",
        "quotation",
    ):
        return _walk_let_arith(t, vid)
    raise ParseError(f"unexpected QIEC value {kind!r} at {vid}")


def _walk_constructor_value(t: _Tree, vid: str) -> QiecConstructorValue:
    """Walk a constructor or function applied to explicit static arguments.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The ``qiec_constructor_value`` vertex.

    Returns
    -------
    QiecConstructorValue
        The application, its arguments positional or named as written.
    """
    line, col = t.line_col(vid)
    fields, names = _walk_let_arguments(t, vid, "fields")
    return QiecConstructorValue(
        constructor=_field_text(t, vid, "constructor"),
        static_arguments=_walk_static_arguments(t, vid, "static_arguments"),
        fields=fields,
        field_names=names,
        line=line,
        col=col,
    )


def _walk_annotated_value(t: _Tree, vid: str) -> QiecAnnotatedValue:
    """Walk ``(e : T)``.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The ``qiec_annotated_value`` vertex.

    Returns
    -------
    QiecAnnotatedValue
        The value and the type it is checked against.
    """
    line, col = t.line_col(vid)
    return QiecAnnotatedValue(
        value=_walk_value(t, _required_field(t, vid, "value")),
        type_expr=_walk_type(t, _required_field(t, vid, "type")),
        line=line,
        col=col,
    )


def _walk_record_value(t: _Tree, vid: str) -> LetExprRecord:
    """Walk ``{l = v, ...}`` or ``{x with l = v, ...}``.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The ``let_record`` vertex.

    Returns
    -------
    LetExprRecord
        The record or extension.
    """
    line, col = t.line_col(vid)
    base = t.field(vid, "base")
    return LetExprRecord(
        fields=tuple(
            LetExprRecordField(
                label=_field_text(t, child, "label"),
                value=_walk_value(t, _required_field(t, child, "value")),
                line=t.line_col(child)[0],
                col=t.line_col(child)[1],
            )
            for child in t.fields(vid, "fields")
        ),
        base=None if base is None else _walk_value(t, base),
        line=line,
        col=col,
    )


def _walk_injection_value(t: _Tree, vid: str) -> LetExprInjection:
    """Walk ``<l = v>`` or ``<l>``.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The ``let_injection`` vertex.

    Returns
    -------
    LetExprInjection
        The injection.
    """
    line, col = t.line_col(vid)
    payload = t.field(vid, "payload")
    return LetExprInjection(
        label=_field_text(t, vid, "label"),
        payload=None if payload is None else _walk_value(t, payload),
        line=line,
        col=col,
    )


def _walk_positions(t: _Tree, vid: str) -> tuple[int, ...]:
    """Read the static positions written in brackets, as in ``inj[1]``.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        A ``qiec_constructor_pattern`` or ``let_case_branch`` vertex.

    Returns
    -------
    tuple[int, ...]
        The positions under its ``positions`` field, in order; empty when
        there are none.
    """
    return tuple(
        cast(QiecIndexLiteral, _walk_index(t, child)).value
        for child in t.fields(vid, "positions")
    )


def _walk_case_value(t: _Tree, vid: str) -> LetExprCaseValue:
    """Walk a first-class ``case { l(x) => e, ... }``.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The ``let_case_value`` vertex.

    Returns
    -------
    LetExprCaseValue
        The case function.
    """
    line, col = t.line_col(vid)
    branches = []
    for child in t.fields(vid, "branches"):
        binder = t.field(child, "binder")
        branch_line, branch_col = t.line_col(child)
        branches.append(
            LetExprCaseBranch(
                label=_field_text(t, child, "label"),
                positions=_walk_positions(t, child),
                binder=None if binder is None else t.text(binder),
                body=_walk_value(t, _required_field(t, child, "body")),
                line=branch_line,
                col=branch_col,
            )
        )
    return LetExprCaseValue(branches=tuple(branches), line=line, col=col)


_QIEC_STATIC_WALKERS["qiec_static_argument"] = _walk_static_argument
_QIEC_VALUE_WALKERS["qiec_constructor_value"] = _walk_constructor_value
_QIEC_VALUE_WALKERS["qiec_annotated_value"] = _walk_annotated_value
_QIEC_VALUE_WALKERS["let_hole"] = _walk_hole_value
_QIEC_VALUE_WALKERS["let_record"] = _walk_record_value
_QIEC_VALUE_WALKERS["let_injection"] = _walk_injection_value
_QIEC_VALUE_WALKERS["let_case_value"] = _walk_case_value


def _walk_static_binders(t: _Tree, vid: str) -> tuple[QiecTypeName, ...]:
    """Walk the static names under a node's ``binders`` field.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        A constructor pattern or pattern synonym vertex.

    Returns
    -------
    tuple[QiecTypeName, ...]
        The names, in order.
    """
    return tuple(
        QiecTypeName(
            name=_field_text(t, child, "name"),
            line=t.line_col(child)[0],
            col=t.line_col(child)[1],
        )
        for child in t.fields(vid, "binders")
    )


def _walk_pattern(t: _Tree, vid: str) -> QiecPattern:
    """Walk a pattern vertex.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The pattern vertex.

    Returns
    -------
    QiecPattern
        The pattern; a parenthesized pattern is its contents.

    Raises
    ------
    ParseError
        If the vertex is not a pattern form.
    """
    line, col = t.line_col(vid)
    kind = t.kind(vid)
    if kind == "quotation_pattern":
        return walk_quotation_pattern(t, vid)
    if kind == "qiec_paren_pattern":
        return _walk_pattern(t, _required_field(t, vid, "pattern"))
    if kind == "qiec_wildcard_pattern":
        return QiecWildcardPattern(line=line, col=col)
    if kind == "qiec_symbol_pattern":
        return QiecNamePattern(
            name=_symbol_reference(_field_text(t, vid, "name")),
            type_expr=None,
            line=line,
            col=col,
        )
    if kind in ("qiec_name_pattern", "qiec_local_binding"):
        type_vid = t.field(vid, "type")
        return QiecNamePattern(
            name=_field_text(t, vid, "name"),
            type_expr=None if type_vid is None else _walk_type(t, type_vid),
            line=line,
            col=col,
        )
    if kind == "qiec_constructor_pattern":
        return QiecConstructorPattern(
            constructor=_field_text(t, vid, "constructor"),
            static_binders=_walk_static_binders(t, vid),
            positions=_walk_positions(t, vid),
            arguments=tuple(
                _walk_pattern(t, child) for child in t.fields(vid, "arguments")
            ),
            line=line,
            col=col,
        )
    if kind == "qiec_binder_pattern":
        return QiecBinderPattern(
            binders=tuple(t.text(child) for child in t.fields(vid, "binders")),
            body=_walk_pattern(t, _required_field(t, vid, "body")),
            line=line,
            col=col,
        )
    if kind == "qiec_literal_pattern":
        return QiecLiteralPattern(
            value=_walk_let_arith(t, _required_field(t, vid, "value")),
            line=line,
            col=col,
        )
    if kind == "qiec_tuple_pattern":
        return QiecTuplePattern(
            items=tuple(_walk_pattern(t, child) for child in t.fields(vid, "items")),
            line=line,
            col=col,
        )
    if kind == "qiec_record_pattern":
        fields: list[QiecRecordFieldPattern] = []
        for child in t.fields(vid, "fields"):
            field_line, field_col = t.line_col(child)
            pattern_vid = t.field(child, "pattern")
            fields.append(
                QiecRecordFieldPattern(
                    label=_field_text(t, child, "label"),
                    pattern=None
                    if pattern_vid is None
                    else _walk_pattern(t, pattern_vid),
                    line=field_line,
                    col=field_col,
                )
            )
        return QiecRecordPattern(
            fields=tuple(fields),
            open=t.field(vid, "rest") is not None,
            line=line,
            col=col,
        )
    if kind == "qiec_or_pattern":
        return QiecOrPattern(
            alternatives=tuple(
                _walk_pattern(t, child) for child in t.fields(vid, "alternatives")
            ),
            line=line,
            col=col,
        )
    if kind == "qiec_as_pattern":
        return QiecAsPattern(
            pattern=_walk_pattern(t, _required_field(t, vid, "pattern")),
            name=_field_text(t, vid, "name"),
            line=line,
            col=col,
        )
    raise ParseError(f"unexpected QIEC pattern {kind!r} at {vid}")


def _walk_request(t: _Tree, vid: str) -> QiecEffectRequest:
    line, col = t.line_col(vid)
    try:
        instance, operation = split_request_target(t, _required_field(t, vid, "target"))
    except ValueError as error:
        raise ParseError(f"line {line}, col {col}: {error}") from error
    return QiecEffectRequest(
        instance=instance,
        operation=operation,
        static_arguments=_walk_static_arguments(t, vid, "static_arguments"),
        arguments=tuple(_walk_value(t, child) for child in t.fields(vid, "arguments")),
        line=line,
        col=col,
    )


def _walk_call_computation(t: _Tree, vid: str) -> QiecCallComputation:
    """Walk a call's callee and arguments, leaving its bracket block to the caller.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The ``qiec_call_computation`` vertex.

    Returns
    -------
    QiecCallComputation
        The call.
    """
    line, col = t.line_col(vid)
    return QiecCallComputation(
        callee=_field_text(t, vid, "callee"),
        static_arguments=_walk_static_arguments(t, vid, "static_arguments"),
        arguments=tuple(_walk_value(t, child) for child in t.fields(vid, "arguments")),
        line=line,
        col=col,
    )


def _walk_computation(t: _Tree, vid: str) -> QiecComputation:
    line, col = t.line_col(vid)
    kind = t.kind(vid)
    if kind == "qiec_return_computation":
        return QiecReturnComputation(
            value=_walk_value(t, _required_field(t, vid, "value")),
            line=line,
            col=col,
        )
    if kind == "qiec_perform_computation":
        return QiecPerformComputation(
            request=_walk_request(t, _required_field(t, vid, "request")),
            line=line,
            col=col,
        )
    if kind == "qiec_bind_computation" and _destructures(t, vid):
        return QiecPatternBind(
            pattern=_walk_pattern(t, _required_field(t, vid, "binder")),
            first=_walk_computation(t, _required_field(t, vid, "first")),
            then=_walk_computation(t, _required_field(t, vid, "then")),
            line=line,
            col=col,
        )
    if kind == "qiec_bind_computation":
        binder, first_vid = _walk_binding_head(t, vid, "first")
        return QiecBindComputation(
            binder=binder,
            first=_walk_computation(t, first_vid),
            then=_walk_computation(t, _required_field(t, vid, "then")),
            line=line,
            col=col,
        )
    if kind == "qiec_sequence_computation":
        return QiecSequenceComputation(
            first=_walk_computation(t, _required_field(t, vid, "first")),
            then=_walk_computation(t, _required_field(t, vid, "then")),
            line=line,
            col=col,
        )
    if kind == "qiec_handle_computation":
        handler_vid = _required_field(t, vid, "handler")
        handler_line, handler_col = t.line_col(handler_vid)
        handler = QiecHandlerApplication(
            name=_field_text(t, handler_vid, "name"),
            static_arguments=_walk_static_arguments(t, handler_vid, "arguments"),
            values=tuple(
                _walk_value(t, child) for child in t.fields(handler_vid, "values")
            ),
            line=handler_line,
            col=handler_col,
        )
        return QiecHandleComputation(
            instance=_field_text(t, vid, "instance"),
            handler=handler,
            body=_walk_computation(t, _required_field(t, vid, "body")),
            line=line,
            col=col,
        )
    if kind == "qiec_case_computation":
        motive_vid = t.field(vid, "motive")
        return QiecCaseComputation(
            scrutinee=_walk_value(t, _required_field(t, vid, "scrutinee")),
            motive=None if motive_vid is None else _walk_case_motive(t, motive_vid),
            branches=tuple(
                _walk_case_branch(t, child) for child in t.fields(vid, "branches")
            ),
            line=line,
            col=col,
        )
    if kind == "qiec_if_computation":
        return QiecIfComputation(
            condition=_walk_value(t, _required_field(t, vid, "condition")),
            then=_walk_computation(t, _required_field(t, vid, "then")),
            otherwise=_walk_computation(t, _required_field(t, vid, "otherwise")),
            line=line,
            col=col,
        )
    if kind == "qiec_pure_binding" and _destructures(t, vid):
        return QiecPatternBinding(
            pattern=_walk_pattern(t, _required_field(t, vid, "binder")),
            value=_walk_value(t, _required_field(t, vid, "value")),
            then=_walk_computation(t, _required_field(t, vid, "then")),
            line=line,
            col=col,
        )
    if kind == "qiec_pure_binding":
        binder, value_vid = _walk_binding_head(t, vid, "value")
        return QiecPureBinding(
            binder=binder,
            value=_walk_value(t, value_vid),
            then=_walk_computation(t, _required_field(t, vid, "then")),
            line=line,
            col=col,
        )
    if kind == "qiec_call_computation":
        if t.field(vid, "bindings") is not None:
            raise ParseError(
                f"line {line}, column {col}: a call in a computation passes every "
                "parameter as an argument; a bracket block binds a called "
                "program's input labels only at a `let` step of a program"
            )
        return _walk_call_computation(t, vid)
    if kind == "qiec_resume_computation":
        value_vid = t.field(vid, "value")
        return QiecResumeComputation(
            value=None if value_vid is None else _walk_value(t, value_vid),
            parameters=tuple(
                _walk_value(t, child) for child in t.fields(vid, "parameters")
            ),
            line=line,
            col=col,
        )
    if kind == "qiec_instance_computation":
        return QiecInstanceComputation(
            name=_field_text(t, vid, "name"),
            effect=_walk_effect_ref(t, _required_field(t, vid, "effect")),
            body=_walk_computation(t, _required_field(t, vid, "body")),
            line=line,
            col=col,
        )
    raise ParseError(f"unexpected QIEC computation {kind!r} at {vid}")


def _walk_case_motive(t: _Tree, vid: str) -> QiecCaseMotive:
    line, col = t.line_col(vid)
    return QiecCaseMotive(
        indices=_walk_index_telescope_field(t, vid, "indices"),
        result_type=_walk_type(t, _required_field(t, vid, "result")),
        line=line,
        col=col,
    )


def _walk_case_branch(t: _Tree, vid: str) -> QiecCaseBranch:
    line, col = t.line_col(vid)
    guard_vid = t.field(vid, "guard")
    return QiecCaseBranch(
        pattern=_walk_pattern(t, _required_field(t, vid, "pattern")),
        guard=None if guard_vid is None else _walk_value(t, guard_vid),
        body=_walk_computation(t, _required_field(t, vid, "body")),
        line=line,
        col=col,
    )


def _destructures(t: _Tree, vid: str) -> bool:
    """Whether a ``let`` binds a pattern rather than one local.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        A ``qiec_pure_binding`` or ``qiec_bind_computation`` vertex.

    Returns
    -------
    bool
        True when the binder is a pattern other than a bare name.
    """
    binder = t.field(vid, "binder")
    return binder is not None and t.kind(binder) != "qiec_local_binding"


type _RecipeOperation = Literal[
    "invert",
    "trim",
    "closure",
    "project",
    "condition",
    "auto_intersect",
    "support",
    "union",
    "concatenate",
    "intersect",
    "join",
    "instantiate",
]

_RECIPE_OPERATIONS = {
    "relation_projection_recipe": "project",
    "relation_instance_recipe": "instantiate",
    "relation_conditioning_recipe": "condition",
    "relation_auto_intersection_recipe": "auto_intersect",
    "relation_join_recipe": "join",
}


def _relation_recipe(
    t: _Tree,
    recipe: str,
    owner: str,
    nested: list[QiecRelationComposeDecl | QiecRelationTransformDecl],
    position: tuple[int, int],
) -> QiecRelationComposeDecl | QiecRelationTransformDecl:
    """Walk one recipe, lifting the recipes among its operands.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    recipe : str
        The recipe node.
    owner : str
        The declared relation the recipe belongs to, which names the
        lifted recipes ``owner/k``.
    nested : list
        Receives each lifted recipe, operands before the recipes that use
        them.
    position : tuple[int, int]
        The line and column the walked declaration records.

    Returns
    -------
    QiecRelationComposeDecl | QiecRelationTransformDecl
        The recipe as a declaration named ``owner``, its operands names.
    """
    line, col = position
    if t.kind(recipe) == "relation_compose_recipe":
        left = _relation_operand(t, _required_field(t, recipe, "left"), owner, nested)
        right = _relation_operand(t, _required_field(t, recipe, "right"), owner, nested)
        return QiecRelationComposeDecl(
            name=owner, left=left, right=right, line=line, col=col
        )
    name = _RECIPE_OPERATIONS.get(t.kind(recipe))
    operation = _field_text(t, recipe, "operation") if name is None else name
    word = t.field(recipe, "word")
    other = t.field(recipe, "other")
    keep = t.field(recipe, "keep_shared")
    namespace = t.field(recipe, "namespace")
    source = _relation_operand(t, _required_field(t, recipe, "source"), owner, nested)
    return QiecRelationTransformDecl(
        name=owner,
        operation=cast(_RecipeOperation, operation),
        source=source,
        other=None if other is None else _relation_operand(t, other, owner, nested),
        positions=tuple(int(t.text(item)) for item in t.fields(recipe, "positions")),
        word=None
        if word is None
        else tuple(int(t.text(item)) for item in t.fields(word, "symbols")),
        keep_shared=keep is not None and t.text(keep) == "true",
        namespace=None if namespace is None else _relation_string(t, namespace),
        line=line,
        col=col,
    )


def _relation_operand(
    t: _Tree,
    operand: str,
    owner: str,
    nested: list[QiecRelationComposeDecl | QiecRelationTransformDecl],
) -> str:
    """The name of a recipe operand, lifting a nested recipe.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    operand : str
        The operand node: an identifier or a recipe.
    owner : str
        The declared relation, which names the lifted recipes.
    nested : list
        Receives the lifted recipes.

    Returns
    -------
    str
        The identifier's text, or ``owner/k`` for the ``k``-th lifted
        recipe.
    """
    if t.kind(operand) == "identifier":
        return t.text(operand)
    lifted = _relation_recipe(t, operand, owner, nested, t.line_col(operand))
    name = f"{owner}/{len(nested) + 1}"
    nested.append(lifted.with_(name=name))
    return name


__all__ = []
