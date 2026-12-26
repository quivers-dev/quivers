"""Generate observation families, records, and queries for text relations.

A primitive or derived relation whose tapes have enumerated alphabets of
single-character symbols generates, for each tape `K`, a nominal family
`R.TapeK` of observations, a rendering `R.textK`, the records
`R.Weights`, `R.Counts`, and `R.Path`, and the queries `weight`,
`log_prob`, `expected_counts`, `best`, `sample`, and `entropy`. Each
query is a checked computation that installs one foreign `Compute`
handler around one request.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field as dataclass_field
from graphlib import CycleError
from typing import TYPE_CHECKING, Literal

import didactic.api as dx

from quivers.dsl._abstract_relation_primitives import check_abstract_primitive
from quivers.dsl._relation_expansion import (
    RelationExpansionError,
    WeightField,
    WeightSlot,
)
from quivers.core.algebras import LOG_PROB, MARKOV
from quivers.dsl._relation_specs import (
    TEXT_RELATION_QUERIES,
    TextRelation,
    _operands,
    _register_weight_origin,
    _scoped_field,
    _weight_namespace,
    dependencies_first,
    relation_declarations,
    specialize_relations,
    text_relations,
)
from quivers.dsl._std_data import StdFamily, std_list
from quivers.dsl._symbol_families import (
    enumerated_object,
    enumerated_root,
    symbol_family,
)
from quivers.dsl.program_elaboration import RANDOM_INSTANCE, _own_instance_name
from quivers.qiec.abstract_families import hides_constructors
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.ast_nodes import (
    Module,
    ObjectDecl,
    QiecRelationComposeDecl,
    QiecRelationDecl,
    QiecRelationDomain,
    QiecRelationGuardMember,
    QiecRelationTransformDecl,
    QiecStringGraphDecl,
    RelationSpec,
    TypeAbstractAlphabet,
    TypeEnumSet,
)
from quivers.qiec._relation_operations import (
    _RelationInterface,
    _binary_layout,
    _unary_layout,
)
from quivers.qiec._symbol_codes import ambiguous_spelling, render_spelling
from quivers.qiec._text_relation_contract import (
    LIMIT_BOUNDS_TYPE,
    LIMIT_SOLVE_DEFAULTS,
    LIMITS_TYPE,
    carrier_type,
    query_types,
    record_types,
    relation_layout,
    tape_symbols_types,
    weight_fields,
)
from quivers.qiec.builtins import COMPUTE_APPLY, COMPUTE_EFFECT
from quivers.qiec.canonical import (
    LOG_WEIGHT,
    sampleable_type,
    site_type,
    tensor_shape,
    tensor_type,
)
from quivers.qiec.checking import ComputationSignature
from quivers.qiec.declarations import ConstructorDecl, FamilyDecl, FieldDef
from quivers.qiec.effects import (
    EMPTY_ROW,
    EffectRequest,
    EffectRow,
    HandlerClauseDef,
    HandlerDef,
    ResumptionGrade,
    RowEntry,
    SiteProvenance,
    instantiate_effect,
)
from quivers.qiec.foreign import (
    StringGraphBeliefQuery,
    StringGraphQuery,
    JudgmentQuery,
    TapeSymbols,
    TextRelationQuery,
)
from quivers.qiec.identifiers import ComputationId, ConstructorId, FamilyId, HandlerId
from quivers.qiec.kinds import DATA_ROW, NAT, TypeBinder
from quivers.qiec.module import NamedComputation, NamedEffectInstance
from quivers.qiec.names import member_name, declaration_of
from quivers.qiec.phrases import mention_type, phrase
from quivers.qiec.relations import RationalRelationSpec
from quivers.qiec.rows import RowContainment, RowOptional, RowPredicate
from quivers.qiec.terms import (
    Bind,
    Call,
    Computation,
    DistributionValue,
    FieldProjection,
    Gather,
    Handle,
    LiteralValue,
    Local,
    Perform,
    RecordDefaults,
    RecordFieldValue,
    RecordRestriction,
    RecordValue,
    Return,
    SiteValue,
    TensorValue,
    TupleValue,
    Value,
    Var,
)
from quivers.qiec.types import (
    AxisExtent,
    IndexTerm,
    INT,
    REAL,
    STRING,
    IndexLiteral,
    RecordType,
    RowField,
    TypeApplication,
    TypeExpr,
    TypeRow,
    TypeVariable,
    product_type,
)

if TYPE_CHECKING:
    from quivers.dsl.qiec_lowering import _Elaborator


_ROW = "r"
_LIMITS_ROW = "l"


type _DerivedRelation = QiecRelationComposeDecl | QiecRelationTransformDecl
type _RelationDeclaration = RelationSpec | QiecRelationDecl | _DerivedRelation


@dataclass(frozen=True, slots=True)
class _AbstractRelation:
    declaration: _RelationDeclaration
    layout: _RelationInterface[str]
    weights: RecordType
    weight_origins: Mapping[str, tuple[str, ...]] = dataclass_field(
        default_factory=dict
    )
    # The abstract family a signature names as the weights, whose fields
    # generic code cannot see; `weights` is then the empty record.
    opaque: TypeApplication | None = None

    def weight_origin(self, label: str) -> tuple[str, ...]:
        return self.weight_origins.get(label, (label,))


def _uses_abstract_alphabet(
    relation: QiecRelationDecl, module: Module, alphabets: set[str]
) -> bool:
    pending: list[object] = list(relation.body)
    names = {tape.alphabet for tape in relation.tapes}
    while pending:
        node = pending.pop()
        if isinstance(node, QiecRelationDomain | QiecRelationGuardMember):
            if node.object is not None:
                names.add(node.object)
        if isinstance(node, dx.Model):
            pending.extend(getattr(node, name) for name in type(node).__field_specs__)
        elif isinstance(node, tuple):
            pending.extend(node)
    return any(
        enumerated_root(module.statements, name, include_abstract=True) in alphabets
        for name in names
    )


def _split_relations(
    module: Module,
    file_path: str = "<source>",
) -> tuple[Module, dict[str, _RelationDeclaration]]:
    """Project concrete relations and recipes that depend on signatures."""
    module = specialize_relations(module, file_path)
    abstract: dict[str, _RelationDeclaration] = {
        statement.name: statement
        for statement in module.statements
        if isinstance(statement, RelationSpec) and statement.realization is None
    }
    alphabets = {
        name
        for statement in module.statements
        if isinstance(statement, ObjectDecl)
        and isinstance(statement.init, TypeAbstractAlphabet)
        for name in statement.names
    }
    if not abstract and not alphabets:
        return module, abstract
    declarations = relation_declarations(module.statements)
    abstract.update(
        (name, declaration)
        for name, declaration in declarations.items()
        if alphabets
        and isinstance(declaration, QiecRelationDecl)
        and _uses_abstract_alphabet(declaration, module, alphabets)
    )
    if not abstract:
        return module, abstract
    dependents: dict[str, list[_DerivedRelation]] = {}
    for declaration in declarations.values():
        if isinstance(declaration, QiecRelationDecl):
            continue
        for operand in _operands(declaration):
            dependents.setdefault(operand, []).append(declaration)
    pending = list(abstract)
    while pending:
        for dependent in dependents.get(pending.pop(), ()):
            if dependent.name not in abstract:
                abstract[dependent.name] = dependent
                pending.append(dependent.name)
    projected = tuple(
        statement
        for statement in module.statements
        if not isinstance(
            statement, QiecRelationComposeDecl | QiecRelationTransformDecl
        )
        and not (isinstance(statement, QiecRelationDecl) and statement.name in abstract)
    )
    recipes = tuple(
        statement.with_(nested=())
        for name, statement in declarations.items()
        if name not in abstract and not isinstance(statement, QiecRelationDecl)
    )
    return module.with_(statements=(*projected, *recipes)), abstract


def _concrete_weights(elaborator: _Elaborator, relation: TextRelation) -> RecordType:
    carrier = carrier_type(relation.spec)
    return RecordType(
        row=TypeRow(
            fields=tuple(
                RowField(label=name, type=_field_type(elaborator, field, carrier))
                for name, field in sorted(relation.fields.items())
            )
        )
    )


def _abstract_recipe(
    declaration: _DerivedRelation,
    operands: tuple[_AbstractRelation, ...],
) -> _AbstractRelation:
    left = operands[0]
    opaque = _shared_opaque_weights(operands)
    if (
        isinstance(declaration, QiecRelationTransformDecl)
        and declaration.operation == "instantiate"
    ):
        if opaque is not None:
            raise TypeError(
                f"instantiate scopes each weight field by its label, and the "
                f"fields of the abstract weights {opaque.constructor.name!r} "
                "are unknown here"
            )
        scope = (_weight_namespace(declaration),)
        fields = {
            _scoped_field(field.label, scope): field
            for field in left.weights.row.fields
        }
        return _AbstractRelation(
            declaration,
            left.layout,
            RecordType(
                row=TypeRow(
                    fields=tuple(
                        field.with_(label=label) for label, field in fields.items()
                    )
                )
            ),
            {
                label: (*scope, *left.weight_origin(field.label))
                for label, field in fields.items()
            },
        )
    if isinstance(declaration, QiecRelationComposeDecl):
        layout = _binary_layout(left.layout, operands[1].layout, "compose", None, False)
    elif declaration.operation in {"union", "concatenate", "intersect", "join"}:
        layout = _binary_layout(
            left.layout,
            operands[1].layout,
            declaration.operation,
            declaration.positions or None,
            declaration.keep_shared,
        )
    else:
        layout = _unary_layout(
            left.layout, declaration.operation, declaration.positions, declaration.word
        )
    fields: dict[str, RowField] = {}
    origins: dict[str, tuple[str, ...]] = {}
    for operand in operands:
        for field in operand.weights.row.fields:
            previous = fields.setdefault(field.label, field)
            _register_weight_origin(
                origins, field.label, operand.weight_origin(field.label)
            )
            if previous.type != field.type:
                raise TypeError(
                    f"relation weight {field.label!r} has conflicting types"
                )
    return _AbstractRelation(
        declaration,
        layout,
        RecordType(row=TypeRow(fields=tuple(fields.values()))),
        origins,
        opaque=opaque,
    )


def _shared_opaque_weights(
    operands: tuple[_AbstractRelation, ...],
) -> TypeApplication | None:
    """The abstract weights a recipe's operands share, if any has them.

    A recipe's weights record is the union of its operands' fields, tied
    by label. The fields of an abstract weights family are unknown, so
    the union is defined when every operand with weights has that one
    family: the recipe's weights are then the family.

    Parameters
    ----------
    operands : tuple[_AbstractRelation, ...]
        The operands.

    Returns
    -------
    TypeApplication | None
        The shared abstract family, or None when no operand has one.

    Raises
    ------
    TypeError
        If abstract weights meet a weights field or another abstract
        family, whose union is not known here.
    """
    families = {
        operand.opaque.constructor.name: operand.opaque
        for operand in operands
        if operand.opaque is not None
    }
    if not families:
        return None
    if len(families) > 1:
        raise TypeError(
            "a recipe combines the abstract weights "
            f"{' and '.join(repr(name) for name in sorted(families))}, whose "
            "union is not known here"
        )
    ((name, family),) = families.items()
    labels = sorted(
        field.label for operand in operands for field in operand.weights.row.fields
    )
    if labels:
        raise TypeError(
            f"a recipe combines the abstract weights {name!r} with the weights "
            f"fields {', '.join(repr(label) for label in labels)}, whose union "
            "with the family is not known here"
        )
    return family


def _concrete_relations(
    elaborator: _Elaborator,
) -> tuple[dict[str, TextRelation], dict[str, QiecDiagnosticError]]:
    """Read the module's concrete text relations once per elaboration.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator.

    Returns
    -------
    tuple
        Each text relation built, with its specification, alphabets, and
        weights layout; and each refused relation's diagnostic, in
        declaration order.
    """
    cached = getattr(elaborator, "_text_relations", None)
    if cached is None:
        source = elaborator.source
        concrete, _ = _split_relations(source.syntax, source.file_path)
        refused: dict[str, QiecDiagnosticError] = {}
        cached = (
            text_relations(
                concrete, source.module_name, source.file_path, refused=refused
            ),
            refused,
        )
        elaborator._text_relations = cached  # type: ignore[attr-defined]
    return cached


def _relations(elaborator: _Elaborator) -> dict[str, TextRelation]:
    """The module's text relations, once every relation is accepted.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator.

    Returns
    -------
    dict
        Each text relation with its specification, alphabets, and weights
        layout.

    Raises
    ------
    QiecDiagnosticError
        The refusal of the earliest relation refused, concrete or abstract
        (see `_abstract_relations`).
    """
    relations, refused = _concrete_relations(elaborator)
    if refused:
        _abstract_relations(elaborator)
        raise next(iter(refused.values()))
    return relations


def _written_relations(statements: tuple[object, ...]) -> list[str]:
    """Every relation a module declares, in the order it is written.

    Parameters
    ----------
    statements : tuple[object, ...]
        The module's statements.

    Returns
    -------
    list[str]
        Each relation signature, primitive, and recipe, a recipe's lifted
        operands before it.
    """
    written: list[str] = []
    for statement in statements:
        if isinstance(statement, RelationSpec):
            written.append(statement.name)
        else:
            written.extend(relation_declarations((statement,)))
    return written


def _abstract_relations(elaborator: _Elaborator) -> dict[str, _AbstractRelation]:
    """Check relation interfaces without realizing their sparse topologies.

    Every relation is judged in the order it is written, each after the
    relations it reaches, so the first refusal is the earliest declaration
    whose own check fails: a concrete relation refused when it was built,
    or an abstract one, such as a functor body's recipe at its parameters'
    signatures, which comes before the instances built from it.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator.

    Returns
    -------
    dict
        Each abstract relation's interface, weights, and weight origins.

    Raises
    ------
    QiecDiagnosticError
        The earliest relation's refusal.
    """
    cached = getattr(elaborator, "_abstract_text_relations", None)
    if cached is not None:
        return cached
    _, declarations = _split_relations(
        elaborator.source.syntax, elaborator.source.file_path
    )
    concrete, refused = _concrete_relations(elaborator)
    if not declarations:
        if refused:
            raise next(iter(refused.values()))
        return {}
    origins = {
        label: origin
        for relation in concrete.values()
        for label, origin in relation.weight_origins.items()
    }
    dependencies = {
        name: (
            () if isinstance(decl, RelationSpec | QiecRelationDecl) else _operands(decl)
        )
        for name, decl in declarations.items()
    }
    facts: dict[str, _AbstractRelation] = {}
    used = {operand for operands in dependencies.values() for operand in operands}
    graph = {
        name: dependencies.get(name, ())
        for name in _written_relations(elaborator.source.syntax.statements)
        if name in declarations or name in refused or name in used
    }
    for operand in used:
        graph.setdefault(operand, ())
    try:
        order = dependencies_first(graph)
    except CycleError as error:
        names = error.args[1]
        elaborator._fail(
            declarations[names[0]],
            f"cyclic authored relation: {' -> '.join(names)}",
            code="qiec-relation-signature",
        )
    for name in order:
        if name in refused:
            raise refused[name]
        if name not in declarations and name not in used:
            continue
        if name not in declarations:
            if name not in concrete:
                dependent = next(d for d, used in dependencies.items() if name in used)
                elaborator._fail(
                    declarations[dependent],
                    f"unknown text relation {name!r}",
                    code="qiec-relation-signature",
                )
            relation = concrete[name]
            layout = relation_layout(relation.spec)
            facts[name] = _AbstractRelation(
                relation.declaration,
                _RelationInterface(
                    tuple(tape.alphabet.name for tape in layout.tapes),
                    layout.input_tapes,
                    layout.algebra,
                ),
                _concrete_weights(elaborator, relation),
                relation.weight_origins,
            )
            continue
        declaration = declarations[name]
        try:
            facts[name] = _declared_abstract_relation(
                elaborator,
                declaration,
                tuple(facts[operand] for operand in dependencies[name]),
            )
            fact = facts[name]
            for field in fact.weights.row.fields:
                _register_weight_origin(
                    origins, field.label, fact.weight_origin(field.label)
                )
        except RelationExpansionError as error:
            raise QiecDiagnosticError(
                str(error),
                code="qiec-relation-signature",
                file=elaborator.source.file_path,
                line=error.line or declaration.line,
                column=error.col if error.line else declaration.col,
            ) from error
        except (TypeError, ValueError) as error:
            elaborator._fail(declaration, str(error), code="qiec-relation-signature")
    cached = {name: facts[name] for name in declarations}
    elaborator._abstract_text_relations = cached  # type: ignore[attr-defined]
    return cached


def _declared_abstract_relation(
    elaborator: _Elaborator,
    declaration: _RelationDeclaration,
    operands: tuple[_AbstractRelation, ...],
) -> _AbstractRelation:
    if isinstance(declaration, RelationSpec):
        lowered = elaborator._lower_type(declaration.weights, ())
        opaque = _abstract_weights(elaborator, lowered)
        weights = RecordType(row=TypeRow()) if opaque is not None else lowered
        assert isinstance(weights, RecordType)
        return _AbstractRelation(
            declaration,
            _RelationInterface(
                tuple(
                    enumerated_object(elaborator, tape.alphabet) or tape.alphabet
                    for tape in declaration.tapes
                ),
                sum(tape.direction == "input" for tape in declaration.tapes),
                MARKOV if declaration.algebra == "markov" else LOG_PROB,
            ),
            weights,
            opaque=opaque,
        )
    if isinstance(declaration, QiecRelationDecl):
        layout, weights = check_abstract_primitive(elaborator, declaration)
        return _AbstractRelation(declaration, layout, weights)
    return _abstract_recipe(declaration, operands)


def _abstract_weights(
    elaborator: _Elaborator, weights: TypeExpr
) -> TypeApplication | None:
    """The abstract family a relation signature names as its weights.

    Inside generic code a signature's family is abstract: the checking
    program declares it with the one constructor that stands for every
    realization, so its fields are unknown. A relation signature whose
    weights name such a family is checked over the family as a whole.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator.
    weights : TypeExpr
        The lowered weights type.

    Returns
    -------
    TypeApplication | None
        The family, or None when the weights are not an abstract family.
    """
    if not isinstance(weights, TypeApplication) or weights.arguments:
        return None
    name = weights.constructor.name
    family = elaborator.families.get(name)
    if family is None or len(family.constructors) != 1:
        return None
    if not hides_constructors(family):
        return None
    return weights


def _signature_records(
    elaborator: _Elaborator, relation: _AbstractRelation, families: tuple[TypeExpr, ...]
) -> tuple[RecordType | TypeApplication, RecordType | TypeApplication, RecordType]:
    """The query records of a relation with a declared weights interface.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator.
    relation : _AbstractRelation
        The relation.
    families : tuple[TypeExpr, ...]
        The word family of each tape.

    Returns
    -------
    tuple[RecordType | TypeApplication, RecordType | TypeApplication, RecordType]
        The weights, the expected counts, and a path. Over an abstract
        weights family the weights and the counts are that family: a
        count of each weight is a real, as a Markov weight is.

    Raises
    ------
    QiecDiagnosticError
        If a weights field has another type than the algebra's carrier,
        or abstract weights belong to a relation of another algebra.
    """
    carrier = REAL if relation.layout.algebra is MARKOV else LOG_WEIGHT
    if relation.opaque is not None:
        if relation.layout.algebra is not MARKOV:
            elaborator._fail(
                relation.declaration,
                phrase(
                    "abstract weights ",
                    mention_type(relation.opaque),
                    " need the markov algebra, whose counts have the weights' own "
                    "type; state the weights record of a logprob relation",
                ),
                code="qiec-relation-signature",
            )
        return (
            relation.opaque,
            relation.opaque,
            _path_record(carrier, relation.opaque, families),
        )
    weights = relation.weights
    fields: list[RowField] = []
    for field in weights.row.fields:
        shape = tensor_shape(field.type)
        if field.type == carrier:
            type_ = REAL
        elif shape is not None and shape[0] == carrier:
            type_ = tensor_type(REAL, shape[1])
        else:
            elaborator._fail(
                relation.declaration,
                phrase(
                    f"relation weights field {field.label!r} must have scalar or "
                    "tensor entries of type ",
                    mention_type(carrier),
                ),
                code="qiec-relation-signature",
            )
        fields.append(RowField(label=field.label, type=type_))
    counts = RecordType(row=TypeRow(fields=tuple(fields)))
    return weights, counts, _path_record(carrier, counts, families)


def _path_record(
    carrier: TypeExpr,
    counts: RecordType | TypeApplication,
    families: tuple[TypeExpr, ...],
) -> RecordType:
    """The record of one path: its weight, its counts, and its words.

    Parameters
    ----------
    carrier : TypeExpr
        The algebra's carrier.
    counts : RecordType | TypeApplication
        The counts record.
    families : tuple[TypeExpr, ...]
        The word family of each tape.

    Returns
    -------
    RecordType
        The path record.
    """
    return RecordType(
        row=TypeRow(
            fields=(
                RowField(label="weight", type=carrier),
                RowField(label="counts", type=counts),
                *(
                    RowField(label=f"tape{i}", type=family)
                    for i, family in enumerate(families)
                ),
            )
        )
    )


def _raw_text_refusal(
    elaborator: _Elaborator, alphabet: str, read: str, split: str
) -> str | None:
    """Read what a tape's alphabet proves about raw-text decoding."""
    root = enumerated_object(elaborator, alphabet)
    initializer = next(
        source.init
        for source in elaborator.source.syntax.statements
        if isinstance(source, ObjectDecl) and root in source.names
    )
    if isinstance(initializer, TypeAbstractAlphabet):
        return (
            None
            if initializer.uniquely_decodable
            else f"{read} needs uniquely decodable symbols for {alphabet!r}; "
            f"use {split} with space-separated symbols or require [decoding=unique]"
        )
    assert isinstance(initializer, TypeEnumSet)
    collision = ambiguous_spelling(initializer.elements)
    if collision is None:
        return None
    first, second = collision
    return (
        f"{read} reads text over {alphabet!r}, whose symbols are not uniquely "
        f"decodable: {''.join(first)!r} reads as {render_spelling(first)} and as "
        f"{render_spelling(second)}; write the word's symbols with {split}"
    )


def check_relation_contracts(elaborator: _Elaborator) -> None:
    """Check relation signatures against the checked concrete relation layout."""
    for spec in elaborator.source.syntax.statements:
        if not isinstance(spec, RelationSpec):
            continue
        order = tuple(tape.direction for tape in spec.tapes)
        count = order.count("input")
        alphabets = tuple(
            enumerated_object(elaborator, tape.alphabet) for tape in spec.tapes
        )
        if not order or order != ("input",) * count + ("output",) * (
            len(order) - count
        ):
            elaborator._fail(
                spec,
                "a relation signature has input tapes first and at least one tape",
                code="qiec-relation-signature",
            )
        if any(alphabet is None for alphabet in alphabets):
            elaborator._fail(
                spec,
                "each tape of a relation signature requires an enumerated alphabet",
                code="qiec-relation-signature",
            )
        weights = elaborator._lower_type(spec.weights, ())
        abstract = spec.realization is None and (
            _abstract_weights(elaborator, weights) is not None
        )
        if not abstract and (
            not isinstance(weights, RecordType) or weights.row.tail is not None
        ):
            elaborator._fail(
                spec,
                "a relation signature requires a closed weights record, or a "
                "family of its signature that a realization defines as one",
                code="qiec-relation-signature",
            )
        if spec.realization is None:
            continue
        actual = _relations(elaborator).get(spec.realization)
        if actual is None:
            elaborator._fail(
                spec,
                f"{spec.realization!r} does not denote a relation over enumerated alphabets",
                code="qiec-relation-signature",
            )
        layout = relation_layout(actual.spec)
        algebra = MARKOV if spec.algebra == "markov" else LOG_PROB
        if layout.algebra is not algebra:
            elaborator._fail(
                spec,
                f"expected the {spec.algebra} relation algebra",
                code="qiec-relation-signature",
            )
        if count != layout.input_tapes or alphabets != tuple(
            tape.alphabet.name for tape in layout.tapes
        ):
            elaborator._fail(
                spec,
                "expected the same ordered input and output tape alphabets",
                code="qiec-relation-signature",
            )
        actual_weights = _concrete_weights(elaborator, actual)
        if weights != actual_weights:
            elaborator._fail(
                spec,
                phrase(
                    "expected weights ",
                    mention_type(weights),
                    ", got ",
                    mention_type(actual_weights),
                ),
                code="qiec-relation-signature",
                expected=weights,
                actual=actual_weights,
            )


def _tape_alphabets(relation: TextRelation | _AbstractRelation) -> tuple[str, ...]:
    """The alphabet of each tape of a text relation.

    Parameters
    ----------
    relation : TextRelation | _AbstractRelation
        The relation.

    Returns
    -------
    tuple[str, ...]
        One alphabet's name per tape, in order.
    """
    if isinstance(relation, _AbstractRelation):
        return relation.layout.tapes
    return tuple(tape.alphabet.name for tape in relation_layout(relation.spec).tapes)


def refuse_ambiguous_tape_text(elaborator: _Elaborator) -> None:
    """Refuse each tape's text constructor its alphabet gives no one reading.

    Parameters
    ----------
    elaborator : _Elaborator
        An elaborator whose module's tape constructors are declared.

    Raises
    ------
    QiecDiagnosticError
        If a relation is refused.
    """
    relations = {**_relations(elaborator), **_abstract_relations(elaborator)}
    for name, relation in relations.items():
        for index, alphabet in enumerate(_tape_alphabets(relation)):
            read = member_name(name, f"tape{index}")
            refusal = _raw_text_refusal(
                elaborator, alphabet, read, member_name(name, f"tape{index}_split")
            )
            if refusal is not None:
                constructor = elaborator.constructors[read]
                elaborator.refused_constructors[constructor.id] = refusal


def declare_text_relation_words(elaborator: _Elaborator) -> None:
    """Declare the observation families and records of every text relation.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator, before computation signatures are declared.
    """
    relations = {**_relations(elaborator), **_abstract_relations(elaborator)}
    if relations:
        # `R.sample` draws its seed on the module's canonical Random instance
        elaborator._program_instance(RANDOM_INSTANCE, "Random")
    sequence = std_list(elaborator)
    for name, relation in relations.items():
        declaration = relation.declaration
        alphabet_names = _tape_alphabets(relation)
        if sequence is None:
            for index in range(len(alphabet_names)):
                reads = member_name(name, f"tape{index}_symbols")
                returns = member_name(name, f"symbols{index}")
                elaborator.refused_computations[reads] = (
                    f"{reads} reads a std.data List; import std.data to use it"
                )
                elaborator.refused_computations[returns] = (
                    f"{returns} returns a std.data List; import std.data to use it"
                )
        families: list[TypeExpr] = []
        for index, alphabet in enumerate(alphabet_names):
            family_name = member_name(name, f"Tape{index}")
            constructor_names = (
                member_name(name, f"tape{index}"),
                member_name(name, f"tape{index}_split"),
                member_name(name, f"any{index}"),
            )
            if family_name in elaborator.families or any(
                item in elaborator.constructors for item in constructor_names
            ):
                elaborator._fail(
                    declaration,
                    f"relation tape {index} conflicts with a declaration",
                    code="qiec-relation-declaration",
                )
            family_id = FamilyId.owned(
                elaborator.source.module_name, family_name, "family", family_name
            )
            constructors = tuple(
                ConstructorDecl(
                    id=ConstructorId.derive(family_id, role),
                    family=family_id,
                    name=constructor_name,
                    telescope=(),
                    fields=fields,
                    result_indices=(),
                )
                for constructor_name, role, fields in zip(
                    constructor_names,
                    ("text", "split", "any"),
                    (
                        (FieldDef(name="text", type=STRING),),
                        (FieldDef(name="text", type=STRING),),
                        (),
                    ),
                    strict=True,
                )
            )
            family = FamilyDecl(
                id=family_id,
                name=family_name,
                parameters=(),
                indices=(),
                constructors=tuple(item.id for item in constructors),
            )
            elaborator.families[family_name] = family
            elaborator.registry.register_family(family)
            for constructor in constructors:
                elaborator.constructors[constructor.name] = constructor
                elaborator.registry.register_constructor(constructor)
            families.append(TypeApplication(constructor=family.type_constructor))
        if isinstance(relation, _AbstractRelation):
            weights, counts, path = _signature_records(
                elaborator, relation, tuple(families)
            )
        else:
            adapter = _adapter(
                elaborator, name, relation.spec, relation.alphabets, "weight"
            )
            weights, counts, path = _user_records(
                elaborator, relation, adapter, tuple(families)
            )
        for member, record in (
            ("Weights", weights),
            ("Counts", counts),
            ("Path", path),
        ):
            if not isinstance(record, RecordType):
                # abstract weights are named by their family, not a record
                continue
            record_name = member_name(name, member)
            if (
                record_name in elaborator.record_types
                or record_name in elaborator.families
            ):
                elaborator._fail(
                    declaration,
                    f"relation record {record_name!r} conflicts with a declaration",
                    code="qiec-relation-declaration",
                )
            elaborator.record_types[record_name] = ((), record)


def _adapter(
    elaborator: _Elaborator,
    name: str,
    spec: object,
    alphabets: tuple[tuple[str, ...], ...],
    operation: str,
    tape: int | None = None,
) -> TextRelationQuery:
    """Describe one generated query of a relation.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator, after the observation families are declared.
    name : str
        The relation.
    spec : object
        Its authored specification.
    alphabets : tuple of tuple of str
        The symbol names of each tape.
    operation : str
        The query.
    tape : int or None
        The tape of a rendering.

    Returns
    -------
    TextRelationQuery
        The foreign descriptor.
    """
    fields = weight_fields(spec)
    words = tuple(
        (
            elaborator.constructors[member_name(name, f"tape{index}")].id,
            elaborator.constructors[member_name(name, f"tape{index}_split")].id,
            elaborator.constructors[member_name(name, f"any{index}")].id,
        )
        for index in range(len(alphabets))
    )
    return TextRelationQuery(
        relation=spec,
        alphabets=alphabets,
        words=words,
        fields=tuple(label for label, _ in fields),
        owners=tuple(owner for _, owner in fields),
        operation=operation,  # type: ignore[arg-type]
        tape=tape,
    )


def field_dimensions(
    elaborator: _Elaborator, field: WeightField
) -> tuple[IndexTerm, ...]:
    """The dimensions of an indexed weights field, in written axis order.

    An axis over an enumerated object ranges over the object's symbols as
    a finite type, and an axis over a range of integers is positional.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator, which declares the family of each object an axis
        ranges over.
    field : WeightField
        The field.

    Returns
    -------
    tuple of IndexTerm
        One dimension per written axis.
    """
    dimensions: list[IndexTerm] = []
    for axis in field.axes:
        if axis.symbols is None:
            dimensions.append(IndexLiteral(value=axis.size, sort=NAT))
            continue
        family = symbol_family(elaborator, axis.label)
        assert family is not None
        dimensions.append(
            AxisExtent(
                value=axis.size,
                sort=NAT,
                axis=TypeApplication(constructor=family.type_constructor),
                label=axis.label,
            )
        )
    return tuple(dimensions)


def _field_type(
    elaborator: _Elaborator,
    field: WeightField,
    scalar: TypeExpr,
    selected: int = 0,
) -> TypeExpr:
    """The type of one weights field, or of what remains after selections.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator.
    field : WeightField
        The field.
    scalar : TypeExpr
        The type of one entry.
    selected : int
        The number of leading axes, in the weight's index order, already
        selected.

    Returns
    -------
    TypeExpr
        The scalar, or a tensor over the remaining axes in the weight's
        index order.
    """
    dimensions = field_dimensions(elaborator, field)[selected:]
    if not dimensions:
        return scalar
    return tensor_type(scalar, dimensions)


def _user_records(
    elaborator: _Elaborator,
    relation: TextRelation,
    adapter: TextRelationQuery,
    families: tuple[TypeExpr, ...],
) -> tuple[RecordType, RecordType, RecordType]:
    """Return the weights, counts, and path records a user reads and writes.

    A relation whose slots are its scalar weights has the records of its
    slots. Otherwise a field holds a scalar or, for an indexed weight, a
    tensor over the weight's axes, and constants have no field.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator.
    relation : TextRelation
        The relation and its weights layout.
    adapter : TextRelationQuery
        The descriptor of its slots.
    families : tuple of TypeExpr
        The observation family of each tape.

    Returns
    -------
    tuple of RecordType
        The weights, counts, and path records.
    """
    slots = record_types(adapter, families)
    if relation.flat:
        return slots
    carrier = carrier_type(relation.spec)
    names = sorted(relation.fields)
    weights = RecordType(
        row=TypeRow(
            fields=tuple(
                RowField(
                    label=name,
                    type=_field_type(elaborator, relation.fields[name], carrier),
                )
                for name in names
            )
        )
    )
    counts = RecordType(
        row=TypeRow(
            fields=tuple(
                RowField(
                    label=name,
                    type=_field_type(elaborator, relation.fields[name], REAL),
                )
                for name in names
            )
        )
    )
    path = RecordType(
        row=TypeRow(
            fields=(
                RowField(label="weight", type=carrier),
                RowField(label="counts", type=counts),
                *(
                    RowField(label=f"tape{index}", type=word)
                    for index, word in enumerate(families)
                ),
            )
        )
    )
    return weights, counts, path


def _slot_record(
    elaborator: _Elaborator,
    relation: TextRelation,
    weights: Value,
    slots: TypeExpr,
    constant: Callable[[float, str], Value],
    members: Mapping[str, Value],
) -> Value:
    """Read the request's slot record from the user's weights record.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator.
    relation : TextRelation
        The relation and its weights layout.
    weights : Value
        The user's weights record, cut down to its fields.
    slots : TypeExpr
        The slot record's type.
    constant : callable
        Builds the value of a constant slot from its value and name.
    members : Mapping[str, Value]
        The value of each module member a slot names, by its flat name.

    Returns
    -------
    Value
        One field per slot: the scalar field, the entry of an indexed field,
        the constant, or the member's value.
    """
    carrier = carrier_type(relation.spec)
    assert isinstance(slots, RecordType)
    entries: list[RecordFieldValue] = []
    for row_field in slots.row.fields:
        slot = relation.slots[row_field.label]
        value: Value
        if slot.constant is not None:
            value = constant(slot.constant, row_field.label)
        elif slot.member is not None:
            value = members[slot.member]
        else:
            assert slot.field is not None
            field = relation.fields[slot.field]
            value = FieldProjection(
                record=weights,
                label=slot.field,
                result_type=_field_type(elaborator, field, carrier),
            )
            # the field's axes are laid out in the weight's index order
            for depth, position in enumerate(slot.position):
                value = Gather(
                    value=value,
                    index=LiteralValue(value=position, type=INT),
                    result_type=_field_type(elaborator, field, carrier, depth + 1),
                )
        entries.append(RecordFieldValue(label=row_field.label, value=value))
    return RecordValue(fields=tuple(entries), result_type=slots)


def _user_counts(
    elaborator: _Elaborator, relation: TextRelation, counts: Value, result: RecordType
) -> Value:
    """Rebuild the user's counts record from the slots' counts.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator.
    relation : TextRelation
        The relation and its weights layout.
    counts : Value
        The slots' counts record.
    result : RecordType
        The user's counts record type.

    Returns
    -------
    Value
        A scalar per scalar field and a tensor per indexed field, whose
        entries no arc uses count zero.
    """
    by_entry: dict[tuple[str, tuple[int, ...]], str] = {
        (slot.field, slot.position): name
        for name, slot in relation.slots.items()
        if slot.field is not None
    }

    def entry(name: str, prefix: tuple[int, ...]) -> Value:
        """The counts of one field below a prefix of its positions."""
        field = relation.fields[name]
        if len(prefix) == len(field.shape):
            slot = by_entry.get((name, prefix))
            if slot is None:
                return LiteralValue(value=0.0, type=REAL)
            return FieldProjection(record=counts, label=slot, result_type=REAL)
        size = field.shape[len(prefix)]
        return TensorValue(
            items=tuple(entry(name, (*prefix, index)) for index in range(size)),
            result_type=_field_type(elaborator, field, REAL, len(prefix)),
        )

    return RecordValue(
        fields=tuple(
            RecordFieldValue(label=row_field.label, value=entry(row_field.label, ()))
            for row_field in result.row.fields
        ),
        result_type=result,
    )


def _user_result(
    elaborator: _Elaborator,
    relation: TextRelation,
    operation: str,
    answer: Value,
    result: TypeExpr,
    user_result: TypeExpr,
) -> Value:
    """Convert a request's result over slots into the user's records.

    Parameters
    ----------
    relation : TextRelation
        The relation and its weights layout.
    operation : str
        The query: ``expected_counts``, ``best``, or ``sample``.
    answer : Value
        The request's result.
    result : TypeExpr
        Its type.
    user_result : TypeExpr
        The user's result type.

    Returns
    -------
    Value
        The counts record, or the path record with its counts converted.
    """
    assert isinstance(user_result, RecordType) and isinstance(result, RecordType)
    if operation == "expected_counts":
        return _user_counts(elaborator, relation, answer, user_result)
    slot_types = {row_field.label: row_field.type for row_field in result.row.fields}
    user_types = {
        row_field.label: row_field.type for row_field in user_result.row.fields
    }
    counts = FieldProjection(
        record=answer, label="counts", result_type=slot_types["counts"]
    )
    user_counts = user_types["counts"]
    assert isinstance(user_counts, RecordType)
    return RecordValue(
        fields=tuple(
            RecordFieldValue(
                label=label,
                value=(
                    _user_counts(elaborator, relation, counts, user_counts)
                    if label == "counts"
                    else FieldProjection(
                        record=answer, label=label, result_type=slot_types[label]
                    )
                ),
            )
            for label in user_types
        ),
        result_type=user_result,
    )


def _slots_helper(
    elaborator: _Elaborator,
    name: str,
    relation: TextRelation,
    families: tuple[TypeExpr, ...],
) -> tuple[ComputationSignature, NamedComputation]:
    """Declare the computation that reads a relation's slots from its weights.

    Every query of a relation with indexed or constant weights calls it,
    so the slot record, one field per entry and per constant, is written
    once per relation.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator.
    name : str
        The relation.
    relation : TextRelation
        The relation and its weights layout.
    families : tuple of TypeExpr
        The observation family of each tape.

    Returns
    -------
    tuple
        The computation's signature and its checked body.
    """
    source = elaborator.source
    declaration = relation.declaration
    adapter = _adapter(elaborator, name, relation.spec, relation.alphabets, "weight")
    slot_weights = query_types(adapter, families)[0][len(families)]
    user_weights = _user_records(elaborator, relation, adapter, families)[0]
    computation_name = member_name(name, "__slots")
    path = ("text_relation_queries", name, "__slots")
    if computation_name in elaborator.computation_signatures:
        elaborator._fail(
            declaration,
            f"duplicate computation {computation_name!r}",
            code="qiec-relation-declaration",
        )
    signature = ComputationSignature(
        id=ComputationId.owned(
            source.module_name, computation_name, "computation", computation_name
        ),
        name=computation_name,
        telescope=(),
        parameters=(user_weights,),
        result=slot_weights,
        effects=EMPTY_ROW,
    )
    elaborator.registry.register_computation(signature)
    elaborator.computation_signatures[computation_name] = signature
    carrier = carrier_type(relation.spec)

    def constant(value: float, label: str) -> Value:
        literal = LiteralValue(value=value, type=REAL)
        if carrier == REAL:
            return literal
        return elaborator._primitive(
            "as_weight", (literal,), declaration, (*path, "constant", label)
        )

    weights = Local(name="weights", type=user_weights)
    members = member_weights(elaborator, relation.slots, carrier, declaration, path)
    body: Computation = Return(
        value=_slot_record(
            elaborator,
            relation,
            Var(local=weights),
            slot_weights,
            constant,
            {member: Var(local=local) for member, (local, _) in members.items()},
        )
    )
    for local, call in reversed(members.values()):
        body = Bind(binder=local, first=call, then=body)
    return signature, elaborator._checked_computation(
        signature, (weights,), body, declaration, path
    )


def member_weights(
    elaborator: _Elaborator,
    slots: Mapping[str, WeightSlot],
    carrier: TypeExpr,
    declaration: _RelationDeclaration | QiecStringGraphDecl,
    path: tuple[str | int, ...],
) -> dict[str, tuple[Local, Call]]:
    """The call of each module member a relation's weights name.

    A weight written as a path through a module, `Q.hit`, is the value of
    that member: a pure computation of no arguments whose result is the
    relation's carrier. The slot record binds each member's value once.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator.
    slots : Mapping[str, WeightSlot]
        The relation's slots.
    carrier : TypeExpr
        The relation's carrier: `Real` for a Markov relation, `LogWeight`
        for a log-probability one.
    declaration : _RelationDeclaration or QiecStringGraphDecl
        The relation or string graph, where a refusal is located.
    path : tuple[str | int, ...]
        The structural path of the slot record's computation.

    Returns
    -------
    dict[str, tuple[Local, Call]]
        A local and the call that binds it, by the member's flat name, in
        the order of the names.

    Raises
    ------
    QiecDiagnosticError
        If a member is not a computation, or is not a pure computation of
        no arguments with the carrier as its result.
    """
    names = sorted({slot.member for slot in slots.values() if slot.member is not None})
    result: dict[str, tuple[Local, Call]] = {}
    for position, name in enumerate(names):
        shown = name.replace(":", ".")
        signature = elaborator.computation_signatures.get(name)
        if signature is None:
            elaborator._fail(
                declaration,
                f"weight {shown!r} names no computation of the module, and a "
                "weight that names a module member is a computation's value",
                code="qiec-relation-declaration",
            )
        if (
            signature.telescope
            or signature.parameters
            or signature.result != carrier
            or signature.effects != EMPTY_ROW
        ):
            elaborator._fail(
                declaration,
                phrase(
                    f"weight {shown!r} names a member whose value is the arc weight, "
                    "so it is a pure computation of no arguments returning ",
                    mention_type(carrier),
                    ", `() : ",
                    mention_type(carrier),
                    " !{}`",
                ),
                code="qiec-relation-declaration",
            )
        local = Local(name=f"member{position}", type=carrier)
        result[name] = (
            local,
            Call(
                callee=signature.id,
                name=name,
                static_arguments=(),
                arguments=(),
                result_type=carrier,
                effects=EMPTY_ROW,
                origin=elaborator._origin(declaration, (*path, "member", name), "call"),
            ),
        )
    return result


def _uniform_seed(
    elaborator: _Elaborator,
    declaration: object,
    path: tuple[str | int, ...],
    site: str,
) -> tuple[EffectRequest, EffectRow]:
    """Build the request that draws the seed of a sampled path.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator.
    declaration : object
        The source node.
    path : tuple
        The structural path of the computation.
    site : str
        The site label of the draw, the generated computation's flat name.

    Returns
    -------
    tuple
        The `random.sample` request and the row naming its instance.
    """
    # the seed is drawn on the instance the declaring module makes its own
    instance = elaborator._program_instance(
        _own_instance_name(
            elaborator.instances, site, RANDOM_INSTANCE, elaborator._source_modules
        ),
        "Random",
    )
    random = elaborator._effect("Random")
    assert random is not None
    operation = next(item for item in random.operations if item.name == "sample")
    uniform = elaborator.distribution_families["Uniform"]
    distribution = DistributionValue(
        family=uniform.id,
        name=uniform.name,
        arguments=(
            ("low", LiteralValue(value=0.0, type=REAL)),
            ("high", LiteralValue(value=1.0, type=REAL)),
        ),
        result_type=sampleable_type(REAL),
        origin=elaborator._origin(declaration, (*path, "seed"), "distribution"),
    )
    request = EffectRequest(
        instance=instance.entry.instance,
        effect=instance.entry.effect,
        operation=operation.id,
        static_arguments=(REAL,),
        arguments=(SiteValue(label=site, result_type=site_type(REAL)), distribution),
        result_type=REAL,
        origin=SiteProvenance(
            origin=elaborator._origin(declaration, (*path, "seed"), "effect-request")
        ),
    )
    row = EffectRow(
        entries=(
            RowEntry(instance=instance.entry.instance, effect=instance.entry.effect),
        )
    )
    return request, row


def _query(
    elaborator: _Elaborator,
    name: str,
    declaration: object,
    adapter: TextRelationQuery,
    families: tuple[TypeExpr, ...],
    relation: TextRelation,
    slots_helper: ComputationSignature | None = None,
) -> NamedComputation:
    """Declare and check one generated computation.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator.
    name : str
        The relation.
    declaration : object
        The relation's declaration, for diagnostics.
    adapter : TextRelationQuery
        The foreign descriptor of the computation.
    families : tuple of TypeExpr
        The observation family of each tape.
    relation : TextRelation
        The relation's weights layout.
    slots_helper : ComputationSignature or None
        The computation that reads the slot record from the user's weights,
        for a relation whose slots are not its fields.

    Returns
    -------
    NamedComputation
        The checked computation.
    """
    operation = adapter.operation
    member = operation if adapter.tape is None else f"text{adapter.tape}"
    inputs, result = query_types(adapter, families)
    # the request carries one scalar per weight slot; a relation with
    # indexed or constant weights reads its slots from the user's record
    # and rebuilds its counts from the slots' counts
    layout = None if relation.flat or adapter.tape is not None else relation
    user_weights, user_counts, user_path = _user_records(
        elaborator, relation, adapter, families
    )
    user_result = {
        "expected_counts": user_counts,
        "best": user_path,
        "sample": user_path,
    }.get(operation, result)
    return declare_query(
        elaborator,
        declaration,
        member_name(name, member),
        ("text_relation_queries", name, member),
        adapter,
        inputs,
        result,
        observations=(
            tuple(f"word{index}" for index in range(len(families)))
            if adapter.tape is None
            else ("word",)
        ),
        rendering=adapter.tape is not None,
        layout=layout,
        user_weights=user_weights,
        user_result=user_result,
        slots_helper=slots_helper,
    )


_CONVERSIONS: tuple[Literal["symbols", "from_symbols"], ...] = (
    "from_symbols",
    "symbols",
)
"""The conversions between a tape's words and lists of symbol names."""


def _conversion_member(tape: int, operation: Literal["symbols", "from_symbols"]) -> str:
    """Name a conversion below its relation.

    Parameters
    ----------
    tape : int
        The tape.
    operation : {"symbols", "from_symbols"}
        The conversion.

    Returns
    -------
    str
        ``tapek_symbols`` or ``symbolsk``.
    """
    return f"tape{tape}_symbols" if operation == "from_symbols" else f"symbols{tape}"


def _conversion(
    elaborator: _Elaborator,
    name: str,
    relation: TextRelation,
    family: TypeApplication,
    sequence: StdFamily,
    tape: int,
    operation: Literal["symbols", "from_symbols"],
) -> NamedComputation:
    """Declare one conversion between a tape's words and lists of names.

    ``R.tapek_symbols`` reads a list of symbol names as the word they
    spell; ``R.symbolsk`` renders an observed word as that list.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator.
    name : str
        The relation.
    relation : TextRelation
        The relation's declaration and layout.
    family : TypeApplication
        The tape's word family.
    sequence : StdFamily
        The `std.data` list family.
    tape : int
        The tape.
    operation : {"symbols", "from_symbols"}
        Which conversion to declare.

    Returns
    -------
    NamedComputation
        The checked computation.
    """
    words = (
        elaborator.constructors[member_name(name, f"tape{tape}")].id,
        elaborator.constructors[member_name(name, f"tape{tape}_split")].id,
        elaborator.constructors[member_name(name, f"any{tape}")].id,
    )
    adapter = TapeSymbols(
        relation=name,
        tape=tape,
        alphabet_name=relation_layout(relation.spec).tapes[tape].alphabet.name,
        alphabet=relation.alphabets[tape],
        words=words,
        word_type=family,
        sequence=sequence.constructors,
        sequence_type=sequence.of(STRING),
        operation=operation,
    )
    argument, result = tape_symbols_types(adapter)
    member = _conversion_member(tape, operation)
    return declare_query(
        elaborator,
        relation.declaration,
        member_name(name, member),
        ("text_relation_queries", name, member),
        adapter,
        (argument,),
        result,
        observations=("symbols" if operation == "from_symbols" else "word",),
        rendering=True,
        layout=None,
        user_weights=RecordType(row=TypeRow()),
        user_result=result,
        slots_helper=None,
    )


def require_compute(
    elaborator: _Elaborator, first: object, owner: str, code: str
) -> None:
    """Register the prelude Compute effect exactly once for declared queries."""
    if elaborator.effects.setdefault("Compute", COMPUTE_EFFECT) != COMPUTE_EFFECT:
        elaborator._fail(
            first,
            f"{owner} require the prelude Compute interface",
            code=code,
        )
    if COMPUTE_EFFECT.ref.id not in elaborator.registry.effects:
        elaborator.registry.register_effect(COMPUTE_EFFECT)


def declare_query(
    elaborator: _Elaborator,
    declaration: object,
    computation_name: str,
    path: tuple[str | int, ...],
    adapter: TextRelationQuery
    | TapeSymbols
    | JudgmentQuery
    | StringGraphQuery
    | StringGraphBeliefQuery
    | None,
    inputs: tuple[TypeExpr, ...],
    result: TypeExpr,
    *,
    observations: tuple[str, ...],
    rendering: bool,
    layout: TextRelation | None,
    user_weights: RecordType | TypeApplication,
    user_result: TypeExpr,
    slots_helper: ComputationSignature | None,
    bounds: RecordType = LIMIT_BOUNDS_TYPE,
    settings: tuple[tuple[str, TypeExpr, float | int], ...] = LIMIT_SOLVE_DEFAULTS,
    abstract_operation: str | None = None,
) -> NamedComputation:
    """Declare and check a computation that serves one foreign query.

    A query takes its leading arguments (its observations, and a count or
    candidates where it has them), then any record with at least the
    weights fields, cut down to them, then any record with at least the
    limit bounds, completed with the default of each setting it omits; a
    sample also draws its seed. A rendering or judgment takes only the
    observations.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator.
    declaration : object
        The generating declaration, for diagnostics.
    computation_name : str
        The computation's name.
    path : tuple
        The structural path of the computation.
    adapter : TextRelationQuery, TapeSymbols, JudgmentQuery, StringGraphQuery, or StringGraphBeliefQuery
        The foreign descriptor of the request.
    inputs : tuple of TypeExpr
        The request's argument types.
    result : TypeExpr
        The request's result type.
    observations : tuple of str
        The names of the leading parameters, before the weights.
    rendering : bool
        Whether the computation takes only the observations.
    layout : TextRelation or None
        The weights layout whose slots the request reads, or None when the
        request reads the user's fields.
    user_weights : RecordType | TypeApplication
        The weights record the user passes.
    user_result : TypeExpr
        The result type the user reads.
    slots_helper : ComputationSignature or None
        The computation that reads the slot record from the user's weights,
        when ``layout`` is given.
    bounds : RecordType
        The fields every limits record of the query has.
    settings : tuple
        The fields a limits record may omit, each with its type and
        default; the request receives the bounds and every setting.

    Returns
    -------
    NamedComputation
        The checked computation.
    """
    source = elaborator.source
    limits_type = RecordType(
        row=TypeRow(
            fields=(
                *bounds.row.fields,
                *(RowField(label=label, type=type_) for label, type_, _ in settings),
            )
        )
    )
    operation = adapter.operation if adapter is not None else abstract_operation
    assert operation is not None
    if computation_name in elaborator.computation_signatures:
        elaborator._fail(
            declaration,
            f"duplicate computation {computation_name!r}",
            code="qiec-relation-declaration",
        )
    count = len(observations)
    telescope: tuple[TypeBinder, ...] = ()
    predicates: tuple[RowPredicate, ...] = ()
    if not rendering:
        # any record with at least the weights fields is accepted and cut
        # down to exactly the weights record before the request
        weights = inputs[count] if layout is None else user_weights
        assert isinstance(weights, RecordType | TypeApplication)
        row = TypeVariable(name=_ROW, kind=DATA_ROW)
        # any record with at least the bounds is accepted, and completed
        # with the default of each solve setting it omits
        limits_row = TypeRow(tail=TypeVariable(name=_LIMITS_ROW, kind=DATA_ROW))
        solve = TypeRow(
            fields=tuple(
                RowField(label=label, type=type_) for label, type_, _ in settings
            )
        )
        telescope = (
            *(
                (TypeBinder(name=_ROW, kind=DATA_ROW),)
                if isinstance(weights, RecordType)
                else ()
            ),
            TypeBinder(name=_LIMITS_ROW, kind=DATA_ROW),
        )
        predicates = (
            *(
                (RowContainment(smaller=weights.row, larger=TypeRow(tail=row)),)
                if isinstance(weights, RecordType)
                else ()
            ),
            RowContainment(smaller=bounds.row, larger=limits_row),
            RowOptional(optional=solve, larger=limits_row),
        )
        # abstract weights are taken as their family, whose fields are unknown
        open_weights = (
            RecordType(row=TypeRow(tail=row))
            if isinstance(weights, RecordType)
            else weights
        )
        parameters = (
            *(
                Local(name=label, type=word)
                for label, word in zip(observations, inputs[:count], strict=True)
            ),
            Local(name="weights", type=open_weights),
            Local(name="limits", type=RecordType(row=limits_row)),
        )
        arguments: list[Value] = [Var(local=local) for local in parameters]
        if isinstance(weights, RecordType):
            arguments[count] = RecordRestriction(
                record=Var(local=parameters[count]), result_type=weights
            )
        arguments[count + 1] = RecordDefaults(
            record=Var(local=parameters[count + 1]),
            defaults=RecordValue(
                fields=tuple(
                    RecordFieldValue(
                        label=label, value=LiteralValue(value=value, type=type_)
                    )
                    for label, type_, value in settings
                ),
                result_type=RecordType(row=solve),
            ),
            result_type=limits_type,
        )
    else:
        parameters = tuple(
            Local(name=label, type=type_)
            for label, type_ in zip(observations, inputs, strict=True)
        )
        arguments = [Var(local=local) for local in parameters]
    effects = EMPTY_ROW
    seed: tuple[Local, EffectRequest] | None = None
    if operation == "sample":
        request, effects = _uniform_seed(
            elaborator, declaration, path, computation_name
        )
        seed = (Local(name="seed", type=REAL), request)
        arguments.append(Var(local=seed[0]))
    slots: Local | None = None
    if layout is not None:
        assert slots_helper is not None
        slots = Local(name="slots", type=inputs[count])
        arguments[count] = Var(local=slots)
    signature = ComputationSignature(
        id=ComputationId.owned(
            source.module_name, computation_name, "computation", computation_name
        ),
        name=computation_name,
        telescope=telescope,
        parameters=tuple(local.type for local in parameters),
        result=user_result,
        effects=effects,
        predicates=predicates,
    )
    elaborator.registry.register_computation(signature)
    elaborator.computation_signatures[computation_name] = signature
    if adapter is None:
        # The checking program knows the query's type. Linking replaces
        # this opaque body with the actual relation's checked adapter.
        opaque = Call(
            callee=signature.id,
            name=computation_name,
            static_arguments=tuple(
                TypeRow(tail=TypeVariable(name=binder.name, kind=binder.kind))
                for binder in telescope
            ),
            arguments=tuple(Var(local=parameter) for parameter in parameters),
            result_type=user_result,
            effects=effects,
            origin=elaborator._origin(declaration, path, "abstract-relation-query"),
        )
        return elaborator._checked_computation(
            signature, parameters, opaque, declaration, path
        )
    effect = COMPUTE_EFFECT.apply((product_type(*inputs), result))
    instance = NamedEffectInstance(
        name=member_name(computation_name, "compute"),
        entry=instantiate_effect(
            effect, module=source.module_name, lexical_path=(*path, "instance")
        ),
        origin=elaborator._origin(declaration, (*path, "instance"), "effect-instance"),
    )
    argument_type = product_type(*inputs)
    handler = HandlerDef(
        name=member_name(computation_name, "handler"),
        id=HandlerId.owned(source.module_name, declaration_of(path), *path, "handler"),
        effect=effect,
        clauses=(
            HandlerClauseDef(
                operation=COMPUTE_APPLY,
                grade=ResumptionGrade.LINEAR,
                parameters=(Local(name="argument", type=argument_type),),
            ),
        ),
        input_type=result,
        output_type=result,
        foreign=adapter,
    )
    if instance.name in elaborator.instances or handler.name in elaborator.handlers:
        elaborator._fail(
            declaration,
            f"generated query {computation_name!r} conflicts with an attachment",
            code="qiec-relation-declaration",
        )
    elaborator.instances[instance.name] = instance
    elaborator.handlers[handler.name] = handler
    elaborator.registry.register_handler(handler)

    apply = EffectRequest(
        instance=instance.entry.instance,
        effect=effect,
        operation=COMPUTE_APPLY,
        static_arguments=(),
        arguments=(TupleValue(items=tuple(arguments), result_type=argument_type),),
        result_type=result,
        origin=SiteProvenance(
            origin=elaborator._origin(declaration, (*path, "apply"), "effect-request")
        ),
    )
    body: Computation = Handle(
        instance=instance.entry.instance,
        handler=handler.id,
        computation=Perform(request=apply),
    )
    if layout is not None and user_result is not result:
        answer = Local(name="answer", type=result)
        body = Bind(
            binder=answer,
            first=body,
            then=Return(
                value=_user_result(
                    elaborator,
                    layout,
                    operation,
                    Var(local=answer),
                    result,
                    user_result,
                )
            ),
        )
    if slots is not None:
        assert slots_helper is not None
        body = Bind(
            binder=slots,
            first=Call(
                callee=slots_helper.id,
                name=slots_helper.name,
                static_arguments=(),
                arguments=(
                    RecordRestriction(
                        record=Var(local=parameters[count]),
                        result_type=user_weights,
                    ),
                ),
                result_type=slots_helper.result,
                effects=EMPTY_ROW,
                origin=elaborator._origin(declaration, (*path, "slots"), "call"),
            ),
            then=body,
        )
    if seed is not None:
        body = Bind(binder=seed[0], first=Perform(request=seed[1]), then=body)
    return elaborator._checked_computation(
        signature, parameters, body, declaration, path
    )


def _abstract_queries(elaborator: _Elaborator) -> tuple[NamedComputation, ...]:
    """Type demanded queries of a relation without constructing its topology."""
    bodies: list[NamedComputation] = []
    for name, relation in _abstract_relations(elaborator).items():
        words = tuple(
            TypeApplication(
                constructor=elaborator.families[
                    member_name(name, f"Tape{index}")
                ].type_constructor
            )
            for index in range(len(relation.layout.tapes))
        )
        weights, counts, path = _signature_records(elaborator, relation, words)
        carrier = REAL if relation.layout.algebra is MARKOV else LOG_WEIGHT
        results = {
            "weight": carrier,
            "expected_counts": counts,
            "best": path,
            "sample": path,
            "entropy": REAL,
        }
        if relation.layout.input_tapes < len(relation.layout.tapes):
            results["log_prob"] = LOG_WEIGHT
        for member, result in results.items():
            qualified = member_name(name, member)
            if qualified not in elaborator.demanded_members:
                continue
            inputs = (*words, weights, LIMITS_TYPE)
            if member == "sample":
                inputs = (*inputs, REAL)
            bodies.append(
                declare_query(
                    elaborator,
                    relation.declaration,
                    qualified,
                    ("text_relation_queries", name, member),
                    None,
                    inputs,
                    result,
                    observations=tuple(f"word{index}" for index in range(len(words))),
                    rendering=False,
                    layout=None,
                    user_weights=weights,
                    user_result=result,
                    slots_helper=None,
                    abstract_operation=member,
                )
            )
        for index, word in enumerate(words):
            member = f"text{index}"
            qualified = member_name(name, member)
            if qualified in elaborator.demanded_members:
                bodies.append(
                    declare_query(
                        elaborator,
                        relation.declaration,
                        qualified,
                        ("text_relation_queries", name, member),
                        None,
                        (word,),
                        STRING,
                        observations=("word",),
                        rendering=True,
                        layout=None,
                        user_weights=weights,
                        user_result=STRING,
                        slots_helper=None,
                        abstract_operation="text",
                    )
                )
    return tuple(bodies)


def declare_text_relation_queries(
    elaborator: _Elaborator,
) -> tuple[NamedComputation, ...]:
    """Declare and check the demanded queries and renderings of text relations.

    A member is declared when the module names it or a caller asks for it
    (`_Elaborator.demanded_members`); a relation whose weights are not its
    fields also gets the helper that reads its slots, when a demanded query
    reads them.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator, after the observation families are declared.

    Returns
    -------
    tuple of NamedComputation
        The checked computations.
    """
    abstract = _abstract_queries(elaborator)
    relations = _relations(elaborator)
    if not relations:
        return abstract
    require_compute(
        elaborator,
        next(iter(relations.values())).declaration,
        "text relation queries",
        "qiec-relation-declaration",
    )
    bodies: list[NamedComputation] = []
    for name, relation in relations.items():
        declaration, spec, alphabets = (
            relation.declaration,
            relation.spec,
            relation.alphabets,
        )
        families = tuple(
            TypeApplication(
                constructor=elaborator.families[
                    member_name(name, f"Tape{index}")
                ].type_constructor
            )
            for index in range(len(alphabets))
        )
        layout = relation_layout(spec)
        demanded = elaborator.demanded_members
        renderings = [
            index
            for index in range(len(alphabets))
            if member_name(name, f"text{index}") in demanded
        ]
        conversions: list[tuple[int, Literal["symbols", "from_symbols"]]] = [
            (index, operation)
            for index in range(len(alphabets))
            for operation in _CONVERSIONS
            if member_name(name, _conversion_member(index, operation)) in demanded
        ]
        operations = [
            operation
            for operation in TEXT_RELATION_QUERIES
            if member_name(name, operation) in demanded
            and not (
                operation == "log_prob" and layout.input_tapes == len(layout.tapes)
            )
            and not (
                operation == "expected_arc_counts"
                and not isinstance(spec, RationalRelationSpec)
            )
        ]
        helper = None
        if not relation.flat and operations:
            helper, body = _slots_helper(elaborator, name, relation, families)
            bodies.append(body)
        sequence = std_list(elaborator)
        if sequence is not None:
            bodies.extend(
                _conversion(
                    elaborator,
                    name,
                    relation,
                    families[index],
                    sequence,
                    index,
                    operation,
                )
                for index, operation in conversions
            )
        for index in renderings:
            adapter = _adapter(elaborator, name, spec, alphabets, "text", index)
            bodies.append(
                _query(
                    elaborator, name, declaration, adapter, families, relation, helper
                )
            )
        for operation in operations:
            adapter = _adapter(elaborator, name, spec, alphabets, operation)
            bodies.append(
                _query(
                    elaborator, name, declaration, adapter, families, relation, helper
                )
            )
    return (*abstract, *bodies)
