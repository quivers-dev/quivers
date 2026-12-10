"""The checked contract of the generated queries of source-declared relations.

A relation whose tapes have enumerated symbol alphabets generates checked
queries over observations, a weights record, and limits. This module
gives what checking and lowering those queries read: a relation's tape
layout and weights record, the argument and result types of each query,
and the recheck of a module's handler against its declared contract. The
module that serves the queries is `quivers.qiec._text_relation`, which
the execution of a module reaches when it installs a relation handler.
"""

from __future__ import annotations

from quivers.core.algebras import LOG_PROB
from quivers.core.relations.switches import ClosureOptions
from quivers.qiec._relation_operations import _RelationInterface
from quivers.qiec.builtins import COMPUTE, COMPUTE_APPLY
from quivers.qiec.canonical import LOG_WEIGHT, tensor_type
from quivers.qiec.checking import KernelError, KernelRegistry
from quivers.qiec.contracts import ParameterId
from quivers.qiec.effects import EMPTY_ROW, HandlerDef, ResumptionGrade
from quivers.qiec.foreign import TapeSymbols, TextRelationQuery
from quivers.qiec.identifiers import ConstructorId
from quivers.qiec.kinds import NAT
from quivers.qiec.relation_cascades import RelationCascadeSpec, RelationCascadeStep
from quivers.qiec.relation_composition import ComposedRelationSpec
from quivers.qiec.relation_transforms import (
    BinaryRelationTransformSpec,
    UnaryRelationTransformSpec,
)
from quivers.qiec.relations import RationalRelationSpec
from quivers.qiec.types import (
    INT,
    REAL,
    STRING,
    UNIT,
    IndexLiteral,
    RecordType,
    RowField,
    TypeApplication,
    TypeExpr,
    TypeRow,
    product_type,
)

LIMIT_BOUNDS_TYPE = RecordType(
    row=TypeRow(
        fields=(
            RowField(label="states", type=INT),
            RowField(label="work", type=INT),
            RowField(label="closure", type=INT),
        )
    )
)
"""The fields every limits record has: the bounds on machine size and work."""

LIMIT_SOLVE_DEFAULTS: tuple[tuple[str, TypeExpr, float | int], ...] = (
    ("iterations", INT, ClosureOptions().iterations),
    ("tolerance", REAL, ClosureOptions().tolerance),
)
"""The fields a limits record may omit, each with its type and default.

The defaults are the engine's own iterative-solve settings, so a record
without them solves as the engine does by default."""

LIMITS_TYPE = RecordType(
    row=TypeRow(
        fields=(
            *LIMIT_BOUNDS_TYPE.row.fields,
            *(
                RowField(label=label, type=type_)
                for label, type_, _ in LIMIT_SOLVE_DEFAULTS
            ),
        )
    )
)
"""The record of query limits that `std.strings.Limits` names, as a query
request receives it: the bounds and the iterative-solve settings."""


def relation_layout(relation: object) -> _RelationInterface:
    """Return the typed tape layout of an authored relation.

    Parameters
    ----------
    relation : object
        A primitive specification or a derived recipe.

    Returns
    -------
    _RelationInterface
        The result tapes, the input arity, and the scalar algebra.

    Raises
    ------
    TypeError
        If the value is not an authored relation specification.
    """
    if isinstance(relation, RationalRelationSpec):
        return _RelationInterface.of(relation)
    if isinstance(relation, RelationCascadeSpec):
        return relation._layout
    if isinstance(
        relation,
        UnaryRelationTransformSpec | BinaryRelationTransformSpec,
    ):
        return relation._layout()
    if isinstance(relation, ComposedRelationSpec):
        return as_cascade(relation)._layout
    raise TypeError("a text relation query requires an authored relation")


def as_cascade(relation: object) -> RelationCascadeSpec:
    """Express any authored relation as a cascade whose last step is the result.

    Parameters
    ----------
    relation : object
        A primitive specification or a derived recipe.

    Returns
    -------
    RelationCascadeSpec
        The same relation as one acyclic step table.

    Raises
    ------
    TypeError
        If the value is not an authored relation specification.
    """
    if isinstance(relation, RelationCascadeSpec):
        return relation
    if isinstance(relation, RationalRelationSpec):
        return RelationCascadeSpec(
            steps=(RelationCascadeStep(name="relation", primitive=relation),)
        )
    if isinstance(relation, ComposedRelationSpec):
        operands = (relation.left, relation.right)
        operation = "compose"
        extra: dict[str, object] = {}
    elif isinstance(relation, BinaryRelationTransformSpec):
        operands = (relation.left, relation.right)
        operation = relation.operation
        extra = {
            "positions": relation.shared_tapes or (),
            "keep_shared": relation.keep_shared,
        }
    elif isinstance(relation, UnaryRelationTransformSpec):
        operands = (relation.source,)
        operation = relation.operation
        extra = {"positions": relation.positions, "word": relation.word}
    else:
        raise TypeError("a text relation query requires an authored relation")
    steps = tuple(
        RelationCascadeStep(name=f"operand{index}", primitive=operand)
        for index, operand in enumerate(operands)
    )
    return RelationCascadeSpec(
        steps=(
            *steps,
            RelationCascadeStep(
                name="result",
                operation=operation,  # type: ignore[arg-type]
                operands=tuple(range(len(steps))),
                **extra,  # type: ignore[arg-type]
            ),
        )
    )


def weight_fields(
    relation: object, *, constants: bool = False
) -> tuple[tuple[str, ParameterId], ...]:
    """Return the weights record of an authored relation.

    A derived relation has the weights of every primitive it reaches.
    A name used by several primitives denotes one identity and one field.
    A constant slot is held by its specification and is not a field.

    Parameters
    ----------
    relation : object
        A primitive specification or a derived recipe.
    constants : bool
        Whether to include the constant slots too, which is the slot
        layout the evaluator binds.

    Returns
    -------
    tuple of pairs
        Each field label with its original identity, in label order.

    Raises
    ------
    ValueError
        If one name denotes two identities.
    """
    owners: dict[str, ParameterId] = {}
    fixed = slot_constants(relation)
    for step in as_cascade(relation).steps:
        if step.primitive is None:
            continue
        for name, identity in zip(
            step.primitive.weight_names, step.primitive.weight_parameters, strict=True
        ):
            if owners.setdefault(name, identity) != identity:
                raise ValueError(f"weight {name!r} names two weight identities")
    if not constants:
        for name in fixed:
            del owners[name]
    return tuple(sorted(owners.items()))


def slot_constants(relation: object) -> dict[str, float]:
    """Return the constant slots of an authored relation and their values.

    Parameters
    ----------
    relation : object
        A primitive specification or a derived recipe.

    Returns
    -------
    dict
        Each constant slot's name and its value in the relation's carrier
        (a probability for Markov, a log probability for LogProb).

    Raises
    ------
    ValueError
        If one name is a constant in one primitive and live or another
        constant in another.
    """
    values: dict[str, float | None] = {}
    for step in as_cascade(relation).steps:
        if step.primitive is None:
            continue
        for name, value in zip(
            step.primitive.weight_names, step.primitive.slot_constants, strict=True
        ):
            if values.setdefault(name, value) != value:
                raise ValueError(f"weight {name!r} is constant in one relation only")
    return {name: value for name, value in values.items() if value is not None}


def carrier_type(relation: object) -> TypeExpr:
    """Return the scalar carrier of an authored relation's weights.

    Parameters
    ----------
    relation : object
        A primitive specification or a derived recipe.

    Returns
    -------
    TypeExpr
        `LogWeight` for LogProb and `Real` for Markov.
    """
    return LOG_WEIGHT if relation_layout(relation).algebra is LOG_PROB else REAL


def record_types(
    adapter: TextRelationQuery, words: tuple[TypeExpr, ...]
) -> tuple[RecordType, RecordType, RecordType]:
    """Return the weights, counts, and path record types of a relation.

    Parameters
    ----------
    adapter : TextRelationQuery
        The descriptor of the relation.
    words : tuple[TypeExpr, ...]
        The nominal observation type of each tape.

    Returns
    -------
    tuple of RecordType
        The weights, counts, and path records.
    """
    carrier = carrier_type(adapter.relation)
    weights = RecordType(
        row=TypeRow(
            fields=tuple(RowField(label=name, type=carrier) for name in adapter.fields)
        )
    )
    counts = RecordType(
        row=TypeRow(
            fields=tuple(RowField(label=name, type=REAL) for name in adapter.fields)
        )
    )
    path = RecordType(
        row=TypeRow(
            fields=(
                RowField(label="weight", type=carrier),
                RowField(label="counts", type=counts),
                *(
                    RowField(label=f"tape{index}", type=word)
                    for index, word in enumerate(words)
                ),
            )
        )
    )
    return weights, counts, path


def query_types(
    adapter: TextRelationQuery, words: tuple[TypeExpr, ...]
) -> tuple[tuple[TypeExpr, ...], TypeExpr]:
    """Return the request's argument types and result type.

    Parameters
    ----------
    adapter : TextRelationQuery
        The descriptor of the relation and operation.
    words : tuple[TypeExpr, ...]
        The nominal observation type of each tape.

    Returns
    -------
    tuple
        The argument types in order and the result type.
    """
    if adapter.operation == "text":
        assert adapter.tape is not None
        return (words[adapter.tape],), STRING
    weights, counts, path = record_types(adapter, words)
    inputs = (*words, weights, LIMITS_TYPE)
    if adapter.operation == "sample":
        return (*inputs, REAL), path
    results: dict[str, TypeExpr] = {
        "weight": carrier_type(adapter.relation),
        "log_prob": LOG_WEIGHT,
        "expected_counts": counts,
        "expected_arc_counts": tensor_type(
            REAL,
            (IndexLiteral(value=len(getattr(adapter.relation, "arcs", ())), sort=NAT),),
        ),
        "best": path,
        "entropy": REAL,
    }
    return inputs, results[adapter.operation]


def first_order_type(type_: TypeExpr) -> TypeExpr:
    """Return the first-order encoding of a query type.

    The first-order translation of a module encodes a record as the tuple
    of its fields in label order: no field is `Unit`, one field is the
    field itself.

    Parameters
    ----------
    type_ : TypeExpr
        A query's argument or result type.

    Returns
    -------
    TypeExpr
        The type with every record encoded.
    """
    if isinstance(type_, RecordType):
        fields = tuple(first_order_type(field.type) for field in type_.row.fields)
        if not fields:
            return UNIT
        return fields[0] if len(fields) == 1 else product_type(*fields)
    if isinstance(type_, TypeApplication) and type_.arguments:
        return type_.with_(
            arguments=tuple(
                first_order_type(argument)  # type: ignore[arg-type]
                if isinstance(argument, RecordType | TypeApplication)
                else argument
                for argument in type_.arguments
            )
        )
    return type_


def word_family(
    words: tuple[ConstructorId, ConstructorId, ConstructorId], registry: KernelRegistry
) -> TypeApplication:
    """Return the nominal observation family of a tape or variable.

    Parameters
    ----------
    words : tuple of ConstructorId
        The text, split, and unobserved constructors.
    registry : KernelRegistry
        The module's resolved declarations.

    Returns
    -------
    TypeApplication
        The family's type.

    Raises
    ------
    KernelError
        If the constructors are not exactly a closed family of two text
        readings and one unobserved word.
    """
    text, split, unobserved = words
    constructors = [registry.constructors.get(item) for item in (text, split)]
    absent = registry.constructors.get(unobserved)
    family = (
        None
        if constructors[0] is None
        else registry.families.get(constructors[0].family)
    )
    if (
        family is None
        or absent is None
        or not family.closed
        or set(family.constructors) != {text, split, unobserved}
        or family.parameters
        or family.indices
        or any(
            constructor is None
            or constructor.family != family.id
            or constructor.telescope
            or constructor.result_indices
            or tuple(field.type for field in constructor.fields) != (STRING,)
            for constructor in constructors
        )
        or absent.family != family.id
        or absent.fields
        or absent.telescope
    ):
        raise KernelError(
            "a word of a tape or variable requires a nominal observation family"
        )
    return TypeApplication(constructor=family.type_constructor)


def validate_text_relation(
    definition: HandlerDef, adapter: TextRelationQuery, registry: KernelRegistry
) -> None:
    """Recheck that the portable handler has the exact declared relation contract.

    Parameters
    ----------
    definition : HandlerDef
        The enclosing module's checked handler.
    adapter : TextRelationQuery
        The handler's portable relation semantics.
    registry : KernelRegistry
        The module's resolved declarations.

    Raises
    ------
    KernelError
        The declared handler does not preserve its nominal tape and Compute
        types.
    """
    words = tuple(word_family(item, registry) for item in adapter.words)
    inputs, result = query_types(adapter, words)
    if definition.effect != COMPUTE.with_(arguments=(product_type(*inputs), result)):
        # a first-order module encodes every record of the contract
        inputs = tuple(first_order_type(item) for item in inputs)
        result = first_order_type(result)
    require_compute_signature(
        definition, product_type(*inputs), result, "text relation query"
    )


def require_compute_signature(
    definition: HandlerDef, argument: TypeExpr, result: TypeExpr, what: str
) -> None:
    """Require a foreign handler to serve one once-resuming Compute request.

    Parameters
    ----------
    definition : HandlerDef
        The checked handler.
    argument : TypeExpr
        The request's argument type.
    result : TypeExpr
        The request's result type.
    what : str
        What the handler serves, as the refusal names it.

    Raises
    ------
    KernelError
        If the handler's effect, clause, or types are not exactly those.
    """
    if (
        definition.implementation != "foreign"
        or definition.effect != COMPUTE.with_(arguments=(argument, result))
        or definition.input_type != result
        or definition.output_type != result
        or len(definition.clauses) != 1
        or definition.clauses[0].operation != COMPUTE_APPLY
        or definition.clauses[0].grade != ResumptionGrade.LINEAR
        or tuple(local.type for local in definition.clauses[0].parameters)
        != (argument,)
        or definition.parameters
        or definition.telescope
        or definition.introduced != EMPTY_ROW
        or not definition.total
        or definition.forwards_unknown
        or definition.return_clause is not None
    ):
        raise KernelError(f"{what} requires its once-resuming Compute signature")


def tape_symbols_types(adapter: TapeSymbols) -> tuple[TypeExpr, TypeExpr]:
    """Return a conversion's argument and result types.

    Parameters
    ----------
    adapter : TapeSymbols
        The conversion.

    Returns
    -------
    tuple of TypeExpr
        The argument type and the result type.
    """
    if adapter.operation == "symbols":
        return adapter.word_type, adapter.sequence_type
    return adapter.sequence_type, adapter.word_type


def validate_tape_symbols(
    definition: HandlerDef, adapter: TapeSymbols, registry: KernelRegistry
) -> None:
    """Recheck that a conversion's handler has its exact contract.

    Parameters
    ----------
    definition : HandlerDef
        The checked handler.
    adapter : TapeSymbols
        Its conversion.
    registry : KernelRegistry
        The module's resolved declarations.

    Raises
    ------
    KernelError
        If the word constructors are not the tape's family, the list type
        is not a list of strings, or the handler's signature differs.
    """
    if word_family(adapter.words, registry) != adapter.word_type:
        raise KernelError("tape symbols require the tape's word family")
    if adapter.sequence_type.arguments != (STRING,):
        raise KernelError("tape symbols are read and written as a list of String")
    argument, result = tape_symbols_types(adapter)
    require_compute_signature(
        definition, product_type(argument), result, "tape symbol conversion"
    )


__all__ = [
    "LIMITS_TYPE",
    "LIMIT_BOUNDS_TYPE",
    "LIMIT_SOLVE_DEFAULTS",
    "as_cascade",
    "carrier_type",
    "first_order_type",
    "query_types",
    "record_types",
    "relation_layout",
    "require_compute_signature",
    "slot_constants",
    "tape_symbols_types",
    "validate_tape_symbols",
    "validate_text_relation",
    "weight_fields",
    "word_family",
]
