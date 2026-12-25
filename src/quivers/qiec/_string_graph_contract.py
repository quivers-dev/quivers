"""The checked contract of the generated queries of string graphs.

This module gives what checking and lowering a string graph's queries
read: the limits of its queries, its argument and result types, and the
recheck of a module's handler against its declared contract. It needs no
NumPy; the module that serves the queries is
`quivers.qiec._string_graph_queries`.
"""

from __future__ import annotations


from quivers.qiec._text_relation_contract import (
    LIMIT_BOUNDS_TYPE,
    LIMIT_SOLVE_DEFAULTS,
    LIMITS_TYPE,
    carrier_type,
    first_order_type,
    relation_layout,
    word_family,
)
from quivers.qiec.canonical import COMPUTE, COMPUTE_APPLY, LOG_WEIGHT
from quivers.qiec.checking import KernelError, KernelRegistry
from quivers.qiec.effects import EMPTY_ROW, HandlerDef, ResumptionGrade
from quivers.qiec.foreign import StringGraphBeliefQuery, StringGraphQuery
from quivers.qiec.identifiers import ConstructorId
from quivers.qiec.types import (
    INT,
    REAL,
    STRING,
    RecordType,
    RowField,
    TypeApplication,
    TypeExpr,
    TypeRow,
    product_type,
)


type GraphQuery = StringGraphQuery | StringGraphBeliefQuery
"""A foreign descriptor of a generated string graph query."""


BELIEF_SOLVE_DEFAULTS: tuple[tuple[str, TypeExpr, float | int], ...] = (
    *LIMIT_SOLVE_DEFAULTS,
    ("damping", REAL, 0.0),
)
"""The settings a belief query's limits may omit, each with its type and default.

Besides the iterative-solve settings of every query, the fraction of the
previous message mixed into each update, which is none by default."""


BELIEF_BOUNDS_TYPE = RecordType(
    row=TypeRow(
        fields=(
            *LIMIT_BOUNDS_TYPE.row.fields,
            RowField(label="beam", type=INT),
            RowField(label="entries", type=INT),
        )
    )
)
"""The fields every belief query's limits have: the bounds of each relation
query, the words each message keeps, and the factor table entries."""


BELIEF_LIMITS_TYPE = RecordType(
    row=TypeRow(
        fields=(
            *BELIEF_BOUNDS_TYPE.row.fields,
            *(
                RowField(label=label, type=type_)
                for label, type_, _ in BELIEF_SOLVE_DEFAULTS
            ),
        )
    )
)
"""The limits a belief request receives: its bounds and every setting."""


def _carrier(adapter: GraphQuery) -> TypeExpr:
    """The scalar carrier of a graph's weights.

    Parameters
    ----------
    adapter : GraphQuery
        The descriptor of the graph.

    Returns
    -------
    TypeExpr
        `LogWeight` for LogProb factors and `Real` for Markov ones.
    """
    if isinstance(adapter, StringGraphQuery):
        return carrier_type(adapter.components[0].relation)
    return carrier_type(adapter.factors[0].relation)


def ranked_type(word: TypeApplication) -> RecordType:
    """Return the record of one ranked word of a variable.

    Parameters
    ----------
    word : TypeApplication
        The variable's observation family.

    Returns
    -------
    RecordType
        The word and its conditional log probability.
    """
    return RecordType(
        row=TypeRow(
            fields=(
                RowField(label="log_prob", type=LOG_WEIGHT),
                RowField(label="word", type=word),
            )
        )
    )


def string_graph_candidates_type(adapter: StringGraphBeliefQuery) -> RecordType:
    """Return the record of candidate words a belief query reads.

    Parameters
    ----------
    adapter : StringGraphBeliefQuery
        The descriptor of the graph.

    Returns
    -------
    RecordType
        One field per variable without a fixed word, a list of its words.
    """
    return RecordType(
        row=TypeRow(
            fields=tuple(
                RowField(label=name, type=adapter.ranked_list.with_(arguments=(word,)))
                for name, word, fixed in zip(
                    adapter.variables,
                    adapter.word_types,
                    adapter.observed,
                    strict=True,
                )
                if fixed is None
            )
        )
    )


def string_graph_record_types(
    adapter: GraphQuery,
) -> tuple[RecordType, RecordType, RecordType, RecordType, RecordType]:
    """Return the record types a graph's queries read and return.

    Parameters
    ----------
    adapter : GraphQuery
        The descriptor of the graph.

    Returns
    -------
    tuple of RecordType
        The observations (one field per variable without a fixed word),
        the weights, the counts, the words (one field per variable), and
        the path (its weight, counts, and words).
    """
    carrier = _carrier(adapter)
    observations = RecordType(
        row=TypeRow(
            fields=tuple(
                RowField(label=name, type=word)
                for name, word, fixed in zip(
                    adapter.variables,
                    adapter.word_types,
                    adapter.observed,
                    strict=True,
                )
                if fixed is None
            )
        )
    )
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
    words = RecordType(
        row=TypeRow(
            fields=tuple(
                RowField(label=name, type=word)
                for name, word in zip(
                    adapter.variables, adapter.word_types, strict=True
                )
            )
        )
    )
    path = RecordType(
        row=TypeRow(
            fields=(
                RowField(label="weight", type=carrier),
                RowField(label="counts", type=counts),
                RowField(label="words", type=words),
            )
        )
    )
    return observations, weights, counts, words, path


def string_graph_query_types(
    adapter: GraphQuery,
) -> tuple[tuple[TypeExpr, ...], TypeExpr]:
    """Return a graph request's argument types and result type.

    Parameters
    ----------
    adapter : GraphQuery
        The descriptor of the graph and operation.

    Returns
    -------
    tuple
        The argument types in order and the result type.
    """
    # a rendering reads one word, so it has a type on a graph with no forest
    if isinstance(adapter, StringGraphQuery) and adapter.operation == "text":
        assert adapter.variable is not None
        return (adapter.word_types[adapter.variable],), STRING
    observations, weights, counts, _, path = string_graph_record_types(adapter)
    if isinstance(adapter, StringGraphBeliefQuery):
        candidates = string_graph_candidates_type(adapter)
        return (
            candidates,
            observations,
            weights,
            BELIEF_LIMITS_TYPE,
        ), adapter.ranked_list
    inputs: tuple[TypeExpr, ...] = (observations, weights, LIMITS_TYPE)
    if adapter.operation == "sample":
        return (*inputs, REAL), path
    if adapter.operation == "rank":
        assert adapter.ranked_list is not None
        return (INT, *inputs), adapter.ranked_list
    results: dict[str, TypeExpr] = {
        "weight": _carrier(adapter),
        "log_prob": LOG_WEIGHT,
        "expected_counts": counts,
        "best": path,
        "entropy": REAL,
    }
    return inputs, results[adapter.operation]


def _validate_ranked(
    ranked: tuple[ConstructorId, ConstructorId],
    ranked_list: TypeApplication,
    registry: KernelRegistry,
) -> None:
    """Check that a ranking's list type has the constructors it builds with.

    Parameters
    ----------
    ranked : tuple of ConstructorId
        The empty and the extending constructor.
    ranked_list : TypeApplication
        The list type.
    registry : KernelRegistry
        The module's resolved declarations.

    Raises
    ------
    KernelError
        The family is not a list of the ranked records with those
        constructors.
    """
    try:
        family = registry.family_for_type(ranked_list)
    except (KeyError, ValueError, TypeError) as error:
        raise KernelError(
            "a ranking requires its declared list family", "qiec-foreign"
        ) from error
    empty, extend = ranked
    declared = {
        item.id: item
        for item in registry.constructors.values()
        if item.family == family.id
    }
    if (
        set(declared) != {empty, extend}
        or declared[empty].fields
        or len(declared[extend].fields) != 2
        or len(ranked_list.arguments) != 1
    ):
        raise KernelError(
            "a ranking requires a list family of its ranked records", "qiec-foreign"
        )


def validate_string_graph(
    definition: HandlerDef, adapter: GraphQuery, registry: KernelRegistry
) -> None:
    """Recheck that the portable handler has the exact declared graph contract.

    Parameters
    ----------
    definition : HandlerDef
        The enclosing module's checked handler.
    adapter : GraphQuery
        The handler's portable graph semantics.
    registry : KernelRegistry
        The module's resolved declarations.

    Raises
    ------
    KernelError
        The declared handler does not preserve its nominal word, list,
        and Compute types.
    """
    for words, word_type in zip(adapter.words, adapter.word_types, strict=True):
        if word_family(words, registry) != word_type:
            raise KernelError(
                "a string graph variable requires its nominal observation family",
                "qiec-foreign",
            )
    relations = (
        adapter.factors
        if isinstance(adapter, StringGraphBeliefQuery)
        else adapter.components
    )
    for relation in relations:
        if (
            relation_layout(relation.relation).algebra
            is not relation_layout(relations[0].relation).algebra
        ):
            raise KernelError(
                "string graph factors require one shared algebra", "qiec-foreign"
            )
    if adapter.ranked is not None:
        assert adapter.ranked_list is not None
        _validate_ranked(adapter.ranked, adapter.ranked_list, registry)
    inputs, result = string_graph_query_types(adapter)
    if definition.effect != COMPUTE.with_(arguments=(product_type(*inputs), result)):
        # a first-order module encodes every record of the contract
        inputs = tuple(first_order_type(item) for item in inputs)
        result = first_order_type(result)
    argument = product_type(*inputs)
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
        raise KernelError(
            "string graph query requires its once-resuming Compute signature",
            "qiec-foreign",
        )


__all__ = [
    "BELIEF_BOUNDS_TYPE",
    "BELIEF_LIMITS_TYPE",
    "BELIEF_SOLVE_DEFAULTS",
    "GraphQuery",
    "ranked_type",
    "string_graph_candidates_type",
    "string_graph_query_types",
    "string_graph_record_types",
    "validate_string_graph",
]
