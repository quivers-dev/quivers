"""Reference-machine attachment for source-declared text relation queries."""

from __future__ import annotations

from functools import lru_cache

import torch

from quivers.core.algebras import LOG_PROB, REAL as REAL_ALGEBRA
from quivers.qiec.builtins import COMPUTE, COMPUTE_APPLY, compute_handler
from quivers.qiec.canonical import LOG_WEIGHT, tensor_type
from quivers.qiec.checking import KernelError, KernelRegistry
from quivers.qiec.effects import EMPTY_ROW, HandlerDef, ResumptionGrade
from quivers.qiec.evaluator import ClauseContext, RuntimeConstructor, RuntimeHandler
from quivers.qiec.foreign import TextRelationQuery
from quivers.qiec.kinds import NAT
from quivers.qiec.numbers import host_index
from quivers.qiec.relations import (
    ConditionedRelation,
    RationalRelationSpec,
    RelationTapeWord,
)
from quivers.qiec.types import (
    INT,
    REAL,
    STRING,
    IndexLiteral,
    TypeApplication,
    TypeExpr,
    product_type,
)


def _vector(element: TypeExpr, length: int) -> TypeExpr:
    """Construct a vector over a positional axis.

    Parameters
    ----------
    element : TypeExpr
        The type of each element.
    length : int
        The size of the positional axis.

    Returns
    -------
    TypeExpr
        The corresponding statically shaped tensor type.
    """
    return tensor_type(element, (IndexLiteral(value=length, sort=NAT),))


def query_types(
    adapter: TextRelationQuery, words: tuple[TypeExpr, ...]
) -> tuple[tuple[TypeExpr, ...], TypeExpr]:
    """Return the argument types and result type for the selected query.

    Parameters
    ----------
    adapter : TextRelationQuery
        The descriptor of the relation and operation.
    words : tuple[TypeExpr, ...]
        The nominal type of each tape's word.

    Returns
    -------
    tuple
        The argument types in source order and the scalar result type.
    """
    relation = adapter.relation
    assert isinstance(relation, RationalRelationSpec)
    carrier = LOG_WEIGHT if relation.algebra == LOG_PROB.subject else REAL
    weights = _vector(carrier, len(set(relation.weight_parameters)))
    inputs = (*words, weights, INT, INT)
    if adapter.operation == "expected_edit_count":
        return (*inputs, _vector(INT, len(relation.arcs))), REAL
    return (
        inputs,
        LOG_WEIGHT if adapter.operation == "conditional_log_prob" else carrier,
    )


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
    words: list[TypeExpr] = []
    for identity in adapter.words:
        constructor = registry.constructors.get(identity)
        family = (
            None if constructor is None else registry.families.get(constructor.family)
        )
        if (
            constructor is None
            or family is None
            or not family.closed
            or family.constructors != (identity,)
            or family.parameters
            or family.indices
            or constructor.telescope
            or constructor.result_indices
            or tuple(field.type for field in constructor.fields) != (STRING,)
        ):
            raise KernelError(
                "a text relation tape requires a nominal word constructor"
            )
        words.append(TypeApplication(constructor=family.type_constructor))
    inputs, result = query_types(adapter, tuple(words))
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
            "text relation query requires its once-resuming Compute signature"
        )


def text_relation_handler(
    definition: HandlerDef, adapter: TextRelationQuery
) -> RuntimeHandler:
    """Compile sparse observations on demand and evaluate them at each call's weights.

    Parameters
    ----------
    definition : HandlerDef
        The checked foreign handler to implement.
    adapter : TextRelationQuery
        The descriptor attached to the checked handler.

    Returns
    -------
    RuntimeHandler
        A linear sparse relation query attachment.
    """
    relation = adapter.relation
    assert isinstance(relation, RationalRelationSpec)
    symbol_tables = tuple(
        {symbol: index for index, symbol in enumerate(alphabet)}
        for alphabet in adapter.alphabets
    )
    arity = len(adapter.words)

    @lru_cache(maxsize=16)
    def condition(
        texts: tuple[str, ...], states: int, work: int
    ) -> ConditionedRelation:
        """Encode text with the declared alphabets and prepare the fixed observation.

        Parameters
        ----------
        texts : tuple[str, ...]
            The tape contents in source order.
        states, work : int
            The allowed states and candidate arcs.

        Returns
        -------
        ConditionedRelation
            A weight-independent observation.

        Raises
        ------
        ValueError
            A character is outside its tape's alphabet.
        """
        words: list[RelationTapeWord] = []
        for tape, (text, table) in enumerate(zip(texts, symbol_tables, strict=True)):
            try:
                symbols = tuple(table[symbol] for symbol in text)
            except KeyError as error:
                raise ValueError(
                    f"tape {tape} has a character outside {relation.tapes[tape][0]!r}: "
                    f"{error.args[0]!r}"
                ) from error
            words.append(
                RelationTapeWord(
                    tape=tape, alphabet=relation.tapes[tape], symbols=symbols
                )
            )
        return ConditionedRelation(
            relation=relation, tapes=tuple(words), max_states=states, max_work=work
        )

    def evaluate(argument: object, _context: ClauseContext) -> torch.Tensor:
        """Evaluate a sparse query at the checked runtime arguments.

        Parameters
        ----------
        argument : object
            The nominal words, weights, limits, and any edit counts.
        _context : ClauseContext
            The current handler context, unused by the query.

        Returns
        -------
        torch.Tensor
            A differentiable scalar of the operation's result type.

        Raises
        ------
        TypeError
            A word does not have the constructor this tape declares.
        """
        assert isinstance(argument, tuple)
        texts: list[str] = []
        for encoded, identity in zip(argument[:arity], adapter.words, strict=True):
            if (
                not isinstance(encoded, RuntimeConstructor)
                or encoded.constructor != identity
                or len(encoded.fields) != 1
                or not isinstance(encoded.fields[0], str)
            ):
                raise TypeError("received a word in the wrong relation tape type")
            texts.append(encoded.fields[0])
        weights, states, work, *costs = argument[arity:]
        assert isinstance(weights, torch.Tensor)
        query = condition(
            tuple(texts),
            host_index(states, "relation state limit"),
            host_index(work, "relation work limit"),
        )
        if adapter.operation == "pair_weight":
            return query.path_sum(weights)
        if adapter.operation == "conditional_log_prob":
            return query.conditional_log_prob(weights)
        (edits,) = costs
        assert isinstance(edits, torch.Tensor)
        return query.expected_edit_count(
            weights,
            tuple(host_index(cost, "arc edit count") for cost in edits.unbind()),
        )

    result = definition.output_type
    algebra = LOG_PROB if result == LOG_WEIGHT else REAL_ALGEBRA

    def is_scalar(value: object) -> bool:
        """Check the result carrier of the selected query.

        Parameters
        ----------
        value : object
            The candidate result.

        Returns
        -------
        bool
            Whether the candidate is a scalar in the carrier.
        """
        return (
            isinstance(value, torch.Tensor)
            and value.shape == ()
            and value.is_floating_point()
            and bool(algebra.contains(value))
        )

    runtime = compute_handler(
        evaluate,
        effect=definition.effect,
        result_validator=is_scalar,
        answer_type=result,
        key=definition.name,
    )
    return runtime.with_(definition=definition)
