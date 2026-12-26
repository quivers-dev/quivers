"""Convert a tape's words to and from lists of their symbols' names.

A relation's tape ``k`` reads text by longest match (``R.tapek``) or split
on spaces (``R.tapek_split``). A module that imports ``std.data`` also
gets ``R.tapek_symbols``, which reads a ``std.data`` list of symbol names,
and ``R.symbolsk``, which renders an observed word as that list. Both are
served by a `TapeSymbols` handler. A name outside the alphabet is refused
by name, so a name holding a space or an empty name never splits into
other symbols. The list helpers here also build and read the lists that
string graph rankings and beliefs return.
"""

from __future__ import annotations

from quivers.qiec.builtins import compute_handler
from quivers.qiec.effects import HandlerDef
from quivers.qiec.evaluator import ClauseContext, RuntimeConstructor, RuntimeHandler
from quivers.qiec.foreign import TapeSymbols
from quivers.qiec.identifiers import ConstructorId
from quivers.qiec.types import TypeApplication, TypeExpr


def sequence_value(
    items: list[object],
    result_type: TypeExpr,
    sequence: tuple[ConstructorId, ConstructorId],
) -> RuntimeConstructor:
    """Build a list from its elements.

    Parameters
    ----------
    items : list
        The elements, first to last.
    result_type : TypeExpr
        The list type.
    sequence : tuple of ConstructorId
        The list's empty and extending constructors.

    Returns
    -------
    RuntimeConstructor
        The list.
    """
    assert isinstance(result_type, TypeApplication)
    empty, extend = sequence
    value = RuntimeConstructor(
        constructor=empty,
        static_arguments=result_type.arguments,
        fields=(),
        result_type=result_type,
    )
    for item in reversed(items):
        value = RuntimeConstructor(
            constructor=extend,
            static_arguments=result_type.arguments,
            fields=(item, value),
            result_type=result_type,
        )
    return value


def sequence_items(
    value: object, sequence: tuple[ConstructorId, ConstructorId]
) -> list[object]:
    """Read the elements of a list.

    Parameters
    ----------
    value : object
        The runtime list.
    sequence : tuple of ConstructorId
        The list's empty and extending constructors.

    Returns
    -------
    list
        Its elements, first to last.

    Raises
    ------
    TypeError
        If the value is not a list built from these constructors.
    """
    empty, extend = sequence
    items: list[object] = []
    while True:
        if not isinstance(value, RuntimeConstructor) or value.constructor not in (
            empty,
            extend,
        ):
            raise TypeError("received a value that is not a list of symbol names")
        if value.constructor == empty:
            return items
        head, value = value.fields
        items.append(head)


def tape_symbols_handler(
    definition: HandlerDef, adapter: TapeSymbols
) -> RuntimeHandler:
    """Serve a conversion on the reference machine.

    Parameters
    ----------
    definition : HandlerDef
        The checked foreign handler to implement.
    adapter : TapeSymbols
        Its conversion.

    Returns
    -------
    RuntimeHandler
        A linear Compute attachment.
    """
    # Structural judgments share the list helpers during elaboration.
    # Only a running tape needs the numerical relation engine.
    from quivers.qiec._text_relation import decode_word

    table = {symbol: index for index, symbol in enumerate(adapter.alphabet)}
    owner = f"tape {adapter.tape} of {adapter.relation!r}"
    text_id, split_id, _ = adapter.words

    def evaluate(argument: object, _context: ClauseContext) -> object:
        """Convert the request's word or list.

        Parameters
        ----------
        argument : object
            The one-element tuple holding the word or the list.
        _context : ClauseContext
            The current handler context, unused.

        Returns
        -------
        object
            The list of names or the word.

        Raises
        ------
        ValueError
            If the word is unobserved or holds a symbol outside the
            alphabet, or a name is not a symbol of it.
        """
        assert isinstance(argument, tuple)
        (value,) = argument
        if adapter.operation == "symbols":
            symbols = decode_word(
                value,
                adapter.words,
                table,
                owner,
                owner,
                adapter.alphabet_name,
            )
            if symbols is None:
                raise ValueError(f"{owner} is unobserved and has no symbols")
            return sequence_value(
                [adapter.alphabet[symbol] for symbol in symbols],
                adapter.sequence_type,
                adapter.sequence,
            )
        names: list[str] = []
        for name in sequence_items(value, adapter.sequence):
            if not isinstance(name, str) or name not in table:
                raise ValueError(
                    f"{owner} has no symbol {name!r} in {adapter.alphabet_name!r}"
                )
            names.append(name)
        # symbol names hold no whitespace, so the split reading recovers
        # exactly these symbols
        return RuntimeConstructor(
            constructor=split_id,
            static_arguments=(),
            fields=(" ".join(names),),
            result_type=adapter.word_type,
        )

    def valid(value: object) -> bool:
        """Check the result's runtime representation.

        Parameters
        ----------
        value : object
            The candidate result.

        Returns
        -------
        bool
            Whether it is a list, or a word read from text.
        """
        if not isinstance(value, RuntimeConstructor):
            return False
        if adapter.operation == "symbols":
            return value.constructor in adapter.sequence
        return value.constructor in (text_id, split_id)

    runtime = compute_handler(
        evaluate,
        effect=definition.effect,
        result_validator=valid,
        answer_type=definition.output_type,
        key=definition.name,
    )
    return runtime.with_(definition=definition)


__all__ = [
    "sequence_items",
    "sequence_value",
    "tape_symbols_handler",
]
