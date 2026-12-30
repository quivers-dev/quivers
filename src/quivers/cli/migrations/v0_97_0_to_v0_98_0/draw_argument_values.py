"""The arguments of a draw, which are the value expressions a `let` binds.

The grammar reads an argument of a program's draw, ``Normal(loc=w[i] + 1.0)``,
with the rule the arguments of a call in a `let` expression have. Every
argument v0.97.0 reads is one such expression, spelled the same: a name, a
number, an index, a list, a call, or a named argument. The parse has the
expression's nodes where it had an argument's own, and a negative number is
the negation of a number, so the probe's tree is reshaped and its meaning is
kept. The default of a morphism is not a draw's argument and keeps its rule.

No word becomes a keyword. A word that begins a value expression, such as
``factor`` or ``not``, is still a name where an argument is one, and still
names a parameter; a word that is itself a value, such as ``true``, is
another row's (`literal_binders`). Two released readings of a word that
begins an expression are lost, and the hop refuses each where it is
written: a call of a distribution with that name, and an index of a table
with that name.
"""

from __future__ import annotations

from collections.abc import Iterator

from quivers.cli.migrations._common import MigrationError, SchemaView
from quivers.cli.migrations._features import (
    Cut,
    Edit,
    Feature,
    IdentityProbe,
    line_column,
)

__all__: list[str] = []

_HEADS = {
    "family_call_arg": (
        "family",
        frozenset({"case", "factor", "false", "for", "not", "true"}),
        "calls a distribution",
    ),
    "bracket_index_arg": (
        "name",
        frozenset({"false", "not", "true", "unit"}),
        "indexes a table",
    ),
}
"""For each argument with a head: its field, the lost words, what it does."""


def _arguments(view: SchemaView, vid: str) -> Iterator[str]:
    """The vertices below one, those of a morphism's default left out."""
    for child in view.outgoing_vids(vid):
        if view.kind(child) == "morphism_init_family":
            continue
        if view.kind(child) in _HEADS:
            yield child
        yield from _arguments(view, child)


def _refuse_word_heads(view: SchemaView) -> list[Edit]:
    """Refuse an argument headed by a word that begins a value expression.

    Parameters
    ----------
    view : SchemaView
        The released parse of the file.

    Returns
    -------
    list[Edit]
        Nothing: every other argument keeps its spelling.

    Raises
    ------
    MigrationError
        If a draw's argument calls or indexes such a name.
    """
    for declaration in view.top_level_decls():
        for argument in _arguments(view, declaration):
            field, words, does = _HEADS[view.kind(argument)]
            head = view.field(argument, field)
            if head is None or view.text(head) not in words:
                continue
            line, column = line_column(view.source, view.span(head)[0])
            raise MigrationError(
                f"line {line}, column {column}: this argument {does} named "
                f"{view.text(head)!r}, which begins a value expression in a "
                "draw's argument; declare it under another name"
            )
    return []


_RELEASED = b"""object Item : FinSet 3
object Out : Real 1

distribution Flat(factor : Real) : Real
    define log_density(y : Real) : Real !{} =
        return 0.0

program out : Item -> Out
    let w = [0.0, 1.0, 2.0]
    let mean = 0.5
    let i = 1
    let u <- sample Mixture(weights=[0.5, 0.5], components=[Normal(loc=mean, scale=1.0), Normal(loc=w[i], scale=2)])
    let x <- sample Flat(factor=u)
    return x
"""

_NEGATIVE = b"""object Out : Real 1

program out : Out -> Out
    let x <- sample Normal(loc=-1.5, scale=1.0)
    return x
"""


def _headed(argument: bytes) -> bytes:
    """A released program whose draw has an argument with a word as its head."""
    return _NEGATIVE.replace(b"loc=-1.5", argument)


FEATURE = Feature(
    name="draw_argument_values",
    file_collectors=(_refuse_word_heads,),
    # The released argument and argument-list rules now use the expression
    # grammar. Only the heads inspected above can lose a reading.
    source_rule_coverage=frozenset({"_draw_arg", "_program_value_arguments", *_HEADS}),
    probes=(
        IdentityProbe(
            name="every-released-argument",
            source=_RELEASED,
            reshaped=(
                "each argument of a draw has the node its spelling has in a "
                "let expression, at the same span and with the same parts"
            ),
        ),
        IdentityProbe(
            name="negative-numbers",
            source=_NEGATIVE,
            reshaped="a negative number is the negation of a number",
        ),
    ),
    cuts=(
        Cut(
            name="distribution-named-by-a-word",
            source=_headed(b"loc=factor(1.0)"),
            line=4,
            column=32,
            replacement="declare it under another name",
        ),
        Cut(
            name="table-named-by-a-word",
            source=_headed(b"loc=not[i]"),
            line=4,
            column=32,
            replacement="declare it under another name",
        ),
    ),
)
