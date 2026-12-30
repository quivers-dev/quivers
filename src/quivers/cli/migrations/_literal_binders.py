"""A binder of a value may not be named ``true``, ``false`` or ``unit``.

Every value expression reads these words as the Boolean literals and the
unit value, so a parameter, a local binding or a tabulation's index with
such a name was bound and could never be read. The compiler refuses the
name where it is bound, and before it did, a read of the binder gave the
literal.

A new name for a parameter changes what callers write and what a program's
data are called, and the hop sees neither, so it refuses the file at the
first such binder. A static binder, as in ``define f[true : Nat]``, is read
in types, where the word is a name, and is kept.
"""

from __future__ import annotations

from quivers.cli.migrations._common import MigrationError, SchemaView
from quivers.cli.migrations._features import Cut, Edit, line_column

__all__: list[str] = []

_WORDS = {
    "true": "the Boolean literal",
    "false": "the Boolean literal",
    "unit": "the unit value",
}
"""What each word is in a value expression."""

_BINDERS = {
    "qiec_value_parameter": "name",
    "qiec_local_binding": "name",
    "let_axis_binder": "name",
    "let_case_branch": "binder",
    "qiec_as_pattern": "name",
    "test_binder": "name",
    "test_let": "name",
}
"""The rules that bind a value, each with the field holding the name."""


def refuse_literal_binders(view: SchemaView) -> list[Edit]:
    """Refuse a value's binder whose name is a literal.

    Parameters
    ----------
    view : SchemaView
        The released parse of the file.

    Returns
    -------
    list[Edit]
        Nothing: every other binder keeps its name.

    Raises
    ------
    MigrationError
        If a binder has such a name; it is located at the first.
    """
    found: list[tuple[int, str]] = []
    for vertex in view.schema.vertices:
        field = _BINDERS.get(view.kind(vertex.id))
        if field is None:
            continue
        for name in view.fields(vertex.id, field):
            if view.text(name) in _WORDS:
                found.append((view.span(name)[0], view.text(name)))
    if not found:
        return []
    start, word = min(found)
    line, column = line_column(view.source, start)
    raise MigrationError(
        f"line {line}, column {column}: this binds {word!r}, which every value "
        f"expression reads as {_WORDS[word]}, so nothing can read it; choose "
        "another name, and write it wherever a call or a program's data name it"
    )


LITERAL_BINDERS: tuple[Cut, ...] = tuple(
    Cut(
        name=name,
        source=source,
        line=line,
        column=column,
        replacement="choose another name",
    )
    for name, source, line, column in (
        (
            "program-parameter",
            b"""object Out : Real 1

program p(true : Real) : Out -> Out
    let y <- sample Normal(loc=0.0, scale=1.0)
    return y
""",
            3,
            11,
        ),
        (
            "computation-parameter",
            b"""define f(unit : Real) : Real !{} =
    return 1.0
""",
            1,
            10,
        ),
        (
            "computation-let",
            b"""define f(x : Real) : Real !{} =
    let false = x
    return x
""",
            2,
            9,
        ),
        (
            "tabulation-index",
            b"""define f(x : Real) : Real[Fin 2] !{} =
    return for true : Fin 2. x
""",
            2,
            16,
        ),
        (
            "case-function-variable",
            b"""define f() : <l : Real, r : Real> -> Real !{} =
    return case { l(true) => 1.0, r(b) => b }
""",
            2,
            21,
        ),
        (
            "pattern-variable",
            b"""family M : Type
    constructor J : Real -> M

define f(m : M) : M !{} =
    case m
        J(y) as unit =>
            return m
""",
            6,
            17,
        ),
        (
            "test-variable",
            b"""property "one" forall (true : Real in [1.0]) =
    expect 1.0 == 1.0
""",
            1,
            24,
        ),
        (
            "test-binding",
            b"""test "one" =
    let true = 1.0
    expect 1.0 == 1.0
""",
            2,
            9,
        ),
    )
)
"""A program with such a binder, for each kind of binder."""
