"""A constraint may not name an index value that is a variable of its schema.

In ``rules apply[e in Dir] where e == Fwd`` the name ``Fwd`` is a value of
``index Dir``. A pattern of the schema that writes ``Fwd`` where the
deduction declares no symbol of that name binds a variable, and the
constraint can then mean either. The compiler refuses it at the constraint.
Two releases read it in different ways, each without a word, so a hop into
the refusing compiler refuses the file at the same place.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from quivers.cli.migrations._common import MigrationError, SchemaView
from quivers.cli.migrations._features import Cut, Edit
from quivers.cli.migrations._unit import FileContext

__all__: list[str] = []


def index_value_refusal(
    read: str,
) -> Callable[[SchemaView, FileContext], list[Edit]]:
    """A collector that refuses such a constraint.

    Parameters
    ----------
    read : str
        How the hop's source release read the name, as a clause.

    Returns
    -------
    Callable[[SchemaView, FileContext], list[Edit]]
        The collector. It has no edit, and raises `MigrationError` when the
        compiler refuses a constraint of the file for such a name.
    """

    def collect(view: SchemaView, context: FileContext) -> list[Edit]:
        if "deduction_decl" not in {
            view.kind(vertex.id) for vertex in view.schema.vertices
        }:
            return []
        checked = context.unit.checked(context.path)
        if checked.shared_index_value is None or checked.failure_file is None:
            return []
        here = Path(context.path).resolve(strict=False)
        if Path(checked.failure_file).resolve(strict=False) != here:
            return []
        raise MigrationError(
            f"line {checked.failure_line}, column {checked.failure_column + 1}: "
            f"{checked.shared_index_value!r} is an index value and a variable of "
            f"the schema this constraint restricts; {read}; rename the variable, or "
            "declare the name as an atom of the deduction that writes the schema"
        )

    return collect


_SCHEMA = b"""index Dir = Fwd | Bwd

object Token : FinSet 2

deduction G : Token -> Token [start=S]
    atoms S, NP, span, w
    rule apply[e : Dir] : span(I, K, e(X, Fwd)) |- span(I, K, X)
    rules apply[e in Dir] where e == Fwd
    lexicon
        "kim" : NP = w
"""

_EXTENDED = b"""index Dir = Fwd | Bwd

object Token : FinSet 2

deduction signature B
    atoms S, NP, span, w
    rule apply[e : Dir] : span(I, K, e(X, Fwd)) |- span(I, K, X)
    rules apply[e in Dir]

deduction G : Token -> Token [start=S]
    extends B[e == Fwd]
    lexicon
        "kim" : NP = w
"""

INDEX_VALUE_NAMES = tuple(
    Cut(
        name=name,
        source=source,
        line=line,
        column=column,
        replacement="rename the variable, or declare the name as an atom",
    )
    for name, source, line, column in (
        ("where", _SCHEMA, 8, 33),
        ("value-first", _SCHEMA.replace(b"e == Fwd", b"Fwd == e"), 8, 33),
        ("unequal", _SCHEMA.replace(b"e == Fwd", b"e != Fwd"), 8, 33),
        ("negated", _SCHEMA.replace(b"e == Fwd", b"not (e == Fwd)"), 8, 33),
        ("alternative", _SCHEMA.replace(b"e == Fwd", b"e == Bwd || e == Fwd"), 8, 33),
        (
            "bracket",
            _SCHEMA.replace(b"e in Dir] where e == Fwd", b"e in Dir, e == Fwd]"),
            8,
            27,
        ),
        ("extends", _EXTENDED, 11, 15),
        (
            "extends-beside-the-atom",
            _EXTENDED.replace(
                b"    extends B[e == Fwd]",
                b"    extends B[e == Fwd]\n    atoms Fwd, Bwd",
            ),
            11,
            15,
        ),
    )
)
"""A schema whose constraint names such a value, in each place it can."""
