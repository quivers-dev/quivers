"""Object spaces of complex coordinates and objects of declared types.

``object X : Complex n`` declares the space of ``n`` complex coordinates,
beside ``object X : Real n``, and ``object P : M.T`` declares an object whose
values are those of a declared type. ``Complex`` stays the builtin scalar
type it was: every released use of it as one, alone or as a tensor's
element, keeps its meaning, as the probes show.

Where an object stands, though, the word is now a constructor of spaces, so
an object, or a symbol of a deduction, that a released file declares under
the name ``Complex`` cannot be read there: ``program p : Complex -> Out``
does not parse, and ``object Y : Complex`` would name the scalar type. The
hop refuses the file at the first such use. A file that declares none writes
no such use, since v0.97.0 refused the name as an undefined object.
"""

from __future__ import annotations

from quivers.cli.migrations._common import MigrationError, SchemaView
from quivers.cli.migrations._features import (
    Cut,
    Edit,
    Feature,
    IdentityProbe,
    Keyword,
    line_column,
)

__all__: list[str] = []

_USES = {"object_atom": None, "object_effect_apply": "effect"}
"""The released rules that write an object's name or a symbol's: the field
holding the name, or None when the rule is the name."""


def _refuse_objects_of_the_name(view: SchemaView) -> list[Edit]:
    """Refuse a use of an object or a symbol named ``Complex``.

    Parameters
    ----------
    view : SchemaView
        The released parse of the file.

    Returns
    -------
    list[Edit]
        Nothing.

    Raises
    ------
    MigrationError
        If a file writes the name where an object stands; it is located at
        the first.
    """
    uses: list[int] = []
    for vertex in view.schema.vertices:
        kind = view.kind(vertex.id)
        if kind not in _USES:
            continue
        field = _USES[kind]
        name = vertex.id if field is None else view.field(vertex.id, field)
        if name is not None and view.text(name) == "Complex":
            uses.append(view.span(name)[0])
    if not uses:
        return []
    line, column = line_column(view.source, min(uses))
    raise MigrationError(
        f"line {line}, column {column}: `Complex` is the constructor of complex "
        "coordinate spaces where an object stands, so no declaration of that "
        "name can be read here; give the declaration another name"
    )


_NAMED = b"""object Complex : Real 1
object Out : Real 1

program p : Out -> Out
    let x <- sample Normal(loc=0.0, scale=1.0)
    return x
"""

_SYMBOL = b"""import std.semiring

object Token : FinSet 2

deduction G[W = std.semiring.Boolean] : Token -> Token
    atoms Complex, S
    rule step : Complex |- S
"""

FEATURE = Feature(
    name="complex_spaces",
    file_collectors=(_refuse_objects_of_the_name,),
    keywords=(Keyword(word="Complex", policy="contextual"),),
    probes=(
        IdentityProbe(
            name="complex-scalar",
            source=b"""define f(z : Complex) : Complex !{} =
    return z
""",
        ),
        IdentityProbe(
            name="real-and-complex-tensors",
            source=b"""define pair(x : Real[Fin 3], z : Complex[Fin 3]) : Complex[Fin 3] !{} =
    return z
""",
        ),
    ),
    cuts=tuple(
        Cut(
            name=name,
            source=source,
            line=line,
            column=column,
            replacement="give the declaration another name",
        )
        for name, source, line, column in (
            ("domain", _NAMED.replace(b"Out -> Out", b"Complex -> Out"), 4, 13),
            ("codomain", _NAMED.replace(b"Out -> Out", b"Out -> Complex"), 4, 20),
            ("alias", _NAMED.replace(b"Out : Real 1", b"Out : Complex"), 2, 14),
            ("both", _NAMED.replace(b"Out -> Out", b"Complex -> Complex"), 4, 13),
            ("deduction-symbol", _SYMBOL, 7, 17),
            (
                "applied-symbol",
                _SYMBOL.replace(b"Complex |-", b"Complex(S) |-"),
                7,
                17,
            ),
        )
    ),
)
