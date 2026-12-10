"""Separate a released ``.`` from a string literal that follows it.

The working grammar reads ``Sigma."tʃ"`` as one token, the name of the
symbol ``tʃ`` of the enumerated object ``Sigma``, as it reads
``World.e`` as one qualified name. A released file may write a name, a
``.``, and a string literal with no space between them where the ``.``
closes a binder: ``C(x."a")`` matches ``C`` whose argument binds ``x``
and is the string ``"a"``, and ``for w : World."a"`` tabulates the string
``"a"`` over ``World``. Read by the working grammar, the first would
match a symbol and the second would not parse. The hop writes a space
after every such ``.``, the spelling the tabulation already requires
before a name, so each keeps its released tree and meaning. No released
construct writes a string literal directly after a member ``.``, which
the released grammar accepts only before an identifier.
"""

from __future__ import annotations

from collections.abc import Iterator

from quivers.cli.migrations._common import SchemaView
from quivers.cli.migrations._features import (
    Edit,
    Feature,
    IdentityProbe,
    RewriteExample,
)

_NAME_BYTES = frozenset(
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_"
)
"""The bytes a name may end with."""


def _separate(view: SchemaView) -> Iterator[Edit]:
    """Insert a space between a name's ``.`` and a string literal after it.

    Parameters
    ----------
    view : SchemaView
        The parse of a released file.

    Yields
    ------
    Edit
        One insertion after each ``.`` token that follows a name and
        precedes a ``"`` with no space between.
    """
    source = view.source
    seen: set[int] = set()
    for vertex in view.schema.vertices:
        for start, text in view.interstitials(vertex.id):
            for offset, character in enumerate(text):
                position = start + offset
                if (
                    character == "."
                    and position not in seen
                    and position > 0
                    and source[position - 1] in _NAME_BYTES
                    and source[position + 1 : position + 2] == b'"'
                ):
                    seen.add(position)
                    yield Edit(start=position + 1, end=position + 1, replacement=" ")


FEATURE = Feature(
    name="symbol_names",
    file_collectors=(_separate,),
    rewrites=(
        RewriteExample(
            name="binder-before-a-string-pattern",
            source=b"""define f(t : T) : Real !{} =
    case t
        C(x."a") =>
            return 1.0
""",
            expected=b"""define f(t : T) : Real !{} =
    case t
        C(x. "a") =>
            return 1.0
""",
        ),
        RewriteExample(
            name="tabulated-string",
            source=b"""define f() : String[World] !{} =
    return for w : World."a"
""",
            expected=b"""define f() : String[World] !{} =
    return for w : World. "a"
""",
        ),
    ),
    probes=(
        IdentityProbe(
            name="spaced-binders-and-qualified-names",
            source=b"""define f(t : T) : Real !{} =
    case t
        C(x. "a") =>
            return 1.0
        D.E =>
            let s = World.e
            return 2.0
""",
        ),
    ),
)

__all__: list[str] = []
