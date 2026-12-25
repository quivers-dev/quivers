"""A relation's ``for`` binder ranges over its domain with ``:``.

In a relation body, ``state s[x : Sigma, k : 0..3]`` and
``for x : Sigma, k : 0..3`` bind variables over one domain, an alphabet or
an integer range, with one sign, the sign of every other binder over a
type or range. ``in`` keeps its meaning of membership in a set that is not
a type, as in a guard ``when x in Vowels``. At v0.97.0 the ``for`` binder
was written ``x in Sigma``, which no longer parses, and the hop rewrites its
``in`` to ``:``. The guard of a relation is a different rule whose ``in``
the hop does not read.
"""

from __future__ import annotations

from quivers.cli.migrations._common import SchemaView
from quivers.cli.migrations._features import (
    Edit,
    Feature,
    RewriteExample,
    token_edit,
)

__all__: list[str] = []


def typed_binder(view: SchemaView, vid: str) -> list[Edit]:
    """Rewrite a relation binder ``x in D`` to ``x : D``.

    Parameters
    ----------
    view : SchemaView
        The parse of a released file.
    vid : str
        A ``relation_schema_binder``.

    Returns
    -------
    list[Edit]
        The replacement of its ``in``.

    Raises
    ------
    MigrationError
        If the binder has no ``in`` token, so the source is not v0.97.0
        surface.
    """
    return [token_edit(view, vid, "in", ":")]


FEATURE = Feature(
    name="relation_binders",
    vertex_collectors={"relation_schema_binder": typed_binder},
    rewrites=(
        RewriteExample(
            name="symbol-and-range-binders",
            source=b"""object Sigma : {a, i, u}
object Vowels : {a, i}

relation channel [algebra=markov]
    input Sigma
    output Sigma
    state q, c[k : 0..2]
    initial q [weight=1.0]
    for x in Sigma
        arc q -> q [labels=(x, x), weight=copy[x]]
    for x in Sigma when x in Vowels
        arc q -> q [labels=(x, eps), weight=drop_vowel]
    for x in Sigma, k in 0..2 when x != u
        arc q -> c[k] [labels=(x, x), weight=enter[x, k]]
    final q [weight=stop]
""",
            expected=b"""object Sigma : {a, i, u}
object Vowels : {a, i}

relation channel [algebra=markov]
    input Sigma
    output Sigma
    state q, c[k : 0..2]
    initial q [weight=1.0]
    for x : Sigma
        arc q -> q [labels=(x, x), weight=copy[x]]
    for x : Sigma when x in Vowels
        arc q -> q [labels=(x, eps), weight=drop_vowel]
    for x : Sigma, k : 0..2 when x != u
        arc q -> c[k] [labels=(x, x), weight=enter[x, k]]
    final q [weight=stop]
""",
        ),
    ),
)
