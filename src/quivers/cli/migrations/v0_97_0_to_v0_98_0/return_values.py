"""A program returns a value.

The ``return`` step of a program takes any value of the language, as a
computation's does: a variable, a tuple ``(a, b)``, a parenthesized value,
an expression. A program's labelled outputs keep their form
``(effects: theta, mean: mu)``; one labelled output is written with a
trailing comma, ``(effects: theta,)``, since ``(x : T)`` is the value ``x``
checked against ``T``.

At v0.97.0 a return named variables only, alone or in a tuple. Three of
its forms keep their text and their meaning: ``return x``, ``return (a, b)``
and ``return (x)`` return the same variables, now read as a variable, a
tuple of variables and a parenthesized variable, so their trees change and
the probes below record why the meaning does not. Two forms need a
rewrite. A one-element tuple with a trailing comma, ``return (x,)``,
returned the variable ``x`` and no longer parses, since a tuple value has
two or more items; the hop writes ``return x``. A labelled return of one
entry, ``return (a: x)``, returned ``x`` under the label ``a``; the same
text now parses as the value ``a`` checked against the type ``x``, so the
hop adds the trailing comma, ``return (a: x,)``. A search of the
repository corpus and the package workspaces found no site of either.
"""

from __future__ import annotations

from quivers.cli.migrations._common import SchemaView
from quivers.cli.migrations._features import (
    Edit,
    Feature,
    IdentityProbe,
    RewriteExample,
    insert_at,
    replace_span,
)

__all__: list[str] = []

_PROGRAM = b"""object Resp : FinSet 4

program model : Resp -> Resp
    let mu <- sample Normal(loc=0.0, scale=1.0)
    observe y : Resp <- Normal(loc=mu, scale=1.0)
"""


def one_variable_tuple(view: SchemaView, vid: str) -> list[Edit]:
    """Rewrite a one-element return tuple with a trailing comma to its variable.

    Parameters
    ----------
    view : SchemaView
        The parse of a released file.
    vid : str
        A ``return_tuple``.

    Returns
    -------
    list[Edit]
        The replacement of ``(x,)`` by ``x``, or nothing for a tuple of two
        or more variables or a one-element tuple without the comma, whose
        text keeps its meaning.
    """
    names = [
        child for child in view.positional(vid) if view.kind(child) == "identifier"
    ]
    if len(names) != 1:
        return []
    if "," not in view.source[view.span(names[0])[1] : view.span(vid)[1]].decode():
        return []
    return [replace_span(view, vid, view.text(names[0]))]


def one_labelled_entry(view: SchemaView, vid: str) -> list[Edit]:
    """Add the trailing comma to a labelled return of one entry.

    Parameters
    ----------
    view : SchemaView
        The parse of a released file.
    vid : str
        A ``return_labeled_tuple``.

    Returns
    -------
    list[Edit]
        The insertion of ``,`` after the one entry, or nothing for two or
        more entries or an entry already followed by a comma.
    """
    entries = [
        child
        for child in view.positional(vid)
        if view.kind(child) == "return_label_entry"
    ]
    if len(entries) != 1:
        return []
    end = view.span(entries[0])[1]
    if "," in view.source[end : view.span(vid)[1]].decode():
        return []
    return [insert_at(end, ",")]


FEATURE = Feature(
    name="return_values",
    vertex_collectors={
        "return_tuple": one_variable_tuple,
        "return_labeled_tuple": one_labelled_entry,
    },
    # A returned pattern was a name, a tuple or a labelled tuple: a name is
    # a value of the target as written, and the collectors rewrite the
    # tuples, so the choice rule is translated with them.
    source_rule_coverage=frozenset({"_return_pattern", "return_tuple"}),
    probes=(
        IdentityProbe(
            name="variable",
            source=_PROGRAM + b"    return y\n",
            reshaped=(
                "a returned name is read as the variable it names, the one "
                "variable the released pattern returned"
            ),
        ),
        IdentityProbe(
            name="tuple-of-variables",
            source=_PROGRAM + b"    return (mu, y)\n",
            reshaped=(
                "a tuple of variables returns the variables in order, as the "
                "released pattern did"
            ),
        ),
        IdentityProbe(
            name="parenthesized-variable",
            source=_PROGRAM + b"    return (y)\n",
            reshaped=(
                "a parenthesized variable is the variable, the one variable the "
                "released one-element pattern returned"
            ),
        ),
        IdentityProbe(
            name="labelled-outputs",
            source=_PROGRAM + b"    return (mean: mu, response: y)\n",
        ),
    ),
    rewrites=(
        RewriteExample(
            name="one-element-tuple",
            source=_PROGRAM + b"    return (y,)\n",
            expected=_PROGRAM + b"    return y\n",
        ),
        RewriteExample(
            name="one-labelled-entry",
            source=_PROGRAM + b"    return (response: y)  # one output\n",
            expected=_PROGRAM + b"    return (response: y,)  # one output\n",
        ),
    ),
)
