"""Several names in one schema binder are juxtaposed.

A binder that gives several variables one type writes the names side by
side, as a theory's binders do (``{a b c : Ob}``): ``schema s[X Y : Cat]``.
At v0.97.0 a schema parameter separated its names by commas inside a list
whose binders are separated by the same comma, ``[X, Y : Cat]``. In the
working grammar that comma ends a binder, so the released text no longer
parses, and the hop rewrites the commas between one binder's names to a
space. The names, their type and their order are unchanged.
"""

from __future__ import annotations

from quivers.cli.migrations._common import SchemaView
from quivers.cli.migrations._features import Edit, Feature, RewriteExample

__all__: list[str] = []


def juxtaposed_names(view: SchemaView, vid: str) -> list[Edit]:
    """Rewrite the commas between a schema parameter's names to spaces.

    Parameters
    ----------
    view : SchemaView
        The parse of a released file.
    vid : str
        A ``schema_parameter``.

    Returns
    -------
    list[Edit]
        One edit per comma: the comma and the spaces around it become one
        space, or, when a line break follows the comma, the comma alone is
        deleted.
    """
    names = view.fields(vid, "names")
    edits: list[Edit] = []
    for left, right in zip(names, names[1:]):
        start = view.span(left)[1]
        end = view.span(right)[0]
        between = view.source[start:end].decode("utf-8")
        if "\n" in between:
            comma = start + between.index(",")
            edits.append(Edit(start=comma, end=comma + 1, replacement=""))
        else:
            edits.append(Edit(start=start, end=end, replacement=" "))
    return edits


FEATURE = Feature(
    name="schema_binder_names",
    vertex_collectors={"schema_parameter": juxtaposed_names},
    rewrites=(
        RewriteExample(
            name="two-names",
            source=b"""object Cat : FinSet 3

schema fwd_app[X, Y : Cat] : (X / Y) * Y -> X
schema perm[X,Y , Z : Cat, W : Cat] : X / Y -> X \\ Y
""",
            expected=b"""object Cat : FinSet 3

schema fwd_app[X Y : Cat] : (X / Y) * Y -> X
schema perm[X Y Z : Cat, W : Cat] : X / Y -> X \\ Y
""",
        ),
    ),
)
