"""The case form of ``factor`` separates a label from its value with ``=>``.

Every case form of the language writes ``=>`` between a pattern and its
value, ``->`` being the sign of a function type and of a lambda. The
working grammar writes the case form of a tabulation the same way:
``factor v : I in { 0 => e_0, 1 => e_1 }``. At v0.97.0 its cases were
written ``0 -> e_0``, which no longer parses, and the hop rewrites each
case's arrow. The labels, the values and the tabulated tensor are
unchanged; a lambda inside a value is a node of its own the rewrite never
reads.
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


def case_arrow(view: SchemaView, vid: str) -> list[Edit]:
    """Rewrite the arrow of one ``factor`` case to ``=>``.

    Parameters
    ----------
    view : SchemaView
        The parse of a released file.
    vid : str
        A ``let_factor_case``.

    Returns
    -------
    list[Edit]
        The replacement of its ``->``.

    Raises
    ------
    MigrationError
        If the case has no ``->`` token, so the source is not v0.97.0
        surface.
    """
    return [token_edit(view, vid, "->", "=>")]


FEATURE = Feature(
    name="factor_case_arrows",
    vertex_collectors={"let_factor_case": case_arrow},
    rewrites=(
        RewriteExample(
            name="inline-and-multiline-cases",
            source=b"""object Class : FinSet 3
object Resp : FinSet 10

program model : Resp -> Resp
    let side = factor cls : Class in { 0 -> -1.0, 1 -> 1.0, 2 -> 0.5, }
    let size = factor cls : Class in {
        0 -> 2.0,
        1 -> 3.0,
        2 -> 4.0,
    }
    let mu = side[0] * size[1]
    observe y : Resp <- Normal(loc=mu, scale=1.0)
    return y
""",
            expected=b"""object Class : FinSet 3
object Resp : FinSet 10

program model : Resp -> Resp
    let side = factor cls : Class in { 0 => -1.0, 1 => 1.0, 2 => 0.5, }
    let size = factor cls : Class in {
        0 => 2.0,
        1 => 3.0,
        2 => 4.0,
    }
    let mu = side[0] * size[1]
    observe y : Resp <- Normal(loc=mu, scale=1.0)
    return y
""",
        ),
    ),
)
