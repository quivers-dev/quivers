"""Records, variants, rows, function values, and ``where`` definitions.

The release adds record types ``{l : T | r}`` and variant types
``<l : T, m | r>`` over one row syntax, the binder kind ``Row``, the row
predicates ``r ++ s ~ t`` and ``{l : T} <= r`` in static telescopes,
function types with an effect row ``A -> B !{e}``, the expressions
``{l = v}``, ``{x with l = v}``, ``x ++ y``, ``x \\ l``, ``<l = v>``, and
``case { l(x) => e }``, ``where`` blocks of local ``define``s after a
computation's body, and the declaration ``record NAME {row}``.

Hop kind: a reserved-name rewrite, with one cut.

Probe: every released form that shares a token with the new rules parses
at v0.72.0 and at HEAD to identical trees and passes through unchanged:
braces as constructor options (``Real 1 {low=-1.0}``), as ``factor`` case
lists, as effect rows (``!{robust | rho lacks robust}``), and as an
enumerated object (``{a, b}``); ``<`` and ``>`` as comparisons;
``define f() : A -> B !{} =``, which reads the row after an arrow in a
computation's result position as the computation's own, exactly as
v0.72.0 does (the parser keeps both readings until one fails); and the
names ``record``, ``where``, and ``Row`` wherever v0.72.0 admits a name. The operations over
the labels of a row (``fold_fields``, ``map_fields``, ``get_field``,
``case_alternatives``, ``if_alternative``) are not grammar: a computation,
local, or lambda parameter of one of those names shadows the operation, so
released source that names one keeps its meaning.
The new rules are reachable only from a ``{`` or ``<`` that starts a type
or an expression, from ``++`` and ``\\`` between expressions, from
``case {`` in an expression, from ``where`` after a computation body, and
from ``record`` at the start of a declaration; v0.72.0 admits none of
those token sequences.

Keywords: ``record`` and ``where`` contextual (``keyword_collisions.py``:
zero hits each; ``where`` was already a keyword of morphism ``define``);
``case`` starts a case function in a value position, so earlier identifiers
spelled ``case`` become ``case_``;
``Row`` contextual: the corpus names objects and axes ``Row``
(``tests/transpile/fixtures/axes/matrix_kronecker.qvr``,
``docs/semantics/typing.md``), all outside the binder-kind position, and
those parse unchanged (logs/qiec-types/keywords-*.txt).

Cuts: a static binder whose sort is a user index sort named ``Row``
(``[i : Row]``) is a row binder at HEAD, so the hop refuses it, and the
``index Row = ...`` declaration such a binder needs, asking for the sort to
be renamed. No file in the corpus declares one.
"""

from __future__ import annotations

from collections.abc import Iterable

from quivers.cli.migrations._common import SchemaView
from quivers.cli.migrations._features import (
    Cut,
    Edit,
    Feature,
    IdentityProbe,
    Keyword,
    RewriteExample,
    refusal,
)

_RENAME = "rename the index sort, e.g. `index RowIndex = ...`, and its uses"


def _collect_row_sort(view: SchemaView, vid: str) -> Iterable[Edit]:
    """Refuse a static binder over a user index sort named ``Row``.

    Parameters
    ----------
    view : SchemaView
        The v0.72.0 parse of the file.
    vid : str
        A ``qiec_user_index_sort`` vertex.

    Returns
    -------
    Iterable[Edit]
        Nothing for any other sort name.

    Raises
    ------
    MigrationError
        For a sort named ``Row``, at the sort's name.
    """
    if view.text(vid).strip() != "Row":
        return ()
    raise refusal(
        view,
        view.span(vid)[0],
        "`Row` is the kind of row binders, so a binder over an index sort of "
        "that name changes meaning",
        _RENAME,
    )


def _collect_row_index(view: SchemaView, vid: str) -> Iterable[Edit]:
    """Refuse the declaration of an index sort named ``Row``.

    Parameters
    ----------
    view : SchemaView
        The v0.72.0 parse of the file.
    vid : str
        An ``index_decl`` vertex.

    Returns
    -------
    Iterable[Edit]
        Nothing for any other sort name.

    Raises
    ------
    MigrationError
        For a sort named ``Row``, at its name.
    """
    name = view.field(vid, "name")
    if name is None or view.text(name).strip() != "Row":
        return ()
    raise refusal(
        view,
        view.span(name)[0],
        "an index sort named `Row` cannot be used as a binder's sort",
        _RENAME,
    )


_BRACES = b"""object Unit01 : Real 1 {low=-1.0, high=1.0}
object Colors : {red, green}
object Item : FinSet 3
object Score : Real 1

program scored : Item -> Score
    let s <- sample Normal(loc=0.0, scale=1.0)
    let t = factor i : Item in { 0 -> s, 1 -> 2.0 * s, 2 -> 0.5 }
    let u = s < 1.0 && s > 0.0
    return s

export scored
"""

_ROWS = b"""effect Robust
    shrink : Real -> Real

instance robust : Robust

define open_row(x : Real) : Real !{robust | rho lacks robust} =
    let y <- open_row(x)
    return y

define pure_arrow() : Real -> Real !{} =
    return x -> x
"""

_NAMES = b"""object Row : FinSet 4
object Col : FinSet 2

define record(where : Real) : Real !{} =
    let Row = where * 2.0
    return Row

morphism where : Row -> Col
"""

_LABEL_OPERATIONS = b"""define fold_fields(x : Real) : Real !{} =
    return x

define get_field(map_fields : Real, case_alternatives : Real) : Real !{} =
    let if_alternative = map_fields + case_alternatives
    let y <- fold_fields(if_alternative)
    return y
"""

_CUT_BINDER = b"""index Row = Top | Bottom

define pick[i : Row](x : Real) : Real !{} =
    return x
"""

FEATURE = Feature(
    name="rows_and_functions",
    vertex_collectors={
        "qiec_user_index_sort": _collect_row_sort,
        "index_decl": _collect_row_index,
    },
    probes=(
        IdentityProbe(name="brace-forms", source=_BRACES),
        IdentityProbe(name="rows-and-arrows", source=_ROWS),
        IdentityProbe(name="keyword-names", source=_NAMES),
        IdentityProbe(name="label-operation-names", source=_LABEL_OPERATIONS),
    ),
    cuts=(
        Cut(
            name="row-index-sort",
            source=_CUT_BINDER,
            line=1,
            column=7,
            replacement=_RENAME,
        ),
    ),
    rewrites=(
        RewriteExample(
            name="case-binder",
            source=b"define f(case : Real) : Real !{} =\n    return case\n",
            expected=b"define f(case_ : Real) : Real !{} =\n    return case_\n",
        ),
    ),
    keywords=(
        Keyword(word="case", policy="reserved", rename_to="case_"),
        Keyword(word="record", policy="contextual"),
        Keyword(word="where", policy="contextual"),
        Keyword(word="Row", policy="contextual"),
    ),
)
"""The rows-and-functions contribution to the release hop."""

__all__: list[str] = []
