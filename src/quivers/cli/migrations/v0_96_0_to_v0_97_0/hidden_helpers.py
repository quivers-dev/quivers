"""The helpers a deduction generates are hidden; its equality is ``==``.

The grammar is unchanged. At v0.96.0 every declaration a deduction ``D``
generated was named ``D.<member>``, so source could call the structural
equality of its items, ``D.eq(a, b)``, and the derivation, goal test,
chart and normalization helpers (``D.derive``, ``D.goal``, ``D.lhs0``,
``D.weighted_run``, ...). The working compiler names only the members a
program uses below a deduction in the open, its families, handlers and the
values ``run``, ``show``, ``goals``, ``closure``, the fact-list and chart
cells and the outcome and proof rows. Every other generated declaration is
named with a member that begins with ``$``, which no source spells, so a
released reference to it no longer checks.

``D.eq(a, b)`` has an exact rewrite: ``==`` between two items calls the
same structural equality, so the call becomes ``a == b``, a bind of it,
``let m : Bool <- D.eq(a, b)``, becomes the pure binding ``let m : Bool =
a == b``, and a call ending a computation becomes ``return a == b``. An
argument that is not a variable, call, annotation or parenthesized
expression is parenthesized, so the comparison reads the arguments the call
did. Every other reference to a hidden helper, and ``D.eq`` used as a value
or called with other than two positional arguments, has no rewrite, since
no member the target names computes it, and the hop refuses it at its
position with the members to use instead.

The hop reads a reference ``D.m`` this way only where the file shows every
name ``m`` can take: ``D`` is a deduction declared in the file, every
signature, lexicon or view it takes symbols from is declared there too and
no lexicon file is read, ``m`` is no member the target names, and ``m`` is
no label written in those declarations, since a vocabulary symbol named as
a helper was that symbol at v0.96.0 and still is. A deduction declared
elsewhere is left to the checker. The references read are calls, values and
type names. A search of the repository corpus, its fenced documentation
blocks and test sources found two released calls, ``Agreement.eq`` and
``Reading.eq`` in the deduction guide, both binds of two items, and no
other reference to a hidden helper of a deduction the file declares; the
package workspaces have none.
"""

from __future__ import annotations

from quivers.cli.migrations._common import SchemaView
from quivers.cli.migrations._features import (
    Cut,
    Edit,
    Feature,
    IdentityProbe,
    RewriteExample,
    refusal,
    token_edit,
)
from quivers.cli.migrations.v0_96_0_to_v0_97_0._deductions import (
    PROVIDED_MEMBERS,
    FileDeductions,
    parents,
)
from quivers.dsl.parser._registry import ParseTree
from quivers.dsl.parser.scopes import Occurrence, analyze_names

__all__: list[str] = []

_POSITIONS = frozenset(
    {
        ("qiec_call_computation", "callee"),
        ("let_call", "func"),
        ("let_var", "<child>"),
        ("qiec_type_name", "name"),
    }
)
"""The positions a reference to a generated declaration is read in."""

_CALLS = {"qiec_call_computation": "arguments", "let_call": "args"}
"""The call vertices and the edge to their arguments."""

_ATOMIC = frozenset(
    {"let_var", "let_call", "qiec_annotated_value", "let_paren", "let_bool"}
)
"""Argument forms an ``==`` reads without parentheses."""

_WHOLE_VALUES = frozenset(
    {
        ("qiec_return_computation", "value"),
        ("qiec_pure_binding", "value"),
        ("let_step", "value"),
        ("qiec_if_computation", "condition"),
    }
)
"""Positions holding a whole expression, where a comparison needs no
parentheses."""

_EQ_REPLACEMENT = "`==` between the two items, `a == b`"


def _helper_replacement(deduction: str) -> str:
    """The members to write in place of a hidden helper.

    Parameters
    ----------
    deduction : str
        The deduction's name.

    Returns
    -------
    str
        The replacement text of the refusal.
    """
    return (
        f"a member the deduction provides: `{deduction}.run` for its run, "
        f"`{deduction}.goals` or `{deduction}.closure` for what facts derive, "
        f"`{deduction}.Certificate.search` for a proof, or `==` for equality "
        "of items"
    )


def _comparand(view: SchemaView, vid: str) -> str:
    """An argument of the equality as an operand of ``==``.

    Parameters
    ----------
    view : SchemaView
        The parse.
    vid : str
        The argument.

    Returns
    -------
    str
        Its text, parenthesized unless it is atomic.
    """
    text = view.text(vid)
    return text if view.kind(vid) in _ATOMIC else f"({text})"


def _call_end(view: SchemaView, vid: str) -> int:
    """The offset one past a call's closing parenthesis.

    Parameters
    ----------
    view : SchemaView
        The parse.
    vid : str
        The call.

    Returns
    -------
    int
        The offset.
    """
    end = view.span(vid)[0]
    for start, text in view.interstitials(vid):
        index = text.rfind(")")
        if index >= 0:
            end = start + len(text[:index].encode("utf-8")) + 1
    return end


def _rewrite_equality(
    view: SchemaView,
    use: Occurrence,
    call: str,
    up: dict[str, tuple[str, str]],
) -> list[Edit] | None:
    """Rewrite one call ``D.eq(a, b)`` to ``a == b``.

    Parameters
    ----------
    view : SchemaView
        The parse.
    use : Occurrence
        The callee's occurrence.
    call : str
        The call vertex.
    up : dict[str, tuple[str, str]]
        Each vertex's parent and the edge from it.

    Returns
    -------
    list[Edit] or None
        The edits, or ``None`` when the call is not of two positional
        arguments.
    """
    arguments = view.fields(call, _CALLS[view.kind(call)])
    others = [
        child
        for child in view.outgoing_vids(call)
        if child not in arguments and view.span(child)[0] != use.start
    ]
    if len(arguments) != 2 or others:
        return None
    if any(view.kind(argument).endswith("named_argument") for argument in arguments):
        return None
    comparison = f"{_comparand(view, arguments[0])} == {_comparand(view, arguments[1])}"
    start, end = use.start, _call_end(view, call)
    parent, edge = up[call]
    parent_kind = view.kind(parent)
    if view.kind(call) == "let_call":
        text = comparison if (parent_kind, edge) in _WHOLE_VALUES else f"({comparison})"
        return [Edit(start=start, end=end, replacement=text)]
    if (parent_kind, edge) in {
        ("qiec_bind_computation", "first"),
        ("call_step", "call"),
    }:
        if parent_kind == "call_step" and view.field(parent, "index") is not None:
            return None
        return [
            token_edit(view, parent, "<-", "=", hi=start),
            Edit(start=start, end=end, replacement=comparison),
        ]
    return [Edit(start=start, end=end, replacement=f"return {comparison}")]


def _hidden_helpers(view: SchemaView) -> tuple[Edit, ...]:
    """Rewrite each equality call of a hidden helper and refuse the rest.

    Parameters
    ----------
    view : SchemaView
        The parse of a released file.

    Returns
    -------
    tuple[Edit, ...]
        The edits rewriting ``D.eq(a, b)`` to ``a == b``.

    Raises
    ------
    MigrationError
        At the first other reference to a hidden helper of a deduction the
        file declares.
    """
    deductions = FileDeductions(view)
    if not deductions.closed:
        return ()
    names = analyze_names(ParseTree(view.schema, view.source))
    declared = {item.name for item in names.declarations}
    up = parents(view)
    callees = {
        view.span(callee)[0]: vid
        for vid in up
        if view.kind(vid) in _CALLS
        for callee in (view.field(vid, "callee") or view.field(vid, "func"),)
        if callee is not None
    }
    edits: list[Edit] = []
    for use in sorted((*names.occurrences, *names.nested), key=lambda item: item.start):
        if (
            use.local
            or use.role != "reference"
            or (use.parent_kind, use.field) not in _POSITIONS
        ):
            continue
        head, _, rest = use.text.partition(".")
        if head not in deductions.closed or not rest:
            continue
        member = rest.split(".")[0]
        if (
            member in PROVIDED_MEMBERS
            or member in deductions.labels
            or member in declared
        ):
            continue
        call = callees.get(use.start)
        if rest == "eq" and call is not None:
            rewritten = _rewrite_equality(view, use, call, up)
            if rewritten is not None:
                edits.extend(rewritten)
                continue
        raise refusal(
            view,
            use.start,
            f"{use.text!r} names the generated member {member!r} of the "
            f"deduction {head!r}, which the working grammar hides",
            _EQ_REPLACEMENT if member == "eq" else _helper_replacement(head),
        )
    return tuple(edits)


_DEDUCTION = b"""import std.semiring

object Domain : FinSet 1

deduction G[W = std.semiring.Boolean] : Domain -> Domain [start=done]
    atoms need, done
    rule r : need |- done
"""

FEATURE = Feature(
    name="hidden_helpers",
    file_collectors=(_hidden_helpers,),
    probes=(
        IdentityProbe(
            name="provided-members-and-symbols",
            source=_DEDUCTION
            + b"""
define items() : G.Item !{} =
    let shown <- G.show((G.need() : G.Item))
    return G.done
""",
        ),
        IdentityProbe(
            name="symbol-named-as-a-helper",
            source=b"""import std.semiring

object Domain : FinSet 1

deduction G[W = std.semiring.Boolean] : Domain -> Domain [start=done]
    atoms need, done, goal
    rule r : need |- goal

define reached() : G.Item !{} =
    return G.goal
""",
        ),
        IdentityProbe(
            name="equality-of-a-syntax-sort",
            source=b"""syntax Lambda
    sorts
        Term : object
        Name : data
    constructors
        Const : Name -> Term

define same(a : Lambda.Term, b : Lambda.Term) : Bool !{} =
    let m <- Lambda.Term.eq(a, b)
    return m
""",
        ),
    ),
    rewrites=(
        RewriteExample(
            name="typed-bind",
            source=_DEDUCTION
            + b"""
define same(a : G.Item, b : G.Item) : Bool !{} =
    let m : Bool <- G.eq(a, b)
    return m
""",
            expected=_DEDUCTION
            + b"""
define same(a : G.Item, b : G.Item) : Bool !{} =
    let m : Bool = a == b
    return m
""",
        ),
        RewriteExample(
            name="bind-of-an-annotated-item",
            source=_DEDUCTION
            + b"""
define needed(a : G.Item) : Bool !{} =
    let m <- G.eq(a, (G.need() : G.Item))
    if m then
        return true
    else
        return false
""",
            expected=_DEDUCTION
            + b"""
define needed(a : G.Item) : Bool !{} =
    let m = a == (G.need() : G.Item)
    if m then
        return true
    else
        return false
""",
        ),
        RewriteExample(
            name="returned-and-ending-calls",
            source=_DEDUCTION
            + b"""
define returned(a : G.Item) : Bool !{} =
    return G.eq(a, G.done)

define ending(a : G.Item) : Bool !{} =
    G.eq(a, G.need)
""",
            expected=_DEDUCTION
            + b"""
define returned(a : G.Item) : Bool !{} =
    return a == G.done

define ending(a : G.Item) : Bool !{} =
    return a == G.need
""",
        ),
        RewriteExample(
            name="program-steps",
            source=_DEDUCTION
            + b"""object R : Real 1

program p : Domain -> R
    let m <- G.eq(G.done, G.need)
    let k = G.eq(G.done, G.need)
    score s = 1.0
    return s
""",
            expected=_DEDUCTION
            + b"""object R : Real 1

program p : Domain -> R
    let m = G.done == G.need
    let k = G.done == G.need
    score s = 1.0
    return s
""",
        ),
    ),
    cuts=(
        Cut(
            name="equality-as-a-value",
            source=_DEDUCTION
            + b"""
define equality() : Bool !{} =
    let f = G.eq
    return true
""",
            line=10,
            column=13,
            replacement=_EQ_REPLACEMENT,
        ),
        Cut(
            name="goal-test-called",
            source=_DEDUCTION
            + b"""
define reached(a : G.Item) : Bool !{} =
    let b <- G.goal(a)
    return b
""",
            line=10,
            column=14,
            replacement=_helper_replacement("G"),
        ),
        Cut(
            name="normalization-helper-called",
            source=_DEDUCTION
            + b"""
define group() : Real !{} =
    G.lhs0()
""",
            line=10,
            column=5,
            replacement=_helper_replacement("G"),
        ),
    ),
)
