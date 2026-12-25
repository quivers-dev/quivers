"""Typed holes in the editor: goals on hover, fills from what is in scope.

Each typed hole of a checked document is published as an information
diagnostic carrying its goal. Hovering a hole shows its goal type and the
bindings in scope there, as the kernel checker sees them
([`hole_goals`][quivers.qiec.goals.hole_goals]). The code actions at a hole
offer fills built from what is in scope: every binding whose type is the
goal, every constructor of the goal's family (with a fresh hole per field),
and a literal of a builtin goal type. A fill of a declaration hole writes
the declaration's body.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
import weakref

import didactic.api as dx

from quivers.cli.repl_session import Diagnostic
from quivers.dsl import ParseError
from quivers.dsl.parser.core import parse_tree
from quivers.qiec.declarations import ConstructorDecl
from quivers.qiec.goals import HoleGoal, hole_goals
from quivers.qiec.holes import HOLE_SIGIL
from quivers.qiec.module import QiecModule
from quivers.qiec.names import split_module
from quivers.qiec.types import (
    BOOL,
    INT,
    REAL,
    STRING,
    UNIT,
    TypeApplication,
    render_static,
)

_GOALS: weakref.WeakKeyDictionary[QiecModule, tuple[HoleGoal, ...]] = (
    weakref.WeakKeyDictionary()
)
"""The goals of each checked module an editor has asked about."""

_LITERALS: tuple[tuple[TypeApplication, tuple[str, ...]], ...] = (
    (INT, ("0",)),
    (REAL, ("0.0",)),
    (BOOL, ("true", "false")),
    (STRING, ('""',)),
    (UNIT, ("()",)),
)
"""A literal of each builtin type a goal may have."""


class HoleSpan(dx.Model):
    """Where a hole is written, in 0-based lines and character columns.

    Parameters
    ----------
    line : int
        The line of its first character.
    start : int
        The column of its first character.
    end : int
        The column just past its last character, on the same line.
    declaration : bool
        Whether the hole is a declaration hole ``?f(..) : T``, whose span
        is the declaration's header.
    """

    line: int
    start: int
    end: int
    declaration: bool = False


class HoleFill(dx.Model):
    """One way to fill a hole.

    Parameters
    ----------
    title : str
        What the editor shows, ``Fill ?x with y``.
    text : str
        The text that replaces the hole's span.
    """

    title: str
    text: str


def goals_of(module: QiecModule) -> tuple[HoleGoal, ...]:
    """The goals of a checked module's value holes, computed once per module.

    Parameters
    ----------
    module : QiecModule
        The checked module.

    Returns
    -------
    tuple[HoleGoal, ...]
        One goal per hole occurrence.
    """
    known = _GOALS.get(module)
    if known is None:
        known = hole_goals(module)
        _GOALS[module] = known
    return known


def _character_column(source: str, line: int, byte_column: int) -> int:
    """Convert a byte column of a 0-based line to a character column.

    Parameters
    ----------
    source : str
        The document.
    line : int
        The 0-based line.
    byte_column : int
        The column in UTF-8 bytes.

    Returns
    -------
    int
        The column in characters.
    """
    lines = source.split("\n")
    if not 0 <= line < len(lines):
        return byte_column
    encoded = lines[line].encode("utf-8")
    return len(encoded[:byte_column].decode("utf-8", errors="ignore"))


def hole_span(source: str, goal: HoleGoal) -> HoleSpan | None:
    """Find where a goal's hole is written in its document.

    Parameters
    ----------
    source : str
        The document the module was checked from.
    goal : HoleGoal
        The goal.

    Returns
    -------
    HoleSpan or None
        The span of the hole (``?x`` or ``?x : T``), or of the header of a
        declaration hole; None when the hole lies in another file or the
        document no longer parses.
    """
    origin = goal.origin
    if origin.line is None or origin.column is None:
        return None
    try:
        tree = parse_tree(source)
    except ParseError:
        return None
    for vid in tree.vertices:
        kind = tree.kind(vid)
        if kind not in ("let_hole", "typed_hole_decl"):
            continue
        if tree.line_col(vid) != (origin.line, origin.column):
            continue
        text = tree.text(vid).rstrip("\n").split("\n")[0].rstrip()
        line = origin.line - 1
        start = _character_column(source, line, origin.column)
        return HoleSpan(
            line=line,
            start=start,
            end=start + len(text),
            declaration=kind == "typed_hole_decl",
        )
    return None


def goal_at(module: QiecModule, source: str, line: int, column: int) -> HoleGoal | None:
    """The goal of the hole under a position.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    source : str
        The document.
    line : int
        The 0-based line.
    column : int
        The 0-based character column.

    Returns
    -------
    HoleGoal or None
        The goal whose hole covers the position, if any.
    """
    for goal in goals_of(module):
        span = hole_span(source, goal)
        if span is not None and span.line == line and span.start <= column <= span.end:
            return goal
    return None


def render_goal(goal: HoleGoal, write: Callable[[str, int], str]) -> str:
    """Render a goal for a hover pane.

    Parameters
    ----------
    goal : HoleGoal
        The goal.
    write : Callable[[str, int], str]
        Writes a stored name the goal mentions, as the source at a line
        does.

    Returns
    -------
    str
        Markdown: the hole and its type, then each binding in scope.
    """
    spell = partial(write, line=goal.origin.line or 0)
    lines = [
        f"**Goal** `{HOLE_SIGIL}{spell(goal.name)} : {render_static(goal.type, spell)}`",
        "",
        f"in `{spell(goal.declaration)}`",
    ]
    if goal.bindings:
        lines += ["", "**In scope**", ""]
        lines += [
            f"- `{local.name} : {render_static(local.type, spell)}`"
            for local in goal.bindings
        ]
    else:
        lines += ["", "Nothing is in scope."]
    return "\n".join(lines)


def _constructor_fill(goal: HoleGoal, constructor: ConstructorDecl) -> str:
    """A constructor application with a fresh hole for each field.

    Parameters
    ----------
    goal : HoleGoal
        The goal the constructor builds.
    constructor : ConstructorDecl
        The constructor.

    Returns
    -------
    str
        ``C()`` or ``C(?x_1, ?x_2)``.
    """
    name = split_module(constructor.name)[1]
    fields = ", ".join(
        f"{HOLE_SIGIL}{goal.name}_{position}"
        for position in range(1, len(constructor.fields) + 1)
    )
    return f"{name}({fields})"


def fill_candidates(goal: HoleGoal, module: QiecModule) -> tuple[HoleFill, ...]:
    """The fills of a hole from what is in scope at it.

    Parameters
    ----------
    goal : HoleGoal
        The goal.
    module : QiecModule
        The checked module, whose families give the constructors.

    Returns
    -------
    tuple[HoleFill, ...]
        The bindings of the goal's type, innermost first; then the goal
        family's constructors in declaration order; then literals of a
        builtin goal type.
    """
    texts: list[str] = [
        local.name for local in reversed(goal.bindings) if local.type == goal.type
    ]
    if isinstance(goal.type, TypeApplication):
        family = next(
            (
                item
                for item in module.families
                if item.type_constructor.id == goal.type.constructor.id
            ),
            None,
        )
        if family is not None:
            declared = {item.id: item for item in module.constructors}
            texts += [
                _constructor_fill(goal, declared[identity])
                for identity in family.constructors
                if identity in declared
            ]
    for type_, literals in _LITERALS:
        if goal.type == type_:
            texts += list(literals)
    return tuple(
        HoleFill(title=f"Fill {HOLE_SIGIL}{goal.name} with {text}", text=text)
        for text in dict.fromkeys(texts)
    )


def fill_edit(source: str, span: HoleSpan, fill: HoleFill) -> tuple[HoleSpan, str]:
    """The text edit a fill makes.

    Parameters
    ----------
    source : str
        The document.
    span : HoleSpan
        The hole's span.
    fill : HoleFill
        The fill.

    Returns
    -------
    tuple[HoleSpan, str]
        The span to replace and its replacement. A value hole is replaced by
        the fill; a declaration hole ``?f(..) : T !{e}`` becomes the
        ``define`` whose body returns the fill.
    """
    if not span.declaration:
        return span, fill.text
    header = source.split("\n")[span.line][span.start : span.end]
    definition = "define " + header.removeprefix(HOLE_SIGIL)
    if "!{" not in header:
        definition += " !{}"
    return span, f"{definition} =\n    return {fill.text}"


def hole_diagnostics(
    module: QiecModule, write: Callable[[str, int], str]
) -> list[Diagnostic]:
    """Publish each hole's goal as an information diagnostic.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    write : Callable[[str, int], str]
        Writes a stored name a goal mentions, as the source at a line does.

    Returns
    -------
    list[Diagnostic]
        One ``qiec-hole`` diagnostic per hole, at the hole.
    """
    return [
        Diagnostic(
            message="goal " + goal.render(partial(write, line=goal.origin.line or 0)),
            severity="info",
            line=goal.origin.line or 0,
            col=goal.origin.column or 0,
            code="qiec-hole",
        )
        for goal in goals_of(module)
    ]


__all__ = [
    "HoleFill",
    "HoleSpan",
    "fill_candidates",
    "fill_edit",
    "goal_at",
    "goals_of",
    "hole_diagnostics",
    "hole_span",
    "render_goal",
]
