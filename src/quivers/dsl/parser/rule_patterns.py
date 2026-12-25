"""Walk the premises and conclusions of rules.

`walk_rule_pattern` is the only place a slash spine (``Y |e Z ... n``) is
read: a spine anywhere else is not a pattern of a rule schema and
`quivers.dsl.parser.expressions` refuses it.
"""

from __future__ import annotations

from quivers.dsl.ast_nodes import (
    ObjectEffectApply,
    ObjectExpr,
    ObjectSequence,
    ObjectSpine,
)
from quivers.dsl.parser._helpers import _required_text
from quivers.dsl.parser._registry import ParseError, _Tree
from quivers.dsl.parser.expressions import _walk_type


def walk_rule_pattern(t: _Tree, vid: str) -> ObjectExpr:
    """Walk a premise or conclusion of a rule, reading slash spines.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        An object-expression vertex.

    Returns
    -------
    ObjectExpr
        The pattern; a spine becomes an `ObjectSpine`, and a name sequence
        an `ObjectSequence`.

    Raises
    ------
    ParseError
        If a spine is malformed.
    """
    kind = t.kind(vid)
    line, col = t.line_col(vid)
    if kind == "object_paren":
        return walk_rule_pattern(t, t.positional(vid)[0])
    if kind == "object_spine":
        head = t.field(vid, "head")
        if head is None:
            raise ParseError(f"object_spine missing head at {vid}")
        return ObjectSpine(
            head=walk_rule_pattern(t, head),
            slash=_required_text(t, t.field(vid, "slash"), vid, "slash"),
            argument=_required_text(t, t.field(vid, "argument"), vid, "argument"),
            length=_required_text(t, t.field(vid, "length"), vid, "length"),
            line=line,
            col=col,
        )
    if kind == "object_sequence":
        return ObjectSequence(
            argument=_required_text(t, t.field(vid, "argument"), vid, "argument"),
            length=_required_text(t, t.field(vid, "length"), vid, "length"),
            line=line,
            col=col,
        )
    if kind == "object_effect_apply":
        effect = _required_text(t, t.field(vid, "effect"), vid, "effect")
        return ObjectEffectApply(
            effect=effect,
            args=tuple(walk_rule_pattern(t, arg) for arg in t.fields(vid, "args")),
            line=line,
            col=col,
        )
    return _walk_type(t, vid)


__all__ = ["walk_rule_pattern"]
