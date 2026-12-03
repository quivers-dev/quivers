"""Tree walkers for notation declarations, ``open notation``, and quotations."""

from __future__ import annotations

import ast
from typing import Literal

from quivers.dsl.ast_nodes._shared import Statement
from quivers.dsl.ast_nodes.notation import (
    NotationAntiquote,
    NotationAtom,
    NotationDecl,
    NotationGroup,
    NotationItem,
    NotationPatternItem,
    NotationProduction,
    NotationRelation,
    OpenNotationDecl,
    QiecQuotation,
    QiecQuotationPattern,
)
from quivers.dsl.parser._helpers import _field_text, _required_field
from quivers.dsl.parser._registry import ParseError, _Tree
from quivers.dsl.parser.expressions import _QIEC_VALUE_WALKERS, _walk_let_arith
from quivers.dsl.parser.object_terms import walk_object_term
from quivers.dsl.parser.options import _walk_option_block

NOTATION_STATEMENT_KINDS = frozenset({"notation_decl", "open_notation_decl"})
"""The vertex kinds of the notation statements."""

_ATOM_CATEGORIES: dict[str, Literal["identifier", "integer", "string", "symbol"]] = {
    "identifier": "identifier",
    "integer": "integer",
    "string": "string",
    "notation_symbol": "symbol",
}

_OPENERS: dict[str, Literal["(", "[", "{"]] = {"(": "(", "[": "[", "{": "{"}


def _raw(t: _Tree, vid: str) -> str:
    """The source text of a vertex, never renamed by name resolution.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The vertex.

    Returns
    -------
    str
        The bytes of its span, decoded.
    """
    start, end = _span(t, vid)
    return t.source[start:end].decode("utf-8")


def _span(t: _Tree, vid: str) -> tuple[int, int]:
    """The byte span of a vertex.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The vertex.

    Returns
    -------
    tuple[int, int]
        Its start and end byte offsets.
    """
    consts = t.consts(vid)
    return int(consts["start-byte"]), int(consts["end-byte"])


def _docs(t: _Tree, vid: str) -> tuple[str, ...]:
    """The ``#!`` doc comment lines of a declaration.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The declaration vertex.

    Returns
    -------
    tuple[str, ...]
        Each line without its ``#!`` opener and one following space.
    """
    group = t.field(vid, "docs")
    if group is None:
        return ()
    lines: list[str] = []
    for line_vid in t.positional(group):
        if t.kind(line_vid) != "doc_comment":
            continue
        text = t.text(line_vid).removeprefix("#!")
        lines.append((text[1:] if text.startswith(" ") else text).rstrip())
    return tuple(lines)


def walk_notation_items(t: _Tree, vid: str) -> tuple[NotationItem, ...]:
    """Walk the token tree under a quotation or a group.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        A ``quotation``, ``quotation_pattern``, or ``notation_group``
        vertex.

    Returns
    -------
    tuple[NotationItem, ...]
        Its items in source order.

    Raises
    ------
    ParseError
        If a child is not a token-tree item.
    """
    items: list[NotationItem] = []
    for child in t.positional(vid):
        kind = t.kind(child)
        line, col = t.line_col(child)
        start, end = _span(t, child)
        category = _ATOM_CATEGORIES.get(kind)
        if category is not None:
            items.append(
                NotationAtom(
                    category=category,
                    text=_raw(t, child),
                    start=start,
                    end=end,
                    line=line,
                    col=col,
                )
            )
            continue
        if kind == "notation_block":
            items.extend(walk_notation_items(t, child))
            continue
        if kind == "notation_group":
            opener = _OPENERS.get(t.source[start : start + 1].decode("utf-8"))
            if opener is None:
                raise ParseError(
                    f"line {line}, col {col}: a group opens with (, [, or {{"
                )
            items.append(
                NotationGroup(
                    opener=opener,
                    items=walk_notation_items(t, child),
                    start=start,
                    end=end,
                    line=line,
                    col=col,
                )
            )
            continue
        if kind == "antiquotation":
            name = t.field(child, "name")
            value = t.field(child, "value")
            items.append(
                NotationAntiquote(
                    name=None if name is None else t.text(name),
                    value=None if value is None else _walk_let_arith(t, value),
                    start=start,
                    end=end,
                    line=line,
                    col=col,
                )
            )
            continue
        raise ParseError(f"line {line}, col {col}: {kind} is not a quotation token")
    return tuple(items)


def walk_quotation(t: _Tree, vid: str) -> QiecQuotation:
    """Walk a ``quotation`` vertex in a value position.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The ``quotation`` vertex.

    Returns
    -------
    QiecQuotation
        The quotation with its token tree.
    """
    line, col = t.line_col(vid)
    return QiecQuotation(
        items=walk_notation_items(t, vid),
        source=_raw(t, vid),
        start=_span(t, vid)[0],
        line=line,
        col=col,
    )


def walk_quotation_pattern(t: _Tree, vid: str) -> QiecQuotationPattern:
    """Walk a ``quotation_pattern`` vertex.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The ``quotation_pattern`` vertex.

    Returns
    -------
    QiecQuotationPattern
        The pattern with its token tree.

    Raises
    ------
    ParseError
        If an antiquotation in the pattern is ``$(e)``, which names no
        pattern variable.
    """
    line, col = t.line_col(vid)
    items = walk_notation_items(t, vid)
    _refuse_value_antiquotes(items)
    return QiecQuotationPattern(
        items=items, source=_raw(t, vid), start=_span(t, vid)[0], line=line, col=col
    )


def _refuse_value_antiquotes(items: tuple[NotationItem, ...]) -> None:
    """Refuse ``$(e)`` in a pattern quotation.

    Parameters
    ----------
    items : tuple[NotationItem, ...]
        A pattern quotation's token tree.

    Raises
    ------
    ParseError
        At the first ``$(e)``: a pattern antiquotation binds a name.
    """
    for item in items:
        if isinstance(item, NotationGroup):
            _refuse_value_antiquotes(item.items)
        elif isinstance(item, NotationAntiquote) and item.name is None:
            raise ParseError(
                f"line {item.line}, col {item.col}: an antiquotation in a pattern "
                "binds a name; write `$x` (or `$_`) and test the value in a guard"
            )


def _walk_production(t: _Tree, vid: str) -> NotationProduction:
    """Walk one ``notation_production``.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The production vertex.

    Returns
    -------
    NotationProduction
        The production.
    """
    line, col = t.line_col(vid)
    items: list[NotationPatternItem] = []
    for item in t.fields(vid, "items"):
        item_line, item_col = t.line_col(item)
        if t.kind(item) == "string":
            items.append(
                NotationPatternItem(
                    token=ast.literal_eval(_raw(t, item)), line=item_line, col=item_col
                )
            )
        else:
            items.append(
                NotationPatternItem(hole=t.text(item), line=item_line, col=item_col)
            )
    options = t.field(vid, "options")
    return NotationProduction(
        name=_raw(t, _required_field(t, vid, "name")),
        items=tuple(items),
        template=walk_object_term(t, _required_field(t, vid, "template")),
        options=() if options is None else _walk_option_block(t, options),
        line=line,
        col=col,
    )


def _walk_relation(t: _Tree, vid: str) -> NotationRelation:
    """Walk one ``notation_relation``.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The relation vertex.

    Returns
    -------
    NotationRelation
        ``a > b`` or ``a = b``.
    """
    line, col = t.line_col(vid)
    tighter = t.field(vid, "tighter")
    if tighter is not None:
        return NotationRelation(
            left=_raw(t, tighter),
            relation=">",
            right=_raw(t, _required_field(t, vid, "looser")),
            line=line,
            col=col,
        )
    left, right = t.fields(vid, "same")
    return NotationRelation(
        left=_raw(t, left), relation="=", right=_raw(t, right), line=line, col=col
    )


def walk_notation_statement(t: _Tree, vid: str) -> Statement:
    """Walk a notation declaration or an ``open notation`` statement.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        A vertex whose kind is in `NOTATION_STATEMENT_KINDS`.

    Returns
    -------
    Statement
        The `NotationDecl` or `OpenNotationDecl`.

    Raises
    ------
    ParseError
        If the vertex is not a notation statement.
    """
    kind = t.kind(vid)
    line, col = t.line_col(vid)
    if kind == "notation_decl":
        return NotationDecl(
            name=_field_text(t, vid, "name"),
            syntax=_field_text(t, vid, "syntax"),
            productions=tuple(
                _walk_production(t, child) for child in t.fields(vid, "productions")
            ),
            relations=tuple(
                _walk_relation(t, child) for child in t.fields(vid, "relations")
            ),
            docs=_docs(t, vid),
            line=line,
            col=col,
        )
    if kind == "open_notation_decl":
        return OpenNotationDecl(
            target=_raw(t, _required_field(t, vid, "notation")), line=line, col=col
        )
    raise ParseError(f"unexpected notation statement kind: {kind}")


_QIEC_VALUE_WALKERS["quotation"] = walk_quotation


__all__ = [
    "NOTATION_STATEMENT_KINDS",
    "walk_notation_items",
    "walk_notation_statement",
    "walk_quotation",
    "walk_quotation_pattern",
]
