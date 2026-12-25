"""Low-level helpers shared by the per-statement walkers."""

from __future__ import annotations

from quivers.dsl.ast_nodes import OpenedName
from quivers.dsl.parser._registry import ParseError, _Tree


def _required_text(
    t: _Tree, child_vid: str | None, parent_vid: str, field_name: str
) -> str:
    """Return the text of a required-by-grammar field, raising if missing.

    Tree-sitter guarantees the field exists on a successful parse, so
    a ``None`` here means the parse was corrupted (an ``ERROR`` node
    leaked through, or the grammar was edited without updating the
    walker).
    """
    if child_vid is None:
        raise ParseError(
            f"missing required {field_name!r} field at {parent_vid} (malformed parse)"
        )
    return t.text(child_vid)


def _required_field(t: _Tree, parent_vid: str, field_name: str) -> str:
    """Return a required-by-grammar field's vertex id, raising if missing."""
    child_vid = t.field(parent_vid, field_name)
    if child_vid is None:
        raise ParseError(
            f"missing required {field_name!r} field at {parent_vid} (malformed parse)"
        )
    return child_vid


def _field_text(t: _Tree, parent_vid: str, field_name: str) -> str:
    """Return the text of a required-by-grammar field."""
    return t.text(_required_field(t, parent_vid, field_name))


def opened_names(t: _Tree, vid: str, origin: str) -> tuple[OpenedName, ...]:
    """The bare labels of a declaration that an ``open`` reads as constructors.

    Parameters
    ----------
    t : _Tree
        The parsed file, read through its name view.
    vid : str
        The declaration's vertex.
    origin : str
        The declaration's flat name.

    Returns
    -------
    tuple[OpenedName, ...]
        Each such label with its constructor (`_Tree.opened_in`).
    """
    return tuple(
        OpenedName(name=name, reference=reference, origin=origin)
        for name, reference in t.opened_in(vid)
    )


__all__ = [
    "_field_text",
    "_required_field",
    "_required_text",
    "opened_names",
]
