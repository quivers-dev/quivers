"""Rewrite the legacy relation and string graph score declarations."""

from __future__ import annotations

from quivers.cli.migrations._common import (
    MigrationError,
    SchemaView,
    parse_validated_source,
)


SOURCE_REVISION = "legacy-score-heads"
TARGET_REVISION = "v0.71.0"

_SCORE_FIELDS = {
    "relation_score_decl": (b"relation_score", "relation"),
    "string_graph_score_decl": (b"string_graph_score", "graph"),
}
SOURCE_RULE_COVERAGE = frozenset(_SCORE_FIELDS)


def _required_span(view: SchemaView, decl: str, field: str) -> tuple[int, int]:
    node = view.field(decl, field)
    if node is None:
        raise MigrationError(f"legacy score has no {field!r} field")
    return view.span(node)


def _terminal(view: SchemaView, decl: str, token: bytes) -> int:
    for position, text in view.interstitials(decl):
        offset = text.encode("utf-8").find(token)
        if offset >= 0:
            return position + offset
    raise MigrationError(f"legacy score is missing {token.decode('ascii')!r}")


def _score_edits(
    view: SchemaView, decl: str, spelling: bytes, operand_field: str
) -> list[tuple[int, int, bytes]]:
    """Keep the fields and comments while replacing the declaration syntax."""
    head = _terminal(view, decl, spelling)
    close = _terminal(view, decl, b"]")
    _, result_end = _required_span(view, decl, "result")
    operation_start, operation_end = _required_span(view, decl, "operation")
    operand = view.field(decl, operand_field)
    trivia = [
        (view.span(node), view.kind(node))
        for node in view.outgoing_vids(decl)
        if view.kind(node) in {"line_comment", "block_comment"}
    ]

    def comments(start: int, end: int) -> bytes:
        parts = []
        for (left, right), kind in trivia:
            if start <= left <= right <= end:
                suffix = (
                    view.source[right : right + 1] if kind == "line_comment" else b" "
                )
                parts.append(view.source[left:right] + suffix)
        return b"".join(parts)

    edits = [
        (head, head + len(spelling), b"define"),
        (result_end, operation_start, b" = " + comments(result_end, operation_start)),
    ]
    if operand is None:
        edits.append(
            (operation_end, close + 1, b"(" + comments(operation_end, close) + b")")
        )
    else:
        operand_start, operand_end = view.span(operand)
        edits.extend(
            (
                (
                    operation_end,
                    operand_start,
                    b"(" + comments(operation_end, operand_start),
                ),
                (operand_end, close + 1, comments(operand_end, close) + b")"),
            )
        )
    return edits


def migrate(source: bytes) -> bytes:
    """Replace score heads and option delimiters at the frozen successor."""
    original = parse_validated_source(SOURCE_REVISION, source)
    view = SchemaView(original, source)
    edits = []
    for decl in view.top_level_decls():
        fields = _SCORE_FIELDS.get(view.kind(decl))
        if fields is not None:
            edits.extend(_score_edits(view, decl, *fields))

    output = bytearray()
    cursor = 0
    for start, end, replacement in sorted(edits):
        output.extend(source[cursor:start])
        output.extend(replacement)
        cursor = end
    output.extend(source[cursor:])
    target = bytes(output)
    parse_validated_source(TARGET_REVISION, target, role="score-binding target")
    return target


__all__ = []
