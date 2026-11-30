"""Group consecutive predecessor site estimator assignments by lexical owner."""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass

from quivers.cli.migrations._common import (
    MigrationError,
    SchemaView,
    parse_validated_source,
)


SOURCE_REVISION = "explicit-model-bindings"
TARGET_REVISION = "v0.72.0"
SOURCE_RULE_COVERAGE = frozenset({"effect_law_decl"})
_ESTIMATOR_FIELDS = {"computation", "site", "estimator"}
_FIELD_KINDS = {
    "computation": "identifier",
    "site": "string",
    "estimator": "identifier",
}


@dataclass(frozen=True, slots=True)
class _Row:
    start: int
    end: int
    owner: bytes
    name: bytes
    site: bytes
    method: bytes
    has_docs: bool
    newline: bytes


def _policy_row(view: SchemaView, statement: str) -> _Row | None:
    """Read an old assignment using its grammar fields and original lexemes."""
    if view.kind(statement) != "effect_law_decl":
        return None
    options = view.field(statement, "options")
    assert options is not None
    entries = []
    for entry in view.outgoing_vids(options):
        if view.kind(entry) != "option_entry":
            continue
        key = view.field(entry, "key")
        value = view.field(entry, "value")
        if key is not None:
            entries.append((view.text(key), value))
    keys = {key for key, _ in entries}
    if not keys & _ESTIMATOR_FIELDS:
        return None
    name = view.field(statement, "name")
    assert name is not None
    name_start, name_end = view.span(name)
    marker = b"effect_law"
    start = next(
        position + text.encode("utf-8").index(marker)
        for position, text in view.interstitials(statement)
        if position < name_start and marker in text.encode("utf-8")
    )
    _, end = view.span(statement)
    line = view.source.count(b"\n", 0, start) + 1
    if keys != _ESTIMATOR_FIELDS or len(entries) != len(keys):
        raise MigrationError(
            f"line {line}: an estimator needs distinct computation, site, and estimator options"
        )
    values = {}
    for key, value in entries:
        if value is None or view.kind(value) != _FIELD_KINDS[key]:
            raise MigrationError(
                f"line {line}: estimator option {key!r} needs {_FIELD_KINDS[key]}"
            )
        lower, upper = view.span(value)
        values[key] = view.source[lower:upper]
    if view.source[start:end].endswith(b"\r\n"):
        newline = b"\r\n"
    elif view.source[start:end].endswith(b"\n"):
        newline = b"\n"
    else:
        newline = b"\r\n" if b"\r\n" in view.source else b"\n"
    return _Row(
        start,
        end,
        values["computation"],
        view.source[name_start:name_end],
        values["site"],
        values["estimator"],
        view.field(statement, "docs") is not None,
        newline,
    )


def migrate(source: bytes) -> bytes:
    """Preserve owner, row and comment order while replacing the old surface."""
    try:
        schema = parse_validated_source(SOURCE_REVISION, source)
    except MigrationError:
        # The target syntax tree can also locate old option blocks in a
        # partly migrated file. The current AST parser checks every output row.
        schema = parse_validated_source(
            TARGET_REVISION, source, role="mixed site estimator source"
        )
    view = SchemaView(schema, source)
    comments = sorted(
        (*view.span(vertex.id), vertex.kind)
        for vertex in schema.vertices
        if vertex.kind in {"line_comment", "block_comment"}
    )
    comment_starts = [start for start, _, _ in comments]
    output = bytearray()
    cursor = 0
    previous: _Row | None = None
    for statement in view.top_level_decls():
        row = _policy_row(view, statement)
        if row is None:
            previous = None
            continue
        new_group = (
            previous is None
            or previous.owner != row.owner
            or row.has_docs
            or source[cursor : row.start].strip()
        )
        output.extend(source[cursor : row.start])
        if new_group:
            output.extend(b"effect_law for " + row.owner + row.newline)
        first = bisect_left(comment_starts, row.start)
        last = bisect_left(comment_starts, row.end, lo=first)
        for start, end, kind in comments[first:last]:
            newline = row.newline
            if kind == "line_comment":
                # The scanner includes a CR in the line-comment token.
                # Reuse its source line ending so that CRLF gains no extra CR.
                if source[end : end + 1] == b"\n":
                    newline = b"\n"
                elif source[end : end + 2] == b"\r\n":
                    newline = b"\r\n"
            output.extend(b"    " + source[start:end] + newline)
        output.extend(
            b"    estimator " + row.name + b" at " + row.site + b" = " + row.method
        )
        if row.end < len(source) or source[row.start : row.end].endswith(b"\n"):
            output.extend(row.newline)
        cursor = row.end
        previous = row
    output.extend(source[cursor:])
    target = bytes(output)
    target_tree = parse_validated_source(
        TARGET_REVISION, target, role="site estimator target"
    )
    target_view = SchemaView(target_tree, target)
    for declaration in target_view.top_level_decls():
        if _policy_row(target_view, declaration) is not None:
            raise MigrationError(
                "site estimator target retains a predecessor assignment"
            )
    return target


__all__ = []
