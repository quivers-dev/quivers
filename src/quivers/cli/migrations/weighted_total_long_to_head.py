"""Migrate the published indexed weighted total to a resumption list."""

from __future__ import annotations

from typing import TYPE_CHECKING

from quivers.cli.migrations._common import (
    MigrationError,
    SchemaView,
    parse_validated_source,
)

from quivers.cli.migrations.legacy_score_heads_to_head import (
    SOURCE_REVISION as TARGET_REVISION,
)

if TYPE_CHECKING:
    import panproto


SOURCE_REVISION = "weighted-total-long"
SOURCE_RULE_COVERAGE = frozenset({"qiec_weighted_total", "qiec_weighted_total_head"})


def _required_field(view: SchemaView, node: str, name: str) -> str:
    field = view.field(node, name)
    if field is None:
        raise MigrationError(f"legacy weighted total has no {name!r} field")
    return field


def _moved_comments(
    view: SchemaView, body: str, responses: tuple[int, int], suffix: tuple[int, int]
) -> tuple[bytes, bytes]:
    """Keep comment tokens from the removed coefficient and index syntax."""
    comments = []
    pending = view.outgoing_vids(body)
    while pending:
        node = pending.pop()
        kind = view.kind(node)
        if kind not in {"line_comment", "block_comment"}:
            pending.extend(view.outgoing_vids(node))
            continue
        start, end = view.span(node)
        if any(left <= start <= end <= right for left, right in (responses, suffix)):
            continue
        comment = view.source[start:end]
        if kind == "line_comment":
            newline = b"\r\n" if view.source[end:].startswith(b"\r\n") else b"\n"
            comment += newline
        comments.append((start, comment))
    before, after = bytearray(), bytearray()
    for start, comment in sorted(comments):
        target = before if start < responses[0] else after
        target.extend(comment + b" ")
    return bytes(before), bytes(after)


def _rewrite(source: bytes, schema: panproto.Schema) -> bytes:
    """Use source CST fields to replace the matched bodies and keep trivia."""
    view = SchemaView(schema, source)
    changes = []
    for vertex in schema.vertices:
        if vertex.kind != "qiec_handler_operation_clause":
            continue
        clause = vertex.id
        body = view.field(clause, "body")
        if body is None or view.kind(body) != "qiec_weighted_total":
            continue

        def field(name: str) -> str:
            return view.text(_required_field(view, body, name))

        parameters = tuple(
            view.text(_required_field(view, parameter, "name"))
            for parameter in view.fields(clause, "parameters")
        )
        weights = tuple(view.text(weight) for weight in view.fields(body, "weights"))
        responses = view.fields(body, "responses")
        index = field("head")[5:-1].strip()
        try:
            count = int(field("count"))
        except ValueError as error:
            raise MigrationError(
                "legacy weighted total count is not an integer"
            ) from error
        start, end = view.span(body)
        if (
            not 2 <= count <= 32
            or count != len(responses)
            or count != len(weights)
            or weights != parameters
            or index in weights
            or field("weight_index") != index
            or field("response_index") != index
        ):
            raise MigrationError(
                f"legacy weighted total at byte {start} has an invalid count, "
                "coefficient order or occurrence index"
            )

        response_start = view.span(responses[0])[0]
        response_end = view.span(responses[-1])[1]
        addition_start = view.span(_required_field(view, body, "addition"))[0]
        before, after = _moved_comments(
            view, body, (response_start, response_end), (addition_start, end)
        )
        short = (
            b"resume "
            + before
            + b"["
            + source[response_start:response_end]
            + b"] using ("
            + after
            + source[addition_start:end]
        )
        changes.append((start, end, short))

    output = bytearray(source)
    for start, end, short in sorted(changes, reverse=True):
        output[start:end] = short
    return bytes(output)


def migrate(source: bytes) -> bytes:
    """Rewrite checked legacy syntax and validate the resulting grammar."""
    original = parse_validated_source(SOURCE_REVISION, source)
    target = _rewrite(source, original)
    parse_validated_source(TARGET_REVISION, target, role="weighted-total target")
    return target


def from_release(source: bytes) -> bytes:
    """Validate both grammars and preserve the released source bytes."""
    parse_validated_source("v0.70.0", source)
    parse_validated_source(SOURCE_REVISION, source, role="weighted-total predecessor")
    return source


__all__ = []
