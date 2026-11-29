"""Migrate the positional law values in the v0.71.0 expression grammar."""

from __future__ import annotations

from functools import cache
import json
from pathlib import Path
from typing import TypedDict

import panproto

from quivers.cli.migrations._common import (
    MigrationError,
    SchemaView,
    parse_validated_source,
)
from quivers.cli.migrations._grammar import _snapshot_dir


SOURCE_REVISION = "v0.71.0"
SOURCE_RULE_COVERAGE = frozenset({"let_call"})

_PROGRAM_VALUE_FIELDS = frozenset({("let_step", "value"), ("score_step", "value")})
_COMPUTATION_BINDINGS = frozenset({"qiec_pure_binding", "qiec_bind_computation"})
_PROGRAM_BINDINGS = frozenset({"let_step", "call_step", "score_step"})
_CALLABLE_DECLARATIONS = frozenset(
    {"computation_decl", "program_decl", "define_decl", "encoder_decl", "decoder_decl"}
)


class _Scheme(TypedDict):
    semantic: list[str]
    surface: list[str]


class _Family(TypedDict):
    positional: dict[str, _Scheme]
    named: list[list[str]]


class _PredecessorTables(TypedDict):
    families: dict[str, _Family]
    ordinary_calls: list[str]


@cache
def _tables() -> _PredecessorTables:
    path = Path(__file__).with_name("v0_71_0_law_parameters.json")
    return json.loads(path.read_text())


@cache
def _checked_value_fields() -> frozenset[tuple[str, str]]:
    """Read the named fields of the frozen grammar that lower checked values."""
    grammar = _snapshot_dir(SOURCE_REVISION) / "source/src/grammar.json"
    rules = json.loads(grammar.read_text())["rules"]
    fields = set()
    for owner, rule in rules.items():
        # The QIEC conditional uses a let expression directly for its test.
        symbols = (
            {"_qiec_value", "_let_arith"}
            if owner.startswith("qiec_")
            else {"_qiec_value"}
        )
        pending = [(rule, None)]
        while pending:
            node, field = pending.pop()
            if node.get("type") == "FIELD":
                field = node["name"]
            if node.get("type") == "SYMBOL" and node.get("name") in symbols and field:
                fields.add((owner, field))
            for child in node.values():
                if isinstance(child, dict):
                    pending.append((child, field))
                elif isinstance(child, list):
                    pending.extend(
                        (item, field) for item in child if isinstance(item, dict)
                    )
    return frozenset(fields)


def _field_text(view: SchemaView, parent: str, field: str) -> str:
    child = view.field(parent, field)
    return view.text(child) if child is not None else ""


def _declared_callables(view: SchemaView) -> tuple[set[str], set[str]]:
    """Read the declarations consulted before resolving predecessor calls."""
    callables = set()
    learned = set()
    for declaration in view.top_level_decls():
        kind = view.kind(declaration)
        if kind in _CALLABLE_DECLARATIONS:
            callables.add(_field_text(view, declaration, "name"))
        if kind == "signature_decl":
            callables.update(
                _field_text(view, child, "name")
                for child in view.outgoing_vids(declaration)
                if view.kind(child) == "constructor_decl"
            )
        if kind == "morphism_decl":
            names = {view.text(name) for name in view.fields(declaration, "names")}
            options = view.field(declaration, "options")
            if options is not None and any(
                view.kind(entry) == "option_entry"
                and _field_text(view, entry, "key") == "role"
                and _field_text(view, entry, "value") == "function"
                for entry in view.outgoing_vids(options)
            ):
                learned.update(names)
            callables.update(names)
    return callables, learned


def _ancestry(
    node: str, parents: dict[str, tuple[str, str]]
) -> tuple[tuple[str, str, str], ...]:
    """Walk concrete parent, incoming child, and field triples to the root."""
    ancestors = []
    while node in parents:
        parent, field = parents[node]
        ancestors.append((parent, node, field))
        node = parent
    return tuple(ancestors)


def _local_bindings(
    view: SchemaView, ancestors: tuple[tuple[str, str, str], ...]
) -> set[str]:
    """Read earlier program bindings and the enclosing lexical scopes."""
    names = set()
    for parent, child, field in ancestors:
        kind = view.kind(parent)
        if kind == "let_lambda" and field == "body":
            names.add(_field_text(view, parent, "param"))
        elif kind in _COMPUTATION_BINDINGS and field == "then":
            binder = view.field(parent, "binder")
            if binder is not None:
                names.add(_field_text(view, binder, "name"))
        elif kind in ("computation_decl", "program_decl"):
            names.update(view.text(node) for node in view.fields(parent, "params"))
            names.update(
                _field_text(view, node, "name")
                for node in view.fields(parent, "parameters")
            )
        if field in ("steps", "scope"):
            for sibling in view.fields(parent, field):
                if sibling == child:
                    break
                if view.kind(sibling) in _PROGRAM_BINDINGS:
                    names.add(_field_text(view, sibling, "name"))
    names.discard("")
    return names


def _located(view: SchemaView, call: str, message: str) -> MigrationError:
    start, _ = view.span(call)
    prefix = view.source[:start]
    line = prefix.count(b"\n") + 1
    column = start - prefix.rfind(b"\n") - 1
    return MigrationError(f"{line}:{column}: {message}")


def _labels(view: SchemaView, schema: panproto.Schema) -> list[tuple[int, bytes]]:
    """Resolve the old callee before assigning any parameter labels.

    In checked value positions the family registry precedes lexical
    value macros and named computation operands. Program let and score
    expressions first consult learned morphisms. Ordinary encoder, loss
    and decoder expressions have their own callable namespace. A program
    binding that can take either the checked or the native route is
    ambiguous when the routes would give its family-like name different
    meanings.
    """
    table = _tables()
    ordinary = frozenset(table["ordinary_calls"])
    checked_fields = _checked_value_fields()
    parents = {edge.tgt: (edge.src, edge.kind) for edge in schema.edges}
    declared, learned = _declared_callables(view)
    labels = []
    for vertex in schema.vertices:
        if vertex.kind != "let_call":
            continue
        call = vertex.id
        arguments = view.fields(call, "args")
        if any(view.kind(arg) == "let_named_argument" for arg in arguments):
            continue
        ancestors = _ancestry(call, parents)
        kinds = {view.kind(parent) for parent, _, _ in ancestors}
        fields = {(view.kind(parent), field) for parent, _, field in ancestors}
        is_program_value = "program_decl" in kinds and bool(
            fields & _PROGRAM_VALUE_FIELDS
        )
        if not (is_program_value or fields & checked_fields):
            continue
        callee = _field_text(view, call, "func")
        scoped_names = _local_bindings(view, ancestors)
        family = table["families"].get(callee)
        if family is None:
            if callee in ordinary or callee in declared or callee in scoped_names:
                continue
            raise _located(
                view,
                call,
                f"cannot resolve predecessor call {callee!r}; "
                "an external family requires its predecessor catalog",
            )
        if is_program_value:
            if callee in learned:
                continue
            if callee in scoped_names or callee in declared:
                raise _located(
                    view,
                    call,
                    f"predecessor call {callee!r} is ambiguous between a "
                    "family value and an ordinary program callable",
                )
        positional = family["positional"].get(str(len(arguments)))
        if positional is None:
            raise _located(
                view,
                call,
                f"family {callee!r} has no predecessor schema for "
                f"{len(arguments)} positional arguments",
            )
        labels.extend(
            (view.span(argument)[0], name.encode() + b"=")
            for argument, name in zip(arguments, positional["surface"], strict=True)
        )
    return labels


def _rewrite_source(schema: panproto.Schema, source: bytes) -> bytes:
    """Insert labels from the historical scope resolver without moving text."""
    patch = _labels(SchemaView(schema, source), schema)
    result = bytearray(source)
    for offset, label in sorted(patch, reverse=True):
        result[offset:offset] = label
    return bytes(result)


def migrate(source: bytes) -> bytes:
    """Migrate positional family values and validate the resulting grammar."""
    try:
        schema = parse_validated_source(SOURCE_REVISION, source)
    except MigrationError as predecessor_error:
        try:
            schema = parse_validated_source("HEAD", source)
        except MigrationError:
            raise predecessor_error from None
        if not any(vertex.kind == "let_named_argument" for vertex in schema.vertices):
            raise predecessor_error
    target = _rewrite_source(schema, source)
    parse_validated_source("HEAD", target, role="named law value target")
    return target


__all__ = []
