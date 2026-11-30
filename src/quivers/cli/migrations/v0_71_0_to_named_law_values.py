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
TARGET_REVISION = "named-law-values"
SOURCE_RULE_COVERAGE = frozenset({"let_call"})

_PROGRAM_VALUE_FIELDS = frozenset({("let_step", "value"), ("score_step", "value")})
_CALLABLE_DECLARATIONS = frozenset(
    {"computation_decl", "program_decl", "define_decl", "encoder_decl", "decoder_decl"}
)
# The predecessor's checked collection operators resolve bare names in
# these positions as lambda macros. Ordinary variable references read value binders.
_COLLECTION_CALLBACK_ARGUMENTS = {"map": 1, "fold": 2}
_VALUE_BUILTINS_BEFORE_MACROS = frozenset({"site", "log_prob", "log_mass"})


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


def _declared_callables(view: SchemaView) -> tuple[set[str], set[str], set[str]]:
    """Read the declarations consulted before resolving predecessor calls."""
    callables = set()
    learned = set()
    deductions = set()
    for declaration in view.top_level_decls():
        kind = view.kind(declaration)
        if kind in _CALLABLE_DECLARATIONS:
            callables.add(_field_text(view, declaration, "name"))
        if kind == "deduction_decl":
            deductions.add(_field_text(view, declaration, "name"))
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
    return callables | deductions, learned, deductions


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


def _ungroup(view: SchemaView, node: str | None) -> str | None:
    """Read the expression whose grouping the predecessor parser erases."""
    while node is not None and view.kind(node) == "let_paren":
        (node,) = (
            child
            for child in view.outgoing_vids(node)
            if view.kind(child).startswith("let_")
        )
    return node


def _local_macros(
    view: SchemaView, ancestors: tuple[tuple[str, str, str], ...]
) -> dict[str, str]:
    """Resolve the enclosing lambda macros in lexical order."""
    names: dict[str, str] = {}

    def bind(binder: str, definition: str) -> None:
        value = _ungroup(view, view.field(definition, "value"))
        if value is not None and view.kind(value) == "let_lambda":
            names.setdefault(_field_text(view, binder, "name"), value)

    for parent, child, field in ancestors:
        kind = view.kind(parent)
        if kind == "qiec_pure_binding" and field == "then":
            binder = view.field(parent, "binder")
            if binder is not None:
                bind(binder, parent)
        if field in ("steps", "scope"):
            siblings = view.fields(parent, field)
            for sibling in reversed(siblings[: siblings.index(child)]):
                if view.kind(sibling) == "let_step":
                    bind(sibling, sibling)
    return names


def _is_collection_callback(
    view: SchemaView, ancestors: tuple[tuple[str, str, str], ...]
) -> bool:
    """Recognize a value-side lookup in the predecessor's callable scope."""
    for parent, child, field in ancestors:
        kind = view.kind(parent)
        if kind == "let_paren":
            continue
        if kind != "let_call" or field != "args":
            return False
        position = _COLLECTION_CALLBACK_ARGUMENTS.get(_field_text(view, parent, "func"))
        return (
            position is not None
            and view.fields(parent, "args").index(child) == position
        )
    return False


def _traverse_body_calls(
    view: SchemaView, schema: panproto.Schema, parents: dict[str, tuple[str, str]]
) -> tuple[set[str], set[str]]:
    """Distinguish the root of a traverse callback from its value operands."""
    roots: set[str] = set()
    macro_args: set[str] = set()
    macro_roots: dict[str, str] = {}
    macro_names: set[str] = set()
    for vertex in schema.vertices:
        if vertex.kind != "qiec_call_computation":
            continue
        if _field_text(view, vertex.id, "callee") != "traverse":
            continue
        arguments = view.fields(vertex.id, "arguments")
        if len(arguments) != 2:
            continue
        callback = _ungroup(view, arguments[1])
        if callback is None:
            continue
        name = view.text(callback) if view.kind(callback) == "let_var" else None
        function = callback
        if name is not None:
            macros = _local_macros(view, _ancestry(vertex.id, parents))
            function = macros.get(name)
        if function is None or view.kind(function) != "let_lambda":
            continue
        body = _ungroup(view, view.field(function, "body"))
        if body is None or view.kind(body) != "let_call":
            continue
        roots.add(body)
        if name is not None:
            macro_args.add(callback)
            macro_roots[function] = body
            macro_names.add(name)

    mixed: set[str] = set()
    if macro_roots:
        preceding_calls = _tables()["families"].keys() | _VALUE_BUILTINS_BEFORE_MACROS
        for vertex in schema.vertices:
            if vertex.kind == "let_var" and vertex.id not in macro_args:
                name = view.text(vertex.id)
                if name not in macro_names:
                    continue
                ancestors = _ancestry(vertex.id, parents)
                if not _is_collection_callback(view, ancestors):
                    continue
            elif vertex.kind == "let_call" and vertex.id not in roots:
                name = _field_text(view, vertex.id, "func")
                if name not in macro_names or name in preceding_calls:
                    continue
                ancestors = _ancestry(vertex.id, parents)
            else:
                continue
            macros = _local_macros(view, ancestors)
            function = macros.get(name)
            if function is not None and function in macro_roots:
                mixed.add(macro_roots[function])
    return roots, mixed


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
    declared, learned, deductions = _declared_callables(view)
    traverse_roots, mixed_callbacks = _traverse_body_calls(view, schema, parents)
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
        family = table["families"].get(callee)
        if call in traverse_roots:
            if call in mixed_callbacks and family is not None:
                raise _located(
                    view,
                    call,
                    f"cannot resolve {callee!r} in a shared traverse "
                    "callback used as both a computation and a value",
                )
            continue
        scoped_names = _local_macros(view, ancestors)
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
            if callee in scoped_names or callee in deductions:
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
            schema = parse_validated_source(TARGET_REVISION, source)
        except MigrationError:
            raise predecessor_error from None
        if not any(vertex.kind == "let_named_argument" for vertex in schema.vertices):
            raise predecessor_error
    target = _rewrite_source(schema, source)
    parse_validated_source(TARGET_REVISION, target, role="named law value target")
    return target


__all__ = []
