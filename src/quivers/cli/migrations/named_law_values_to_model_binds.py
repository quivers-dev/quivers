"""Migrate model draws without changing their lexical binding or law lookup."""

from __future__ import annotations

import json
from collections.abc import Iterator
from functools import cache
from pathlib import Path

from quivers.cli.migrations._common import (
    MigrationError,
    SchemaView,
    parse_validated_source,
)

SOURCE_REVISION = "named-law-values"
SOURCE_RULE_COVERAGE = frozenset({"sample_step", "call_step"})


@cache
def _builtin_families() -> frozenset[str]:
    table = Path(__file__).with_name("v0_71_0_law_parameters.json")
    data = json.loads(table.read_text(encoding="utf-8"))
    return frozenset(data["families"]) | {"Truncate", "Pushforward"}


def _text(view: SchemaView, node: str, field: str) -> str:
    child = view.field(node, field)
    return "" if child is None else view.text(child)


def _ungroup(view: SchemaView, node: str | None) -> str | None:
    while node is not None and view.kind(node) == "expr_paren":
        node = next(
            (
                child
                for child in view.positional(node)
                if not view.kind(child).endswith("_comment")
            ),
            None,
        )
    return node


class _Recipes:
    """Recognize the predecessor's static recipe positions on its own CST.

    A top-level alias alone does not make a chain. Inside a chain, a
    declared morphism takes precedence and an undeclared leaf can be
    supplied by the host. Keep these cases apart when following aliases.
    """

    def __init__(
        self, view: SchemaView, definitions: dict[str, str], morphisms: frozenset[str]
    ) -> None:
        self.view = view
        self.definitions = definitions
        self.morphisms = morphisms

    def contains(self, name: str, seen: frozenset[str] = frozenset()) -> bool:
        if name in seen:
            return False
        node = _ungroup(self.view, self.definitions.get(name))
        if node is None:
            return False
        if self.view.kind(node) == "expr_ident":
            return self.contains(self._identifier(node), seen | {name})
        return self._chain(node, seen | {name})

    def _identifier(self, node: str) -> str:
        return next(
            self.view.text(child)
            for child in self.view.positional(node)
            if self.view.kind(child) == "identifier"
        )

    def _named_leaf(self, name: str, seen: frozenset[str]) -> bool:
        if name in self.morphisms or name not in self.definitions:
            return True
        if name in seen:
            return False
        node = _ungroup(self.view, self.definitions[name])
        if node is None:
            return False
        if self.view.kind(node) == "expr_ident":
            return self._named_leaf(self._identifier(node), seen | {name})
        return self._chain(node, seen | {name})

    def _chain(self, node: str | None, seen: frozenset[str]) -> bool:
        view = self.view
        node = _ungroup(view, node)
        if node is None:
            return False
        kind = view.kind(node)
        if kind in ("compose_expr", "tensor_expr"):
            return all(
                self._chain(view.field(node, field), seen)
                for field in ("left", "right")
            )
        if kind == "fan_expr":
            return all(self._chain(child, seen) for child in view.fields(node, "args"))
        if kind == "expr_ident":
            return self._named_leaf(self._identifier(node), seen)
        if kind in ("scan_expr", "repeat_expr", "stack_expr"):
            inner = _ungroup(view, view.field(node, "inner"))
            if inner is None or view.kind(inner) != "expr_ident":
                return False
            if kind == "scan_expr":
                return True
            count = _text(view, node, "count")
            return (
                bool(count)
                and int(count) > 0
                and self._named_leaf(self._identifier(inner), seen)
            )
        return False


def _steps(view: SchemaView, program: str) -> Iterator[str]:
    for step in view.fields(program, "steps"):
        yield from _nested_draws(view, step)


def _nested_draws(view: SchemaView, step: str) -> Iterator[str]:
    kind = view.kind(step)
    if kind in ("sample_step", "observe_step"):
        yield step
    elif kind == "marginalize_step":
        for scoped in view.fields(step, "scope"):
            yield from _nested_draws(view, scoped)


def _rewrite(source: bytes, external_families: frozenset[str]) -> bytes:
    schema = parse_validated_source(SOURCE_REVISION, source)
    view = SchemaView(schema, source)
    definitions: dict[str, str] = {}
    morphisms: set[str] = set()
    programs: dict[str, str] = {}
    for decl in view.top_level_decls():
        kind = view.kind(decl)
        if kind == "program_decl":
            programs[_text(view, decl, "name")] = decl
        elif kind == "define_decl":
            expr = view.field(decl, "value")
            if expr is not None:
                definitions[_text(view, decl, "name")] = expr
        elif kind == "morphism_decl":
            morphisms.update(view.text(name) for name in view.fields(decl, "names"))
    recipes = _Recipes(view, definitions, frozenset(morphisms))
    law_names = _builtin_families() | morphisms | definitions.keys() | external_families
    edits: list[tuple[int, int, bytes]] = []
    for decl in programs.values():
        formals = {
            _text(view, binder, "name")
            for binder in view.fields(decl, "binders")
            if (kind := view.field(binder, "kind")) is not None
            and view.kind(kind) == "morphism_kind"
        }
        for step in _steps(view, decl):
            operand = view.field(step, "morphism")
            if operand is None:
                raise MigrationError("predecessor draw lacks its operand")
            name = view.text(operand)
            start, _ = view.span(step)
            offset, _ = view.span(operand)
            is_recipe = recipes.contains(name)
            if name in formals and is_recipe:
                line = source.count(b"\n", 0, offset) + 1
                col = offset - source.rfind(b"\n", 0, offset)
                raise MigrationError(
                    f"{line}:{col}: {name!r} names both a lexical morphism "
                    "parameter and a global recipe in the predecessor; "
                    "disambiguate the predecessor source before migrating"
                )
            if view.kind(step) != "sample_step":
                continue
            if name in formals or is_recipe:
                operation = b"apply"
            elif name in programs:
                operation = b"program"
            elif name in law_names:
                operation = b"sample"
            else:
                line = source.count(b"\n", 0, offset) + 1
                col = offset - source.rfind(b"\n", 0, offset)
                raise MigrationError(
                    f"{line}:{col}: cannot resolve model draw {name!r}; "
                    "for an external law, pass its catalog name as external_families "
                    "to named_law_values_to_model_binds.migrate() in Python"
                )
            if source[start : start + 6] != b"sample":
                raise MigrationError("predecessor draw lacks its sample keyword")
            edits.extend(
                ((start, start + 6, b"let"), (offset, offset, operation + b" "))
            )
    target = bytearray(source)
    for start, end, replacement in sorted(edits, reverse=True):
        target[start:end] = replacement
    return bytes(target)


def migrate(source: bytes, *, external_families: frozenset[str] = frozenset()) -> bytes:
    """Validate the predecessor and rewrite model bindings into current syntax.

    Custom law names known only to a compilation-local catalog can be
    given explicitly. This parameter identifies the law position without
    choosing how the compiler resolves a law/morphism name collision.
    """
    target = _rewrite(source, external_families)
    parse_validated_source(
        "explicit-model-bindings", target, role="explicit model binding target"
    )
    return target
