"""Opt-in library migration for projects adopting the grammar packages."""

from __future__ import annotations

from quivers.cli.migrations._common import (
    MigrationError,
    SchemaView,
    parse_validated_source,
)
from quivers.cli.migrations._features import (
    Edit,
    apply_edits,
    is_identifier_kind,
    replace_span,
)

_MODULES = {
    "std.grammar.ccg.semantics": "ccg.semantics",
    "std.grammar.ccg": "ccg",
    "std.grammar.lambek": "tlg",
}


def migrate_grammar_imports(source: bytes) -> bytes:
    """Rewrite imports and unaliased uses on the current surface, preserving trivia."""
    if b"std.grammar." not in source:
        return source
    view = SchemaView(parse_validated_source("HEAD", source), source)
    edits: list[Edit] = []
    prefixes: dict[str, str] = {}
    paths: set[str] = set()
    bindings: set[str] = set()
    imports: list[tuple[str, str, str | None, str | None]] = []
    for vertex in view.schema.vertices:
        if vertex.kind != "import_decl":
            continue
        path = view.field(vertex.id, "path")
        assert path is not None
        paths.add(path)
        old = view.text(path)
        alias = view.field(vertex.id, "alias")
        items = view.field(vertex.id, "items")
        if old in _MODULES:
            imports.append((path, old, alias, items))
        bindings.add(view.text(alias) if alias else old)

    for path, old, alias, items in imports:
        target = _MODULES[old]
        if old == "std.grammar.ccg" and items is not None:
            names = {view.text(item) for item in view.fields(items, "names")}
            if names and not names.intersection({"Composition", "CrossedComposition"}):
                target = "categorial"
        if alias is None:
            if target in bindings:
                raise MigrationError(
                    f"{target} is already bound. Alias the import of {old} before migrating."
                )
            prefixes[old] = target
        edits.append(replace_span(view, path, target))
    if not edits:
        return source

    # Match whole leading path segments, with ccg.semantics before ccg.
    for vertex in view.schema.vertices:
        if vertex.id in paths or not is_identifier_kind(vertex.kind):
            continue
        text = view.text(vertex.id)
        for old in _MODULES:
            if text == old or text.startswith(old + "."):
                if old in prefixes:
                    edits.append(
                        replace_span(view, vertex.id, prefixes[old] + text[len(old) :])
                    )
                break
    output = apply_edits(source, edits)
    parse_validated_source("HEAD", output, role="migration output")
    return output


__all__: list[str] = []
