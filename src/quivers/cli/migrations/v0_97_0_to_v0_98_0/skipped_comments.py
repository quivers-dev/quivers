"""A comment that opens an indented body is read, not skipped.

A doc comment ``#! text``, a pragma ``#[k = v]`` or ``#![k = v]`` and a
block comment ``#{ text }#`` are tokens of the grammar. At v0.97.0 the
scanner skipped every line that starts with ``#`` while it looked for the
first item of an indented body, so one of these forms on such a line was an
ordinary comment to the end of its line. Now it is read: a doc comment or a
pragma there has no place in most bodies and does not parse, and what follows
a block comment on its line, once skipped with it, would be a part of the
program.

The hop puts a space after the ``#`` of each skipped line, which makes it
the ordinary comment it was. A block comment stays one where the target
reads it, and only what follows it on its line becomes a comment; a body of
`NO_LINE_BEFORE` takes no block comment on a line above its first item. A doc comment directly above a declaration that
carries documentation is left as written: it documents that declaration, and
documentation has no part in what a program computes.
"""

from __future__ import annotations

import re

from quivers.cli.migrations._common import SchemaView
from quivers.cli.migrations._features import Edit, Feature, RewriteExample, insert_at

__all__: list[str] = []

DOCUMENTED = frozenset(
    {
        "alphabet_spec",
        "bijector_decl",
        "bundle_decl",
        "category_decl",
        "composition_decl",
        "computation_decl",
        "computation_spec",
        "contraction_decl",
        "decoder_decl",
        "deduction_decl",
        "deduction_signature_decl",
        "deduction_spec",
        "define_decl",
        "deriving_decl",
        "distribution_decl",
        "effect_decl",
        "effect_instance_decl",
        "effect_law_decl",
        "effect_law_owner_decl",
        "encoder_decl",
        "example_decl",
        "experiment_decl",
        "export_decl",
        "exported_decl",
        "family_spec",
        "handler_decl",
        "hole_decl",
        "implicit_decl",
        "import_decl",
        "index_decl",
        "index_map_decl",
        "indexed_family_decl",
        "interpretation_decl",
        "judgment_decl",
        "lexicon_decl",
        "link_decl",
        "loss_decl",
        "meta_decl",
        "model_decl",
        "module_decl",
        "module_spec",
        "morphism_decl",
        "notation_decl",
        "object_decl",
        "pattern_synonym_decl",
        "program_decl",
        "program_spec",
        "property_decl",
        "record_decl",
        "relation_compose_decl",
        "relation_decl",
        "relation_spec",
        "relation_transform_decl",
        "rule_decl",
        "schema_decl",
        "scoped_operation_decl",
        "score_binding_decl",
        "semiring_decl",
        "share_decl",
        "signature_decl",
        "static_assert_decl",
        "string_graph_decl",
        "syntax_decl",
        "test_decl",
        "theory_decl",
        "typed_hole_decl",
        "view_decl",
    }
)
"""The released rules whose declaration takes a doc comment."""


_HELD = frozenset(
    {
        "block_comment",
        "doc_comment",
        "lexicon_pragma",
        "line_comment",
        "pragma_inner",
        "pragma_outer",
        "string",
    }
)
"""The released rules that hold a ``#`` as their own text.

A declaration with docs starts with a ``#`` too, and it holds none of the
lines of its body.
"""


NO_LINE_BEFORE = frozenset(
    {
        "computation_decl",
        "loss_decl",
        "qiec_case_branch",
        "qiec_handle_computation",
        "qiec_handler_operation_clause",
        "qiec_handler_return_clause",
        "qiec_if_computation",
        "qiec_instance_computation",
    }
)
"""The target's rules with a body that takes no line before its first item.

A block comment alone on a line leaves the line's end to the body, so these
refuse one there, and every other body reads it as the comment it is.
"""

_BLOCK = re.compile(rb"#\{[^}]*(?:\}[^#][^}]*)*\}#")
"""A block comment, as both releases write one."""


def _skipped_lines(view: SchemaView) -> list[int]:
    """The offsets of the ``#`` of each richer comment v0.97.0 skipped.

    Parameters
    ----------
    view : SchemaView
        The released parse of the file.

    Returns
    -------
    list[int]
        Each line's first character, when it opens a doc comment, a pragma
        or a block comment that no token of the parse holds.
    """
    held = [
        view.span(vertex.id)
        for vertex in view.schema.vertices
        if view.kind(vertex.id) in _HELD
    ]
    found: list[int] = []
    start = 0
    for line in view.source.splitlines(keepends=True):
        offset = start + len(line) - len(line.lstrip(b" \t"))
        start += len(line)
        if view.source[offset : offset + 2] in (b"#!", b"#[", b"#{") and not any(
            low <= offset < high for low, high in held
        ):
            found.append(offset)
    return found


def _body(view: SchemaView, offset: int) -> frozenset[str]:
    """The rules whose body a skipped line opens.

    Parameters
    ----------
    view : SchemaView
        The released parse of the file.
    offset : int
        The line's first character.

    Returns
    -------
    frozenset[str]
        The rules of the narrowest vertices around the line, several when
        one spans no more than another it holds.
    """
    around = [
        (high - low, view.kind(vertex.id))
        for vertex in view.schema.vertices
        for low, high in [view.span(vertex.id)]
        if low <= offset < high
    ]
    narrowest = min(width for width, _ in around)
    return frozenset(kind for width, kind in around if width == narrowest)


def _as_comment(view: SchemaView, offset: int) -> list[Edit]:
    """Write one line v0.97.0 skipped so that the target skips it too.

    A block comment the target reads in its place is kept, and what follows
    it on the line becomes an ordinary comment. Any other line becomes one
    from its start.

    Parameters
    ----------
    view : SchemaView
        The released parse of the file.
    offset : int
        The line's first character.

    Returns
    -------
    list[Edit]
        The edits, none when the target skips the line as it is.
    """
    line = view.source[offset:].splitlines()[0]
    block = _BLOCK.match(line)
    if block is None or _body(view, offset) & NO_LINE_BEFORE:
        return [insert_at(offset + 1, " ")]
    after = line[block.end() :]
    rest = after.lstrip(b" \t")
    if rest:
        return [insert_at(offset + len(line) - len(rest), "# ")]
    if after:
        return [
            Edit(start=offset + block.end(), end=offset + len(line), replacement="")
        ]
    return []


def _documents(view: SchemaView, offset: int) -> bool:
    """Whether the item below a comment is a declaration that carries docs.

    Parameters
    ----------
    view : SchemaView
        The released parse of the file.
    offset : int
        The comment's offset.

    Returns
    -------
    bool
        Whether the first item after the comment is of a `DOCUMENTED` rule,
        with no line but doc comments between them.
    """
    below = [
        (view.span(vertex.id)[0], view.kind(vertex.id))
        for vertex in view.schema.vertices
        if view.span(vertex.id)[0] > offset
        and not view.kind(vertex.id).endswith("comment")
    ]
    if not below:
        return False
    first = min(start for start, _ in below)
    between = view.source[offset:first].decode("utf-8").splitlines()
    if any(line.strip() and not line.strip().startswith("#!") for line in between):
        return False
    return any(kind in DOCUMENTED for start, kind in below if start == first)


def _written_as_comments(view: SchemaView) -> list[Edit]:
    """Write each line v0.97.0 skipped as an ordinary comment.

    Parameters
    ----------
    view : SchemaView
        The released parse of the file.

    Returns
    -------
    list[Edit]
        The edits of each, as `_as_comment` writes them.
    """
    return [
        edit
        for offset in _skipped_lines(view)
        if view.source[offset : offset + 2] != b"#!" or not _documents(view, offset)
        for edit in _as_comment(view, offset)
    ]


_PRAGMA = b"""define f(x : Real) : Real !{} =
    #[note = 1]
    let y = x + 1.0
    return y
"""

_CODE_BELOW_NOTHING = b"""define f(x : Real) : Real !{} =
    #{ off }# let x = 2.0
    return x
"""

FEATURE = Feature(
    name="skipped_comments",
    file_collectors=(_written_as_comments,),
    rewrites=(
        RewriteExample(
            name="pragma",
            source=_PRAGMA,
            expected=_PRAGMA.replace(b"#[", b"# ["),
        ),
        RewriteExample(
            name="doc-comment-above-a-step",
            source=_PRAGMA.replace(b"#[note = 1]", b"#! a step"),
            expected=_PRAGMA.replace(b"#[note = 1]", b"# ! a step"),
        ),
        RewriteExample(
            name="step-behind-a-block-comment",
            source=_CODE_BELOW_NOTHING,
            expected=_CODE_BELOW_NOTHING.replace(b"#{", b"# {"),
        ),
    ),
)
