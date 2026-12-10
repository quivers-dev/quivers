"""Tree walkers for ``test``, ``property`` and ``example`` declarations.

The walkers read a declaration's body into
[`TestDecl`][quivers.dsl.ast_nodes.testing.TestDecl]. `doc_examples` reads
the ``example`` blocks written in a declaration's ``#!`` doc comment: a doc
line ``example "title":`` followed by more deeply indented doc lines is an
example whose body is those lines, parsed by the same grammar as an
``example`` declaration and attached to the documented declaration.
"""

from __future__ import annotations

from collections.abc import Callable
import re

from quivers._document_evidence import EXAMPLE_OPTIONS
from quivers.dsl.ast_nodes.testing import (
    TestBinder,
    TestDecl,
    TestExpect,
    TestKind,
    TestLet,
    TestStep,
)
from quivers.dsl.parser._helpers import _field_text, _required_field
from quivers.dsl.parser._registry import ParseError, _Tree
from quivers.dsl.parser.expressions import _walk_let_arith
from quivers.dsl.parser.options import _walk_option_block
from quivers.dsl.parser.qiec import _walk_type

TEST_KINDS: dict[str, TestKind] = {
    "test_decl": "test",
    "property_decl": "property",
    "example_decl": "example",
}
"""The declaration vertices that declare test bodies, by the kind each
declares."""

EXAMPLE_HEAD = re.compile(
    r'^(?P<indent>\s*)example\s+(?P<title>"(?:[^"\\]|\\.)*")'
    rf"(?:\s*(?P<options>{EXAMPLE_OPTIONS}))?\s*:\s*$"
)
"""A doc-comment line opening an example block: ``example "title":``, or
``example "title" [numbers=float64]:`` with the options of an ``example``
declaration."""


def _docs(t: _Tree, vid: str) -> tuple[str, ...]:
    """A declaration's doc comment lines, as every declaration keeps them.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The declaration vertex.

    Returns
    -------
    tuple[str, ...]
        The lines without their ``#!`` openers, the one space after it, or
        trailing whitespace.
    """
    return tuple(
        (line[1:] if line.startswith(" ") else line).rstrip()
        for line in _raw_docs(t, vid)
    )


def _raw_docs(t: _Tree, vid: str) -> tuple[str, ...]:
    """A declaration's doc comment lines with their indentation.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The declaration vertex.

    Returns
    -------
    tuple[str, ...]
        The text after each ``#!``.
    """
    group = t.field(vid, "docs")
    if group is None:
        return ()
    lines: list[str] = []
    for line_vid in t.positional(group):
        if t.kind(line_vid) != "doc_comment":
            continue
        text = t.text(line_vid)
        lines.append(text[2:] if text.startswith("#!") else text)
    return tuple(lines)


def _title(text: str) -> str:
    """A string literal's content, its escapes kept as written.

    Parameters
    ----------
    text : str
        The literal, quotes included.

    Returns
    -------
    str
        The text between the quotes, as every string literal of the AST
        keeps it.
    """
    return text[1:-1] if len(text) >= 2 and text[0] == text[-1] == '"' else text


def walk_test_decl(t: _Tree, vid: str) -> TestDecl:
    """Walk one ``test``, ``property`` or ``example`` declaration.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The declaration vertex.

    Returns
    -------
    TestDecl
        The declaration.

    Raises
    ------
    ParseError
        If the vertex is not a test declaration or a required field is
        absent.
    """
    kind = TEST_KINDS.get(t.kind(vid))
    if kind is None:
        raise ParseError(f"expected a test declaration, got {t.kind(vid)!r} at {vid}")
    line, col = t.line_col(vid)
    options_vid = t.field(vid, "options")
    return TestDecl(
        kind=kind,
        name=_title(_field_text(t, vid, "name")),
        steps=tuple(_walk_step(t, step) for step in t.fields(vid, "steps")),
        binders=tuple(_walk_binder(t, binder) for binder in t.fields(vid, "binders")),
        options=() if options_vid is None else _walk_option_block(t, options_vid),
        docs=_docs(t, vid),
        line=line,
        col=col,
    )


def _walk_step(t: _Tree, vid: str) -> TestStep:
    """Walk one step of a test body.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The step vertex.

    Returns
    -------
    TestStep
        The step.

    Raises
    ------
    ParseError
        If the vertex is not a step.
    """
    line, col = t.line_col(vid)
    kind = t.kind(vid)
    if kind == "test_let":
        return TestLet(
            name=_field_text(t, vid, "name"),
            value=_walk_let_arith(t, _required_field(t, vid, "value")),
            line=line,
            col=col,
        )
    if kind == "test_expect":
        tolerance = t.field(vid, "tolerance")
        return TestExpect(
            subject=_walk_let_arith(t, _required_field(t, vid, "subject")),
            exact=t.field(vid, "exact") is not None,
            tolerance=None if tolerance is None else _walk_let_arith(t, tolerance),
            line=line,
            col=col,
        )
    raise ParseError(f"unexpected test step {kind!r} at line {line}, col {col}")


def _walk_binder(t: _Tree, vid: str) -> TestBinder:
    """Walk one quantified variable of a property.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The binder vertex.

    Returns
    -------
    TestBinder
        The binder.
    """
    line, col = t.line_col(vid)
    domain = t.field(vid, "domain")
    return TestBinder(
        name=_field_text(t, vid, "name"),
        type=_walk_type(t, _required_field(t, vid, "type")),
        domain=()
        if domain is None
        else tuple(_walk_let_arith(t, item) for item in t.positional(domain)),
        line=line,
        col=col,
    )


def doc_examples(
    t: _Tree,
    vid: str,
    subject: str,
    parse_example: Callable[[bytes, int], TestDecl],
) -> tuple[TestDecl, ...]:
    """The examples written in a declaration's doc comment.

    A doc line ``example "title":`` opens an example; the doc lines after
    it that are indented more deeply are its body. The body is parsed as
    the body of an ``example`` declaration, so it has the same steps and
    meaning, and an option block written before the colon
    (``example "title" [numbers=float64]:``) is that declaration's.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The documented declaration's vertex.
    subject : str
        The documented declaration's name.
    parse_example : Callable[[bytes, int], TestDecl]
        Parses one ``example`` declaration's source, given the source line
        its body starts on, so its diagnostics locate the doc comment.

    Returns
    -------
    tuple[TestDecl, ...]
        The examples, each with ``subject`` set.

    Raises
    ------
    ParseError
        If an example block has no body.
    """
    group = t.field(vid, "docs")
    if group is None:
        return ()
    lines = [
        (t.line_col(line_vid)[0], t.text(line_vid)[2:])
        for line_vid in t.positional(group)
        if t.kind(line_vid) == "doc_comment"
    ]
    examples: list[TestDecl] = []
    position = 0
    while position < len(lines):
        line_number, text = lines[position]
        head = EXAMPLE_HEAD.match(text)
        position += 1
        if head is None:
            continue
        depth = len(head.group("indent"))
        body: list[str] = []
        while position < len(lines):
            candidate = lines[position][1]
            if candidate.strip() and len(candidate) - len(candidate.lstrip()) <= depth:
                break
            body.append(candidate)
            position += 1
        while body and not body[-1].strip():
            body.pop()
        if not body:
            raise ParseError(
                f"line {line_number}: the doc-comment example {head.group('title')} "
                "has no body; indent its steps under it"
            )
        options = head.group("options")
        header = f"example {head.group('title')}" + (f" {options}" if options else "")
        source = f"{header} =\n" + "\n".join(body) + "\n"
        example = parse_example(source.encode("utf-8"), line_number)
        examples.append(example.with_(subject=subject, line=line_number))
    return tuple(examples)


__all__: list[str] = []
