"""Comments and clause words the target reads as more than v0.97.0 did."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path

import pytest

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations._common import (
    MigrationError,
    SchemaView,
    parse_validated_source,
)
from quivers.cli.migrations._features import apply_edits
from quivers.cli.migrations._grammar import parse as parse_at
from quivers.cli.migrations.v0_97_0_to_v0_98_0.skipped_comments import (
    DOCUMENTED,
    NO_LINE_BEFORE,
    _body,
    _skipped_lines,
    _written_as_comments,
)
from quivers.dsl import loads
from tests.cli._chain_support import at_head

_BODY = """define f(x : Real) : Real !{{}} =
    {line}
    let y = x + 1.0
    return y
"""


@pytest.mark.parametrize(
    "line",
    [
        "#! a step",
        "#[note = 1]",
        "#![note = 1]",
        "#{ off }#",
        "#{ off }# let x = 5.0",
        "#[note = 1] let x = 5.0",
    ],
)
def test_a_skipped_line_becomes_the_comment_it_was(line: str) -> None:
    migrated = hop.migrate(_BODY.format(line=line).encode()).decode()
    assert migrated == _BODY.format(line=f"# {line[1:]}")
    assert hop.migrate(migrated.encode()).decode() == migrated
    assert loads(at_head(migrated)).run("f", 0.5).value == 1.5


@pytest.mark.parametrize(
    "source",
    [
        "module M\n    #! doubles\n    export define f(x : Real) : Real !{} =\n"
        "        return x\n",
        "module M\n    #! one\n    #! two\n    export define f(x : Real) : Real !{} =\n"
        "        return x\n",
        "signature S\n    #! a type\n    family T : Type\n",
        "define f(x : Real) : Real !{} =\n    # plain\n    return x\n",
        "#{ a block\n#! of one\n#[or = 2]\n}#\ndefine f(x : Real) : Real !{} =\n"
        "    return x\n",
    ],
)
def test_a_comment_with_a_place_is_left_as_written(source: str) -> None:
    assert hop.migrate(source.encode()).decode() == source


def test_a_doc_comment_parted_from_its_declaration_becomes_a_comment() -> None:
    source = (
        "module M\n    #! one\n    # plain\n    export define f(x : Real) : Real !{} =\n"
        "        return x\n"
    )
    migrated = hop.migrate(source.encode()).decode()
    assert migrated == source.replace("#! one", "# ! one")


Grammar = dict[str, "Grammar"] | list["Grammar"] | str | int | float | bool | None


def _carries_docs(rule: Grammar) -> bool:
    """Whether a grammar rule has a ``docs`` field."""
    if isinstance(rule, dict):
        if rule.get("type") == "FIELD" and rule.get("name") == "docs":
            return True
        return any(map(_carries_docs, rule.values()))
    return isinstance(rule, list) and any(map(_carries_docs, rule))


def test_the_documented_rules_are_the_released_grammar_s() -> None:
    grammars = Path(__file__).parents[2] / "grammars/qvr/vcs/parsers"
    released = json.loads(
        (grammars / hop.SOURCE_REVISION / "source/src/grammar.json").read_text()
    )
    assert DOCUMENTED == {
        name for name, rule in released["rules"].items() if _carries_docs(rule)
    }


_DEDUCTION = """import std.semiring

object Token : FinSet 2

deduction G[W = std.semiring.Boolean] : Token -> Token
"""

_POSITIONS = {
    "theory-sort": "theory T\n    sorts WORD, Ob\n",
    "sort-line": "syntax LF\n    sorts\n        WORD : object\n    constructors\n"
    "        App : WORD, WORD -> WORD\n",
    "syntax-name": "syntax WORD\n    sorts\n        Term : object\n",
    "binder": "define f(x : Real[Fin 2]) : Real[Fin 2] !{} =\n"
    "    return for WORD : Fin 2. x[WORD]\n",
    "size-binder": "define f[WORD : Nat](x : Real[Fin WORD]) : Real !{} =\n"
    "    return sum(x)\n",
    "draw": "object Out : Real 1\n\nprogram p : Out -> Out\n"
    "    let WORD <- sample Normal(loc=0.0, scale=1.0)\n    return WORD\n",
    "atom": f"{_DEDUCTION}    atoms WORD, b\n    rule r : WORD |- b\n",
    "second-entry": f"{_DEDUCTION}    atoms b, c\n    atoms WORD\n"
    "    rule r : WORD |- b\n",
}


@pytest.mark.parametrize("word", ["formers", "sorts", "extends"])
@pytest.mark.parametrize("position", _POSITIONS)
def test_a_word_that_opens_a_new_clause_is_still_a_name(
    position: str, word: str
) -> None:
    """Each place where v0.97.0 reads the word as a name reads it so at the target.

    No name begins a line inside an entry: an ``atoms`` list and a rule are
    each one line in both grammars.
    """
    source = _POSITIONS[position].replace("WORD", word).encode()
    names = {}
    for revision in (hop.SOURCE_REVISION, hop.TARGET_REVISION):
        view = SchemaView(parse_at(revision, source), source)
        kinds = {vertex.id: view.kind(vertex.id) for vertex in view.schema.vertices}
        assert "ERROR" not in kinds.values(), revision
        names[revision] = sorted(
            view.span(vid)
            for vid, kind in kinds.items()
            if kind == "identifier" and view.text(vid) == word
        )
    assert names[hop.SOURCE_REVISION] == names[hop.TARGET_REVISION]
    assert len(names[hop.SOURCE_REVISION]) == _POSITIONS[position].count("WORD")
    assert hop.migrate(source) == source


@pytest.mark.parametrize("line", ["#! a step", "#[note = 1]", "#{ off }# let x = 5.0"])
def test_a_documented_declaration_keeps_no_skipped_line(line: str) -> None:
    """The docs start the declaration with a ``#`` and hold none of its body."""
    source = f"""#! Adds one.
define f(x : Real) : Real !{{}} =
    {line}
    let y = x + 1.0
    return y
"""
    migrated = hop.migrate(source.encode()).decode()
    assert migrated == source.replace(line, "# " + line[1:])
    assert loads(at_head(migrated)).run("f", 0.5).value == 1.5


_OPENED = {
    "module": "module M\n    {line}\n    export define f(x : Real) : Real !{{}} =\n"
    "        return x + 1.0\n",
    "documented module": "#! A module.\nmodule M\n    {line}\n"
    "    export define f(x : Real) : Real !{{}} =\n        return x + 1.0\n",
    "signature": "signature S\n    {line}\n    family T : Type\n",
}
"""Bodies that take a line before their first item."""


@pytest.mark.parametrize("newline", ["\n", "\r\n"], ids=["lf", "crlf"])
@pytest.mark.parametrize("body", list(_OPENED))
@pytest.mark.parametrize(
    ("line", "kept"),
    [
        ("#{ off }#", "#{ off }#"),
        ("#{ off }#  ", "#{ off }#"),
        ("#{ off }# let x = 5.0", "#{ off }# # let x = 5.0"),
        ("#{ off }# # plain", "#{ off }# # # plain"),
        ("#{ off }# #! more", "#{ off }# # #! more"),
        ("#{ open", "# { open"),
    ],
)
def test_a_block_comment_stays_one_where_the_target_reads_it(
    line: str, kept: str, body: str, newline: str
) -> None:
    source = _OPENED[body].format(line=line).replace("\n", newline)
    migrated = hop.migrate(source.encode()).decode()
    assert migrated == _OPENED[body].format(line=kept).replace("\n", newline)
    parse_validated_source(hop.TARGET_REVISION, migrated.encode())


@pytest.mark.parametrize("docs", ["", "#! Adds one.\n"], ids=["plain", "documented"])
@pytest.mark.parametrize("line", ["#{ off }#", "#{ off }# let x = 5.0"])
def test_a_body_with_no_place_for_a_line_keeps_the_words_as_a_comment(
    line: str, docs: str
) -> None:
    """The target refuses the block comment there, so none can be kept."""
    source = (docs + _BODY.format(line=line)).replace("\n", "\r\n")
    with pytest.raises(MigrationError):
        parse_validated_source(
            hop.TARGET_REVISION, source.replace(" let x = 5.0", "").encode()
        )
    migrated = hop.migrate(source.encode()).decode()
    assert migrated == source.replace("#{", "# {")
    assert loads(at_head(migrated)).run("f", 0.5).value == 1.5


Symbols = frozenset[str]


def _starts(rules: dict[str, Grammar], rule: Grammar, open_: Symbols) -> Symbols:
    """The symbols a grammar rule can start with, ``""`` when it can be empty."""
    assert isinstance(rule, dict)
    match rule["type"]:
        case "SYMBOL":
            name = str(rule["name"])
            if name not in rules:
                return frozenset({name})
            if name in open_:
                return frozenset()
            return _starts(rules, rules[name], open_ | {name})
        case "BLANK":
            return frozenset({""})
        case "CHOICE":
            return frozenset().union(
                *(_starts(rules, item, open_) for item in _members(rule))
            )
        case "SEQ":
            found: Symbols = frozenset()
            for item in _members(rule):
                starts = _starts(rules, item, open_)
                found |= starts - {""}
                if "" not in starts:
                    return found
            return found | {""}
        case "REPEAT":
            return _starts(rules, rule["content"], open_) | {""}
        case "STRING" | "PATTERN":
            return frozenset({repr(rule["value"])})
        case _:
            return _starts(rules, rule["content"], open_)


def _members(rule: dict[str, Grammar]) -> list[Grammar]:
    """The members of a grammar sequence or choice."""
    members = rule["members"]
    assert isinstance(members, list)
    return members


def _after_indents(
    rules: dict[str, Grammar], rule: Grammar, after: Symbols, open_: Symbols
) -> list[Symbols]:
    """What can follow each indent a rule writes, through its hidden rules."""
    assert isinstance(rule, dict)
    kind = rule["type"]
    if kind == "SYMBOL":
        name = str(rule["name"])
        if name == "_indent":
            return [after]
        if name not in rules or not name.startswith("_") or name in open_:
            return []
        return _after_indents(rules, rules[name], after, open_ | {name})
    if kind == "CHOICE":
        return [
            found
            for item in _members(rule)
            for found in _after_indents(rules, item, after, open_)
        ]
    if kind == "SEQ":
        members = _members(rule)
        collected: list[Symbols] = []
        for index, item in enumerate(members):
            rest = _starts(
                rules, {"type": "SEQ", "members": members[index + 1 :]}, frozenset()
            )
            follows = (rest - {""}) | (after if "" in rest else frozenset())
            collected.extend(_after_indents(rules, item, follows, open_))
        return collected
    if "content" not in rule:
        return []
    if kind in ("REPEAT", "REPEAT1"):
        after = after | (_starts(rules, rule["content"], frozenset()) - {""})
    return _after_indents(rules, rule["content"], after, open_)


def test_the_bodies_with_no_line_before_are_the_target_grammar_s() -> None:
    """A block comment's line ends in a newline, which the body must take."""
    grammars = Path(__file__).parents[2] / "grammars/qvr/vcs/parsers"
    rules = json.loads(
        (grammars / hop.TARGET_REVISION / "source/src/grammar.json").read_text()
    )["rules"]
    assert NO_LINE_BEFORE == {
        name
        for name, rule in rules.items()
        if not name.startswith("_")
        and any(
            "_newline" not in follows
            for follows in _after_indents(rules, rule, frozenset(), frozenset())
        )
    }


_HANDLER = (
    "handler h for State[Int] : Int -> Int "
    "[coverage=total, implementation=authored]\n"
    "    return x =>\n        return x\n    get resumes 1 =>\n        resume(0)\n"
)
_NARROW_BODIES = (
    "define f(x : Real) : Real !{} =\n    return x\n",
    "loss recon\n    mse(x, y)\n",
    "define f(n : Int) : Int !{} =\n    if n <= 0 then\n        return 0\n"
    "    else\n        return n\n",
    "define f(n : Int) : Int !{} =\n    case n\n        m =>\n            return m\n",
    "define f(n : Int) : Int !{} =\n    handle c with h in\n        return n\n",
    "define f(n : Int) : Int !{} =\n    with instance c : State[Int] in\n"
    "        return n\n",
    _HANDLER,
)
"""A source with each body of `NO_LINE_BEFORE`."""


def _released_corpus() -> Iterator[str]:
    """The sources of the released grammar's own tests."""
    corpus = (
        Path(__file__).parents[2]
        / "grammars/qvr/vcs/parsers"
        / hop.SOURCE_REVISION
        / "source/test/corpus"
    )
    for path in sorted(corpus.glob("*.txt")):
        for case in re.finditer(
            r"^=+\n.*?\n=+\n(.*?)^---+$",
            path.read_text(encoding="utf-8"),
            re.MULTILINE | re.DOTALL,
        ):
            yield case[1].strip("\n") + "\n"


def _opened_with(source: str, line: str) -> Iterator[bytes]:
    """A source with a line put at each place its indentation deepens."""
    lines = source.split("\n")
    written = [
        index
        for index, text in enumerate(lines)
        if text.strip() and not text.lstrip().startswith("#")
    ]
    for above, below in zip(written, written[1:], strict=False):
        indent = lines[below][: len(lines[below]) - len(lines[below].lstrip())]
        if len(indent) > len(lines[above]) - len(lines[above].lstrip()):
            yield "\n".join(
                [*lines[: above + 1], indent + line, *lines[above + 1 :]]
            ).encode()


def _parses(revision: str, source: bytes) -> bool:
    """Whether a release parses a source."""
    try:
        parse_validated_source(revision, source)
    except MigrationError:
        return False
    return True


def test_the_target_reads_each_line_written_at_the_opening_of_a_body() -> None:
    """A body the row takes for one that reads a block comment does read it."""
    reached: set[str] = set()
    for source in (*_NARROW_BODIES, *_released_corpus()):
        if not all(
            _parses(revision, source.encode())
            for revision in (hop.SOURCE_REVISION, hop.TARGET_REVISION)
        ):
            continue
        for line in ("#{ off }#", "#{ off }# let x = 5.0"):
            for opened in _opened_with(source, line):
                if not _parses(hop.SOURCE_REVISION, opened):
                    continue
                view = SchemaView(
                    parse_validated_source(hop.SOURCE_REVISION, opened), opened
                )
                skipped = _skipped_lines(view)
                if not skipped:
                    continue
                kinds = _body(view, skipped[0])
                migrated = apply_edits(opened, _written_as_comments(view))
                assert _parses(hop.TARGET_REVISION, migrated), (kinds, migrated)
                reached |= kinds
    assert reached >= NO_LINE_BEFORE
    assert len(reached - NO_LINE_BEFORE) > 20
