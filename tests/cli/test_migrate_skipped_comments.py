"""Comments and clause words the target reads as more than v0.97.0 did."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations._common import SchemaView
from quivers.cli.migrations._grammar import parse as parse_at
from quivers.cli.migrations.v0_97_0_to_v0_98_0.skipped_comments import DOCUMENTED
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
