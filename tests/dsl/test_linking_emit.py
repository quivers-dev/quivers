"""The source emitter reproduces ``hole``, ``link``, and ``share`` statements.

Emitting a parsed module and parsing the result again is a fixed point:
the second emission equals the first, and the statements come back with
the same fields, documentation included.
"""

from __future__ import annotations

import pytest

from quivers.dsl import parse
from quivers.dsl.ast_nodes import HoleDecl, LinkDecl, ShareDecl
from quivers.dsl.emit import module_to_source

LINKED = """import sigs

#! The world model every experiment is generic in.
hole Worlds : sigs.WorldModel
hole world.model : WorldModel
link Worlds = worlds.boolean

define score(n : Int) : Real !{} =
    return 1.0

#! One prior for both instances.
share B.fit.prior with A.fit.prior
share B.fit with A.fit
"""


def _linking(source: str) -> list[HoleDecl | LinkDecl | ShareDecl]:
    return [
        statement
        for statement in parse(source).statements
        if isinstance(statement, HoleDecl | LinkDecl | ShareDecl)
    ]


def test_emitting_linking_statements_is_a_fixed_point() -> None:
    first = module_to_source(parse(LINKED))
    second = module_to_source(parse(first))
    assert first == second
    assert "hole Worlds : sigs.WorldModel" in first
    assert "link Worlds = worlds.boolean" in first
    assert "share B.fit.prior with A.fit.prior" in first


def test_emitted_linking_statements_parse_back_to_the_same_fields() -> None:
    original = _linking(LINKED)
    emitted = _linking(module_to_source(parse(LINKED)))
    assert len(original) == len(emitted) == 5

    def fields(statement: HoleDecl | LinkDecl | ShareDecl) -> object:
        return statement.with_(line=0, col=0)

    assert [fields(item) for item in emitted] == [fields(item) for item in original]
    hole, _, _, share, _ = original
    assert isinstance(hole, HoleDecl) and hole.docs == (
        "The world model every experiment is generic in.",
    )
    assert isinstance(share, ShareDecl) and share.docs == (
        "One prior for both instances.",
    )


@pytest.mark.parametrize(
    "statement",
    [
        "hole Worlds : sigs.WorldModel\n",
        "link Lex = lexicon.core\n",
        "share Two.G with One.G\n",
    ],
)
def test_each_linking_statement_emits_as_written(statement: str) -> None:
    assert module_to_source(parse(statement)).strip() == statement.strip()
