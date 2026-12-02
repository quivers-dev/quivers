"""A doc comment before ``meta`` or ``export meta`` is read and emitted once."""

from __future__ import annotations

import pytest

from quivers.dsl import parse
from quivers.dsl.ast_nodes import MetaDecl, QiecComputationDecl, QiecFamilyDecl
from quivers.dsl.emit import module_to_source

_ROOT = """\
# A package root: its module doc is a plain comment, and its first
# declarations are documented with `#!`.

import pkg.atoms as A

#! The clauses of the root.
#! A second line.
export meta define clauses : Seq[MorphClause] !{} =
    let found <- A.atoms("Root", SeqNil)
    return found
"""

_SUBMODULE = """\
#! The atoms helper, documented on the first line of the file.
meta define atoms(name : String, rest : Seq[String]) : Seq[MorphClause] !{} =
    return SeqNil

#! An exported meta family.
export meta family Marker : Type
    constructor Mark : Marker
"""


def _meta_docs(source: str) -> list[tuple[str, ...]]:
    docs: list[tuple[str, ...]] = []
    for statement in parse(source).statements:
        if not isinstance(statement, MetaDecl):
            continue
        declaration = statement.declaration
        assert isinstance(declaration, QiecComputationDecl | QiecFamilyDecl)
        docs.append(declaration.docs)
    return docs


@pytest.mark.parametrize(
    ("source", "docs"),
    [
        (_ROOT, [("The clauses of the root.", "A second line.")]),
        (
            _SUBMODULE,
            [
                ("The atoms helper, documented on the first line of the file.",),
                ("An exported meta family.",),
            ],
        ),
    ],
    ids=["package-root", "submodule"],
)
def test_a_meta_declarations_docs_are_read_once(
    source: str, docs: list[tuple[str, ...]]
) -> None:
    assert _meta_docs(source) == docs


@pytest.mark.parametrize(
    "source", [_ROOT, _SUBMODULE], ids=["package-root", "submodule"]
)
def test_emitting_a_documented_meta_declaration_is_a_fixed_point(source: str) -> None:
    emitted = module_to_source(parse(source))
    assert module_to_source(parse(emitted)) == emitted
    for docs in _meta_docs(source):
        for line in docs:
            assert emitted.count(f"#! {line}\n") == 1, (line, emitted)
