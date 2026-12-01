"""The release hop's notation feature: old names survive, new forms are new.

The hop is an identity hop, and its proof rests on ``[|`` occurring in no
released source: the corpus and the fenced doc blocks are scanned for it
here, so a file that adds one without the quotation meaning is caught.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

from quivers.cli.migrations._common import MigrationError
from tests.cli._migration_support import (
    assert_identity,
    migrate_feature,
    migrate_release,
    parse_at,
)

ROOT = Path(__file__).resolve().parents[2]

NEW_FORMS = """syntax Lambda
    sorts
        Term : object
    constructors
        Lam : (x : Term).Term -> Term
        App : Term, Term -> Term

export notation LambdaNotation for Lambda
    lam : "λ" x ". " M => Lam(x. M)
    app : M " " N [assoc=left] => App(M, N)
    app > lam

open notation LambdaNotation

define k(t : Lambda.Term) : Lambda.Term !{} =
    case t
        [| λx. $b |] =>
            return [| λy. $b y |]
        _ =>
            return [| λx. x $(t) |]
""".encode()


def test_names_spelled_notation_pass_through() -> None:
    source = b"""define notation(open : Int) : Int !{} =
    let notation = open + 1
    let quoted <- notation(notation)
    return quoted

export notation
"""
    assert_identity(source)
    assert migrate_feature("notation", source) == source
    assert migrate_release(source) == source


def test_the_new_forms_parse_only_at_head() -> None:
    parse_at("HEAD", NEW_FORMS)
    with pytest.raises(MigrationError):
        migrate_release(NEW_FORMS)


def test_a_quotation_bracket_is_new_at_head() -> None:
    source = b"define f(x : Int) : Int !{} =\n    let y = [| x |]\n    return x\n"
    with pytest.raises(MigrationError):
        migrate_release(source)
    parse_at("HEAD", source)


_FENCE = re.compile(r"^```(?:qvr|R)\n(.*?)^```", re.MULTILINE | re.DOTALL)

RELEASED = "v0.72.0"
"""The released revision the hop migrates from."""


def _released_sources() -> list[tuple[str, str]]:
    names = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", RELEASED],
        cwd=ROOT,
        capture_output=True,
        check=True,
        text=True,
    ).stdout.splitlines()
    wanted = [
        name
        for name in names
        if not name.startswith("grammars/") and name.endswith((".qvr", ".md"))
    ]
    batch = subprocess.run(
        ["git", "cat-file", "--batch"],
        cwd=ROOT,
        input="".join(f"{RELEASED}:{name}\n" for name in wanted).encode(),
        capture_output=True,
        check=True,
    ).stdout
    found: list[tuple[str, str]] = []
    cursor = 0
    for name in wanted:
        header_end = batch.index(b"\n", cursor)
        size = int(batch[cursor:header_end].split()[2])
        body = batch[header_end + 1 : header_end + 1 + size]
        cursor = header_end + 1 + size + 1
        text = body.decode("utf-8", errors="replace")
        if name.endswith(".qvr"):
            found.append((name, text))
        else:
            found.extend((name, block) for block in _FENCE.findall(text))
    return found


def test_no_released_source_contains_a_quotation_bracket() -> None:
    sources = _released_sources()
    assert len(sources) > 500
    assert sorted({name for name, text in sources if "[|" in text}) == []
