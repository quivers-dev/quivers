"""A test or property is declared at the top level of a file, where it runs.

`qvr test` runs the tests a file declares at its top level. One declared in
the body of a module, a functor or a signature would never run, so it is
refused at its location rather than accepted and skipped.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.dsl import ParseError, load
from quivers.testing import run_module

_TOP_LEVEL = """\
define one() : Int !{} =
    return 1

test "one is two" =
    expect one() == 2
"""

_NESTED = """\
module Inner
    export define one() : Int !{} =
        return 1
    test "one is two" =
        expect one() == 2
"""

_FUNCTOR = """\
signature Entails
    family Formula : Type
    define entails(g : Formula, a : Formula) : Bool !{}

module Laws(E : Entails)
    property "reflexivity" [cases=20, seed=1, size=3] forall (a : E.Formula) =
        expect E.entails(a, a)

family Letter : Type
    constructor P : Letter
    constructor Q : Letter

module Never : Entails
    export family Formula : Type = Letter
    export define entails(g : Formula, a : Formula) : Bool !{} =
        return false

module NeverLaws = Laws(Never)
"""

_SIGNATURE = """\
signature S
    define v() : Int !{}
    test "in a signature" =
        expect 1 == 2
"""


def test_a_top_level_test_runs(tmp_path: Path) -> None:
    path = tmp_path / "main.qvr"
    path.write_text(_TOP_LEVEL)
    report = run_module(path, roots=(tmp_path,))
    assert not report.error
    assert [(result.name, result.status) for result in report.results] == [
        ("one is two", "failed")
    ]


@pytest.mark.parametrize(
    ("source", "declared", "line", "body"),
    [
        (_NESTED, "test", 4, "module 'Inner'"),
        (_FUNCTOR, "property", 6, "module 'Laws'"),
        (_SIGNATURE, "test", 3, "signature 'S'"),
    ],
    ids=["nested-module", "functor", "signature"],
)
def test_a_test_in_a_body_is_refused_where_it_is_declared(
    tmp_path: Path, source: str, declared: str, line: int, body: str
) -> None:
    path = tmp_path / "main.qvr"
    path.write_text(source)
    with pytest.raises(ParseError) as refused:
        load(path)
    message = str(refused.value)
    assert f"{declared} at line {line}, col 4" in message
    assert f"in the body of {body} it would never run" in message
    report = run_module(path, roots=(tmp_path,))
    assert report.results == ()
    assert f"in the body of {body} it would never run" in report.error
