"""A module-language root's tests are collected once.

Elaboration walks the root module for the run-time program and again for
the checking program, and walks single declarations of it to read their
types; only the run-time program's walk of the root contributes tests, so
``qvr test`` runs each test, and each doc-comment example, exactly once.
"""

from __future__ import annotations

from pathlib import Path

from quivers.testing.runner import load_module, run_module

SOURCE = """\
signature Offset
    define amount() : Int !{}

module Two : Offset
    export define amount() : Int !{} =
        return 2

module Shift(O : Offset)
    export define shifted(n : Int) : Int !{} =
        let k <- O.amount()
        return n + k

module S = Shift(Two)

#! Adds two.
#! example "two more":
#!     expect add_two(1) == 3
define add_two(n : Int) : Int !{} =
    S.shifted(n)

test "the applied functor adds two" =
    expect add_two(3) == 5
"""


def test_each_test_of_a_module_language_root_runs_once(tmp_path: Path) -> None:
    path = tmp_path / "shifted.qvr"
    path.write_text(SOURCE, encoding="utf-8")
    titles = [test.name for test in load_module(path).tests]
    assert sorted(titles) == ["the applied functor adds two", "two more"]
    report = run_module(path)
    assert report.error == ""
    assert len(report.results) == 2
    assert all(result.status == "passed" for result in report.results)
