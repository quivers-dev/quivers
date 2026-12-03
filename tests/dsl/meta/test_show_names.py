"""A derived rendering prints constructors under their declared names.

The constructors of a family declared in an imported module have
module-qualified names in the flat program, but a derived ``show`` prints
the name the declaring module gives each one. So a value prints the same
when its own module runs it, when a module that imports it runs it, and
when a module file's examples run through the test runner.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.dsl import loads
from quivers.testing import run_module

SHAPES = """#! A pair, or nothing.
export family Pair : Type deriving (Show)
    constructor Both : Int * Bool -> Pair
    constructor Neither : Pair

export define sample() : Pair !{} =
    return Both(1, true)

export define empty() : Pair !{} =
    return Neither

#! example "a pair prints under its declared names":
#!     expect shown() == "Both(1, true)"
export define shown() : String !{} =
    let p <- sample()
    Pair.show(p)
"""

USER = """import geo.shapes as S

#! example "an imported pair prints under its declared names":
#!     expect here() == "Both(1, true)"
#!     expect nothing() == "Neither"
define here() : String !{} =
    let p <- S.sample()
    S.Pair.show(p)

define nothing() : String !{} =
    let p <- S.empty()
    S.Pair.show(p)
"""

MODULES = {"geo.shapes": SHAPES}


def test_a_value_prints_its_declared_names_in_its_own_module() -> None:
    program = loads(SHAPES)
    assert program.run("shown").value == "Both(1, true)"


def test_a_value_prints_its_declared_names_in_an_importing_module() -> None:
    program = loads(USER, modules=MODULES)
    assert program.run("here").value == "Both(1, true)"
    assert program.run("nothing").value == "Neither"


@pytest.mark.parametrize("module", ["geo/shapes.qvr", "user.qvr"])
def test_a_value_prints_its_declared_names_through_the_flat_program(
    tmp_path: Path, module: str
) -> None:
    (tmp_path / "geo").mkdir()
    (tmp_path / "geo" / "shapes.qvr").write_text(SHAPES)
    (tmp_path / "user.qvr").write_text(USER)
    report = run_module(tmp_path / module)
    assert not report.error, report.error
    assert report.results
    assert all(result.status == "passed" for result in report.results), [
        result.message for result in report.results
    ]
