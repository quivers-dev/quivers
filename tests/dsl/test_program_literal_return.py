"""A program returns a literal as it returns a bound name.

``return 0`` gives the program the literal's value, typed against the
declared codomain, and checks to the same core term as binding the literal
first and returning the name.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli.check import check_file
from quivers.dsl import Compiler, load, loads, parse
from quivers.qiec.content_hash import alpha_hash
from quivers.qiec.module import QiecModule
from quivers.testing import run_module

_LITERAL = """\
object Trial : FinSet 1

object Answer : Int

program fixed(choice : Fin 2) : Trial -> Answer
    observe choice <- Categorical(probs=[0.5, 0.5])
    return 0

define after() : Int !{} =
    return 1

test "a computation after the program" =
    expect after() == 1 exactly
"""

_BOUND = _LITERAL.replace("    return 0\n", "    let none = 0\n    return none\n")


def _program(source: str) -> QiecModule:
    """The checked core of a module.

    Parameters
    ----------
    source : str
        The module.

    Returns
    -------
    QiecModule
        Its checked QIEC module.
    """
    compiler = Compiler(parse(source), module_name="returns")
    compiler.compile()
    module = compiler.qiec_module
    assert isinstance(module, QiecModule)
    return module


def test_every_entry_point_accepts_a_literal_return(tmp_path: Path) -> None:
    path = tmp_path / "return_literal.qvr"
    path.write_text(_LITERAL, encoding="utf-8")
    report = run_module(path)
    assert not report.error, report.error
    assert [result.status for result in report.results] == ["passed"], [
        result.message for result in report.results
    ]
    assert check_file(path) == []
    load(path)
    loads(_LITERAL)


@pytest.mark.parametrize("literal", ["0", "1"])
def test_a_literal_return_checks_as_the_bound_literal(literal: str) -> None:
    def fixed(source: str) -> str:
        computation = next(
            item for item in _program(source).computations if item.name == "fixed"
        )
        return alpha_hash(computation)

    assert fixed(_LITERAL.replace("return 0", f"return {literal}")) == fixed(
        _BOUND.replace("let none = 0", f"let none = {literal}")
    )
    assert fixed(_LITERAL) != fixed(_LITERAL.replace("return 0", "return 1"))
