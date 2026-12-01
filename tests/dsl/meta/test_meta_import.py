"""`meta import`: a module available to the meta phase and not at run time."""

from __future__ import annotations

import pytest

from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError

from tests.dsl.meta._support import as_int

HELPERS = {
    "tools.arith": """export define double(x : Int) : Int !{} =
    let y <- tools.base.twice(x)
    return y
""",
    "tools.base": """export define twice(x : Int) : Int !{} =
    return x + x
""",
}

HELPERS["tools.arith"] = "import tools.base\n\n" + HELPERS["tools.arith"]

META_USE = """meta import tools.arith

meta define quad(x : Int) : Int !{} =
    let y <- tools.arith.double(x)
    let z <- tools.arith.double(y)
    return z

static assert quad(3) == 12

define uses(x : Int) : Int !{} =
    return x + 1
"""


def test_meta_imported_code_runs_in_the_meta_phase_only() -> None:
    program = loads(META_USE, modules=HELPERS)
    assert program.qiec is not None
    names = {item.name for item in program.qiec.computations}
    assert "uses" in names
    assert not any(
        "double" in name or "twice" in name or name == "quad" for name in names
    )


def test_a_false_assertion_over_meta_imported_code_fails() -> None:
    with pytest.raises(
        QiecDiagnosticError, match="quad\\(3\\) == 13 evaluated to false"
    ):
        loads(META_USE.replace("== 12", "== 13"), modules=HELPERS)


def test_run_time_code_cannot_use_a_meta_imported_name() -> None:
    source = """meta import tools.arith

define uses(x : Int) : Int !{} =
    let y <- tools.arith.double(x)
    return y
"""
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(source, modules=HELPERS)
    error = raised.value
    assert error.code == "qiec-phase"
    assert error.line == 4
    assert "'double' of module tools.arith is reached only through a meta import" in (
        error.message
    )


def test_an_ordinary_import_keeps_a_module_at_run_time() -> None:
    source = """import tools.arith

define uses(x : Int) : Int !{} =
    let y <- tools.arith.double(x)
    return y
"""
    program = loads(source, modules=HELPERS)
    assert as_int(program.run("uses", 5).value) == 10
