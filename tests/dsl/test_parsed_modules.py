"""The compiler and the transpiler interpret a parsed module."""

from __future__ import annotations

import gc
import pickle
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from quivers.dsl import Compiler, loads, module_to_source, parse
from quivers.dsl._source_text import source_of
from quivers.dsl.ast_nodes import INTERPRETED_STATEMENT_TYPES, Module, QiecFamilySpec
from quivers.dsl.compiler import CompileError
from quivers.dsl.modules import ModuleError, interpret_parsed, interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.qiec_tooling import analyze_module
from quivers.program import Program
from quivers.transpile import transpile

_ROOT = Path(__file__).resolve().parents[2]
_CORPUS = sorted(
    path
    for directory in ("docs", "tests", "demos", "src/quivers/stdlib")
    for path in (_ROOT / directory).rglob("*.qvr")
    if ".qvr" not in path.relative_to(_ROOT).parts
)
_STANDARD = "std.semiring"

NAMED = """object Row : FinSet 4


# A comment and the blank lines about it are absent from the printed text.


family Measurement : Type = Real

program m : Row -> Measurement
    let y <- sample Normal(loc=0.0, scale=1.0)
    return y
export m
"""

FUNCTOR = """signature Scaled
    define scale(n : Int) : Int !{}

module Double : Scaled
    export define scale(n : Int) : Int !{} =
        return 2 * n

module Twice(S : Scaled)
    export define twice(n : Int) : Int !{} =
        let once <- S.scale(n)
        S.scale(once)

module Four = Twice(Double)

export define answer() : Int !{} =
    Four.twice(3)
"""

MISMATCH = """# The refusal below is at line 7 of this text.


signature Scaled
    define scale(n : Int) : Int !{}

module Double : Scaled
    export define scale(n : Bool) : Int !{} =
        return 2
"""


def _uninterpreted(module: Module) -> list[str]:
    """The kinds of the statements interpretation would resolve away."""
    return [
        type(statement).__name__
        for statement in module.statements
        if isinstance(statement, INTERPRETED_STATEMENT_TYPES)
    ]


@pytest.mark.parametrize("source", [NAMED, FUNCTOR], ids=["type name", "functor"])
def test_a_parsed_module_interprets_as_its_text_does(source: str) -> None:
    module = parse(source)
    assert _uninterpreted(module)
    assert interpret_parsed(module) == interpret_source(source).module
    assert _uninterpreted(interpret_parsed(module)) == []


def test_a_module_without_module_language_is_its_own_interpretation() -> None:
    module = parse(
        NAMED.replace("family Measurement : Type = Real\n", "").replace(
            "-> Measurement", "-> Real 1"
        )
    )
    assert interpret_parsed(module) is module


def test_tools_read_the_interpreted_program() -> None:
    analysis = analyze_module(parse(NAMED), module_name="m")
    assert _uninterpreted(analysis.non_qiec_module) == []
    assert analysis.qiec_diagnostics == ()


def test_the_compiler_runs_a_functor_of_a_parsed_module() -> None:
    from_module = Compiler(parse(FUNCTOR), module_name="four").qiec_module
    from_text = Compiler(
        interpret_source(FUNCTOR).module, module_name="four"
    ).qiec_module
    assert from_module is not None
    assert from_module == from_text


def test_a_hole_no_link_fills_is_refused_by_name() -> None:
    source = """import Scaling

signature Scaled
    define scale(n : Int) : Int !{}

hole Scaling : Scaled

export define four() : Int !{} =
    Scaling.scale(2)
"""
    with pytest.raises(CompileError, match="holes no link fills: Scaling"):
        Compiler(parse(source))


def test_a_module_of_the_standard_library_is_found() -> None:
    source = f"import {_STANDARD}\n"
    assert interpret_parsed(parse(source)) == interpret_source(source).module


def _verdict(check: Callable[[], Program]) -> str:
    """``accepted``, or the code a source is refused with."""
    try:
        check()
    except (CompileError, ModuleError, QiecDiagnosticError) as refusal:
        return refusal.code
    return "accepted"


@pytest.mark.parametrize("path", _CORPUS, ids=lambda path: str(path.relative_to(_ROOT)))
def test_parsed_and_loaded_text_get_one_verdict(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    assert _verdict(lambda: Compiler(parse(text)).compile()) == _verdict(
        lambda: loads(text)
    )


def test_two_equal_modules_keep_their_own_texts() -> None:
    first, second = parse(NAMED, "first.qvr"), parse(NAMED, "second.qvr")
    assert first == second
    kept = source_of(second)
    assert kept is not None
    assert kept.label == "second.qvr"
    del first
    gc.collect()
    assert source_of(second) == kept


def test_an_edited_module_is_read_from_its_own_statements() -> None:
    module = parse(NAMED)
    edited = module.with_(
        statements=tuple(
            statement
            if not isinstance(statement, QiecFamilySpec)
            else parse("family Measurement : Type = Int\n").statements[0]
            for statement in module.statements
        )
    )
    assert source_of(edited) is None
    with pytest.raises(
        QiecDiagnosticError, match="returns 'y' of type Real"
    ) as refusal:
        Compiler(edited, module_name="m")
    assert refusal.value.message.endswith(module_to_source(edited))
    assert Compiler(module, module_name="m").qiec_module is not None


def test_a_reloaded_module_is_read_from_its_printed_text() -> None:
    module = parse(NAMED)
    reloaded = pickle.loads(pickle.dumps(module))
    assert source_of(reloaded) is None
    assert (
        interpret_parsed(reloaded) == interpret_source(module_to_source(module)).module
    )


def test_a_refusal_is_located_in_the_text_the_module_was_parsed_from() -> None:
    with pytest.raises(CompileError) as refusal:
        Compiler(parse(MISMATCH, "scaled.qvr"))
    assert refusal.value.line == 7
    assert "in the text printed" not in refusal.value.message


def test_a_refusal_of_an_edited_module_quotes_the_text_it_is_located_in() -> None:
    edited = pickle.loads(pickle.dumps(parse(MISMATCH)))
    with pytest.raises(CompileError) as refusal:
        Compiler(edited)
    printed = module_to_source(edited)
    assert refusal.value.message.endswith(printed)
    assert printed.splitlines()[refusal.value.line - 1].startswith("module Double")


@pytest.mark.parametrize("entry", ["compile", "transpile"])
def test_an_import_is_refused_by_name(entry: str) -> None:
    module = parse("# A comment.\nimport lib.shapes as Shapes\n")
    with pytest.raises(
        CompileError, match=r"no module lib\.shapes.*interpret its module graph"
    ) as refusal:
        if entry == "compile":
            Compiler(module)
        else:
            transpile(module, target="stan")
    assert refusal.value.line == 2


@pytest.mark.parametrize(
    "order",
    [
        ("quivers.dsl.compiler.core", "quivers.dsl.modules.parsed"),
        ("quivers.dsl.modules.parsed", "quivers.dsl.compiler.core"),
        ("quivers.transpile._entry", "quivers.dsl.modules.interpret"),
        ("quivers.dsl.modules.interpret", "quivers.transpile._entry"),
    ],
)
def test_the_interpreter_and_its_callers_import_in_either_order(
    order: tuple[str, str],
) -> None:
    code = "\n".join(f"import {name}" for name in order)
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr
