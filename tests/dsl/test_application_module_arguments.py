"""A functor application is a module argument of a call.

A call of a computation with module parameters takes, for each, a module
expression: a module's name, or a functor applied to module arguments.
Inside generic code the application may take the enclosing computation's own
module parameter, as ``module M = F(L)`` would; an application nests, takes
a top-level module, and is matched against the parameter's signature where
it is written. Two calls at one applicative application share its instance.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from quivers.cli.check import check_file
from quivers.dsl import loads
from quivers.dsl.ast_nodes import QiecComputationDecl
from quivers.dsl.modules import ModuleError, interpret_source
from quivers.testing.runner import run_module

MODULES = """\
import std.weights as weights

object Values : Real 1

signature Latency
    family Params : Type
    define law(p : Params) : Sampleable[Real] !{}

signature RecordedLatency
    include Latency
    define record(p : Params, time : Real, upper : Real, code : Int) : Real !{score}

module Exp : Latency
    export family Params : Type = Real
    export define law(p : Params) : Sampleable[Real] !{} =
        return Exponential(rate=p)

object Trial : FinSet 1

module Recorded(L : Latency) : RecordedLatency
    export family Params : Type = L.Params
    export define law(p : Params) : Sampleable[Real] !{} =
        L.law(p)
    program clock(p : L.Params, time : Real, upper : Real, code : Int) : Trial -> Values
        let law <- L.law(p)
        observe time <- law [cens=code, cens_upper=upper]
        return time
    export define record(p : Params, time : Real, upper : Real, code : Int) : Real !{score} =
        clock(p, time, upper, code)

define run(module R : RecordedLatency, p : R.Params, time : Real, upper : Real, code : Int) : Real * LogWeight !{} =
    handle score with weights.weigh in
        R.record(p, time, upper, code)

"""

PASSED = """
module Passed(L : Latency) : Latency
    export family Params : Type = L.Params
    export define law(p : Params) : Sampleable[Real] !{} =
        L.law(p)
"""

CHECK = """
define scored(module L : Latency, p : L.Params, time : Real, upper : Real, code : Int) : Real !{} =
    let out <- run(ARGUMENT, p, time, upper, code)
    return weight_value(out[1])

define check() : Bool !{} =
    let a <- scored(Exp, 2.0, 0.5, 1.0, 2)
    let b <- scored(Exp, 2.0, 0.5, 0.0, 1)
    return abs(a + 1.4586751453870819) < 1e-12 && abs(b + 1.0) < 1e-12

test "an application is a module argument" [numbers=float64] =
    expect check()
"""

ARGUMENTS = {
    "an application to the enclosing parameter": "Recorded(L)",
    "a nested application": "Recorded(Passed(L))",
}

TOP_LEVEL = """
define direct(time : Real, upper : Real, code : Int) : Real !{} =
    let out <- run(Recorded(Exp), 2.0, time, upper, code)
    return weight_value(out[1])

define check() : Bool !{} =
    let a <- direct(0.5, 1.0, 2)
    let b <- direct(0.5, 0.0, 1)
    return abs(a + 1.4586751453870819) < 1e-12 && abs(b + 1.0) < 1e-12

test "an application to a top-level module is a module argument" [numbers=float64] =
    expect check()
"""

REFUSAL = (
    "module main.Passed(main.scored#L) does not match signature "
    "main.RecordedLatency of parameter R: it exports no computation 'record'"
)

SCALED = """\
signature Scale
    define factor() : Real !{}

module Two : Scale
    export define factor() : Real !{} =
        return 2.0

module Doubled(S : Scale) : Scale
    export define factor() : Real !{} =
        let f <- S.factor()
        return 2.0 * f

define times(module S : Scale, x : Real) : Real !{} =
    let f <- S.factor()
    return f * x

define both() : Real !{} =
    let a <- times(Doubled(Two), 1.0)
    let b <- times(Doubled(Two), 2.0)
    return a + b
"""

MISMATCHED = """
define scored(module L : Latency, p : L.Params, time : Real, upper : Real, code : Int) : Real !{} =
    let out <- run(Passed(L), p, time, upper, code)
    return weight_value(out[1])
"""


def _passes(source: str, tmp_path: Path) -> None:
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        value = loads(source).run("check").value
    finally:
        torch.set_default_dtype(previous)
    assert isinstance(value, torch.Tensor)
    assert bool(value.item())
    path = tmp_path / "main.qvr"
    path.write_text(source, encoding="utf-8")
    assert [d for d in check_file(path) if d.severity == "error"] == []
    report = run_module(path, None, roots=(tmp_path,))
    assert report.ok, report.error
    assert [result.status for result in report.results] == ["passed"]


@pytest.mark.parametrize("argument", ARGUMENTS.values(), ids=ARGUMENTS.keys())
def test_generic_code_passes_an_application_of_its_parameter(
    tmp_path: Path, argument: str
) -> None:
    _passes(MODULES + PASSED + CHECK.replace("ARGUMENT", argument), tmp_path)


def test_a_generative_application_is_a_module_at_each_place_it_is_written(
    tmp_path: Path,
) -> None:
    source = MODULES + TOP_LEVEL
    _passes(source, tmp_path)
    line = (
        source.splitlines().index(
            "    let out <- run(Recorded(Exp), 2.0, time, upper, code)"
        )
        + 1
    )
    names = [
        statement.name
        for statement in interpret_source(source).module.statements
        if isinstance(statement, QiecComputationDecl)
    ]
    assert names.count(f"main.Recorded(main.Exp)#main/{line}:19:record") == 1
    assert [name for name in names if name.endswith(":record")] == [
        f"main.Recorded(main.Exp)#main/{line}:19:record"
    ]
    twice = source.replace(
        "    let b <- direct(0.5, 0.0, 1)",
        "    let out <- run(Recorded(Exp), 2.0, 0.5, 0.0, 1)\n"
        "    let b = weight_value(out[1])",
    )
    records = [
        statement.name
        for statement in interpret_source(twice).module.statements
        if isinstance(statement, QiecComputationDecl)
        and statement.name.endswith(":record")
    ]
    assert len(records) == 2


def test_two_calls_at_one_applicative_application_share_its_instance() -> None:
    source = SCALED
    assert loads(source).run("both").value == 12.0
    names = [
        statement.name
        for statement in interpret_source(source).module.statements
        if isinstance(statement, QiecComputationDecl)
    ]
    assert names.count("main.Doubled(main.Two):factor") == 1
    assert names.count("main.times(main.Doubled(main.Two)):times") == 1


def test_an_application_that_misses_a_member_is_refused_at_the_argument(
    tmp_path: Path,
) -> None:
    source = MODULES + PASSED + MISMATCHED
    line = (
        source.splitlines().index("    let out <- run(Passed(L), p, time, upper, code)")
        + 1
    )
    with pytest.raises(ModuleError) as caught:
        loads(source)
    diagnostic = caught.value.diagnostic
    assert caught.value.code == "signature-mismatch"
    assert diagnostic.message == REFUSAL
    assert (diagnostic.location.line, diagnostic.location.column) == (line, 19)
    path = tmp_path / "main.qvr"
    path.write_text(source, encoding="utf-8")
    (error,) = [d for d in check_file(path) if d.severity == "error"]
    assert (error.code, error.message) == ("signature-mismatch", REFUSAL)
    assert (error.line, error.col) == (line, 19)
