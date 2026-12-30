"""The bounded source grade elaborates to the native interval contract."""

import json

import pytest

from quivers.dsl import Compiler, parse
from quivers.dsl.emit import module_to_source
from quivers.dsl.parser import ParseError
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import (
    KernelError,
    ResumptionGrade,
    ResumptionInterval,
    dumps,
    host_value,
    loads,
    run_named,
)
from quivers.transpile import UnsupportedConstruct, transpile


_SOURCE = """\
effect Branch
    ask : Bool -> Bool

instance branch : Branch

handler bounded for Branch : (Bool * Bool) -> (Bool * Bool) [coverage=total]
    ask(extra : Bool) resumes [1, 2] =>
        let first <- resume(false)
        if extra then
            resume(true)
        else
            return first

define answer(extra : Bool, flag : Bool) : Bool * Bool !{} =
    handle branch with bounded in
        let observed <- perform branch.ask(extra)
        return (observed, flag)
"""


def _compiled(source=_SOURCE):
    return Compiler(parse(source), module_name="authored_interval").qiec_module


@pytest.mark.parametrize(("extra", "shots"), [(False, (0,)), (True, (0, 1))])
def test_source_roundtrip_uses_the_same_checked_token(extra, shots):
    text = module_to_source(parse(_SOURCE.replace("[1, 2]", "[01,2]")))
    assert "resumes [1, 2]" in text
    module = _compiled(text)
    (handler,) = module.handlers
    (clause,) = handler.clauses
    assert clause.grade == ResumptionInterval(minimum=1, maximum=2)
    legacy = _compiled(text.replace("resumes [1, 2]", "resumes omega"))
    (legacy_handler,) = legacy.handlers
    (legacy_clause,) = legacy_handler.clauses
    direct_core = legacy.with_(
        handlers=(
            legacy_handler.with_(
                clauses=(
                    legacy_clause.with_(grade=ResumptionInterval(minimum=1, maximum=2)),
                )
            ),
        )
    )
    assert dumps(module) == dumps(direct_core)
    restored = loads(dumps(module))
    assert dumps(restored) == dumps(module)
    execution = run_named(restored, "answer", (extra, True))
    assert host_value(execution.value) == (extra, True)
    assert tuple(
        (event.detail["grade"], event.detail["shot"])
        for event in execution.trace
        if event.event == "resumption.invoked"
    ) == tuple(("[1,2]", shot) for shot in shots)
    assert sum(event.event == "clause.answered" for event in execution.trace) == 1


@pytest.mark.parametrize("grade", tuple(ResumptionGrade))
def test_legacy_grade_text_preserves_the_enum_wire_cell(grade):
    source = f"""\
effect Choice
    ask : Bool

handler policy for Choice : Bool -> Bool [coverage=total, implementation=foreign]
    ask resumes {grade.value}
"""
    text = module_to_source(parse(source))
    assert f"resumes {grade.value}" in text
    (handler,) = _compiled(text).handlers
    (clause,) = handler.clauses
    assert clause.grade is grade
    record = json.loads(dumps(clause))["root"]
    field = next(item["value"] for item in record["fields"] if item["name"] == "grade")
    assert field == {"$enum": "effects.ResumptionGrade", "value": grade.value}


@pytest.mark.parametrize(
    "grade", ("[-1, 2]", "[1.0, 2]", "[1, omega]", "[1]", "[1, 2, 3]")
)
def test_interval_syntax_requires_exactly_two_nonnegative_integer_literals(grade):
    with pytest.raises(ParseError):
        parse(_SOURCE.replace("[1, 2]", grade))


@pytest.mark.parametrize("grade", ("[2, 1]", "[0, 1]", "[1, 1]"))
def test_invalid_endpoints_are_source_located(grade):
    with pytest.raises(QiecDiagnosticError, match="integer bounds") as refused:
        _compiled(_SOURCE.replace("[1, 2]", grade))
    assert refused.value.code == "qiec-resumption"
    assert refused.value.line == 7


def test_surface_cannot_bypass_lexical_bounds_or_runtime_isolation():
    with pytest.raises(QiecDiagnosticError, match=r"lexical use \[1,2\]"):
        _compiled(_SOURCE.replace("[1, 2]", "[2, 2]"))
    extra = _SOURCE.replace(
        "        return (observed, flag)",
        "        let again <- perform branch.ask(observed)\n        return (again, flag)",
    )
    with pytest.raises(KernelError, match="transparent control, found Perform"):
        _compiled(extra)


def test_public_transpile_refuses_the_reached_interval_only():
    source = (
        _SOURCE
        + """
object Start : FinSet 1
object Result : FinSet 1

program bounded_program : Start -> Bool * Bool
    let out <- answer(true, false)
    return out

program ordinary : Start -> Real 1
    let x <- sample Normal(loc=0.0, scale=1.0)
    return x

export bounded_program
"""
    )
    with pytest.raises(UnsupportedConstruct) as refused:
        transpile(parse(source), target="pyro")
    assert "qiec:capability:resumption-interval:bounded_program" in refused.value.kinds
    ordinary = source.replace("export bounded_program", "export ordinary")
    assert b"Normal" in transpile(parse(ordinary), target="pyro")
