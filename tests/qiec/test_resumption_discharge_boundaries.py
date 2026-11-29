"""Preserve reference grade checks at authored clause completion."""

from textwrap import dedent, indent

import pytest

from quivers.dsl import Compiler, parse
from quivers.qiec import ExecutionFailure, discharge_module, run_named


def _checked(clause):
    source = (
        """
effect Source
    open : Real -> Real

effect Stop
    stop : Real -> Real

instance source : Source
instance stop : Stop

handler bail for Stop : Real -> Real [coverage=total, forwards=none, implementation=authored]
    stop(v : Real) resumes 0 =>
        return v

handler linear for Source : Real -> Real [coverage=total, forwards=none, implementation=authored]
    open(v : Real) resumes 1 =>
"""
        + indent(dedent(clause).strip(), "        ")
        + """

define run(x : Real) : Real !{} =
    handle source with linear in
        let value <- perform source.open(x)
        return value + 1.0
"""
    )
    return Compiler(parse(source), module_name="resumption_discharge").qiec_module


def test_discharged_clause_cannot_skip_its_linear_resumption():
    module = _checked("""
        handle stop with bail in
            let unused <- perform stop.stop(v)
            resume(v)
        """)
    discharged = discharge_module(module)
    (obstacle,) = discharged.obstacles
    assert obstacle.computation == "run"
    assert obstacle.kind == "resumption-grade"
    assert "complete a grade-1 clause without invoking" in obstacle.reason
    assert obstacle.origin is not None
    for candidate in (module, discharged.module):
        with pytest.raises(ExecutionFailure, match="must be invoked exactly once"):
            run_named(candidate, "run", (9.0,))


def test_runtime_branch_preserves_both_success_and_grade_refusal():
    module = _checked("""
        handle stop with bail in
            if v > 0.0 then
                resume(v)
            else
                let unused <- perform stop.stop(v)
                resume(v)
        """)
    discharged = discharge_module(module)
    assert [(item.computation, item.kind) for item in discharged.obstacles] == [
        ("run", "resumption-grade")
    ]
    for candidate in (module, discharged.module):
        assert run_named(candidate, "run", (9.0,)).value == 10.0
        with pytest.raises(ExecutionFailure, match="must be invoked exactly once"):
            run_named(candidate, "run", (-9.0,))


@pytest.mark.parametrize(
    ("clause", "expected"),
    [
        ("resume(v)", 10.0),
        (
            """
            let answer <- resume(v)
            handle stop with bail in
                let unused <- perform stop.stop(answer + 2.0)
                return unused + 100.0
            """,
            12.0,
        ),
    ],
)
def test_linear_path_that_already_resumed_still_discharges(clause, expected):
    module = _checked(clause)
    discharged = discharge_module(module)
    assert not discharged.obstacles
    for candidate in (module, discharged.module):
        assert run_named(candidate, "run", (9.0,)).value == expected
