"""Control-flow linearity of one-shot clauses under multi-shot handlers.

The analysis reports a one-shot clause that requests a multi-shot instance
before it resumes, under that instance's multi-shot handler, and stays
quiet when the request comes after the resumption, when the handler of
that instance resumes once, or when the clause requests another instance.
A reported program does fail on the reference machine when every copy
reaches the one-shot resumption.
"""

from __future__ import annotations

import pytest

from quivers.dsl import Compiler, parse
from quivers.qiec import KernelError, QiecModule, run_named
from quivers.qiec.execution import ExecutionFailure
from quivers.qiec.linearity import (
    is_multi_shot,
    is_one_shot,
    module_linearity,
    require_control_flow_linearity,
    unspent_requests,
)

_SOURCE = """
effect Fork
    split : Real -> Real
effect Relay
    pass : Real -> Real
effect Other
    note : Real -> Real

instance branch : Fork
instance relay : Relay
instance other : Other

handler twice for Fork : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    split(v : Real) resumes omega =>
        let first <- resume(v)
        let second <- resume(v + 1.0)
        return first + second

handler once for Fork : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    split(v : Real) resumes 1 =>
        resume(v)

handler noting for Other : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    note(v : Real) resumes 1 =>
        resume(v)

handler early for Relay : Real -> Real [coverage=total, forwards=none, introduces=!{branch}, implementation=authored]
    return x =>
        return x
    pass(v : Real) resumes 1 =>
        let w <- perform branch.split(v)
        resume(w)

handler late for Relay : Real -> Real [coverage=total, forwards=none, introduces=!{branch}, implementation=authored]
    return x =>
        return x
    pass(v : Real) resumes 1 =>
        let r <- resume(v)
        let w <- perform branch.split(r)
        return w

handler elsewhere for Relay : Real -> Real [coverage=total, forwards=none, introduces=!{other}, implementation=authored]
    return x =>
        return x
    pass(v : Real) resumes 1 =>
        let w <- perform other.note(v)
        resume(w)

define relayed_early(x : Real) : Real !{branch} =
    handle relay with early in
        perform relay.pass(x)

define copied_early(x : Real) : Real !{} =
    handle branch with twice in
        relayed_early(x)

define single_early(x : Real) : Real !{} =
    handle branch with once in
        relayed_early(x)

define copied_late(x : Real) : Real !{} =
    handle branch with twice in
        handle relay with late in
            perform relay.pass(x)

define copied_elsewhere(x : Real) : Real !{} =
    handle other with noting in
        handle branch with twice in
            handle relay with elsewhere in
                let y <- perform relay.pass(x)
                let z <- perform branch.split(y)
                return z
"""


@pytest.fixture(scope="module")
def module() -> QiecModule:
    """The checked module."""
    compiler = Compiler(parse(_SOURCE), module_name="linearity", file_path="l.qvr")
    compiler.compile()
    assert compiler.qiec_module is not None
    return compiler.qiec_module


def test_grades_are_classified(module: QiecModule) -> None:
    grades = {
        handler.name: handler.clauses[0].grade
        for handler in module.handlers
        if handler.clauses
    }
    assert is_multi_shot(grades["twice"]) and not is_one_shot(grades["twice"])
    assert is_one_shot(grades["once"]) and not is_multi_shot(grades["once"])


def test_only_requests_before_the_resumption_are_unspent(module: QiecModule) -> None:
    clauses = {
        handler.name: handler.clauses[0].body
        for handler in module.handlers
        if handler.clauses
    }
    branch = next(
        item.entry.instance for item in module.instances if item.name == "branch"
    )
    assert {instance for instance, _ in unspent_requests(clauses["early"])} == {branch}
    assert unspent_requests(clauses["late"]) == frozenset()


def test_a_copied_unspent_token_is_reported_through_a_call(
    module: QiecModule,
) -> None:
    (violation,) = module_linearity(module)
    assert violation.computation == "copied_early"
    assert violation.multi_shot == "twice"
    assert violation.one_shot == "early"
    assert violation.clause == "pass"
    assert violation.operations == ("split",)
    with pytest.raises(KernelError, match="one-shot clause `pass`") as error:
        require_control_flow_linearity(module)
    assert error.value.code == "qiec-linearity"


def test_the_reported_program_fails_on_the_reference_machine(
    module: QiecModule,
) -> None:
    with pytest.raises(ExecutionFailure):
        run_named(module, "copied_early", (1.0,))
    # The quiet controls run.
    assert float(run_named(module, "single_early", (1.0,)).value) == 1.0
    assert float(run_named(module, "copied_late", (1.0,)).value) == pytest.approx(
        1.0 + 2.0
    )
    assert float(run_named(module, "copied_elsewhere", (1.0,)).value) == pytest.approx(
        1.0 + 2.0
    )
