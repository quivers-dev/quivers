"""Control-flow linearity of one-shot clauses under multi-shot handlers.

The kernel refuses a module in which two shots of a multi-shot clause can
each reach the resumption of one one-shot clause. It follows the one-shot
clause from its request once per value the multi-shot clause resumes with:
a shot that takes a branch decided by a known value away from the
resumption, or that is abandoned by a clause of grade ``0``, does not
count. A request made after the resumption spends nothing.
"""

from __future__ import annotations

import pytest

from quivers.dsl import Compiler, parse
from quivers.qiec import KernelError, QiecModule, run_named
from quivers.qiec.linearity import is_multi_shot, is_one_shot, unspent_requests
from quivers.qiec.module import module_linearity

_HEADER = """
effect Fork
    split : Real -> Real
effect Relay
    pass : Real -> Real
effect Escape
    stop : Real -> Real

instance branch : Fork
instance relay : Relay
instance escape : Escape

handler cut for Escape : Real -> Real [coverage=total, forwards=none, implementation=authored]
    stop(v : Real) resumes 0 =>
        return 10.0

handler once for Fork : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    split(v : Real) resumes 1 =>
        resume(v)
"""

_TWICE = """
handler twice for Fork : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    split(v : Real) resumes omega =>
        let first <- resume(SHOT_ONE)
        let second <- resume(SHOT_TWO)
        return first + second
"""

_EARLY = """
handler early for Relay : Real -> Real [coverage=total, forwards=none, introduces=!{branch, escape}, implementation=authored]
    return x =>
        return x
    pass(v : Real) resumes GRADE =>
        let w <- perform branch.split(v)
        if w < 0.0 then
            let gone <- perform escape.stop(w)
            resume(gone)
        else
            resume(w)

define run(x : Real) : Real !{} =
    handle escape with cut in
        handle branch with twice in
            handle relay with early in
                perform relay.pass(x)
"""


def _source(one: str, two: str, grade: str = "1") -> str:
    return (
        _HEADER
        + _TWICE.replace("SHOT_ONE", one).replace("SHOT_TWO", two)
        + _EARLY.replace("GRADE", grade)
    )


def _module(source: str) -> QiecModule:
    compiler = Compiler(parse(source), module_name="linearity", file_path="l.qvr")
    compiler.compile()
    assert compiler.qiec_module is not None
    return compiler.qiec_module


@pytest.mark.parametrize("grade", ("1", "aff"))
@pytest.mark.parametrize(
    ("one", "two"), [("v", "v + 1.0"), ("1.0", "2.0"), ("v", "2.0")]
)
def test_two_shots_that_both_resume_are_refused(grade: str, one: str, two: str) -> None:
    with pytest.raises(KernelError) as error:
        _module(_source(one, two, grade))
    assert error.value.code == "qiec-linearity"
    message = str(error.value)
    assert "'twice'" in message and "'early'" in message and "`pass`" in message


@pytest.mark.parametrize("grade", ("1", "aff"))
@pytest.mark.parametrize(("one", "two"), [("0.0 - 1.0", "v + 1.0"), ("v", "0.0 - 2.0")])
def test_a_shot_that_aborts_before_resuming_spends_nothing(
    grade: str, one: str, two: str
) -> None:
    module = _module(_source(one, two, grade))
    assert module_linearity(module) == ()
    # The negative shot reaches `cut`, whose clause abandons everything up
    # to its installation and answers 10; the token is resumed at most once.
    assert float(run_named(module, "run", (3.0,)).value) == pytest.approx(10.0)


def test_a_request_after_the_resumption_spends_nothing() -> None:
    late = _source("v", "v + 1.0").replace(
        """        let w <- perform branch.split(v)
        if w < 0.0 then
            let gone <- perform escape.stop(w)
            resume(gone)
        else
            resume(w)""",
        """        let r <- resume(v)
        let w <- perform branch.split(r)
        return w""",
    )
    module = _module(late)
    assert module_linearity(module) == ()
    assert float(run_named(module, "run", (3.0,)).value) == pytest.approx(7.0)


def test_a_one_shot_handler_never_copies() -> None:
    module = _module(_source("v", "v").replace("with twice in", "with once in"))
    assert module_linearity(module) == ()


def test_an_undecided_branch_counts_as_resuming() -> None:
    """A shot value the analysis cannot evaluate may take the resuming
    branch, so two such shots are refused although the condition might
    send one of them to `cut` at run time."""
    with pytest.raises(KernelError) as error:
        _module(_source("v - 5.0", "v + 5.0"))
    assert error.value.code == "qiec-linearity"


def test_grades_and_unspent_requests_are_classified() -> None:
    module = _module(_source("0.0 - 1.0", "v + 1.0"))
    clauses = {item.name: item.clauses[0] for item in module.handlers}
    assert is_multi_shot(clauses["twice"].grade)
    assert is_one_shot(clauses["early"].grade)
    assert not is_multi_shot(clauses["early"].grade)
    branch = next(
        item.entry.instance for item in module.instances if item.name == "branch"
    )
    body = clauses["early"].body
    assert body is not None
    assert branch in {instance for instance, _ in unspent_requests(body)}
