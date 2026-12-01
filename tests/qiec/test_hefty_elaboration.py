"""Hefty elaboration of higher-order operations.

``local`` takes a function that changes the environment and a computation to
run under the changed environment. Declared as a higher-order operation, each
request is replaced by its elaboration at the request, so the computation
argument runs under the handlers in scope there, and the elaboration reads the
environment the request sees. Handled algebraically instead, the clause would
run where the handler is installed and read the outer environment. The
elaborated module requests no elaborated instance and agrees with the
hand-written elaboration on the reference machine. Elaborations compose: one
elaboration may request another elaborated operation.
"""

from __future__ import annotations

import pytest

from quivers.dsl import Compiler, parse
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import Perform, QiecModule, run_named
from quivers.qiec.module import _children

_INTERFACES = """
effect Env
    ask : Unit -> Real

instance env : Env

effect Local
    local : (Real -> Real) * (Unit -> Real !{env}) -> Real

instance scoping : Local

effect Retry
    twice : (Unit -> Real !{env}) -> Real

instance retrying : Retry

handler reading for Env : Real -> Real with (r : Real) [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    ask resumes 1 =>
        resume(r)

define under(value : Real, body : Unit -> Real !{env}) : Real !{} =
    handle env with reading(value) in
        body(unit)

handler local_elaboration for Local : Real -> Real [coverage=total, forwards=none, introduces=!{env}, implementation=authored]
    return x =>
        return x
    local(change : Real -> Real, body : Unit -> Real !{env}) resumes 1 =>
        let current <- perform env.ask()
        let changed <- change(current)
        let result <- under(changed, body)
        resume(result)

handler retry_elaboration for Retry : Real -> Real [coverage=total, forwards=none, introduces=!{env, scoping}, implementation=authored]
    return x =>
        return x
    twice(body : Unit -> Real !{env}) resumes 1 =>
        let first <- body(unit)
        let second <- perform scoping.local(increment, body)
        resume(first + second)

define double(x : Real) : Real !{} =
    return 2.0 * x

define increment(x : Real) : Real !{} =
    return x + 1.0

define read_env(u : Unit) : Real !{env} =
    perform env.ask()
"""

_ELABORATED = """
scoped_operation local_binding [instance=scoping, elaborator=local_elaboration]
scoped_operation retried [instance=retrying, elaborator=retry_elaboration]
"""

_PROGRAMS = """
define program() : Real !{env, scoping} =
    let a <- perform env.ask()
    let b <- perform scoping.local(double, read_env)
    let c <- perform env.ask()
    return a + b + c

define inside() : Real !{scoping} =
    handle env with reading(100.0) in
        let x <- perform scoping.local(double, read_env)
        let y <- perform env.ask()
        return x + 0.0 * y

define repeated() : Real !{env, retrying} =
    perform retrying.twice(read_env)

define run(start : Real) : Real !{} =
    handle env with reading(start) in
        program()

define run_inside(start : Real) : Real !{} =
    handle env with reading(start) in
        inside()

define run_repeated(start : Real) : Real !{} =
    handle env with reading(start) in
        repeated()
"""

_BY_HAND = """
define program_by_hand() : Real !{env} =
    let a <- perform env.ask()
    let current <- perform env.ask()
    let changed <- double(current)
    let b <- under(changed, read_env)
    let c <- perform env.ask()
    return a + b + c

define run_by_hand(start : Real) : Real !{} =
    handle env with reading(start) in
        program_by_hand()
"""


def _module(source: str) -> QiecModule:
    compiler = Compiler(parse(source), module_name="hefty", file_path="h.qvr")
    compiler.compile()
    assert compiler.qiec_module is not None
    return compiler.qiec_module


def _nodes(root: object) -> list[object]:
    found: list[object] = []
    pending = [root]
    while pending:
        item = pending.pop()
        found.append(item)
        pending.extend(_children(item))
    return found


@pytest.fixture(scope="module")
def elaborated() -> QiecModule:
    return _module(_INTERFACES + _ELABORATED + _PROGRAMS + _BY_HAND)


def test_requests_are_replaced_by_their_elaboration(elaborated: QiecModule) -> None:
    elaborated_instances = {
        item.entry.instance
        for item in elaborated.instances
        if item.name in ("scoping", "retrying")
    }
    for computation in elaborated.computations:
        assert not [
            node
            for node in _nodes(computation.body)
            if isinstance(node, Perform)
            and node.request.instance in elaborated_instances
        ], computation.name
        assert not any(
            computation.type.effects.contains(instance)
            for instance in elaborated_instances
        )


@pytest.mark.parametrize("start", (0.0, 3.0, -2.5))
def test_the_elaboration_agrees_with_the_hand_written_one(
    elaborated: QiecModule, start: float
) -> None:
    value = float(run_named(elaborated, "run", (start,)).value)
    by_hand = float(run_named(elaborated, "run_by_hand", (start,)).value)
    assert value == by_hand == pytest.approx(start + 2.0 * start + start)


def test_the_computation_argument_runs_under_the_handlers_at_the_request(
    elaborated: QiecModule,
) -> None:
    # Elaborated at the request, `local` reads the inner environment (100).
    assert float(run_named(elaborated, "run_inside", (3.0,)).value) == 200.0


def test_handled_algebraically_the_clause_would_read_the_outer_scope() -> None:
    """The control: the same clause as an ordinary handler runs where it is
    installed, outside the inner environment."""
    algebraic = _module(
        _INTERFACES
        + """
define inside() : Real !{scoping} =
    handle env with reading(100.0) in
        let x <- perform scoping.local(double, read_env)
        let y <- perform env.ask()
        return x + 0.0 * y

define run_inside(start : Real) : Real !{} =
    handle env with reading(start) in
        handle scoping with local_elaboration in
            inside()
"""
    )
    assert float(run_named(algebraic, "run_inside", (3.0,)).value) == 6.0


def test_one_elaboration_can_request_another(elaborated: QiecModule) -> None:
    # twice(read_env) = read_env() + local(increment, read_env)() = s + (s + 1)
    assert float(run_named(elaborated, "run_repeated", (4.0,)).value) == 9.0


@pytest.mark.parametrize(
    ("clause", "reason"),
    [
        (
            """    local(change : Real -> Real, body : Unit -> Real !{env}) resumes 1 =>
        let result <- resume(1.0)
        return result""",
            "one tail resumption",
        ),
        (
            """    local(change : Real -> Real, body : Unit -> Real !{env}) resumes omega =>
        let first <- resume(1.0)
        resume(2.0)""",
            "one tail resumption",
        ),
    ],
)
def test_an_elaborator_that_is_not_a_function_of_its_arguments_is_refused(
    clause: str, reason: str
) -> None:
    source = _INTERFACES + _ELABORATED + _PROGRAMS
    start = source.index("    local(change : Real -> Real, body")
    end = source.index("        resume(result)", start) + len("        resume(result)")
    with pytest.raises(QiecDiagnosticError) as error:
        _module(source[:start] + clause + source[end:])
    assert error.value.code == "qiec-elaboration"
    assert reason in str(error.value)


def test_an_elaborated_instance_is_not_handled() -> None:
    with pytest.raises(QiecDiagnosticError) as error:
        _module(
            _INTERFACES
            + _ELABORATED
            + """
define handled() : Real !{env} =
    handle scoping with local_elaboration in
        perform scoping.local(double, read_env)
"""
        )
    assert error.value.code == "qiec-elaboration"
    assert "not handled" in str(error.value)
