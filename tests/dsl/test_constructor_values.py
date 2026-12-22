"""A value names a constructor before a computation of the same name.

A deduction's atom ``goal`` is the constructor ``G.goal``, beside the
hidden goal test the deduction generates. A call reads the constructor and
a value reads it too, so ``G.goal`` is the same item in ``G.need(G.goal)``
and in ``let x = G.goal``. Where no constructor has the
name, the value is the computation, as a function; a helper the deduction
generates for itself, such as its goal test, has a hidden name and is no
value a program can name.
"""

from __future__ import annotations

from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.testing.runner import check_module, run_test

ATOM = """import std.semiring

object Domain : FinSet 1

deduction G[W = std.semiring.Boolean] : Domain -> Domain [start=done]
    atoms need, done, goal
    rule r : need(goal) |- done

define held() : G.Item !{} =
    let x = G.goal
    return G.need(x)

test "a value names the atom" =
    expect held() == G.need(G.goal)
"""

COMPUTATION = """import std.semiring

object Domain : FinSet 1

deduction G[W = std.semiring.Boolean] : Domain -> Domain [start=done]
    atoms need, done, a
    rule r : need(a) |- done

define applied(f : G.Item -> String, x : G.Item) : String !{} =
    f(x)

test "a value names the computation where no constructor does" =
    expect applied(G.show, G.done) == G.show(G.done)
"""

HIDDEN = COMPUTATION.replace(
    "expect applied(G.show, G.done) == G.show(G.done)",
    "expect applied(G.goal, G.done) == G.show(G.done)",
)


def _outcomes(source: str) -> dict[str, str]:
    """Each test's outcome in a source, by title."""
    flat = interpret_source(source, loader=MappingLoader({}))
    expansion = expand_meta(flat.module, module_name="main", file_path="main.qvr")
    checked = check_module(expansion.module, "main.qvr")
    return {
        test.name: run_test(checked, test).status for test in expansion.module.tests
    }


def test_a_value_names_the_constructor_before_the_computation() -> None:
    assert _outcomes(ATOM) == {"a value names the atom": "passed"}


def test_a_value_names_the_computation_when_no_constructor_does() -> None:
    assert _outcomes(COMPUTATION) == {
        "a value names the computation where no constructor does": "passed"
    }


def test_a_helper_is_no_value_a_program_names() -> None:
    flat = interpret_source(HIDDEN, loader=MappingLoader({}))
    expansion = expand_meta(flat.module, module_name="main", file_path="main.qvr")
    checked = check_module(expansion.module, "main.qvr")
    (result,) = [run_test(checked, test) for test in expansion.module.tests]
    assert result.status == "error"
    assert "names a computation or a constructor of the module" in result.message
    assert "$" not in result.message
