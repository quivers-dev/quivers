"""Work modulo structural laws spends the fuel of the run that asks for it.

A premise ``s(fork(plain, X, Y))`` meets a class modulo associativity and
exchange once per split of its arguments into two nonempty parts, 254 for
eight arguments, so its matches are exponential in the size of the
context whatever the algorithm. That work happens in the quotient, outside
the evaluator's own steps, so the quotient charges it to the enclosing run:
the search needs 3624 steps metered and 281 unmetered, and a fuel of 2000
between them ends it with the same "did not finish" outcome as any other
computation.
"""

from __future__ import annotations

import pytest

from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.qiec.structural_laws import StructuralQuotient, _order_key
from quivers.testing.runner import check_module, run_test

SOURCE = """import std.semiring

theory LP
    sorts Structure
    operations
        fork : Structure, Structure -> Structure
    equations
        exchange : fork(x, y) = fork(y, x)
        associate : fork(fork(x, y), z) = fork(x, fork(y, z))

deduction signature Base
    atoms plain, fork, s, t, a, b, c, d, e, f, g, h

view plain : LP -> Base
    Structure => Item
    fork(x, y) => fork(plain, x, y)

object Domain : FinSet 1

deduction G[W = std.semiring.Boolean] : Domain -> Domain
    extends Base, plain
    rule split : s(fork(plain, X, Y)) |- t(X)

define found(n : Int) : Bool !{} =
    let ctx = G.fork(G.plain, G.a, G.fork(G.plain, G.b, G.fork(G.plain, G.c, G.fork(G.plain, G.d, G.fork(G.plain, G.e, G.fork(G.plain, G.f, G.fork(G.plain, G.g, G.h)))))))
    let facts = G.weighted_cons(G.s(ctx), true, G.weighted_nil)
    let r <- G.Certificate.search(facts, G.t(G.h), 100000, 100000000, G.SearchOrder.Earliest)
    case r
        G.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false

test "small fuel" [fuel=2000] =
    expect found(0)

test "ample fuel" [fuel=100000000] =
    expect found(0)
"""


def _results() -> dict[str, tuple[str, str]]:
    """Each test's status and message, by title."""
    flat = interpret_source(SOURCE, loader=MappingLoader({}))
    expansion = expand_meta(flat.module, module_name="main", file_path="main.qvr")
    checked = check_module(expansion.module, "main.qvr")
    results = {}
    for test in expansion.module.tests:
        result = run_test(checked, test)
        results[test.name] = (result.status, result.message or "")
    return results


def test_fuel_bounds_the_work_of_matching_modulo_laws():
    results = _results()
    status, message = results["small fuel"]
    assert status == "error"
    assert "did not finish within 2000 steps" in message
    assert results["ample fuel"][0] == "passed"


def test_an_unmetered_quotient_is_caught(monkeypatch: pytest.MonkeyPatch):
    """Mutation caught: quotient work that spends nothing finishes under the
    small budget, so the bound above comes from the quotient's charges."""
    monkeypatch.setattr(StructuralQuotient, "_tick", lambda self: None)
    assert _results()["small fuel"][0] == "passed"


def test_memoized_order_keys_agree_with_the_order():
    quotient = StructuralQuotient(operations=(), laws=())
    terms = ("fork", ("fork", "a", ("fork", "b", "c")), ("plain", 1, True))
    for term in terms:
        assert quotient.order_key(term) == _order_key(term)
        assert quotient.order_key(term) == _order_key(term)
