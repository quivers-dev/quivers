"""The declarations a program reaches, by each way one body names another.

A program's scope is the module it is translated from. Each case below has
one dependency of another kind than a plain call: a handler a computation
installs, a computation a handler's clause calls, a member of a declared
bijector, or the side condition of a deduction's rule. The scope keeps it,
and is a checked module without it only if nothing names it.
"""

from __future__ import annotations

import pytest

from quivers.dsl.parser import parse
from quivers.dsl.qiec_lowering import lower_qvr_to_qiec
from quivers.qiec._program_scope import program_scope
from quivers.qiec.module import QiecModule, validate_module
from tests.dsl.test_declared_bijectors import BIJECTORS
from tests.dsl.test_term_rule_guards import SOURCE as GUARDED

HANDLED = """
object Trial : FinSet 1

define half_of(x : Real) : Real !{} =
    return 0.5 * x

handler halved[A : Type] for Score : A -> A * LogWeight [coverage=total, forwards=none, implementation=authored]
    return x =>
        return (x, weight(0.0))
    add(w : LogWeight) resumes 1 =>
        let half <- half_of(weight_value(w))
        let (x, rest) <- resume()
        return (x, weight(half + weight_value(rest)))

define scored(x : Real) : Real !{score} =
    let done <- perform score.add(weight(x))
    return x

define weighed(x : Real) : Real * LogWeight !{} =
    handle score with halved in
        scored(x)

define mass(x : Real) : Real !{} =
    let out <- weighed(x)
    return weight_value(out[1])

program reads(x : Real) : Trial -> Real 1
    let center <- mass(x)
    let z : Trial <- sample Normal(loc=center, scale=1.0)
    return z
"""
"""A program that installs a handler whose clause calls a helper."""

PUSHED = f"""{BIJECTORS}
object One : FinSet 1

program pushed() : One -> Real 1
    let z <- sample Transformed(base=Normal(loc=0.2, scale=0.5), transforms=Grow(rate=0.5))
    return z
"""
"""A program that draws through one of four declared bijectors."""

UNREACHED = """
define unreached(x : Real) : Real !{} =
    return x + 1.0
"""
"""A computation no program names."""


def _checked(source: str) -> QiecModule:
    """The checked module of a source.

    Parameters
    ----------
    source : str
        The source.

    Returns
    -------
    QiecModule
        The module.
    """
    return lower_qvr_to_qiec(parse(source + UNREACHED))


def _names(module: QiecModule) -> set[str]:
    """The names of a module's computations.

    Parameters
    ----------
    module : QiecModule
        The module.

    Returns
    -------
    set[str]
        The names.
    """
    return {item.name for item in module.computations}


@pytest.mark.parametrize(
    ("source", "program", "helpers"),
    [
        pytest.param(
            HANDLED, "reads", {"mass", "weighed", "scored", "half_of"}, id="handler"
        ),
        pytest.param(GUARDED, "packed", {"select"}, id="rule-guard"),
    ],
)
def test_a_scope_follows_the_handlers_a_program_installs(
    source: str, program: str, helpers: set[str]
) -> None:
    """The handler stays with what its clauses, or its rules, call."""
    module = _checked(source)
    scope = program_scope(module, program)
    validate_module(scope)
    assert scope.handlers
    assert helpers <= _names(scope)
    assert "unreached" in _names(module) - _names(scope)


def test_a_scope_keeps_the_bijector_a_program_draws_through() -> None:
    """The one bijector stays with its members, and the others go."""
    module = _checked(PUSHED)
    scope = program_scope(module, "pushed")
    validate_module(scope)
    assert [item.name for item in scope.declared_bijectors] == ["Grow"]
    members = {
        member.computation
        for item in scope.declared_bijectors
        for member in item.members
    }
    assert members <= {item.id for item in scope.computations}
    assert len(scope.computations) == len(members) + 1
