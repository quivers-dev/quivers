"""Theories, views, and models at the transpile boundary.

They denote no run-time code, so every target renders a module with them
exactly as it renders the same module with them removed; and they are checked at the
boundary, so a module whose view breaks an equation transpiles to no target.
"""

from __future__ import annotations

import pytest

from quivers.dsl.ast_nodes import THEORY_STATEMENT_TYPES
from quivers.dsl.modules import interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.transpile import available_targets, transpile
from tests.dsl.theories._sources import BOOLEANS, SEMIRING

_PROGRAM = """\
object X : Real 1
program model : X -> X
    observe y <- Normal(loc=0.3, scale=0.7)
    return y
export model
"""


@pytest.mark.parametrize("target", available_targets())
def test_every_target_renders_a_module_with_theories_as_without(target: str) -> None:
    with_theories = interpret_source(
        BOOLEANS
        + "\nview additive : Monoid -> Semiring\n    unit => zero\n    mul => plus\n"
        + "\nmodel Disjunction = reduct Booleans along additive\n\n"
        + _PROGRAM,
        label="<source>",
    ).module
    without = with_theories.with_(
        statements=tuple(
            s
            for s in with_theories.statements
            if not isinstance(s, THEORY_STATEMENT_TYPES)
        )
    )
    assert len(without.statements) < len(with_theories.statements)
    assert transpile(with_theories, target=target) == transpile(without, target=target)


@pytest.mark.parametrize("target", available_targets())
def test_every_target_refuses_a_module_whose_view_is_not_established(
    target: str,
) -> None:
    source = (
        SEMIRING
        + "\nview broken : Monoid -> Semiring\n    unit => one\n"
        + "    mul(x, y) => plus(x, y)\n\n"
        + _PROGRAM
    )
    with pytest.raises(QiecDiagnosticError) as caught:
        transpile(interpret_source(source, label="<source>").module, target=target)
    assert caught.value.code == "qiec-theory"
    assert "view 'broken' does not establish the equation" in caught.value.message
