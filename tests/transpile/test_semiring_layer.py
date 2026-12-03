"""Semiring instances and semiring-parametric deductions at the transpile boundary.

An instance denotes no run-time code, so every target renders a module
with instances exactly as without them; it is checked at the boundary, so
a module whose instance breaks a law transpiles to no target; and a
program that parses with a deduction in an instance is refused by every
target, whose runtimes have no search, with the reason named.
"""

from __future__ import annotations

import pytest

from quivers.dsl.ast_nodes import SEMIRING_STATEMENT_TYPES, THEORY_STATEMENT_TYPES
from quivers.dsl.modules import interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.transpile import UnsupportedConstruct, available_targets, transpile

_PROGRAM = """\
object X : Real 1
program model : X -> X
    observe y <- Normal(loc=0.3, scale=0.7)
    return y
export model
"""


@pytest.mark.parametrize("target", available_targets())
def test_every_target_renders_a_module_with_instances_as_without(target: str) -> None:
    with_instances = interpret_source(
        "import std.semiring as SR\n\n"
        "semiring Best : SR.Semiring = algebra MaxPlus on LogWeight\n\n" + _PROGRAM
    ).module
    without = with_instances.with_(
        statements=tuple(
            statement
            for statement in with_instances.statements
            if not isinstance(
                statement, (*SEMIRING_STATEMENT_TYPES, *THEORY_STATEMENT_TYPES)
            )
        )
    )
    assert len(without.statements) < len(with_instances.statements)
    assert transpile(with_instances, target=target) == transpile(without, target=target)


@pytest.mark.parametrize("target", available_targets())
def test_every_target_refuses_a_module_whose_instance_breaks_a_law(target: str) -> None:
    module = interpret_source(
        "import std.semiring as SR\n\n"
        "theory Idempotent\n    include SR.Semiring\n    equations\n"
        "        plus_idem : plus(x, x) = x\n\n"
        "semiring Bad : Idempotent = algebra LogProb on LogWeight\n\n" + _PROGRAM
    ).module
    with pytest.raises(QiecDiagnosticError) as caught:
        transpile(module, target=target)
    assert caught.value.code == "qiec-semiring"
    assert "violates the law 'Idempotent.plus_idem'" in caught.value.message


_PARSING = (
    "import std.semiring as SR\n\nobject Term : FinSet 4\nobject W : Real 1\n\n"
    "deduction GHEAD : Term -> Term [start=S]\n"
    "    atoms S, NP, VP, span, a, b\n"
    "    rule s : span(I, K, NP), span(K, J, VP) |- span(I, J, S)\n"
    "    lexicon\n"
    '        "a" : NP = a\n'
    '        "b" : VP = b\n\n'
    "program score : Term -> W\n"
    "    let chart = parse(G, sentence)\n"
    "    score log_Z = chart.goal_weight()\n"
    "    return log_Z\n\nexport score\n"
)


def _outcome(source: str, target: str) -> tuple[str, str]:
    """What a target makes of a source: its bytes, or its refusal."""
    try:
        rendered = transpile(interpret_source(source).module, target=target)
        return ("rendered", rendered.decode("utf-8"))
    except UnsupportedConstruct as error:
        return ("refused", str(error))


@pytest.mark.parametrize("target", available_targets())
def test_every_target_treats_a_deduction_in_an_instance_as_in_the_log_semiring(
    target: str,
) -> None:
    default = _outcome(_PARSING.replace("HEAD", ""), target)
    assert default[0] == "refused"
    for instance in ("Viterbi", "Counting"):
        assert _outcome(_PARSING.replace("HEAD", f"[S = SR.{instance}]"), target) == (
            default
        )
    # A recognizer's answer is a truth value, which no program scores.
    kind, message = _outcome(_PARSING.replace("HEAD", "[S = SR.Boolean]"), target)
    assert kind == "refused"
    assert "is the answer of a Boolean deduction, which has no real value to score" in (
        message
    )
