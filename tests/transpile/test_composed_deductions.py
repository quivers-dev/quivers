"""Every target sees a composed deduction as the deduction it stands for.

A deduction composed from signatures and lexicon modules, and one whose
rules are schema instances, transpile on each target exactly as their
monolithic, hand-written forms do: each target renders both to the same
bytes or refuses both with the same message, derived from the capability
it lacks (the program's chart runs the deduction's generated search entry,
which no target has a runtime for).
"""

from __future__ import annotations

import pytest

from quivers.dsl.parser import parse
from quivers.transpile import UnsupportedConstruct, available_targets, transpile

from tests.dsl.deductions._ccg import MONOLITHIC, PARTS
from tests.dsl.deductions._schemata import HAND, SCHEMATA

PROGRAM = """
object LogWeight : Real 1

program score_sentence : {domain} -> LogWeight
    let chart = parse(CCG, sentence)
    score log_Z = chart.goal_weight()
    return log_Z

export score_sentence
"""


def _outcome(source: str, target: str) -> tuple[str, str]:
    """What a target makes of a source: its bytes, or its refusal."""
    try:
        return ("rendered", transpile(parse(source), target=target).decode("utf-8"))
    except UnsupportedConstruct as error:
        return ("refused", str(error))


@pytest.mark.parametrize("target", available_targets())
def test_a_composed_deduction_transpiles_as_the_monolithic_one(target: str) -> None:
    program = PROGRAM.format(domain="Term")
    composed = _outcome(PARTS + program, target)
    assert composed == _outcome(MONOLITHIC + program, target)
    kind, message = composed
    assert kind == "refused"
    assert "QIEC computation `CCG.run` is a deduction's entry" in message
    assert "has no runtime for that search" in message


@pytest.mark.parametrize("target", available_targets())
def test_schema_instances_transpile_as_the_hand_written_rules(target: str) -> None:
    program = PROGRAM.format(domain="Word")
    schemata = _outcome(SCHEMATA + program, target)
    assert schemata == _outcome(HAND + program, target)
    assert schemata[0] == "refused"


@pytest.mark.parametrize("target", available_targets())
def test_a_module_of_a_composed_deduction_alone_transpiles_as_the_monolithic_one(
    target: str,
) -> None:
    assert _outcome(PARTS, target) == _outcome(MONOLITHIC, target)
