"""Every transpile target renders a polymorphic lexicon as its expansion.

Expansion runs before any target reads a deduction, so a target renders
a deduction with a polymorphic entry, a template, or a refinement exactly
as it renders the plain deduction the expansion writes out, or refuses
both with the same declared reason. The tests transpile a module and the
source of its expansion to every target and compare the bytes.
"""

from __future__ import annotations

import pytest

from quivers.dsl import parse
from quivers.dsl.emit import module_to_source
from quivers.dsl.lexical import expand_lexical
from quivers.transpile import UnsupportedConstruct, available_targets, transpile

from tests.dsl.lexical.test_lazy import GRAMMAR

PROGRAM = """
object Out : Real 1

program score : Word -> Out
    let chart = parse(Coord, sentence)
    score log_Z = chart.goal_weight()
    return log_Z

export score
"""

SOURCE = (
    GRAMMAR.replace("MODE", "bounded")
    .replace(" #[learnable]", "")
    .replace(" #[learnable, instantiate=bounded]", "")
    + PROGRAM
)
"""A coordination grammar with one polymorphic entry, scored by a program."""

BESIDE = (
    GRAMMAR.replace("MODE", "bounded")
    .replace(" #[learnable]", "")
    .replace(" #[learnable, instantiate=bounded]", "")
    + """
object Resp : FinSet 4

object Flags : Bool

program prog : Resp -> Flags
    let x <- sample Bernoulli(probs=0.5)
    return x

export prog
"""
)
"""The same grammar beside a program that does not parse with it."""


def _outcome(source: str, target: str) -> bytes | str:
    try:
        return transpile(parse(source), target=target)
    except UnsupportedConstruct as error:
        return str(error)


def _expanded(source: str) -> str:
    module = expand_lexical(parse(source), module_name="t", file_path="t.qvr").module
    text = module_to_source(module)
    assert "∀" not in text and "categories" not in text
    return text


@pytest.mark.parametrize("source", [SOURCE, BESIDE], ids=["parsed", "beside"])
@pytest.mark.parametrize("target", sorted(available_targets()))
def test_a_target_renders_the_polymorphic_lexicon_as_its_expansion(
    target: str, source: str
) -> None:
    assert _outcome(source, target) == _outcome(_expanded(source), target)


def test_some_target_renders_the_module() -> None:
    assert any(isinstance(_outcome(BESIDE, t), bytes) for t in available_targets())
