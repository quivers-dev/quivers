"""The program texts the compiler writes for itself are programs it accepts.

The library parses an expression, or the draws of a network's weights, inside
a program of its own and reads the parsed steps. Nothing else checks that
program, so each is checked here.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest

import quivers.dsl

from quivers.dsl import latent_weights, loads, parse
from quivers.dsl._value_expressions import _parse_value_expression
from quivers.dsl.ast_nodes import Module
from quivers.dsl.program_elaboration import LEARNED_KERNEL_FAMILIES

_NETWORK = """object Feat : Real 2
object Target : Real 1
object Row : FinSet 6
morphism net : Feat -> Target [param_source=mlp(3), weights=latent] ~ Normal
program fit : Row -> Target
    observe y : Row <- net(x)
    return y
export fit
"""


def _expression(text: str) -> Callable[[], None]:
    """Parse one value expression."""
    return lambda: None if _parse_value_expression(text) else None


def _weights() -> None:
    """Draw the weights of a network."""
    latent_weights.expand_latent_weights(parse(_NETWORK), LEARNED_KERNEL_FAMILIES)


@pytest.mark.parametrize(
    ("written", "name"),
    [
        (_expression("1.0 + 2.0"), "graph_expression"),
        (_expression("true"), "graph_expression"),
        (_expression("[1, 2]"), "graph_expression"),
        (_weights, "weights__"),
    ],
    ids=["number", "truth-value", "list", "network-weights"],
)
def test_a_text_the_library_parses_is_a_program(
    written: Callable[[], None], name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    texts: list[str] = []

    def reading(text: str) -> Module:
        texts.append(text)
        return parse(text)

    monkeypatch.setattr(quivers.dsl, "parse", reading)
    monkeypatch.setattr(latent_weights, "parse", reading)
    written()
    (text,) = [item for item in texts if f"program {name}" in item]
    loads(f"{text}\nexport {name}\n")
