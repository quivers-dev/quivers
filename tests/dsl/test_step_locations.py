"""Every program step and draw argument records where it is written.

A refusal located at a step or at a draw argument reads the node's line
and column through `quivers.dsl.step_resolution.located`, which narrows
the node to the `SourceLocated` protocol by its declared fields. That
holds only while every variant of the two unions declares both.
"""

from __future__ import annotations

import pytest

from quivers.dsl.ast_nodes import (
    DrawArg,
    DrawArgName,
    LetExprLiteral,
    LetStep,
    ProgramStep,
)
from quivers.dsl.step_resolution import located


def _variants(base: type) -> list[type]:
    """Every subclass of a union base, transitively.

    Parameters
    ----------
    base : type
        The union's base class.

    Returns
    -------
    list[type]
        Its variants, sorted by name.
    """
    found: list[type] = []
    pending = list(base.__subclasses__())
    while pending:
        variant = pending.pop()
        found.append(variant)
        pending.extend(variant.__subclasses__())
    return sorted(found, key=lambda variant: variant.__name__)


@pytest.mark.parametrize(
    "variant",
    [*_variants(ProgramStep), *_variants(DrawArg)],
    ids=lambda variant: variant.__name__,
)
def test_every_variant_declares_its_line_and_column(variant: type) -> None:
    fields = set(variant.__field_specs__)
    assert {"line", "col"} <= fields


def test_a_step_and_an_argument_are_located_where_they_are_written() -> None:
    step = LetStep(name="x", value=LetExprLiteral(value=1.0), line=3, col=5)
    argument = DrawArgName(text="mu", line=7, col=9)
    for node, position in ((step, (3, 5)), (argument, (7, 9))):
        place = located(node)
        assert (place.line, place.col) == position
