"""Binders over an abstract ``Type`` family of a functor's parameter.

In a functor body, ``S.Rows`` is a finite type whose elements the body
cannot name. A binder ``for r : S.Rows`` still ranges over its positions:
``int(r)`` is the position and ``r == q`` compares positions, so the
generic body is accepted and each instance computes what its realization
gives. Each test checks values against a hand-computed table.
"""

from __future__ import annotations

import pytest
import torch

from quivers.dsl import loads

_SOURCE = """\
signature Shape
    family Rows : FinSet

module Three : Shape
    export index Row = R0 | R1 | R2
    export family Rows : Type = Row

module Body(S : Shape)
    export define positions() : Real[S.Rows] !{} =
        return for r : S.Rows. select(int(r) == 0, 10.0, select(int(r) == 1, 20.0, 30.0))
    export define diagonal() : Real[S.Rows, S.Rows] !{} =
        return for r : S.Rows, q : S.Rows. select(r == q, 1.0, 0.0)
    export define below() : Real[S.Rows, S.Rows] !{} =
        return for r : S.Rows, q : S.Rows. select(int(q) < int(r), 1.0, 0.0)

module Grid = Body(Three)

define positions() : Real[Three.Rows] !{} =
    Grid.positions()

define diagonal() : Real[Three.Rows, Three.Rows] !{} =
    Grid.diagonal()

define below() : Real[Three.Rows, Three.Rows] !{} =
    Grid.below()
"""


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("positions", [10.0, 20.0, 30.0]),
        ("diagonal", [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        ("below", [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]),
    ],
)
def test_a_binder_over_an_abstract_family_reads_positions(
    name: str, expected: list[float] | list[list[float]]
) -> None:
    """The generic body is accepted and its instance computes the table.

    Mutation caught: an abstract family treated as enumerable, so the
    binder's axis asks for constructors the body cannot know and the
    generic body is refused.
    """
    value = loads(_SOURCE).run(name, seed=0).value
    assert torch.equal(
        torch.as_tensor(value, dtype=torch.float64),
        torch.tensor(expected, dtype=torch.float64),
    )
