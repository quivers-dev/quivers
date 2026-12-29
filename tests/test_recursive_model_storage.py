"""A model that holds models of its own kind is stored in space linear in its size.

didactic stores a model's fields as text, and prints a model held in a field as
JSON inside its holder's. A pattern, an operand of a relation declaration, an
equality witness, and a typeclass theory each hold their own kind, to a depth
the source decides, so the text of each may grow only by what a level adds.
"""

from __future__ import annotations

from collections.abc import Callable
import pickle

import didactic.api as dx
import pytest

from quivers.dsl import parse
from quivers.dsl.ast_nodes import QiecRelationTerm
from quivers.gat import Witness
from quivers.monadic import TypeclassTheory
from quivers.structural import PatternSyntax

DEPTHS = (4, 8, 16, 30)
"""The depths measured, shallow first: a length that is not linear is over the
bound at the second, long before one that is exponential fills the memory."""

DEPTH = DEPTHS[-1]

PER_LEVEL = 400
"""More characters than one level of any model here takes."""

LEVELS: list[tuple[str, Callable[[dx.Model | None], dx.Model], str]] = [
    (
        "pattern",
        lambda inner: (
            PatternSyntax(kind="name", name="x")
            if inner is None
            else PatternSyntax.model_validate(
                {"kind": "apply", "name": "f", "args": (inner,)}
            )
        ),
        "args",
    ),
    (
        "relation-operand",
        lambda inner: (
            QiecRelationTerm(form="name", name="x")
            if inner is None
            else QiecRelationTerm.model_validate(
                {"form": "call", "name": "f", "arguments": (inner,)}
            )
        ),
        "arguments",
    ),
    (
        "equality-witness",
        lambda inner: (
            Witness(lhs="a", rhs="a", witness_kind="reflexivity")
            if inner is None
            else Witness.model_validate(
                {
                    "lhs": "a",
                    "rhs": "a",
                    "witness_kind": "symmetry",
                    "premises": (inner,),
                }
            )
        ),
        "premises",
    ),
    (
        "typeclass",
        lambda inner: (
            TypeclassTheory(name="Base")
            if inner is None
            else TypeclassTheory.model_validate({"name": "Next", "extends": (inner,)})
        ),
        "extends",
    ),
]


def _nested(level: Callable[[dx.Model | None], dx.Model], depth: int) -> dx.Model:
    """A model with this many of its kind around the innermost."""
    model = level(None)
    for _ in range(depth):
        model = level(model)
    return model


@pytest.mark.parametrize(
    ("level", "field"), [pytest.param(b, f, id=n) for n, b, f in LEVELS]
)
def test_each_level_adds_the_same_length(
    level: Callable[[dx.Model | None], dx.Model], field: str
) -> None:
    for depth in DEPTHS:
        # A pickle holds the stored texts.
        assert len(pickle.dumps(_nested(level, depth))) < PER_LEVEL * depth
    model = _nested(level, DEPTH)
    for read in (
        type(model).model_validate_json(model.model_dump_json()),
        pickle.loads(pickle.dumps(model)),
    ):
        assert read == model and hash(read) == hash(model)
    depth = 0
    inner = model
    while getattr(inner, field):
        (inner,) = getattr(inner, field)
        assert type(inner) is type(model)
        depth += 1
    assert depth == DEPTH


def test_a_deep_notation_template_parses() -> None:
    for depth in DEPTHS:
        template = "Wrap(" * depth + "x" + ")" * depth
        module = parse(f'notation Deep for Terms\n    deep : "deep " x => {template}\n')
        (statement,) = module.statements
        assert len(pickle.dumps(statement)) < PER_LEVEL * (depth + 1)
