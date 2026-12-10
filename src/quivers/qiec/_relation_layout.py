"""The tape layout of an authored relation, and the relation as a cascade.

A primitive relation, a cascade, a composition, and a tape transform each
state their tapes differently; these functions read any of them as the one
interface a query checks against, and as the one step table a runtime
evaluates.
"""

from __future__ import annotations

from quivers.qiec._relation_operations import _RelationInterface
from quivers.qiec.relation_cascades import RelationCascadeSpec, RelationCascadeStep
from quivers.qiec.relation_composition import ComposedRelationSpec
from quivers.qiec.relation_transforms import (
    BinaryRelationTransformSpec,
    UnaryRelationTransformSpec,
)
from quivers.qiec.relations import RationalRelationSpec


def relation_layout(relation: object) -> _RelationInterface:
    """Return the typed tape layout of an authored relation.

    Parameters
    ----------
    relation : object
        A primitive specification or a derived recipe.

    Returns
    -------
    _RelationInterface
        The result tapes, the input arity, and the scalar algebra.

    Raises
    ------
    TypeError
        If the value is not an authored relation specification.
    """
    if isinstance(relation, RationalRelationSpec):
        return _RelationInterface.of(relation)
    if isinstance(relation, RelationCascadeSpec):
        return relation._layout
    if isinstance(
        relation,
        UnaryRelationTransformSpec | BinaryRelationTransformSpec,
    ):
        return relation._layout()
    if isinstance(relation, ComposedRelationSpec):
        return as_cascade(relation)._layout
    raise TypeError("a text relation query requires an authored relation")


def as_cascade(relation: object) -> RelationCascadeSpec:
    """Express any authored relation as a cascade whose last step is the result.

    Parameters
    ----------
    relation : object
        A primitive specification or a derived recipe.

    Returns
    -------
    RelationCascadeSpec
        The same relation as one acyclic step table.

    Raises
    ------
    TypeError
        If the value is not an authored relation specification.
    """
    if isinstance(relation, RelationCascadeSpec):
        return relation
    if isinstance(relation, RationalRelationSpec):
        return RelationCascadeSpec(
            steps=(RelationCascadeStep(name="relation", primitive=relation),)
        )
    if isinstance(relation, ComposedRelationSpec):
        operands = (relation.left, relation.right)
        operation = "compose"
        extra: dict[str, object] = {}
    elif isinstance(relation, BinaryRelationTransformSpec):
        operands = (relation.left, relation.right)
        operation = relation.operation
        extra = {
            "positions": relation.shared_tapes or (),
            "keep_shared": relation.keep_shared,
        }
    elif isinstance(relation, UnaryRelationTransformSpec):
        operands = (relation.source,)
        operation = relation.operation
        extra = {"positions": relation.positions, "word": relation.word}
    else:
        raise TypeError("a text relation query requires an authored relation")
    steps = tuple(
        RelationCascadeStep(name=f"operand{index}", primitive=operand)
        for index, operand in enumerate(operands)
    )
    return RelationCascadeSpec(
        steps=(
            *steps,
            RelationCascadeStep(
                name="result",
                operation=operation,  # type: ignore[arg-type]
                operands=tuple(range(len(steps))),
                **extra,  # type: ignore[arg-type]
            ),
        )
    )


__all__ = ["as_cascade", "relation_layout"]
