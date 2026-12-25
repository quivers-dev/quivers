"""The reader of a stored core refuses every node it does not know exactly.

A release can add a node, or a field to a node, and keep the name of the
kernel ABI, because an older reader refuses what it was not built for. Were
the reader to skip an unknown field, it would drop part of a term and run the
rest.
"""

from __future__ import annotations

import json

import pytest

from quivers.dsl import loads
from quivers.qiec import SerializationError, dumps
from quivers.qiec import loads as read

type Json = None | bool | int | float | str | list[Json] | dict[str, Json]

SOURCE = """family Tree : Type
    constructor Leaf : Int -> Tree
    constructor Fork : Tree, Tree -> Tree

define first(t : Tree) : Int !{} =
    case t
        Leaf(k) =>
            return k + 1
        Fork(l, r) =>
            first(l)
"""


def _nodes(data: Json) -> list[dict[str, Json]]:
    """Every encoded node of a stored core.

    Parameters
    ----------
    data
        The decoded JSON.

    Returns
    -------
    list[dict[str, Json]]
        The objects that carry a node tag, the outermost first.
    """
    found: list[dict[str, Json]] = []
    pending: list[Json] = [data]
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            if "$type" in item and "fields" in item:
                found.append(item)
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)
    return found


def _stored() -> str:
    """The stored form of a small module with a case, a call and a primitive.

    Returns
    -------
    str
        The JSON text.
    """
    module = loads(SOURCE).qiec
    assert module is not None
    return dumps(module)


TAGS = sorted({str(node["$type"]) for node in _nodes(json.loads(_stored()))})


def _altered(tag: str, *, drop: bool) -> str:
    """The stored core with one node of a kind given a field, or short of one.

    Parameters
    ----------
    tag
        The node's tag.
    drop
        Whether to remove the node's last field instead of adding one.

    Returns
    -------
    str
        The JSON text.
    """
    data = json.loads(_stored())
    node = next(item for item in _nodes(data) if item["$type"] == tag)
    fields = node["fields"]
    assert isinstance(fields, list)
    if drop:
        fields.pop()
    else:
        fields.append({"name": "unheard_of", "value": None})
    return json.dumps(data)


def test_the_stored_core_reads_as_it_was_written() -> None:
    """The unaltered core is read, so a refusal below is of the alteration."""
    assert any(tag.endswith(".Case") for tag in TAGS)
    assert dumps(read(_stored())) == _stored()


@pytest.mark.parametrize("tag", TAGS)
def test_a_node_with_an_unknown_field_is_refused(tag: str) -> None:
    """The refusal names the field, whichever node carries it."""
    with pytest.raises(SerializationError, match="unheard_of"):
        read(_altered(tag, drop=False))


@pytest.mark.parametrize("tag", TAGS)
def test_a_node_without_a_field_is_refused(tag: str) -> None:
    """A node short of a field is not completed with a default."""
    with pytest.raises(SerializationError):
        read(_altered(tag, drop=True))


def test_a_node_of_an_unknown_kind_is_refused() -> None:
    """A term the reader has no class for is refused by its tag."""
    data = json.loads(_stored())
    _nodes(data)[-1]["$type"] = "terms.UnheardOf"
    with pytest.raises(SerializationError, match=r"terms\.UnheardOf"):
        read(json.dumps(data))
