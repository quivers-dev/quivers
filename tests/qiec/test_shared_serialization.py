"""The node-table form of a QIEC graph.

The canonical form writes a graph as a tree, so a subterm shared by many
parents is written once per parent; a stored checked lowering written that
way is ten times the size of the graph in memory. The node-table form
writes each distinct tuple and record once. Three properties are tested:
the round trip returns an equal graph, a shared or repeated subterm is
written once and comes back as one object, and the decoder refuses any
table that is not acyclic and in order, as well as everything the
canonical decoder refuses.
"""

from __future__ import annotations

import copy
import json

import pytest

from quivers.qiec import EMPTY_ROW, INT, ComputationId, ComputationType, QiecModule
from quivers.qiec.identifiers import QIEC_ABI, SourceOrigin
from quivers.qiec.module import NamedComputation
from quivers.qiec.serialization import (
    QIEC_SHARED_FORMAT,
    JsonValue,
    SerializationError,
    dumps,
    from_shared_data,
    loads,
    to_shared_data,
)
from quivers.qiec.terms import Computation, LiteralValue, Return

_ORIGIN = SourceOrigin(
    module="example",
    structural_path=("path",),
    role="computation",
    source_protocol="qvr-source/v0.19",
)


type _Doubled = LiteralValue | tuple[_Doubled, _Doubled]


def _computation(label: str, body: Computation) -> NamedComputation:
    """A named computation of the example module.

    Parameters
    ----------
    label : str
        Its name, also its derived identity.
    body : Computation
        Its body.

    Returns
    -------
    NamedComputation
        The computation.
    """
    return NamedComputation(
        id=ComputationId.derive("example", label),
        name=label,
        telescope=(),
        parameters=(),
        body=body,
        type=ComputationType(effects=EMPTY_ROW, result=INT),
        origin=_ORIGIN,
    )


def _module(*computations: NamedComputation) -> QiecModule:
    """The example module holding the computations.

    Parameters
    ----------
    *computations : NamedComputation
        Its computations.

    Returns
    -------
    QiecModule
        The module.
    """
    return QiecModule(
        module="example",
        source_protocol="qvr-source/v0.19",
        computations=computations,
    )


def _body(value: int) -> Return:
    """A body returning a literal.

    Parameters
    ----------
    value : int
        The literal.

    Returns
    -------
    Return
        A fresh body object.
    """
    return Return(value=LiteralValue(value=value, type=INT))


def _envelope(nodes: list[JsonValue], root: JsonValue) -> dict[str, JsonValue]:
    """A shared envelope around a hand-built table.

    Parameters
    ----------
    nodes : list of JsonValue
        The table.
    root : JsonValue
        The root.

    Returns
    -------
    dict[str, JsonValue]
        The envelope.
    """
    return {
        "$schema": QIEC_SHARED_FORMAT,
        "abi": QIEC_ABI,
        "nodes": nodes,
        "root": root,
    }


def test_a_module_survives_the_round_trip() -> None:
    """Decoding the table returns a module equal to the one encoded, and to
    the canonical round trip's."""
    module = _module(_computation("one", _body(1)), _computation("two", _body(2)))
    data = json.loads(json.dumps(to_shared_data(module)))
    assert from_shared_data(data) == module
    assert from_shared_data(data) == loads(dumps(module))


def test_scalars_and_identifiers_survive_as_a_root() -> None:
    """A root that is not a tuple or a record is written in place."""
    identity = ComputationId.derive("example", "one")
    for value in (None, True, 3, 1.5, "text", b"\x00\x01", identity):
        assert from_shared_data(to_shared_data(value)) == value


def test_a_doubled_chain_is_written_once_per_level() -> None:
    """Mutation caught: an encoder that wrote every occurrence would write
    2**40 leaves here; the table holds one entry per level."""
    leaf = LiteralValue(value=0, type=INT)
    leaf_nodes = to_shared_data(leaf)["nodes"]
    assert isinstance(leaf_nodes, list)
    value: _Doubled = leaf
    for _ in range(40):
        value = (value, value)
    data = to_shared_data(value)
    nodes = data["nodes"]
    assert isinstance(nodes, list)
    assert len(nodes) == len(leaf_nodes) + 40
    assert len(json.dumps(data)) < 10_000
    decoded = from_shared_data(data)
    # Walk one path: comparing the trees whole would visit 2**40 leaves.
    for _ in range(40):
        assert isinstance(decoded, tuple) and len(decoded) == 2
        assert decoded[0] is decoded[1]
        decoded = decoded[0]
    assert decoded == leaf


def test_equal_distinct_subterms_are_written_once_and_shared() -> None:
    """Two equal bodies built separately take one entry and decode to one
    object; a different body takes its own."""
    module = _module(
        _computation("one", _body(1)),
        _computation("again", _body(1)),
        _computation("two", _body(2)),
    )
    data = to_shared_data(module)
    nodes = data["nodes"]
    assert isinstance(nodes, list)
    returns = [
        node
        for node in nodes
        if isinstance(node, dict)
        and isinstance(tag := node.get("$type"), str)
        and tag.endswith(".Return")
    ]
    assert len(returns) == 2
    decoded = from_shared_data(data)
    assert isinstance(decoded, QiecModule)
    one, again, two = decoded.computations
    assert one.body is again.body
    assert one.body is not two.body


def test_a_long_table_decodes_without_recursion() -> None:
    """Entries are decoded in order, not by descending from the root, so a
    chain far deeper than the interpreter's recursion limit decodes."""
    nodes: list[JsonValue] = [{"$tuple": []}]
    for index in range(20_000):
        nodes.append({"$tuple": [{"$n": index}]})
    decoded = from_shared_data(_envelope(nodes, {"$n": len(nodes) - 1}))
    depth = 0
    while isinstance(decoded, tuple) and decoded:
        decoded = decoded[0]
        depth += 1
    assert depth == 20_000


def _valid() -> dict[str, JsonValue]:
    """The table of a small module, decoded from its JSON text.

    Returns
    -------
    dict[str, JsonValue]
        A fresh envelope.
    """
    module = _module(_computation("one", _body(1)))
    return json.loads(json.dumps(to_shared_data(module)))


def test_an_undamaged_table_loads() -> None:
    """The refusals below are of damage, not of every table."""
    assert isinstance(from_shared_data(_valid()), QiecModule)


def _self_reference(data: dict[str, JsonValue]) -> None:
    """Point the last entry's first reference at itself."""
    nodes = data["nodes"]
    assert isinstance(nodes, list)
    last = len(nodes) - 1
    text = json.dumps(nodes[last])
    first = text.index('{"$n": ')
    end = text.index("}", first)
    nodes[last] = json.loads(text[:first] + '{"$n": ' + str(last) + text[end:])


def _forward_reference(data: dict[str, JsonValue]) -> None:
    """Point an early entry at the last one."""
    nodes = data["nodes"]
    assert isinstance(nodes, list)
    nodes.insert(0, {"$tuple": [{"$n": len(nodes)}]})
    data["root"] = {"$n": len(nodes) - 1}


def _inline_record(data: dict[str, JsonValue]) -> None:
    """Write the root record in place of its reference."""
    nodes = data["nodes"]
    root = data["root"]
    assert isinstance(nodes, list) and isinstance(root, dict)
    index = root["$n"]
    assert isinstance(index, int)
    entry = nodes[index]
    nodes.append({"$tuple": [entry]})
    data["root"] = {"$n": len(nodes) - 1}


def _inline_root(data: dict[str, JsonValue]) -> None:
    """Write the root tuple in place."""
    data["root"] = {"$tuple": []}


def _scalar_entry(data: dict[str, JsonValue]) -> None:
    """Put a scalar in the table."""
    nodes = data["nodes"]
    assert isinstance(nodes, list)
    nodes.insert(0, 3)
    data["nodes"] = nodes
    data["root"] = {"$n": len(nodes) - 1}


def _boolean_index(data: dict[str, JsonValue]) -> None:
    """Use a boolean as a table index."""
    data["root"] = {"$n": True}


def _negative_index(data: dict[str, JsonValue]) -> None:
    """Use a negative table index."""
    data["root"] = {"$n": -1}


def _extra_reference_key(data: dict[str, JsonValue]) -> None:
    """Give the root reference an extra key."""
    root = data["root"]
    assert isinstance(root, dict)
    root["extra"] = 0


def _other_format(data: dict[str, JsonValue]) -> None:
    """Declare another format."""
    data["$schema"] = "qiec-json-shared/v1"


def _other_abi(data: dict[str, JsonValue]) -> None:
    """Declare another ABI."""
    data["abi"] = "qiec-core/v0"


def _extra_envelope_key(data: dict[str, JsonValue]) -> None:
    """Give the envelope an extra key."""
    data["extra"] = 0


def _unknown_tag(data: dict[str, JsonValue]) -> None:
    """Rename a record's tag to one no class has."""
    nodes = data["nodes"]
    assert isinstance(nodes, list)
    for node in nodes:
        if isinstance(node, dict) and "$type" in node:
            node["$type"] = "quivers.qiec.terms.Unheard"
            return


def _dropped_field(data: dict[str, JsonValue]) -> None:
    """Drop a record's last field."""
    nodes = data["nodes"]
    assert isinstance(nodes, list)
    for node in nodes:
        if isinstance(node, dict) and "$type" in node:
            fields = node["fields"]
            assert isinstance(fields, list)
            fields.pop()
            return


_DAMAGE = {
    "self reference": (_self_reference, "earlier table entry"),
    "forward reference": (_forward_reference, "earlier table entry"),
    "record in place": (_inline_record, "must be a node reference"),
    "tuple root in place": (_inline_root, "root must be a node reference"),
    "scalar entry": (_scalar_entry, "entry must be a tuple or a record"),
    "boolean index": (_boolean_index, "earlier table entry"),
    "negative index": (_negative_index, "earlier table entry"),
    "extra reference key": (_extra_reference_key, "node reference"),
    "other format": (_other_format, "unsupported QIEC shared format"),
    "other abi": (_other_abi, "ABI mismatch"),
    "extra envelope key": (_extra_envelope_key, "shared envelope"),
    "unknown tag": (_unknown_tag, "unknown QIEC node tag"),
    "dropped field": (_dropped_field, "fields for"),
}


@pytest.mark.parametrize("label", sorted(_DAMAGE))
def test_the_decoder_refuses_a_damaged_table(label: str) -> None:
    """Each damage is refused with its own diagnostic."""
    damage, message = _DAMAGE[label]
    data = copy.deepcopy(_valid())
    damage(data)
    with pytest.raises(SerializationError, match=message):
        from_shared_data(data)
