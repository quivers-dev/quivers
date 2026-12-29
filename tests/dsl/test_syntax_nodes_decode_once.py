"""A syntax node decodes each field once, and keeping it changes no answer.

The passes of a load walk one syntax tree many times. A field holding a
tagged union is stored as the text of its subtree, so a node that decoded it
on every read would parse a subtree once for every level above it and again
on every walk.
"""

from __future__ import annotations

import copy
import importlib
import pickle
import pkgutil
from collections import Counter

import didactic.api as dx
import pytest

from quivers._values import HeldValue, SettledModel
from quivers.dsl import ast_nodes, parse
from quivers.dsl.ast_nodes import (
    ContinuousConstructor,
    Module,
    ObjectDecl,
    TypeFromExpr,
)

SOURCE = """
object Plane : Real 2 {low=0.0, high=1.0}

family Bits : Type
    constructor Empty : Bits
    constructor Push : Bool, Bits -> Bits

define size(xs : Bits) : Int !{} =
    case xs motive => Int
        Empty =>
            return 0
        Push(bit, rest) =>
            let tail <- size(rest)
            return 1 + tail

test "two bits" =
    expect size(Push(true, Push(false, Empty()))) == 2
"""


def _node_classes() -> list[type[dx.Model]]:
    """Every model class the syntax modules declare."""
    found: dict[str, type[dx.Model]] = {}
    for item in pkgutil.iter_modules(ast_nodes.__path__):
        module = importlib.import_module(f"{ast_nodes.__name__}.{item.name}")
        for value in vars(module).values():
            if (
                isinstance(value, type)
                and issubclass(value, dx.Model)
                and value.__module__ == module.__name__
            ):
                found[value.__qualname__] = value
    return list(found.values())


def _walk(module: Module) -> int:
    """Read every field below a module, and count the nodes."""
    nodes = 0
    pending: list[HeldValue] = [module]
    while pending:
        value = pending.pop()
        if isinstance(value, dx.Model):
            nodes += 1
            pending.extend(getattr(value, name) for name in type(value).__field_specs__)
        elif isinstance(value, tuple):
            pending.extend(value)
    return nodes


@pytest.fixture
def decoded(monkeypatch: pytest.MonkeyPatch) -> Counter[str]:
    """Count the fields didactic decodes, by class and field."""
    counts: Counter[str] = Counter()
    decode = dx.Model.__getattr__

    def counted(self: dx.Model, name: str) -> HeldValue:
        counts[f"{type(self).__name__}.{name}"] += 1
        return decode(self, name)

    monkeypatch.setattr(dx.Model, "__getattr__", counted)
    return counts


def test_every_syntax_node_decodes_its_fields_once() -> None:
    classes = _node_classes()
    assert len(classes) > 300
    assert [item for item in classes if not issubclass(item, SettledModel)] == []


def test_a_second_walk_decodes_only_what_can_be_edited(decoded: Counter[str]) -> None:
    module = parse(SOURCE)
    nodes = _walk(module)
    first = decoded.copy()
    decoded.clear()
    assert _walk(module) == nodes > 20
    assert sum(first.values()) > nodes
    assert set(decoded) == {"ContinuousConstructor.kwargs"}


def test_reading_a_tree_changes_no_answer_about_it() -> None:
    read, unread = parse(SOURCE), parse(SOURCE)
    _walk(read)
    assert read.model_dump_json() == unread.model_dump_json()
    assert hash(read) == hash(unread)
    assert read == unread
    for left, right in zip(read.statements, unread.statements, strict=True):
        assert left.to_wire_dict() == right.to_wire_dict()
        assert hash(left) == hash(right)
        assert left == right
        for again in (copy.copy(left), copy.deepcopy(left)):
            assert again == right
        assert pickle.loads(pickle.dumps(left)) == right


def _plane() -> ContinuousConstructor:
    """The constructor call whose options are a mapping."""
    for statement in parse(SOURCE).statements:
        if isinstance(statement, ObjectDecl) and "Plane" in statement.names:
            assert isinstance(statement.init, TypeFromExpr)
            assert isinstance(statement.init.expr, ContinuousConstructor)
            return statement.init.expr
    raise AssertionError("the source declares no `Plane`")


def test_a_node_refuses_an_update_of_a_kept_field() -> None:
    plane = _plane()
    kept = plane.args
    with pytest.raises(AttributeError, match="immutable"):
        plane.args = ("3",)  # type: ignore[misc]
    assert plane.args is kept


def test_an_updated_copy_holds_the_new_field_and_the_node_the_old() -> None:
    plane = _plane()
    assert plane.args == ("2",)
    updated = plane.with_(args=("3",))
    assert (updated.args, plane.args) == (("3",), ("2",))
    assert updated != plane


def test_editing_a_mapping_read_from_a_node_does_not_reach_the_node() -> None:
    plane = _plane()
    options = plane.kwargs
    options["low"] = 9.0
    assert plane.kwargs == {"low": 0.0, "high": 1.0}
