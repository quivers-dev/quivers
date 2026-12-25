"""A term guard captures exactly its own deduction's item family.

The guard's origin module is the rule presentation, named by its deduction,
so the captured family must be that deduction's generated ``Item`` member
and its constructors that deduction's members. A family that is merely
spelled like an item family, ``Foo.Item``, is not one.
"""

from __future__ import annotations

import didactic.api as dx
import pytest

from quivers.dsl import loads
from quivers.qiec._deduction_guards import _TermGuard
from quivers.qiec.identifiers import ConstructorId
from quivers.qiec.names import member_name
from tests.evidence.test_checked_term_guard_work import _source


@pytest.fixture(scope="module")
def guard() -> _TermGuard:
    module = loads(_source(2, 1)).qiec
    pending: list[object] = [module]
    seen: set[int] = set()
    while pending:
        node = pending.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, _TermGuard):
            return node
        if isinstance(node, tuple):
            pending.extend(node)
        elif isinstance(node, dx.Model):
            pending.extend(getattr(node, name) for name in type(node).__field_specs__)
    raise AssertionError("the source checks a term guard")


def _rebuilt(guard: _TermGuard, **changes: object) -> _TermGuard:
    fields = {name: getattr(guard, name) for name in type(guard).__field_specs__}
    return _TermGuard(**{**fields, **changes})


def test_the_checked_guard_captures_its_deductions_item_family(
    guard: _TermGuard,
) -> None:
    assert guard.item_family.name == member_name(guard.origin.module, "Item")
    assert _rebuilt(guard) == guard


def test_a_family_spelled_like_an_item_family_is_not_the_owners(
    guard: _TermGuard,
) -> None:
    # A coherent family named ``Foo.Item``, with constructors ``Foo.*``,
    # has the shape of an item family but not the guard's deduction.
    family = guard.item_family.with_(name="Foo.Item")
    renamed = tuple(
        constructor.with_(
            name=member_name("Foo", symbol),
            id=ConstructorId.derive(
                family.id, "constructor", member_name("Foo", symbol)
            ),
        )
        for constructor in guard.item_constructors
        for symbol in [constructor.name.split(".", 1)[1]]
    )
    family = family.with_(constructors=tuple(item.id for item in renamed))
    with pytest.raises(dx.ValidationError, match="closed generated item family"):
        _rebuilt(guard, item_family=family, item_constructors=renamed)


def test_a_guard_owned_by_another_deduction_refuses_this_family(
    guard: _TermGuard,
) -> None:
    with pytest.raises(dx.ValidationError, match="closed generated item family"):
        _rebuilt(guard, origin=guard.origin.with_(module="Foo"))
