"""An abstract family's size atom is a ``Nat``, wherever it stands.

The atom ``|W|`` is a constant of the declaration it occurs in, bound by no
telescope, so the module check admits it without a binder; what it does
check is the atom's sort. An atom of any other sort, standing where an
index of that sort is taken (here, the index of an indexed family), is
refused both by the module's scope check of a computation's body, which
runs before the body is checked and spells the atom by its stored name,
and by the static check of a type on its own, which spells it by its
family. (A computation's signature is checked when it is registered,
before the scope check, so the body is where the scope check is the
first to see the atom.)
"""

from __future__ import annotations

from typing import cast

import pytest

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    IndexLiteral,
    IndexVariable,
    KernelError,
    QiecModule,
    TypeApplication,
    validate_module,
)
from quivers.qiec._models import QiecModel
from quivers.qiec.checking import StaticScope, check_type
from quivers.qiec.declarations import FamilyDecl
from quivers.qiec.identifiers import FamilyId
from quivers.qiec.kinds import UserIndexSort

WORDS_DECL = FamilyDecl(
    id=FamilyId.derive("tests", "Words"),
    name="Words",
    parameters=(),
    indices=(),
    constructors=(),
    closed=False,
)
WORDS = TypeApplication(constructor=WORDS_DECL.type_constructor)
SOURCE = """index Availability = Observed | Missing

family Measurement(s : Availability) : Type
    constructor Present : Real -> Measurement(Observed)
    constructor Absent : Measurement(Missing)

define weight(m : Measurement(Observed)) : Real !{} =
    case m
        Present(x) =>
            return x
"""


def _observed(root: QiecModel) -> IndexLiteral:
    """The index literal ``Observed`` somewhere under a node.

    Parameters
    ----------
    root : QiecModel
        A kernel node.

    Returns
    -------
    IndexLiteral
        The first literal spelled ``Observed``.

    Raises
    ------
    AssertionError
        If there is none.
    """
    stack: list[QiecModel | tuple[QiecModel, ...]] = [root]
    while stack:
        node = stack.pop()
        if isinstance(node, tuple):
            stack.extend(item for item in node if isinstance(item, QiecModel | tuple))
            continue
        if isinstance(node, IndexLiteral) and node.value == "Observed":
            return node
        for name in type(node).__field_specs__:
            child = getattr(node, name)
            if isinstance(child, QiecModel | tuple):
                stack.append(cast(QiecModel | tuple[QiecModel, ...], child))
    raise AssertionError("no Observed literal")


def _replace(node: QiecModel, old: IndexLiteral, new: IndexVariable) -> QiecModel:
    """Rebuild a kernel node with every occurrence of one index term replaced.

    Parameters
    ----------
    node : QiecModel
        The node.
    old : IndexLiteral
        The term to replace.
    new : IndexVariable
        Its replacement.

    Returns
    -------
    QiecModel
        The rebuilt node; the node itself where nothing under it changed.
    """
    if node == old:
        return new
    changes: dict[str, QiecModel | tuple[QiecModel, ...]] = {}
    for name in type(node).__field_specs__:
        child = getattr(node, name)
        if isinstance(child, QiecModel):
            rebuilt = _replace(child, old, new)
            if rebuilt is not child:
                changes[name] = rebuilt
        elif isinstance(child, tuple) and any(
            isinstance(item, QiecModel) for item in child
        ):
            items = tuple(
                _replace(item, old, new) if isinstance(item, QiecModel) else item
                for item in child
            )
            if any(a is not b for a, b in zip(items, child, strict=True)):
                changes[name] = items
    return node.with_(**changes) if changes else node


def _ill_sorted_atom(sort: UserIndexSort) -> IndexVariable:
    """The size atom of ``Words`` claiming an index sort other than ``Nat``.

    Parameters
    ----------
    sort : UserIndexSort
        The claimed sort.

    Returns
    -------
    IndexVariable
        The atom.
    """
    return IndexVariable(name="|Words|", sort=sort, size_of=WORDS)


def test_a_module_whose_size_atom_is_not_a_nat_is_refused_by_its_scope_check() -> None:
    module = Compiler(parse(SOURCE)).qiec_module
    assert module is not None
    observed = _observed(module)
    assert isinstance(observed.sort, UserIndexSort)
    validate_module(module)
    (computation,) = module.computations
    body = _replace(computation.body, observed, _ill_sorted_atom(observed.sort))
    assert body is not computation.body
    broken = cast(
        QiecModule, module.with_(computations=(computation.with_(body=body),))
    )
    with pytest.raises(KernelError) as refused:
        validate_module(broken)
    assert str(refused.value) == "the size '|Words|' is not a Nat"


def test_a_type_whose_size_atom_is_not_a_nat_is_refused_by_the_static_check() -> None:
    module = Compiler(parse(SOURCE)).qiec_module
    assert module is not None
    observed = _observed(module)
    assert isinstance(observed.sort, UserIndexSort)
    (computation,) = module.computations
    parameter_type = computation.parameters[0].type
    check_type(parameter_type, StaticScope())
    broken = _replace(parameter_type, observed, _ill_sorted_atom(observed.sort))
    with pytest.raises(KernelError) as refused:
        check_type(cast(TypeApplication, broken), StaticScope())
    assert str(refused.value) == "the size |Words| is not a Nat"
