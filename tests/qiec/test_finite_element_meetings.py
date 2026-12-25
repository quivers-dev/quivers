"""An element keeps its position wherever two forms of finite types meet.

How an element is held is a function of its type, and `Erasure.encode` and
`Erasure.decode` are the only conversions between that form and its position,
each the inverse of the other. A family, a sum and ``Fin n`` are held as a position, ``Bool`` and ``Unit``
as themselves, and a product as the tuple of its components. Each test puts an
element of one form where a position is read or an element is built from one,
and compares the checked module with its first-order form at every element.
"""

from __future__ import annotations

from functools import cache

import pytest
import torch

from quivers.dsl import parse
from quivers.dsl.compiler import Compiler
from quivers.qiec import QiecModule, run_named
from quivers.qiec.elimination import first_order_module, nodes
from quivers.qiec.erasure import Erasure, module_layout
from quivers.qiec.terms import FromOrdinal, LiteralValue
from quivers.qiec.types import INT

TYPES = {
    "Bool": 2,
    "Unit": 1,
    "Fin 2": 2,
    "Shade": 3,
    "Card": 7,
    "Bool * Shade": 6,
    "Shade * Bool": 6,
    "Fin 2 * Bool": 4,
    "Unit * Shade": 3,
    "Card * Bool": 14,
    "Bool + Shade": 5,
    "Shade + Bool * Fin 2": 7,
}
"""Finite types of every held form, alone and inside another, with their sizes."""

PRELUDE = """\
family Shade : Type
    constructor Light : Shade
    constructor Mid : Shade
    constructor Dark : Shade

family Card : Type
    constructor Blank : Card
    constructor Of : Bool * Shade -> Card

"""

BODIES = {
    "position": """\
define f(k : Int) : Int !{{}} =
    return int(from_int[{type}](k))
""",
    "summand": """\
define f(k : Int) : Int !{{}} =
    let s : Bool + ({type}) = inj[1](from_int[{type}](k))
    return int(s) - 2
""",
    "summand-taken": """\
define f(k : Int) : Int !{{}} =
    let s = from_int[({type}) + Bool](k)
    case s
        inj[0](x) =>
            return int(x)
        inj[1](b) =>
            return 0 - 1
""",
    "component": """\
define f(k : Int) : Int !{{}} =
    let p = (from_int[{type}](k), true)
    return (int(p) - 1) / 2
""",
    "field": """\
family Box : Type
    constructor Empty : Box
    constructor Full : ({type}), Bool -> Box

define f(k : Int) : Int !{{}} =
    let b = Box.Full(from_int[{type}](k), true)
    return (int(b) - 2) / 2
""",
    "field-taken": """\
family Box : Type
    constructor Empty : Box
    constructor Full : ({type}), Bool -> Box

define f(k : Int) : Int !{{}} =
    let b = from_int[Box](2 * k + 1)
    case b
        Empty =>
            return 0 - 1
        Full(x, flag) =>
            return int(x)
""",
    "index": """\
define f(k : Int) : Int !{{}} =
    let w : Int[{type}] = for i : {type}. int(i)
    return w[from_int[{type}](k)]
""",
    "equality": """\
define f(k : Int) : Int !{{}} =
    return sum over i : {type}. select(i == from_int[{type}](k), int(i), 0)
""",
}
"""Computations that return the position they are given, each through one meeting."""


@cache
def _modules(meeting: str, type_: str) -> tuple[QiecModule, QiecModule]:
    """A meeting's checked module and its first-order form.

    Parameters
    ----------
    meeting : str
        The meeting, a key of `BODIES`.
    type_ : str
        The finite type, a key of `TYPES`.

    Returns
    -------
    tuple[QiecModule, QiecModule]
        The two modules.
    """
    source = PRELUDE + BODIES[meeting].format(type=type_)
    checked = Compiler(parse(source)).qiec_module
    assert checked is not None
    return checked, first_order_module(checked)


@pytest.mark.parametrize("type_", sorted(TYPES))
@pytest.mark.parametrize("meeting", sorted(BODIES))
def test_an_element_keeps_its_position(meeting: str, type_: str) -> None:
    for module in _modules(meeting, type_):
        found = []
        for k in range(TYPES[type_]):
            value = run_named(module, "f", (torch.tensor(k),)).value
            assert isinstance(value, int | torch.Tensor)
            found.append(int(value))
        assert found == list(range(TYPES[type_]))


@pytest.mark.parametrize("type_", sorted(TYPES))
def test_the_two_conversions_are_inverse_on_every_element(type_: str) -> None:
    checked, _ = _modules("position", type_)
    (projection,) = [
        node
        for computation in checked.computations
        for node in nodes(computation.body)
        if isinstance(node, FromOrdinal)
    ]
    source = projection.result_type
    layout = module_layout(checked)
    erasure = Erasure(layout)
    assert layout.size(source) == TYPES[type_]
    held = []
    for number in range(TYPES[type_]):
        position = LiteralValue(value=number, type=INT)
        element = erasure.decode(source, position)
        assert element is not None
        encoded = erasure.encode(source, element)
        assert encoded is not None
        assert encoded == position
        assert erasure.decode(source, encoded) == element
        held.append(element)
    assert all(a != b for i, a in enumerate(held) for b in held[:i])
