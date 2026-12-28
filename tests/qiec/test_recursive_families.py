"""Which families have their elements enumerated, told from declarations.

The elements of a family that holds itself are not enumerated, whether it
holds itself at the same arguments, at larger ones or through another
container. A family that is only applied inside its own argument, or that
names itself in an argument no field holds, is not recursive.
"""

from __future__ import annotations

from itertools import permutations

import pytest
import torch

from quivers.qiec import run_named
from quivers.qiec.axes import (
    FiniteAxisError,
    abstract_alphabets,
    axis_cardinality,
    axis_elements,
    axis_size,
    element_at,
    element_ordinal,
    enumerated_types,
    registration_order,
)
from quivers.qiec.erasure import (
    FiniteLayout,
    ModuleFamilies,
    erase_axes,
    module_layout,
)
from quivers.qiec.kinds import NAT
from quivers.qiec.module import QiecModule
from quivers.qiec.types import IndexLiteral, TypeApplication, TypeExpr, TypeVariable
from tests.dsl.meta._support import compile_source

OPTION = """\
family Option[A : Type] : Type
    constructor None : Option[A]
    constructor Some : A -> Option[A]
"""

GHOST = """\
family Ghost[A : Type] : Type
    constructor Seen : Ghost[A]
"""

HOLD = """\
family Hold[A : Type] : Type
    constructor Held : A -> Hold[A]
"""

RECURSIVE: dict[str, tuple[str, str, str]] = {
    "at its own arguments": (
        """\
family Chain[A : Type] : Type
    constructor End : Chain[A]
    constructor Link : A, Chain[A] -> Chain[A]
""",
        "Chain",
        "Chain[Bool]",
    ),
    "at larger arguments": (
        """\
family Nest[A : Type] : Type
    constructor Flat : Nest[A]
    constructor Deeper : Nest[A * A] -> Nest[A]
""",
        "Nest",
        "Nest[Bool]",
    ),
    "at exchanged arguments": (
        """\
family Turn[A : Type, B : Type] : Type
    constructor Done : Turn[A, B]
    constructor Next : A, Turn[B, A] -> Turn[A, B]
""",
        "Turn",
        "Turn[Bool, Unit]",
    ),
    "through another container": (
        """\
family Nest[A : Type] : Type
    constructor Flat : Nest[A]
    constructor Deeper : A, Other[A * A] -> Nest[A]

family Other[A : Type] : Type
    constructor Back : Nest[A] -> Other[A]
""",
        "Nest",
        "Nest[Bool]",
    ),
    "inside another's argument": (
        HOLD
        + """
family Nest[A : Type] : Type
    constructor Flat : Nest[A]
    constructor Deeper : Hold[Nest[A * A]] -> Nest[A]
""",
        "Nest",
        "Nest[Bool]",
    ),
    "beside a value of an empty type": (
        """\
family Once : Type
    constructor Only : Once
    constructor Again : Once, Fin 0 -> Once
""",
        "Once",
        "Once",
    ),
    "in a record of a sum": (
        """\
family Nest[A : Type] : Type
    constructor Flat : Nest[A]
    constructor Deeper : {inner : Bool + Nest[A * A]} -> Nest[A]
""",
        "Nest",
        "Nest[Bool]",
    ),
}

FINITE: dict[str, tuple[str, str, str, int]] = {
    "applied inside its own argument": (
        OPTION,
        "Option",
        "Option[Option[Option[Bool]]]",
        5,
    ),
    "applied by a family it holds": (
        OPTION
        + """
family Pair[A : Type] : Type
    constructor Both : Option[A], Option[Option[A]] -> Pair[A]
""",
        "Pair",
        "Pair[Bool]",
        12,
    ),
    "met inside a wider argument": (
        HOLD
        + """
family Wide[A : Type] : Type
    constructor Widened : Hold[(A * A) * (A * A)] -> Wide[A]
""",
        "Wide",
        "Hold[Wide[Bool]]",
        16,
    ),
    "named in an argument no field holds": (
        GHOST
        + """
family Nest[A : Type] : Type
    constructor Flat : A -> Nest[A]
    constructor Deeper : Ghost[Nest[A * A]] -> Nest[A]
""",
        "Nest",
        "Nest[Bool]",
        3,
    ),
}


def _module(declarations: str, type_: str) -> QiecModule:
    """The checked module declaring ``size``, which takes the type."""
    return compile_source(
        declarations
        + f"\ndefine size(x : {type_}) : Real !{{}} =\n    return 1.0\n"
        + "\ndefine probe() : Real !{} =\n    return 2.0\n"
    )


def _argument(module: QiecModule) -> TypeExpr:
    """The type ``size`` takes."""
    (found,) = [item for item in module.computations if item.name.endswith("size")]
    return found.parameters[0].type


def _applied(module: QiecModule, name: str) -> TypeApplication:
    """A declared family applied to its own parameters."""
    (family,) = [item for item in module.families if item.name.split(":")[-1] == name]
    return TypeApplication(
        constructor=family.type_constructor,
        arguments=tuple(TypeVariable(name=item.name) for item in family.parameters),
    )


def _recursive(module: QiecModule, name: str) -> bool:
    """What the criterion says of a declared family."""
    return enumerated_types(ModuleFamilies(module)).is_recursive(_applied(module, name))


@pytest.mark.parametrize("case", sorted(RECURSIVE))
def test_a_family_that_holds_itself_is_not_held_as_an_ordinal(case: str) -> None:
    declarations, name, type_ = RECURSIVE[case]
    module = _module(declarations, type_)
    assert _recursive(module, name)
    layout = module_layout(module)
    assert layout.alternatives(_argument(module)) is None
    assert layout.size(_argument(module)) is None
    families = ModuleFamilies(module)
    for read in (axis_size, axis_elements, axis_cardinality, abstract_alphabets):
        with pytest.raises(
            FiniteAxisError,
            match="the family is recursive, and its size is not computed",
        ):
            read(_argument(module), families)


@pytest.mark.parametrize("case", sorted(RECURSIVE))
def test_a_module_over_such_a_family_erases_and_runs(case: str) -> None:
    declarations, _, type_ = RECURSIVE[case]
    erased = erase_axes(_module(declarations, type_))
    assert run_named(erased, "probe", ()).value == 2.0


@pytest.mark.parametrize("case", sorted(RECURSIVE))
def test_the_declarations_alone_load(case: str) -> None:
    declarations, name, _ = RECURSIVE[case]
    assert _recursive(compile_source(declarations), name)


@pytest.mark.parametrize("case", sorted(FINITE))
def test_a_family_that_does_not_hold_itself_has_finite_instances(case: str) -> None:
    declarations, name, type_, size = FINITE[case]
    module = _module(declarations, type_)
    assert not _recursive(module, name)
    families = ModuleFamilies(module)
    axis = _argument(module)
    assert FiniteLayout(families).size(axis) == size
    assert axis_cardinality(axis, families) == size
    assert axis_size(axis, families) == IndexLiteral(value=size, sort=NAT)
    assert abstract_alphabets(axis, families) == ()
    elements = axis_elements(axis, families)
    assert len({element.label for element in elements}) == size
    for position, element in enumerate(elements):
        assert element_ordinal(axis, element.tree, families) == position
        assert element_at(axis, position, families) == element.tree


def test_the_elements_of_a_family_applied_to_itself_are_told_apart() -> None:
    module = _module(OPTION, "Option[Option[Bool]]")
    assert [
        element.label
        for element in axis_elements(_argument(module), ModuleFamilies(module))
    ] == ["None", "Some(None)", "Some(Some(false))", "Some(Some(true))"]


COLOR = """\
family Color : Type
    constructor red : Color
    constructor blue : Color
"""

SHELF = """\
family Shelf : Type
    constructor shelved : Real[Option[Option[Color]]] -> Shelf
"""

TOTAL = """\
define total(w : Real[Option[Option[Color]]]) : Real !{} =
    return sum over x : Option[Option[Color]]. w[x]
"""


@pytest.mark.parametrize("order", list(permutations((OPTION, COLOR, SHELF))))
def test_an_axis_may_be_named_by_a_family_applied_to_itself(
    order: tuple[str, ...],
) -> None:
    """The inner application is the one that holds the colors.

    A field indexes a tensor by the type, so the colors are lowered and
    registered before the shelf wherever they are declared.
    """
    module = compile_source("\n".join((*order, TOTAL)))
    weights = torch.tensor([1.0, 2.0, 4.0, 8.0], dtype=torch.float64)
    assert float(run_named(module, "total", (weights,)).value) == 15.0
    names = [
        item.name
        for item in registration_order(module.families, module.constructors)
        if item.name in ("red", "shelved")
    ]
    assert names == ["red", "shelved"]
    reordered = registration_order(
        module.families, tuple(reversed(module.constructors))
    )
    kept = [item.name for item in reordered]
    assert max(map(kept.index, ("None", "Some", "red", "blue"))) < kept.index("shelved")


def test_an_axis_holds_the_summands_of_a_sum() -> None:
    module = compile_source(
        """\
family Shelf : Type
    constructor shelved : Real[Color + Bool] -> Shelf

"""
        + COLOR
        + """
define total(w : Real[Color + Bool]) : Real !{} =
    return sum over x : Color + Bool. w[x]
"""
    )
    weights = torch.ones(4, dtype=torch.float64)
    assert float(run_named(module, "total", (weights,)).value) == 4.0


LARGER = {
    "at its own arguments": False,
    "at larger arguments": True,
    "at exchanged arguments": False,
    "through another container": True,
    "inside another's argument": True,
    "beside a value of an empty type": False,
    "in a record of a sum": True,
}
"""Which recursive families hold ever larger applications of themselves."""


@pytest.mark.parametrize("case", sorted(RECURSIVE))
def test_holding_itself_and_holding_larger_applications_are_two_questions(
    case: str,
) -> None:
    """A family may hold itself at finitely many arguments."""
    declarations, name, _ = RECURSIVE[case]
    module = compile_source(declarations)
    held = enumerated_types(ModuleFamilies(module))
    applied = _applied(module, name)
    assert held.is_recursive(applied)
    assert held.holds_ever_larger(applied) is LARGER[case]


@pytest.mark.parametrize("case", sorted(FINITE))
def test_a_family_that_does_not_hold_itself_holds_nothing_ever_larger(
    case: str,
) -> None:
    declarations, name, _, _ = FINITE[case]
    module = compile_source(declarations)
    held = enumerated_types(ModuleFamilies(module))
    assert not held.holds_ever_larger(_applied(module, name))
