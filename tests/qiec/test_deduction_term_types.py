"""Which families the witness check accepts as a deduction's term types.

A deduction's checked module lists a label for each constructor of its items
and of the data they hold. A field may hold an integer, a string, or a term:
an item or a value of a listed data type. These tests pin what is accepted
and each disagreement between the labels and the declarations that is refused.
"""

from __future__ import annotations

import re

import pytest

from quivers.qiec._deduction_terms import DeductionTerms
from quivers.qiec.checking import KernelError
from quivers.qiec.declarations import ConstructorDecl, FamilyDecl, FieldDef
from quivers.qiec.identifiers import ConstructorId, FamilyId
from quivers.qiec.kinds import TypeBinder
from quivers.qiec.types import INT, REAL, STRING, TypeApplication, TypeExpr

type Built = tuple[FamilyDecl, tuple[ConstructorDecl, ...]]

ITEM, MODE, OTHER = "G.Item", "G.Mode", "G.Other"


def _type(name: str) -> TypeApplication:
    """The type of a family without parameters."""
    family = FamilyDecl(
        id=FamilyId.derive(name), name=name, parameters=(), indices=(), constructors=()
    )
    return TypeApplication(constructor=family.type_constructor)


def _family(
    name: str,
    constructors: dict[str, tuple[TypeExpr, ...]],
    binding: str = "",
) -> Built:
    """A family with its constructors, one of which may bind a type.

    Parameters
    ----------
    name : str
        The family.
    constructors : dict[str, tuple[TypeExpr, ...]]
        The field types of each constructor.
    binding : str
        A constructor with a static binder of its own.

    Returns
    -------
    tuple
        The family and its constructors.
    """
    identity = FamilyId.derive(name)
    declared = tuple(
        ConstructorDecl(
            id=ConstructorId.declared(identity, constructor),
            family=identity,
            name=constructor,
            telescope=(TypeBinder(name="A"),) if constructor == binding else (),
            fields=tuple(
                FieldDef(name=f"arg{position}", type=type_)
                for position, type_ in enumerate(fields)
            ),
            result_indices=(),
        )
        for constructor, fields in constructors.items()
    )
    family = FamilyDecl(
        id=identity,
        name=name,
        parameters=(),
        indices=(),
        constructors=tuple(constructor.id for constructor in declared),
    )
    return family, declared


ITEMS = _family(ITEM, {"G.S": (), "G.fwd": (_type(MODE), _type(ITEM), INT, STRING)})
PLAIN_MODES: tuple[str, dict[str, tuple[TypeExpr, ...]]] = (
    MODE,
    {"G.Star": (), "G.Until": ()},
)
MODES = _family(MODE, {"G.Star": (), "G.Until": (_type(ITEM),)})


def _check(
    items: Built = ITEMS,
    modes: Built = MODES,
    labels: dict[str, str] | None = None,
    data: dict[str, TypeApplication] | None = None,
    owner: str = "G",
) -> None:
    """Check the labels of a deduction ``G`` with one data type.

    Parameters
    ----------
    items : tuple
        The item family.
    modes : tuple
        The data family.
    labels : dict[str, str] or None
        The constructor each label names; the matching ones by default.
    data : dict[str, TypeApplication] or None
        The type each data label is given; the matching one by default.
    owner : str
        The deduction the item constructors are to be named for.

    Raises
    ------
    KernelError
        If the labels and the declarations disagree.
    """
    declared = {item.name: item for item in (*items[1], *modes[1])}
    named = labels or {
        "S": "G.S",
        "fwd": "G.fwd",
        "Mode::Star": "G.Star",
        "Mode::Until": "G.Until",
    }
    typed = data or {
        label: _type(MODE) for label in named if label.startswith("Mode::")
    }
    terms = DeductionTerms(
        _type(ITEM),
        tuple((label, declared[name].id) for label, name in named.items()),
        tuple(typed.items()),
        {item.id: item for item in declared.values()},
        {family.id: family for family, _ in (items, modes)},
    )
    terms.validate(owner, items[0])


def test_items_and_data_may_hold_each_other() -> None:
    """Mutation caught: a field of an item refused in the data."""
    _check()


@pytest.mark.parametrize("type_", [REAL, _type(OTHER)], ids=["real", "unlisted"])
@pytest.mark.parametrize("holder", ["item", "data"])
def test_a_field_that_holds_no_term_is_refused(type_: TypeExpr, holder: str) -> None:
    """Mutation caught: any field type accepted."""
    item = _family(ITEM, {"G.S": (type_,), "G.fwd": ()})
    mode = _family(MODE, {"G.Star": (type_,), "G.Until": ()})
    with pytest.raises(KernelError, match="has a field of a type its terms do not"):
        _check(items=item) if holder == "item" else _check(modes=mode)


@pytest.mark.parametrize("holder", ["item", "data"])
def test_a_constructor_with_a_binder_of_its_own_is_refused(holder: str) -> None:
    """Mutation caught: the check of the telescope dropped."""
    item = _family(ITEM, {"G.S": (), "G.fwd": ()}, "G.fwd")
    mode = _family(MODE, {"G.Star": (), "G.Until": ()}, "G.Star")
    with pytest.raises(KernelError, match="binds or refines"):
        _check(items=item) if holder == "item" else _check(modes=mode)


@pytest.mark.parametrize("holder", ["item", "data"])
def test_a_constructor_that_refines_its_result_is_refused(holder: str) -> None:
    """Mutation caught: the check of the result's indices dropped."""
    family, (first, *others) = _family(
        *((ITEM, {"G.S": (), "G.fwd": ()}) if holder == "item" else PLAIN_MODES)
    )
    refined = family, (first.with_(result_indices=(INT,)), *others)
    with pytest.raises(KernelError, match="binds or refines"):
        _check(items=refined) if holder == "item" else _check(modes=refined)


@pytest.mark.parametrize("telescope", ["parameters", "indices"])
def test_a_data_type_that_is_no_full_application_is_refused(telescope: str) -> None:
    """A family with a parameter or an index, given at no argument.

    Mutation caught: the comparison of the arguments, or that of the
    indices, dropped.
    """
    family, constructors = _family(*PLAIN_MODES)
    binder = TypeBinder(name="A", refinable=telescope == "indices")
    bound = family.with_(
        parameters=(binder,) if telescope == "parameters" else (),
        indices=(binder,) if telescope == "indices" else (),
    )
    bare = TypeApplication(constructor=bound.type_constructor)
    with pytest.raises(KernelError, match="is not a constructor of its type"):
        _check(
            items=_family(ITEM, {"G.S": (), "G.fwd": ()}),
            modes=(bound, constructors),
            data={"Mode::Star": bare, "Mode::Until": bare},
        )


@pytest.mark.parametrize(
    "labels, data, owner, message",
    [
        (
            {"S": "G.S", "Mode::Star": "G.Star", "Mode::Until": "G.Until"},
            None,
            "G",
            "the deduction's item labels must be its whole family",
        ),
        (
            {"S": "G.S", "fwd": "G.fwd", "Mode::Star": "G.Star"},
            None,
            "G",
            "the deduction's data labels omit a constructor of",
        ),
        (None, None, "H", "invalid deduction item constructor 'S'"),
        (
            None,
            {"Mode::Star": _type(OTHER), "Mode::Until": _type(OTHER)},
            "G",
            "the data term 'Mode::Star' is not a constructor of its type",
        ),
    ],
    ids=["item unlabelled", "data unlabelled", "other owner", "other type"],
)
def test_labels_that_disagree_with_the_declarations_are_refused(
    labels: dict[str, str] | None,
    data: dict[str, TypeApplication] | None,
    owner: str,
    message: str,
) -> None:
    """The items hold no data, so no field is refused before the labels are.

    Mutation caught: the comparison with the declaration dropped.
    """
    plain = _family(ITEM, {"G.S": (), "G.fwd": ()})
    with pytest.raises(KernelError, match=re.escape(message)):
        _check(items=plain, labels=labels, data=data, owner=owner)


def test_an_item_family_of_another_type_is_refused() -> None:
    """Mutation caught: the item type taken without its family."""
    with pytest.raises(KernelError, match="invalid deduction item family"):
        _check(items=_family(OTHER, {"G.S": (), "G.fwd": ()}))
