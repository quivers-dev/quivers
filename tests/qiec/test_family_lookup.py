"""A registry finds a type's family by its constructor's identity, without a scan.

A type application names its family through its type constructor. The
registry keeps the families it registers under that constructor's identity,
and a family derives its type constructor once, so a lookup costs neither a
pass over every family nor a fresh identity derivation per family.
"""

from __future__ import annotations

from _collections_abc import dict_values
from collections.abc import Iterator

import pytest

from quivers.dsl.patterns.structures import _family_of
from quivers.qiec.checking import KernelError, KernelRegistry
from quivers.qiec.declarations import FamilyDecl
from quivers.qiec.identifiers import FamilyId, TypeId
from quivers.qiec.types import TypeApplication, TypeConstructorRef


def _family(name: str) -> FamilyDecl:
    """A family with no parameters, indices or constructors.

    Parameters
    ----------
    name : str
        Its name, from which its identity derives.

    Returns
    -------
    FamilyDecl
        The family.
    """
    return FamilyDecl(
        id=FamilyId.derive("family", name),
        name=name,
        parameters=(),
        indices=(),
        constructors=(),
    )


class _CountedFamilies(dict[FamilyId, FamilyDecl]):
    """A family table that counts the passes made over it."""

    passes = 0

    def values(self) -> dict_values[FamilyId, FamilyDecl]:
        """Count a pass over the families and return their view.

        Returns
        -------
        dict_values[FamilyId, FamilyDecl]
            The families.
        """
        self.passes += 1
        return super().values()

    def __iter__(self) -> Iterator[FamilyId]:
        """Count a pass over the identities and return their iterator.

        Returns
        -------
        Iterator[FamilyId]
            The identities.
        """
        self.passes += 1
        return super().__iter__()


def _registry(count: int) -> tuple[KernelRegistry, tuple[FamilyDecl, ...]]:
    """A registry of ``count`` registered families, its table counting passes.

    Parameters
    ----------
    count : int
        How many families.

    Returns
    -------
    tuple of KernelRegistry and tuple of FamilyDecl
        The registry and its families, in registration order.
    """
    registry = KernelRegistry(families=_CountedFamilies())
    families = tuple(_family(f"F{index}") for index in range(count))
    for family in families:
        registry.register_family(family)
    return registry, families


def _counting_derivations(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record every type identity derived from now on.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        The fixture that restores `TypeId.derive`.

    Returns
    -------
    list[str]
        Grows by one entry per derivation.
    """
    derived: list[str] = []
    original = TypeId.derive.__func__

    def derive(cls: type[TypeId], *parts: str) -> TypeId:
        derived.append("/".join(parts))
        return original(cls, *parts)

    monkeypatch.setattr(TypeId, "derive", classmethod(derive))
    return derived


def test_a_family_derives_its_type_constructor_once() -> None:
    family = _family("Once")
    assert family.type_constructor is family.type_constructor
    assert family.type_constructor.id == TypeId.derive("family", str(family.id))
    renamed = family.with_(name="Twice")
    assert renamed.type_constructor.name == "Twice"
    assert family.type_constructor.name == "Once"


def test_each_family_is_found_by_its_application(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry, families = _registry(40)
    table = registry.families
    assert isinstance(table, _CountedFamilies)
    registry.family_by_type_id(families[0].type_constructor.id)
    passes = table.passes
    derived = _counting_derivations(monkeypatch)
    for family in families:
        application = TypeApplication(constructor=family.type_constructor, arguments=())
        assert registry.family_for_type(application) is family
        assert _family_of(application, registry) is family
        assert registry.family_by_type_id(family.type_constructor.id) is family
    assert derived == []
    assert table.passes == passes


def test_a_family_registered_after_a_lookup_is_found() -> None:
    registry, families = _registry(3)
    first = TypeApplication(constructor=families[0].type_constructor, arguments=())
    assert registry.family_for_type(first) is families[0]
    late = _family("Late")
    registry.register_family(late)
    application = TypeApplication(constructor=late.type_constructor, arguments=())
    assert registry.family_for_type(application) is late
    assert _family_of(application, registry) is late


def test_a_constructor_no_family_introduces_is_refused() -> None:
    registry, _ = _registry(3)
    stranger = TypeConstructorRef(
        id=TypeId.derive("family", "stranger"), name="Stranger", telescope=()
    )
    registry._record_type_constructor(stranger)
    application = TypeApplication(constructor=stranger, arguments=())
    assert registry.family_by_type_id(stranger.id) is None
    assert _family_of(application, registry) is None
    with pytest.raises(KernelError, match="unknown indexed family type 'Stranger'"):
        registry.family_for_type(application)

