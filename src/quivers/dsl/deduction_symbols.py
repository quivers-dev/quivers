"""The symbols a deduction provides to the modules that use it.

A deduction, or the signature a module parameter's deduction extends, is
used from outside through its item family, the family of each sort it
declares, and their constructors (`deduction_signature_symbols`). A sort is a family
of the deduction declaring it, so one sort of a signature is a different
family in each extension. The slot sorts stated here name the sorts by an
owner standing for whichever deduction is meant (`ABSTRACT_OWNER`), so the
slots of a signature and of a deduction extending it compare as text, and
`owned_types` gives them the names of one deduction.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from types import MappingProxyType

import didactic.api as dx

from quivers.dsl.ast_nodes import (
    ITEM_SORT,
    DeductionDecl,
    QiecTypeExpr,
    QiecTypeName,
)
from quivers.dsl.deduction_data import slot_key, substituted_type
from quivers.dsl.deduction_reification import (
    data_sort,
    open_atoms,
    slot_classes,
    sort_data_key,
    sort_tables,
)
from quivers.qiec.names import MEMBER_SEPARATOR, member_name, source_spelling

ABSTRACT_OWNER = "$deduction"
"""The name used for the deduction when comparing slot types across extensions.

Two extensions can name the same sort in a signature. Replacing each
deduction's name with this constant lets the checker compare the two
references before it resolves the sort in a particular extension.
"""


class DeductionSymbol(dx.Model):
    """One constructor of a deduction's items or of a sort it declares.

    Attributes
    ----------
    name : str
        The atom, binder or constructor it is named by.
    sorts : tuple[str, ...]
        Per slot, ``"int"`` (a chart position or an integer), ``"item"``, a
        data sort whose type names declared sorts by `ABSTRACT_OWNER`, or an
        open class (``slotN``) of a signature.
    open : bool
        Whether a signature's rules never mention the atom, so its arity and
        slot sorts are each extension's to fix and generic code requires
        what its uses fix (`quivers.dsl.modules.generic_uses`); ``sorts``
        is then empty.
    result : str
        The sort it builds, ``Item`` or a declared one.
    """

    name: str
    sorts: tuple[str, ...] = ()
    open: bool = False
    result: str = ITEM_SORT


class DeductionSymbols(dx.Model):
    """The constructors of a deduction or signature, and its declared sorts.

    Attributes
    ----------
    symbols : tuple[DeductionSymbol, ...]
        The constructors of the items, then those of each declared sort.
    sorts : tuple[str, ...]
        The declared sorts, in order, ``Item`` not among them.
    """

    symbols: tuple[DeductionSymbol, ...] = ()
    sorts: tuple[str, ...] = ()

    def slots(self) -> Mapping[str, tuple[str, ...]]:
        """The slot sorts of each constructor.

        Returns
        -------
        Mapping[str, tuple[str, ...]]
            The sorts by constructor, empty for an open atom.
        """
        return MappingProxyType({symbol.name: symbol.sorts for symbol in self.symbols})


def abstract_sort(sort: str) -> str:
    """The slot sort of a slot of a declared sort.

    Parameters
    ----------
    sort : str
        A declared sort, ``Mode``.

    Returns
    -------
    str
        The data sort naming it by `ABSTRACT_OWNER`.
    """
    return data_sort(member_name(ABSTRACT_OWNER, sort))


def _abstract_type(deduction: DeductionDecl, type_: QiecTypeExpr) -> QiecTypeExpr:
    """A slot's type, its declared sorts named by `ABSTRACT_OWNER`."""
    return substituted_type(
        type_,
        {
            sort.family: QiecTypeName(name=member_name(ABSTRACT_OWNER, sort.name))
            for sort in deduction.declared_sorts
        },
    )


def deduction_signature_symbols(
    deduction: DeductionDecl, *, signature: bool
) -> DeductionSymbols:
    """The constructors of a deduction or a deduction signature, by sort.

    Parameters
    ----------
    deduction : DeductionDecl
        The deduction, or a signature read as a deduction with no lexicon,
        composed and its data described.
    signature : bool
        Whether it is a signature, whose rules may leave a slot or an atom
        open (`slot_classes`, `open_atoms`).

    Returns
    -------
    DeductionSymbols
        The constructors and the declared sorts.
    """
    where = (deduction.line, deduction.col)
    renamed = {
        data_sort(data.key): data_sort(
            slot_key(_abstract_type(deduction, data.type), where)
        )
        for data in deduction.data
    }
    tables = sort_tables(deduction)
    if signature:
        tables[ITEM_SORT] = slot_classes(deduction)
    free = open_atoms(deduction) if signature else frozenset()
    return DeductionSymbols(
        symbols=tuple(
            DeductionSymbol(name=symbol, open=True)
            if symbol in free
            else DeductionSymbol(
                name=symbol,
                sorts=tuple(renamed.get(slot, slot) for slot in slots),
                result=result,
            )
            for result, table in tables.items()
            for symbol, slots in table.items()
        ),
        sorts=tuple(sort.name for sort in deduction.declared_sorts),
    )


def owned_types(
    deduction: DeductionDecl, family: Callable[[str], str]
) -> dict[str, QiecTypeExpr]:
    """The type of each data sort of a deduction's slots, for one owner.

    Parameters
    ----------
    deduction : DeductionDecl
        The deduction or signature, composed and its data described.
    family : Callable[[str], str]
        The owner's family of a declared sort, by the sort.

    Returns
    -------
    dict[str, QiecTypeExpr]
        By the data key a `DeductionSymbol` spells a slot with and by the
        deduction's own key, the type with the owner's families.
    """
    where = (deduction.line, deduction.col)
    families = {
        sort.family: QiecTypeName(name=family(sort.name))
        for sort in deduction.declared_sorts
    }
    types: dict[str, QiecTypeExpr] = {}
    for data in deduction.data:
        owned = substituted_type(data.type, families)
        types[data.key] = owned
        types[slot_key(_abstract_type(deduction, data.type), where)] = owned
    return types


def shown_sort(sort: str, owner: str = "") -> str:
    """A slot sort as a reader writes the type it holds.

    Parameters
    ----------
    sort : str
        A slot sort of a `DeductionSymbol`.
    owner : str
        The deduction to name declared sorts below; they stand alone when
        it is empty.

    Returns
    -------
    str
        ``Mode``, or ``D.Mode`` for the owner ``D``, in place of the
        abstract name; a sort holding no data is returned as given.
    """
    key = sort_data_key(sort)
    if key is None:
        return sort
    prefix = owner + MEMBER_SEPARATOR if owner else ""
    return source_spelling(key.replace(ABSTRACT_OWNER + MEMBER_SEPARATOR, prefix))


__all__ = [
    "ABSTRACT_OWNER",
    "DeductionSymbol",
    "DeductionSymbols",
    "abstract_sort",
    "deduction_signature_symbols",
    "owned_types",
    "shown_sort",
]
