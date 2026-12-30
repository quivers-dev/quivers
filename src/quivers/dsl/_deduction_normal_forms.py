"""Item slots of a deduction that hold normal forms: how they are read and computed.

An item constructor that states ``[terms=normalized]`` replaces every term
entering its slots by its normal form under the oriented equations of the
term's syntax (`quivers.qiec._slot_normal_forms`). `attach_normal_forms`
states that in the deduction's rule presentation: the labels of the
normalizing constructors, and for each syntax sort their slots reach, the
computation the syntax generates to normalize its terms
(``Sig.S.normalize``).

A slot is read through its type. A sort of a syntax that generates a
normalizer is normalized whole, since the normalizer of a sort normalizes
every subterm of every other sort; any other data type is read through its
constructors' fields. A slot is refused, at its constructor, when it
reaches a sort whose syntax states equations and generates no normalizer.
So is a deduction with a schematic rule, whose instances are found by
unification, which does not compute normal forms; and one whose structural
laws rewrite terms of a normalized sort, since a law may relate a normal
form to a term that is not one.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE
from quivers.dsl.ast_nodes import DeductionDecl, DeductionItemConstructor
from quivers.dsl.compiler._deduction_presentation import DeductionPresentationError
from quivers.dsl.deduction_data import NORMALIZED, TERMS_OPTION, term_reading
from quivers.qiec._models import QiecModel
from quivers.qiec._slot_normal_forms import SlotNormalForms
from quivers.qiec.identifiers import ComputationId, FamilyId
from quivers.qiec.rules import schematic_variables
from quivers.qiec.types import IndexConstructor, IndexTerm

if TYPE_CHECKING:
    from quivers.dsl.deduction_elaboration import _DataType, _System
    from quivers.dsl.qiec_lowering import _Elaborator


class SortNormalizer(QiecModel):
    """How the terms of one syntax sort reach their normal forms.

    Parameters
    ----------
    syntax : str
        The syntax the sort belongs to.
    computation : ComputationId or None
        The syntax's generated normalizer of the sort, or None when it
        generates none.
    refusal : str
        Why a syntax that states equations generates no normalizer; empty
        for a syntax with a normalizer or with no equations.
    """

    syntax: str
    computation: ComputationId | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )
    refusal: str = ""


def _normalizing(declaration: DeductionDecl) -> tuple[DeductionItemConstructor, ...]:
    """The item constructors that state ``terms=normalized``.

    Parameters
    ----------
    declaration : DeductionDecl
        The deduction, its item constructors checked.

    Returns
    -------
    tuple[DeductionItemConstructor, ...]
        The constructors, in declaration order.
    """
    return tuple(
        constructor
        for constructor in declaration.item_constructors
        if term_reading(constructor) == NORMALIZED
    )


def reads_normal_forms(declaration: DeductionDecl) -> bool:
    """Whether a slot of a deduction reads its terms by normal form.

    Parameters
    ----------
    declaration : DeductionDecl
        The deduction, its item constructors checked.

    Returns
    -------
    bool
        ``True`` when an item constructor states ``terms=normalized``.
    """
    return bool(_normalizing(declaration))


def _family(data: _DataType) -> FamilyId:
    """The family of a data type.

    Parameters
    ----------
    data : _DataType
        The data type, which has a constructor since a slot holds it.

    Returns
    -------
    FamilyId
        The family its constructors belong to.
    """
    _, constructor = data.constructors[0]
    return constructor.family


def _sort_normalizers(elaborator: _Elaborator) -> Mapping[str, SortNormalizer]:
    """How the terms of each syntax sort of a module reach their normal forms.

    Parameters
    ----------
    elaborator : _Elaborator
        The module builder, its syntax families declared.

    Returns
    -------
    Mapping[str, SortNormalizer]
        Each sort's record, by the name of the sort's family.
    """
    found: dict[str, SortNormalizer] = {}
    for structural in elaborator._structural_signatures.values():
        operations = structural.operations
        if operations is None:
            continue
        for sort in operations.sorts:
            found[operations.type_of(sort).constructor.name] = SortNormalizer(
                syntax=structural.declaration.name,
                computation=None
                if structural.normalizer is None
                else operations.identity(operations.op(sort, "normalize")),
                refusal=structural.normalizer_refusal,
            )
    return found


def attach_normal_forms(elaborator: _Elaborator, system: _System) -> None:
    """State in a deduction's presentation which of its slots normalize.

    Parameters
    ----------
    elaborator : _Elaborator
        The module builder.
    system : _System
        The deduction, its item family declared; its presentation is
        replaced when a slot reads its terms by normal form.

    Raises
    ------
    QiecDiagnosticError
        If a normalized slot reaches a sort with no normalizer, a rule of
        the deduction is schematic, or a structural law rewrites terms of
        a normalized sort.
    """
    if not reads_normal_forms(system.decl):
        return
    presented = system.presentation_cell[0]
    assert presented is not None
    try:
        normal_forms = slot_normal_forms(system, _sort_normalizers(elaborator))
    except DeductionPresentationError as refusal:
        elaborator._fail(refusal, str(refusal), code="qiec-program")
    system.presentation_cell[0] = presented.with_(
        presentation=presented.presentation.with_(normal_forms=normal_forms)
    )


def slot_normal_forms(
    system: _System, sorts: Mapping[str, SortNormalizer]
) -> SlotNormalForms:
    """The normalized slots of a deduction and the normalizers they read.

    Parameters
    ----------
    system : _System
        The deduction, its item family declared.
    sorts : Mapping[str, SortNormalizer]
        How each syntax sort's terms normalize, by its family's name.

    Returns
    -------
    SlotNormalForms
        The labels of the constructors that state ``terms=normalized`` and
        the normalizers their slots reach; empty when none states it.

    Raises
    ------
    DeductionPresentationError
        If a normalized constructor reaches a sort whose syntax generates
        no normalizer, a rule of the deduction is schematic, or a
        structural law rewrites terms of a normalized sort.
    """
    normalized = _normalizing(system.decl)
    if not normalized:
        return SlotNormalForms()
    presented = system.presentation_cell[0]
    assert presented is not None
    presentation = presented.presentation
    first = normalized[0]
    schematic = next(
        (rule for rule in presentation.rules if schematic_variables(rule)), None
    )
    if schematic is not None:
        raise DeductionPresentationError(
            f"item constructor {first.name!r} states "
            f"`{TERMS_OPTION}={NORMALIZED}`, and rule {schematic.name!r} concludes "
            "a term its premises do not bind, whose instances the search finds by "
            "unification; unification does not compute normal forms, so read the "
            f"slot `[{TERMS_OPTION}=built]` or bind the term in a premise",
            first.line,
            first.col,
        )
    found: dict[FamilyId, ComputationId] = {}
    for constructor in normalized:
        found.update(_reached(system, constructor, sorts))
    for operation in presentation.laws.operations:
        label = _rewritten(system, operation.template, frozenset(found))
        if label is not None:
            raise DeductionPresentationError(
                f"item constructor {first.name!r} states "
                f"`{TERMS_OPTION}={NORMALIZED}`, and the deduction's structural "
                f"laws rewrite terms built by {label!r}, whose sort the slot "
                "normalizes; a law may relate a normal form to a term that is not "
                "one, so state the law as an oriented equation of the syntax, or "
                f"read the slot `[{TERMS_OPTION}=built]`",
                first.line,
                first.col,
            )
    return SlotNormalForms(
        normalized=tuple(constructor.name for constructor in normalized),
        normalizers=tuple(sorted(found.items(), key=lambda entry: str(entry[0]))),
    )


def _rewritten(
    system: _System, template: IndexTerm, normalized: frozenset[FamilyId]
) -> str | None:
    """A constructor of a normalized sort in a law's template, if it has one.

    Parameters
    ----------
    system : _System
        The deduction.
    template : IndexTerm
        The template of an operation the deduction's laws relate.
    normalized : frozenset of FamilyId
        The syntax sorts whose terms are normalized.

    Returns
    -------
    str or None
        The constructor's label, or ``None`` when the template builds no
        term of these sorts.
    """
    pending = [template]
    while pending:
        term = pending.pop()
        if not isinstance(term, IndexConstructor):
            continue
        if (
            term.name in system.data_labels
            and system.constructor_decl(term.name).family in normalized
        ):
            return term.name
        pending.extend(term.arguments)
    return None


def _reached(
    system: _System,
    constructor: DeductionItemConstructor,
    sorts: Mapping[str, SortNormalizer],
) -> dict[FamilyId, ComputationId]:
    """The normalizers one normalized constructor's slots reach.

    Parameters
    ----------
    system : _System
        The deduction.
    constructor : DeductionItemConstructor
        The constructor, where a refusal is located. Its item slots are
        read by the constructors of the items they hold.
    sorts : Mapping[str, SortNormalizer]
        How each syntax sort's terms normalize, by its family's name.

    Returns
    -------
    dict[FamilyId, ComputationId]
        Each syntax sort reached, with its normalizer.

    Raises
    ------
    DeductionPresentationError
        If a reached sort's syntax states equations and generates no
        normalizer.
    """
    reached: dict[FamilyId, ComputationId] = {}
    pending = list(system.field_types(constructor.name))
    seen: set[str] = set()
    while pending:
        data = system.data_of(pending.pop())
        if data is None or data.key in seen:
            continue
        seen.add(data.key)
        sort = sorts.get(data.type.constructor.name)
        if sort is not None and sort.computation is not None:
            reached[_family(data)] = sort.computation
            continue
        if sort is not None and sort.refusal:
            raise DeductionPresentationError(
                f"item constructor {constructor.name!r} states "
                f"`{TERMS_OPTION}={NORMALIZED}`, and syntax {sort.syntax!r} "
                f"generates no normalizer for {data.key}: {sort.refusal}; read the "
                f"slot `[{TERMS_OPTION}=built]`",
                constructor.line,
                constructor.col,
            )
        for _, fields in data.fields:
            pending.extend(fields)
    return reached


__all__ = [
    "SortNormalizer",
    "attach_normal_forms",
    "reads_normal_forms",
    "slot_normal_forms",
]
