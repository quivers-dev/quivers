"""The fold over a deduction's items with the cases of one signature.

A signature ``S`` that derives ``Fold`` gives each deduction ``D`` extending
it ``D.Item.fold``, with a case for each constructor of ``D``. Generic code
over ``K : Deduction extends S`` cannot call it, since its cases differ with
the deduction. ``D.Item.fold.S`` has the cases ``S`` fixes and one more::

    D.Item.fold.S[R](case_1, ..., case_n, other, x) : R

There is one case per constructor of ``S`` whose slots ``S`` fixes, atoms
first and then binders, item constructors and the bound variable, each a
function of the constructor's fields with an ``Item`` field replaced by its
fold, as in ``D.Item.fold``. ``other : D.Item -> R`` takes any other item
whole: a constructor an extension adds, and an atom whose slots ``S`` leaves
to its extensions. The type names ``S`` alone, so it is the same at a
parameter, where the fold is a postulate, and at each deduction, where
`bound_fold` defines it.
"""

from __future__ import annotations

from collections.abc import Mapping

import didactic.api as dx

from quivers.dsl.ast_nodes import (
    TEXT_FIELD,
    DeductionCore,
    DeductionDecl,
    DeductionExtension,
    DerivingClass,
    Module,
    QiecComputationDecl,
    QiecFunctionType,
    QiecProductType,
    QiecTypeExpr,
    QiecTypeName,
    QiecValueParameter,
    TypeName,
)
from quivers.dsl.deduction_reification import (
    ReificationError,
    _parse_statements,
    _Spelling,
    is_fixed_sort,
    open_atoms,
    slot_classes,
    sort_data_key,
)
from quivers.qiec.names import (
    MEMBER_SEPARATOR,
    local_segment,
    member_name,
    source_spelling,
)

FOLD_CLASS = "Fold"
"""The library class whose instance a signature's fold belongs to."""

FOLD_MEMBER = "fold"
"""The member the class derives."""

PROBE_SUFFIX = "#items"
"""What names a signature composed alone: a deduction no source can write."""

CARRIER = "R"
"""The static binder of a fold's result type."""


class FoldCase(dx.Model):
    """One case of a signature's fold: a constructor and its slots.

    Parameters
    ----------
    symbol
        The constructor's symbol.
    sorts
        The sort of each slot: ``"int"``, ``"item"``, or a data sort.
    """

    symbol: str
    sorts: tuple[str, ...] = ()


def has_fold(deriving: tuple[DerivingClass, ...]) -> bool:
    """Whether a signature derives a fold for its items.

    Parameters
    ----------
    deriving : tuple[DerivingClass, ...]
        The classes it derives.

    Returns
    -------
    bool
        Whether `FOLD_CLASS` is among the classes it derives.
    """
    return any(item.name == FOLD_CLASS for item in deriving)


def fold_name(family: str, signature: str) -> str:
    """The name of the fold over an item family with a signature's cases.

    Parameters
    ----------
    family : str
        The item family.
    signature : str
        The signature.

    Returns
    -------
    str
        ``D.Item.fold.S``, ``S`` by its local name.
    """
    return member_name(family, FOLD_MEMBER, local_segment(signature))


def fold_cases(composed: DeductionDecl) -> tuple[FoldCase, ...]:
    """The cases of a signature's fold.

    Parameters
    ----------
    composed : DeductionDecl
        The signature as a deduction extending it alone, composed and with
        its data described.

    Returns
    -------
    tuple[FoldCase, ...]
        One per constructor whose every slot the signature fixes.
    """
    free = open_atoms(composed)
    return tuple(
        FoldCase(symbol=symbol, sorts=sorts)
        for symbol, sorts in slot_classes(composed).items()
        if symbol not in free and all(map(is_fixed_sort, sorts))
    )


def fold_parameters(
    cases: tuple[FoldCase, ...], item: QiecTypeExpr, types: Mapping[str, QiecTypeExpr]
) -> tuple[QiecValueParameter, ...]:
    """The parameters of a signature's fold, over the binder ``R``.

    Parameters
    ----------
    cases : tuple[FoldCase, ...]
        Its cases.
    item : QiecTypeExpr
        The type of the items folded.
    types : Mapping[str, QiecTypeExpr]
        The data types of the signature by key.

    Returns
    -------
    tuple[QiecValueParameter, ...]
        A function per case, ``other``, and the item ``x``.
    """
    carrier = QiecTypeName(name=CARRIER)

    def field(sort: str) -> QiecTypeExpr:
        """The type a case takes a slot at."""
        if sort == "item":
            return carrier
        key = sort_data_key(sort)
        if key is None:
            return QiecTypeName(name="Int")
        return QiecTypeName(name=TEXT_FIELD) if key == TEXT_FIELD else types[key]

    def fields(sorts: tuple[str, ...]) -> QiecTypeExpr:
        """The type of a case's argument: a constructor's fields together."""
        if not sorts:
            return QiecTypeName(name="Unit")
        if len(sorts) == 1:
            return field(sorts[0])
        return QiecProductType(components=tuple(map(field, sorts)))

    return (
        *(
            QiecValueParameter(
                name=f"algebra{index}",
                type_expr=QiecFunctionType(
                    parameter=fields(case.sorts), result=carrier
                ),
            )
            for index, case in enumerate(cases)
        ),
        QiecValueParameter(
            name="other", type_expr=QiecFunctionType(parameter=item, result=carrier)
        ),
        QiecValueParameter(name="x", type_expr=item),
    )


def fold_definition(
    name: str,
    deduction: DeductionDecl,
    cases: tuple[FoldCase, ...],
    types: Mapping[str, QiecTypeExpr],
) -> QiecComputationDecl:
    """Define a signature's fold over a deduction's items.

    Parameters
    ----------
    name : str
        The fold's name.
    deduction : DeductionDecl
        The composed deduction.
    cases : tuple[FoldCase, ...]
        The signature's cases.
    types : Mapping[str, QiecTypeExpr]
        The signature's data types by key.

    Returns
    -------
    QiecComputationDecl
        The definition, located at the deduction.
    """
    spelling = _Spelling()
    item = member_name(deduction.name, "Item")
    parameters = fold_parameters(cases, QiecTypeName(name=item), types)
    names = [parameter.name for parameter in parameters]
    algebra = ", ".join(names[:-1])
    recursion = spelling(name)
    lines = [
        f"define __fold[{CARRIER} : Type]("
        + ", ".join(f"{parameter} : Unit" for parameter in names)
        + f") : {CARRIER} !{{}} =",
        f"    case {names[-1]}",
    ]
    for index, case in enumerate(cases):
        fields = [f"a{position}" for position in range(len(case.sorts))]
        pattern = f"({', '.join(fields)})" if fields else ""
        constructor = spelling(member_name(deduction.name, case.symbol))
        lines.append(f"        {constructor}{pattern} =>")
        images: list[str] = []
        for field, sort in zip(fields, case.sorts, strict=True):
            if sort != "item":
                images.append(field)
                continue
            lines.append(
                f"            let r{field} <- "
                f"{recursion}[{CARRIER}]({algebra}, {field})"
            )
            images.append(f"r{field}")
        value = f"({', '.join(images)})" if len(images) > 1 else (*images, "unit")[0]
        lines.append(f"            {names[index]}({value})")
    lines += ["        _ =>", f"            other({names[-1]})"]
    (statement,) = _parse_statements(
        "\n".join(lines) + "\n", deduction.line, deduction.col, spelling
    )
    assert isinstance(statement, QiecComputationDecl)
    return statement.with_(name=name, parameters=parameters)


def written_folds(module: Module) -> frozenset[str]:
    """The names a module writes that may name a signature's fold.

    Parameters
    ----------
    module : Module
        A flat module.

    Returns
    -------
    frozenset[str]
        Every string of its syntax with the member ``Item.fold`` and one
        segment below it.
    """
    marker = MEMBER_SEPARATOR.join(("", "Item", FOLD_MEMBER, ""))
    found: set[str] = set()
    pending: list[_Field] = [module]
    # Each visited value is kept alive, so a later one cannot reuse its id.
    seen: dict[int, _Field] = {}
    while pending:
        value = pending.pop()
        if isinstance(value, str):
            if marker in value:
                found.add(value)
        elif isinstance(value, tuple):
            pending.extend(value)
        elif isinstance(value, dx.Model) and id(value) not in seen:
            seen[id(value)] = value
            pending.extend(getattr(value, name) for name in type(value).__field_specs__)
    return frozenset(found)


type _Field = dx.Model | str | int | float | bool | None | tuple[_Field, ...]
"""A field value of a syntax node, as `written_folds` walks it."""


def signature_folds(
    deduction: DeductionDecl, written: frozenset[str]
) -> dict[str, DeductionCore]:
    """The folds of a deduction's items that a module writes.

    Parameters
    ----------
    deduction : DeductionDecl
        A composed deduction, with the signatures it extends.
    written : frozenset[str]
        The names the module writes (`written_folds`).

    Returns
    -------
    dict[str, DeductionCore]
        Each written fold's signature, by the fold's name.

    Raises
    ------
    ReificationError
        If a written fold names two signatures of one local name.
    """
    found: dict[str, DeductionCore] = {}
    for core in deduction.cores:
        name = fold_name(member_name(deduction.name, "Item"), core.name)
        if name not in written or not has_fold(core.deriving):
            continue
        if name in found:
            raise ReificationError(
                f"{source_spelling(name)} names the fold of deduction signature "
                f"{source_spelling(found[name].name)} and of "
                f"{source_spelling(core.name)}, both of "
                f"which {source_spelling(deduction.name)} extends; a signature's "
                "fold is written with its local name, so the two need different "
                "ones",
                deduction.line,
                deduction.col,
            )
        found[name] = core
    return found


def signature_probe(signature: str) -> DeductionDecl:
    """A signature as a deduction extending it alone.

    Parameters
    ----------
    signature : str
        The signature.

    Returns
    -------
    DeductionDecl
        The deduction, whose name no source can write.
    """
    return DeductionDecl(
        name=signature + PROBE_SUFFIX,
        domain=TypeName(name=signature),
        codomain=TypeName(name=signature),
        extends=(DeductionExtension(name=signature),),
    )


__all__ = [
    "FoldCase",
    "fold_cases",
    "fold_definition",
    "fold_name",
    "fold_parameters",
    "has_fold",
    "signature_folds",
    "signature_probe",
    "written_folds",
]
