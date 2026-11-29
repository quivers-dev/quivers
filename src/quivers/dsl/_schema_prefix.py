"""Source ownership for one finite chart prefix interpretation."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

from quivers.dsl.ast_nodes import OptionCall, OptionEntry, OptionName
from quivers.stochastic.categories import (
    AtomicCategory,
    Category,
    ModalCategory,
    ProductCategory,
    SlashCategory,
    UnitCategory,
)

if TYPE_CHECKING:
    from quivers.stochastic._rule_system import RuleSystem
    from quivers.stochastic.categories import CategorySystem


@dataclass(frozen=True)
class _SchemaPrefix:
    """The two uniquely grounded schema rules and the scoped source request."""

    application: str
    elimination: str
    prefix: str
    instance: str
    handler: str
    initial: bool


def _schema_prefix_option(option: OptionEntry) -> bool:
    """Recognize the finite schema form of the existing pre-fold option.

    Parameters
    ----------
    option
        One option of the deduction's authored interpretation.

    Returns
    -------
    bool
        Whether this is the five-coordinate modal selection. A lexical
        rule named diamond can still use the ordinary three coordinates.
    """
    value = option.value
    return (
        option.key == "pre_fold"
        and isinstance(value, OptionCall)
        and value.func == "diamond"
        and len(value.args) == 5
    )


def _plain_category(category: Category) -> bool:
    """Check that a concrete payload uses only plain category constructors.

    Parameters
    ----------
    category
        A grounded category beneath the selected modality.

    Returns
    -------
    bool
        Whether it contains no modal category.
    """
    if isinstance(category, SlashCategory):
        return _plain_category(category.result) and _plain_category(category.argument)
    if isinstance(category, ProductCategory):
        return _plain_category(category.left) and _plain_category(category.right)
    return isinstance(category, AtomicCategory | UnitCategory)


def _ground_schema_prefix(
    option: OptionEntry,
    categories: CategorySystem,
    pieces: tuple[tuple[str, RuleSystem], ...],
    rules: RuleSystem,
) -> _SchemaPrefix:
    """Bind the selected prefix before coalescing equal ground rule tuples.

    Parameters
    ----------
    option
        The source's explicit prefix selection.
    categories
        The original parser's finite category inventory.
    pieces
        The instantiated rule systems by original schema occurrence.
    rules
        The parser's ordinary merged rule system.

    Returns
    -------
    _SchemaPrefix
        The exact checked grounding and lexical scope selection.

    Raises
    ------
    ValueError
        If the required rule shapes, source owners, or options are invalid.
    """
    selection = option.value
    if (
        not isinstance(selection, OptionCall)
        or selection.func != "diamond"
        or len(selection.args) != 5
        or not all(isinstance(item, OptionName) for item in selection.args)
    ):
        raise ValueError(
            "expected pre_fold=diamond(result, argument, instance, handler, initial)"
        )
    result, argument, instance, handler, initial = (
        item.value for item in selection.args if isinstance(item, OptionName)
    )
    if initial not in ("true", "false"):
        raise ValueError("a prefix scope needs a literal Boolean initial state")
    modality = "◇"
    x, y = AtomicCategory(name=result), AtomicCategory(name=argument)
    function = SlashCategory(result=x, argument=y, direction="/")
    lifted_x, lifted_y, lifted_function = (
        ModalCategory(modality=modality, inner=item) for item in (x, y, function)
    )
    if any(item not in categories for item in (x, lifted_x, lifted_y, lifted_function)):
        raise ValueError(
            "prefix scope needs its exact modal categories in the parser inventory"
        )
    output, left, right = (
        categories.index(item) for item in (lifted_x, lifted_function, lifted_y)
    )
    application = (output, left, right)
    elimination = (categories.index(x), output)
    application_owners = tuple(
        name
        for name, piece in pieces
        for row in piece.binary_rules
        if row == application
    )
    elimination_owners = tuple(
        name
        for name, piece in pieces
        for row in piece.unary_rules
        if row == elimination
    )
    if application_owners != ("modal_application",) or elimination_owners != (
        "modal_elimination",
    ):
        raise ValueError(
            "the selected modal application and elimination need unique original schema owners"
        )
    counts = Counter(row for _, piece in pieces for row in piece.unary_rules)
    for (parent, child), count in counts.items():
        out, inp = categories[parent], categories[child]
        if (
            isinstance(out, ModalCategory)
            and isinstance(inp, ModalCategory)
            and out.modality == inp.modality == modality
            and _plain_category(out.inner)
            and _plain_category(inp.inner)
            and count != 1
        ):
            raise ValueError("a grounded modal map needs one original schema owner")
    return _SchemaPrefix(
        f"binary_{rules.binary_rules.index(application)}",
        f"unary_{rules.unary_rules.index(elimination)}",
        modality,
        instance,
        handler,
        initial == "true",
    )


__all__ = []
