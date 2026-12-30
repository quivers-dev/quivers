"""A name in scope as a constructor is that constructor in every pattern.

A name in a deduction's rule is a variable the rule declares, a symbol of
the deduction, a constructor in scope, and only then a pattern variable, in
that order. At v0.97.0 the slot decided: a constructor's name was the
constructor in a slot of its own type and a pattern variable in any other,
so in ``rule step : has(N, N) |- has(N, N)``, with ``has : Int * Cat`` and
``N`` a constructor of ``Cat``, the first ``N`` of each item was a position
and the second the category. The slot of its own type reads it as it did.
Elsewhere the compiler refuses the name where it is written.

The hop refuses the file there. The variable may be renamed without
changing the rule, since a rule's variables are its own.
"""

from __future__ import annotations

from pathlib import Path

from quivers.cli.migrations._common import MigrationError, SchemaView
from quivers.cli.migrations._features import Cut, Edit, Feature
from quivers.cli.migrations._unit import FileContext
from quivers.cli.migrations.v0_97_0_to_v0_98_0._refusals import no_sites

__all__: list[str] = []


def refuse_constructor_names(view: SchemaView, context: FileContext) -> list[Edit]:
    """Refuse a rule's variable whose name is a constructor in scope.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the file.
    context : FileContext
        The unit, whose check says which constructor stands where.

    Returns
    -------
    list[Edit]
        Nothing: only the author knows which of the two was meant.

    Raises
    ------
    MigrationError
        If the compiler refuses a constructor of this file in a slot that
        does not hold its value.
    """
    if "deduction_rule" not in {
        view.kind(vertex.id) for vertex in view.schema.vertices
    }:
        return []
    checked = context.unit.checked(context.path)
    if checked.misplaced is None or checked.failure_file is None:
        return []
    here = Path(context.path).resolve(strict=False)
    if Path(checked.failure_file).resolve(strict=False) != here:
        return []
    raise MigrationError(
        f"line {checked.failure_line}, column {checked.failure_column + 1}: "
        f"{checked.misplaced.name!r} is a constructor in scope, written where "
        f"{checked.misplaced.slot} is expected; v0.97.0 read it there as a variable "
        "of the rule, and a constructor's name is now that constructor in every "
        "pattern; rename the variable in the rule if one is meant"
    )


_RULE = b"""import std.semiring

object Token : FinSet 2

family Cat : Type
    constructor N : Cat
    constructor Over : Cat * Cat -> Cat
family Mode : Type
    constructor Plain : Mode

deduction G[W = std.semiring.Boolean] : Token -> Token
    atoms a
    constructor has : Int * Cat -> Item
    constructor mode : Mode -> Item
    rule step : has(I, N) |- has(I, N)
"""


def _with_rule(premise: bytes) -> bytes:
    """The released deduction with one item on both sides of its rule."""
    return _RULE.replace(b"has(I, N) |- has(I, N)", premise + b" |- " + premise)


FEATURE = Feature(
    name="constructor_names",
    handles=("qiec-deduction",),
    unit_collectors=(refuse_constructor_names,),
    site_bound=no_sites,
    cuts=tuple(
        Cut(
            name=name,
            source=_with_rule(premise),
            line=15,
            column=column,
            replacement="rename the variable in the rule",
        )
        for name, premise, column in (
            ("another-type", b"has(I, Plain)", 24),
            ("position", b"has(N, N)", 21),
            ("constructor-with-fields", b"has(I, Over)", 24),
            ("below-a-constructor", b"has(I, Over(N, Plain))", 32),
        )
    ),
)
