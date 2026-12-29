"""Declare the families of the failures a module reads from its judgments."""

from __future__ import annotations

from typing import TYPE_CHECKING

from quivers.dsl import ast_nodes as surface
from quivers.qiec._judgment_failures import GENERATED_MEMBERS, JudgmentFailures
from quivers.qiec.names import is_member_of, member_name
from quivers.structural.theories.judgments import JudgmentSystem

if TYPE_CHECKING:
    from quivers.dsl.qiec_lowering import _Elaborator


def declare_failures(
    elaborator: _Elaborator, systems: dict[str, JudgmentSystem]
) -> None:
    """Declare the families of the failures a module reads.

    A judgment's families are declared when the module calls its ``infer``
    or ``explain`` or names one of the families' members.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator, whose families and constructors are extended.
    systems : dict of str to JudgmentSystem
        The judgments.

    Raises
    ------
    QiecDiagnosticError
        If two constructors of a syntax, or two judgments that call each
        other, have one source name, or a family of the name is declared.
    """
    for declaration in elaborator._items(surface.JudgmentDecl):
        if not isinstance(declaration, surface.JudgmentDecl):
            continue
        name = declaration.name
        parents = tuple(member_name(name, member) for member in GENERATED_MEMBERS)
        asked = {member_name(name, "infer"), member_name(name, "explain"), *parents}
        if not any(
            written in asked or any(is_member_of(written, parent) for parent in parents)
            for written in elaborator.demanded_members
        ):
            continue
        failures = JudgmentFailures(systems[name], name, elaborator.source.module_name)
        try:
            constructors = failures.constructors
        except ValueError as error:
            elaborator._fail(declaration, str(error), code="qiec-duplicate")
        for family in failures.families:
            if family.name in elaborator.families:
                elaborator._fail(
                    declaration,
                    f"family {family.name!r} is already declared, and judgment "
                    f"{name!r} generates it for its failures; rename the judgment",
                    code="qiec-duplicate",
                )
            elaborator.families[family.name] = family
        elaborator.constructors.update(constructors)
