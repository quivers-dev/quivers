"""Rendering values for diagnostics through their family's ``Show`` instance.

A value of a family whose ``show`` computation the checked module declares
(the generated ``Sig.S.show`` of a signature sort, printing through the
program's open notations, or a derived or hand-written instance) is
rendered by running that computation on the reference machine, so a
diagnostic displays it the way the program prints it.
"""

from __future__ import annotations

from quivers.qiec.evaluator import RuntimeConstructor
from quivers.qiec.program_runtime import computation_runtime
from quivers.qiec.execution import run_named
from quivers.qiec.module import QiecModule
from quivers.qiec.names import member_name
from quivers.qiec.types import TypeApplication

SHOW_MEMBER = "show"
"""The member name of a family's ``Show`` instance."""


def shown_value(module: QiecModule, value: RuntimeConstructor) -> str | None:
    """A value printed by its family's ``Show`` instance, when it has one.

    Parameters
    ----------
    module : QiecModule
        The checked module the value belongs to.
    value : RuntimeConstructor
        A family value of the reference machine.

    Returns
    -------
    str | None
        The instance's text, or ``None`` when the value's family declares
        no ``show`` taking just the value.
    """
    result = value.result_type
    if not isinstance(result, TypeApplication) or result.arguments:
        return None
    name = member_name(result.constructor.name, SHOW_MEMBER)
    computation = next((c for c in module.computations if c.name == name), None)
    if computation is None or len(computation.parameters) != 1 or computation.telescope:
        return None
    shown = run_named(
        module, name, (value,), runtime=computation_runtime(module, name)
    ).value
    return shown if isinstance(shown, str) else None


__all__ = ["SHOW_MEMBER", "shown_value"]
