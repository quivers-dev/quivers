"""The goals of a module's typed holes: what each must be and what it can see.

A hole is well typed at its type, so checking proceeds around it. What
the author needs back is the hole's *goal*: the type a filling must have,
and the bindings in scope where the hole stands, which are what a filling
may mention. [`hole_goals`][quivers.qiec.goals.hole_goals] reads both off
the kernel checker itself (through [`HOLE_OBSERVER`][quivers.qiec.checking.HOLE_OBSERVER]),
so a goal reports exactly the context the checker checks the hole in.
[`check_filling`][quivers.qiec.goals.check_filling] checks a proposed
filling against a goal by the same rules.
"""

from __future__ import annotations

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE, ValueModel
from quivers.qiec.checking import (
    HOLE_OBSERVER,
    CheckContext,
    KernelError,
    KernelRegistry,
    infer_value,
)
from quivers.qiec.declarations import FamilyDecl
from quivers.qiec.holes import HOLE_SIGIL, type_holes_in
from quivers.qiec.identifiers import SourceOrigin
from quivers.qiec.module import (
    QiecModule,
    declaration_registry,
    inferred_computation_type,
)
from quivers.qiec.names import split_module
from quivers.qiec.terms import HoleValue, Local, Value
from quivers.qiec.types import TypeExpr, render_static


class HoleGoal(ValueModel):
    """What a typed hole must be, and what is in scope where it stands.

    Parameters
    ----------
    name : str
        The hole's name, without the sigil.
    type : TypeExpr
        The goal: the type every filling must have.
    bindings : tuple[Local, ...]
        The value bindings in scope at the hole, outermost first, each with
        its type; a filling may mention any of them.
    declaration : str
        The computation or handler whose body holds the hole.
    origin : SourceOrigin
        Where the hole was written.
    context : CheckContext
        The checker's whole context at the hole, including the equations
        enclosing case branches establish, against which a filling is
        checked.
    """

    name: str
    type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    bindings: tuple[Local, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    declaration: str
    origin: SourceOrigin = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    context: CheckContext = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)

    def render(self) -> str:
        """Render the goal as a check report shows it.

        Returns
        -------
        str
            ``?name : T`` and, when anything is in scope, the bindings as
            ``x : A, y : B``.
        """
        text = f"{HOLE_SIGIL}{self.name} : {render_static(self.type)}"
        if self.bindings:
            scope = ", ".join(
                f"{local.name} : {render_static(local.type)}" for local in self.bindings
            )
            text += f"  [{scope}]"
        return text


def _binding_names(context: CheckContext) -> tuple[Local, ...]:
    """The value bindings of a context an author can name.

    Parameters
    ----------
    context : CheckContext
        The checker's context.

    Returns
    -------
    tuple[Local, ...]
        Its locals, without the elaborator's hidden temporaries (whose
        names begin with an underscore pair).
    """
    return tuple(local for local in context.locals if not local.name.startswith("__"))


def hole_goals(module: QiecModule) -> tuple[HoleGoal, ...]:
    """Every value hole of a module with its goal type and bindings.

    The module's declarations are resolved and every handler clause and
    computation body is checked once with an observer installed; each hole
    the checker meets is reported with the context it was checked in.

    Parameters
    ----------
    module : QiecModule
        The checked module.

    Returns
    -------
    tuple[HoleGoal, ...]
        One goal per hole occurrence, in the order the checker meets them
        (handlers first, then computations in declaration order).

    Raises
    ------
    KernelError
        If the module does not check.
    """
    seen: dict[tuple[str, SourceOrigin], HoleGoal] = {}
    owner = [""]

    def observe(hole: HoleValue, context: CheckContext) -> None:
        """Record one hole the checker met.

        Parameters
        ----------
        hole : HoleValue
            The hole.
        context : CheckContext
            The context it was checked in.
        """
        key = (hole.name, hole.origin)
        if key not in seen:
            seen[key] = HoleGoal(
                name=hole.name,
                type=hole.type,
                bindings=_binding_names(context),
                declaration=owner[0],
                origin=hole.origin,
                context=context,
            )

    token = HOLE_OBSERVER.set(observe)
    try:
        owner[0] = "handlers"
        registry = declaration_registry(module)
        for computation in module.computations:
            owner[0] = computation.name
            inferred_computation_type(module, registry, computation.name)
    finally:
        HOLE_OBSERVER.reset(token)
    return tuple(seen.values())


def type_hole_names(module: QiecModule) -> tuple[str, ...]:
    """The names of a module's type holes, without the sigil.

    Parameters
    ----------
    module : QiecModule
        The checked module.

    Returns
    -------
    tuple[str, ...]
        One name per type hole, in declaration order.
    """
    families: tuple[FamilyDecl, ...] = type_holes_in(module.families)
    return tuple(
        split_module(family.name)[1].removeprefix(HOLE_SIGIL) for family in families
    )


def check_filling(goal: HoleGoal, filling: Value, registry: KernelRegistry) -> None:
    """Check a proposed filling against a hole's goal.

    Parameters
    ----------
    goal : HoleGoal
        The hole's goal.
    filling : Value
        The value proposed for it; it may mention the goal's bindings.
    registry : KernelRegistry
        The module's resolved declarations.

    Raises
    ------
    KernelError
        With code ``qiec-hole-fill`` if the filling does not check in the
        goal's context or has another type than the goal.
    """
    try:
        actual = infer_value(filling, registry, goal.context)
    except KernelError as error:
        raise KernelError(
            f"filling of {HOLE_SIGIL}{goal.name} does not check: {error}",
            "qiec-hole-fill",
        ) from error
    if actual != goal.type:
        raise KernelError(
            f"filling of {HOLE_SIGIL}{goal.name} has type {render_static(actual)}, "
            f"but the hole's goal is {render_static(goal.type)}",
            "qiec-hole-fill",
        )


__all__ = [
    "HoleGoal",
    "check_filling",
    "hole_goals",
    "type_hole_names",
]
