"""The goals of a module's typed holes: what each must be and what it can see.

A hole is well typed at its type, so checking proceeds around it. What
the author needs back is the hole's *goal*: the type a filling must have,
and the bindings in scope where the hole stands, which are what a filling
may mention. [`hole_goals`][quivers.qiec.goals.hole_goals] reads both off
the kernel recheck itself (through [`HOLE_OBSERVER`][quivers.qiec.checking.HOLE_OBSERVER]),
so a goal reports exactly the context the checker checks the hole in.
[`check_filling`][quivers.qiec.goals.check_filling] checks a proposed
filling against a goal by the same rules.
"""

from __future__ import annotations

from collections.abc import Callable
import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE, ValueModel
from quivers.qiec.checking import (
    CheckContext,
    KernelError,
    KernelRegistry,
    infer_value,
)
from quivers.qiec.declarations import FamilyDecl
from quivers.qiec.holes import HOLE_SIGIL, holes_in, type_holes_in
from quivers.qiec.effects import render_named_static
from quivers.qiec.identifiers import EffectInstanceId, SourceOrigin
from quivers.qiec.module import QiecModule, hole_observations, instance_names
from quivers.qiec.names import split_module
from quivers.qiec.terms import Local, Value
from quivers.qiec.types import TypeExpr, as_stored
from quivers.qiec.phrases import mention_static, phrase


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
    instances : tuple[tuple[EffectInstanceId, str], ...]
        The source name of each lexical instance of the module, for the rows
        of function types.
    """

    name: str
    type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    bindings: tuple[Local, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    declaration: str
    origin: SourceOrigin = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    context: CheckContext = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    instances: tuple[tuple[EffectInstanceId, str], ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )

    def written_type(
        self, type_: TypeExpr, spell: Callable[[str], str] = as_stored
    ) -> str:
        """The goal's type or a binding's, as a report writes it.

        Parameters
        ----------
        type_ : TypeExpr
            The type.
        spell : Callable[[str], str]
            How a stored name is written; as it is stored by default.

        Returns
        -------
        str
            The type, each instance in a function's row by its source name.
        """
        return render_named_static(type_, dict(self.instances), spell)

    def render(self, spell: Callable[[str], str] = as_stored) -> str:
        """Render the goal as a check report shows it.

        Parameters
        ----------
        spell : Callable[[str], str]
            How a stored name is written; as it is stored by default.

        Returns
        -------
        str
            ``?name : T`` and, when anything is in scope, the bindings as
            ``x : A, y : B``.
        """
        text = f"{HOLE_SIGIL}{spell(self.name)} : {self.written_type(self.type, spell)}"
        if self.bindings:
            scope = ", ".join(
                f"{local.name} : {self.written_type(local.type, spell)}"
                for local in self.bindings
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

    The holes are the ones the module's kernel recheck meets
    (`hole_observations`), each reported with the context it is checked
    in, so the goals cost no inference beyond the recheck; a module with
    no value hole has no goal and is not rechecked for one.

    Parameters
    ----------
    module : QiecModule
        The checked module.

    Returns
    -------
    tuple[HoleGoal, ...]
        One goal per hole occurrence, in the order the checker meets them
        (computations in declaration order).

    Raises
    ------
    KernelError
        If the module does not check.
    """
    if not holes_in(module):
        return ()
    seen: dict[tuple[str, SourceOrigin], HoleGoal] = {}
    for declaration, hole, context in hole_observations(module):
        key = (hole.name, hole.origin)
        if key not in seen:
            seen[key] = HoleGoal(
                name=hole.name,
                type=hole.type,
                bindings=_binding_names(context),
                declaration=declaration,
                origin=hole.origin,
                context=context,
                instances=tuple(instance_names(module).items()),
            )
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
            phrase(
                f"filling of {HOLE_SIGIL}{goal.name} has type ",
                mention_static(actual),
                ", but the hole's goal is ",
                mention_static(goal.type),
            ),
            "qiec-hole-fill",
        )


__all__ = [
    "HoleGoal",
    "check_filling",
    "hole_goals",
    "type_hole_names",
]
