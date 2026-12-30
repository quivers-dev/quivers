"""Whether a family's values are built from finitely many types.

The fields of a family's constructors may apply the family again, at the same
arguments or at others. ``List[A]`` has a field ``List[A]``, so a value of
``List[Int]`` has parts of two types. A family ``Nest[A]`` with a field
``Nest[Option[A]]`` has parts of the types ``Nest[Int]``,
``Nest[Option[Int]]`` and so on without repetition, and a reader that visits
every type a value's parts can have never finishes.

The two are told apart by how arguments pass from one application to the
next. An edge joins a family's parameter to a parameter of a family one of
its fields applies when the first occurs in the argument given for the
second, and the edge grows when the argument is more than the parameter
alone. The types are infinitely many exactly when a growing edge lies on a
cycle: going round the cycle once gives the family a larger argument, and
without such a cycle an argument grows a bounded number of times.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping

from quivers.qiec.declarations import ConstructorDecl, FamilyDecl
from quivers.qiec.identifiers import ConstructorId, FamilyId
from quivers.qiec.kinds import EffectBinder, IndexBinder, TelescopeBinder, TypeBinder
from quivers.qiec.substitution import StaticSubstitution, substitute_static
from quivers.qiec.types import (
    EffectVariable,
    IndexVariable,
    StaticArgument,
    TypeApplication,
    TypeConstructorRef,
    TypeExpr,
    TypeVariable,
)

type Parameter = tuple[TypeConstructorRef, int]
"""A family's parameter: its type constructor and the parameter's position."""

_RENAMED = "__renamed"
"""The name that stands for a parameter while its occurrences are looked for."""


def _variable(binder: TelescopeBinder) -> StaticArgument:
    """The variable a binder gives its name.

    Parameters
    ----------
    binder : TelescopeBinder
        The binder.

    Returns
    -------
    StaticArgument
        The type, index or effect variable.
    """
    if isinstance(binder, IndexBinder):
        return IndexVariable(name=binder.name, sort=binder.sort)
    if isinstance(binder, EffectBinder):
        return EffectVariable(name=binder.name)
    return TypeVariable(name=binder.name, kind=binder.kind)


def _occurs(binder: TelescopeBinder, argument: StaticArgument) -> bool:
    """Whether a parameter occurs in an argument.

    Parameters
    ----------
    binder : TelescopeBinder
        The parameter.
    argument : StaticArgument
        The argument.

    Returns
    -------
    bool
        Whether renaming the parameter changes the argument.
    """
    if isinstance(binder, IndexBinder):
        index = IndexVariable(name=_RENAMED, sort=binder.sort)
        renaming = StaticSubstitution(indices=((binder.name, index),))
    elif isinstance(binder, EffectBinder):
        effect = EffectVariable(name=_RENAMED)
        renaming = StaticSubstitution(effects=((binder.name, effect),))
    else:
        type_ = TypeVariable(name=_RENAMED, kind=binder.kind)
        renaming = StaticSubstitution(types=((binder.name, type_),))
    return substitute_static(argument, renaming) != argument


class RegularFamilies:
    """The recursion of a registry's families.

    Parameters
    ----------
    families : Mapping[FamilyId, FamilyDecl]
        The families, by identity.
    constructors : Mapping[ConstructorId, ConstructorDecl]
        Their constructors, by identity.
    """

    def __init__(
        self,
        families: Mapping[FamilyId, FamilyDecl],
        constructors: Mapping[ConstructorId, ConstructorDecl],
    ) -> None:
        self._families = {
            family.type_constructor: family for family in families.values()
        }
        self._constructors = constructors
        self._exposed: set[Parameter] = set()

    def irregular(self, type_: TypeExpr) -> FamilyDecl | None:
        """A family whose recursion gives a value of a type parts of ever new types.

        Parameters
        ----------
        type_ : TypeExpr
            A type.

        Returns
        -------
        FamilyDecl or None
            The first such family among those the type's parts apply, or
            ``None`` when the parts have finitely many types.
        """
        self._expose(self._mentioned(type_))
        edges: dict[Parameter, dict[Parameter, bool]] = {}
        reached: dict[TypeConstructorRef, None] = {}
        pending = [part.constructor for part in self._parts(type_)]
        while pending:
            constructor = pending.pop(0)
            if constructor in reached:
                continue
            reached[constructor] = None
            family = self._families[constructor]
            for field in self._fields(family):
                for part in self._parts(field):
                    pending.append(part.constructor)
                    self._join(edges, family, part)
        for constructor in reached:
            for position in range(len(self._families[constructor].parameters)):
                source = (constructor, position)
                for target, grows in edges.get(source, {}).items():
                    if grows and _reaches(edges, target, source):
                        return self._families[constructor]
        return None

    def _join(
        self,
        edges: dict[Parameter, dict[Parameter, bool]],
        family: FamilyDecl,
        part: TypeApplication,
    ) -> None:
        """Add the edges from a family's parameters into one application.

        Parameters
        ----------
        edges : dict[Parameter, dict[Parameter, bool]]
            The edges so far, each with whether it grows.
        family : FamilyDecl
            The family whose constructor has the field.
        part : TypeApplication
            A family the field applies.
        """
        for position, binder in enumerate(family.parameters):
            alone = _variable(binder)
            for place, argument in enumerate(part.arguments):
                if _occurs(binder, argument):
                    out = edges.setdefault((family.type_constructor, position), {})
                    target = (part.constructor, place)
                    out[target] = out.get(target, False) or argument != alone

    def _fields(self, family: FamilyDecl) -> Iterator[TypeExpr]:
        """The types of the fields of a family's constructors.

        Parameters
        ----------
        family : FamilyDecl
            The family.

        Yields
        ------
        TypeExpr
            Each field's type, at the family's own parameters.
        """
        for identity in family.constructors:
            if (constructor := self._constructors.get(identity)) is not None:
                yield from (field.type for field in constructor.fields)

    def _parts(self, type_: StaticArgument) -> Iterator[TypeApplication]:
        """The family applications whose values a value of a type can hold.

        Parameters
        ----------
        type_ : StaticArgument
            The type, or an argument that is none.

        Yields
        ------
        TypeApplication
            The type itself when a family is applied, and the parts of each
            argument whose parameter some field exposes.
        """
        if isinstance(type_, TypeApplication) and type_.constructor in self._families:
            yield type_
            for position, argument in enumerate(type_.arguments):
                if (type_.constructor, position) in self._exposed:
                    yield from self._parts(argument)

    def _mentioned(self, type_: TypeExpr) -> tuple[FamilyDecl, ...]:
        """The families a type names, and those their fields name in turn.

        Parameters
        ----------
        type_ : TypeExpr
            The type.

        Returns
        -------
        tuple[FamilyDecl, ...]
            The families, each once.
        """
        found: dict[TypeConstructorRef, FamilyDecl] = {}
        pending: list[StaticArgument] = [type_]
        while pending:
            current = pending.pop()
            if not isinstance(current, TypeApplication):
                continue
            pending.extend(current.arguments)
            family = self._families.get(current.constructor)
            if family is not None and current.constructor not in found:
                found[current.constructor] = family
                pending.extend(self._fields(family))
        return tuple(found.values())

    def _expose(self, families: tuple[FamilyDecl, ...]) -> None:
        """Find the parameters whose values the families' values hold.

        A parameter is exposed when a field has its type, or gives it for an
        exposed parameter of another family. A phantom parameter is not.

        Parameters
        ----------
        families : tuple[FamilyDecl, ...]
            The families, closed under what their fields name.
        """
        changed = True
        while changed:
            changed = False
            for family in families:
                for position, binder in enumerate(family.parameters):
                    parameter = (family.type_constructor, position)
                    if parameter in self._exposed or not isinstance(binder, TypeBinder):
                        continue
                    alone = _variable(binder)
                    if any(self._holds(field, alone) for field in self._fields(family)):
                        self._exposed.add(parameter)
                        changed = True

    def _holds(self, type_: StaticArgument, variable: StaticArgument) -> bool:
        """Whether a value of a type holds values of a type variable.

        Parameters
        ----------
        type_ : StaticArgument
            The type.
        variable : StaticArgument
            The variable.

        Returns
        -------
        bool
            Whether the type is the variable or passes it to an exposed
            parameter.
        """
        return type_ == variable or (
            isinstance(type_, TypeApplication)
            and any(
                (type_.constructor, position) in self._exposed
                and self._holds(argument, variable)
                for position, argument in enumerate(type_.arguments)
            )
        )


def _reaches(
    edges: Mapping[Parameter, Mapping[Parameter, bool]],
    start: Parameter,
    goal: Parameter,
) -> bool:
    """Whether a path of edges leads from one parameter to another.

    Parameters
    ----------
    edges : Mapping[Parameter, Mapping[Parameter, bool]]
        The edges.
    start, goal : Parameter
        The ends of the path, which may be one parameter.

    Returns
    -------
    bool
        Whether the goal is the start or follows from it.
    """
    seen: set[Parameter] = set()
    pending = [start]
    while pending:
        current = pending.pop()
        if current == goal:
            return True
        if current not in seen:
            seen.add(current)
            pending.extend(edges.get(current, {}))
    return False
