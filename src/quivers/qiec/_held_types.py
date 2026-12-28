"""What a value of a type holds, read from the declarations of its families.

A value of a family *holds* the values in its constructors' fields. A type
occurs in a held position of a field when it is the field's type, a part of a
product, sum, record, variant or tensor there, or an argument of a family that
holds its own parameter at that place. ``Ghost[A]`` with no field of type
``A`` holds no ``A``, and ``Option[A]`` does.

Reading fields at the arguments of each application met need not end:
``Nest[A]`` with a field ``Nest[A * A]`` holds a larger application of itself
at every depth. Reading each family once is not enough either: the second
``Option`` of ``Option[Option[Color]]`` is the one that holds ``Color``.
[`HeldTypes`][quivers.qiec._held_types.HeldTypes] therefore reads the fields of
a family once, and on meeting it again reads only the arguments at the
parameters the family holds. Those arguments are parts of a type already met,
so the reading ends, and every family and sum held at any depth is met.

It answers two different questions of a declaration.

| Question | Asked by | ``Chain[A] = Link A Chain[A]`` | ``Nest[A] = Deeper Nest[A * A]`` |
| --- | --- | --- | --- |
| Does the family hold itself? | the enumeration of its elements | yes | yes |
| Does it hold ever larger applications of itself? | what keeps something for each application met | no | yes |

``Option`` answers no to both, however often one ``Option`` is applied to
another.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE
from quivers.qiec._models import QiecModel
from quivers.qiec.declarations import ConstructorDecl, FamilyDecl
from quivers.qiec.identifiers import TypeId
from quivers.qiec.substitution import instantiate_telescope, substitute_type
from quivers.qiec.types import (
    IndexVariable,
    RecordType,
    StaticArgument,
    TypeApplication,
    TypeExpr,
    TypeRow,
    TypeVariable,
    VariantType,
)

type _Parameter = tuple[TypeId, str]

_TYPES = (TypeVariable, TypeApplication, RecordType, VariantType)
"""The static arguments that are types whose values may be held."""


class OpenedFamily(QiecModel):
    """A family with the constructors a reader opens.

    Parameters
    ----------
    family : FamilyDecl
        The family.
    constructors : tuple[ConstructorDecl, ...]
        The constructors whose fields the reader reads; none for a family
        whose fields it does not read.
    """

    family: FamilyDecl = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    constructors: tuple[ConstructorDecl, ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )

    def fields(self) -> tuple[TypeExpr, ...]:
        """The field types as declared, over the family's parameters.

        Returns
        -------
        tuple[TypeExpr, ...]
            Every constructor's field types, in order.
        """
        return tuple(field.type for item in self.constructors for field in item.fields)

    def fields_at(self, type_: TypeApplication) -> tuple[TypeExpr, ...]:
        """The field types at one application of the family.

        Parameters
        ----------
        type_ : TypeApplication
            The application.

        Returns
        -------
        tuple[TypeExpr, ...]
            The field types with the family's parameters substituted. The
            indices of an indexed family, which its constructors fix, are
            not among them.
        """
        count = len(self.family.parameters)
        substitution = instantiate_telescope(
            self.family.parameters, type_.arguments[:count]
        )
        return tuple(substitute_type(field, substitution) for field in self.fields())


def _parts(argument: StaticArgument) -> tuple[TypeExpr, ...]:
    """The types directly in a static argument that is no application.

    Parameters
    ----------
    argument : StaticArgument
        A type, a row or an index.

    Returns
    -------
    tuple[TypeExpr, ...]
        The field types of a record, a variant or a row; nothing for an
        index and for a function, which holds no value of its types.
    """
    if isinstance(argument, RecordType | VariantType):
        argument = argument.row
    if isinstance(argument, TypeRow):
        return tuple(field.type for field in argument.fields)
    return ()


def _row_tail(argument: StaticArgument) -> str | None:
    """The row variable an open record, variant or row ends in.

    Parameters
    ----------
    argument : StaticArgument
        A type, a row or an index.

    Returns
    -------
    str or None
        The variable's name, or ``None`` for anything else.
    """
    if isinstance(argument, RecordType | VariantType):
        argument = argument.row
    if isinstance(argument, TypeRow) and argument.tail is not None:
        return argument.tail.name
    return None


def _mentioned(argument: StaticArgument) -> frozenset[str]:
    """The static variables anywhere in an argument.

    Parameters
    ----------
    argument : StaticArgument
        A type, a row or an index.

    Returns
    -------
    frozenset[str]
        Their names.
    """
    found: set[str] = set()
    pending: list[QiecModel | tuple[QiecModel, ...]] = [argument]
    while pending:
        node = pending.pop()
        if isinstance(node, TypeVariable | IndexVariable):
            found.add(node.name)
        elif isinstance(node, tuple):
            pending.extend(node)
        else:
            tail = node.tail if isinstance(node, TypeRow) else None
            if tail is not None:
                found.add(tail.name)
            pending.extend(
                part
                for part in (getattr(node, name) for name in type(node).__field_specs__)
                if isinstance(part, tuple | QiecModel)
            )
    return frozenset(found)


class HeldTypes:
    """The families, sums and parameters that values of a type hold.

    Parameters
    ----------
    open_family : Callable[[TypeApplication], OpenedFamily | None]
        The declaration an application applies, with the constructors to
        read, or ``None`` for a type that no family declares. Every type
        argument of such a type is held: it is a product, a sum, a tensor,
        or an opaque container. Called once per type constructor, and only
        for one whose values are held.
    """

    def __init__(
        self, open_family: Callable[[TypeApplication], OpenedFamily | None]
    ) -> None:
        self.open_family = open_family
        self._opened: dict[TypeId, OpenedFamily | None] = {}
        self._held: dict[TypeId, frozenset[str]] = {}
        self._closed = 0
        self._growing: frozenset[TypeId] = frozenset()

    def types_in(self, type_: TypeExpr) -> Iterator[TypeExpr]:
        """The types of the values a value of a type holds, and the type.

        Parameters
        ----------
        type_ : TypeExpr
            The type.

        Yields
        ------
        TypeExpr
            Each type before those in it, in the order of the declared
            fields. A family's fields are read at the first application
            met; every family and every sum held at any depth is an
            application among these.
        """
        yield from self._types_in(type_, set())

    def _types_in(self, type_: TypeExpr, seen: set[TypeId]) -> Iterator[TypeExpr]:
        """As `types_in`, with the families already read.

        Parameters
        ----------
        type_ : TypeExpr
            The type.
        seen : set[TypeId]
            The families whose fields were read, extended here.

        Yields
        ------
        TypeExpr
            As `types_in` yields.
        """
        yield type_
        if not isinstance(type_, TypeApplication):
            inside = _parts(type_)
        else:
            opened = self._open(type_)
            identity = type_.constructor.id
            if opened is None or identity in seen:
                inside = self.held_arguments(type_)
            else:
                seen.add(identity)
                inside = opened.fields_at(type_)
        for part in inside:
            yield from self._types_in(part, seen)

    def held_arguments(self, type_: TypeApplication) -> tuple[TypeExpr, ...]:
        """The type arguments of an application whose values it holds.

        Parameters
        ----------
        type_ : TypeApplication
            The application.

        Returns
        -------
        tuple[TypeExpr, ...]
            The arguments at the parameters the family holds, a row's
            field types among them; every type argument of an application
            of no declared family.
        """
        if self._open(type_) is not None:
            self._close()
        return tuple(
            part
            for argument in self._held_places(type_)
            for part in (
                (argument,) if isinstance(argument, _TYPES) else _parts(argument)
            )
        )

    def is_recursive(self, type_: TypeApplication) -> bool:
        """Whether a value of a family holds a value of the family.

        Parameters
        ----------
        type_ : TypeApplication
            Any application of the family.

        Returns
        -------
        bool
            True when it holds one, at any arguments. False for a type that
            no family declares.
        """
        if self._open(type_) is None:
            return False
        self._close()
        reached: set[TypeId] = set()
        pending = [type_.constructor.id]
        while pending:
            opened = self._opened[pending.pop()]
            for held in () if opened is None else self._applied(opened):
                identity = held.constructor.id
                if identity == type_.constructor.id:
                    return True
                if identity not in reached:
                    reached.add(identity)
                    pending.append(identity)
        return False

    def holds_ever_larger(self, type_: TypeApplication) -> bool:
        """Whether a family holds ever larger applications of itself.

        A parameter flows to a parameter of a held application when the
        argument there mentions it, and the flow grows when the argument is
        more than the parameter alone. The applications held are infinitely
        many exactly when some cycle of flows grows: going round it again
        makes a larger argument, and without one no argument is larger than
        the growing flows on a path without repetition make it. An index
        argument is counted as larger whenever it is not the variable alone.

        Parameters
        ----------
        type_ : TypeApplication
            Any application of the family.

        Returns
        -------
        bool
            True when a parameter of the family is on such a cycle.
        """
        if self._open(type_) is None:
            return False
        self._close()
        return type_.constructor.id in self._growing

    def _open(self, type_: TypeApplication) -> OpenedFamily | None:
        """The declaration an application applies, read once.

        Parameters
        ----------
        type_ : TypeApplication
            The application.

        Returns
        -------
        OpenedFamily or None
            As the reader's ``open_family`` answers.
        """
        identity = type_.constructor.id
        if identity not in self._opened:
            self._opened[identity] = self.open_family(type_)
        return self._opened[identity]

    def _held_places(self, type_: TypeApplication) -> tuple[StaticArgument, ...]:
        """The arguments at held places, by what is known so far.

        Parameters
        ----------
        type_ : TypeApplication
            An application already opened.

        Returns
        -------
        tuple[StaticArgument, ...]
            The arguments.
        """
        opened = self._opened[type_.constructor.id]
        if opened is None:
            return type_.arguments
        held = self._held.get(type_.constructor.id, frozenset())
        return tuple(
            argument
            for binder, argument in zip(
                opened.family.parameters, type_.arguments, strict=False
            )
            if binder.name in held
        )

    def _positions(self, root: StaticArgument) -> Iterator[StaticArgument]:
        """The types and rows at the held positions of a declared field.

        Parameters
        ----------
        root : StaticArgument
            The field's type.

        Yields
        ------
        StaticArgument
            Each, over the family's parameters. An application not opened
            yet is yielded without its arguments.
        """
        pending = [root]
        while pending:
            node = pending.pop()
            yield node
            if not isinstance(node, TypeApplication):
                pending.extend(reversed(_parts(node)))
            elif node.constructor.id in self._opened:
                pending.extend(reversed(self._held_places(node)))

    def _applied(self, opened: OpenedFamily) -> Iterator[TypeApplication]:
        """The declared families applied at held positions of a family's fields.

        Parameters
        ----------
        opened : OpenedFamily
            The family.

        Yields
        ------
        TypeApplication
            Each application, over the family's parameters.
        """
        for field in opened.fields():
            for node in self._positions(field):
                if (
                    isinstance(node, TypeApplication)
                    and self._opened.get(node.constructor.id) is not None
                ):
                    yield node

    def _close(self) -> None:
        """Open every family held by an opened one, and settle what each holds.

        The parameters a family holds are the least solution of its fields'
        equations. A family is opened only once it is known to be held, and
        a solution over fewer families is contained in the one over more, so
        no family is opened that nothing holds.
        """
        while self._closed != len(self._opened):
            self._closed = len(self._opened)
            self._settle()
            unopened = [
                node
                for opened in tuple(self._opened.values())
                if opened is not None
                for field in opened.fields()
                for node in self._positions(field)
                if isinstance(node, TypeApplication)
                and node.constructor.id not in self._opened
            ]
            for node in unopened:
                self._open(node)
            if not unopened:
                self._growing = _on_growing_cycles(self._flows())

    def _settle(self) -> None:
        """Compute the parameters each opened family holds."""
        settled = False
        while not settled:
            settled = True
            for identity, opened in self._opened.items():
                if opened is None:
                    continue
                names = {binder.name for binder in opened.family.parameters}
                held = frozenset(
                    name
                    for field in opened.fields()
                    for node in self._positions(field)
                    for name in (
                        node.name
                        if isinstance(node, TypeVariable)
                        else _row_tail(node),
                    )
                    if name in names
                )
                if held != self._held.get(identity, frozenset()):
                    self._held[identity] = held
                    settled = False

    def _flows(self) -> Iterator[tuple[_Parameter, _Parameter, bool]]:
        """Each parameter's occurrence in the arguments of a held application.

        Yields
        ------
        tuple[_Parameter, _Parameter, bool]
            The parameter, the one its argument instantiates, and whether
            the argument is more than the parameter alone.
        """
        for identity, opened in self._opened.items():
            if opened is None:
                continue
            names = {binder.name for binder in opened.family.parameters}
            for node in self._applied(opened):
                applied = self._opened[node.constructor.id]
                assert applied is not None, "an application of a declared family"
                for binder, argument in zip(
                    applied.family.parameters, node.arguments, strict=False
                ):
                    alone = isinstance(argument, TypeVariable | IndexVariable) or (
                        isinstance(argument, TypeRow) and not argument.fields
                    )
                    for name in sorted(_mentioned(argument) & names):
                        yield (
                            (identity, name),
                            (node.constructor.id, binder.name),
                            not alone,
                        )


def _on_growing_cycles(
    flows: Iterable[tuple[_Parameter, _Parameter, bool]],
) -> frozenset[TypeId]:
    """The families with a parameter on a cycle of flows that grows.

    Parameters
    ----------
    flows : Iterable[tuple[_Parameter, _Parameter, bool]]
        Each flow: from, to, and whether it grows.

    Returns
    -------
    frozenset[TypeId]
        The families.
    """
    known = tuple(flows)
    after: dict[_Parameter, set[_Parameter]] = {}
    before: dict[_Parameter, set[_Parameter]] = {}
    for source, target, _ in known:
        after.setdefault(source, set()).add(target)
        before.setdefault(target, set()).add(source)

    def reached(
        start: _Parameter, steps: dict[_Parameter, set[_Parameter]]
    ) -> set[_Parameter]:
        """The parameters some path leads to, and the start.

        Parameters
        ----------
        start : _Parameter
            Where the paths begin.
        steps : dict[_Parameter, set[_Parameter]]
            One step from each parameter.

        Returns
        -------
        set[_Parameter]
            The parameters.
        """
        found = {start}
        pending = [start]
        while pending:
            for item in steps.get(pending.pop(), set()) - found:
                found.add(item)
                pending.append(item)
        return found

    return frozenset(
        identity
        for source, target, grows in known
        if grows
        for identity, _ in reached(target, after) & reached(source, before)
    )


__all__ = ["HeldTypes", "OpenedFamily"]
