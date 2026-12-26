"""Bodies of imported modules, lowered once and used by every program that imports them.

The lowering of an imported computation reads its own declaration, the
declarations of its module, and those of the modules that module can reach.
A named call refers to a computation by its signature and identity. The
owner's key includes its bodies. Importers depend on the declarations of
those computations, including their effect rows, and on all other syntax.
The check for a reusable body excludes foreign source positions.

The key says what the declarations are, and not which identity each has here.
An identity may derive from the root module: that of a class instance at a
builtin type which the root's own generator writes does, and that of the
``score`` instance a program observes under. So a held body lists the identity
of every declaration it refers to, whatever its kind, and only a program that
declares them all takes the body. A program that does not lowers its own.

The digests leave source positions out: a held body names
the syntax nodes its positions come from, and takes the positions those
nodes have in the program that uses it.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cached_property
import json
from typing import Protocol

import didactic.api as dx

from quivers._values import HeldValue
from quivers.dsl.ast_nodes import ExportDecl, Statement
from quivers.dsl.ast_nodes.qiec import QiecComputationDecl
from quivers.dsl.ast_nodes.module import ImportedCode, ImportedModule
from quivers.dsl.meta.provenance import (
    POSITION_FIELDS,
    SyntaxValue,
    canonical_syntax,
)
from quivers.qiec._models import QiecModel
from quivers.qiec._recheck_reads import carry_reads, mark_reused
from quivers.qiec.content_hash import CoreJson, tagged_digest
from quivers.qiec.declarations import ConstructorDecl, FamilyDecl
from quivers.qiec.identifiers import SourceOrigin, StableId
from quivers.qiec.module import NamedComputation
from quivers.qiec.names import MEMBER_SEPARATOR, split_module
from quivers.qiec.serialization import (
    SerializationError,
    from_shared_data,
    to_shared_data,
)

type GeneratedFamily = tuple[FamilyDecl, tuple[ConstructorDecl, ...]]
"""A family a body's lowering generated, with its constructors."""


type Position = tuple[int, int | None]
"""A flat line and its column, where one is recorded."""

type Address = tuple[str, int, int]
"""A module and a run of positions in the walk of its syntax, first to past the last."""


class ModuleSyntax:
    """One module's statements in one program, and where each node is written.

    Two programs that hold the same module have equal `canonical_syntax`,
    so one walk visits the same nodes in both. A node's place in the walk
    names it wherever it is written.

    Parameters
    ----------
    statements : tuple[Statement, ...]
        The statements, in the order the module's digest holds them.
    """

    def __init__(self, statements: tuple[Statement, ...]) -> None:
        self._statements = statements

    @cached_property
    def positions(self) -> tuple[Position, ...]:
        """The position of every node that has one, in the order of the walk."""
        found: list[Position] = []
        for statement in self._statements:
            _walk_positions(statement, found)
        return tuple(found)

    @cached_property
    def runs(self) -> dict[Position, tuple[tuple[int, int], ...]]:
        """The runs of nodes written at each position."""
        found: dict[Position, list[tuple[int, int]]] = {}
        for index, position in enumerate(self.positions):
            runs = found.setdefault(position, [])
            if runs and runs[-1][1] == index:
                runs[-1] = (runs[-1][0], index + 1)
            else:
                runs.append((index, index + 1))
        return {position: tuple(runs) for position, runs in found.items()}


def _walk_positions(node: SyntaxValue, found: list[Position]) -> None:
    """Collect the positions of a node and of those below it.

    Parameters
    ----------
    node : SyntaxValue
        The node, walked through the fields `canonical_syntax` renders.
    found : list[Position]
        Receives them, a node's own before those below it.
    """
    if isinstance(node, tuple):
        for item in node:
            _walk_positions(item, found)
    elif isinstance(node, dx.Model):
        fields = type(node).__field_specs__
        if "line" in fields:
            found.append((getattr(node, "line"), getattr(node, "col", None)))
        for name in fields:
            if name not in POSITION_FIELDS:
                _walk_positions(getattr(node, name), found)


class Place:
    """Where a program holds the modules a body's source positions are in.

    Parameters
    ----------
    root : str
        The root's module name, which every origin records.
    file : str
        The root's file, which every origin records.
    modules : Mapping[str, ModuleSyntax]
        The modules as the program holds them, by module path.
    owner : str or None
        When set, record only positions within this module. A new body
        reaching into another module cannot be held under an interface key.
    """

    def __init__(
        self,
        root: str,
        file: str,
        modules: Mapping[str, ModuleSyntax],
        *,
        owner: str | None = None,
    ) -> None:
        self._owner = owner
        self.root = root
        self.file = file
        self._modules = dict(modules)
        self._found: dict[tuple[Address, ...], Position | None] = {}

    def addresses(self, position: Position) -> tuple[Address, ...]:
        """The nodes of the modules written at a position.

        Parameters
        ----------
        position : Position
            The position.

        Returns
        -------
        tuple[Address, ...]
            The nodes, empty when none of the modules has one there.
        """
        return tuple(
            (name, first, last)
            for name, module in self._modules.items()
            if self._owner is None or name == self._owner
            for first, last in module.runs.get(position, ())
        )

    def position(self, addresses: tuple[Address, ...]) -> Position | None:
        """Where this program has nodes another has at one position.

        Parameters
        ----------
        addresses : tuple[Address, ...]
            The nodes.

        Returns
        -------
        Position or None
            Their position, or None when they are not at one position here.
        """
        if addresses not in self._found:
            here = {
                position
                for name, first, last in addresses
                if name in self._modules
                for position in self._modules[name].positions[first:last]
            }
            self._found[addresses] = here.pop() if len(here) == 1 else None
        return self._found[addresses]


class LoweredBody:
    """The body of an imported computation, as one program lowered it.

    Parameters
    ----------
    computation : NamedComputation
        The computation.
    families : tuple[GeneratedFamily, ...]
        The families its lowering generated, in the order it asked for them.
    addresses : Mapping[Position, tuple[Address, ...]]
        For each source position in the computation, the nodes of the
        modules' syntax that are written there.
    references : frozenset[StableId]
        The identity of every declaration of the program the body refers to,
        apart from the families generated with it.
    """

    def __init__(
        self,
        computation: NamedComputation,
        families: tuple[GeneratedFamily, ...],
        addresses: Mapping[Position, tuple[Address, ...]],
        references: frozenset[StableId],
    ) -> None:
        self.computation = computation
        self.families = families
        self.addresses = dict(addresses)
        self.references = references

    @classmethod
    def lowered(
        cls,
        computation: NamedComputation,
        families: tuple[GeneratedFamily, ...],
        place: Place,
        declares: Callable[[StableId], bool],
    ) -> LoweredBody | None:
        """The body a program has just lowered, for others to use.

        Parameters
        ----------
        computation : NamedComputation
            The computation.
        families : tuple[GeneratedFamily, ...]
            The families its lowering generated.
        place : Place
            Where the program holds the modules.
        declares : Callable[[StableId], bool]
            Whether the program declares an identity.

        Returns
        -------
        LoweredBody or None
            The body, or None when a position in it is not one of the
            modules' syntax, as in an instance the meta phase writes at the
            root's request.
        """
        positions, named = _read(computation)
        addresses = {position: place.addresses(position) for position in positions}
        if not all(addresses.values()):
            return None
        generated = {
            id_
            for family, constructors in families
            for id_ in (
                family.id,
                family.type_constructor.id,
                *(item.id for item in constructors),
            )
        }
        references = frozenset(filter(declares, named - generated))
        return cls(computation, families, addresses, references)

    def at(self, place: Place) -> NamedComputation | None:
        """The computation as a program that holds the modules lowers it.

        Parameters
        ----------
        place : Place
            Where the program holds them.

        Returns
        -------
        NamedComputation or None
            The same body with the source positions its syntax has there. A
            kernel recheck it has passed stands, since a recheck reads no
            origin. None when nodes that share a position in the body no
            longer do, so that the body does not say which one it means.
        """
        there: dict[Position, Position] = {}
        for position, addresses in self.addresses.items():
            found = place.position(addresses)
            if found is None:
                return None
            there[position] = found
        moved = _Relocation(place.root, place.file, there).computation(self.computation)
        if moved is not self.computation:
            carry_reads(self.computation, moved)
        mark_reused(moved)
        return moved


def _read(body: NamedComputation) -> tuple[set[Position], set[StableId]]:
    """The source positions and the identities a body names.

    Parameters
    ----------
    body : NamedComputation
        The body.

    Returns
    -------
    tuple[set[Position], set[StableId]]
        The positions, without origins that name no line, and the
        identities.
    """
    positions: set[Position] = set()
    named: set[StableId] = set()
    seen: set[int] = set()
    pending: list[HeldValue] = [body]
    while pending:
        value = pending.pop()
        if isinstance(value, tuple):
            pending.extend(value)
        elif isinstance(value, SourceOrigin):
            if value.line:
                positions.add((value.line, value.column))
        elif isinstance(value, StableId):
            named.add(value)
        elif isinstance(value, QiecModel) and id(value) not in seen:
            seen.add(id(value))
            pending.extend(getattr(value, name) for name in type(value).__field_specs__)
    return positions, named


class _Relocation:
    """One rewriting of a body's source origins.

    Parameters
    ----------
    root : str
        The root module the origins are to record.
    file : str
        The file they are to record.
    positions : Mapping[Position, Position]
        The new position of each position in the body.
    """

    def __init__(
        self, root: str, file: str, positions: Mapping[Position, Position]
    ) -> None:
        self._root = root
        self._file = file
        self._positions = positions
        self._done: dict[int, tuple[QiecModel, QiecModel]] = {}

    def computation(self, computation: NamedComputation) -> NamedComputation:
        """Rewrite a computation.

        Parameters
        ----------
        computation : NamedComputation
            The computation.

        Returns
        -------
        NamedComputation
            The computation with every origin moved, the same object when
            none moves.
        """
        changed = self._fields(computation)
        return computation.with_(**changed) if changed else computation

    def _fields(self, node: QiecModel) -> dict[str, HeldValue]:
        """The fields of a node that change.

        Parameters
        ----------
        node : QiecModel
            The node.

        Returns
        -------
        dict[str, HeldValue]
            Each field that holds an origin, at any depth, rewritten.
        """
        changed: dict[str, HeldValue] = {}
        for name in type(node).__field_specs__:
            old: HeldValue = getattr(node, name)
            new = self._value(old)
            if new is not old:
                changed[name] = new
        return changed

    def _value(self, value: HeldValue) -> HeldValue:
        """Rewrite a part of a body.

        Parameters
        ----------
        value : HeldValue
            The part.

        Returns
        -------
        HeldValue
            The part with every origin moved, the same object when it holds
            none.
        """
        if isinstance(value, tuple):
            items = tuple(self._value(item) for item in value)
            same = all(new is old for new, old in zip(items, value, strict=True))
            return value if same else items
        if isinstance(value, SourceOrigin):
            return self._origin(value)
        if not isinstance(value, QiecModel):
            return value
        done = self._done.get(id(value))
        if done is None:
            changed = self._fields(value)
            done = (value, value.with_(**changed) if changed else value)
            self._done[id(value)] = done
        return done[1]

    def _origin(self, origin: SourceOrigin) -> SourceOrigin:
        """Rewrite one origin.

        Parameters
        ----------
        origin : SourceOrigin
            The origin.

        Returns
        -------
        SourceOrigin
            The origin in the root and file, at its position there.
        """
        line, column = origin.line, origin.column
        if line:
            line, column = self._positions[line, column]
        if (origin.module, origin.file, origin.line, origin.column) == (
            self._root,
            self._file,
            line,
            column,
        ):
            return origin
        return origin.with_(
            module=self._root, file=self._file, line=line, column=column
        )


class ImportedBodies:
    """The closures of the modules one program imports.

    Parameters
    ----------
    imported : ImportedCode or None
        The program's modules, or None for a program without imports.
    statements : Iterable[Statement]
        The program's statements once the meta phase has run.
    root : str
        The root's module name.
    file : str
        The root's file.
    context : Mapping[str, CoreJson]
        What else of the program decides how its bodies are lowered.
    """

    def __init__(
        self,
        imported: ImportedCode | None,
        statements: Iterable[Statement],
        *,
        root: str,
        file: str,
        context: Mapping[str, CoreJson],
    ) -> None:
        modules = () if imported is None else imported.modules[1:]
        self._modules: dict[str, ImportedModule] = {item.name: item for item in modules}
        self._root = root
        self._file = file
        self._closures: dict[str, str | None] = {}
        self._places: dict[str, Place] = {}
        own: dict[str, list[Statement]] = {name: [] for name in self._modules}
        beside: list[CoreJson] = []
        if modules:
            for statement in statements:
                if isinstance(statement, QiecComputationDecl) and statement.of_prelude:
                    # spliced in with whichever module needs it first
                    continue
                names = _names(statement)
                line = getattr(statement, "line", 0)
                owner = self._holding(line)
                if owner is not None:
                    own[owner].append(statement)
                elif not line or not _is_the_roots_own(statement, names):
                    beside.append(canonical_syntax(statement))
        self._own: dict[str, str] = {}
        self._interface: dict[str, str] = {}
        for name, items in own.items():
            whole: list[CoreJson] = []
            interface: list[CoreJson] = []
            for item in items:
                text = canonical_syntax(item)
                whole.append(text)
                if isinstance(item, QiecComputationDecl):
                    # A call is nominal. Keep all fields which can affect its
                    # type, including future additions to the declaration.
                    interface.append(
                        {
                            key: canonical_syntax(getattr(item, key))
                            for key in type(item).__field_specs__
                            if key not in POSITION_FIELDS
                            and key not in ("body", "locals")
                        }
                    )
                else:
                    interface.append(text)
            self._own[name] = tagged_digest("module-statements", {"statements": whole})
            self._interface[name] = tagged_digest(
                "module-interface", {"statements": interface}
            )
        self._syntax = {name: ModuleSyntax(tuple(items)) for name, items in own.items()}
        self._context: dict[str, CoreJson] = {**context, "beside": beside}

    def _holding(self, line: int) -> str | None:
        """The imported module a flat line is in.

        Parameters
        ----------
        line : int
            The line.

        Returns
        -------
        str or None
            Its path, or None for a line of the root or of no module.
        """
        for name, module in self._modules.items():
            if module.lines.holds(line):
                return name
        return None

    def find(self, name: str) -> tuple[str, Place] | None:
        """The closure a computation's body is held under, with its modules' place.

        Parameters
        ----------
        name : str
            The computation's flat name.

        Returns
        -------
        tuple[str, Place] or None
            The digest of all its module can read (`HeldBodies` holds the
            module's bodies under it, each by its flat name) and the place,
            or None for a computation whose body may
            read more than its module can reach: the root's, a functor
            application's, whose arguments may be the root's, and one of a
            module that reaches a hole.
        """
        owner = self._declaring(name)
        closure = None if owner is None else self._closure(owner)
        if owner is None or closure is None:
            return None
        if owner not in self._places:
            # An edit can move every later node of an imported file. A
            # body carrying any of those positions must be lowered afresh.
            self._places[owner] = Place(
                self._root,
                self._file,
                {
                    item: self._syntax[item]
                    for item in (owner, *self._modules[owner].imports)
                },
                owner=owner,
            )
        return closure, self._places[owner]

    def _declaring(self, name: str) -> str | None:
        """The imported source module a flat name's declaration is in.

        Parameters
        ----------
        name : str
            The flat name.

        Returns
        -------
        str or None
            The path of the source module, which is a prefix of the path of
            each module declared in it; None for the root's and for a functor
            application's.
        """
        path, _ = split_module(name)
        if path is None or "(" in path:
            return None
        while path not in self._modules:
            path, separator, _ = path.rpartition(MEMBER_SEPARATOR)
            if not separator:
                return None
        return path

    def _closure(self, name: str) -> str | None:
        """The digest of all a module's code can read.

        Parameters
        ----------
        name : str
            The module's path.

        Returns
        -------
        str or None
            The digest of its statements and the interfaces of its dependencies.
            None when it reaches a hole.
        """
        if name not in self._closures:
            reach = (name, *self._modules[name].imports)
            self._closures[name] = (
                tagged_digest(
                    "module-closure",
                    {
                        **self._context,
                        "owner": [name, self._own[name]],
                        "interfaces": [
                            [item, self._interface[item]] for item in reach[1:]
                        ],
                    },
                )
                if all(item in self._own for item in reach)
                else None
            )
        return self._closures[name]


def _names(statement: Statement) -> tuple[str, ...]:
    """The names a statement is written to declare.

    Parameters
    ----------
    statement : Statement
        The statement.

    Returns
    -------
    tuple[str, ...]
        Its ``name``, or its ``names`` where one statement declares several;
        empty for a statement that has neither.
    """
    name = getattr(statement, "name", None)
    if isinstance(name, str) and name:
        return (name,)
    names = getattr(statement, "names", ())
    if isinstance(names, tuple):
        return tuple(item for item in names if isinstance(item, str))
    return ()


def _is_the_roots_own(statement: Statement, names: tuple[str, ...]) -> bool:
    """Whether a statement on the root's lines concerns the root's code alone.

    Parameters
    ----------
    statement : Statement
        The statement.
    names : tuple[str, ...]
        The names it declares.

    Returns
    -------
    bool
        True for one that declares bare names, and for an ``export`` of the
        root's result. False for one that declares a name in another module
        or a name such as ``Int.eq``, an instance at a builtin type that the
        root's code supplies for the whole program, and for one that
        declares nothing, since what it is about may be imported.
    """
    if isinstance(statement, ExportDecl):
        return True
    return bool(names) and all(
        split_module(name)[0] is None and MEMBER_SEPARATOR not in name for name in names
    )


type ModuleBodies = Mapping[str, LoweredBody]
"""The lowered bodies of one module, by flat name."""


class HeldBodies(Protocol):
    """Where the lowered bodies of imported modules are held."""

    def bodies(self, closure: str) -> ModuleBodies:
        """The bodies held under a module's closure.

        Parameters
        ----------
        closure : str
            The digest of all the module can read (`ImportedBodies.find`).

        Returns
        -------
        ModuleBodies
            The bodies, empty when no program has lowered one.
        """
        ...

    def keep(self, closure: str, bodies: ModuleBodies) -> None:
        """Hold bodies beside those the closure has.

        Parameters
        ----------
        closure : str
            The closure.
        bodies : ModuleBodies
            The bodies.
        """
        ...


class ProcessBodies:
    """Lowered bodies held for the life of the process.

    Parameters
    ----------
    limit : int
        How many closures are held; the one used longest ago goes first.
    """

    def __init__(self, limit: int = 1024) -> None:
        self._limit = limit
        self._held: OrderedDict[str, dict[str, LoweredBody]] = OrderedDict()

    def bodies(self, closure: str) -> ModuleBodies:
        """The bodies held under a module's closure.

        Parameters
        ----------
        closure : str
            The closure.

        Returns
        -------
        ModuleBodies
            The bodies, empty when no program has lowered one.
        """
        held = self._held.get(closure)
        if held is None:
            return {}
        self._held.move_to_end(closure)
        return held

    def keep(self, closure: str, bodies: ModuleBodies) -> None:
        """Hold bodies beside those the closure has.

        Parameters
        ----------
        closure : str
            The closure.
        bodies : ModuleBodies
            The bodies.
        """
        self._held.setdefault(closure, {}).update(bodies)
        self._held.move_to_end(closure)
        while len(self._held) > self._limit:
            self._held.popitem(last=False)


_HELD: ContextVar[HeldBodies] = ContextVar("held_bodies", default=ProcessBodies())


def held_bodies() -> HeldBodies:
    """The holder of lowered bodies in the current context.

    Returns
    -------
    HeldBodies
        The holder a command installed, or the process's own.
    """
    return _HELD.get()


@contextmanager
def using_held_bodies(holder: HeldBodies) -> Iterator[None]:
    """Hold lowered bodies in ``holder`` within the block.

    Parameters
    ----------
    holder : HeldBodies
        The holder.

    Yields
    ------
    None
        Control, with ``holder`` installed.
    """
    token = _HELD.set(holder)
    try:
        yield
    finally:
        _HELD.reset(token)


BODIES_FORMAT = "imported-bodies/v1"
"""The layout of stored bodies; a payload of another layout is made again."""


def encode_bodies(bodies: ModuleBodies) -> bytes:
    """The data-only stored form of one module's lowered bodies.

    The bodies and the families they generated are one QIEC node table
    (`quivers.qiec.serialization.to_shared_data`). What a kernel recheck
    read is left out, so a body read back is rechecked where it is first
    used.

    Parameters
    ----------
    bodies : ModuleBodies
        The bodies.

    Returns
    -------
    bytes
        UTF-8 JSON text.

    Raises
    ------
    SerializationError
        If a body does not read back as itself.
    """
    names = sorted(bodies)
    payload = json.dumps(
        {
            "format": BODIES_FORMAT,
            "names": names,
            "positions": [
                [
                    [*position, nodes]
                    for position, nodes in bodies[name].addresses.items()
                ]
                for name in names
            ],
            "terms": to_shared_data(
                tuple(
                    (
                        bodies[name].computation,
                        bodies[name].families,
                        tuple(sorted(bodies[name].references, key=str)),
                    )
                    for name in names
                )
            ),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    back = decode_bodies(payload)
    for name in names:
        body, read = bodies[name], back[name]
        if (
            read.computation != body.computation
            or read.families != body.families
            or read.addresses != body.addresses
            or read.references != body.references
        ):
            raise SerializationError(
                f"the body of {name!r} changed during its stored serialization"
            )
    return payload


def decode_bodies(payload: bytes) -> dict[str, LoweredBody]:
    """Read the stored form of one module's bodies (`encode_bodies`).

    Parameters
    ----------
    payload : bytes
        The stored form.

    Returns
    -------
    dict[str, LoweredBody]
        The bodies, by flat name.

    Raises
    ------
    SerializationError
        If the payload is not stored bodies of this layout.
    """
    try:
        data = json.loads(payload)
        if data["format"] != BODIES_FORMAT:
            raise SerializationError(f"stored bodies of layout {data['format']!r}")
        terms = from_shared_data(data["terms"])
        if not isinstance(terms, tuple):
            raise SerializationError("the stored bodies are not a table")
        found: dict[str, LoweredBody] = {}
        for name, positions, (computation, families, references) in zip(
            data["names"], data["positions"], terms, strict=True
        ):
            if (
                not isinstance(computation, NamedComputation)
                or computation.name != name
            ):
                raise SerializationError(f"no computation is stored for {name!r}")
            body = LoweredBody(
                computation,
                families,
                {
                    (line, column): tuple(
                        (module, first, last) for module, first, last in nodes
                    )
                    for line, column, nodes in positions
                },
                frozenset(references),
            )
            if not _read(computation)[0] <= body.addresses.keys():
                raise SerializationError(f"{name!r} is stored without its positions")
            found[name] = body
        return found
    except SerializationError:
        raise
    except (
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
        dx.ValidationError,
    ) as error:
        raise SerializationError(f"not stored bodies: {error}") from error


__all__ = [
    "GeneratedFamily",
    "HeldBodies",
    "ImportedBodies",
    "LoweredBody",
    "ModuleBodies",
    "Place",
    "ProcessBodies",
    "decode_bodies",
    "encode_bodies",
    "held_bodies",
    "using_held_bodies",
]
