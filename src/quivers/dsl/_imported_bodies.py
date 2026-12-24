"""Bodies of imported modules, lowered once and used by every program that imports them.

The lowering of an imported computation reads its own declaration, the
declarations of its module, and those of the modules that module can reach.
Its key digests all of them, so a program in which they are the same takes
the body lowered for another and places it at the lines its modules have
there. An edit to any of those modules changes the key. The digests leave
source positions out, and what a program puts before or beside a module
moves its lines and nothing else.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable, Mapping

from quivers._values import HeldValue
from quivers.dsl.ast_nodes import ExportDecl, Statement
from quivers.dsl.ast_nodes.module import ImportedCode, ImportedModule, LineSpan
from quivers.dsl.meta.provenance import canonical_syntax
from quivers.qiec._models import QiecModel
from quivers.qiec._recheck_reads import carry_reads
from quivers.qiec.content_hash import CoreJson, tagged_digest
from quivers.qiec.declarations import ConstructorDecl, FamilyDecl
from quivers.qiec.identifiers import SourceOrigin
from quivers.qiec.module import NamedComputation
from quivers.qiec.names import MEMBER_SEPARATOR, split_module

type GeneratedFamily = tuple[FamilyDecl, tuple[ConstructorDecl, ...]]
"""A family a body's lowering generated, with its constructors."""


class Place:
    """Where a program holds the modules a body's source positions are in.

    Parameters
    ----------
    root : str
        The root's module name, which every origin records.
    file : str
        The root's file, which every origin records.
    lines : Mapping[str, LineSpan]
        The lines of each module in the flat program, by module path.
    """

    def __init__(self, root: str, file: str, lines: Mapping[str, LineSpan]) -> None:
        self.root = root
        self.file = file
        self.lines = dict(lines)

    def moved(self, line: int, other: Place) -> int:
        """The line of another place that holds the same source line.

        Parameters
        ----------
        line : int
            A line of this place.
        other : Place
            A place of the same modules.

        Returns
        -------
        int
            The line there.

        Raises
        ------
        ValueError
            If the line is in none of the modules.
        """
        for name, span in self.lines.items():
            if span.holds(line):
                return line - span.first + other.lines[name].first
        raise ValueError(f"flat line {line} is in none of {', '.join(self.lines)}")

    def covers(self, computation: NamedComputation) -> bool:
        """Whether every source position of a body is in one of the modules.

        Parameters
        ----------
        computation : NamedComputation
            The body.

        Returns
        -------
        bool
            False for a body with a position elsewhere, as an instance has
            that the meta phase writes at the root's request for it.
        """
        return all(
            any(span.holds(line) for span in self.lines.values())
            for line in _source_lines(computation)
        )

    def agrees(self, other: Place) -> bool:
        """Whether a body has the same source origins at another place.

        Parameters
        ----------
        other : Place
            A place of the same modules.

        Returns
        -------
        bool
            True when the root, its file and every module's lines agree.
        """
        return (
            self.root == other.root
            and self.file == other.file
            and self.lines == other.lines
        )


def _source_lines(body: NamedComputation) -> set[int]:
    """The flat lines the origins of a body name.

    Parameters
    ----------
    body : NamedComputation
        The body.

    Returns
    -------
    set[int]
        The lines, without those of origins that name none.
    """
    lines: set[int] = set()
    seen: set[int] = set()
    pending: list[HeldValue] = [body]
    while pending:
        value = pending.pop()
        if isinstance(value, tuple):
            pending.extend(value)
        elif isinstance(value, SourceOrigin):
            if value.line:
                lines.add(value.line)
        elif isinstance(value, QiecModel) and id(value) not in seen:
            seen.add(id(value))
            pending.extend(getattr(value, name) for name in type(value).__field_specs__)
    return lines


class LoweredBody:
    """The body of an imported computation, as one program lowered it.

    Parameters
    ----------
    computation : NamedComputation
        The computation.
    families : tuple[GeneratedFamily, ...]
        The families its lowering generated, in the order it asked for them.
    place : Place
        Where that program holds the modules its origins are in.
    """

    def __init__(
        self,
        computation: NamedComputation,
        families: tuple[GeneratedFamily, ...],
        place: Place,
    ) -> None:
        self.computation = computation
        self.families = families
        self.place = place

    def at(self, place: Place) -> NamedComputation:
        """The computation as a program with its modules elsewhere lowers it.

        Parameters
        ----------
        place : Place
            Where that program holds them.

        Returns
        -------
        NamedComputation
            The same body with its source origins there. A kernel recheck
            it has passed stands, since a recheck reads no origin.
        """
        if self.place.agrees(place):
            return self.computation
        moved = _Relocation(self.place, place).computation(self.computation)
        carry_reads(self.computation, moved)
        return moved


class _Relocation:
    """One rewriting of a body's source origins from one place to another.

    Parameters
    ----------
    here : Place
        Where the origins are.
    there : Place
        Where they belong.
    """

    def __init__(self, here: Place, there: Place) -> None:
        self._here = here
        self._there = there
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
            The computation with every origin moved.

        Raises
        ------
        ValueError
            If an origin's line is in none of the modules.
        """
        return computation.with_(**self._fields(computation))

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
            return value.with_(
                module=self._there.root,
                file=self._there.file,
                line=self._here.moved(value.line, self._there)
                if value.line
                else value.line,
            )
        if not isinstance(value, QiecModel):
            return value
        done = self._done.get(id(value))
        if done is None:
            changed = self._fields(value)
            done = (value, value.with_(**changed) if changed else value)
            self._done[id(value)] = done
        return done[1]


class ImportedBodies:
    """The keys of the imported computations of one program.

    Parameters
    ----------
    imported : ImportedCode or None
        The program's modules, or None for a program without imports.
    statements : Iterable[Statement]
        The program's statements once the meta phase has run.
    builtin_instances : frozenset[str]
        The instances at builtin types the meta-phase library generated. One
        is spliced in with whichever module needs it first and is the same
        declaration in every program, so it enters no digest.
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
        builtin_instances: frozenset[str],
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
        own: dict[str, list[CoreJson]] = {name: [] for name in self._modules}
        beside: list[CoreJson] = []
        if modules:
            for statement in statements:
                names = _names(statement)
                if names and builtin_instances.issuperset(names):
                    continue
                line = getattr(statement, "line", 0)
                owner = self._holding(line)
                if owner is not None:
                    own[owner].append(canonical_syntax(statement))
                elif not line or not _is_the_roots_own(statement, names):
                    beside.append(canonical_syntax(statement))
        self._own = {
            name: tagged_digest("module-statements", {"statements": items})
            for name, items in own.items()
        }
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

    def key(self, name: str) -> tuple[str, Place] | None:
        """The key of a computation's body, with its modules' place.

        Parameters
        ----------
        name : str
            The computation's flat name.

        Returns
        -------
        tuple[str, Place] or None
            The key and the place, or None for a computation whose body may
            read more than its module can reach: the root's, a functor
            application's, whose arguments may be the root's, and one of a
            module that reaches a hole.
        """
        owner = self._declaring(name)
        closure = None if owner is None else self._closure(owner)
        if owner is None or closure is None:
            return None
        reach = (owner, *self._modules[owner].imports)
        lines = {item: self._modules[item].lines for item in reach}
        return (
            tagged_digest("imported-body", {"modules": closure, "name": name}),
            Place(self._root, self._file, lines),
        )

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
            The digest of its statements and of those of every module it
            reaches; None when it reaches a hole.
        """
        if name not in self._closures:
            reach = (name, *self._modules[name].imports)
            self._closures[name] = (
                tagged_digest(
                    "module-closure",
                    {
                        **self._context,
                        "modules": [[item, self._own[item]] for item in reach],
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


_BODIES: OrderedDict[str, LoweredBody] = OrderedDict()
"""The bodies lowered in this process, the latest used last."""

_LIMIT = 8192
"""How many bodies are held."""


def lowered_body(key: str) -> LoweredBody | None:
    """The body lowered before under a key.

    Parameters
    ----------
    key : str
        The key.

    Returns
    -------
    LoweredBody or None
        The body, or None when no program has lowered it.
    """
    body = _BODIES.get(key)
    if body is not None:
        _BODIES.move_to_end(key)
    return body


def keep_body(key: str, body: LoweredBody) -> None:
    """Hold a lowered body for the programs that import it next.

    Parameters
    ----------
    key : str
        Its key.
    body : LoweredBody
        The body.
    """
    _BODIES[key] = body
    while len(_BODIES) > _LIMIT:
        _BODIES.popitem(last=False)


__all__ = [
    "GeneratedFamily",
    "ImportedBodies",
    "LoweredBody",
    "Place",
    "keep_body",
    "lowered_body",
]
