"""Name resolution of one module against its imports' interfaces.

A module's scope holds, innermost first:

1. local binders (decided per token by `quivers.dsl.parser.scopes`);
2. the module's own declarations, which shadow everything imported;
3. module aliases (``import a.b as L``) and the paths of imports without an
   alias (``import a.b`` makes ``a.b.x`` reachable);
4. the names imports bring into unqualified scope: a selection list
   (``import M (x, y)``), an exclusion (``import M hiding (z)``), and every
   ``open``.

A dotted reference consumes a module prefix, then one name of that
module's interface, then the rest of the path: a member path of a
generated declaration (``G.Item``), or, for a morphism or a local value,
member accesses (``f.dagger``, ``chart.goal_weight()``). Each name
resolves to a `Symbol`, the defining module and the name there, so one
declaration reached two ways is one symbol and never ambiguous with
itself. `check_module` refuses unknown names (with near misses), private
names, names two opens make ambiguous, and malformed imports and exports.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

import didactic.api as dx

from quivers.dsl.modules.errors import (
    ModuleError,
    SourceLocation,
    module_error,
    near_misses,
)
from quivers.dsl.modules.identity import ModuleIdentity, module_display
from quivers.dsl.modules.interface import InterfaceEntry, ModuleInterface, WithheldName
from quivers.dsl.meta.library import meta_library
from quivers.dsl.modules.loader import ModuleSource
from quivers.dsl.parser.names import value_members
from quivers.dsl.parser.scopes import (
    CONSTRUCTOR_KINDS,
    Declared,
    FileNames,
    ImportedName,
    ModuleImport,
    ModuleOpen,
    Occurrence,
    admits_kinds,
)

_MODULE_NAME_KINDS: frozenset[str] = frozenset({"module", "signature"})
"""Declaration kinds whose name names the declaration and nothing else."""


def _kind_phrase(kind: str) -> str:
    """A declaration kind with its indefinite article, as a diagnostic reads it.

    Parameters
    ----------
    kind : str
        A declaration kind, such as ``record`` or ``index_map``.

    Returns
    -------
    str
        The kind spelled in words, such as ``a record`` or ``an index map``.
    """
    words = kind.replace("_", " ")
    return f"{'an' if words[0] in 'aeiou' else 'a'} {words}"


class Symbol(dx.Model):
    """A module-level name, identified by where it is declared.

    Attributes
    ----------
    module : ModuleIdentity
        The declaring module.
    name : str
        The name in that module.
    kinds : tuple[str, ...]
        Its declaration kinds.
    """

    module: ModuleIdentity
    name: str
    kinds: tuple[str, ...] = ()


type ResolutionRole = Literal["declaration", "reference", "export", "import"]
"""Why a token resolved: it declares, refers to, exports, or imports a name."""


class Resolution(dx.Model):
    """What one name token resolved to.

    Attributes
    ----------
    start, end : int
        The token's byte span.
    role : ResolutionRole
        Why the token names the symbol.
    symbol : Symbol | None
        The module-level name, or ``None`` for a local value whose only
        resolution is the split into its member accesses.
    path : tuple[str, ...]
        The member path of a declaration the symbol generates, as in the
        ``Item`` of ``G.Item``.
    members : int
        Trailing segments that select members of the referenced value.
    name_start, name_end : int
        The byte span of the segment that spells the symbol's own name,
        the span a rename rewrites.
    line, column : int
        The token's location.
    module : ModuleIdentity | None
        For a token in a module or value position that names a whole
        module (an import, an alias, a module parameter), that module;
        ``symbol`` is then ``None``.
    opened : bool
        Whether the token is a bare label of a pattern or a template that
        an ``open`` reads as the imported constructor ``symbol``. Such a
        label reads as written, and the compiler reads it as the
        constructor unless the deduction's vocabulary has the name
        (`pattern_label`).
    """

    start: int
    end: int
    role: ResolutionRole = "reference"
    symbol: Symbol | None = None
    module: ModuleIdentity | None = None
    path: tuple[str, ...] = ()
    members: int = 0
    name_start: int = 0
    name_end: int = 0
    line: int = 0
    column: int = 0
    opened: bool = False


class ResolvedImport(dx.Model):
    """One import statement and the module it names.

    Attributes
    ----------
    record : ModuleImport
        The statement.
    module : ModuleIdentity
        The imported module.
    """

    record: ModuleImport
    module: ModuleIdentity


class CheckedModule(dx.Model):
    """A module resolved against its dependencies' interfaces.

    Attributes
    ----------
    source : ModuleSource
        The module's source.
    names : FileNames
        Its name occurrences.
    resolutions : tuple[Resolution, ...]
        Every token that named a module-level name or split into member
        accesses, in source order.
    imports : tuple[ResolvedImport, ...]
        Its imports.
    interface : ModuleInterface
        What its importers see.
    region : str
        The region node of a module declared inside a file, ``""`` for
        the file's own module.
    module_identity : ModuleIdentity | None
        The identity of a module declared inside a file (its source's
        identity is the file's).
    """

    source: ModuleSource
    names: FileNames
    resolutions: tuple[Resolution, ...] = ()
    imports: tuple[ResolvedImport, ...] = ()
    interface: ModuleInterface
    region: str = ""
    module_identity: ModuleIdentity | None = None

    @property
    def identity(self) -> ModuleIdentity:
        """The module's identity.

        Returns
        -------
        ModuleIdentity
            The identity of the module, the source's for a file.
        """
        if self.module_identity is not None:
            return self.module_identity
        return self.source.identity


class _Visible(dx.Model):
    """What one import or open makes reachable."""

    module: ModuleIdentity
    entries: tuple[InterfaceEntry, ...]
    description: str
    location: SourceLocation

    def get(self, name: str) -> InterfaceEntry | None:
        for entry in self.entries:
            if entry.name == name:
                return entry
        return None


def _symbol(entry: InterfaceEntry) -> Symbol:
    return Symbol(module=entry.origin, name=entry.origin_name, kinds=entry.kinds)


class ModuleScope:
    """The module-level scope of one module, or of one region of a file.

    A region (a module or signature body, a computation with module
    parameters) resolves a name in its own scope first: its declarations,
    its module parameters, and its opens; then in the scope around it.

    Parameters
    ----------
    source : ModuleSource
        The file.
    names : FileNames
        The names of the module or region.
    interfaces : Mapping[ModuleIdentity, ModuleInterface]
        The interfaces of the modules its imports and parameters name.
    imports : tuple[ResolvedImport, ...]
        Its imports (a file's only).
    private_names : Mapping[ModuleIdentity, frozenset[str]]
        The names each imported module declares without exporting.
    identity : ModuleIdentity | None
        The identity of the module the scope declares names of; the
        source's when omitted.
    parent : ModuleScope | None
        The enclosing scope of a region.
    parameters : Mapping[str, tuple[ModuleIdentity, ModuleInterface]]
        The region's module parameters, each with its identity and the
        interface its signature gives it.
    inherited : Mapping[str, tuple[str, ...]]
        Names a signature region has as its own without declaring them:
        the items of the signatures it includes, each with its kinds.
    """

    def __init__(
        self,
        source: ModuleSource,
        names: FileNames,
        interfaces: Mapping[ModuleIdentity, ModuleInterface],
        imports: tuple[ResolvedImport, ...],
        private_names: Mapping[ModuleIdentity, frozenset[str]],
        *,
        identity: ModuleIdentity | None = None,
        parent: ModuleScope | None = None,
        parameters: Mapping[str, tuple[ModuleIdentity, ModuleInterface]] | None = None,
        inherited: Mapping[str, tuple[str, ...]] | None = None,
    ) -> None:
        self.source = source
        self.inherited: dict[str, tuple[str, ...]] = dict(inherited or {})
        self.names = names
        self.identity: ModuleIdentity = (
            identity if identity is not None else source.identity
        )
        self.parent = parent
        self.interfaces = dict(interfaces)
        self.private_names = private_names
        self.own: dict[str, tuple[Declared, ...]] = {}
        for item in names.declarations:
            self.own[item.name] = (*self.own.get(item.name, ()), item)
        for declared in self.own.values():
            self._refuse_module_name_reuse(declared)
        self.aliases: dict[str, _Visible] = {}
        self.paths: dict[tuple[str, ...], _Visible] = {}
        self.unqualified: dict[str, list[tuple[InterfaceEntry, _Visible]]] = {}
        self.imports = imports
        for name, (module, interface) in (parameters or {}).items():
            if name in self.own:
                raise module_error(
                    "module-alias-clash",
                    f"{name!r} names both a module parameter and a declaration "
                    "of the module",
                    self.location(0, 0),
                )
            self.interfaces[module] = interface
            self.aliases[name] = _Visible(
                module=module,
                entries=interface.entries,
                description=f"module parameter {name}",
                location=self.location(0, 0),
            )
        for resolved in imports:
            self._add_import(resolved)
        for record in names.opens:
            self._add_open(record)

    # -- construction -----------------------------------------------------

    def location(self, line: int, column: int) -> SourceLocation:
        return SourceLocation(file=self.source.label, line=line, column=column)

    def _refuse_module_name_reuse(self, declared: tuple[Declared, ...]) -> None:
        """Refuse a name that names a module and another declaration.

        A module's or a signature's name names that module or signature
        only: a token reading it reads the module, so another declaration
        of the name in one region could never be reached. The refusal is
        at the later of the two declarations, with the earlier as its
        related location.

        Parameters
        ----------
        declared : tuple[Declared, ...]
            The declarations of one name in this scope.

        Raises
        ------
        ModuleError
            With code ``module-alias-clash``, if one statement of a region
            declares the name as a module or a signature and another
            statement of that region declares it too.
        """
        ordered = sorted(declared, key=lambda item: item.start)
        for later_index, later in enumerate(ordered):
            for earlier in ordered[:later_index]:
                if (
                    earlier.region != later.region
                    or earlier.statement == later.statement
                ):
                    continue
                kinds = {earlier.kind, later.kind}
                if not kinds & _MODULE_NAME_KINDS:
                    continue
                owner = "module" if "module" in kinds else "signature"
                raise module_error(
                    "module-alias-clash",
                    f"{later.name!r} names both {_kind_phrase(earlier.kind)}, declared "
                    f"at line {earlier.line}, and {_kind_phrase(later.kind)}; the name "
                    f"of a {owner} names nothing else in its scope",
                    self.location(later.line, later.column),
                    related=(self.location(earlier.line, earlier.column),),
                )

    def _selected(
        self,
        module: ModuleIdentity,
        entries: tuple[InterfaceEntry, ...],
        items: tuple[ImportedName, ...] | None,
        hidden: tuple[ImportedName, ...],
    ) -> tuple[InterfaceEntry, ...]:
        public = {entry.name: entry for entry in entries}
        for item in (*(items or ()), *hidden):
            if item.name not in public:
                raise self.unknown_member(
                    module, item.name, public, item.line, item.column
                )
        if items is not None:
            return tuple(public[item.name] for item in items)
        excluded = {item.name for item in hidden}
        return tuple(entry for entry in entries if entry.name not in excluded)

    def unknown_member(
        self,
        module: ModuleIdentity,
        name: str,
        public: Mapping[str, InterfaceEntry] | tuple[str, ...],
        line: int,
        column: int,
    ) -> ModuleError:
        display = module_display(module)
        if name in self.private_names.get(module, frozenset()):
            return module_error(
                "name-private",
                f"{name!r} is private to module {display}; export it there to "
                "use it here",
                self.location(line, column),
            )
        return module_error(
            "name-unknown",
            f"module {display} exports no {name!r}",
            self.location(line, column),
            suggestions=near_misses(name, public),
        )

    def _add_import(self, resolved: ResolvedImport) -> None:
        record = resolved.record
        interface = self.interfaces[resolved.module]
        location = self.location(record.line, record.column)
        selected = self._selected(
            resolved.module, interface.entries, record.items, record.hidden
        )
        visible = _Visible(
            module=resolved.module,
            entries=selected,
            description=f"import {record.path}",
            location=location,
        )
        if record.alias is not None:
            if record.alias in self.aliases or record.alias in self.own:
                raise module_error(
                    "module-alias-clash",
                    f"{record.alias!r} already names "
                    + ("a declaration" if record.alias in self.own else "an import")
                    + " of this module",
                    self.location(record.line, record.column),
                )
            self.aliases[record.alias] = visible
        else:
            segments = tuple(record.path.split("."))
            if segments[0] in self.own:
                raise module_error(
                    "module-alias-clash",
                    f"{segments[0]!r} names a declaration of this module and "
                    f"begins the imported path {record.path}; import it with "
                    f"`import {record.path} as ...`",
                    location,
                )
            self.paths[segments] = visible
        if record.items is not None or record.hidden:
            for entry in selected:
                self.unqualified.setdefault(entry.name, []).append((entry, visible))

    def _add_open(self, record: ModuleOpen) -> None:
        target = self.module_named(record.module)
        if target is None:
            known = (*self.aliases, *(".".join(path) for path in self.paths))
            raise module_error(
                "open-unknown",
                f"`open {record.module}` names no imported module",
                self.location(record.line, record.column),
                suggestions=near_misses(record.module, known),
            )
        selected = self._selected(
            target.module, target.entries, record.items, record.hidden
        )
        visible = _Visible(
            module=target.module,
            entries=selected,
            description=f"open {record.module}",
            location=self.location(record.line, record.column),
        )
        for entry in selected:
            self.unqualified.setdefault(entry.name, []).append((entry, visible))

    # -- lookup -----------------------------------------------------------

    def module_named(self, text: str) -> _Visible | None:
        """The import, alias, or parameter a whole module name spells."""
        scope: ModuleScope | None = self
        segments = tuple(text.split("."))
        while scope is not None:
            target = scope.aliases.get(text) or scope.paths.get(segments)
            if target is not None:
                return target
            scope = scope.parent
        return None

    def has_own(self, name: str) -> bool:
        """Whether the scope's module has a name of its own, declared or included."""
        return name in self.own or name in self.inherited

    def own_symbol(self, name: str) -> Symbol:
        return Symbol(
            module=self.identity,
            name=name,
            kinds=tuple(
                sorted(
                    {item.kind for item in self.own.get(name, ())}
                    | set(self.inherited.get(name, ()))
                )
            ),
        )

    def unqualified_symbol(
        self, name: str, line: int, column: int, occurrence: Occurrence | None = None
    ) -> Symbol | None:
        """The symbol a bare name names, or ``None`` when nothing does.

        Parameters
        ----------
        name : str
            The name.
        line, column : int
            Where it is written.
        occurrence : Occurrence | None
            The token that writes it, whose position names only declarations
            of some kinds (`quivers.dsl.parser.scopes.admits_kinds`); any
            declaration when omitted.

        Returns
        -------
        Symbol | None
            The declaration.

        Raises
        ------
        ModuleError
            If two declarations the position can name are in scope.
        """
        if self.has_own(name):
            own = self.own_symbol(name)
            if occurrence is None or admits_kinds(occurrence, own.kinds):
                return own
        candidates = [
            item
            for item in self.unqualified.get(name, [])
            if occurrence is None or admits_kinds(occurrence, item[0].kinds)
        ]
        if not candidates:
            return None
        origins = {(entry.origin, entry.origin_name) for entry, _ in candidates}
        if len(origins) > 1:
            sources = sorted(
                {
                    f"{visible.description} ({module_display(entry.origin)}.{entry.origin_name})"
                    for entry, visible in candidates
                }
            )
            raise module_error(
                "name-ambiguous",
                f"{name!r} is ambiguous: it is brought into scope by "
                + " and by ".join(sources)
                + "; qualify it or exclude one with `hiding`",
                self.location(line, column),
                related=tuple(
                    sorted(
                        {visible.location for _, visible in candidates},
                        key=lambda item: (item.line, item.column),
                    )
                ),
            )
        return _symbol(candidates[0][0])

    def module_prefix(self, segments: tuple[str, ...]) -> tuple[_Visible, int] | None:
        """The import a path starts with and how many segments name it."""
        alias = self.aliases.get(segments[0])
        if alias is not None:
            return alias, 1
        for length in range(len(segments) - 1, 0, -1):
            visible = self.paths.get(segments[:length])
            if visible is not None:
                return visible, length
        return None


_Scope = ModuleScope


def _segment_spans(start: int, text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    cursor = start
    for segment in text.split("."):
        spans.append((cursor, cursor + len(segment.encode("utf-8"))))
        cursor += len(segment.encode("utf-8")) + 1
    return spans


def _split_remainder(
    occurrence: Occurrence, symbol: Symbol, remainder: tuple[str, ...]
) -> tuple[tuple[str, ...], int]:
    """Read the segments after a symbol as a member path or member accesses."""
    if not remainder:
        return (), 0
    if occurrence.position == "request":
        return remainder, 0
    members = value_members(occurrence.position, symbol.kinds, remainder)
    return remainder[: len(remainder) - members], members


def _resolve_reference(scope: _Scope, occurrence: Occurrence) -> Resolution | None:
    if occurrence.parent_kind == "deriving_class" and occurrence.field == "name":
        # A bare built-in class belongs to the meta prelude even when
        # the run-time module also uses its name.
        if occurrence.text in meta_library().computations:
            return None
    segments = occurrence.segments
    spans = _segment_spans(occurrence.start, occurrence.text)
    base = Resolution(
        start=occurrence.start,
        end=occurrence.end,
        line=occurrence.line,
        column=occurrence.column,
    )
    if occurrence.local:
        if len(segments) > 1 and occurrence.position in ("morphism", "value"):
            return base.with_(members=len(segments) - 1)
        return None
    head = segments[0]
    # A bare name reads only the declarations its position can name: an
    # instance, a type, or what is applied to values (`admits_kinds`). A
    # declaration of another namespace does not capture it, and a name no
    # declaration of its own namespace carries stays a builtin, or the
    # module's own implicit instance.
    symbol: Symbol | None = None
    consumed = 0
    # The segments the name read occupies: one, or a member path.
    named = 1
    current: ModuleScope | None = scope
    while current is not None and symbol is None:
        if current.has_own(head) and admits_kinds(
            occurrence, current.own_symbol(head).kinds
        ):
            symbol = current.own_symbol(head)
            consumed = 1
            break
        prefix = current.module_prefix(segments)
        if prefix is not None:
            visible, length = prefix
            if length == len(segments):
                if occurrence.position in ("module", "value"):
                    return base.with_(
                        module=visible.module,
                        name_start=occurrence.start,
                        name_end=occurrence.end,
                    )
                raise module_error(
                    "name-unknown",
                    f"{occurrence.text!r} names a module, not a declaration",
                    current.location(occurrence.line, occurrence.column),
                )
            interface = current.interfaces[visible.module]
            name, stated = interface.item_named(tuple(segments[length:]))
            entry = visible.get(name)
            if entry is None:
                name_line, name_column = (
                    occurrence.line,
                    occurrence.column + (spans[length][0] - occurrence.start),
                )
                if isinstance(stated, WithheldName):
                    raise module_error(
                        "name-unknown",
                        f"module {module_display(visible.module)} exports no "
                        f"{name!r}: {stated.reason}",
                        current.location(name_line, name_column),
                    )
                if interface.get(name) is not None:
                    raise module_error(
                        "name-not-imported",
                        f"{name!r} of module {module_display(visible.module)} is "
                        f"not imported by `{visible.description}`",
                        current.location(name_line, name_column),
                    )
                raise current.unknown_member(
                    visible.module,
                    name,
                    tuple(item.name for item in visible.entries),
                    name_line,
                    name_column,
                )
            symbol = _symbol(entry)
            named = len(name.split("."))
            consumed = length + named
            break
        symbol = current.unqualified_symbol(
            head, occurrence.line, occurrence.column, occurrence
        )
        consumed = 1
        current = current.parent
    if symbol is None:
        return None
    remainder = segments[consumed:]
    if occurrence.position == "request":
        if not remainder:
            return None
        path, members = remainder, 0
    else:
        path, members = _split_remainder(occurrence, symbol, remainder)
    name_start, name_end = spans[consumed - named][0], spans[consumed - 1][1]
    return base.with_(
        symbol=symbol,
        path=path,
        members=members,
        name_start=name_start,
        name_end=name_end,
    )


def resolve_occurrence(scope: ModuleScope, occurrence: Occurrence) -> Resolution | None:
    """Resolve one reference token in a scope.

    Parameters
    ----------
    scope : ModuleScope
        The scope to resolve in.
    occurrence : Occurrence
        A reference token.

    Returns
    -------
    Resolution | None
        What it names, or ``None`` when it names nothing at module level.

    Raises
    ------
    ModuleError
        On an unknown, private, or ambiguous name.
    """
    return _resolve_reference(scope, occurrence)


def _declaration_resolution(scope: _Scope, occurrence: Occurrence) -> Resolution:
    return Resolution(
        start=occurrence.start,
        end=occurrence.end,
        role="declaration",
        symbol=scope.own_symbol(occurrence.text),
        name_start=occurrence.start,
        name_end=occurrence.end,
        line=occurrence.line,
        column=occurrence.column,
    )


def _signature_line(source: str, item: Declared) -> str:
    lines = source.splitlines()
    if 0 < item.line <= len(lines):
        return lines[item.line - 1].strip()
    return ""


def _interface(
    scope: _Scope,
    resolutions: list[Resolution],
) -> ModuleInterface:
    """The public names of the module."""
    entries: dict[str, InterfaceEntry] = {}
    origins: dict[str, SourceLocation] = {}

    def add(entry: InterfaceEntry, location: SourceLocation) -> None:
        existing = entries.get(entry.name)
        if existing is not None and (
            existing.origin != entry.origin or existing.origin_name != entry.origin_name
        ):
            raise module_error(
                "export-clash",
                f"{entry.name!r} is exported twice, as "
                f"{module_display(existing.origin)}.{existing.origin_name} and as "
                f"{module_display(entry.origin)}.{entry.origin_name}",
                location,
                related=(origins[entry.name],),
            )
        if existing is None:
            entries[entry.name] = entry
            origins[entry.name] = location

    def statement_head(item: Declared) -> str:
        """The name of the first declaration in the item's statement."""
        peers = (
            peer
            for peer in scope.names.declarations
            if peer.statement == item.statement and peer.region == item.region
        )
        return min(peers, key=lambda peer: peer.start).name

    def own_entry(name: str) -> InterfaceEntry:
        declared = scope.own[name]
        statements: dict[int, Declared] = {}
        for item in declared:
            statements.setdefault(item.statement, item)
        heads = {statement_head(item) for item in declared}
        return InterfaceEntry(
            name=name,
            origin=scope.identity,
            origin_name=name,
            kinds=tuple(sorted({item.kind for item in declared})),
            signature="\n".join(
                _signature_line(scope.source.text, item) for item in declared
            ),
            docs=tuple(line for item in statements.values() for line in item.docs),
            declared_with="" if name in heads else min(heads),
        )

    for item in scope.names.declarations:
        if item.exported:
            add(own_entry(item.name), scope.location(item.line, item.column))
    for exported in scope.names.exported_names:
        if not exported.is_name:
            continue
        location = scope.location(exported.line, exported.column)
        if exported.name in scope.own:
            add(own_entry(exported.name), location)
            continue
        resolution = next(
            (item for item in resolutions if item.start == exported.start),
            None,
        )
        if resolution is None or resolution.symbol is None or resolution.path:
            candidates = (
                *scope.own,
                *scope.unqualified,
                *scope.aliases,
            )
            raise module_error(
                "export-unknown",
                f"`export {exported.name}` names no declaration of this module "
                "and no imported name",
                location,
                suggestions=near_misses(exported.name, candidates),
            )
        symbol = resolution.symbol
        origin_interface = scope.interfaces.get(symbol.module)
        origin_entry = (
            origin_interface.get(symbol.name) if origin_interface is not None else None
        )
        add(
            InterfaceEntry(
                name=exported.name.split(".")[-1],
                origin=symbol.module,
                origin_name=symbol.name,
                kinds=symbol.kinds,
                signature=origin_entry.signature if origin_entry is not None else "",
                docs=origin_entry.docs if origin_entry is not None else (),
                declared_with=origin_entry.declared_with
                if origin_entry is not None
                else "",
            ),
            location,
        )
    for resolved in scope.imports:
        if not resolved.record.reexport:
            continue
        interface = scope.interfaces[resolved.module]
        location = scope.location(resolved.record.line, resolved.record.column)
        for entry in scope._selected(
            resolved.module,
            interface.entries,
            resolved.record.items,
            resolved.record.hidden,
        ):
            add(entry, location)
    return ModuleInterface(
        identity=scope.identity,
        entries=tuple(entries[name] for name in sorted(entries)),
        dependencies=tuple(item.module for item in scope.imports),
    )


def _list_resolutions(scope: _Scope) -> list[Resolution]:
    """The names an import's or an open's list spells, as resolutions.

    Each named entry already resolved when the scope was built, so this
    only records where the list spells it.
    """
    found: list[Resolution] = []
    lists: list[tuple[ModuleIdentity, tuple[ImportedName, ...]]] = []
    for resolved in scope.imports:
        lists.append(
            (resolved.module, (*(resolved.record.items or ()), *resolved.record.hidden))
        )
    for record in scope.names.opens:
        target = scope.module_named(record.module)
        if target is not None:
            lists.append((target.module, (*(record.items or ()), *record.hidden)))
    for module, items in lists:
        interface = scope.interfaces[module]
        for item in items:
            entry = interface.get(item.name)
            if entry is None:
                continue
            found.append(
                Resolution(
                    start=item.start,
                    end=item.end,
                    role="import",
                    symbol=_symbol(entry),
                    name_start=item.start,
                    name_end=item.end,
                    line=item.line,
                    column=item.column,
                )
            )
    return found


def _check_exports(scope: _Scope) -> None:
    """Refuse an ``export`` of an expression rather than a name."""
    for exported in scope.names.exported_names:
        if not exported.is_name:
            raise module_error(
                "export-expression",
                f"`export {exported.name}` exports an expression; `export` "
                "takes a declaration or a declared name, so bind the expression "
                "with `define` and export that name",
                scope.location(exported.line, exported.column),
            )


def check_module(
    source: ModuleSource,
    names: FileNames,
    imports: tuple[ResolvedImport, ...],
    interfaces: Mapping[ModuleIdentity, ModuleInterface],
    private_names: Mapping[ModuleIdentity, frozenset[str]],
) -> CheckedModule:
    """Resolve every name of one module against its imports' interfaces.

    Only the interfaces of the module's dependencies are read, never their
    bodies; ``private_names`` serves diagnostics alone (to say that a name
    exists but is private).

    Parameters
    ----------
    source : ModuleSource
        The module's source.
    names : FileNames
        Its name occurrences.
    imports : tuple[ResolvedImport, ...]
        Its imports, each with the module it names.
    interfaces : Mapping[ModuleIdentity, ModuleInterface]
        The interface of every module it imports.
    private_names : Mapping[ModuleIdentity, frozenset[str]]
        The names each imported module declares without exporting.

    Returns
    -------
    CheckedModule
        The resolutions and the module's interface.

    Raises
    ------
    ModuleError
        On an unknown, private, unimported, or ambiguous name, a clashing
        alias, an unknown ``open``, or a malformed ``export``.
    """
    scope = _Scope(source, names, interfaces, imports, private_names)
    return _checked(scope, names)


def _checked(scope: ModuleScope, names: FileNames) -> CheckedModule:
    """Resolve every name of a scope's module or region."""
    resolutions: list[Resolution] = []
    for occurrence in names.occurrences:
        if occurrence.role == "declaration":
            resolutions.append(_declaration_resolution(scope, occurrence))
        elif occurrence.role == "reference":
            resolution = _resolve_reference(scope, occurrence)
            if resolution is not None:
                role: ResolutionRole = (
                    "export"
                    if occurrence.parent_kind == "expr_ident"
                    and any(
                        item.start == occurrence.start for item in names.exported_names
                    )
                    else "reference"
                )
                resolutions.append(resolution.with_(role=role))
        elif occurrence.role == "label":
            resolution = pattern_label(scope, occurrence)
            if resolution is not None:
                resolutions.append(resolution)
    resolutions.extend(_list_resolutions(scope))
    resolutions.sort(key=lambda item: item.start)
    _check_exports(scope)
    interface = _interface(scope, resolutions)
    return CheckedModule(
        source=scope.source,
        names=names,
        resolutions=tuple(resolutions),
        imports=scope.imports,
        interface=interface,
        module_identity=None if scope.parent is None else scope.identity,
    )


APPLIED_LABEL: tuple[str, str] = ("object_effect_apply", "effect")
"""The position of an applied head in a rule's pattern."""

PATTERN_LABELS: frozenset[tuple[str, str]] = frozenset(
    {
        APPLIED_LABEL,
        ("object_atom", "<child>"),
        ("object_term_application", "head"),
        ("object_term_application", "arguments"),
    }
)
"""The label positions that may name a data constructor.

A rule's applied heads (`APPLIED_LABEL`) and atoms, and the heads and arguments of a view's
templates and a theory's equations, which a view sends to the laws of a
deduction.
"""


CONSTRUCTOR_ARGUMENT: tuple[str, str] = ("constructor_argument", "sort")
"""The position of the sort or type of a syntax constructor's argument."""


GUARD_CALL: tuple[str, str] = ("let_call", "func")
"""The position of the head of a call, which in a rule's guard may name a
computation of the module."""


CALLED_KINDS: frozenset[str] = frozenset({"computation", "define"})
"""The kinds of declaration a rule calls, in its guard or its conclusion."""


def _guard_call(scope: _Scope, occurrence: Occurrence) -> Resolution | None:
    """Read the head of a call in a rule's guard.

    A guard is written in the deduction's language, so the head of a call
    in it is a constructor or atom of the deduction unless it names a
    computation of the module: one the module declares, one an import
    brings into scope, or a member of an imported module or a module
    parameter (``P.permitted``). Such a head resolves as a reference does
    anywhere, so the computation it names is the one the module sees.

    Parameters
    ----------
    scope : _Scope
        The scope the guard is read in.
    occurrence : Occurrence
        The head of a call in a guard.

    Returns
    -------
    Resolution | None
        The computation the head names, or ``None`` for a head of the
        deduction's language, which is read as a pattern's label is.
    """
    segments = occurrence.segments
    head, rest = segments[0], segments[1:]
    current: ModuleScope | None = scope
    while current is not None:
        if current.has_own(head):
            kinds = current.own_symbol(head).kinds
            if CALLED_KINDS.isdisjoint(kinds) and not (rest and "module" in kinds):
                return None
            return _resolve_reference(scope, occurrence)
        if rest and current.module_prefix(segments) is not None:
            return _resolve_reference(scope, occurrence)
        current = current.parent
    symbol = scope.unqualified_symbol(head, occurrence.line, occurrence.column)
    if symbol is None or rest or CALLED_KINDS.isdisjoint(symbol.kinds):
        return None
    return _resolve_reference(scope, occurrence)


def _argument_type(scope: _Scope, occurrence: Occurrence) -> Resolution | None:
    """Read a constructor argument that may be an inherited sort or a type.

    Parameters
    ----------
    scope : _Scope
        The scope of the syntax.
    occurrence : Occurrence
        The argument's name, in the value position when a syntax of
        another module may declare the sort.

    Returns
    -------
    Resolution | None
        The type of the scope the name is, unless the syntax inherits a
        sort of that name, which composition decides
        (`quivers.dsl.syntax_extension`); ``None`` when no type or more
        than one has the name, or the argument is a sort.
    """
    if occurrence.position != "value":
        return None
    try:
        return _resolve_reference(scope, occurrence.with_(position="other"))
    except ModuleError as error:
        if error.diagnostic.code != "name-ambiguous":
            raise
        return None


def pattern_label(scope: _Scope, occurrence: Occurrence) -> Resolution | None:
    """Read a label of a deduction's or a view's own language.

    A pattern's labels (`PATTERN_LABELS`), and the names in a rule's guard
    and in a condition on the terms a rule schema's variables take, are the
    deduction's vocabulary,
    its implicit variables and the data constructors its slots hold. A
    label is read where it is written, in the module that writes it:

    1. a local name, or a label whose first segment is a type the module
       declares (``Plain``, ``Mode.Plain``), is left to the compiler, which
       reads it in that module
       (`quivers.dsl.ast_nodes.deduction_parts.constructor_spellings`);
    2. a dotted label through an import (``C.Plain``, ``C.Mode.Plain``) or
       through a name an import brings into scope (``Mode.Plain`` under
       ``open C (Mode)``), or through a module this one holds, names that
       declaration, as it does anywhere;
    3. a bare label that an ``open`` or a selection list resolves to one
       imported constructor (``Plain`` under ``open C (Plain)``) reads as
       written and is recorded as opened, so the compiler reads it as that
       constructor, as it reads one the module declares, unless the
       deduction's vocabulary, possibly declared in another module, has
       the name. Two imports bringing different constructors of the name
       into scope are refused as ambiguous, as anywhere;
    4. a bare head that names a computation, one the module declares or one
       an import brings into scope, is recorded in the same way: a rule's
       conclusion calls it unless the vocabulary has the name.

    Parameters
    ----------
    scope : _Scope
        The scope the label is read in.
    occurrence : Occurrence
        A label.

    Returns
    -------
    Resolution | None
        The declaration a dotted label names, or the constructor or the
        computation a bare label reads as; ``None`` for a label the compiler
        reads in its module alone.

    Raises
    ------
    ModuleError
        If an open brings two declarations of a bare label's name into
        scope.
    """
    if occurrence.local:
        return None
    if (occurrence.parent_kind, occurrence.field) == GUARD_CALL and (
        occurrence.position == "value"
    ):
        called = _guard_call(scope, occurrence)
        if called is not None:
            return called
        occurrence = occurrence.with_(position="pattern")
    if (occurrence.parent_kind, occurrence.field) == CONSTRUCTOR_ARGUMENT:
        return _argument_type(scope, occurrence)
    if (
        occurrence.parent_kind,
        occurrence.field,
    ) not in PATTERN_LABELS and occurrence.position != "pattern":
        return None
    head, *rest = occurrence.text.split(".")
    segments = (head, *rest)
    applied = (occurrence.parent_kind, occurrence.field) == APPLIED_LABEL
    current: ModuleScope | None = scope
    while current is not None:
        if current.has_own(head):
            symbol = current.own_symbol(head)
            if rest and "module" in symbol.kinds:
                return _resolve_reference(scope, occurrence.with_(position="value"))
            if rest or not applied or CALLED_KINDS.isdisjoint(symbol.kinds):
                return None
            break
        if rest and current.module_prefix(segments) is not None:
            return _resolve_reference(scope, occurrence.with_(position="value"))
        current = current.parent
    else:
        symbol = scope.unqualified_symbol(head, occurrence.line, occurrence.column)
        if symbol is None:
            return None
        if rest:
            return _resolve_reference(scope, occurrence.with_(position="value"))
        if CONSTRUCTOR_KINDS.isdisjoint(symbol.kinds) and not (
            applied and not CALLED_KINDS.isdisjoint(symbol.kinds)
        ):
            return None
    return Resolution(
        start=occurrence.start,
        end=occurrence.end,
        symbol=symbol,
        name_start=occurrence.start,
        name_end=occurrence.end,
        line=occurrence.line,
        column=occurrence.column,
        opened=True,
    )


def file_scope(
    source: ModuleSource,
    names: FileNames,
    imports: tuple[ResolvedImport, ...],
    interfaces: Mapping[ModuleIdentity, ModuleInterface],
    private_names: Mapping[ModuleIdentity, frozenset[str]],
) -> ModuleScope:
    """The module-level scope of a file, which its regions resolve within.

    Parameters
    ----------
    source : ModuleSource
        The file.
    names : FileNames
        Its names.
    imports : tuple[ResolvedImport, ...]
        Its imports.
    interfaces : Mapping[ModuleIdentity, ModuleInterface]
        The interfaces of the modules it imports.
    private_names : Mapping[ModuleIdentity, frozenset[str]]
        The names each imported module declares without exporting.

    Returns
    -------
    ModuleScope
        The scope.

    Raises
    ------
    ModuleError
        On a clashing alias or an unknown ``open``.
    """
    return _Scope(source, names, interfaces, imports, private_names)


def check_region(
    parent: ModuleScope,
    names: FileNames,
    identity: ModuleIdentity,
    parameters: Mapping[str, tuple[ModuleIdentity, ModuleInterface]],
    region: str,
    inherited: Mapping[str, tuple[str, ...]] | None = None,
) -> tuple[CheckedModule, ModuleScope]:
    """Resolve the names of one region of a file inside its enclosing scope.

    Parameters
    ----------
    parent : ModuleScope
        The enclosing scope.
    names : FileNames
        The region's names (`FileNames.region`).
    identity : ModuleIdentity
        The module whose names the region declares.
    parameters : Mapping[str, tuple[ModuleIdentity, ModuleInterface]]
        Its module parameters, each with its identity and the interface
        its signature gives it.
    region : str
        The region node.
    inherited : Mapping[str, tuple[str, ...]] | None
        The names a signature region has from the signatures it includes,
        each with its kinds.

    Returns
    -------
    tuple[CheckedModule, ModuleScope]
        The region's resolutions and interface, and its scope (the parent
        of the regions inside it).

    Raises
    ------
    ModuleError
        On an unknown, private, or ambiguous name, or a malformed export.
    """
    scope = ModuleScope(
        parent.source,
        names,
        parent.interfaces,
        (),
        parent.private_names,
        identity=identity,
        parent=parent,
        parameters=parameters,
        inherited=inherited,
    )
    return _checked(scope, names).with_(region=region), scope


__all__ = [
    "CheckedModule",
    "Resolution",
    "ResolutionRole",
    "ResolvedImport",
    "Symbol",
    "check_module",
]
