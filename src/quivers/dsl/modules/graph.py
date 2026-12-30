"""Loading the module graph and checking it module by module.

The graph's vertices are module identities and its edges are imports. It
must be acyclic: `load_graph` follows imports depth first and refuses the
first import that closes a cycle, naming every module and import along it.
Modules are then checked in dependency order, each against the interfaces
of the modules it imports, so a module reached along two paths is loaded
and checked once.
"""

from __future__ import annotations

from collections.abc import Mapping

from quivers.dsl.modules.errors import SourceLocation, module_error, near_misses
from quivers.dsl.modules.identity import (
    HoleModule,
    ModuleIdentity,
    SourceModule,
    module_display,
    parse_module_path,
)
from quivers.dsl.modules.interface import ModuleInterface
from quivers.dsl.modules.linking import (
    HoleDeclaration,
    LinkDeclaration,
    check_well_founded,
    hole_closure,
    hole_interface,
    hole_of,
    hole_records,
    link_records,
    resolve_signature,
)
from quivers.dsl.modules.loader import ModuleLoader, ModuleSource
from quivers.dsl.modules.resolve import CheckedModule, ResolvedImport, check_module
from quivers.dsl.parser._registry import _Tree
from quivers.dsl.parser.core import file_names, parse_tree
from quivers.dsl.parser.scopes import CONSTRUCTOR_KINDS, FileNames, ImportedName


class LoadedModule:
    """A module's source, parse tree, and names, before checking.

    Parameters
    ----------
    source : ModuleSource
        The source.
    tree : _Tree
        Its parse tree.
    names : FileNames
        Its name occurrences.
    """

    def __init__(self, source: ModuleSource, tree: _Tree, names: FileNames) -> None:
        self.source = source
        self.tree = tree
        self.names = names


class ModuleGraph:
    """A loaded, acyclic, checked module graph.

    Parameters
    ----------
    root : ModuleIdentity
        The module the graph was loaded from.
    order : tuple[ModuleIdentity, ...]
        Every module, each after the modules it imports; the root is last.
    loaded : Mapping[ModuleIdentity, LoadedModule]
        Each module's source, tree, and names.
    checked : Mapping[ModuleIdentity, CheckedModule]
        Each module's resolutions and interface.
    holes : Mapping[HoleModule, HoleDeclaration]
        The package's holes, each with the signature it is checked against.
    hole_interfaces : Mapping[HoleModule, ModuleInterface]
        What a module importing a hole sees: its signature's items.
    links : Mapping[HoleModule, LinkDeclaration]
        The holes the graph fills, each with its filler.
    """

    def __init__(
        self,
        root: ModuleIdentity,
        order: tuple[ModuleIdentity, ...],
        loaded: Mapping[ModuleIdentity, LoadedModule],
        checked: Mapping[ModuleIdentity, CheckedModule],
        holes: Mapping[HoleModule, HoleDeclaration] | None = None,
        hole_interfaces: Mapping[HoleModule, ModuleInterface] | None = None,
        links: Mapping[HoleModule, LinkDeclaration] | None = None,
    ) -> None:
        self.root = root
        self.order = order
        self.loaded = dict(loaded)
        self.checked = dict(checked)
        self.holes = dict(holes or {})
        self.hole_interfaces = dict(hole_interfaces or {})
        self.links = dict(links or {})

    def interface(self, identity: ModuleIdentity) -> ModuleInterface:
        """The interface of one module of the graph, or of one of its holes.

        Parameters
        ----------
        identity : ModuleIdentity
            The module or hole.

        Returns
        -------
        ModuleInterface
            Its public names.
        """
        if isinstance(identity, HoleModule):
            return self.hole_interfaces[identity]
        return self.checked[identity].interface

    def imports_of(self, identity: ModuleIdentity) -> tuple[ModuleIdentity, ...]:
        """The modules and holes a module imports directly.

        Parameters
        ----------
        identity : ModuleIdentity
            A module of the graph.

        Returns
        -------
        tuple[ModuleIdentity, ...]
            Its imports, in order.
        """
        return tuple(item.module for item in self.checked[identity].imports)

    def flat_offsets(self) -> dict[ModuleIdentity, int]:
        """Where each module's lines start in the graph's flat program.

        The root's lines come first, then every other module's in
        dependency order, without a gap, so line ``n`` of a module is the
        flat line ``offset + n``.

        Returns
        -------
        dict[ModuleIdentity, int]
            Each module's offset, the root's first.
        """
        offsets: dict[ModuleIdentity, int] = {}
        end = 0
        for identity in (
            self.root,
            *(identity for identity in self.order if identity != self.root),
        ):
            offsets[identity] = end
            end += self.loaded[identity].source.line_count()
        return offsets

    def fillings(self) -> dict[HoleModule, ModuleIdentity]:
        """The filler of each filled hole.

        Returns
        -------
        dict[HoleModule, ModuleIdentity]
            The fillings.
        """
        return {hole: link.filler for hole, link in self.links.items()}

    def hole_closure(self) -> dict[ModuleIdentity, tuple[HoleModule, ...]]:
        """The holes each module needs (see `linking.hole_closure`).

        Returns
        -------
        dict[ModuleIdentity, tuple[HoleModule, ...]]
            Each module's holes, sorted by path.
        """
        return hole_closure(
            self.order,
            {identity: self.imports_of(identity) for identity in self.order},
            self.fillings(),
        )


def _location(source: ModuleSource, line: int, column: int) -> SourceLocation:
    return SourceLocation(file=source.label, line=line, column=column)


def load_source(source: ModuleSource) -> LoadedModule:
    """Parse a module's source and collect its names.

    Parameters
    ----------
    source : ModuleSource
        The source.

    Returns
    -------
    LoadedModule
        Its tree and names, unresolved.

    Raises
    ------
    ParseError
        If the text does not parse.
    """
    tree = parse_tree(source.text, source.label)
    return LoadedModule(source, tree, file_names(tree, source.label))


def _found(
    loader: ModuleLoader, path: tuple[str, ...], text: str, location: SourceLocation
) -> ModuleSource:
    found: tuple[ModuleSource, ...] = loader.find(path)
    if not found:
        raise module_error(
            "module-unknown",
            f"no module {text}",
            location,
            suggestions=near_misses(text, loader.available()),
        )
    if len(found) > 1:
        raise module_error(
            "module-ambiguous-path",
            f"module {text} is provided by "
            + " and by ".join(item.label for item in found),
            location,
        )
    return next(iter(found))


def _reachable(
    root: ModuleIdentity,
    cache: dict[ModuleIdentity, LoadedModule],
    loader: ModuleLoader,
    hole_paths: frozenset[tuple[str, ...]],
    extra: tuple[tuple[str, ...], ...],
) -> list[ModuleIdentity]:
    """Every module the root reaches, loading each once, holes excluded.

    Imports that name no module are skipped here; the checked load
    reports them.
    """
    reached: list[ModuleIdentity] = []
    seen: set[ModuleIdentity] = set()
    stack: list[ModuleIdentity] = [root]
    pending_extra = list(extra)
    while stack or pending_extra:
        if not stack:
            path = pending_extra.pop()
            stack.append(SourceModule(path=path))
        identity = stack.pop()
        if identity in seen:
            continue
        if identity not in cache:
            assert isinstance(identity, SourceModule)
            found = loader.find(identity.path)
            if len(found) != 1:
                continue
            cache[identity] = load_source(next(iter(found)))
        seen.add(identity)
        reached.append(identity)
        names = cache[identity].names
        targets = [record.path for record in names.imports] + [
            link.module for link in names.links
        ]
        for text in targets:
            try:
                path = parse_module_path(text)
            except ValueError:
                continue
            if path not in hole_paths:
                stack.append(SourceModule(path=path))
    return reached


def _holes(
    reached: list[ModuleIdentity], cache: Mapping[ModuleIdentity, LoadedModule]
) -> tuple[dict[HoleModule, HoleDeclaration], dict[HoleModule, ModuleInterface]]:
    """The hole declarations of the reached modules, signatures resolved."""
    names_of = {identity: cache[identity].names for identity in reached}
    trees = {identity: cache[identity].tree for identity in reached}
    holes: dict[HoleModule, HoleDeclaration] = {}
    interfaces: dict[HoleModule, ModuleInterface] = {}
    for identity in reached:
        source = cache[identity].source
        for record in hole_records(names_of[identity]):
            location = _location(source, record.line, record.column)
            try:
                hole = hole_of(record.path)
            except ValueError as error:
                raise module_error("module-unknown", str(error), location) from error
            module, name = resolve_signature(
                identity, record.signature, names_of, location
            )
            declared = HoleDeclaration(
                hole=hole,
                module=identity,
                signature_module=module,
                signature_name=name,
                location=location,
            )
            previous = holes.get(hole)
            if previous is not None and (
                previous.signature_module,
                previous.signature_name,
            ) != (module, name):
                raise module_error(
                    "hole-conflict",
                    f"hole {record.path} is declared with signature "
                    f"{module_display(previous.signature_module)}.{previous.signature_name} "
                    f"and with {module_display(module)}.{name}; one hole has one "
                    "signature",
                    location,
                    related=(previous.location,),
                )
            holes.setdefault(hole, declared)
            interfaces[hole] = hole_interface(
                hole, module, name, names_of, trees, location
            )
    return holes, interfaces


def _links(
    reached: list[ModuleIdentity],
    cache: Mapping[ModuleIdentity, LoadedModule],
    holes: Mapping[HoleModule, HoleDeclaration],
    extra: Mapping[str, str],
) -> tuple[dict[HoleModule, LinkDeclaration], dict[ModuleIdentity, list[SourceModule]]]:
    """The links of the reached modules and the caller, validated."""
    links: dict[HoleModule, LinkDeclaration] = {}
    fillers_of: dict[ModuleIdentity, list[SourceModule]] = {}
    written: list[tuple[ModuleIdentity | None, str, str, SourceLocation]] = []
    for identity in reached:
        source = cache[identity].source
        for record in link_records(cache[identity].names):
            written.append(
                (
                    identity,
                    record.hole,
                    record.module,
                    _location(source, record.line, record.column),
                )
            )
    for hole_text, filler_text in extra.items():
        written.append((None, hole_text, filler_text, SourceLocation(file="<links>")))
    known = [".".join(hole.path) for hole in holes]
    for declaring, hole_text, filler_text, location in written:
        try:
            hole = hole_of(hole_text)
            filler = SourceModule(path=parse_module_path(filler_text))
        except ValueError as error:
            raise module_error("module-unknown", str(error), location) from error
        if hole not in holes:
            raise module_error(
                "link-unknown-hole",
                f"{hole_text} is not a hole of this package; its holes are "
                + (", ".join(sorted(known)) or "none"),
                location,
                suggestions=near_misses(hole_text, known),
            )
        if HoleModule(path=filler.path) in holes:
            raise module_error(
                "link-unknown-hole",
                f"{filler_text} is a hole; a hole is filled by a module",
                location,
            )
        previous = links.get(hole)
        if previous is not None and previous.filler != filler:
            raise module_error(
                "link-conflict",
                f"hole {hole_text} is linked to {module_display(previous.filler)} "
                f"and to {filler_text}",
                location,
                related=(previous.location,),
            )
        links.setdefault(
            hole, LinkDeclaration(hole=hole, filler=filler, location=location)
        )
        if declaring is not None:
            fillers_of.setdefault(declaring, []).append(filler)
    return links, fillers_of


def load_graph(
    root: ModuleSource,
    loader: ModuleLoader,
    *,
    links: Mapping[str, str] | None = None,
) -> ModuleGraph:
    """Load every module ``root`` reaches and check each in dependency order.

    A module path some module declares a ``hole`` is a hole: importing it
    imports the hole's signature, and no file is loaded for it. A ``link``
    (in a module, or in ``links``) fills a hole with a module, which is
    loaded and checked with the graph.

    Parameters
    ----------
    root : ModuleSource
        The root module's source.
    loader : ModuleLoader
        Finds imported modules.
    links : Mapping[str, str] | None
        Further fillings, hole path to module path, as a package manifest
        or an experiment gives them.

    Returns
    -------
    ModuleGraph
        The loaded and checked graph.

    Raises
    ------
    quivers.dsl.modules.errors.ModuleError
        If an import names no module or a module two roots both provide,
        the imports form a cycle, a module fails to resolve, a hole or
        link is malformed (a signature that is not found, a hole declared
        with two signatures, a link to a path that is not a hole, a hole
        linked twice), or the links are not well founded.
    quivers.dsl.parser.ParseError
        If a module does not parse.
    """
    extra_links = dict(links or {})
    cache: dict[ModuleIdentity, LoadedModule] = {root.identity: load_source(root)}
    extra_paths = tuple(parse_module_path(text) for text in extra_links.values())
    hole_paths: frozenset[tuple[str, ...]] = frozenset()
    while True:
        reached = _reachable(root.identity, cache, loader, hole_paths, extra_paths)
        found_paths = frozenset(
            parse_module_path(record.path)
            for identity in reached
            for record in cache[identity].names.holes
        )
        if found_paths <= hole_paths:
            break
        hole_paths = hole_paths | found_paths
    holes, hole_interfaces = _holes(reached, cache)
    declared_links, fillers_of = _links(reached, cache, holes, extra_links)
    fillers_of.setdefault(root.identity, []).extend(
        SourceModule(path=path) for path in extra_paths
    )
    loaded: dict[ModuleIdentity, LoadedModule] = {root.identity: cache[root.identity]}
    order: list[ModuleIdentity] = []
    finished: set[ModuleIdentity] = set()
    edges: dict[ModuleIdentity, tuple[ResolvedImport, ...]] = {}

    def require(
        target: SourceModule,
        text: str,
        location: SourceLocation,
        path_so_far: tuple[tuple[ModuleIdentity, SourceLocation | None], ...],
    ) -> None:
        on_path = [item for item, _ in path_so_far]
        if target in on_path:
            start = on_path.index(target)
            cycle = [*on_path[start:], target]
            related = tuple(
                item_location
                for _, item_location in path_so_far[start + 1 :]
                if item_location is not None
            )
            raise module_error(
                "module-cycle",
                "import cycle: "
                + " -> ".join(module_display(item) for item in cycle)
                + "; the module graph must be acyclic",
                location,
                related=(*related, location),
            )
        if target not in loaded:
            cached = cache.get(target)
            loaded[target] = (
                cached
                if cached is not None
                else load_source(_found(loader, target.path, text, location))
            )
        if target not in finished:
            visit(target, location, path_so_far)

    def visit(
        identity: ModuleIdentity,
        reached_by: SourceLocation | None,
        stack: tuple[tuple[ModuleIdentity, SourceLocation | None], ...],
    ) -> None:
        module = loaded[identity]
        path_so_far = (*stack, (identity, reached_by))
        on_path = [item for item, _ in path_so_far]
        resolved: list[ResolvedImport] = []
        for record in module.names.imports:
            location = _location(module.source, record.line, record.column)
            try:
                path = parse_module_path(record.path)
            except ValueError as error:
                raise module_error("module-unknown", str(error), location) from error
            if path in hole_paths:
                hole = HoleModule(path=path)
                resolved.append(ResolvedImport(record=record, module=hole))
                declaring = holes[hole].module
                if declaring not in on_path and declaring not in finished:
                    assert isinstance(declaring, SourceModule)
                    require(declaring, record.path, location, path_so_far)
                continue
            target = SourceModule(path=path)
            require(target, record.path, location, path_so_far)
            resolved.append(ResolvedImport(record=record, module=target))
        for filler in fillers_of.get(identity, ()):
            link_location = _location(module.source, 0, 0)
            for hole, link in declared_links.items():
                if link.filler == filler:
                    link_location = link.location
            if filler not in on_path:
                require(filler, module_display(filler), link_location, path_so_far)
        edges[identity] = tuple(resolved)
        finished.add(identity)
        order.append(identity)

    visit(root.identity, None, ())
    checked: dict[ModuleIdentity, CheckedModule] = {}

    def interface_of(target: ModuleIdentity) -> ModuleInterface:
        if isinstance(target, HoleModule):
            return hole_interfaces[target]
        return checked[target].interface

    for identity in order:
        module = loaded[identity]
        interfaces = {
            item.module: interface_of(item.module) for item in edges[identity]
        }
        private = {
            item.module: (
                frozenset()
                if isinstance(item.module, HoleModule)
                else frozenset(
                    declared.name for declared in loaded[item.module].names.declarations
                )
                - frozenset(checked[item.module].interface.names())
            )
            for item in edges[identity]
        }
        module.names = names_with_constructor_scope(
            module.tree, module.source.label, module.names, edges[identity], interfaces
        )
        checked[identity] = check_module(
            module.source,
            module.names,
            edges[identity],
            interfaces,
            private,
        )
    if declared_links:
        check_well_founded(
            order,
            checked,
            declared_links,
            {
                link.filler: checked[link.filler].interface
                for link in declared_links.values()
            },
        )
    return ModuleGraph(
        root.identity,
        tuple(order),
        loaded,
        checked,
        holes=holes,
        hole_interfaces=hole_interfaces,
        links=declared_links,
    )


def visible_constructors(
    names: FileNames,
    imports: tuple[ResolvedImport, ...],
    interfaces: Mapping[ModuleIdentity, ModuleInterface],
) -> frozenset[str]:
    """Imported constructors a bare pattern name may refer to.

    Parameters
    ----------
    names : FileNames
        The importing module's names.
    imports : tuple[ResolvedImport, ...]
        Its imports.
    interfaces : Mapping[ModuleIdentity, ModuleInterface]
        The interfaces of the modules it imports.

    Returns
    -------
    frozenset[str]
        The constructor names that a selection list, an exclusion, or an
        ``open`` brings into unqualified scope.
    """
    return _imported_constructors(names, imports, interfaces).get("", frozenset())


def names_with_constructor_scope(
    tree: _Tree,
    label: str,
    names: FileNames,
    imports: tuple[ResolvedImport, ...],
    interfaces: Mapping[ModuleIdentity, ModuleInterface],
) -> FileNames:
    """Collect a file's names with the constructors in scope in each region.

    A region is the file or a nested module or functor body. A region sees
    the constructors its enclosing region sees and those its own imports
    and opens bring in, less the names it declares itself, plus the
    constructors it declares. A bare name in a pattern refers to such a
    constructor instead of binding a variable.

    Parameters
    ----------
    tree : _Tree
        The parsed file.
    label : str
        The path recorded on diagnostics.
    names : FileNames
        The file's own name analysis.
    imports : tuple[ResolvedImport, ...]
        The file's resolved imports.
    interfaces : Mapping[ModuleIdentity, ModuleInterface]
        The interface of each imported module.

    Returns
    -------
    FileNames
        The name analysis redone with each region's constructors, or
        ``names`` itself when no import adds a constructor and the file has
        no nested region.
    """
    imported = _imported_constructors(names, imports, interfaces)
    if not imported and not names.regions:
        return names

    declared: dict[str, set[str]] = {}
    constructors: dict[str, set[str]] = {}
    for item in (*names.declarations, *names.nested_declarations):
        declared.setdefault(item.region, set()).add(item.name)
        if item.kind in CONSTRUCTOR_KINDS:
            constructors.setdefault(item.region, set()).add(item.name)

    visible: dict[str, frozenset[str]] = {}
    for region, parent in [
        ("", ""),
        *((item.vid, item.parent) for item in names.regions),
    ]:
        available = visible.get(parent, frozenset()) | imported.get(region, frozenset())
        visible[region] = (available - declared.get(region, set())) | constructors.get(
            region, set()
        )
    return file_names(tree, label, constructors=visible)


def _selected_constructors(
    constructors: frozenset[str],
    items: tuple[ImportedName, ...] | None,
    hidden: tuple[ImportedName, ...],
) -> frozenset[str]:
    """The constructors an import or open selects.

    Parameters
    ----------
    constructors : frozenset[str]
        The constructors the imported module offers.
    items : tuple[ImportedName, ...] | None
        The names a selection list brings in, or ``None`` without one.
    hidden : tuple[ImportedName, ...]
        The names an exclusion leaves out.

    Returns
    -------
    frozenset[str]
        The selected constructors when there is a selection list, and
        otherwise every constructor the exclusion does not leave out.
    """
    if items is not None:
        return constructors.intersection(item.name for item in items)
    return constructors.difference(item.name for item in hidden)


def _imported_constructors(
    names: FileNames,
    imports: tuple[ResolvedImport, ...],
    interfaces: Mapping[ModuleIdentity, ModuleInterface],
) -> dict[str, frozenset[str]]:
    """The constructors each region's imports and opens add to its scope.

    An import with a selection list or an exclusion brings its selected
    constructors into the file's scope. An ``open`` brings the constructors
    its import offers, as its own selection list or exclusion narrows them,
    into the region it stands in, unless a module parameter of that region
    or an enclosing one has the opened name.

    Parameters
    ----------
    names : FileNames
        The file's name analysis, with its regions, opens, and nested opens.
    imports : tuple[ResolvedImport, ...]
        The file's resolved imports.
    interfaces : Mapping[ModuleIdentity, ModuleInterface]
        The interface of each imported module.

    Returns
    -------
    dict[str, frozenset[str]]
        The added constructors by region node, the empty string standing for
        the file; a region that gains none is absent.
    """
    qualified: dict[str, frozenset[str]] = {}
    found: dict[str, frozenset[str]] = {}
    for resolved in imports:
        record = resolved.record
        candidates = frozenset(
            entry.name
            for entry in interfaces[resolved.module].entries
            if not CONSTRUCTOR_KINDS.isdisjoint(entry.kinds)
        )
        selected = _selected_constructors(candidates, record.items, record.hidden)
        qualified[record.alias or record.path] = selected
        if selected and (record.items is not None or record.hidden):
            found[""] = found.get("", frozenset()) | selected

    # A nested module may open an import of its file unless a module
    # parameter of the same name shadows the import.
    parameters: dict[str, frozenset[str]] = {"": frozenset()}
    for region in names.regions:
        parameters[region.vid] = parameters[region.parent].union(
            item.name for item in region.parameters
        )
    for record in (*names.opens, *names.nested_opens):
        if record.module in parameters[record.region]:
            continue
        candidates = qualified.get(record.module, frozenset())
        selected = _selected_constructors(candidates, record.items, record.hidden)
        if selected:
            found[record.region] = found.get(record.region, frozenset()) | selected
    return found


__all__ = [
    "LoadedModule",
    "ModuleGraph",
    "load_graph",
    "names_with_constructor_scope",
    "visible_constructors",
]
