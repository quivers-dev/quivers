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
    ModuleIdentity,
    SourceModule,
    module_display,
    parse_module_path,
)
from quivers.dsl.modules.interface import ModuleInterface
from quivers.dsl.modules.loader import ModuleLoader, ModuleSource
from quivers.dsl.modules.resolve import CheckedModule, ResolvedImport, check_module
from quivers.dsl.parser._registry import _Tree
from quivers.dsl.parser.core import file_names, parse_tree
from quivers.dsl.parser.scopes import FileNames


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
    """

    def __init__(
        self,
        root: ModuleIdentity,
        order: tuple[ModuleIdentity, ...],
        loaded: Mapping[ModuleIdentity, LoadedModule],
        checked: Mapping[ModuleIdentity, CheckedModule],
    ) -> None:
        self.root = root
        self.order = order
        self.loaded = dict(loaded)
        self.checked = dict(checked)

    def interface(self, identity: ModuleIdentity) -> ModuleInterface:
        """The interface of one module of the graph.

        Parameters
        ----------
        identity : ModuleIdentity
            The module.

        Returns
        -------
        ModuleInterface
            Its public names.
        """
        return self.checked[identity].interface


def _location(source: ModuleSource, line: int, column: int) -> SourceLocation:
    return SourceLocation(file=source.label, line=line, column=column)


def _load_one(source: ModuleSource) -> LoadedModule:
    tree = parse_tree(source.text, source.label)
    return LoadedModule(source, tree, file_names(tree, source.label))


def load_graph(root: ModuleSource, loader: ModuleLoader) -> ModuleGraph:
    """Load every module ``root`` reaches and check each in dependency order.

    Parameters
    ----------
    root : ModuleSource
        The root module's source.
    loader : ModuleLoader
        Finds imported modules.

    Returns
    -------
    ModuleGraph
        The loaded and checked graph.

    Raises
    ------
    quivers.dsl.modules.errors.ModuleError
        If an import names no module or a module two roots both provide,
        the imports form a cycle, or a module fails to resolve.
    quivers.dsl.parser.ParseError
        If a module does not parse.
    """
    loaded: dict[ModuleIdentity, LoadedModule] = {root.identity: _load_one(root)}
    order: list[ModuleIdentity] = []
    finished: set[ModuleIdentity] = set()
    edges: dict[ModuleIdentity, tuple[ResolvedImport, ...]] = {}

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
            target = SourceModule(path=path)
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
                found: tuple[ModuleSource, ...] = loader.find(path)
                if not found:
                    raise module_error(
                        "module-unknown",
                        f"no module {record.path}",
                        location,
                        suggestions=near_misses(record.path, loader.available()),
                    )
                if len(found) > 1:
                    raise module_error(
                        "module-ambiguous-path",
                        f"module {record.path} is provided by "
                        + " and by ".join(item.label for item in found),
                        location,
                    )
                source = next(iter(found))
                loaded[target] = _load_one(source)
            resolved.append(ResolvedImport(record=record, module=target))
            if target not in finished:
                visit(target, location, path_so_far)
        edges[identity] = tuple(resolved)
        finished.add(identity)
        order.append(identity)

    visit(root.identity, None, ())
    checked: dict[ModuleIdentity, CheckedModule] = {}
    for identity in order:
        module = loaded[identity]
        interfaces = {
            item.module: checked[item.module].interface for item in edges[identity]
        }
        private = {
            item.module: frozenset(
                declared.name for declared in loaded[item.module].names.declarations
            )
            - frozenset(checked[item.module].interface.names())
            for item in edges[identity]
        }
        constructors = visible_constructors(module.names, edges[identity], interfaces)
        if constructors:
            module.names = file_names(
                module.tree,
                module.source.label,
                constructors=constructors
                | frozenset(
                    item.name
                    for item in module.names.declarations
                    if item.kind == "constructor"
                ),
            )
        checked[identity] = check_module(
            module.source,
            module.names,
            edges[identity],
            interfaces,
            private,
        )
    return ModuleGraph(root.identity, tuple(order), loaded, checked)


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
    found: set[str] = set()
    opened = {record.module for record in names.opens}
    for resolved in imports:
        record = resolved.record
        unqualified = (
            record.items is not None
            or bool(record.hidden)
            or (record.alias or record.path) in opened
        )
        if not unqualified:
            continue
        for entry in interfaces[resolved.module].entries:
            if "constructor" in entry.kinds:
                found.add(entry.name)
    return frozenset(found)


__all__ = ["LoadedModule", "ModuleGraph", "load_graph", "visible_constructors"]
