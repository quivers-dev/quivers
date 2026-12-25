"""Migrating dependents and stored runs across a dependency's interface change.

``qvr migrate --dependency pkg@old..new`` moves a package's own modules and
its stored run records from one version of a dependency to another:

1. the locked build supplies the old version and the manifest the new one;
2. the dependency lens (`quivers.packages.lenses.DependencyLens`) is the one
   the new version emitted (``lenses/`` in its source), or is computed from
   the two versions' interfaces;
3. every module of the package is a member of the fleet: its *usage* is each
   place it names a symbol of the dependency, found by name resolution
   against the old build. The lens maps each place to the symbol's new path,
   or reports it as unmigratable, with its location, when the symbol was
   removed;
4. a module whose places all map is rewritten by the grammar migration
   chain's own machinery (`quivers.cli.migrations._features.migrate_with`):
   token-local edits of each name's own segment, checked for overlaps,
   trailing whitespace, and a clean parse of the result. The result is then
   resolved against the new build, and a module in which a new name would
   resolve to anything but the renamed symbol is refused;
5. a run record is migrated by the same lens construction over the sites of
   its program: the old site table is the record's, the new one is the
   migrated program's, sites correspond by their rename-stable identities,
   and a stored site whose identity the new program lacks is reported
   unmigratable.

A dependency lens renames; it never changes what a declaration means, so a
migrated module has the same content hashes against the new dependency as
the original against the old one.
"""

from __future__ import annotations

import difflib
import json
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path

import didactic.api as dx

from quivers.cli.migrations._common import SchemaView
from quivers.cli.migrations._features import Edit, Feature, migrate_with
from quivers.dsl.literate.tangle import is_literate_path, tangle
from quivers.dsl.modules import (
    ModuleGraph,
    Resolution as NameResolution,
    SiteTable,
    SourceModule,
    flat_name,
    module_display,
    parse_module_path,
    site_table,
    site_ties,
)
from quivers.dsl.modules.elaborate import ModuleSystem, RegionRef
from quivers.dsl.parser.scopes import ModuleImport
from quivers.packages.interface import InterfaceSymbol, PackageInterface
from quivers.packages.lenses import (
    DependencyLens,
    MemberOutcome,
    Unmigratable,
    Use,
)
from quivers.packages.lockfile import read_lockfile
from quivers.packages.release import (
    package_version_interface,
    read_emitted_lens,
)
from quivers.packages.resolve import Resolution
from quivers.packages.sources import Package
from quivers.packages.versions import Version
from quivers.packages.workspace import PackageError, Workspace

_MIGRATION_REVISION = "HEAD"


class DependencyMigrationError(ValueError):
    """A dependency migration that cannot start.

    Its message says why.
    """


class SiteReport(dx.Model):
    """A place a dependency migration could not migrate.

    Attributes
    ----------
    file : str
        The module file or run record.
    line, column : int
        Where (0 for a run record's site).
    symbol : str
        The dependency's symbol the place names.
    reason : str
        Why no lens reaches it.
    """

    file: str
    line: int = 0
    column: int = 0
    symbol: str
    reason: str

    def render(self) -> str:
        """The report as one diagnostic line.

        Returns
        -------
        str
            ``file:line:col: unmigratable: symbol: reason``.
        """
        where = self.file if not self.line else f"{self.file}:{self.line}:{self.column}"
        return f"{where}: unmigratable: {self.symbol}: {self.reason}"


class MigratedFile(dx.Model):
    """One file a dependency migration rewrites.

    Attributes
    ----------
    path : str
        The file.
    text : str
        Its migrated text.
    changed : bool
        Whether the text differs from the file's.
    """

    path: str
    text: str
    changed: bool


class DependencyMigration(dx.Model):
    """The outcome of migrating a package's dependents of one dependency.

    Attributes
    ----------
    lens : DependencyLens
        The lens applied.
    files : tuple[MigratedFile, ...]
        Every module and run record that migrated, by path.
    unmigratable : tuple[SiteReport, ...]
        Every place no lens reaches, by file and position; a file with such
        a place is not rewritten.
    """

    lens: DependencyLens
    files: tuple[MigratedFile, ...] = ()
    unmigratable: tuple[SiteReport, ...] = ()

    def write(self) -> tuple[str, ...]:
        """Write every migrated file that changed.

        Returns
        -------
        tuple[str, ...]
            The paths written.
        """
        written: list[str] = []
        for migrated in self.files:
            if migrated.changed:
                Path(migrated.path).write_bytes(migrated.text.encode("utf-8"))
                written.append(migrated.path)
        return tuple(written)


def _literate_rewrite(path: Path, source: str, migrated: str) -> str:
    """Put token-local renames back into a document, preserving its original bytes elsewhere."""
    document = path.read_bytes().decode("utf-8")

    # The module loader reads with universal newlines. Tangling preserves line
    # numbers, strips the fence indent and drops trailing whitespace.
    def code(text: str) -> str:
        return tangle(text.replace("\r\n", "\n").replace("\r", "\n"))

    if code(document) != source:
        raise DependencyMigrationError(f"{path} changed while migrating it")
    lines = document.splitlines(keepends=True)
    before, after = source.split("\n"), migrated.split("\n")
    matcher = difflib.SequenceMatcher(a=before, b=after, autojunk=False)
    rewritten: list[str] = []
    for tag, first, last, new_first, new_last in matcher.get_opcodes():
        if tag == "equal":
            rewritten.extend(lines[first:last])
            continue
        if tag != "replace":
            raise DependencyMigrationError(
                f"migrating {path} would add or remove whole lines at {first + 1}"
            )
        # A replaced run of code lines keeps each line's fence indent and its
        # trailing text (whitespace the tangle drops, and the line ending); a
        # split import adds lines, which take the indent of the run's last
        # line and its line ending.
        prefixes: list[str] = []
        suffixes: list[str] = []
        for index in range(first, last):
            line, old = lines[index], before[index]
            end = len(line.rstrip())
            start = end - len(old)
            if not old or start < 0 or line[start:end] != old:
                raise DependencyMigrationError(
                    f"cannot locate the renamed code at {path}:{index + 1}"
                )
            prefixes.append(line[:start])
            suffixes.append(line[end:])
        endings = [line[len(line.rstrip("\r\n")) :] for line in lines[first:last]]
        inner = next((item for item in endings if item), "\n")
        new_lines = after[new_first:new_last]
        for offset, new in enumerate(new_lines):
            final = offset == len(new_lines) - 1
            if final:
                suffix = suffixes[-1]
            elif offset < len(suffixes) - 1:
                suffix = suffixes[offset]
            else:
                suffix = inner
            prefix = prefixes[min(offset, len(prefixes) - 1)]
            rewritten.append(prefix + new + suffix)
    result = "".join(rewritten)
    if code(result) != migrated:
        raise DependencyMigrationError(f"rewriting {path} changed the module")
    return result


def file_resolutions(graph: ModuleGraph) -> tuple[NameResolution, ...]:
    """Every name resolution of a graph's root file, module bodies included.

    Parameters
    ----------
    graph : ModuleGraph
        A graph rooted at a file.

    Returns
    -------
    tuple[NameResolution, ...]
        The root module's resolutions, then those of the modules,
        signatures, and templates declared in it.
    """
    found = list(graph.checked[graph.root].resolutions)
    names = graph.loaded[graph.root].names
    if not names.regions:
        return tuple(found)
    system = ModuleSystem(graph, {})
    for region in names.regions:
        found.extend(
            system.checked(RegionRef(file=graph.root, vid=region.vid)).resolutions
        )
    return tuple(found)


def _symbol_path(
    resolution: NameResolution, by_origin: Mapping[str, InterfaceSymbol]
) -> InterfaceSymbol | None:
    symbol = resolution.symbol
    if symbol is None:
        return None
    return by_origin.get(f"{module_display(symbol.module)}.{symbol.name}")


def _origins(interface: PackageInterface) -> dict[str, InterfaceSymbol]:
    """Each declaration, as name resolution spells it, to its symbol."""
    found: dict[str, InterfaceSymbol] = {}
    for symbol in interface.symbols:
        if symbol.origin:
            found.setdefault(symbol.origin, symbol)
    return found


class Place(dx.Model):
    """Where a module names a symbol.

    Attributes
    ----------
    start, end : int
        The byte span of the segment that spells the symbol's own name.
    qualifier : int
        Where the token's qualifier starts (``start`` for an unqualified
        name): ``L.`` of ``L.Tok`` spans ``qualifier`` to ``start``.
    line, column : int
        The token's location.
    """

    start: int
    end: int
    qualifier: int
    line: int
    column: int


def _exposed(
    resolution: NameResolution,
    source: bytes,
    imports: tuple[ModuleImport, ...],
    interface: PackageInterface,
    origins: Mapping[str, InterfaceSymbol],
) -> InterfaceSymbol | None:
    """The symbol a use names, as exposed by the module it is imported from."""
    found = _symbol_path(resolution, origins)
    if found is None:
        return None
    name = source[resolution.name_start : resolution.name_end].decode("utf-8")
    qualifier = source[resolution.start : resolution.name_start].decode("utf-8")
    statement = _import_of(qualifier.removesuffix("."), name, imports)
    if statement is not None:
        exposed = interface.symbol(f"{statement.path}.{name}")
        if exposed is not None and exposed.origin == found.origin:
            return exposed
    return found


def module_uses(
    graph: ModuleGraph, interface: PackageInterface
) -> tuple[tuple[Use, ...], dict[str, Place]]:
    """Every place a module names a symbol of an interface.

    A use is keyed by the symbol path of the module it is imported from:
    a re-exported symbol named through the module that re-exports it is that
    module's symbol, not its declaring module's.

    Parameters
    ----------
    graph : ModuleGraph
        The module's graph, against the interface's package version.
    interface : PackageInterface
        The dependency's interface.

    Returns
    -------
    tuple[tuple[Use, ...], dict[str, Place]]
        The uses, and each use's place by its key (``start:end`` of the
        name segment).
    """
    origins = _origins(interface)
    loaded = graph.loaded[graph.root]
    source = loaded.source.text.encode("utf-8")
    imports = loaded.names.imports
    uses: list[Use] = []
    places: dict[str, Place] = {}
    for resolution in file_resolutions(graph):
        symbol = _exposed(resolution, source, imports, interface, origins)
        if symbol is None:
            continue
        place = f"{resolution.name_start}:{resolution.name_end}"
        if place in places:
            continue
        places[place] = Place(
            start=resolution.name_start,
            end=resolution.name_end,
            qualifier=resolution.start,
            line=resolution.line,
            column=resolution.column,
        )
        uses.append(Use(symbol=symbol.path, place=place))
    return tuple(uses), places


class Retarget(dx.Model):
    """Where one use of a symbol must point after a migration.

    Attributes
    ----------
    place : str
        The use's key (``start:end`` of its name segment).
    previous : str
        The module that exposes the symbol the use names now.
    module : str
        The module that exposes the symbol's image.
    name : str
        The image's name in that module.
    """

    place: str
    previous: str
    module: str
    name: str


class Refusal(dx.Model):
    """A use an import rewrite cannot reach.

    Attributes
    ----------
    place : str
        The use's key (``start:end`` of its name segment).
    reason : str
        Why.
    """

    place: str
    reason: str


class ImportRewrite(dx.Model):
    """The edits that point a module's uses at their symbols' new places.

    Attributes
    ----------
    edits : tuple[Edit, ...]
        Token-local edits of names and qualifiers, and whole-statement edits
        of the import statements whose module path changes or that split.
    refused : tuple[Refusal, ...]
        Each use the edit cannot reach, with the reason.
    """

    edits: tuple[Edit, ...] = ()
    refused: tuple[Refusal, ...] = ()


def _import_of(
    qualifier: str, name: str, imports: tuple[ModuleImport, ...]
) -> ModuleImport | None:
    """The import statement a use is named through, if one is."""
    if qualifier:
        for statement in imports:
            spelled = statement.alias if statement.alias is not None else statement.path
            if spelled == qualifier and statement.items is None:
                return statement
        return None
    for statement in imports:
        if statement.items is not None and any(
            item.name == name for item in statement.items
        ):
            return statement
    return None


def _statement_span(graph: ModuleGraph, position: int) -> tuple[int, int]:
    """The byte span of the top-level statement holding a position."""
    tree = graph.loaded[graph.root].tree
    parents = {edge.tgt for edges in tree.children.values() for edge in edges}
    roots = [vid for vid in tree.vertices if vid not in parents]
    for root in roots:
        for vid in tree.positional(root):
            constants = tree.consts(vid)
            start = int(constants.get("start-byte", "-1"))
            end = int(constants.get("end-byte", "-1"))
            if start <= position < end:
                return start, end
    raise DependencyMigrationError(
        f"no statement of {module_display(graph.root)} holds byte {position}"
    )


def _names_in_scope(graph: ModuleGraph) -> set[str]:
    """Every name a fresh alias could collide with, conservatively."""
    names = graph.loaded[graph.root].names
    found = {
        occurrence.text.split(".")[0]
        for occurrence in (*names.occurrences, *names.nested)
    }
    found.update(
        item.name for item in (*names.declarations, *names.nested_declarations)
    )
    for statement in names.imports:
        found.add(statement.path.split(".")[0])
        if statement.alias is not None:
            found.add(statement.alias)
    return found


def _render_import(
    prefix: str,
    path: str,
    alias: str | None,
    items: tuple[str, ...] | None,
    hidden: tuple[str, ...],
) -> str:
    text = f"{prefix}import {path}"
    if alias is not None:
        text += f" as {alias}"
    if items is not None:
        text += " (" + ", ".join(items) + ")"
    if hidden:
        text += " hiding (" + ", ".join(hidden) + ")"
    return text


class Image(dx.Model):
    """Where the image of a symbol lives.

    Attributes
    ----------
    module : str
        The module that exposes it.
    name : str
        Its name there.
    """

    module: str
    name: str


def module_path_edits(
    graph: ModuleGraph,
    places: Mapping[str, Place],
    retargets: Iterable[Retarget],
    image: Callable[[str, str], Image | None],
) -> ImportRewrite:
    """The edits that move a module's uses to their symbols' new modules.

    For each import statement, the target modules of the uses named
    through it decide the edit: one target module rewrites the statement's
    module path (and, for an import without an alias, every qualifier
    spelled through it); several split the statement into one import per
    target module. A split aliased import keeps its alias for the module
    receiving the most uses and gives each other module the fresh alias
    ``<alias>_<last module segment>``, unique among the names in scope; a
    selection import becomes one selection import per target module, and
    ``hiding`` lists follow their names' images. Every use's own name
    segment is rewritten to its image's name.

    Parameters
    ----------
    graph : ModuleGraph
        The module's graph against the old dependencies.
    places : Mapping[str, Place]
        Each use's place, by key (`module_uses`).
    retargets : Iterable[Retarget]
        Every use's image, including the uses whose module and name stay.
    image : Callable[[str, str], Image | None]
        The image of a name an import statement brings in that no use
        names (a selection or ``hiding`` item), given the statement's module
        path and the name; ``None`` when the name has no image.

    Returns
    -------
    ImportRewrite
        The edits, and each use the edit cannot reach (one qualified by a
        path longer than an import's alias, or named through no import
        statement, whose module changes), with the reason.

    Raises
    ------
    DependencyMigrationError
        If an import statement cannot be located in the module's syntax.
    """
    loaded = graph.loaded[graph.root]
    source = loaded.source.text.encode("utf-8")
    imports = loaded.names.imports
    edits: list[Edit] = []
    refused: list[Refusal] = []
    through: dict[int, list[tuple[Retarget, Place, str]]] = {}
    for retarget in retargets:
        place = places[retarget.place]
        old_name = source[place.start : place.end].decode("utf-8")
        qualifier = source[place.qualifier : place.start].decode("utf-8")
        statement = _import_of(qualifier.removesuffix("."), old_name, imports)
        if statement is None:
            # Named through no import statement (an ``open``, or a path
            # longer than an import's alias): only its own segment can be
            # rewritten, which suffices exactly when its module stays.
            if retarget.module != retarget.previous:
                refused.append(
                    Refusal(
                        place=retarget.place,
                        reason=f"it is named as {qualifier}{old_name} through no "
                        f"import statement of {retarget.previous}, and it moves to "
                        f"{retarget.module}; import {retarget.previous} by its "
                        "path or an alias and name it through that import",
                    )
                )
                continue
            if old_name != retarget.name:
                edits.append(
                    Edit(start=place.start, end=place.end, replacement=retarget.name)
                )
            continue
        index = imports.index(statement)
        through.setdefault(index, []).append((retarget, place, qualifier))
    taken = _names_in_scope(graph)
    for index, named in through.items():
        statement = imports[index]
        targets: dict[str, int] = {}
        for retarget, _place, _qualifier in named:
            targets[retarget.module] = targets.get(retarget.module, 0) + 1
        items = statement.items or ()
        assignments: dict[str, list[str]] = {module: [] for module in targets}
        hidden: dict[str, list[str]] = {}
        unplaced: list[str] = []
        named_items = {
            source[place.start : place.end].decode("utf-8"): retarget
            for retarget, place, _qualifier in named
        }
        for item in items:
            retarget = named_items.get(item.name)
            found = (
                Image(module=retarget.module, name=retarget.name)
                if retarget is not None
                else image(statement.path, item.name)
            )
            if found is None:
                unplaced.append(item.name)
                continue
            assignments.setdefault(found.module, []).append(found.name)
            targets.setdefault(found.module, 0)
        for item in statement.hidden:
            found = image(statement.path, item.name)
            if found is None:
                unplaced.append(item.name)
                continue
            hidden.setdefault(found.module, []).append(found.name)
            targets.setdefault(found.module, 0)
        if unplaced:
            refused.extend(
                Refusal(
                    place=retarget.place,
                    reason=f"the import of {statement.path} also names "
                    + ", ".join(unplaced)
                    + ", which the new version does not provide",
                )
                for retarget, _place, _qualifier in named
            )
            continue
        order = sorted(targets, key=lambda module: (-targets[module], module))
        aliases: dict[str, str | None] = {}
        for position, module in enumerate(order):
            if statement.alias is None:
                aliases[module] = None
            elif position == 0:
                aliases[module] = statement.alias
            else:
                fresh = f"{statement.alias}_{module.rsplit('.', 1)[-1]}"
                candidate, serial = fresh, 1
                while candidate in taken:
                    serial += 1
                    candidate = f"{fresh}{serial}"
                taken.add(candidate)
                aliases[module] = candidate
        replaced = (
            _statement_span(graph, statement.path_start)
            if order != [statement.path]
            else None
        )
        if replaced is not None:
            start, end = replaced
            keyword = source[start : statement.path_start].decode("utf-8")
            prefix = keyword[: keyword.rindex("import")]
            column = start - (source.rfind(b"\n", 0, start) + 1)
            lines = [
                _render_import(
                    prefix,
                    module,
                    aliases[module],
                    tuple(dict.fromkeys(assignments.get(module, ())))
                    if statement.items is not None
                    else None,
                    tuple(dict.fromkeys(hidden.get(module, ()))),
                )
                for module in order
            ]
            # The statement's span may end in the layout after it (its line
            # ending and blank lines), which the rewrite keeps.
            original = source[start:end].decode("utf-8")
            trailing = original[len(original.rstrip()) :]
            edits.append(
                Edit(
                    start=start,
                    end=end,
                    replacement=("\n" + " " * column).join(lines) + trailing,
                )
            )
        for retarget, place, qualifier in named:
            if replaced is not None and replaced[0] <= place.start < replaced[1]:
                continue
            if qualifier and replaced is not None:
                spelled = aliases[retarget.module]
                new_qualifier = (
                    f"{spelled}." if spelled is not None else f"{retarget.module}."
                )
                replacement = new_qualifier + retarget.name
                if source[place.qualifier : place.end].decode("utf-8") != replacement:
                    edits.append(
                        Edit(
                            start=place.qualifier,
                            end=place.end,
                            replacement=replacement,
                        )
                    )
                continue
            if source[place.start : place.end].decode("utf-8") != retarget.name:
                edits.append(
                    Edit(start=place.start, end=place.end, replacement=retarget.name)
                )
    return ImportRewrite(edits=tuple(edits), refused=tuple(refused))


def _rename_feature(edits: tuple[Edit, ...]) -> Feature:
    def collect(view: SchemaView) -> Iterable[Edit]:
        del view
        return edits

    return Feature(name="dependency_lens", file_collectors=(collect,))


def _apply_edits(text: str, edits: tuple[Edit, ...]) -> str:
    """A module's text with token-local edits applied and its parse checked.

    Parameters
    ----------
    text : str
        The module's source.
    edits : tuple[Edit, ...]
        Non-overlapping edits.

    Returns
    -------
    str
        The edited text, which `migrate_with` has checked parses.

    Raises
    ------
    MigrationError
        If edits overlap or the result does not parse.
    """
    if not edits:
        return text
    migrated = migrate_with(
        (_rename_feature(edits),),
        text.encode("utf-8"),
        source_revision=_MIGRATION_REVISION,
        target_revision=_MIGRATION_REVISION,
    )
    return migrated.decode("utf-8")


def _last_segment(path: str) -> str:
    return path.rsplit(".", 1)[-1]


def _symbol(
    interfaces: tuple[PackageInterface, ...], path: str
) -> InterfaceSymbol | None:
    """The symbol at a path of a coproduct of interfaces.

    Parameters
    ----------
    interfaces : tuple[PackageInterface, ...]
        The summands, with disjoint symbol paths.
    path : str
        A symbol path.

    Returns
    -------
    InterfaceSymbol | None
        The symbol of the summand that has the path, if one has it.
    """
    for interface in interfaces:
        found = interface.symbol(path)
        if found is not None:
            return found
    return None


def _all_uses(
    graph: ModuleGraph, interfaces: tuple[PackageInterface, ...]
) -> tuple[tuple[Use, ...], dict[str, Place]]:
    """Every place a module names a symbol of a coproduct of interfaces.

    Parameters
    ----------
    graph : ModuleGraph
        The module's graph.
    interfaces : tuple[PackageInterface, ...]
        The summands.

    Returns
    -------
    tuple[tuple[Use, ...], dict[str, Place]]
        `module_uses` over every summand, each place once.
    """
    uses: list[Use] = []
    places: dict[str, Place] = {}
    for interface in interfaces:
        found, located = module_uses(graph, interface)
        for use in found:
            if use.place not in places:
                places[use.place] = located[use.place]
                uses.append(use)
    return tuple(uses), places


def _dependency_package(
    workspace: Workspace,
    build: Resolution,
    dependency: str,
    version: Version,
    which: str,
) -> Package:
    """A dependency of a build, checked to be at a version.

    Parameters
    ----------
    workspace : Workspace
        The dependent package.
    build : Resolution
        The build.
    dependency : str
        The dependency's name.
    version : Version
        The version the build must have.
    which : str
        What the build is, as messages name it.

    Returns
    -------
    Package
        The dependency's package in the build.

    Raises
    ------
    DependencyMigrationError
        If the build has no such package or has another version of it.
    """
    package = build.package(dependency)
    if package is None:
        raise DependencyMigrationError(
            f"the {which} of {workspace.root} has no package {dependency}"
        )
    if package.version != version:
        raise DependencyMigrationError(
            f"the {which} has {package.describe()}, not {dependency} {version.render()}"
        )
    return package


class DependencyMigrator:
    """Migrate one package's modules and run records along a lens.

    The lens runs between two coproducts of package interfaces: the
    interfaces the package's modules are written against in the old build
    and those they are migrated to in the new build. Constructed directly,
    each side is one version of one dependency (``qvr migrate
    --dependency``); `from_sides` takes the sides, the builds, and the lens
    explicitly.

    Parameters
    ----------
    workspace : Workspace
        The dependent package.
    dependency : str
        The dependency's name.
    old : Version
        The version the package is locked to.
    new : Version
        The version its manifest now resolves to.

    Attributes
    ----------
    workspace : Workspace
        The dependent package.
    label : str
        What the package migrates to, as messages name it.
    old_build, new_build : Resolution
        The builds the modules are resolved against before and after.
    old_interfaces, new_interfaces : tuple[PackageInterface, ...]
        The summands of the lens's old and new sides.
    lens : DependencyLens
        The lens.
    reasons : Mapping[str, str]
        The reason reported at a use of each old symbol path the lens
        removes, in place of the lens's own.

    Raises
    ------
    DependencyMigrationError
        If the package has no lockfile, or a build does not have the
        dependency at the version given.
    """

    def __init__(
        self, workspace: Workspace, dependency: str, old: Version, new: Version
    ) -> None:
        locked = read_lockfile(workspace.root)
        if locked is None:
            raise DependencyMigrationError(
                f"{workspace.root} has no qvr.lock: the lockfile records the version "
                "migrated from; lock the package before changing the dependency"
            )
        old_build = workspace.locked_build(locked)
        new_build = workspace.resolve()
        old_package = _dependency_package(
            workspace, old_build, dependency, old, "locked build"
        )
        new_package = _dependency_package(
            workspace, new_build, dependency, new, "manifest"
        )
        old_package = workspace.read_package(old_package, old_build)
        new_package = workspace.read_package(new_package, new_build)
        old_interface = package_version_interface(
            Path(old_package.directory), workspace.cache
        ).interface
        new_interface = package_version_interface(
            Path(new_package.directory), workspace.cache
        ).interface
        emitted = read_emitted_lens(Path(new_package.directory), dependency, old, new)
        self._assign(
            workspace,
            f"{dependency} {new.render()}",
            old_build,
            new_build,
            (old_interface,),
            (new_interface,),
            emitted
            if emitted is not None
            else DependencyLens.between(old_interface, new_interface),
            {},
        )

    @classmethod
    def from_sides(
        cls,
        workspace: Workspace,
        label: str,
        old_build: Resolution,
        new_build: Resolution,
        old_interfaces: tuple[PackageInterface, ...],
        new_interfaces: tuple[PackageInterface, ...],
        lens: DependencyLens,
        reasons: Mapping[str, str],
    ) -> DependencyMigrator:
        """A migrator along a lens between explicit coproducts.

        Parameters
        ----------
        workspace : Workspace
            The dependent package.
        label : str
            What the package migrates to, as messages name it.
        old_build, new_build : Resolution
            The builds the modules are resolved against before and after
            the migration.
        old_interfaces, new_interfaces : tuple[PackageInterface, ...]
            The summands of the lens's sides, with disjoint symbol paths.
        lens : DependencyLens
            The lens, from the old coproduct to the new one.
        reasons : Mapping[str, str]
            The reason to report at a use of each old symbol path the lens
            removes, in place of the lens's own.

        Returns
        -------
        DependencyMigrator
            The migrator.
        """
        migrator = cls.__new__(cls)
        migrator._assign(
            workspace,
            label,
            old_build,
            new_build,
            old_interfaces,
            new_interfaces,
            lens,
            reasons,
        )
        return migrator

    def _assign(
        self,
        workspace: Workspace,
        label: str,
        old_build: Resolution,
        new_build: Resolution,
        old_interfaces: tuple[PackageInterface, ...],
        new_interfaces: tuple[PackageInterface, ...],
        lens: DependencyLens,
        reasons: Mapping[str, str],
    ) -> None:
        self.workspace = workspace
        self.label = label
        self.old_build = old_build
        self.new_build = new_build
        self.old_interfaces = old_interfaces
        self.new_interfaces = new_interfaces
        self.lens = lens
        self.reasons = dict(reasons)

    def modules(self) -> tuple[str, ...]:
        """The package's own modules, which the migration covers.

        Returns
        -------
        tuple[str, ...]
            Their paths.
        """
        return self.new_build.root.module_paths()

    def migrate(self, records: Iterable[Path] = ()) -> DependencyMigration:
        """Migrate every module of the package and the given run records.

        Parameters
        ----------
        records : Iterable[Path]
            Run records (``qvr run --json`` output) of the package's
            programs.

        Returns
        -------
        DependencyMigration
            The migrated texts and every unmigratable place.

        Raises
        ------
        DependencyMigrationError
            If the migration cannot start.
        MigrationError
            If a rewritten module does not parse.
        """
        fleet: dict[str, tuple[Use, ...]] = {}
        places: dict[str, dict[str, Place]] = {}
        graphs: dict[str, ModuleGraph] = {}
        sources: dict[str, tuple[str, str]] = {}
        for module in self.modules():
            graph = self.workspace.load(module, self.old_build)
            source = graph.loaded[graph.root].source
            uses, located = _all_uses(graph, self.old_interfaces)
            fleet[module] = uses
            places[module] = located
            graphs[module] = graph
            sources[module] = (source.file or source.label, source.text)
        outcomes = self.lens.apply(fleet)
        files: list[MigratedFile] = []
        reports: list[SiteReport] = []
        migrated_texts: dict[str, str] = {}
        for outcome in outcomes:
            path, text = sources[outcome.member]
            if outcome.unmigratable:
                reports.extend(
                    self._report(path, places[outcome.member], item)
                    for item in outcome.unmigratable
                )
                continue
            rewrite = self.import_rewrite(
                outcome, graphs[outcome.member], places[outcome.member]
            )
            if rewrite.refused:
                located = places[outcome.member]
                symbols = {
                    renamed.use.place: renamed.use.symbol for renamed in outcome.renames
                }
                reports.extend(
                    SiteReport(
                        file=path,
                        line=located[refusal.place].line,
                        column=located[refusal.place].column,
                        symbol=symbols[refusal.place],
                        reason=refusal.reason,
                    )
                    for refusal in rewrite.refused
                )
                continue
            new_text = _apply_edits(text, rewrite.edits)
            migrated_texts[outcome.member] = new_text
            output = (
                _literate_rewrite(Path(path), text, new_text)
                if is_literate_path(path)
                else new_text
            )
            files.append(MigratedFile(path=path, text=output, changed=new_text != text))
        if not reports:
            self._check_captures(migrated_texts, outcomes)
        for record in records:
            migrated, record_reports = self.migrate_record(record, migrated_texts)
            reports.extend(record_reports)
            if migrated is not None:
                files.append(migrated)
        return DependencyMigration(
            lens=self.lens,
            files=tuple(sorted(files, key=lambda item: item.path)),
            unmigratable=tuple(reports),
        )

    def _report(
        self, path: str, places: Mapping[str, Place], item: Unmigratable
    ) -> SiteReport:
        place = places[item.use.place]
        return SiteReport(
            file=path,
            line=place.line,
            column=place.column,
            symbol=item.use.symbol,
            reason=self.reasons.get(item.use.symbol, item.reason),
        )

    def import_rewrite(
        self, outcome: MemberOutcome, graph: ModuleGraph, places: Mapping[str, Place]
    ) -> ImportRewrite:
        """The edits that move one module's uses to their images.

        Parameters
        ----------
        outcome : MemberOutcome
            What the lens does to the module.
        graph : ModuleGraph
            The module's graph against the old version.
        places : Mapping[str, Place]
            Its uses' places.

        Returns
        -------
        ImportRewrite
            The name, qualifier, and import edits (`module_path_edits`).
        """
        retargets: list[Retarget] = []
        for renamed in outcome.renames:
            old = _symbol(self.old_interfaces, renamed.use.symbol)
            new = _symbol(self.new_interfaces, renamed.new)
            if old is None or new is None:
                raise DependencyMigrationError(
                    f"the lens maps {renamed.use.symbol} to {renamed.new}, which "
                    f"the interfaces of {self.lens.package} do not both provide"
                )
            retargets.append(
                Retarget(
                    place=renamed.use.place,
                    previous=old.module,
                    module=new.module,
                    name=_last_segment(new.path),
                )
            )

        def image(module: str, name: str) -> Image | None:
            target = self.lens.image(f"{module}.{name}")
            found = None if target is None else _symbol(self.new_interfaces, target)
            if found is None:
                return None
            return Image(module=found.module, name=_last_segment(found.path))

        return module_path_edits(graph, places, retargets, image)

    def _check_captures(
        self, migrated: Mapping[str, str], outcomes: tuple[MemberOutcome, ...]
    ) -> None:
        for outcome in outcomes:
            if not outcome.renames:
                continue
            graph = self.workspace.load(
                outcome.member, self.new_build, overlay=migrated
            )
            uses, _located = _all_uses(graph, self.new_interfaces)
            expected = sorted(renamed.new for renamed in outcome.renames)
            actual = sorted(use.symbol for use in uses)
            if expected != actual:
                missing = sorted(set((Counter(expected) - Counter(actual)).elements()))
                raise PackageError(
                    "package-pin-mismatch",
                    f"migrating {outcome.member} to {self.label} would change what its names mean: "
                    + ", ".join(missing)
                    + " no longer resolve to the renamed symbols (another "
                    "declaration in scope captures the new name); rename that "
                    "declaration first",
                )

    def migrate_record(
        self, record: Path, migrated: Mapping[str, str]
    ) -> tuple[MigratedFile | None, tuple[SiteReport, ...]]:
        """Migrate one run record of one of the package's programs.

        Parameters
        ----------
        record : Path
            The record, as ``qvr run --json`` writes it.
        migrated : Mapping[str, str]
            The package's migrated module texts, by path.

        Returns
        -------
        tuple[MigratedFile | None, tuple[SiteReport, ...]]
            The migrated record (``None`` when a site of it has no
            counterpart) and the unmigratable sites.

        Raises
        ------
        DependencyMigrationError
            If the record is not a run record of one of the package's
            programs.
        """
        loaded: JsonData = json.loads(record.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise DependencyMigrationError(f"{record} is not a run record")
        data = loaded
        stored = data.get("sites")
        if not isinstance(stored, dict):
            raise DependencyMigrationError(
                f"{record} is not a run record: it has no site table"
            )
        table = SiteTable.from_data(stored)
        module = self._record_module(record, table)
        if module not in migrated:
            return None, (
                SiteReport(
                    file=str(record),
                    symbol=table.entry,
                    reason=f"its module {module} has unmigratable places",
                ),
            )
        new_table = self._site_table(module, table.entry, migrated)
        old_interface = _site_interface(table, self.old_build.root.version)
        new_interface = _site_interface(new_table, self.new_build.root.version)
        lens = DependencyLens.between(old_interface, new_interface)
        uses = tuple(Use(symbol=site.key, place=site.key) for site in table.sites)
        (outcome,) = lens.apply({str(record): uses})
        if outcome.unmigratable:
            return None, tuple(
                SiteReport(
                    file=str(record),
                    symbol=item.use.symbol,
                    reason=f"the stored site {item.use.symbol} has no counterpart in "
                    f"{table.entry} against {self.label}: its declaration changed",
                )
                for item in outcome.unmigratable
            )
        keys = {renamed.use.symbol: renamed.new for renamed in outcome.renames}
        renamed_names = self._renamed_flat_names()
        migrated_data: dict[str, JsonData] = {
            key: _rename_strings(value, renamed_names)
            for key, value in data.items()
            if key not in ("sites", "site_values")
        }
        migrated_data["sites"] = _json_data(new_table.to_data())
        values = data.get("site_values")
        if isinstance(values, dict):
            migrated_data["site_values"] = {
                keys.get(key, key): value for key, value in values.items()
            }
        text = json.dumps(migrated_data, indent=2) + "\n"
        original = record.read_text(encoding="utf-8")
        return MigratedFile(path=str(record), text=text, changed=text != original), ()

    def _record_module(self, record: Path, table: SiteTable) -> str:
        own = set(self.modules())
        for site in table.sites:
            if site.address.module in own:
                return site.address.module
        raise DependencyMigrationError(
            f"{record} is a run of {table.entry}, which no module of package "
            f"{self.new_build.root.name} declares"
        )

    def _site_table(
        self, module: str, entry: str, migrated: Mapping[str, str]
    ) -> SiteTable:
        built = self.workspace.build_module(module, self.new_build, overlay=migrated)
        if built.qiec is None:
            raise DependencyMigrationError(
                f"module {module} declares no program {entry}; the record is of "
                "another module"
            )
        return site_table(
            built.qiec,
            entry,
            root=module_display(built.flat.root),
            ties=site_ties(built.flat.module),
        )

    def _renamed_flat_names(self) -> dict[str, str]:
        renamed: dict[str, str] = {}
        for rename in self.lens.renames:
            old = _symbol(self.old_interfaces, rename.old)
            new = _symbol(self.new_interfaces, rename.new)
            if old is None or new is None or not old.origin or not new.origin:
                continue
            old_module, _, old_name = old.origin.rpartition(".")
            new_module, _, new_name = new.origin.rpartition(".")
            renamed[flat_name(_source(old_module), old_name)] = flat_name(
                _source(new_module), new_name
            )
        return renamed


def _source(module: str) -> SourceModule:
    return SourceModule(path=parse_module_path(module))


def _site_interface(table: SiteTable, version: Version) -> PackageInterface:
    return PackageInterface(
        package=table.entry,
        version=version,
        symbols=tuple(
            sorted(
                (
                    InterfaceSymbol(
                        path=site.key,
                        kind=f"site:{site.kind}",
                        module=site.address.module,
                        identity=site.identity,
                        body=site.identity,
                    )
                    for site in table.sites
                ),
                key=lambda symbol: symbol.path,
            )
        ),
    )


type JsonData = str | int | float | bool | None | list[JsonData] | dict[str, JsonData]


def _json_data(value: Mapping[str, object]) -> JsonData:
    loaded: JsonData = json.loads(json.dumps(value))
    return loaded


def _rename_strings(value: JsonData, names: Mapping[str, str]) -> JsonData:
    if isinstance(value, str):
        return names.get(value, value)
    if isinstance(value, list):
        return [_rename_strings(item, names) for item in value]
    if isinstance(value, dict):
        return {key: _rename_strings(item, names) for key, item in value.items()}
    return value


__all__ = [
    "DependencyMigration",
    "DependencyMigrationError",
    "DependencyMigrator",
    "MigratedFile",
    "SiteReport",
    "file_resolutions",
    "ImportRewrite",
    "Place",
]
