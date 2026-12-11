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

import json
from collections.abc import Iterable, Mapping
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
    if len(before) != len(after):
        raise DependencyMigrationError(f"renaming in {path} changed its line count")
    for i, (old, new) in enumerate(zip(before, after, strict=True)):
        if old == new:
            continue
        line = lines[i]
        end = len(line.rstrip())
        start = end - len(old)
        if not old or start < 0 or line[start:end] != old:
            raise DependencyMigrationError(
                f"cannot locate the renamed code at {path}:{i + 1}"
            )
        lines[i] = line[:start] + new + line[end:]
    result = "".join(lines)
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


class _Place(dx.Model):
    """Where a module names a symbol: the name segment's bytes and position."""

    start: int
    end: int
    line: int
    column: int


def _uses(
    graph: ModuleGraph, origins: Mapping[str, InterfaceSymbol]
) -> tuple[tuple[Use, ...], dict[str, _Place]]:
    uses: list[Use] = []
    places: dict[str, _Place] = {}
    for resolution in file_resolutions(graph):
        symbol = _symbol_path(resolution, origins)
        if symbol is None:
            continue
        place = f"{resolution.name_start}:{resolution.name_end}"
        if place in places:
            continue
        places[place] = _Place(
            start=resolution.name_start,
            end=resolution.name_end,
            line=resolution.line,
            column=resolution.column,
        )
        uses.append(Use(symbol=symbol.path, place=place))
    return tuple(uses), places


def _rename_feature(edits: tuple[Edit, ...]) -> Feature:
    def collect(view: SchemaView) -> Iterable[Edit]:
        del view
        return edits

    return Feature(name="dependency_lens", file_collectors=(collect,))


def _last_segment(path: str) -> str:
    return path.rsplit(".", 1)[-1]


class DependencyMigrator:
    """Migrate one package's modules and run records across a dependency change.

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
    """

    def __init__(
        self, workspace: Workspace, dependency: str, old: Version, new: Version
    ) -> None:
        self.workspace = workspace
        self.dependency = dependency
        self.old_version = old
        self.new_version = new
        locked = read_lockfile(workspace.root)
        if locked is None:
            raise DependencyMigrationError(
                f"{workspace.root} has no qvr.lock: the lockfile records the version "
                "migrated from; lock the package before changing the dependency"
            )
        self.old_build = workspace.locked_build(locked)
        self.new_build = workspace.resolve()
        self.old_package = self._package(self.old_build, old, "locked build")
        self.new_package = self._package(self.new_build, new, "manifest")
        self.old_interface = package_version_interface(
            Path(self.old_package.directory), workspace.cache
        ).interface
        self.new_interface = package_version_interface(
            Path(self.new_package.directory), workspace.cache
        ).interface
        emitted = read_emitted_lens(
            Path(self.new_package.directory), dependency, old, new
        )
        self.lens = (
            emitted
            if emitted is not None
            else DependencyLens.between(self.old_interface, self.new_interface)
        )

    def _package(self, build: Resolution, version: Version, which: str) -> Package:
        package = build.package(self.dependency)
        if package is None:
            raise DependencyMigrationError(
                f"the {which} of {self.workspace.root} has no package {self.dependency}"
            )
        if package.version != version:
            raise DependencyMigrationError(
                f"the {which} has {package.describe()}, not {self.dependency} "
                f"{version.render()}"
            )
        return package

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
        origins = _origins(self.old_interface)
        fleet: dict[str, tuple[Use, ...]] = {}
        places: dict[str, dict[str, _Place]] = {}
        sources: dict[str, tuple[str, str]] = {}
        for module in self.modules():
            graph = self.workspace.load(module, self.old_build)
            source = graph.loaded[graph.root].source
            uses, located = _uses(graph, origins)
            fleet[module] = uses
            places[module] = located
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
            new_text = self._rewrite(outcome, places[outcome.member], text)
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

    @staticmethod
    def _report(
        path: str, places: Mapping[str, _Place], item: Unmigratable
    ) -> SiteReport:
        place = places[item.use.place]
        return SiteReport(
            file=path,
            line=place.line,
            column=place.column,
            symbol=item.use.symbol,
            reason=item.reason,
        )

    def _rewrite(
        self, outcome: MemberOutcome, places: Mapping[str, _Place], text: str
    ) -> str:
        edits: list[Edit] = []
        source = text.encode("utf-8")
        for renamed in outcome.renames:
            place = places[renamed.use.place]
            old_name = source[place.start : place.end].decode("utf-8")
            new_name = _last_segment(renamed.new)
            if old_name == new_name:
                continue
            edits.append(Edit(start=place.start, end=place.end, replacement=new_name))
        if not edits:
            return text
        migrated = migrate_with(
            (_rename_feature(tuple(edits)),),
            source,
            source_revision=_MIGRATION_REVISION,
            target_revision=_MIGRATION_REVISION,
        )
        return migrated.decode("utf-8")

    def _check_captures(
        self, migrated: Mapping[str, str], outcomes: tuple[MemberOutcome, ...]
    ) -> None:
        origins = _origins(self.new_interface)
        for outcome in outcomes:
            if not outcome.renames:
                continue
            graph = self.workspace.load(
                outcome.member, self.new_build, overlay=migrated
            )
            uses, _located = _uses(graph, origins)
            expected = sorted(renamed.new for renamed in outcome.renames)
            actual = sorted(use.symbol for use in uses)
            if expected != actual:
                missing = sorted(set(expected) - set(actual))
                raise PackageError(
                    "package-pin-mismatch",
                    f"migrating {outcome.member} to {self.dependency} "
                    f"{self.new_version.render()} would change what its names mean: "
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
        old_interface = _site_interface(table, self.old_version)
        new_interface = _site_interface(new_table, self.new_version)
        lens = DependencyLens.between(old_interface, new_interface)
        uses = tuple(Use(symbol=site.key, place=site.key) for site in table.sites)
        (outcome,) = lens.apply({str(record): uses})
        if outcome.unmigratable:
            return None, tuple(
                SiteReport(
                    file=str(record),
                    symbol=item.use.symbol,
                    reason=f"the stored site {item.use.symbol} has no counterpart in "
                    f"{table.entry} against {self.dependency} "
                    f"{self.new_version.render()}: its declaration changed",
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
            old = self.old_interface.symbol(rename.old)
            new = self.new_interface.symbol(rename.new)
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
]
