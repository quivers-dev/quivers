"""``qvr migrate`` command.

Lowers ``.qvr`` source forward along the QVR grammar release chain
declared in [`quivers.cli.migrations`][quivers.cli.migrations].

Surface::

    qvr migrate path/to/file.qvr [paths...]
    qvr migrate --from v0.10.0 --to HEAD --dry-run docs/examples/source/
    qvr migrate --output OUT_DIR --to HEAD path/to/file.qvr
    qvr migrate --manifests DIR... [--name WORKSPACE] [--from-workspace DIR]...

``--from`` is required because existing QVR source does not carry an
unambiguous grammar-version marker; ``--to`` defaults to ``HEAD``. Both must be members of
`quivers.cli.migrations.CHAIN`; the CLI composes the
intermediate adjacent-pair migrators automatically, so adding a new
release is purely additive to the migrations package.

The ``.qvr`` files are migrated in units: the modules of one package
workspace form a unit, as do the other files below one directory argument
and the other files named directly. A hop that reads what source means
resolves each file within its unit. Every file of every unit is migrated
before anything is written, so a refusal anywhere writes nothing, and the
notes a hop attaches to sites it leaves for review are printed as
``PATH:LINE:COLUMN: note: ...``.

Markdown files, including literate ``.qvr.md`` modules, are migrated
block by block, each block a unit of its own: every fenced ``qvr`` block
is rewritten in place, honoring
its ``<!-- compile: ... -->`` marker (see
`quivers.cli._markdown_migration`). A ``compile: false`` fragment is
attempted on its own and always listed as ``review PATH:LINE`` for a
reader to check, whether or not it migrated.

The units of one run migrate in dependency order. A unit is checked
against the migrated text of every other unit of the run that it reads,
and the order follows from the files each check loads, so the modules of
a multi-module package or of the standard library migrate in one command
whatever order the paths are given in.

``--dry-run`` reports which files would change without writing
output. ``--output DIR`` writes migrated copies under ``DIR``
instead of overwriting the originals.

``--manifests DIR...`` rewrites the manifests, claim declarations, READMEs, and
literate prose of workspaces and packages so that each package is named with
its workspace, and locks the packages again (see
`quivers.packages.manifest_migration`).

``--dependency PKG@OLD..NEW`` migrates the modules of the package containing
the working directory (and the run records given as paths) from one version
of a dependency to another, along the dependency's interface lens (see
`quivers.packages.migration`).
"""

from __future__ import annotations

import argparse
import os
import stat
import sys
from functools import partial
from pathlib import Path
from typing import Iterable

import didactic.api as dx

from quivers.cli._markdown_migration import (
    is_literate,
    is_markdown,
    migrate_markdown,
)
from quivers.cli.migrations import (
    CHAIN,
    IDENTITY_PAIRS,
    MigrationError,
    compose_checked_migration,
    compose_unit_migration,
    lift_file_migrator,
    parse_validated_source,
    vcs_coverage_report,
)
from quivers.cli.migrations._findings import RunFindings, findings_of_run
from quivers.cli.migrations._unit import (
    FileMigrationError,
    MigrationNote,
    MigrationUnit,
    UnitMigrator,
)
from quivers.packages.git import GitError
from quivers.packages.index import PackageIndexError
from quivers.packages.lockfile import LockfileError
from quivers.packages.manifest import ManifestError, find_package_root
from quivers.packages.manifest_migration import (
    ManifestMigrationError,
    SourceMigration,
    apply_source_migration,
    plan_source_migration,
)
from quivers.packages.resolve import Resolution, ResolutionError
from quivers.packages.sources import Package
from quivers.packages.surface import SurfaceError, at_running_surface, written_surface
from quivers.packages.workspace import (
    PackageError,
    package_module_of,
    standing_build,
)
from quivers.cli.migrations._grammar import HistoricalGrammarUnavailable
from quivers.dsl.literate.tangle import read_module_text
from quivers.dsl.modules.errors import ModuleError
from quivers.dsl.source_files import recorded_source_reads, source_overrides
from quivers.cli._derivation_migration import migrate_derivation_main
from quivers.cli.packages import migrate_dependency_main


class MigrateError(Exception):
    """Raised by the migrate CLI on a recoverable user-facing error."""


class _ReadsUnmigrated(BaseException):
    """Raised to abandon a unit whose module graph loads an unmigrated unit."""


class _ReopensMigrated(BaseException):
    """Raised to abandon a unit that found a fact about a migrated unit's file."""


class _MigrationInput(dx.Model):
    """One source path and its relative migration destination.

    Parameters
    ----------
    source : Path
        Input source file.
    relative_output : Path
        Destination relative to the requested output directory.
    unit : str
        The unit the file is migrated in: its package workspace's root,
        or the directory argument it was found below, or ``""`` for a
        file named directly.
    """

    source: Path
    relative_output: Path
    unit: str = ""


def _unit_key(path: Path, argument: str) -> str:
    """The unit a ``.qvr`` file is migrated in.

    Parameters
    ----------
    path : Path
        The file.
    argument : str
        The directory argument it was found below, or ``""`` when it was
        named directly.

    Returns
    -------
    str
        The root of the package workspace the file is a module of, or
        else ``argument``.

    Raises
    ------
    MigrateError
        If the nearest package manifest is malformed.
    """
    try:
        found = package_module_of(path)
    except ManifestError as error:
        raise MigrateError(f"{path}: {error}") from error
    if found is not None:
        return str(found[0].root)
    return argument


def _atomic_write(
    target: Path,
    data: bytes,
    *,
    source_mode: int | None = None,
) -> None:
    """Validate and atomically replace ``target`` with ``data``.

    Parameters
    ----------
    target : Path
        Migration destination.
    data : bytes
        Complete checked source bytes to write.
    source_mode : int or None
        Permission bits to preserve when creating a new destination.

    Raises
    ------
    OSError
        If writing, readback verification, or atomic replacement fails.
    """
    from quivers._atomic import atomic_output

    with atomic_output(target, source_mode=source_mode) as temporary:
        temporary.write_bytes(data)
        if temporary.read_bytes() != data:
            raise OSError(f"staged migration write was incomplete: {temporary}")


def _walk_inputs(
    paths: Iterable[str],
    *,
    excluded_roots: tuple[Path, ...] = (),
) -> list[_MigrationInput]:
    """Expand inputs while retaining each file's relative topology."""
    out: list[_MigrationInput] = []
    excluded = tuple(root.resolve(strict=False) for root in excluded_roots)

    def is_excluded(path: Path) -> bool:
        resolved = path.resolve(strict=False)
        return any(
            resolved == root or resolved.is_relative_to(root) for root in excluded
        )

    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            for current, directories, files in os.walk(p):
                current_path = Path(current)
                directories[:] = sorted(
                    directory
                    for directory in directories
                    if directory != ".qvr" and not is_excluded(current_path / directory)
                )
                for filename in sorted(files):
                    child = current_path / filename
                    migratable = child.suffix == ".qvr" or is_markdown(child)
                    if migratable and not is_excluded(child):
                        out.append(
                            _MigrationInput(
                                source=child,
                                relative_output=child.relative_to(p),
                                unit=_unit_key(child, raw),
                            )
                        )
        elif p.suffix == ".qvr" or is_markdown(p):
            if not p.is_file():
                raise MigrateError(f"input file does not exist: {raw!r}")
            out.append(
                _MigrationInput(
                    source=p, relative_output=Path(p.name), unit=_unit_key(p, "")
                )
            )
        else:
            raise MigrateError(
                f"unsupported input {raw!r}: not a directory, ``.qvr`` file, "
                "or Markdown file",
            )
    return out


def _migrate_markdown_file(
    path: Path,
    source: bytes,
    migrate: UnitMigrator,
    notes: list[MigrationNote],
    roots: tuple[str, ...] = (),
    build: str | None = None,
    review: list[str] | None = None,
) -> bytes:
    """Migrate the fenced QVR blocks of a Markdown file, each block a unit.

    The document's cumulative blocks are one unit together, the module they
    tangle into, and its ``compile: file`` blocks are one unit together,
    each at its package path below a root named for the document.

    Parameters
    ----------
    path : Path
        The Markdown file.
    source : bytes
        Its bytes.
    migrate : Callable[[MigrationUnit], UnitMigration]
        The composed migration of units.
    notes : list[MigrationNote]
        Where the notes of each block's migration are appended.
    roots : tuple[str, ...]
        Further import roots of each block's unit.
    build : str | None
        The root of the workspace whose build reads the blocks, when not
        the package the file lies in.
    review : list[str] | None
        Where a line is appended for each block listed for review, if
        anywhere.

    Returns
    -------
    bytes
        The migrated file.

    Raises
    ------
    MigrationError
        If a block that is not a ``compile: false`` fragment does not
        migrate.
    UnicodeDecodeError
        If the file is not UTF-8.
    """

    def noted(found: tuple[MigrationNote, ...]) -> None:
        """Keep a block's notes, a refused block's file being the document."""
        notes.extend(
            note if note.refuses is None else note.with_(refuses=str(path))
            for note in found
        )

    def migrate_block(block: bytes, *, fragment: bool = False) -> bytes:
        try:
            result = migrate(
                MigrationUnit.of(
                    ((f"{path}#block", block),),
                    roots=roots,
                    build=build,
                    fragment=fragment,
                )
            )
        except FileMigrationError as error:
            raise MigrationError(str(error)) from error
        noted(result.notes)
        return result.files[0].source

    def migrate_package(files: tuple[tuple[str, str], ...]) -> tuple[str, ...]:
        root = f"{path}#files"
        try:
            result = migrate(
                MigrationUnit.of(
                    ((f"{root}/{name}", body.encode("utf-8")) for name, body in files),
                    roots=(root, *roots),
                    build=build,
                )
            )
        except FileMigrationError as error:
            raise MigrationError(f"{error.path}: {error}") from error
        noted(result.notes)
        return tuple(item.source.decode("utf-8") for item in result.files)

    result = migrate_markdown(
        source.decode("utf-8"),
        migrate_block,
        path=path,
        literate=is_literate(path),
        migrate_package=migrate_package,
        migrate_fragment=partial(migrate_block, fragment=True),
    )
    for outcome in result.outcomes:
        if review is not None and outcome.status == "review":
            review.append(f"review {path}:{outcome.line}: {outcome.detail}")
    return result.text.encode("utf-8")


class _RunItem(dx.Model):
    """One unit of a migration run: what migrates and is checked together.

    Parameters
    ----------
    files : tuple[Path, ...]
        The unit's files, in walk order.
    markdown : bool
        Whether the unit is one Markdown file, migrated by its blocks.
    dependency : bool
        Whether the unit is a module of a package outside the run that a
        unit of the run reads: it is migrated in memory, so that its
        readers are checked against its migrated text, and never written.
    build : Path | None
        For a dependency, the root of the workspace whose build reads it:
        that of the unit that first read it.
    release : str | None
        For a dependency, the release its package states it is written at,
        when that is not the run's own.
    quiet : bool
        Whether the blocks of a Markdown file listed for review are left
        unprinted, as those of a dependency are.
    """

    files: tuple[Path, ...]
    markdown: bool = False
    dependency: bool = False
    build: Path | None = None
    release: str | None = None
    quiet: bool = False


def _run_items(inputs: list[_MigrationInput], *, quiet: bool = False) -> list[_RunItem]:
    """Group the inputs into the run's units.

    Parameters
    ----------
    inputs : list[_MigrationInput]
        The inputs, in walk order.
    quiet : bool
        Whether the units print nothing.

    Returns
    -------
    list[_RunItem]
        Each Markdown file alone, in walk order, then the ``.qvr`` files of
        each unit key together, in the order the keys are first met.
    """
    units: dict[str, list[Path]] = {}
    items: list[_RunItem] = []
    for item in inputs:
        if is_markdown(item.source):
            items.append(_RunItem(files=(item.source,), markdown=True, quiet=quiet))
        else:
            units.setdefault(item.unit, []).append(item.source)
    items.extend(_RunItem(files=tuple(members)) for members in units.values())
    return items


def _migrate_item(
    item: _RunItem,
    sources: dict[Path, bytes],
    migrate: UnitMigrator,
    roots: tuple[str, ...],
    review: list[str],
) -> tuple[dict[Path, bytes], list[MigrationNote]]:
    """Migrate one unit of the run.

    Parameters
    ----------
    item : _RunItem
        The unit.
    sources : dict[Path, bytes]
        Each input's bytes.
    migrate : Callable[[MigrationUnit], UnitMigration]
        The composed migration of units.
    roots : tuple[str, ...]
        Further import roots of every unit's loose files.
    review : list[str]
        Where the lines listing a Markdown file's blocks for review are
        appended.

    Returns
    -------
    tuple[dict[Path, bytes], list[MigrationNote]]
        Each of the unit's files migrated, and the notes the hops attached.

    Raises
    ------
    FileMigrationError
        If a file or block of the unit does not migrate; it names the file.
    UnicodeDecodeError
        If a Markdown file is not UTF-8.
    """
    notes: list[MigrationNote] = []
    build = str(item.build) if item.build is not None else None
    if item.markdown:
        (path,) = item.files
        try:
            text = _migrate_markdown_file(
                path,
                sources[path],
                migrate,
                notes,
                roots,
                build=build,
                review=None if item.dependency or item.quiet else review,
            )
        except MigrationError as error:
            raise FileMigrationError.located(str(path), error) from error
        return {path: text}, notes
    result = migrate(
        MigrationUnit.of(
            ((str(path), sources[path]) for path in item.files),
            roots=roots,
            build=build,
        )
    )
    migrated = {
        path: migrated_file.source
        for path, migrated_file in zip(item.files, result.files, strict=True)
    }
    return migrated, list(result.notes)


def _reading_build(item: _RunItem) -> Path | None:
    """The root of the workspace whose build reads a unit of the run.

    Parameters
    ----------
    item : _RunItem
        The unit.

    Returns
    -------
    Path | None
        The unit's own `build` when it has one; else the root of the
        package directory its first file lies in, if any.

    Raises
    ------
    FileMigrationError
        If that package's manifest is malformed.
    """
    if item.build is not None:
        return item.build
    try:
        return find_package_root(item.files[0].resolve(strict=False))
    except ManifestError as error:
        raise FileMigrationError(str(item.files[0]), str(error)) from error


class _Span(dx.Model):
    """The releases a run migrates between.

    Parameters
    ----------
    source : str
        The release the run's files are written at, a member of `CHAIN`.
    target : str
        The release they are migrated to, a later member of `CHAIN`.
    """

    source: str
    target: str

    def written(self, package: Package) -> str:
        """The release a package outside the run is migrated from.

        A package that names its surface is written there. One that states a
        ``quivers`` constraint is written at no release earlier than the
        constraint admits, and otherwise at the run's.

        Parameters
        ----------
        package : Package
            The package.

        Returns
        -------
        str
            A member of `CHAIN`; `target` when no hop of the run changes the
            package.

        Raises
        ------
        SurfaceError
            If the package names a surface the compiler does not have.
        """
        try:
            stated = written_surface(package)
        except SurfaceError:
            if package.language:
                raise
            return self.source
        if stated not in CHAIN:
            return self.target
        if not package.language and CHAIN.index(stated) < CHAIN.index(self.source):
            return self.source
        hops = CHAIN[CHAIN.index(stated) : CHAIN.index(self.target) + 1]
        if all(pair in IDENTITY_PAIRS for pair in zip(hops, hops[1:])):
            return self.target
        return stated


def _dependency_item(
    path: Path, reader: _RunItem, span: _Span | None
) -> _RunItem | None:
    """The unit standing for a file outside the run that a unit read.

    Parameters
    ----------
    path : Path
        The file read, resolved.
    reader : _RunItem
        The unit that read it.
    span : _Span | None
        The releases the run migrates between; None for a rewrite of
        sources at one release.

    Returns
    -------
    _RunItem | None
        The file as a dependency unit, read in the reader's build, when it
        is a module of a package (`package_module_of`) that some hop of the
        run changes (`_Span.written`); None for a file that is read as it
        is written: a module of the standard library, of a package that states
        the target's surface, or of a fetched package, which a build already
        reads at the running surface (`quivers.packages.surface`).

    Raises
    ------
    FileMigrationError
        If the package's manifest is malformed or names a surface the compiler
        does not have, or the module does not parse at the target's surface,
        which its package states.
    """
    if at_running_surface(path):
        return None
    try:
        found = package_module_of(path)
        if found is None:
            return None
        package = found[0].sources.root_package()
        package = package.with_(language=package.manifest.language)
        release = None if span is None else span.written(package)
    except (ManifestError, SurfaceError) as error:
        raise FileMigrationError(str(path), str(error)) from error
    if span is not None and release == span.target:
        try:
            parse_validated_source(span.target, read_module_text(path).encode("utf-8"))
        except MigrationError as error:
            stated = (
                f"names the surface {package.language}"
                if package.language
                else f"requires quivers = {package.manifest.quivers!r}"
            )
            raise FileMigrationError(
                str(path),
                f"{package.describe()} {stated}, so its modules are read as they are "
                f"written, and this one does not parse there: {error}; state the "
                "release it is written at, or migrate it in this run",
            ) from error
        return None
    return _RunItem(
        files=(path,),
        markdown=is_markdown(path),
        dependency=True,
        build=_reading_build(reader),
        release=None if span is None or release == span.source else release,
    )


def _migrate_all(
    inputs: list[_MigrationInput],
    sources: dict[Path, bytes],
    migrate: UnitMigrator,
    roots: tuple[str, ...] = (),
    *,
    span: _Span | None = None,
    quiet: bool = False,
) -> tuple[dict[Path, bytes], list[MigrationNote]]:
    """Migrate every input before anything is written, in dependency order.

    A unit is checked against the migrated text of every other unit of the
    run it reads: the files of a migrated unit stand in for themselves on
    disk (`quivers.dsl.source_files.source_overrides`) while the units
    after it are checked. Which units a unit reads is recorded as it is
    loaded and checked (`quivers.dsl.source_files.recorded_source_reads`):
    a unit that reads a file of a unit not yet migrated is set aside, that
    unit is migrated first, and the first is started again. A unit is set
    aside as soon as one of its module graphs is loaded, before that graph
    is checked, since nothing of the check would be kept. The order follows
    from the files each check loads, the standard library's and the meta
    library's included, so no list of modules fixes it.

    A unit may find a fact about a file of a unit already migrated that
    changes how the file migrates, such as a lexicon that makes a library's
    item slots positions (`quivers.cli.migrations._findings`). That unit and
    every migrated unit that read one of its files are then migrated again
    under the fact, and the unit that found it is started again. What no
    unit decides is refused once every unit is migrated.

    A module of a package outside the run that a unit reads, a path
    dependency's or one below an import root, is migrated in memory from
    the release its package states it is written at (`_Span.written`), in
    the build of the unit that read it, and its readers are checked against
    that text. A package that states the target's surface is read as it is
    written. A dependency is never written; one that does not migrate, or
    does not parse where its package says it is written, refuses the run,
    naming its file.

    Parameters
    ----------
    inputs : list[_MigrationInput]
        The inputs, in walk order.
    sources : dict[Path, bytes]
        Each input's bytes.
    migrate : Callable[[MigrationUnit], UnitMigration]
        The composed migration of units.
    roots : tuple[str, ...]
        Further import roots of every unit's loose files.
    span : _Span | None
        The releases ``migrate`` runs between; None when it is a rewrite of
        sources at one release, which every module read is given.
    quiet : bool
        Whether to print nothing.

    Returns
    -------
    tuple[dict[Path, bytes], list[MigrationNote]]
        Each input's migrated bytes, and every note the hops attached, in
        the order the units migrated.

    Raises
    ------
    FileMigrationError
        If any file or block does not migrate, a dependency read in
        memory does not migrate, a site of a written file depends on units
        outside the run, or two units each read a file of the
        other; it names the file.
    UnicodeDecodeError
        If a Markdown file is not UTF-8.
    """
    items = _run_items(inputs, quiet=quiet)
    owners = {
        path.resolve(strict=False): index
        for index, item in enumerate(items)
        for path in item.files
    }
    outputs: dict[int, dict[Path, bytes]] = {}
    notes: dict[int, list[MigrationNote]] = {}
    reviews: dict[int, list[str]] = {}
    read_by: dict[int, frozenset[Path]] = {}
    active: list[int] = []
    reasons: dict[int, Path] = {}
    refused: dict[int, FileMigrationError] = {}
    as_written: set[Path] = set()

    def reopen(files: frozenset[Path]) -> None:
        """Migrate files again under the facts a unit found about them.

        Parameters
        ----------
        files : frozenset[Path]
            The files, resolved.

        Raises
        ------
        _ReopensMigrated
            If a migrated unit of the run holds one. Without one the files
            are outside the run, and they read as they are written.
        """
        held = {owners[file] for file in files if owners.get(file) in outputs}
        if not held:
            return
        stale = {
            path.resolve(strict=False) for index in held for path in items[index].files
        }
        for index in [*outputs]:
            if index in held or read_by[index] & stale:
                del outputs[index], notes[index], reviews[index], read_by[index]
        raise _ReopensMigrated

    findings = RunFindings(reopen)

    def unmigrated(index: int, reads: set[Path]) -> dict[int, Path]:
        """The other units a unit read that are not migrated yet.

        Parameters
        ----------
        index : int
            The unit.
        reads : set[Path]
            The files it read. A module of a package outside the run
            among them becomes a dependency unit.

        Returns
        -------
        dict[int, Path]
            The first file read of each unit.
        """
        waiting: dict[int, Path] = {}
        for path in sorted(reads):
            if path in as_written:
                continue
            other = owners.get(path)
            if other is None:
                dependency = _dependency_item(path, items[index], span)
                if dependency is None:
                    as_written.add(path)
                    continue
                other = len(items)
                items.append(dependency)
                owners[path] = other
                sources[path] = path.read_bytes()
            if other != index and other not in outputs:
                waiting.setdefault(other, path)
        return waiting

    def finish(index: int) -> None:
        """Migrate a unit once every unit it reads is migrated.

        A unit that does not migrate is recorded in ``refused`` with its
        refusal, and a unit that reads one with the refusal of what it
        reads; the run goes on to the others.

        Parameters
        ----------
        index : int
            The unit.
        """

        def loaded(reads: set[Path]) -> None:
            """Set the unit aside when a graph of it loads an unmigrated unit.

            Parameters
            ----------
            reads : set[Path]
                The files the unit has read so far.

            Raises
            ------
            _ReadsUnmigrated
                If one of them is a file of a unit not yet migrated.
            """
            if unmigrated(index, reads):
                raise _ReadsUnmigrated

        active.append(index)
        while True:
            failure: MigrationError | None = None
            output: dict[Path, bytes] = {}
            found: list[MigrationNote] = []
            listed: list[str] = []
            complete = True
            standing = {
                path.resolve(strict=False): data
                for migrated in outputs.values()
                for path, data in migrated.items()
            }
            findings.forget(items[index].files)
            with source_overrides(standing), recorded_source_reads(loaded) as reads:
                try:
                    release = items[index].release
                    output, found = _migrate_item(
                        items[index],
                        sources,
                        migrate
                        if release is None or span is None
                        else compose_checked_migration(release, span.target),
                        roots,
                        listed,
                    )
                except MigrationError as error:
                    failure = error
                except _ReadsUnmigrated, _ReopensMigrated:
                    complete = False
            waiting = unmigrated(index, reads)
            if complete and not waiting:
                break
            for other, path in sorted(waiting.items()):
                if other in active:
                    raise FileMigrationError(
                        str(path),
                        f"its unit reads {reasons[other]}, and that unit's "
                        f"migration reads {path} back; migrate the files that "
                        "import each other in one unit, below one directory "
                        "argument",
                    )
                reasons[index] = path
                # Finishing an earlier unit of these can finish this one.
                if other not in outputs and other not in refused:
                    finish(other)
                if other in refused:
                    active.pop()
                    refused[index] = refused[other]
                    return
        active.pop()
        item = items[index]
        if failure is not None and item.dependency:
            refused[index] = FileMigrationError(
                str(item.files[0]),
                "a module a file of the run imports, migrated in memory and "
                f"never written, does not migrate: {failure}",
            )
            refused[index].__cause__ = failure
            return
        if failure is not None:
            refused[index] = FileMigrationError.located(str(item.files[0]), failure)
            return
        outputs[index] = output
        notes[index] = found
        reviews[index] = listed
        read_by[index] = frozenset(reads)

    written = range(len(items))
    with findings_of_run(findings):
        while unfinished := [
            index for index in written if index not in outputs and index not in refused
        ]:
            finish(unfinished[0])
    if refused:
        raise FileMigrationError.joined(tuple(refused.values()))
    undecided = findings.settle(lambda path: owners[path] in written)
    for index in outputs:
        if index in written:
            for line in reviews[index]:
                print(line)
    return (
        {path: data for index in written for path, data in outputs[index].items()},
        [
            *(note for index in outputs if index in written for note in notes[index]),
            *undecided,
        ],
    )


def migrate_package(
    sources: dict[Path, bytes], build: Resolution, from_ref: str
) -> dict[Path, bytes]:
    """Migrate the modules of a package to the current grammar, in memory.

    Parameters
    ----------
    sources : dict[Path, bytes]
        Each module file's bytes.
    build : Resolution
        The build they are read in, whose root is their package.
    from_ref : str
        The release of the migration chain they are written at.

    Returns
    -------
    dict[Path, bytes]
        Each file's migrated bytes.

    Raises
    ------
    MigrationError
        If a module does not migrate; a `FileMigrationError` names its file.
    """
    inputs = [
        _MigrationInput(
            source=path, relative_output=Path(path.name), unit=build.root.name
        )
        for path in sources
    ]
    with standing_build(build):
        migrated, _notes = _migrate_all(
            inputs,
            sources,
            compose_unit_migration(from_ref, "HEAD"),
            span=_Span(source=from_ref, target="HEAD"),
            quiet=True,
        )
    return migrated


def migrate_manifests_main(args: argparse.Namespace) -> int:
    """Run ``qvr migrate --manifests``.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments.

    Returns
    -------
    int
        0 when every directory is migrated, or would be under ``--dry-run``;
        2 when the command is malformed or a directory is refused, and then
        every file of every directory is as it was.
    """
    if any((args.from_ref, args.to_ref, args.check, args.output, args.roots)):
        print(
            "qvr migrate: --manifests takes directories, --name, --from-workspace, "
            "and --dry-run",
            file=sys.stderr,
        )
        return 2
    if not args.paths or (args.name and len(args.paths) > 1):
        print(
            "qvr migrate: --name names the workspace of one directory"
            if args.paths
            else "qvr migrate: --manifests needs the directory of a workspace or package",
            file=sys.stderr,
        )
        return 2
    others = [Path(path) for path in args.from_workspaces or ()]
    try:
        plans = [
            plan_source_migration(
                Path(path), name=args.name or "", from_workspaces=others
            )
            for path in args.paths
        ]
        plan = SourceMigration(
            changes=tuple(change for found in plans for change in found.changes),
            locks=tuple(lock for found in plans for lock in found.locks),
            notes=tuple(note for found in plans for note in found.notes),
        )
        for note in plan.notes:
            print(f"note: {note}")
        if not args.dry_run:
            apply_source_migration(plan, from_workspaces=others)
    except (
        GitError,
        LockfileError,
        ManifestError,
        ManifestMigrationError,
        ModuleError,
        PackageError,
        PackageIndexError,
        ResolutionError,
        SurfaceError,
    ) as error:
        print(f"qvr migrate: {error}", file=sys.stderr)
        return 2
    verb = "would rewrite" if args.dry_run else "rewrote"
    for change in plan.changes:
        print(f"{verb} {change.path}")
    for directory in plan.locks:
        lock = Path(directory) / "qvr.lock"
        print(f"{'would lock' if args.dry_run else 'locked'} {lock}")
    if not plan.changes and not plan.locks:
        print("nothing to rewrite")
    return 0


def main(args: argparse.Namespace) -> int:
    """Entry point invoked by the top-level ``qvr`` dispatcher.

    Returns 0 when every file migrated and the target reads it; 1 when the
    files are written and the current compiler refuses one of them, each
    named with the place of the refusal; 2 when nothing is written, on
    invalid input or a refused migration.
    """
    grammar_packages = getattr(args, "grammar_packages", False)
    if grammar_packages and (
        args.dependency
        or getattr(args, "derivation", None)
        or args.check
        or args.from_ref
        or args.to_ref
    ):
        print(
            "qvr migrate: --grammar-packages takes current sources and runs independently of other migrations",
            file=sys.stderr,
        )
        return 2
    if getattr(args, "manifests", False):
        if grammar_packages or args.dependency or args.derivation:
            print(
                "qvr migrate: --manifests runs independently of other migrations",
                file=sys.stderr,
            )
            return 2
        return migrate_manifests_main(args)
    if getattr(args, "name", None) or getattr(args, "from_workspaces", None):
        print(
            "qvr migrate: --name and --from-workspace go with --manifests",
            file=sys.stderr,
        )
        return 2
    if getattr(args, "dependency", None) and getattr(args, "derivation", None):
        print(
            "qvr migrate: --dependency and --derivation are separate migrations; "
            "run one, lock, then the other",
            file=sys.stderr,
        )
        return 2
    if getattr(args, "dependency", None):
        return migrate_dependency_main(args)
    if getattr(args, "derivation", None):
        return migrate_derivation_main(args)
    # ``--check`` runs the panproto-VCS coverage check across the
    # migration chain. For each adjacent (from, to) pair, computes
    # the schema diff and reports any source rule removed at the
    # target whose hop migrator has no converter. Non-zero exit
    # if any pair has uncovered removed rules.
    if getattr(args, "check", False):
        try:
            reports = vcs_coverage_report()
        except (MigrationError, HistoricalGrammarUnavailable) as exc:
            print(f"qvr migrate: {exc}", file=sys.stderr)
            return 2
        any_uncovered = False
        for r in reports:
            print(r.format())
            if r.uncovered_removed:
                any_uncovered = True
        return 1 if any_uncovered else 0

    if args.from_ref is None and not grammar_packages:
        print(
            "qvr migrate: --from is required because QVR source files do not "
            "encode an unambiguous grammar version",
            file=sys.stderr,
        )
        return 2
    from_ref = args.from_ref
    targets: list[str] = args.to_ref or []
    if len(targets) > 1:
        print(
            "qvr migrate: --to names one grammar revision; it repeats only with "
            "--derivation, where it names target packages",
            file=sys.stderr,
        )
        return 2
    to_ref = targets[0] if targets else "HEAD"
    out_root = Path(args.output) if args.output is not None else None

    if out_root is not None:
        resolved_output = out_root.resolve(strict=False)
        for raw in args.paths:
            input_path = Path(raw)
            if (
                input_path.is_dir()
                and input_path.resolve(strict=False) == resolved_output
            ):
                print(
                    "qvr migrate: --output cannot be the same directory as an input",
                    file=sys.stderr,
                )
                return 2

    try:
        if grammar_packages:
            from quivers.cli.migrations._grammar_packages import migrate_grammar_imports

            migrate_units = lift_file_migrator(migrate_grammar_imports)
            to_ref = "grammar package imports"
            span = None
        else:
            assert from_ref is not None
            migrate_units = compose_checked_migration(from_ref, to_ref)
            span = _Span(source=from_ref, target=to_ref)
        inputs = _walk_inputs(
            args.paths,
            excluded_roots=(out_root,) if out_root is not None else (),
        )
    except (MigrateError, MigrationError) as exc:
        print(f"qvr migrate: {exc}", file=sys.stderr)
        return 2

    if not inputs:
        print("qvr migrate: no .qvr or Markdown files to migrate", file=sys.stderr)
        return 2

    if out_root is not None:
        source_paths = {
            item.source.resolve(strict=False): item.source for item in inputs
        }
        destinations: dict[Path, Path] = {}
        for item in inputs:
            destination = (out_root / item.relative_output).resolve(strict=False)
            aliased_source = source_paths.get(destination)
            if aliased_source is not None:
                print(
                    f"qvr migrate: output {out_root / item.relative_output} "
                    f"aliases input {aliased_source}",
                    file=sys.stderr,
                )
                return 2
            prior = destinations.get(destination)
            if prior is not None and prior != item.source:
                print(
                    f"qvr migrate: output collision: {prior} and {item.source} "
                    f"both map to {out_root / item.relative_output}",
                    file=sys.stderr,
                )
                return 2
            destinations[destination] = item.source

    sources: dict[Path, bytes] = {}
    modes: dict[Path, int] = {}
    for item in inputs:
        try:
            sources[item.source] = item.source.read_bytes()
            modes[item.source] = stat.S_IMODE(item.source.stat().st_mode)
        except OSError as exc:
            print(f"qvr migrate: {item.source}: {exc}", file=sys.stderr)
            return 2
    try:
        roots = tuple(
            str(Path(root).resolve(strict=False)) for root in args.roots or ()
        )
        migrated, notes = _migrate_all(inputs, sources, migrate_units, roots, span=span)
    except FileMigrationError as exc:
        for error in exc.each():
            print(f"qvr migrate: {error.path}: {error}", file=sys.stderr)
        return 2
    except (
        HistoricalGrammarUnavailable,
        MigrateError,
        MigrationError,
        UnicodeDecodeError,
    ) as exc:
        print(f"qvr migrate: {exc}", file=sys.stderr)
        return 2
    for note in notes:
        print(note.format(), file=sys.stdout if note.refuses is None else sys.stderr)

    changed = 0
    copied = 0
    for item in inputs:
        src_path = item.source
        did_change = migrated[src_path] != sources[src_path]
        if did_change:
            changed += 1
            prefix = "would migrate" if args.dry_run else "migrated"
            print(f"{prefix} {src_path}")
        if args.dry_run:
            continue
        if out_root is None and not did_change:
            continue
        target = out_root / item.relative_output if out_root is not None else src_path
        try:
            _atomic_write(target, migrated[src_path], source_mode=modes[src_path])
        except OSError as exc:
            print(f"qvr migrate: {target}: {exc}", file=sys.stderr)
            return 2
        if out_root is not None:
            copied += 1
            if not did_change:
                print(f"copied {src_path}")

    unread = {note.refuses for note in notes if note.refuses is not None}
    if unread:
        print(
            f"qvr migrate: the current compiler refuses {len(unread)} of "
            f"{len(inputs)} file(s), at the places above",
            file=sys.stderr,
        )
        return 1
    if changed == 0 and copied == 0:
        print(
            f"qvr migrate: {len(inputs)} file(s) already at {to_ref}",
        )
    return 0


__all__: list[str] = []
