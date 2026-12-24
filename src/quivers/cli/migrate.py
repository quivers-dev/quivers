"""``qvr migrate`` command.

Lowers ``.qvr`` source forward along the QVR grammar release chain
declared in [`quivers.cli.migrations`][quivers.cli.migrations].

Surface::

    qvr migrate path/to/file.qvr [paths...]
    qvr migrate --from v0.10.0 --to HEAD --dry-run docs/examples/source/
    qvr migrate --output OUT_DIR --to HEAD path/to/file.qvr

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

``--dry-run`` reports which files would change without writing
output. ``--output DIR`` writes migrated copies under ``DIR``
instead of overwriting the originals.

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
from pathlib import Path
from typing import Iterable

import didactic.api as dx

from quivers.cli._markdown_migration import (
    is_literate,
    is_markdown,
    migrate_markdown,
)
from quivers.cli.migrations import (
    MigrationError,
    compose_unit_migration,
    lift_file_migrator,
    vcs_coverage_report,
)
from quivers.cli.migrations._unit import (
    FileMigrationError,
    MigrationNote,
    MigrationUnit,
    UnitMigrator,
)
from quivers.packages.manifest import ManifestError
from quivers.packages.workspace import package_module_of
from quivers.cli.migrations._grammar import HistoricalGrammarUnavailable
from quivers.cli._derivation_migration import migrate_derivation_main
from quivers.cli.packages import migrate_dependency_main


class MigrateError(Exception):
    """Raised by the migrate CLI on a recoverable user-facing error."""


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
) -> bytes:
    """Migrate the fenced QVR blocks of a Markdown file, each block a unit.

    The document's ``compile: file`` blocks are one unit together, each at
    its package path below a root named for the document.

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

    def migrate_block(block: bytes) -> bytes:
        try:
            result = migrate(MigrationUnit.of(((f"{path}#block", block),), roots=roots))
        except FileMigrationError as error:
            raise MigrationError(str(error)) from error
        notes.extend(result.notes)
        return result.files[0].source

    def migrate_package(files: tuple[tuple[str, str], ...]) -> tuple[str, ...]:
        root = f"{path}#files"
        try:
            result = migrate(
                MigrationUnit.of(
                    ((f"{root}/{name}", body.encode("utf-8")) for name, body in files),
                    roots=(root, *roots),
                )
            )
        except FileMigrationError as error:
            raise MigrationError(f"{error.path}: {error}") from error
        notes.extend(result.notes)
        return tuple(item.source.decode("utf-8") for item in result.files)

    result = migrate_markdown(
        source.decode("utf-8"),
        migrate_block,
        path=path,
        literate=is_literate(path),
        migrate_package=migrate_package,
    )
    for outcome in result.outcomes:
        if outcome.status == "review":
            print(f"review {path}:{outcome.line}: {outcome.detail}")
    return result.text.encode("utf-8")


def _migrate_all(
    inputs: list[_MigrationInput],
    sources: dict[Path, bytes],
    migrate: UnitMigrator,
    roots: tuple[str, ...] = (),
) -> tuple[dict[Path, bytes], list[MigrationNote]]:
    """Migrate every input before anything is written.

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

    Returns
    -------
    tuple[dict[Path, bytes], list[MigrationNote]]
        Each input's migrated bytes, and every note the hops attached.

    Raises
    ------
    FileMigrationError
        If any file or block does not migrate; it names the file.
    UnicodeDecodeError
        If a Markdown file is not UTF-8.
    """
    migrated: dict[Path, bytes] = {}
    notes: list[MigrationNote] = []
    units: dict[str, list[Path]] = {}
    for item in inputs:
        if is_markdown(item.source):
            try:
                migrated[item.source] = _migrate_markdown_file(
                    item.source, sources[item.source], migrate, notes, roots
                )
            except MigrationError as error:
                raise FileMigrationError.located(str(item.source), error) from error
        else:
            units.setdefault(item.unit, []).append(item.source)
    for members in units.values():
        result = migrate(
            MigrationUnit.of(
                ((str(path), sources[path]) for path in members), roots=roots
            )
        )
        for path, item in zip(members, result.files, strict=True):
            migrated[path] = item.source
        notes.extend(result.notes)
    return migrated, notes


def main(args: argparse.Namespace) -> int:
    """Entry point invoked by the top-level ``qvr`` dispatcher.

    Returns 0 when every file migrated cleanly; 2 on invalid input.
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
        else:
            assert from_ref is not None
            migrate_units = compose_unit_migration(from_ref, to_ref)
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
        migrated, notes = _migrate_all(inputs, sources, migrate_units, roots)
    except FileMigrationError as exc:
        print(f"qvr migrate: {exc.path}: {exc}", file=sys.stderr)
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
        print(note.format())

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

    if changed == 0 and copied == 0:
        print(
            f"qvr migrate: {len(inputs)} file(s) already at {to_ref}",
        )
    return 0


__all__ = []
