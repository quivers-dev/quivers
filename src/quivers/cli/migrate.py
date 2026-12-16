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

Markdown files, including literate ``.qvr.md`` modules, are migrated
block by block: every fenced ``qvr`` block is rewritten in place, honoring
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
from typing import Callable, Iterable

import didactic.api as dx

from quivers.cli._markdown_migration import (
    is_literate,
    is_markdown,
    migrate_markdown,
)
from quivers.cli.migrations import (
    MigrationError,
    compose_migration,
    vcs_coverage_report,
)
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
    """

    source: Path
    relative_output: Path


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
                            )
                        )
        elif p.suffix == ".qvr" or is_markdown(p):
            if not p.is_file():
                raise MigrateError(f"input file does not exist: {raw!r}")
            out.append(_MigrationInput(source=p, relative_output=Path(p.name)))
        else:
            raise MigrateError(
                f"unsupported input {raw!r}: not a directory, ``.qvr`` file, "
                "or Markdown file",
            )
    return out


def _migrate_file(
    path: Path, source: bytes, migrate_fn: Callable[[bytes], bytes]
) -> bytes:
    """Migrate one ``.qvr`` file, or every fenced QVR block of a Markdown file.

    Parameters
    ----------
    path : Path
        The input path; Markdown is recognized by its suffix.
    source : bytes
        The file's bytes.
    migrate_fn : Callable[[bytes], bytes]
        The composed migration of complete ``.qvr`` sources.

    Returns
    -------
    bytes
        The migrated file.

    Raises
    ------
    MigrationError
        If the file, or a Markdown block that is not a ``compile: false``
        fragment, does not migrate.
    UnicodeDecodeError
        If a Markdown file is not UTF-8.
    """
    if not is_markdown(path):
        return migrate_fn(source)
    result = migrate_markdown(
        source.decode("utf-8"),
        migrate_fn,
        path=path,
        literate=is_literate(path),
    )
    for outcome in result.outcomes:
        if outcome.status == "review":
            print(f"review {path}:{outcome.line}: {outcome.detail}")
    return result.text.encode("utf-8")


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

            migrate_fn = migrate_grammar_imports
            to_ref = "grammar package imports"
        else:
            assert from_ref is not None
            migrate_fn = compose_migration(from_ref, to_ref)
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

    changed = 0
    copied = 0
    for item in inputs:
        src_path = item.source
        try:
            source = src_path.read_bytes()
            source_mode = stat.S_IMODE(src_path.stat().st_mode)
        except OSError as exc:
            print(f"qvr migrate: {src_path}: {exc}", file=sys.stderr)
            return 2
        try:
            migrated = _migrate_file(src_path, source, migrate_fn)
        except (
            HistoricalGrammarUnavailable,
            MigrateError,
            MigrationError,
            UnicodeDecodeError,
        ) as exc:
            print(f"qvr migrate: {src_path}: {exc}", file=sys.stderr)
            return 2
        did_change = migrated != source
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
            _atomic_write(target, migrated, source_mode=source_mode)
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
