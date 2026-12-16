"""``qvr migrate --derivation``: migrate a package across established derivations.

Surface::

    qvr migrate --derivation URI [--derivation URI]... [--to PACKAGE]... [RECORDS...] [--dry-run]

The derivations are read from their publishers and must be established for
the package's trust set (its ``[indexes]`` and the default registry); several
compose in the order given. ``--to`` names a target package the package
chooses when a symbol it uses was duplicated into several targets. The
command edits ``qvr.toml``, rewrites the package's modules and the run
records given as paths, and lists every place no lens reaches with the
derivation's reason (see `quivers.packages.derivation_migration`).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from quivers.cli.packages import _FAILURES, _workspace
from quivers.packages.derivation_lens import DerivationMigrationError
from quivers.packages.derivation_migration import (
    DerivationMigrator,
    derivation_records,
)


def migrate_derivation_main(args: argparse.Namespace) -> int:
    """Run ``qvr migrate --derivation``.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed ``migrate`` arguments: ``derivation`` (the URIs, in
        order), ``to_ref`` (the chosen target packages), ``dry_run``, and
        ``paths`` (run records), and ``package`` (the package directory,
        or the one containing the working directory when ``None``).

    Returns
    -------
    int
        0 when every module and record migrated, 1 when some place has no
        lens (each is listed), 2 when the migration cannot start or be
        decided.
    """
    uris = tuple(args.derivation)
    try:
        workspace = _workspace(args)
        records = derivation_records(workspace)
        steps = [records.established_step(uri) for uri in uris]
        migrator = DerivationMigrator(workspace, steps, prefer=tuple(args.to_ref or ()))
        migration = migrator.migrate([Path(path) for path in args.paths])
    except (DerivationMigrationError, *_FAILURES) as error:
        print(f"qvr migrate: {error}", file=sys.stderr)
        return 2
    edit = migration.edit
    changed = [item.path for item in migration.migration.files if item.changed]
    if args.dry_run:
        if not edit.is_empty():
            print(f"would edit {migration.manifest.path}: {edit.render()}")
        for path in changed:
            print(f"would migrate {path}")
    else:
        for path in migration.write():
            if path == migration.manifest.path:
                print(f"edited {path}: {edit.render()}")
            else:
                print(f"migrated {path}")
    for report in migration.unmigratable:
        print(report.render())
    if migration.unmigratable:
        count = len(migration.unmigratable)
        print(
            f"qvr migrate: {count} place{'s' if count != 1 else ''} "
            f"{'have' if count != 1 else 'has'} no lens across "
            + ", ".join(uris)
            + "; their files are unchanged",
            file=sys.stderr,
        )
        return 1
    if not args.dry_run and (changed or not edit.is_empty()):
        print("run `qvr lock` to pin the target releases")
    return 0


__all__ = ["migrate_derivation_main"]
