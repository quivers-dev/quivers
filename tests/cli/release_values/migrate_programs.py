"""Migrate the files of a directory in one process.

As a script it reads one JSON job from its first argument and writes one
`MigratedUnit` per line. The parsers and the modules a migration loads are
loaded once for all the units, which take well under a second each after the
first.
"""

from __future__ import annotations

import contextlib
import io
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

import didactic.api as dx

from quivers.cli import main as qvr
from tests.cli.release_values.read_programs import OutOfTime, time_limit
from tests.cli.release_values.records import FileRecord


class MigrationJob(dx.Model):
    """The files one process migrates.

    Parameters
    ----------
    before
        The directory the files are under.
    stage
        A copy of it, where each unit is migrated in place and then put back,
        so that every unit is read beside the others as they were written.
    after
        The directory the migrated files are written to.
    units
        The units, each the files that are migrated together, relative to the
        directory.
    revision
        The release they are written for.
    output
        The file the records are written to.
    seconds
        The time allowed for one unit.
    """

    before: str
    stage: str
    after: str
    units: tuple[tuple[str, ...], ...]
    revision: str
    output: str
    seconds: int


class MigratedUnit(dx.Model):
    """What the migration did with one unit.

    Parameters
    ----------
    files
        The unit.
    refused
        The files that are not migrated, each with the reason.
    """

    files: tuple[str, ...]
    refused: tuple[FileRecord, ...] = ()


def migrate_unit(
    root: Path, files: Sequence[str], revision: str, seconds: int
) -> tuple[FileRecord, ...]:
    """Migrate files of a directory in place.

    Parameters
    ----------
    root : Path
        The directory.
    files : Sequence[str]
        The files, relative to it.
    revision : str
        The release they are written for.
    seconds : int
        The time allowed.

    Returns
    -------
    tuple[FileRecord, ...]
        The files that are not migrated, each with the reason. A reason that
        opens with another file of the unit is that file's. The others are
        migrated. Where the command ends without naming a file, or its time
        ends, every file left is unfinished.
    """
    refused: list[FileRecord] = []
    remaining = list(files)
    while remaining:
        written = io.StringIO()
        paths = [str(root / file) for file in remaining]
        try:
            with (
                time_limit(seconds),
                contextlib.redirect_stderr(written),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                status = qvr(["migrate", "--from", revision, *paths])
        except OutOfTime as error:
            return (*refused, *unfinished(remaining, str(error)))
        if status == 0:
            break
        named: dict[str, str] = {}
        for file in remaining:
            prefix = f"qvr migrate: {root / file}: "
            for line in written.getvalue().splitlines():
                if line.startswith(prefix):
                    reason = line.removeprefix(prefix)
                    cause = next(
                        (o for o in remaining if reason.startswith(f"{root / o}: ")),
                        file,
                    )
                    named[cause] = reason.removeprefix(f"{root / cause}: ")
        if not named:
            last = written.getvalue().strip().splitlines()[-1:] or ["no message"]
            reason = f"the migration ended with status {status}: {last[0]}"
            return (*refused, *unfinished(remaining, reason))
        refused.extend(FileRecord(path=f, reason=why) for f, why in named.items())
        remaining = [file for file in remaining if file not in named]
    return tuple(refused)


def unfinished(files: Sequence[str], reason: str) -> tuple[FileRecord, ...]:
    """The records of files that nothing can be said of.

    Parameters
    ----------
    files : Sequence[str]
        The files.
    reason : str
        What ended the work on them.

    Returns
    -------
    tuple[FileRecord, ...]
        A record for each.
    """
    return tuple(FileRecord(path=f, reason=reason, unfinished=True) for f in files)


def main(arguments: Sequence[str]) -> int:
    """Read one job and migrate its units.

    Parameters
    ----------
    arguments : Sequence[str]
        The path of the job.

    Returns
    -------
    int
        Zero.
    """
    job = MigrationJob.model_validate_json(Path(arguments[0]).read_text())
    before, stage, after = Path(job.before), Path(job.stage), Path(job.after)
    with Path(job.output).open("a") as output:
        for files in job.units:
            refused = migrate_unit(stage, files, job.revision, job.seconds)
            left = {record.path for record in refused}
            for file in files:
                if file not in left:
                    shutil.copy(stage / file, after / file)
                shutil.copy(before / file, stage / file)
            unit = MigratedUnit(files=files, refused=refused)
            output.write(unit.model_dump_json() + "\n")
            output.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
