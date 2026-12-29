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
from collections.abc import Iterator, Sequence
from pathlib import Path
from unittest import mock

import didactic.api as dx

from quivers.cli import main as qvr
from quivers.cli.migrations import _features
from quivers.cli.migrations._common import MigrationError, SchemaView
from quivers.cli.migrations._features import Feature
from quivers.cli.migrations._unit import FileContext
from tests.cli.release_values.fixtures import fixture_root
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


class Refusals:
    """Keeps which row of a migration gives each refusal.

    A row's collectors refuse a file with a message alone, so the rows are
    read one at a time, as the migration itself reads them, and the row in
    hand is kept with the message.
    """

    def __init__(self) -> None:
        self._rows: dict[str, str] = {}

    def row(self, reason: str) -> str:
        """The row that gave a reason.

        Parameters
        ----------
        reason : str
            The reason a file is not migrated.

        Returns
        -------
        str
            The row, or empty where no row refused, as for a file that does
            not parse.
        """
        return next((row for text, row in self._rows.items() if text in reason), "")

    @contextlib.contextmanager
    def kept(self) -> Iterator[None]:
        """Keep the rows of the refusals raised by the enclosed work.

        Yields
        ------
        None
            Nothing.
        """
        syntax, units = _features.collect_edits, _features.collect_unit_edits

        def collect_edits(
            features: tuple[Feature, ...], view: SchemaView
        ) -> tuple[_features.TaggedEdit, ...]:
            found: list[_features.TaggedEdit] = []
            for feature in features:
                try:
                    found.extend(syntax((feature,), view))
                except MigrationError as error:
                    self._keep(feature, error)
                    raise
            return tuple(found)

        def collect_unit_edits(
            features: tuple[Feature, ...], view: SchemaView, context: FileContext
        ) -> tuple[tuple[_features.TaggedEdit, ...], tuple[MigrationError, ...]]:
            found: list[_features.TaggedEdit] = []
            refused: list[MigrationError] = []
            for feature in features:
                edits, errors = units((feature,), view, context)
                found.extend(edits)
                refused.extend(errors)
                for error in errors:
                    self._keep(feature, error)
            return tuple(found), tuple(refused)

        with (
            mock.patch.object(_features, "collect_edits", collect_edits),
            mock.patch.object(_features, "collect_unit_edits", collect_unit_edits),
        ):
            yield

    def _keep(self, feature: Feature, error: MigrationError) -> None:
        """Keep the row of one refusal, without the reason of a fault.

        Parameters
        ----------
        feature : Feature
            The row.
        error : MigrationError
            The refusal.
        """
        text = " ".join(str(error).splitlines()[:1])
        if error.__cause__ is None and text:
            self._rows[text] = feature.name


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
        The files that are not migrated, each with the reason and the row
        that gives it. A reason that
        opens with another file of the unit is that file's. The others are
        migrated. Where the command ends without naming a file, or its time
        ends, every file left is unfinished.
    """
    refused: list[FileRecord] = []
    remaining = list(files)
    rows = Refusals()
    roots = {base for file in files if (base := fixture_root(root / file)) is not None}
    search = [arg for base in sorted(roots) for arg in ("--root", str(base))]
    while remaining:
        written = io.StringIO()
        paths = [str(root / file) for file in remaining]
        try:
            with (
                time_limit(seconds),
                rows.kept(),
                contextlib.redirect_stderr(written),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                status = qvr(["migrate", "--from", revision, *search, *paths])
        except OutOfTime as error:
            return (*refused, *unfinished(remaining, str(error)))
        if status == 0:
            break
        read = refusals_of_the_target(root, remaining, written.getvalue())
        if status == 1 and read:
            # Every file was migrated, so none is migrated again.
            return (*refused, *read)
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
        refused.extend(
            FileRecord(path=f, reason=why, row=rows.row(why))
            for f, why in named.items()
        )
        remaining = [file for file in remaining if file not in named]
    return tuple(refused)


def refusals_of_the_target(
    root: Path, files: Sequence[str], written: str
) -> tuple[FileRecord, ...]:
    """The migrated files that the working release refuses.

    Parameters
    ----------
    root : Path
        The directory.
    files : Sequence[str]
        The files that were migrated, relative to it.
    written : str
        What the migration wrote to its error stream.

    Returns
    -------
    tuple[FileRecord, ...]
        A record for each file, with the place and the diagnostic of its first
        refusal. One at a place in another file names the file that imports
        that one, and is that file's.
    """
    found: dict[str, str] = {}
    for line in written.splitlines():
        place, error, message = line.partition(": error: ")
        if not error:
            continue
        importing = [f for f in files if f"`{root / f}` imports" in message]
        at = [f for f in files if place.startswith(f"{root / f}:")]
        for file in (importing or at)[:1]:
            found.setdefault(file, line.replace(f"{root}/", ""))
    return tuple(
        FileRecord(
            path=file, reason=f"the working release refuses it migrated: {reason}"
        )
        for file, reason in found.items()
    )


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
