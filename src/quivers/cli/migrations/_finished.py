"""Check what a migration writes with the compiler that will read it.

A hop's rows rewrite the forms they know. Whether the file they leave is one
the target accepts is the compiler's verdict, and only the check gives it, so
every migrated file is checked once its rows have settled. A row states the
diagnostic codes of the decisions it migrates (`Feature.handles`). A file
refused with one of these codes holds such a construct in a form no row
rewrote, so its migration is refused at that place. A file refused with
another code may never have checked: it is written, with a note at the place
of the refusal, and the run reports that the target does not read it.

A file that parses only at the target is left as written, since no row can read
it. It is checked too: that it parses does not show that it was migrated. Its
note says that it was not rewritten, whatever the code of its refusal.

A file is also refused when a file it imports is. The note then stands at the
place in the imported file and says whether the run migrated that file.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from quivers.cli.migrations._features import Feature
from quivers.cli.migrations._readings import reads_as_compiler
from quivers.cli.migrations._unit import (
    CheckedFile,
    FileMigrationError,
    MigrationNote,
    MigrationUnit,
    UnitMigration,
    UnitMigrator,
)
from quivers.dsl.source_files import observe_source
from quivers.packages.surface import at_running_surface

__all__: list[str] = []


def handled_codes(features: Iterable[Feature]) -> frozenset[str]:
    """The diagnostic codes some row of a migration handles.

    Parameters
    ----------
    features : Iterable[Feature]
        The rows of every hop of the migration.

    Returns
    -------
    frozenset[str]
        The codes.
    """
    return frozenset(code for feature in features for code in feature.handles)


def _resolved(path: str) -> Path:
    """A path as the compiler's reads are recorded.

    Parameters
    ----------
    path : str
        The path.

    Returns
    -------
    Path
        The path, resolved whether or not it is a file.
    """
    return Path(path).resolve(strict=False)


def _of_import(unit: MigrationUnit, path: str, checked: CheckedFile) -> str:
    """What to say of a file refused for a refusal in a file it imports.

    Parameters
    ----------
    unit : MigrationUnit
        The unit holding the file.
    path : str
        The file.
    checked : CheckedFile
        Its check, whose refusal is in another file.

    Returns
    -------
    str
        The message, naming both files. For an imported file the run did
        not migrate it says how to migrate it.
    """
    imported = str(checked.failure_file)
    refusal = f"`{path}` imports this file, and the target refuses it"
    place = _resolved(imported)
    if (
        any(_resolved(item.path) == place for item in (*unit.files, *unit.context))
        or observe_source(place) is not None
        or at_running_surface(place)
    ):
        return f"{refusal}: {checked.failure}"
    return (
        f"{refusal} as it stands, since it was not part of this run: "
        f"{checked.failure}; migrate `{imported}` and `{path}` together, in one run"
    )


_LEFT = (
    "; the file parses only at the target, so it was not rewritten: change it by hand"
)
"""What the note of a refused file says when no row was run on the file."""


def _finding(
    unit: MigrationUnit, path: str, handled: frozenset[str], left: bool
) -> MigrationNote | None:
    """The note on a finished file the target refuses.

    Parameters
    ----------
    unit : MigrationUnit
        The unit, its files migrated.
    path : str
        One of them.
    handled : frozenset[str]
        The codes the rows handle.
    left : bool
        Whether no row was run on the file.

    Returns
    -------
    MigrationNote or None
        None when the file checks.

    Raises
    ------
    FileMigrationError
        If a rewritten file is refused, at a place in it, with a code a row
        handles, or the compiler fails on the file.
    """
    checked = unit.checked(path)
    if checked.failure is None:
        return None
    subject = "file" if left else "migrated file"
    remedy = _LEFT if left else ""
    if checked.failure_file is None or checked.failure_line < 1:
        return MigrationNote(
            path=path,
            line=1,
            column=1,
            message=(
                f"the target refuses the {subject} and gives no place: "
                f"{checked.failure}{remedy}"
            ),
            refuses=path,
        )
    line, column = checked.failure_line, checked.failure_column + 1
    if _resolved(checked.failure_file) != _resolved(path):
        return MigrationNote(
            path=checked.failure_file,
            line=line,
            column=column,
            message=_of_import(unit, path, checked),
            refuses=path,
        )
    if checked.failure_code in handled and not left:
        raise FileMigrationError(
            path,
            f"line {line}, column {column}: the target refuses a construct this "
            f"migration rewrites, in a form it has no rewrite for: {checked.failure}",
        )
    return MigrationNote(
        path=path,
        line=line,
        column=column,
        message=f"the target refuses the {subject}: {checked.failure}{remedy}",
        refuses=path,
    )


def checking_results(migrate: UnitMigrator, handled: frozenset[str]) -> UnitMigrator:
    """A migration to the current language whose results are checked.

    Parameters
    ----------
    migrate : UnitMigrator
        The migration.
    handled : frozenset[str]
        The codes its rows handle (`handled_codes`).

    Returns
    -------
    UnitMigrator
        The same migration, with a note on each file the target refuses. It
        raises `FileMigrationError` for every file refused with a handled
        code. A check the last hop made of a file's final text is not made
        again, and a fragment (`MigrationUnit.fragment`) is not checked.
    """

    def checked(unit: MigrationUnit) -> UnitMigration:
        """Migrate a unit and check its files.

        Parameters
        ----------
        unit : MigrationUnit
            The files.

        Returns
        -------
        UnitMigration
            The migration's result and the notes of the check.

        Raises
        ------
        FileMigrationError
            If a file is refused with a handled code, or the compiler fails
            on it.
        """
        result = migrate(unit)
        if unit.fragment:
            return result
        finished = result.finished
        if (
            finished is None
            or finished.files != result.files
            or not reads_as_compiler(finished.revision)
        ):
            finished = MigrationUnit.of(
                ((item.path, item.source) for item in result.files),
                roots=unit.roots,
                context=((item.path, item.source) for item in unit.context),
                build=unit.build,
            )
        notes: list[MigrationNote] = []
        refused: list[FileMigrationError] = []
        for item in result.files:
            try:
                note = _finding(finished, item.path, handled, item.path in result.left)
            except FileMigrationError as error:
                refused.append(error)
                continue
            if note is not None:
                notes.append(note)
        if refused:
            raise FileMigrationError.joined(refused)
        return UnitMigration(
            files=result.files,
            notes=(*result.notes, *notes),
            finished=finished,
            left=result.left,
        )

    return checked
