"""Hold a migration to the values programs returned at the previous release.

A migration that keeps every draw can still change what a program means: an
operator over a draw reads its element type, and the draw's site does not show
it. This tool runs each program of a directory at the previous release on
synthesized inputs, keeps the values it draws, migrates the directory, runs
the migrated programs at the working release on the same inputs and draws, and
compares the returned values and the log joint densities.

    PYTHONPATH=. python -m tests.cli.release_values.compare_releases \
        --previous OTHER_ENVIRONMENT/bin/python --from v0.97.0 DIRECTORY

`--ref` reads the directory from a revision of the enclosing repository, and
`--migrated` compares against a directory rewritten by other means. The exit
status is one when a program differs or a control goes unseen. A program with
no comparison is listed with the reason, and never counted as one that agrees.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from io import BytesIO
from pathlib import Path

import didactic.api as dx

from tests.cli.release_values.read_programs import Job
from tests.cli.release_values.records import FileRecord, ProgramRecord, difference

REPOSITORY = Path(__file__).parents[3]
"""The repository, which the readers import this package from."""

CONTROLS = Path(__file__).parent / "controls"
"""One directory for each release: programs that change meaning when they are
read by the next release as they stand."""

TOLERANCE = 1e-12
"""The relative distance allowed between two reals of the reference machine."""

SOURCES = (".qvr", ".qvr.md")
"""The endings of the files read."""

CARRIED = (*SOURCES, ".toml", ".lock", ".json")
"""The endings of the files copied, a package's manifest and data included."""


class Finding(dx.Model):
    """What the comparison says of one program.

    Parameters
    ----------
    path
        The program's file.
    program
        The program's name, or empty where the finding is of the file.
    outcome
        ``agrees``, ``differs``, or ``not compared``.
    detail
        The difference, or why there is no comparison.
    """

    path: str
    program: str
    outcome: str
    detail: str = ""


def source_files(root: Path) -> tuple[str, ...]:
    """The QVR files under a directory.

    Parameters
    ----------
    root : Path
        The directory.

    Returns
    -------
    tuple[str, ...]
        Their paths relative to it, sorted.
    """
    return tuple(
        sorted(
            str(path.relative_to(root))
            for path in root.rglob("*")
            if path.name.endswith(SOURCES) and path.is_file()
        )
    )


def copy_sources(source: Path, target: Path) -> None:
    """Copy a directory's QVR files with their manifests and data.

    Parameters
    ----------
    source : Path
        The directory.
    target : Path
        Where to copy it, which must not exist.
    """

    def skipped(directory: str, names: list[str]) -> set[str]:
        return {
            name
            for name in names
            if name.startswith(".")
            or not (name.endswith(CARRIED) or (Path(directory) / name).is_dir())
        }

    shutil.copytree(source, target, ignore=skipped)


def extract_revision(revision: str, target: Path) -> None:
    """Write the repository's QVR files at a revision into a directory.

    Parameters
    ----------
    revision : str
        The revision.
    target : Path
        The directory, which is made.

    Raises
    ------
    subprocess.CalledProcessError
        If the repository has no such revision.
    """
    archive = subprocess.run(
        ["git", "-C", str(REPOSITORY), "archive", revision, "--", ":(glob)**/*.qvr"],
        capture_output=True,
        check=True,
    ).stdout
    with tarfile.open(fileobj=BytesIO(archive)) as files:
        files.extractall(target, filter="data")


def migrate(root: Path, revision: str) -> dict[str, str]:
    """Migrate the QVR files of a directory in place.

    Parameters
    ----------
    root : Path
        The directory.
    revision : str
        The release its files are written for.

    Returns
    -------
    dict[str, str]
        Why each file the migration refuses is refused, by path. Such a file
        is removed from the directory, and the others are migrated.

    Raises
    ------
    RuntimeError
        If the migration fails without naming a file.
    """
    refused: dict[str, str] = {}
    while files := source_files(root):
        done = subprocess.run(
            [sys.executable, "-W", "ignore", "-m", "quivers.cli", "migrate"]
            + ["--from", revision, str(root)],
            capture_output=True,
            text=True,
        )
        if done.returncode == 0:
            break
        lines = done.stderr.splitlines()
        named = {
            file: line.removeprefix(prefix)
            for file in files
            for prefix in (f"qvr migrate: {root / file}: ",)
            for line in lines
            if line.startswith(prefix)
        }
        if not named:
            raise RuntimeError(f"the migration failed: {done.stderr[-2000:]}")
        refused.update(named)
        for file in named:
            (root / file).unlink()
    return refused


def read_programs(
    python: str,
    root: Path,
    files: Sequence[FileRecord],
    *,
    repeat: bool,
    work: Path,
    seconds: int,
) -> dict[str, FileRecord]:
    """Run the programs of files under one release.

    Parameters
    ----------
    python : str
        The interpreter of the release's environment.
    root : Path
        The directory the files are under.
    files : Sequence[FileRecord]
        The files, with the runs to repeat.
    repeat : bool
        Whether they carry runs to repeat.
    work : Path
        A directory for the job and its records.
    seconds : int
        The time allowed for loading a file and for one program's runs.

    Returns
    -------
    dict[str, FileRecord]
        The record of each file, by path. Where a file ends the reader's
        process, its record says so and the next files are read by another.
    """
    output, job = work / "records.jsonl", work / "job.json"
    environment = {**os.environ, "PYTHONPATH": str(REPOSITORY)}
    found: dict[str, FileRecord] = {}
    remaining = list(files)
    while remaining:
        output.write_text("")
        job.write_text(
            Job(
                root=str(root.resolve()),
                files=tuple(remaining),
                repeat=repeat,
                output=str(output),
                seconds=seconds,
            ).model_dump_json()
        )
        done = subprocess.run(
            [python, "-W", "ignore", "-m", f"{__package__}.read_programs", str(job)],
            cwd=work,
            env=environment,
            stderr=subprocess.PIPE,
            text=True,
        )
        for line in output.read_text().splitlines():
            record = FileRecord.model_validate_json(line)
            found[record.path] = record
        remaining = [file for file in remaining if file.path not in found]
        if remaining:
            path = remaining.pop(0).path
            last = done.stderr.strip().splitlines()[-1:] or ["no message"]
            found[path] = FileRecord(
                path=path, reason=f"it ended the reader ({done.returncode}): {last[0]}"
            )
    return found


def compare_file(
    before: FileRecord, after: FileRecord | None, reason: str
) -> Iterable[Finding]:
    """Compare what two releases did with the programs of one file.

    Parameters
    ----------
    before : FileRecord
        What the previous release did.
    after : FileRecord or None
        What the working release did with the migrated file, or ``None``
        where the migration refuses it.
    reason : str
        Why the migration refuses it, or empty.

    Yields
    ------
    Finding
        The finding of the file, or of each program.
    """
    path = before.path
    if before.reason:
        detail = f"the previous release refuses the file: {before.reason}"
        yield Finding(path=path, program="", outcome="not compared", detail=detail)
        return
    if after is None:
        detail = f"the migration refuses the file: {reason}"
        yield Finding(path=path, program="", outcome="not compared", detail=detail)
        return
    if after.reason:
        detail = f"the working release refuses the migrated file: {after.reason}"
        yield Finding(path=path, program="", outcome="differs", detail=detail)
        return
    repeated = {program.name: program for program in after.programs}
    for program in before.programs:
        outcome, detail = compare_program(program, repeated.get(program.name))
        yield Finding(path=path, program=program.name, outcome=outcome, detail=detail)


def compare_program(
    before: ProgramRecord, after: ProgramRecord | None
) -> tuple[str, str]:
    """Compare a program's runs at two releases.

    Parameters
    ----------
    before : ProgramRecord
        The runs at the previous release.
    after : ProgramRecord or None
        The same runs at the working release.

    Returns
    -------
    tuple[str, str]
        The outcome and its detail. A program that runs at the previous
        release and does not run at the working one differs.
    """
    if not before.runs:
        return "not compared", before.reason
    if after is None:
        return "differs", "the working release did not read it"
    if after.reason:
        return "differs", after.reason
    for one, other in zip(before.runs, after.runs, strict=True):
        found = (
            other.failure
            or difference(one.value, other.value, tolerance=TOLERANCE)
            or difference(one.log_joint, other.log_joint, tolerance=TOLERANCE).replace(
                "the value", "the log joint density"
            )
        )
        if found:
            return "differs", f"{found} (inputs {one.style}; seed {one.seed})"
    return "agrees", f"{len(before.runs)} runs"


def compare(
    before_root: Path,
    after_root: Path,
    *,
    previous: str,
    working: str = sys.executable,
    refused: Mapping[str, str] | None = None,
    seconds: int = 60,
) -> list[Finding]:
    """Compare the programs of two directories, each under its own release.

    Parameters
    ----------
    before_root : Path
        The directory written for the previous release.
    after_root : Path
        Its counterpart for the working release.
    previous : str
        The interpreter of the previous release's environment.
    working : str
        The interpreter of the working release's environment.
    refused : Mapping[str, str] or None
        Why the migration refuses each file it refuses, by path.
    seconds : int
        The time allowed for loading a file and for one program's runs.

    Returns
    -------
    list[Finding]
        The findings, by file and program.
    """
    files = [FileRecord(path=path) for path in source_files(before_root)]
    with tempfile.TemporaryDirectory(prefix="release-values-") as name:
        work = Path(name)
        before = read_programs(
            previous, before_root, files, repeat=False, work=work, seconds=seconds
        )
        repeats = [
            FileRecord(
                path=record.path,
                programs=tuple(item for item in record.programs if item.runs),
            )
            for record in before.values()
            if not record.reason and (after_root / record.path).is_file()
        ]
        after = read_programs(
            working, after_root, repeats, repeat=True, work=work, seconds=seconds
        )
    reasons = refused or {}
    return [
        finding
        for path, record in sorted(before.items())
        for finding in compare_file(
            record, after.get(path), reasons.get(path, "it has no counterpart")
        )
    ]


def report(findings: Sequence[Finding]) -> str:
    """Write findings as a report.

    Parameters
    ----------
    findings : Sequence[Finding]
        The findings.

    Returns
    -------
    str
        One line for each program that differs or is not compared, and the
        number of each outcome.
    """
    counts = Counter(finding.outcome for finding in findings)
    lines = [
        f"{item.outcome}: {item.path} {item.program}: {item.detail}"
        for item in findings
        if item.outcome != "agrees"
    ]
    return "\n".join(
        [*lines, ", ".join(f"{k}: {v}" for k, v in sorted(counts.items()))]
    )


def unseen_controls(revision: str, previous: str) -> list[Finding]:
    """The controls of a release that the comparison does not flag.

    Each control is read by both releases as it stands, without migration,
    so every program in it must differ.

    Parameters
    ----------
    revision : str
        The previous release.
    previous : str
        The interpreter of its environment.

    Returns
    -------
    list[Finding]
        The findings that do not differ.

    Raises
    ------
    FileNotFoundError
        If the release has no control, since a comparison that has not been
        seen to flag a changed value shows nothing by its silence.
    """
    controls = CONTROLS / revision
    if not controls.is_dir():
        raise FileNotFoundError(f"no control program for {revision} in {CONTROLS}")
    findings = compare(controls, controls, previous=previous)
    return [finding for finding in findings if finding.outcome != "differs"]


def main(arguments: Sequence[str] | None = None) -> int:
    """Compare directories at two releases and print the report.

    Parameters
    ----------
    arguments : Sequence[str] or None
        The command line.

    Returns
    -------
    int
        One if a program differs or a control goes unseen, and zero
        otherwise.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    parser.add_argument("--previous", required=True, metavar="PYTHON")
    parser.add_argument("--from", dest="revision", required=True, metavar="RELEASE")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("directory", nargs="?", type=Path)
    source.add_argument("--ref", metavar="REVISION")
    parser.add_argument("--migrated", type=Path, metavar="DIRECTORY")
    parser.add_argument("--seconds", type=int, default=60)
    given = parser.parse_args(arguments)
    unseen = unseen_controls(given.revision, given.previous)
    if unseen:
        print("the comparison does not flag its controls:\n" + report(unseen))
        return 1
    with tempfile.TemporaryDirectory(prefix="release-values-") as name:
        before, after = Path(name) / "before", Path(name) / "after"
        if given.ref is not None:
            extract_revision(given.ref, before)
        else:
            copy_sources(given.directory, before)
        if given.migrated is not None:
            after, refused = given.migrated.resolve(), {}
        else:
            shutil.copytree(before, after)
            refused = migrate(after, given.revision)
        findings = compare(
            before,
            after,
            previous=given.previous,
            refused=refused,
            seconds=given.seconds,
        )
    print(report(findings))
    return int(any(finding.outcome == "differs" for finding in findings))


if __name__ == "__main__":
    raise SystemExit(main())
