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
`--migrated` compares against a directory rewritten by other means. The work is
done in batches, each in processes of its own that `--through` can start under
another command, and `--work` keeps what each batch found, so a run that is
stopped goes on from its last batch when it is started again. The exit
status is one when a program differs or a control goes unseen. A program with
no comparison is listed with the reason, and never counted as one that agrees.
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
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

CARRIED = (*SOURCES, ".toml", ".lock", ".json", ".csv", ".tsv")
"""The endings of the files copied, a package's manifest and data included."""


BUILD = ".qvr"
"""The directory that holds a package's build, its fetched dependencies
included."""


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
    """The QVR files under a directory, those of a package's build left out.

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
            if path.name.endswith(SOURCES)
            and path.is_file()
            and BUILD not in path.relative_to(root).parts
        )
    )


def copy_sources(source: Path, target: Path) -> None:
    """Copy a directory's QVR files with their manifests, data and builds.

    A build's cache is left out, since each release writes its own.

    Parameters
    ----------
    source : Path
        The directory.
    target : Path
        Where to copy it, which must not exist.
    """

    def skipped(directory: str, names: list[str]) -> set[str]:
        if Path(directory).name == BUILD:
            return {"cache"}
        if BUILD in Path(directory).relative_to(source).parts:
            return set()
        return {
            name
            for name in names
            if name != BUILD
            and (
                name.startswith(".")
                or not (name.endswith(CARRIED) or (Path(directory) / name).is_dir())
            )
        }

    shutil.copytree(source, target, ignore=skipped)


def extract_revision(revision: str, target: Path, repository: Path) -> None:
    """Write a repository's QVR files at a revision into a directory.

    The manifests and data of each top directory that holds a QVR file are
    written with them.

    Parameters
    ----------
    revision : str
        The revision.
    target : Path
        The directory, which is made.
    repository : Path
        The root of the repository's working tree.

    Raises
    ------
    subprocess.CalledProcessError
        If the repository has no such revision.
    """
    git = ("git", "-C", str(repository))
    listed = subprocess.run(
        [*git, "ls-tree", "-r", "-z", "--name-only", revision],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split("\0")
    tops = {Path(path).parts[0] for path in listed if path.endswith(SOURCES)}
    archive = subprocess.run(
        [*git, "--literal-pathspecs", "archive", revision, "--"]
        + [
            path
            for path in listed
            if path.endswith(CARRIED) and Path(path).parts[0] in tops
        ],
        capture_output=True,
        check=True,
    ).stdout
    with tarfile.open(fileobj=BytesIO(archive)) as files:
        files.extractall(target, filter="data")


class Migrated(dx.Model):
    """What the migration did with one batch of files.

    Parameters
    ----------
    files
        The batch.
    refused
        Why each file the migration refuses is refused, by path.
    """

    files: tuple[str, ...]
    refused: dict[str, str] = dx.field(default_factory=dict)


class Batches(dx.Model):
    """How the work is divided among processes.

    Parameters
    ----------
    size
        The number of files one process reads or migrates. Files that import
        each other stay together, however many they are.
    through
        A command each process is started under, such as one that waits for
        memory; empty for none.
    seconds
        The time allowed for loading a file and for one program's runs.
    """

    size: int = 20
    through: tuple[str, ...] = ()
    seconds: int = 60


_IMPORT = re.compile(r"^\s*(?:export\s+)?(?:import|from|open)\s+([\w.]+)", re.MULTILINE)


def import_units(root: Path) -> list[tuple[str, ...]]:
    """The files of a directory that have to be migrated together.

    Parameters
    ----------
    root : Path
        The directory.

    Returns
    -------
    list[tuple[str, ...]]
        The modules of each package, and the files outside a package that
        import each other, directly or through others.
    """
    files = source_files(root)
    known = set(files)
    owner = {file: file for file in files}

    def head(file: str) -> str:
        while owner[file] != file:
            file = owner[file]
        return file

    for file in files:
        path = root / file
        package = next(
            (
                above
                for above in path.parents
                if above.is_relative_to(root) and (above / "qvr.toml").is_file()
            ),
            None,
        )
        if package is not None:
            first = next(
                other for other in files if (root / other).is_relative_to(package)
            )
            owner[head(file)] = head(first)
            continue
        for name in _IMPORT.findall(path.read_text()):
            parts = name.split(".")
            for length in range(1, len(parts) + 1):
                target = path.parent.joinpath(*parts[:length]).relative_to(root)
                for ending in SOURCES:
                    if f"{target}{ending}" in known:
                        owner[head(f"{target}{ending}")] = head(file)
    units: dict[str, list[str]] = {}
    for file in files:
        units.setdefault(head(file), []).append(file)
    return [tuple(unit) for unit in units.values()]


def packed[T](units: Iterable[Sequence[T]], size: int) -> Iterator[tuple[T, ...]]:
    """Pack units into batches.

    Parameters
    ----------
    units : Iterable[Sequence[T]]
        The units, each kept whole.
    size : int
        The length a batch does not pass unless one unit alone does.

    Yields
    ------
    tuple[T, ...]
        The items of each batch.
    """
    batch: list[T] = []
    for unit in units:
        if batch and len(batch) + len(unit) > size:
            yield tuple(batch)
            batch = []
        batch.extend(unit)
    if batch:
        yield tuple(batch)


def migrate(
    before: Path, after: Path, revision: str, *, work: Path, batches: Batches
) -> dict[str, str]:
    """Migrate the QVR files of a directory into another.

    Parameters
    ----------
    before : Path
        The directory.
    after : Path
        The directory the migrated files are written to.
    revision : str
        The release the files are written for.
    work : Path
        A directory that keeps what each batch did. A batch found there is
        not migrated again.
    batches : Batches
        How the files are divided.

    Returns
    -------
    dict[str, str]
        Why each file the migration refuses is refused, by path. Such a file
        is not in the second directory.
    """
    log, stage = work / "migrated.jsonl", work / "stage"
    done = (
        [Migrated.model_validate_json(line) for line in log.read_text().splitlines()]
        if log.is_file()
        else []
    )
    if stage.exists():
        shutil.rmtree(stage)
    shutil.copytree(before, stage)
    if not after.exists():
        shutil.copytree(before, after)
        for file in source_files(after):
            (after / file).unlink()
    finished = {file for batch in done for file in batch.files}
    units = [unit for unit in import_units(before) if not finished.issuperset(unit)]
    for files in packed(units, batches.size):
        result = Migrated(
            files=files, refused=migrate_batch(stage, files, revision, batches)
        )
        for file in files:
            if file not in result.refused:
                shutil.copy(stage / file, after / file)
            shutil.copy(before / file, stage / file)
        with log.open("a") as output:
            output.write(result.model_dump_json() + "\n")
        done.append(result)
    shutil.rmtree(stage)
    return {file: why for batch in done for file, why in batch.refused.items()}


def migrate_batch(
    root: Path, files: Sequence[str], revision: str, batches: Batches
) -> dict[str, str]:
    """Migrate files of a directory in place.

    Parameters
    ----------
    root : Path
        The directory.
    files : Sequence[str]
        The files, relative to it.
    revision : str
        The release they are written for.
    batches : Batches
        How the process is started.

    Returns
    -------
    dict[str, str]
        Why each file the migration refuses is refused, by path. The others
        are migrated. A reason that opens with another file of the batch is
        that file's. Where the process ends without naming a file, the batch
        is halved, so one file alone is refused with that ending.
    """
    refused: dict[str, str] = {}
    remaining = list(files)
    while remaining:
        done = subprocess.run(
            [*batches.through, sys.executable, "-W", "ignore", "-m", "quivers.cli"]
            + [
                "migrate",
                "--from",
                revision,
                *(str(root / file) for file in remaining),
            ],
            capture_output=True,
            text=True,
        )
        if done.returncode == 0:
            return refused
        named: dict[str, str] = {}
        for file in remaining:
            prefix = f"qvr migrate: {root / file}: "
            for line in done.stderr.splitlines():
                if line.startswith(prefix):
                    reason = line.removeprefix(prefix)
                    cause = next(
                        (o for o in remaining if reason.startswith(f"{root / o}: ")),
                        file,
                    )
                    named[cause] = reason.removeprefix(f"{root / cause}: ")
        if not named and len(remaining) > 1:
            middle = len(remaining) // 2
            for half in (remaining[:middle], remaining[middle:]):
                refused.update(migrate_batch(root, half, revision, batches))
            return refused
        refused.update(named or {remaining[0]: ending(done)})
        remaining = [file for file in remaining if file not in refused]
    return refused


def ending(done: subprocess.CompletedProcess[str]) -> str:
    """How a process that failed ended, on one line.

    Parameters
    ----------
    done : subprocess.CompletedProcess[str]
        The process.

    Returns
    -------
    str
        Its status and the last line it wrote.
    """
    last = done.stderr.strip().splitlines()[-1:] or ["no message"]
    return f"its process ended with status {done.returncode}: {last[0]}"


def read_programs(
    python: str,
    root: Path,
    files: Sequence[FileRecord],
    *,
    repeat: bool,
    log: Path,
    batches: Batches,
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
    log : Path
        The file the records are kept in. A file with a record there is not
        read again.
    batches : Batches
        How the files are divided.

    Returns
    -------
    dict[str, FileRecord]
        The record of each file, by path. Where a file ends the reader's
        process, its record says so and the next files are read by another.
    """
    environment = {**os.environ, "PYTHONPATH": str(REPOSITORY)}
    job = log.with_suffix(".job.json")
    log.touch()

    def recorded() -> dict[str, FileRecord]:
        lines = log.read_text().splitlines()
        records = map(FileRecord.model_validate_json, lines)
        return {record.path: record for record in records}

    found = recorded()
    while remaining := [file for file in files if file.path not in found]:
        batch = tuple(remaining[: batches.size])
        job.write_text(
            Job(
                root=str(root.resolve()),
                files=batch,
                repeat=repeat,
                output=str(log.resolve()),
                seconds=batches.seconds,
            ).model_dump_json()
        )
        reader = [python, "-W", "ignore", "-m", f"{__package__}.read_programs"]
        done = subprocess.run(
            [*batches.through, *reader, str(job.resolve())],
            cwd=log.parent,
            env=environment,
            stderr=subprocess.PIPE,
            text=True,
        )
        found = recorded()
        missed = [file.path for file in batch if file.path not in found]
        if missed:
            record = FileRecord(path=missed[0], reason=ending(done))
            with log.open("a") as output:
                output.write(record.model_dump_json() + "\n")
            found[record.path] = record
    job.unlink(missing_ok=True)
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
    work: Path,
    working: str = sys.executable,
    refused: Mapping[str, str] | None = None,
    batches: Batches | None = None,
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
    work : Path
        A directory that keeps the record of each file.
    working : str
        The interpreter of the working release's environment.
    refused : Mapping[str, str] or None
        Why the migration refuses each file it refuses, by path.
    batches : Batches or None
        How the files are divided; the defaults of `Batches` when ``None``.

    Returns
    -------
    list[Finding]
        The findings, by file and program.
    """
    batches = batches or Batches()
    files = [FileRecord(path=path) for path in source_files(before_root)]
    before = read_programs(
        previous,
        before_root,
        files,
        repeat=False,
        log=work / "before.jsonl",
        batches=batches,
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
        working,
        after_root,
        repeats,
        repeat=True,
        log=work / "after.jsonl",
        batches=batches,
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
    with tempfile.TemporaryDirectory(prefix="release-values-") as work:
        findings = compare(controls, controls, previous=previous, work=Path(work))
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
    parser.add_argument("--work", type=Path, metavar="DIRECTORY")
    parser.add_argument("--batch", type=int, default=20, metavar="FILES")
    parser.add_argument("--through", default="", metavar="COMMAND")
    parser.add_argument("--seconds", type=int, default=60)
    given = parser.parse_args(arguments)
    unseen = unseen_controls(given.revision, given.previous)
    if unseen:
        print("the comparison does not flag its controls:\n" + report(unseen))
        return 1
    batches = Batches(
        size=given.batch,
        through=tuple(shlex.split(given.through)),
        seconds=given.seconds,
    )
    with tempfile.TemporaryDirectory(prefix="release-values-") as name:
        work = (given.work or Path(name)).resolve()
        work.mkdir(parents=True, exist_ok=True)
        before, after = work / "before", work / "after"
        if not before.exists():
            if given.ref is not None:
                extract_revision(given.ref, before, REPOSITORY)
            else:
                copy_sources(given.directory, before)
        refused: dict[str, str] = {}
        if given.migrated is not None:
            after = given.migrated.resolve()
        else:
            refused = migrate(before, after, given.revision, work=work, batches=batches)
        findings = compare(
            before,
            after,
            previous=given.previous,
            work=work,
            refused=refused,
            batches=batches,
        )
    print(report(findings))
    return int(any(finding.outcome == "differs" for finding in findings))


if __name__ == "__main__":
    raise SystemExit(main())
