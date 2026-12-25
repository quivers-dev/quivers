"""Hold a migration to the values programs returned at the previous release.

A migration that keeps every draw can still change what a program means: an
operator over a draw reads its element type, and the draw's site does not show
it. This tool runs each program of a directory at the previous release on
synthesized inputs, keeps the values it draws, migrates the directory, runs
the migrated programs at the working release on the same inputs and draws, and
compares the returned values and the log joint densities.

    PYTHONPATH=. python -m tests.cli.release_values.compare_releases \
        --previous OTHER_ENVIRONMENT/bin/python --from v0.97.0 DIRECTORY

The working release is a commit of the enclosing repository, `--commit`, which
is exported first: the working tree is never read, so an edit there changes
nothing. `--ref` reads a revision of the repository instead of a directory,
with the programs that its tests hold as text,
`--shard 2/8` takes the second of eight parts of it, and `--migrated` compares
against a directory rewritten by other means. One process migrates every file.
The programs are read in batches, each in a process of its own that `--through`
can start under another command. `--work` keeps what was found, so a run that
is stopped goes on from its last file when it is started again.

The exit status is one when a program differs, when its time or its process
ends before its runs do, or when a control goes unseen. A program with no
comparison is listed with the reason, and never counted as one that agrees.
"""

from __future__ import annotations

import argparse
import ast
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import textwrap
import tomllib
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import didactic.api as dx

from tests.cli.release_values.migrate_programs import (
    MigratedUnit,
    MigrationJob,
    unfinished,
)
from tests.cli.release_values.read_programs import Job
from tests.cli.release_values.records import FileRecord, ProgramRecord, difference

REPOSITORY = Path(__file__).parents[3]
"""The repository this package is in."""

CONTROLS = Path(__file__).parent / "controls"
"""One directory for each release: programs that change meaning when they are
read by the next release as they stand."""

TOLERANCE = 1e-12
"""The relative distance allowed between two reals of the reference machine."""

SOURCES = (".qvr", ".qvr.md")
"""The endings of the files read."""

CARRIED = (*SOURCES, ".toml", ".lock", ".json", ".csv", ".tsv")
"""The endings of the files copied, a package's manifest and data included."""

EXPORTED = ("src", "grammars", "tests/cli")
"""What a commit is exported with: the library, the grammar and its history,
and this package."""

BUILD = ".qvr"
"""The directory that holds a package's build, its fetched dependencies
included."""


class Release(dx.Model):
    """A release that programs are run under.

    Parameters
    ----------
    python
        The interpreter of its environment.
    path
        The directories put before the environment's own packages: this
        package's, and the library's where the environment does not hold it.
    """

    python: str
    path: tuple[str, ...]


def previous_release(python: str, root: Path = REPOSITORY) -> Release:
    """An earlier release, installed in an environment.

    Parameters
    ----------
    python : str
        The environment's interpreter.
    root : Path
        The checkout this package is read from.

    Returns
    -------
    Release
        The release.
    """
    return Release(python=python, path=(str(root),))


def working_release(root: Path = REPOSITORY) -> Release:
    """The release of a checkout, under this interpreter.

    Parameters
    ----------
    root : Path
        The checkout.

    Returns
    -------
    Release
        The release.
    """
    return Release(python=sys.executable, path=(str(root / "src"), str(root)))


def installed_version(python: str) -> str:
    """The release an environment holds.

    Parameters
    ----------
    python : str
        The environment's interpreter.

    Returns
    -------
    str
        The release, as its tag is written.

    Raises
    ------
    subprocess.CalledProcessError
        If the environment does not hold the library.
    """
    if sys.platform == "emscripten" and python == sys.executable:
        from importlib.metadata import version

        return f"v{version('quivers')}"
    asked = "from importlib.metadata import version; print(version('quivers'))"
    done = subprocess.run(
        [python, "-c", asked], capture_output=True, text=True, check=True
    )
    return f"v{done.stdout.strip()}"


class Finding(dx.Model):
    """What the comparison says of one program.

    Parameters
    ----------
    path
        The program's file.
    program
        The program's name, or empty where the finding is of the file.
    outcome
        ``agrees``, ``differs``, ``not compared``, or ``unfinished`` where
        the time or a process ended before the comparison did.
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
    if sys.platform == "emscripten":
        from qvr_browser_git import run

        listing = run(["ls-tree", "-r", "--name-only", "-z", revision], repository)
        listed = listing.decode().split("\0")
    else:
        listed = subprocess.run(
            [
                "git",
                "-C",
                str(repository),
                "ls-tree",
                "-r",
                "-z",
                "--name-only",
                revision,
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split("\0")
    tops = {Path(path).parts[0] for path in listed if path.endswith(SOURCES)}
    files = [
        path
        for path in listed
        if path.endswith(CARRIED) and Path(path).parts[0] in tops
    ]
    extract_paths(revision, files, target, repository)


_PROGRAM = re.compile(r"^\s*(?:export\s+)?program\s+\w", re.MULTILINE)


def extract_test_programs(revision: str, target: Path, repository: Path) -> None:
    """Write the programs a repository's tests hold as text, each as a file.

    Parameters
    ----------
    revision : str
        The revision the tests are read at.
    target : Path
        The directory they are written to, each under the path of its test
        file with the line it is at.
    repository : Path
        The root of the repository's working tree.

    Raises
    ------
    subprocess.CalledProcessError
        If the revision has no tests.
    """
    with tempfile.TemporaryDirectory(prefix="release-values-") as name:
        extract_paths(revision, ["tests"], Path(name), repository)
        for path in sorted(Path(name).rglob("*.py")):
            texts: dict[str, int] = {}
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    text = textwrap.dedent(node.value)
                    if _PROGRAM.search(text):
                        texts.setdefault(text, node.lineno)
            for place, (text, line) in enumerate(texts.items()):
                stem = path.relative_to(name).with_suffix("")
                file = target / f"{stem}_line_{line}_{place}.qvr"
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text(text.lstrip("\n"))


def extract_paths(
    revision: str, paths: Sequence[str], target: Path, repository: Path
) -> None:
    """Write files of a repository at a revision into a directory.

    Parameters
    ----------
    revision : str
        The revision.
    paths : Sequence[str]
        The files and directories, relative to the repository's root.
    target : Path
        The directory, which is made.
    repository : Path
        The root of the repository's working tree.

    Raises
    ------
    subprocess.CalledProcessError
        If the revision lacks one of them.
    """
    if sys.platform == "emscripten":
        from io import BytesIO

        from qvr_browser_git import run

        data = run(["archive", "--format=tar", revision], repository)
        with tarfile.open(fileobj=BytesIO(data)) as archive:
            members = [
                item
                for item in archive
                if any(
                    item.name == path or item.name.startswith(path + "/")
                    for path in paths
                )
            ]
            archive.extractall(target, members=members, filter="data")
        return
    command = ["git", "-C", str(repository), "--literal-pathspecs", "archive"]
    command += [revision, "--", *paths]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as archive:
        assert archive.stdout is not None
        with tarfile.open(fileobj=archive.stdout, mode="r|") as files:
            files.extractall(target, filter="data")
    if archive.returncode:
        raise subprocess.CalledProcessError(archive.returncode, command)


def fetch_packages(root: Path, release: Release) -> None:
    """Fetch the packages that the packages of a directory depend on.

    Parameters
    ----------
    root : Path
        The directory.
    release : Release
        The release whose command fetches them.

    Raises
    ------
    subprocess.CalledProcessError
        If one is not found.
    """
    for manifest in sorted(root.rglob("qvr.toml")):
        if BUILD in manifest.relative_to(root).parts:
            continue
        if tomllib.loads(manifest.read_text()).get("dependencies"):
            for verb in ("lock", "fetch"):
                subprocess.run(
                    [release.python, "-W", "ignore", "-m", "quivers.cli", verb],
                    cwd=manifest.parent,
                    env=environment(release),
                    check=True,
                    stdout=subprocess.DEVNULL,
                )


def environment(release: Release) -> dict[str, str]:
    """The environment variables a release's processes run with.

    Parameters
    ----------
    release : Release
        The release.

    Returns
    -------
    dict[str, str]
        This process's variables, with the release's directories to import
        from in the place of its own.
    """
    return {**os.environ, "PYTHONPATH": os.pathsep.join(release.path)}


class Batches(dx.Model):
    """How the work is divided among processes.

    Parameters
    ----------
    size
        The number of files one process reads.
    through
        A command each process is started under, such as one that waits for
        memory; empty for none.
    seconds
        The time allowed for loading a file, for one program's runs, and for
        migrating files that import each other.
    """

    size: int = 20
    through: tuple[str, ...] = ()
    seconds: int = 900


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


def shard(units: Sequence[tuple[str, ...]], part: str) -> list[tuple[str, ...]]:
    """One of several parts of the files.

    Parameters
    ----------
    units : Sequence[tuple[str, ...]]
        The files, those that import each other together.
    part : str
        The part and the number of parts, such as ``2/8``.

    Returns
    -------
    list[tuple[str, ...]]
        The units of the part. Each unit is in one part.

    Raises
    ------
    ValueError
        If there is no such part.
    """
    index, _, count = part.partition("/")
    if not (index.isdecimal() and count.isdecimal() and 0 < int(index) <= int(count)):
        raise ValueError(f"{part!r} is no part, such as 2/8")
    return list(units[int(index) - 1 :: int(count)])


def migrate(
    before: Path,
    after: Path,
    revision: str,
    *,
    working: Release,
    work: Path,
    batches: Batches,
    units: Sequence[tuple[str, ...]],
) -> dict[str, FileRecord]:
    """Migrate the QVR files of a directory into another, in one process.

    Parameters
    ----------
    before : Path
        The directory.
    after : Path
        The directory the migrated files are written to.
    revision : str
        The release the files are written for.
    working : Release
        The release that migrates them.
    work : Path
        A directory that keeps what was done. A unit found there is not
        migrated again.
    batches : Batches
        The command the process is started under, and the time allowed.
    units : Sequence[tuple[str, ...]]
        The files to migrate, those that import each other together.

    Returns
    -------
    dict[str, FileRecord]
        Why each file that is not migrated is not, by path. Such a file is
        not in the second directory. Where a unit ends the process, its files
        are unfinished and another process goes on with the next unit.
    """
    log, stage, job = (work / name for name in ("migrated.jsonl", "stage", "job.json"))
    log.touch()
    if not after.exists():
        shutil.copytree(before, after)
        for file in source_files(after):
            (after / file).unlink()

    def recorded() -> list[MigratedUnit]:
        lines = log.read_text().splitlines()
        return [MigratedUnit.model_validate_json(line) for line in lines]

    done = recorded()
    while remaining := [
        unit for unit in units if unit not in {entry.files for entry in done}
    ]:
        if stage.exists():
            shutil.rmtree(stage)
        shutil.copytree(before, stage)
        job.write_text(
            MigrationJob(
                before=str(before.resolve()),
                stage=str(stage.resolve()),
                after=str(after.resolve()),
                units=tuple(remaining),
                revision=revision,
                output=str(log.resolve()),
                seconds=batches.seconds,
            ).model_dump_json()
        )
        ended = run_module("migrate_programs", job, working, batches)
        done = recorded()
        found = {entry.files for entry in done}
        missed = [unit for unit in remaining if unit not in found]
        if missed:
            entry = MigratedUnit(
                files=missed[0], refused=unfinished(missed[0], ending(ended))
            )
            with log.open("a") as output:
                output.write(entry.model_dump_json() + "\n")
            done.append(entry)
    if stage.exists():
        shutil.rmtree(stage)
    job.unlink(missing_ok=True)
    return {record.path: record for entry in done for record in entry.refused}


def run_module(
    name: str, job: Path, release: Release, batches: Batches
) -> subprocess.CompletedProcess[str]:
    """Run a module of this package on a job, under a release.

    Parameters
    ----------
    name : str
        The module.
    job : Path
        The job's file.
    release : Release
        The release.
    batches : Batches
        The command the process is started under.

    Returns
    -------
    subprocess.CompletedProcess[str]
        The process, which has ended.
    """
    if sys.platform == "emscripten":
        from tests._fresh_python import fresh_python

        if release.python != sys.executable or batches.through:
            raise ValueError("a browser worker can run only its bundled interpreter")
        inputs = [job.parent]
        for directory in release.path:
            location = Path(directory)
            if location not in (
                REPOSITORY,
                REPOSITORY / "src",
            ) and not location.is_relative_to(job.parent):
                inputs.append(location)
        if name == "migrate_programs":
            migration = MigrationJob.model_validate_json(job.read_text())
            inputs.extend((Path(migration.before), Path(migration.after)))
            outputs = [
                str(Path(migration.after) / file)
                for unit in migration.units
                for file in unit
            ]
            outputs.append(migration.output)
        else:
            reading = Job.model_validate_json(job.read_text())
            inputs.append(Path(reading.root))
            outputs = [reading.output]
        return fresh_python(
            f"{__package__}.{name}",
            str(job.resolve()),
            ignore_warnings=True,
            module=True,
            cwd=job.parent,
            inputs=tuple(dict.fromkeys(inputs)),
            outputs=tuple(outputs),
            env=environment(release),
        )
    module = [release.python, "-W", "ignore", "-m", f"{__package__}.{name}"]
    return subprocess.run(
        [*batches.through, *module, str(job.resolve())],
        cwd=job.parent,
        env=environment(release),
        stderr=subprocess.PIPE,
        text=True,
    )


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
    release: Release,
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
    release : Release
        The release.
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
        done = run_module("read_programs", job, release, batches)
        found = recorded()
        missed = [file.path for file in batch if file.path not in found]
        if missed:
            record = FileRecord(path=missed[0], reason=ending(done), unfinished=True)
            with log.open("a") as output:
                output.write(record.model_dump_json() + "\n")
            found[record.path] = record
    job.unlink(missing_ok=True)
    return found


def compare_file(
    before: FileRecord, after: FileRecord | None, refused: FileRecord | None
) -> Iterable[Finding]:
    """Compare what two releases did with the programs of one file.

    Parameters
    ----------
    before : FileRecord
        What the previous release did.
    after : FileRecord or None
        What the working release did with the migrated file, or ``None``
        where there is none.
    refused : FileRecord or None
        Why the file is not migrated, where it is not.

    Yields
    ------
    Finding
        The finding of the file, or of each program.
    """

    def of_file(outcome: str, record: FileRecord, what: str) -> Finding:
        return Finding(
            path=before.path,
            program="",
            outcome="unfinished" if record.unfinished else outcome,
            detail=f"{what}: {record.reason}",
        )

    if before.reason:
        yield of_file("not compared", before, "the previous release refuses the file")
        return
    if after is None:
        missing = refused or FileRecord(path=before.path, reason="it has none")
        yield of_file("not compared", missing, "the file has no migrated counterpart")
        return
    if after.reason:
        yield of_file("differs", after, "the working release refuses the migrated file")
        return
    repeated = {program.name: program for program in after.programs}
    for program in before.programs:
        outcome, detail = compare_program(program, repeated.get(program.name))
        yield Finding(
            path=before.path, program=program.name, outcome=outcome, detail=detail
        )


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
    if before.unfinished:
        return "unfinished", f"at the previous release, {before.reason}"
    if not before.runs:
        return "not compared", before.reason
    if after is None:
        return "differs", "the working release did not read it"
    if after.unfinished:
        return "unfinished", f"at the working release, {after.reason}"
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
    previous: Release,
    working: Release,
    work: Path,
    refused: Mapping[str, FileRecord] | None = None,
    batches: Batches | None = None,
    paths: Sequence[str] | None = None,
) -> list[Finding]:
    """Compare the programs of two directories, each under its own release.

    Parameters
    ----------
    before_root : Path
        The directory written for the previous release.
    after_root : Path
        Its counterpart for the working release.
    previous : Release
        The previous release.
    working : Release
        The working release.
    work : Path
        A directory that keeps the record of each file.
    refused : Mapping[str, FileRecord] or None
        Why each file that is not migrated is not, by path.
    batches : Batches or None
        How the files are divided; the defaults of `Batches` when ``None``.
    paths : Sequence[str] or None
        The files to compare; every file of the directory when ``None``.

    Returns
    -------
    list[Finding]
        The findings, by file and program.
    """
    batches = batches or Batches()
    if paths is None:
        paths = source_files(before_root)
    files = [FileRecord(path=path) for path in paths]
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
        for finding in compare_file(record, after.get(path), reasons.get(path))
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


def reading_times(work: Path) -> str:
    """How long the files of a comparison took.

    Parameters
    ----------
    work : Path
        The directory the comparison kept its records in.

    Returns
    -------
    str
        One line for each release: its files, their seconds together, and the
        slowest files.
    """
    lines: list[str] = []
    for side in ("before", "after"):
        records = [
            FileRecord.model_validate_json(line)
            for line in (work / f"{side}.jsonl").read_text().splitlines()
        ]
        slowest = sorted(records, key=lambda record: -record.seconds)[:5]
        lines.append(
            f"{side}: {len(records)} files in "
            f"{sum(record.seconds for record in records):.0f} s; the slowest: "
            + ", ".join(f"{record.path} {record.seconds:.0f} s" for record in slowest)
        )
    return "\n".join(lines)


def compare_migrated(
    before: Path,
    revision: str,
    *,
    previous: Release,
    working: Release,
    work: Path,
    batches: Batches | None = None,
    part: str = "1/1",
) -> list[Finding]:
    """Migrate part of a directory and compare its programs' values.

    Parameters
    ----------
    before : Path
        The directory, written for the previous release.
    revision : str
        The previous release.
    previous : Release
        Where it runs.
    working : Release
        The working release.
    work : Path
        A directory that keeps the migrated files and every record.
    batches : Batches or None
        How the files are divided; the defaults of `Batches` when ``None``.
    part : str
        The part, such as ``2/8``.

    Returns
    -------
    list[Finding]
        The findings, by file and program.
    """
    batches = batches or Batches()
    units = shard(import_units(before), part)
    refused = migrate(
        before,
        work / "after",
        revision,
        working=working,
        work=work,
        batches=batches,
        units=units,
    )
    return compare(
        before,
        work / "after",
        previous=previous,
        working=working,
        work=work,
        refused=refused,
        batches=batches,
        paths=[file for unit in units for file in unit],
    )


def unseen_controls(
    revision: str, previous: Release, working: Release
) -> list[Finding]:
    """The controls of a release that the comparison does not flag.

    Each control is read by both releases as it stands, without migration,
    so every program in it must differ.

    Parameters
    ----------
    revision : str
        The previous release.
    previous : Release
        Where it runs.
    working : Release
        The working release.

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
        findings = compare(
            controls, controls, previous=previous, working=working, work=Path(work)
        )
    return [finding for finding in findings if finding.outcome != "differs"]


def failed(findings: Iterable[Finding]) -> list[Finding]:
    """The findings a comparison does not pass with.

    Parameters
    ----------
    findings : Iterable[Finding]
        The findings.

    Returns
    -------
    list[Finding]
        Those of programs that differ, and of what was not finished.
    """
    return [item for item in findings if item.outcome in ("differs", "unfinished")]


def main(arguments: Sequence[str] | None = None) -> int:
    """Compare directories at two releases and print the report.

    Parameters
    ----------
    arguments : Sequence[str] or None
        The command line.

    Returns
    -------
    int
        One if a program differs or is unfinished or a control goes unseen,
        and zero otherwise.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    parser.add_argument("--previous", required=True, metavar="PYTHON")
    parser.add_argument("--from", dest="revision", required=True, metavar="RELEASE")
    parser.add_argument("--commit", default="HEAD", metavar="COMMIT")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("directory", nargs="?", type=Path)
    source.add_argument("--ref", metavar="REVISION")
    parser.add_argument("--migrated", type=Path, metavar="DIRECTORY")
    parser.add_argument("--shard", default="1/1", metavar="PART/PARTS")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--work", type=Path, metavar="DIRECTORY")
    parser.add_argument("--batch", type=int, default=20, metavar="FILES")
    parser.add_argument("--through", default="", metavar="COMMAND")
    parser.add_argument("--seconds", type=int, default=900)
    given = parser.parse_args(arguments)
    installed = installed_version(given.previous)
    if installed != given.revision:
        parser.error(f"{given.previous} holds {installed}, and not {given.revision}")
    asked = ["git", "-C", str(REPOSITORY), "rev-parse", f"{given.commit}^{{commit}}"]
    commit = subprocess.run(
        asked, capture_output=True, text=True, check=True
    ).stdout.strip()
    batches = Batches(
        size=given.batch,
        through=tuple(shlex.split(given.through)),
        seconds=given.seconds,
    )
    with tempfile.TemporaryDirectory(prefix="release-values-") as name:
        work = (given.work or Path(name)).resolve()
        work.mkdir(parents=True, exist_ok=True)
        kept, run = work / "run.txt", f"{given.revision} {commit} {given.shard}\n"
        if kept.exists() and kept.read_text() != run:
            parser.error(f"{work} keeps another comparison: {kept.read_text().strip()}")
        exported, before = Path(name) / "exported", work / "before"
        extract_paths(commit, EXPORTED, exported, REPOSITORY)
        previous = previous_release(given.previous, exported)
        working = working_release(exported)
        print(f"the working release is commit {commit}", flush=True)
        unseen = unseen_controls(given.revision, previous, working)
        if unseen:
            print("the comparison does not flag its controls:\n" + report(unseen))
            return 1
        if not kept.exists():
            if given.ref is not None:
                extract_revision(given.ref, before, REPOSITORY)
                extract_test_programs(given.ref, before / "embedded", REPOSITORY)
            else:
                copy_sources(given.directory, before)
            if given.fetch:
                fetch_packages(before, previous)
            kept.write_text(run)
        if given.migrated is not None:
            units = shard(import_units(before), given.shard)
            findings = compare(
                before,
                given.migrated.resolve(),
                previous=previous,
                working=working,
                work=work,
                batches=batches,
                paths=[file for unit in units for file in unit],
            )
        else:
            findings = compare_migrated(
                before,
                given.revision,
                previous=previous,
                working=working,
                work=work,
                batches=batches,
                part=given.shard,
            )
        print(report(findings))
        print(reading_times(work))
    return int(bool(failed(findings)))


if __name__ == "__main__":
    raise SystemExit(main())
