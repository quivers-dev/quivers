"""Hold a migration to the values programs returned at the previous release.

A migration that keeps every draw can still change what a program means: an
operator over a draw reads its element type, and the draw's site does not show
it. This tool runs each program of a directory at the previous release on
synthesized inputs, keeps the values it draws, migrates the directory, runs
the migrated programs at the working release on the same inputs and draws, and
compares the returned values and the log joint densities.

A program has a density on the reference machine and one in the runtime that
inference uses, a tensor program where the compiler makes one. The second is
compared between the releases as the first is, and at each release with the
first. The two are one density by definition, so a program whose runtimes
disagree at the working release fails, and no entry accepts it. Where they
disagree at the previous release the report says so. A program without the
second density is counted in the class of the reason.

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
comparison is counted in the class of its cause, and never as one that agrees.
Two classes pass: the previous release refuses the text, and a row of the
migration refuses it. Any other program with no comparison fails unless the
release's file in `CHANGES` lists it. With `--require-pins`, a part must
compare at least as many programs as the release's file records for it.
"""

from __future__ import annotations

import argparse
import ast
import json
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
import warnings
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import didactic.api as dx

from tests.cli.release_values import alias_scores
from tests.cli.release_values.compiled_densities import REFUSED
from tests.cli.release_values.gp_scores import verified_gp
from tests.cli.release_values.migrate_programs import (
    MigratedUnit,
    MigrationJob,
    unfinished,
)
from tests.cli.release_values.read_programs import Job
from tests.cli.release_values.records import (
    FileRecord,
    ProgramRecord,
    RunRecord,
    difference,
)

REPOSITORY = Path(__file__).parents[3]
"""The repository this package is in."""

CONTROLS = Path(__file__).parent / "controls"
"""One directory for each release: programs that change meaning when they are
read by the next release as they stand."""

CHANGES = Path(__file__).parent / "changes"
"""One file for each release: what a reviewer accepted of the comparison with
it, which `Accepted` describes."""

REFUSED_BEFORE = "the previous release refuses the text"
REFUSED_BY_ROW = "a migration row refuses the text"
REFUSED_UNNAMED = "the migration refuses the text, and no row says why"
NOT_RUN = "no synthesized input runs it"
NO_COUNTERPART = "it has no migrated counterpart"
"""The classes of a program with no comparison."""

COMPARED = ("agrees", "changed", "differs")
"""The outcomes of a program with a comparison."""

OUTSIDE = "previous release accepted an input outside the law's domain"
"""The class of a program that the previous release ran on an input which the
working release refuses or answers otherwise."""

DISAGREES = "the runtimes disagree at the working release"
DISAGREED = "the runtimes disagreed at the previous release"
"""The classes of a program with two different log joint densities."""

TOLERANCE = 1e-12
"""The relative distance allowed between two reals, at two releases or in the
two runtimes of one."""

CHANGELOG = REPOSITORY / "CHANGELOG.md"
"""The file whose sentences an entry of `CHANGES` can name."""

SOURCES = (".qvr", ".qvr.md")
"""The endings of the files read."""

CARRIED = (*SOURCES, ".toml", ".lock", ".json", ".csv", ".tsv")
"""The endings of the files copied, a package's manifest and data included."""

EXPORTED = ("pyproject.toml", "src", "grammars", "tests/cli")
"""What a commit is exported with: the library with the project file, which marks
a checkout whose native code is built when it is needed, the grammar and its
history, and this package."""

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
        ``agrees``, ``differs``, ``not compared``, ``changed`` where the
        difference is recorded as one made on purpose, ``unfinished`` where
        the time or a process ended before the comparison did, or ``no
        program`` for a file that both releases read and that has none.
    detail
        The difference, or why there is no comparison.
    cause
        The class of a program with no comparison, or empty.
    row
        The migration's row that refuses the file, or empty.
    outside
        What the working release says of an input outside the domain of a law
        that the previous release accepted, by the constraint.
    listed
        Whether a reviewer accepted that there is no comparison.
    disagrees
        How the runtime inference uses disagrees with the reference machine at
        the working release, or empty.
    disagreed
        How the two disagreed at the previous release, or empty.
    runtime
        The runtime inference uses for the program at the working release, or
        empty where it gives no density.
    uncompiled
        Why it gives none, or empty.
    """

    path: str
    program: str
    outcome: str
    detail: str = ""
    cause: str = ""
    row: str = ""
    outside: dict[str, str] = dx.field(default_factory=dict)
    listed: bool = False
    disagrees: str = ""
    disagreed: str = ""
    runtime: str = ""
    uncompiled: str = ""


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
            with warnings.catch_warnings(action="ignore", category=SyntaxWarning):
                tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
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
        if revision == "HEAD" and repository == REPOSITORY:
            from tests._checkout import link_head

            link_head(repository, paths, target)
            return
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


class Unfetched(Exception):
    """A package that could not be fetched, so that nothing was compared."""


def fetch_packages(root: Path, release: Release) -> None:
    """Fetch the published packages that a directory's manifests name.

    Each manifest is locked and fetched as `tools/fetch_gallery_packages.py`
    does it, at the versions the manifest gives. A dependency given by its
    path is in the directory already.

    Parameters
    ----------
    root : Path
        The directory.
    release : Release
        The release whose command fetches them.

    Raises
    ------
    Unfetched
        If one could not be fetched, with the command's last words.
    """
    for manifest in sorted(root.rglob("qvr.toml")):
        if BUILD in manifest.relative_to(root).parts:
            continue
        if not tomllib.loads(manifest.read_text()).get("dependencies"):
            continue
        for verb in ("lock", "fetch"):
            command = [release.python, "-W", "ignore", "-m", "quivers.cli", verb]
            if sys.platform == "emscripten":
                from contextlib import chdir, redirect_stderr, redirect_stdout
                from io import StringIO

                from quivers.cli import main as cli

                if release.python != sys.executable:
                    raise ValueError(
                        "a browser worker can run only its bundled interpreter"
                    )
                # Run both commands on this worker's filesystem so the lock
                # and the complete package cache survive for the comparison.
                stdout, stderr = StringIO(), StringIO()
                with (
                    chdir(manifest.parent),
                    redirect_stdout(stdout),
                    redirect_stderr(stderr),
                    warnings.catch_warnings(),
                ):
                    warnings.simplefilter("ignore")
                    status = cli([verb])
                done = subprocess.CompletedProcess(
                    command, status, stdout.getvalue(), stderr.getvalue()
                )
            else:
                done = subprocess.run(
                    command,
                    cwd=manifest.parent,
                    env=environment(release),
                    capture_output=True,
                    text=True,
                )
            if done.returncode:
                raise Unfetched(
                    "unfinished: nothing was compared, since the packages of "
                    f"{manifest.relative_to(root)} could not be fetched: "
                    f"{ending(done)}"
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
        # The job directory can also hold an entire exported checkout.
        # Copy only the release paths absent from the bundled interpreter
        # and the files the worker reads, including its append-only log.
        inputs = set(map(Path, release.path)) - {REPOSITORY, REPOSITORY / "src"}
        if name == "law_domains":
            # The worker writes the installed families' constraints to this
            # path. Only the migration and reader workers consume job files.
            outputs = [str(job.resolve())]
        elif name == "migrate_programs":
            migration = MigrationJob.model_validate_json(job.read_text())
            inputs.update(
                (
                    job,
                    Path(migration.before),
                    Path(migration.stage),
                    Path(migration.after),
                    Path(migration.output),
                )
            )
            outputs = [
                str(Path(migration.after) / file)
                for unit in migration.units
                for file in unit
            ]
            outputs.append(migration.output)
        else:
            reading = Job.model_validate_json(job.read_text())
            inputs.update((job, Path(reading.root), Path(reading.output)))
            outputs = [reading.output]
        return fresh_python(
            f"{__package__}.{name}",
            str(job.resolve()),
            ignore_warnings=True,
            module=True,
            cwd=job.parent,
            inputs=tuple(
                path for path in sorted(inputs) if inputs.isdisjoint(path.parents)
            ),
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
    laws: dict[str, dict[str, str]],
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
    laws : dict[str, dict[str, str]]
        The constraint on each parameter, by family and parameter.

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
                laws=laws,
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

    def of_file(outcome: str, record: FileRecord, what: str, cause: str) -> Finding:
        return Finding(
            path=before.path,
            program="",
            outcome="unfinished" if record.unfinished else outcome,
            detail=f"{what}: {record.reason}",
            cause="" if record.unfinished else cause,
            row=record.row,
        )

    if before.reason:
        what = "the previous release refuses the file"
        yield of_file("not compared", before, what, REFUSED_BEFORE)
        return
    if after is None:
        what = "the file has no migrated counterpart"
        if refused is None:
            missing = FileRecord(path=before.path, reason="it has none")
            yield of_file("not compared", missing, what, NO_COUNTERPART)
        else:
            cause = REFUSED_BY_ROW if refused.row else REFUSED_UNNAMED
            yield of_file("not compared", refused, what, cause)
        return
    if after.reason:
        what = "the working release refuses the migrated file"
        yield of_file("differs", after, what, "")
        return
    if not before.programs:
        yield Finding(path=before.path, program="", outcome="no program")
    repeated = {program.name: program for program in after.programs}
    for program in before.programs:
        other = repeated.get(program.name)
        outcome, detail = compare_program(program, other)
        if (
            before.path == alias_scores.FIXTURE
            and program.name == "model"
            and outcome == "differs"
            and other is not None
            and not other.reason
            and program.runs
            and len(program.runs) == len(other.runs)
            and all(
                alias_scores.verified_alias(old, new, TOLERANCE)
                for old, new in zip(program.runs, other.runs, strict=True)
            )
        ):
            detail = "corrected latent alias width and density: " + detail
        runs = other.runs if other is not None else ()
        yield Finding(
            path=before.path,
            program=program.name,
            outcome=outcome,
            detail=detail,
            cause=NOT_RUN if outcome == "not compared" else "",
            outside=accepted_outside(program, other) if other is not None else {},
            disagrees=runtimes_disagree(runs),
            disagreed=runtimes_disagree(program.runs),
            runtime=next((run.runtime for run in runs if run.runtime), ""),
            uncompiled=next((run.uncompiled for run in runs if run.uncompiled), ""),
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
    # A documented fix to a compiled density on one seed cannot account
    # for a change of the reference machine, or a lost density on another.
    correction = ""
    invalid = 0
    for one, other in zip(before.runs, after.runs, strict=True):
        if (
            one.constraint == "unit_interval"
            and one.outside == "Bernoulli probs"
            and "Bernoulli probs must be a number from zero to one" in other.failure
        ):
            invalid += 1
            continue
        found = run_difference(one, other)
        if not found:
            continue
        detail = f"{found} (inputs {one.style}; seed {one.seed})"
        if (
            other.runtime
            and found == compiled_difference(one, other)
            and runtimes_disagree([one])
            and not runtimes_disagree([other])
        ):
            correction = correction or detail
            continue
        return "differs", detail
    if correction:
        return "differs", f"corrected compiled log joint density: {correction}"
    if invalid:
        if invalid != sum(bool(run.outside) for run in before.runs):
            return "differs", "some invalid draws were accepted"
        if invalid == len(before.runs):
            return "differs", "there are no valid controls"
        return (
            "differs",
            f"rejected {invalid} Bernoulli draws outside the unit interval",
        )
    return "agrees", f"{len(before.runs)} runs"


def run_difference(before: RunRecord, after: RunRecord) -> str:
    """How one run differs at two releases.

    Parameters
    ----------
    before : RunRecord
        The run at the previous release.
    after : RunRecord
        The same run at the working release.

    Returns
    -------
    str
        The working release's refusal, or the first difference of the values
        or the log joint densities, on the reference machine and then in the
        runtime inference uses, or empty. A density in that runtime that only
        the previous release gives is a difference.
    """
    return (
        after.failure
        or difference(before.value, after.value, tolerance=TOLERANCE)
        or difference(before.log_joint, after.log_joint, tolerance=TOLERANCE).replace(
            "the value", "the log joint density"
        )
        or compiled_difference(before, after)
    )


def compiled_difference(before: RunRecord, after: RunRecord) -> str:
    """How the density of the runtime inference uses differs at two releases.

    Parameters
    ----------
    before : RunRecord
        The run at the previous release.
    after : RunRecord
        The same run at the working release.

    Returns
    -------
    str
        The difference, or empty. A run without the density at the previous
        release has none.
    """
    if not before.runtime:
        return ""
    if not after.runtime:
        return f"it has no {before.runtime} log joint density: {after.uncompiled}"
    found = difference(before.compiled, after.compiled, tolerance=TOLERANCE)
    return found.replace("the value", f"the {after.runtime} log joint density")


def runtimes_disagree(runs: Iterable[RunRecord]) -> str:
    """How the runtime inference uses disagrees with the reference machine.

    Parameters
    ----------
    runs : Iterable[RunRecord]
        The runs of one program at one release.

    Returns
    -------
    str
        The first disagreement of the two log joint densities, or empty. A
        run without either density has none.
    """
    for run in runs:
        if run.failure or not run.runtime:
            continue
        found = difference(run.compiled, run.log_joint, tolerance=TOLERANCE)
        if found and verified_gp(run):
            print(
                f"Independent GP check passed at 65 digits ({run.style}, seed {run.seed}): {found}"
            )
            continue
        if found:
            found = found.replace("the value", f"the {run.runtime} log joint density")
            return f"{found} on the machine (inputs {run.style}; seed {run.seed})"
    return ""


def accepted_outside(before: ProgramRecord, after: ProgramRecord) -> dict[str, str]:
    """The inputs outside a law's domain that only the previous release took.

    Parameters
    ----------
    before : ProgramRecord
        The program at the previous release.
    after : ProgramRecord
        The program at the working release.

    Returns
    -------
    dict[str, str]
        What the working release says of such an input, by the constraint. An
        input that both releases answer alike is left out.
    """
    return {
        one.constraint: f"{one.outside}: {found} (inputs {one.style})"
        for one, other in zip(before.aside, after.aside)
        if (found := run_difference(one, other))
    }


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
    stated = work / "laws.json"
    if not stated.exists():
        done = run_module("law_domains", stated, working, batches)
        if done.returncode:
            reason = f"the working release states no laws, {ending(done)}"
            return [
                Finding(path=path, program="", outcome="unfinished", detail=reason)
                for path in paths
            ]
    laws: dict[str, dict[str, str]] = json.loads(stated.read_text())
    before = read_programs(
        previous,
        before_root,
        files,
        repeat=False,
        log=work / "before.jsonl",
        batches=batches,
        laws=laws,
    )
    repeats = [
        FileRecord(
            path=record.path,
            programs=tuple(
                alias_scores.replay_inputs(record.path, item)
                for item in record.programs
                if item.runs
            ),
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
        laws=laws,
    )
    # These hashes include dependencies. They compare checked structure,
    # independently of which computations admit a run on generated data.
    with (work / "members.txt").open("w") as members:
        for path, record in sorted(before.items()):
            counterpart = after.get(path)
            if record.reason or counterpart is None or counterpart.reason:
                print(f"unavailable: {path}", file=members)
                continue
            old, new = record.generated, counterpart.generated
            for name in sorted(old.keys() | new.keys()):
                if name not in new:
                    result = "removed"
                elif name not in old:
                    result = "added"
                elif old[name] == new[name]:
                    result = "unchanged"
                else:
                    result = "changed"
                print(f"{result}: {path} {name}", file=members)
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
        One line for each program that does not agree, each input outside a
        law's domain, each program whose runtimes disagree, and each program
        its runtime refuses to score, then the number of each outcome and of
        each class.
    """
    lines = [
        f"{item.outcome}: {item.path} {item.program}: {item.detail}"
        for item in findings
        if item.outcome not in ("agrees", "no program")
    ]
    lines += [
        f"{OUTSIDE}: {item.path} {item.program}: {detail}"
        for item in findings
        for detail in item.outside.values()
    ]
    lines += [
        f"{said}: {item.path} {item.program}: {detail}"
        for said, name in ((DISAGREES, "disagrees"), (DISAGREED, "disagreed"))
        for item in findings
        if (detail := getattr(item, name))
    ]
    lines += [
        f"no density: {item.path} {item.program}: {item.uncompiled}"
        for item in findings
        if item.uncompiled.startswith(REFUSED)
    ]
    outcomes = Counter(finding.outcome for finding in findings)
    classes = Counter(
        f"{finding.cause}{', as listed' if finding.listed else ''}"
        for finding in findings
        if finding.cause
    )
    classes[OUTSIDE] += sum(bool(finding.outside) for finding in findings)
    classes[DISAGREES] += sum(bool(finding.disagrees) for finding in findings)
    classes[DISAGREED] += sum(bool(finding.disagreed) for finding in findings)
    for item in findings:
        if item.runtime:
            classes[f"scored by the {item.runtime} runtime"] += 1
        elif item.uncompiled:
            classes[f"no density, since {item.uncompiled.split(':')[0]}"] += 1
    counts = [", ".join(f"{k}: {v}" for k, v in sorted(outcomes.items()))]
    counts += [f"  {k}: {v}" for k, v in sorted(classes.items()) if v]
    return "\n".join([*lines, *counts])


class Change(dx.Model):
    """A value that was changed on purpose since a release.

    Parameters
    ----------
    file
        The program's file.
    program
        The program's name.
    difference
        A part of the difference the comparison reports, so that the entry
        covers no other one.
    reason
        Why the value the release gave was wrong.
    row
        The module of the migration from the release that tells a reader of
        the program about the change, or empty where ``changelog`` tells it.
    changelog
        The sentence of the CHANGELOG that states the change, for one that no
        source shows and the migration has no row for; empty where there is a
        row.
    """

    file: str
    program: str
    difference: str
    reason: str
    row: str = ""
    changelog: str = ""

    def told(self) -> str:
        """Where the change is told, for a report.

        Returns
        -------
        str
            The row, or the sentence of the CHANGELOG.
        """
        return f"row {self.row}" if self.row else f"CHANGELOG: {self.changelog}"


class Domain(dx.Model):
    """A constraint that the working release holds arguments to.

    Parameters
    ----------
    constraint
        The constraint, as a family names it.
    reason
        What the previous release did with an argument outside it.
    row
        The migration row that tells a reader about it.
    """

    constraint: str
    reason: str
    row: str


class Uncompared(dx.Model):
    """A program that the comparison does not reach.

    Parameters
    ----------
    file
        The program's file.
    program
        The program's name, or empty for a whole file.
    cause
        A part of the reason the comparison reports.
    reason
        Why no input can be synthesized for it, and what covers it.
    """

    file: str
    program: str
    cause: str
    reason: str


class Accepted(dx.Model):
    """What a reviewer accepted of the comparison with a release.

    Parameters
    ----------
    compared
        The least number of programs compared in each part, by the part, such
        as ``2/8``.
    change
        The values changed on purpose.
    domain
        The constraints that the previous release did not hold arguments to.
    uncompared
        The programs with no comparison.
    """

    compared: dict[str, int] = dx.field(default_factory=dict)
    change: tuple[Change, ...] = ()
    domain: tuple[Domain, ...] = ()
    uncompared: tuple[Uncompared, ...] = ()


def later_notes(revision: str, changelog: str) -> str:
    """The part of a CHANGELOG about what came after a release.

    Parameters
    ----------
    revision : str
        The release, such as ``v0.97.0``.
    changelog : str
        The CHANGELOG's text.

    Returns
    -------
    str
        What stands above the release's heading, with each run of white space
        as one space, so that the breaking of a line does not matter.

    Raises
    ------
    ValueError
        If the CHANGELOG has no heading for the release.
    """
    heading = re.compile(rf"^## \[?{re.escape(revision.removeprefix('v'))}\b", re.M)
    found = heading.search(changelog)
    if found is None:
        raise ValueError(f"the CHANGELOG has no heading for {revision}")
    return " ".join(changelog[: found.start()].split())


def accepted(
    revision: str, directory: Path = CHANGES, changelog: str | None = None
) -> Accepted:
    """What was accepted of the comparison with a release.

    Parameters
    ----------
    revision : str
        The release.
    directory : Path
        The directory with a file for each release.
    changelog : str or None
        The CHANGELOG's text; the repository's when ``None``.

    Returns
    -------
    Accepted
        The entries; none where the release has no file.

    Raises
    ------
    ValueError
        If an entry gives no reason, names a row that the migration lacks or a
        sentence that the CHANGELOG lacks above the release's heading, or is
        there twice.
    """
    file = directory / f"{revision}.toml"
    if not file.is_file():
        return Accepted()
    given = Accepted.model_validate(tomllib.loads(file.read_text()))
    hop = f"{revision.replace('.', '_')}_to_*"
    for entry in (*given.change, *given.domain):
        found = REPOSITORY.glob(f"src/quivers/cli/migrations/{hop}/{entry.row}.py")
        if entry.row and not any(found):
            raise ValueError(f"{file.name}: no migration row is named {entry.row!r}")
    for change in given.change:
        if bool(change.row.strip()) == bool(change.changelog.strip()):
            raise ValueError(
                f"{file.name}: a change names a row or a CHANGELOG sentence: {change}"
            )
        if change.changelog.strip():
            notes = CHANGELOG.read_text() if changelog is None else changelog
            if " ".join(change.changelog.split()) not in later_notes(revision, notes):
                raise ValueError(
                    f"{file.name}: the CHANGELOG has no such sentence after "
                    f"{revision}: {change}"
                )
    for entry in (*given.change, *given.domain, *given.uncompared):
        optional = {"program"}
        if isinstance(entry, Change):
            optional |= {"row", "changelog"}
        fields = entry.model_dump().items()
        if any(name not in optional and not str(text).strip() for name, text in fields):
            raise ValueError(f"{file.name}: an entry has an empty field: {entry}")
    named = [(item.file, item.program) for item in (*given.change, *given.uncompared)]
    twice = [name for name, times in Counter(named).items() if times > 1]
    if twice:
        raise ValueError(f"{file.name}: {twice[0]} is there twice")
    return given


def with_accepted(findings: Sequence[Finding], given: Accepted) -> list[Finding]:
    """Mark the findings that a reviewer accepted.

    Parameters
    ----------
    findings : Sequence[Finding]
        The findings.
    given : Accepted
        The entries. Those of files without a finding are left aside.

    Returns
    -------
    list[Finding]
        The findings, with ``changed`` for each recorded difference, the row
        for each input outside a law's domain, and the programs whose lack of
        a comparison is listed marked so. A program with an entry that does
        not hold of it differs, and so does one with an input outside a
        domain that has no entry.
    """
    changes = {(item.file, item.program): item for item in given.change}
    listed = {(item.file, item.program): item for item in given.uncompared}
    domains = {item.constraint: item for item in given.domain}
    marked: list[Finding] = []
    for item in findings:
        change = changes.pop((item.path, item.program), None)
        missing = listed.pop((item.path, item.program), None)
        unnamed = sorted(item.outside.keys() - domains.keys())
        item = item.with_(
            outside={
                name: f"{detail}; {domains[name].reason} (row {domains[name].row})"
                if name in domains
                else detail
                for name, detail in item.outside.items()
            }
        )
        if item.outcome == "unfinished":
            marked.append(item)
        elif unnamed:
            detail = f"no entry names a row for the constraint {unnamed[0]!r}"
            detail = f"{detail}: {item.outside[unnamed[0]]}; {item.detail}"
            marked.append(item.with_(outcome="differs", detail=detail))
        elif change is not None:
            if item.outcome == "differs" and change.difference in item.detail:
                detail = f"{item.detail}; {change.reason} ({change.told()})"
                marked.append(item.with_(outcome="changed", detail=detail))
            else:
                detail = (
                    f"the recorded change {change.difference!r} is not seen: "
                    f"{item.outcome}, {item.detail}"
                )
                marked.append(item.with_(outcome="differs", detail=detail))
        elif missing is not None:
            if item.outcome == "not compared" and missing.cause in item.detail:
                detail = f"{item.detail}; {missing.reason}"
                marked.append(item.with_(listed=True, detail=detail))
            else:
                detail = (
                    f"it is listed as not compared for {missing.cause!r}: "
                    f"{item.outcome}, {item.detail}"
                )
                marked.append(item.with_(outcome="differs", detail=detail))
        else:
            marked.append(item)
    paths = {item.path for item in findings}
    marked += [
        Finding(
            path=file,
            program=program,
            outcome="differs",
            detail="an entry is recorded for it, and the file has no such program",
        )
        for file, program in (*changes, *listed)
        if file in paths
    ]
    return marked


def too_few(findings: Iterable[Finding], given: Accepted, part: str) -> str:
    """Whether fewer programs of a part were compared than were before.

    Every part has a pinned number, so the number of programs compared in all
    of them together cannot fall unless a pin is edited.

    Parameters
    ----------
    findings : Iterable[Finding]
        The findings of the part.
    given : Accepted
        The entries, with the pinned numbers.
    part : str
        The part, such as ``2/8``.

    Returns
    -------
    str
        What is wrong, or empty.
    """
    compared = sum(item.outcome in COMPARED for item in findings)
    if part not in given.compared:
        return f"part {part} compares {compared} programs, and no number is pinned"
    if compared < given.compared[part]:
        pinned = given.compared[part]
        return f"part {part} compares {compared} programs, and {pinned} are pinned"
    return ""


def entries_to_write(findings: Sequence[Finding], given: Accepted, part: str) -> str:
    """The entries that a part lacks, as they are written in the release's file.

    Parameters
    ----------
    findings : Sequence[Finding]
        The findings of the part.
    given : Accepted
        The entries there are.
    part : str
        The part, such as ``2/8``.

    Returns
    -------
    str
        The part's number for the table of pins, where it has none, and an
        entry for each program whose lack of a comparison is not listed. The
        reason is left empty, which no release's file may hold, so that a
        reviewer writes it. Empty where nothing is lacking.
    """
    lines: list[str] = []
    if part not in given.compared:
        compared = sum(item.outcome in COMPARED for item in findings)
        lines += [f"compared.{json.dumps(part)} = {compared}", ""]
    for item in failed(findings):
        if item.outcome == "not compared":
            fields = {
                "file": item.path,
                "program": item.program,
                "cause": item.detail,
                "reason": "",
            }
            lines.append("[[uncompared]]")
            lines += [f"{name} = {json.dumps(text)}" for name, text in fields.items()]
            lines.append("")
    return "\n".join(lines)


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


def locked_packages(root: Path) -> dict[str, tuple[tuple[str, str], ...]]:
    """The published packages that the lockfiles of a directory resolve to.

    Parameters
    ----------
    root : Path
        The directory.

    Returns
    -------
    dict[str, tuple[tuple[str, str], ...]]
        The name and version of each, by the lockfile's path. A package given
        by its path is left out, since it is in the directory.
    """
    return {
        str(lock.relative_to(root)): tuple(
            sorted(
                (package["name"], package["version"])
                for package in tomllib.loads(lock.read_text()).get("package", ())
                if package.get("source") != "path"
            )
        )
        for lock in sorted(root.rglob("qvr.lock"))
        if BUILD not in lock.relative_to(root).parts
    }


def with_packages(
    before: Path, target: Path, release: Release, *, under: str = ""
) -> Path:
    """Copy a directory for a release that reads its packages its own way.

    A lockfile pins the modules of a package as one release reads them, so
    each release locks and fetches for itself.

    Parameters
    ----------
    before : Path
        The directory, whose packages are fetched for the other release.
    target : Path
        Where to copy it, which must not exist.
    release : Release
        The release.
    under : str
        The part of the directory whose manifests are read, or all of it.

    Returns
    -------
    Path
        The copy.

    Raises
    ------
    Unfetched
        If a package could not be fetched, or the release resolves a manifest
        to other versions than the directory's lockfile holds.
    """
    shutil.copytree(before, target, ignore=shutil.ignore_patterns(BUILD, "qvr.lock"))
    fetch_packages(target / under, release)
    held, resolved = (locked_packages(root / under) for root in (before, target))
    for lock in sorted(held.keys() & resolved.keys()):
        if held[lock] != resolved[lock]:
            apart = sorted({*held[lock]} ^ {*resolved[lock]})
            raise Unfetched(
                "unfinished: nothing was compared, since the releases resolve "
                f"{lock} to other packages: {apart}"
            )
    return target


def compare_migrated(
    before: Path,
    revision: str,
    *,
    written: Path | None = None,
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
    written : Path or None
        The same files with the packages as the working release reads them
        (`with_packages`), which are migrated; the directory itself when
        ``None``.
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
        written or before,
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
        Those of programs that differ or whose runtimes disagree at the
        working release, of what was not finished, and of the
        programs the previous release accepts without a listed reason
        for the lack of comparison. A migration row can refuse a source
        by mistake, so naming the row alone does not excuse the refusal.
    """
    return [
        item
        for item in findings
        if item.outcome in ("differs", "unfinished")
        or item.disagrees
        or (
            item.outcome == "not compared"
            and item.cause != REFUSED_BEFORE
            and not item.listed
        )
    ]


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
    parser.add_argument("--require-pins", action="store_true")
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
                try:
                    fetch_packages(before, previous)
                    with_packages(before, work / "written", working)
                except Unfetched as error:
                    print(error)
                    return 1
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
                written=work / "written" if given.fetch else None,
                previous=previous,
                working=working,
                work=work,
                batches=batches,
                part=given.shard,
            )
        reviewed = accepted(given.revision)
        findings = with_accepted(findings, reviewed)
        print(report(findings))
        print(reading_times(work))
        if given.require_pins:
            missing = entries_to_write(findings, reviewed, given.shard)
            if missing:
                print(missing)
            shortage = too_few(findings, reviewed, given.shard)
            if shortage:
                print(shortage)
                return 1
    return int(bool(failed(findings)))


if __name__ == "__main__":
    raise SystemExit(main())
