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
disagree at the working release fails, and no entry accepts it. They agree
within `TOLERANCE`, or, where the reference machine's own arithmetic does not
determine the density to that many digits, within the distance that other
roundings move it (`rounding_spread`), which is measured without the second
runtime. Both densities are computed on inputs and draws that the files record,
and the roundings are seeded, so a machine gives one distance and one spread.
A program that agrees in the second way alone is listed in the
release's file with both, and with the processor they were measured on, and
fails when either is no longer the one
measured. The previous release runs with the packages of the working release's
environment, at the same versions, so that Quivers alone differs. Where they disagree at the previous release the report says so.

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
is stopped goes on from its last file when it is started again. `--record`
only runs the previous release and keeps its records in a directory, and
`--recorded` compares with records kept there. They have a key of everything
they depend on, so records made for other inputs, other constraints or another
version of this package are made again, and never compared with.

Use `--outcome FILE` only for trusted QVR files, up to four relative paths
present in both trees of this shard. Each release has 75 seconds to run their
tests, properties, examples and closed pure scalar definitions. The two sets
of outcomes must agree. They count separately from the program comparisons.

The inputs have limits, so agreement is that of the inputs tried. A program whose
inputs are sentences alone is given at most `program_inputs.LONGEST_SENTENCE`
words, since a search over a sentence can take ten times as long for each
further one. Where no sentence of that length ran inside the domains of the
program's laws, a longer one might have, and the report names the program and
counts it.

The exit status is one when a program differs, when its time or its process
ends before its runs do, or when a control goes unseen. Everything the
comparison does not reach fails unless the release's file in `CHANGES` lists
it under its cause: a text that a release or the migration refuses, a program
that no synthesized input runs, a program with no density of a tensor program,
and a computation the compiler makes whose checked form changed. A listed
program that the comparison does reach fails as well, so the lists hold of the
commit they are read at. Two classes need no entry, since something else covers
them: a piece of a text that a test puts together, and a program the compiler
makes that a program of the source calls, where that one has both densities.
With `--require-pins`, exactly the number of programs that the release's file
records for each file must be compared, and every file of the part must have a
finding. The numbers are those of files, so they hold however many parts there
are.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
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
from itertools import chain
from pathlib import Path
from typing import Literal

import didactic.api as dx
import torch

from tests.cli.release_values import outcomes
from tests.cli.release_values.compiled_densities import (
    COMPILED,
    GENERATED,
    OUTSIDE_LAW,
)
from tests.cli.release_values.fixtures import assemble_fragments, migration_units
from tests.cli.release_values.seconds import SECONDS, divide, measured
from tests.cli.release_values.migrate_programs import (
    MigratedUnit,
    MigrationJob,
    unfinished,
)
from tests.cli.release_values.read_programs import Job
from tests.cli.release_values.records import (
    TOLERANCE,
    FileRecord,
    ProgramRecord,
    RunRecord,
    decode,
    difference,
)
from tests.cli.release_values.rounding import machine_name, within_rounding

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
PIECE_REFUSED = "the previous release refuses a piece of a text"
"""The classes of a program with no comparison."""

PIECE = "_piece_"
"""What the name of a file has where a test holds its text as a piece of a
longer one, which need not be a program."""

MEMBER = "member"
"""The outcome of a computation the compiler makes whose checked form is
another at the working release."""

COMPARED = ("agrees", "changed", "differs")
"""The outcomes of a program with a comparison."""

OUTSIDE = "previous release accepted an input outside the law's domain"
"""The class of a program that the previous release ran on an input which the
working release refuses or answers otherwise."""

DISAGREES = "the runtimes disagree at the working release"
DISAGREED = "the runtimes disagreed at the previous release"
"""The classes of a program with two different log joint densities."""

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
        Whether a reviewer accepted that there is no comparison, or that a
        generated member changed.
    disagrees
        How the runtime inference uses disagrees with the reference machine at
        the working release, or empty.
    disagreed
        How the two disagreed at the previous release, or empty.
    runtime
        The runtime inference uses for the program at the working release, or
        empty where it gives no density.
    uncompiled
        Why a run of the program has no density of a tensor program, or
        empty where each has one, or where a program that calls it has.
    density_listed
        Whether a reviewer accepted that there is none.
    apart
        The greatest distance of the two densities in the runs whose densities
        agree by the measure of rounding alone; zero where there is no such
        run.
    spread
        The greatest distance that rounding moves the reference machine's
        density in those runs.
    rounding_listed
        Whether the program is listed with these two distances.
    within
        The programs of the source that call it, for one the compiler makes.
    limited
        The inputs that were not tried of a program that none of the others
        ran inside the domains of its laws, or empty.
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
    density_listed: bool = False
    apart: float = 0.0
    spread: float = 0.0
    rounding_listed: bool = False
    within: tuple[str, ...] = ()
    limited: str = ""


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
    listed = subprocess.run(
        ["git", "-C", str(repository), "ls-tree", "-r", "-z", "--name-only", revision],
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
    assemble_fragments(target)


_PROGRAM = re.compile(r"^\s*(?:export\s+)?program\s+\w", re.MULTILINE)


class _Texts(ast.NodeVisitor):
    """The texts a test file holds, whole or in pieces.

    A literal is a piece where the file makes a longer text of it: a part of
    an f-string, an operand of an operator that does not fold, or an argument
    or the receiver of a string's method.

    Parameters
    ----------
    names : Mapping[str, str]
        The texts that the file binds to a name once, at its top level.
    """

    def __init__(self, names: Mapping[str, str]) -> None:
        self._names = names
        self.texts: dict[str, tuple[int, bool]] = {}

    def add(self, text: str, line: int, *, piece: bool) -> None:
        """Keep a text at the first place the file holds it whole.

        Parameters
        ----------
        text : str
            The text.
        line : int
            Its line.
        piece : bool
            Whether it is a piece.
        """
        if text not in self.texts or (self.texts[text][1] and not piece):
            self.texts[text] = (line, piece)

    def held(self, node: ast.expr) -> str | None:
        """The text an expression is, where the file alone fixes it.

        Parameters
        ----------
        node : ast.expr
            The expression.

        Returns
        -------
        str or None
            The text of a literal, a name, or a sum of them.
        """
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.Name):
            return self._names.get(node.id)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            left, right = self.held(node.left), self.held(node.right)
            if left is not None and right is not None:
                return left + right
        return None

    def pieces(self, nodes: Iterable[ast.AST]) -> None:
        """Keep the literals among some nodes as pieces and visit the rest.

        Parameters
        ----------
        nodes : Iterable[ast.AST]
            The nodes.
        """
        for node in nodes:
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                self.add(node.value, node.lineno, piece=True)
            else:
                self.visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        """Keep a literal.

        Parameters
        ----------
        node : ast.Constant
            The literal.
        """
        if isinstance(node.value, str):
            self.add(node.value, node.lineno, piece=False)

    def visit_JoinedStr(self, node: ast.JoinedStr) -> None:
        """Keep the literal parts of an f-string.

        Parameters
        ----------
        node : ast.JoinedStr
            The f-string.
        """
        self.pieces(node.values)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        """Keep a sum of texts, or the operands as pieces.

        Parameters
        ----------
        node : ast.BinOp
            The operation.
        """
        whole = self.held(node)
        if whole is not None:
            self.add(whole, node.lineno, piece=False)
        self.pieces((node.left, node.right))

    def visit_Call(self, node: ast.Call) -> None:
        """Keep the texts of a method of a text as pieces.

        Parameters
        ----------
        node : ast.Call
            The call.
        """
        named = node.func.attr if isinstance(node.func, ast.Attribute) else ""
        if named in ("replace", "format", "join", "removeprefix", "removesuffix"):
            assert isinstance(node.func, ast.Attribute)
            self.pieces((node.func.value, *node.args))
        else:
            self.generic_visit(node)


def held_texts(source: str) -> dict[str, tuple[int, bool]]:
    """The texts that a test file holds.

    Parameters
    ----------
    source : str
        The file's source.

    Returns
    -------
    dict[str, tuple[int, bool]]
        The line of each text, and whether it is a piece of a longer one.
    """
    with warnings.catch_warnings(action="ignore", category=SyntaxWarning):
        tree = ast.parse(source)
    names: dict[str, str] = {}
    bound = Counter(
        target.id
        for node in ast.walk(tree)
        for target in (node.targets if isinstance(node, ast.Assign) else ())
        if isinstance(target, ast.Name)
    )
    texts = _Texts(names)
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            (target,) = node.targets
            text = texts.held(node.value)
            if (
                isinstance(target, ast.Name)
                and bound[target.id] == 1
                and text is not None
            ):
                names[target.id] = text
    texts.visit(tree)
    return texts.texts


def extract_test_programs(revision: str, target: Path, repository: Path) -> None:
    """Write the programs a repository's tests hold as text, each as a file.

    Parameters
    ----------
    revision : str
        The revision the tests are read at.
    target : Path
        The directory they are written to, each under the path of its test
        file with the line it is at. The name of a piece of a longer text has
        `PIECE` in the place of the line's mark.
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
            written: dict[str, tuple[int, bool]] = {}
            for text, (line, piece) in held_texts(path.read_text()).items():
                text = textwrap.dedent(text).lstrip("\n")
                if _PROGRAM.search(text) and (text not in written or not piece):
                    written[text] = (line, piece)
            for place, (text, (line, piece)) in enumerate(written.items()):
                stem = path.relative_to(name).with_suffix("")
                file = (
                    target / f"{stem}{PIECE if piece else '_line_'}{line}_{place}.qvr"
                )
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text(text)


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
            done = subprocess.run(
                [release.python, "-W", "ignore", "-m", "quivers.cli", verb],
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
        The units of the part. Each unit is in one part, and the parts need
        about the same time by the seconds of an earlier run.

    Raises
    ------
    ValueError
        If there is no such part.
    """
    index, _, count = part.partition("/")
    if not (index.isdecimal() and count.isdecimal() and 0 < int(index) <= int(count)):
        raise ValueError(f"{part!r} is no part, such as 2/8")
    return divide(units, int(count), measured())[int(index) - 1]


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
    name: str,
    job: Path,
    release: Release,
    batches: Batches,
    *,
    timeout: int | None = None,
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
    timeout : int or None
        The wall time in seconds allowed for a whole job, if set.

    Returns
    -------
    subprocess.CompletedProcess[str]
        The process, which has ended.
    """
    module = [release.python, "-W", "ignore", "-m", f"{__package__}.{name}"]
    return subprocess.run(
        [*batches.through, *module, str(job.resolve())],
        cwd=job.parent,
        timeout=timeout,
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
        read = [found[file.path] for file in batch if file.path in found]
        slowest = max(read, key=lambda record: record.seconds)
        print(
            f"{log.stem}: {sum(file.path in found for file in files)} of "
            f"{len(files)} files; {slowest.path} took {slowest.seconds:.0f} s",
            flush=True,
        )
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
        cause = PIECE_REFUSED if PIECE in Path(before.path).name else REFUSED_BEFORE
        yield of_file("not compared", before, what, cause)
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
            uncompiled=density_gap(runs),
            apart=max((apart for apart, _ in rounded_runs(runs)), default=0.0),
            spread=max((spread for _, spread in rounded_runs(runs)), default=0.0),
            within=other.within if other is not None else (),
            limited=program.limited,
        )
    old, new = before.generated, after.generated
    for name in sorted(old.keys() | new.keys()):
        change = (
            "is gone"
            if name not in new
            else "is new"
            if name not in old
            else "is another"
        )
        if old.get(name) != new.get(name):
            detail = f"its checked form {change} at the working release"
            yield Finding(path=before.path, program=name, outcome=MEMBER, detail=detail)


def density_gap(runs: Sequence[RunRecord]) -> str:
    """Why the density of a tensor program is not there for every run.

    Parameters
    ----------
    runs : Sequence[RunRecord]
        The runs of one program at the working release.

    Returns
    -------
    str
        The first reason, or empty. A run outside the domain of a law has no
        density to ask for, where another run is inside.
    """
    inside = [run for run in runs if run.uncompiled != OUTSIDE_LAW]
    return next((run.uncompiled for run in inside or runs if run.uncompiled), "")


def within_callers(findings: Sequence[Finding]) -> list[Finding]:
    """Settle the programs the compiler makes by the programs that call them.

    Parameters
    ----------
    findings : Sequence[Finding]
        The findings.

    Returns
    -------
    list[Finding]
        The findings. A program with no source of its own lacks no density
        where a program that calls it agrees and has one: its value is a part
        of the caller's.
    """
    scored = {
        (item.path, item.program)
        for item in findings
        if item.outcome == "agrees" and item.runtime == COMPILED and not item.uncompiled
    }
    return [
        item.with_(uncompiled="")
        if item.uncompiled == GENERATED
        and any((item.path, name) in scored for name in item.within)
        else item
        for item in findings
    ]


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
    correction, refused = "", ""
    invalid = 0
    for one, other in zip(before.runs, after.runs, strict=True):
        if one.outside and other.failure:
            invalid += 1
            refused = refused or f"{one.outside}: {other.failure}"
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
            return "differs", f"some inputs outside a law were accepted: {refused}"
        if invalid == len(before.runs):
            return "differs", f"there are no valid controls: {refused}"
        return "differs", f"rejected {invalid} inputs outside a law: {refused}"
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
        or density_difference(before, after, "log_joint").replace(
            "the value", "the log joint density"
        )
        or compiled_difference(before, after)
    )


def density_difference(
    before: RunRecord, after: RunRecord, field: Literal["log_joint", "compiled"]
) -> str:
    """How one runtime's density differs at two releases.

    Parameters
    ----------
    before : RunRecord
        The run at the previous release.
    after : RunRecord
        The same run at the working release.
    field : Literal["log_joint", "compiled"]
        The density of the reference machine, or of the other runtime.

    Returns
    -------
    str
        The difference, or empty. Densities that rounding moves agree by the
        measure that holds of two runtimes, since the two releases may run on
        two processors.
    """
    one, other = getattr(before, field), getattr(after, field)
    found = difference(one, other, tolerance=TOLERANCE)
    spread = max(before.rounding, after.rounding)
    if found and spread and within_rounding(density(other), density(one), spread):
        return ""
    return found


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
        release has none. A tensor program at the previous release that the
        working one runs by its checked computation is a difference.
    """
    if not before.runtime:
        return ""
    if not after.runtime or (before.runtime == COMPILED != after.runtime):
        return f"it has no {before.runtime} log joint density: {after.uncompiled}"
    found = density_difference(before, after, "compiled")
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
        run without either density has none, and neither has one whose two
        densities are no further apart than rounding moves the reference
        machine's.
    """
    for run in runs:
        if run.failure or not run.runtime:
            continue
        found = difference(run.compiled, run.log_joint, tolerance=TOLERANCE)
        if found and not within_rounding(
            density(run.compiled), density(run.log_joint), run.rounding
        ):
            found = found.replace("the value", f"the {run.runtime} log joint density")
            return f"{found} on the machine (inputs {run.style}; seed {run.seed})"
    return ""


def rounded_runs(runs: Iterable[RunRecord]) -> list[tuple[float, float]]:
    """The runs whose densities agree by the measure of rounding alone.

    Parameters
    ----------
    runs : Iterable[RunRecord]
        The runs of one program at one release.

    Returns
    -------
    list[tuple[float, float]]
        How far the two densities of each such run are apart, and how far
        rounding moves the reference machine's.
    """
    return [
        (abs(density(run.compiled) - density(run.log_joint)), run.rounding)
        for run in runs
        if not run.failure
        and run.runtime
        and difference(run.compiled, run.log_joint, tolerance=TOLERANCE)
        and within_rounding(density(run.compiled), density(run.log_joint), run.rounding)
    ]


def density(text: str) -> float:
    """A recorded log joint density.

    Parameters
    ----------
    text : str
        Its JSON text.

    Returns
    -------
    float
        The density.
    """
    return float(torch.as_tensor(decode(text), dtype=torch.float64))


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


class LawsUnstated(Exception):
    """A working release that does not state the constraints of its families."""


def stated_laws(
    working: Release, work: Path, batches: Batches
) -> dict[str, dict[str, str]]:
    """The constraints of the working release's families.

    Parameters
    ----------
    working : Release
        The working release.
    work : Path
        A directory that keeps them.
    batches : Batches
        The command the process that asks for them is started under.

    Returns
    -------
    dict[str, dict[str, str]]
        The constraint on each parameter, by family and parameter.

    Raises
    ------
    LawsUnstated
        If the process that asks for them fails.
    """
    stated = work / "laws.json"
    if not stated.exists():
        done = run_module("law_domains", stated, working, batches)
        if done.returncode:
            raise LawsUnstated(f"the working release states no laws, {ending(done)}")
    return json.loads(stated.read_text())


def record_key(python: str, revision: str, part: str, laws: str) -> str:
    """What the previous release's records of a part depend on.

    Parameters
    ----------
    python : str
        The interpreter of the previous release's environment.
    revision : str
        The previous release.
    part : str
        The part.
    laws : str
        The constraints that its inputs are held to, as JSON text.

    Returns
    -------
    str
        A digest of these, of this package's modules, of the seconds that
        divide the files, and of the packages installed in the environment.
        Records with the same key are the ones that another run would make.
    """
    listed = "from importlib.metadata import distributions as d; print(sorted({(i.name, i.version) for i in d()}))"
    installed = subprocess.run(
        [python, "-c", listed], capture_output=True, text=True, check=True
    ).stdout
    modules = [path.read_text() for path in sorted(Path(__file__).parent.glob("*.py"))]
    parts = (revision, part, laws, installed, SECONDS.read_text(), *modules)
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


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
    try:
        laws = stated_laws(working, work, batches)
    except LawsUnstated as error:
        return [
            Finding(path=path, program="", outcome="unfinished", detail=str(error))
            for path in paths
        ]
    before = read_programs(
        previous,
        before_root,
        [FileRecord(path=path) for path in paths],
        repeat=False,
        log=work / "before.jsonl",
        batches=batches,
        laws=laws,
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
        laws=laws,
    )
    reasons = refused or {}
    return within_callers(
        [
            finding
            for path, record in sorted(before.items())
            for finding in compare_file(record, after.get(path), reasons.get(path))
        ]
    )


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
        law's domain, each program whose runtimes disagree, each program with
        no density of a tensor program, and each whose longer inputs were not
        tried, then the number of each outcome and of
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
        if item.uncompiled
    ]
    lines += [
        f"inputs left out: {item.path} {item.program}: {item.limited}"
        for item in findings
        if item.limited
    ]
    lines += [
        f"agrees by rounding alone: {item.path} {item.program}: {item.apart:.1e} "
        f"apart where rounding moves the machine's density by {item.spread:.1e}"
        for item in findings
        if item.apart
    ]
    outcomes = Counter(finding.outcome for finding in findings)
    classes = Counter(
        f"{finding.cause}{', as listed' if finding.listed else ''}"
        for finding in findings
        if finding.cause
    )
    classes[OUTSIDE] += sum(bool(finding.outside) for finding in findings)
    classes[DISAGREES] += sum(bool(finding.disagrees) for finding in findings)
    classes["densities agree by the measure of rounding alone"] += sum(
        bool(finding.apart) for finding in findings
    )
    classes[DISAGREED] += sum(bool(finding.disagreed) for finding in findings)
    classes["no input tried is inside its laws' domains, and longer ones were not"] += (
        sum(bool(finding.limited) for finding in findings)
    )
    for item in findings:
        if item.uncompiled:
            said = item.uncompiled.split(":")[0]
            listed = ", as listed" if item.density_listed else ""
            classes[f"no density of a tensor program, since {said}{listed}"] += 1
        elif item.runtime:
            classes["scored by its tensor program"] += 1
        elif item.within:
            classes["scored in the tensor program of a caller"] += 1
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


class Listed(dx.Model):
    """Programs that the comparison does not reach for one cause.

    Parameters
    ----------
    cause
        A part of the reason that the comparison reports for each.
    reason
        Why that cause is right, and what covers the programs.
    programs
        The programs, each as its file and its name with a space between them,
        or the file alone where the finding is of the whole file.
    """

    cause: str
    reason: str
    programs: tuple[str, ...]


class Rounded(dx.Model):
    """A program whose two densities agree by the measure of rounding alone.

    Parameters
    ----------
    program
        The program, as its file and its name with a space between them.
    apart
        The greatest distance measured between its two densities.
    spread
        The greatest distance measured that rounding moves the reference
        machine's density.
    machine
        The processor and the linear algebra library they were measured with
        (`machine_name`).
    reason
        Why the density is ill conditioned at these inputs.
    """

    program: str
    apart: float
    spread: float
    machine: str
    reason: str

    def covers(self, item: Finding) -> bool:
        """Whether a finding's distances are the ones recorded.

        Parameters
        ----------
        item : Finding
            The finding.

        Returns
        -------
        bool
            Whether neither is more than twice the recorded one. The last
            places of a density vary with the processor, and a runtime that
            loses a digit moves its distance tenfold.
        """
        return (
            0.0 < item.apart <= 2 * self.apart
            and self.spread / 2 <= item.spread <= 2 * self.spread
        )


class Accepted(dx.Model):
    """What a reviewer accepted of the comparison with a release.

    Parameters
    ----------
    compared
        The number of programs compared in each file. A file that is not
        named has none.
    change
        The values changed on purpose.
    domain
        The constraints that the previous release did not hold arguments to.
    uncompared
        The programs with no comparison.
    uncompiled
        The programs with no density of a tensor program.
    member
        The computations the compiler makes whose checked form changed.
    rounded
        The programs whose two densities agree by the measure of rounding
        alone, with the distances measured.
    """

    compared: dict[str, int] = dx.field(default_factory=dict)
    change: tuple[Change, ...] = ()
    domain: tuple[Domain, ...] = ()
    uncompared: tuple[Listed, ...] = ()
    uncompiled: tuple[Listed, ...] = ()
    member: tuple[Listed, ...] = ()
    rounded: tuple[Rounded, ...] = ()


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
    listings = (given.uncompared, given.uncompiled, given.member)
    for entry in (*given.change, *given.domain, *given.rounded, *chain(*listings)):
        optional = {"program"}
        if isinstance(entry, Change):
            optional |= {"row", "changelog"}
        fields = entry.model_dump().items()
        if any(name not in optional and not str(text).strip() for name, text in fields):
            raise ValueError(f"{file.name}: an entry has an empty field: {entry}")
    changed = [f"{item.file} {item.program}".strip() for item in given.change]
    for named in (
        [*changed, *(name for entry in given.uncompared for name in entry.programs)],
        [name for entry in given.uncompiled for name in entry.programs],
        [name for entry in given.member for name in entry.programs],
        [entry.program for entry in given.rounded],
    ):
        twice = [name for name, times in Counter(named).items() if times > 1]
        if twice:
            raise ValueError(f"{file.name}: {twice[0]} is there twice")
    return given


def finding_key(item: Finding) -> str:
    """What a finding is listed under.

    Parameters
    ----------
    item : Finding
        The finding.

    Returns
    -------
    str
        Its file and program, with a space between them.
    """
    return f"{item.path} {item.program}".strip()


def listed_reasons(entries: Iterable[Listed]) -> dict[str, Listed]:
    """Entries by the programs they list.

    Parameters
    ----------
    entries : Iterable[Listed]
        The entries.

    Returns
    -------
    dict[str, Listed]
        The entry of each program.
    """
    return {name: entry for entry in entries for name in entry.programs}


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
        for each input outside a law's domain, and what the lists name marked
        so. A program with an entry that does not hold of it differs, and so
        does one with an input outside a domain that has no entry.
    """
    changes = {f"{item.file} {item.program}".strip(): item for item in given.change}
    missing = listed_reasons(given.uncompared)
    densities = listed_reasons(given.uncompiled)
    members = listed_reasons(given.member)
    rounded = {entry.program: entry for entry in given.rounded}
    domains = {item.constraint: item for item in given.domain}
    marked: list[Finding] = []
    for item in findings:
        key = finding_key(item)
        if item.outcome == MEMBER:
            entry = members.pop(key, None)
            held = entry is not None and entry.cause in item.detail
            marked.append(item.with_(listed=held))
            continue
        change, gap = changes.pop(key, None), missing.pop(key, None)
        density_gap, measured = densities.pop(key, None), rounded.pop(key, None)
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
            continue
        if unnamed:
            detail = f"no entry names a row for the constraint {unnamed[0]!r}"
            detail = f"{detail}: {item.outside[unnamed[0]]}; {item.detail}"
            item = item.with_(outcome="differs", detail=detail)
        elif change is not None:
            if item.outcome == "differs" and change.difference in item.detail:
                detail = f"{item.detail}; {change.reason} ({change.told()})"
                item = item.with_(outcome="changed", detail=detail)
            else:
                detail = (
                    f"the recorded change {change.difference!r} is not seen: "
                    f"{item.outcome}, {item.detail}"
                )
                item = item.with_(outcome="differs", detail=detail)
        elif gap is not None:
            if item.outcome == "not compared" and gap.cause in item.detail:
                item = item.with_(listed=True, detail=f"{item.detail}; {gap.reason}")
            else:
                detail = (
                    f"it is listed as not compared for {gap.cause!r}: "
                    f"{item.outcome}, {item.detail}"
                )
                item = item.with_(outcome="differs", detail=detail)
        if density_gap is not None:
            if item.uncompiled and density_gap.cause in item.uncompiled:
                item = item.with_(density_listed=True)
            else:
                detail = (
                    f"it is listed as having no density of a tensor program for "
                    f"{density_gap.cause!r}: {item.uncompiled or 'it has one'}"
                )
                item = item.with_(outcome="differs", detail=detail)
        if measured is not None:
            if measured.covers(item):
                item = item.with_(rounding_listed=True)
            else:
                detail = (
                    f"its densities are listed as {measured.apart:.1e} apart where "
                    f"rounding moves one by {measured.spread:.1e}, and are "
                    f"{item.apart:.1e} apart where it moves it by {item.spread:.1e}; "
                    f"measured with {measured.machine}, and now {machine_name()}"
                )
                item = item.with_(outcome="differs", detail=detail)
        marked.append(item)
    paths = {item.path for item in findings}
    marked += [
        Finding(
            path=file,
            program=program,
            outcome="differs",
            detail="an entry is recorded for it, and no finding is of it",
        )
        for key in (*changes, *missing, *densities, *members, *rounded)
        for file, _, program in (key.partition(" "),)
        if file in paths
    ]
    return marked


def compared_in(findings: Iterable[Finding]) -> Counter[str]:
    """The number of programs compared in each file.

    Parameters
    ----------
    findings : Iterable[Finding]
        The findings.

    Returns
    -------
    Counter[str]
        The number for each file that has one.
    """
    return Counter(item.path for item in findings if item.outcome in COMPARED)


def miscounted(
    findings: Iterable[Finding], given: Accepted, files: Iterable[str]
) -> list[str]:
    """The files that another number of programs was compared in than is pinned.

    Parameters
    ----------
    findings : Iterable[Finding]
        The findings.
    given : Accepted
        The entries, with the pinned numbers.
    files : Iterable[str]
        The files that the comparison was asked for.

    Returns
    -------
    list[str]
        What is wrong, a line for each file. A file without a finding is one.
    """
    findings = tuple(findings)
    counts, found = compared_in(findings), {item.path for item in findings}
    return [
        f"{file}: {counts[file]} programs are compared, and "
        f"{given.compared.get(file, 0)} are pinned"
        if file in found
        else f"{file}: nothing is found of it"
        for file in files
        if file not in found or counts[file] != given.compared.get(file, 0)
    ]


def stable_part(detail: str) -> str:
    """The longest part of a reason that names nothing of one program.

    Parameters
    ----------
    detail : str
        The reason.

    Returns
    -------
    str
        The longest text between its numbers, paths and quoted names.
    """
    varying = r"'[^']*'|\"[^\"]*\"|`[^`]*`|\S*/\S*|\d[\d.,x ]*|\[[^\]]*\]"
    return max((part.strip() for part in re.split(varying, detail)), key=len)


def entries_to_write(findings: Sequence[Finding], given: Accepted) -> str:
    """The entries that a comparison lacks, as they are written in the release's file.

    Parameters
    ----------
    findings : Sequence[Finding]
        The findings.
    given : Accepted
        The entries there are.

    Returns
    -------
    str
        The number for each file that has none or another, and an entry for each cause of what the comparison does not reach and
        no entry lists. The reason is left empty, which no release's file may
        hold, so that a reviewer writes it. Empty where nothing is lacking.
    """
    lines = [
        f"compared.{json.dumps(file)} = {count}"
        for file, count in sorted(compared_in(findings).items())
        if given.compared.get(file) != count
    ]
    if lines:
        lines.append("")
    lacking: dict[tuple[str, str], list[str]] = {}
    for item in failed(findings):
        said: dict[str, str] = {}
        if item.outcome == "not compared":
            said["uncompared"] = item.detail
        if item.outcome == MEMBER:
            said["member"] = item.detail
        if lacks_density(item):
            said["uncompiled"] = item.uncompiled
        for table, detail in said.items():
            lacking.setdefault((table, stable_part(detail)), []).append(
                finding_key(item)
            )
        if item.apart and not item.rounding_listed:
            fields = {
                "program": finding_key(item),
                "apart": float(f"{item.apart:.1e}"),
                "spread": float(f"{item.spread:.1e}"),
                "machine": machine_name(),
                "reason": "",
            }
            lines.append("[[rounded]]")
            lines += [f"{name} = {json.dumps(held)}" for name, held in fields.items()]
            lines.append("")
    for (table, cause), programs in lacking.items():
        lines += [f"[[{table}]]", f"cause = {json.dumps(cause)}", 'reason = ""']
        lines += ["programs = [", *(f"    {json.dumps(name)}," for name in programs)]
        lines += ["]", ""]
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
    available = import_units(before)
    units = shard(available, part)
    refused = migrate(
        written or before,
        work / "after",
        revision,
        working=working,
        work=work,
        batches=batches,
        units=migration_units(available, units),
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


def compare_outcomes(
    files: tuple[str, ...],
    before: Path,
    after: Path,
    *,
    previous: Release,
    working: Release,
    work: Path,
    batches: Batches,
) -> list[str]:
    """Check explicitly trusted fixtures independently of the program counts."""
    observations: list[dict[str, dict[str, str]]] = []
    with tempfile.TemporaryDirectory(dir=work) as directory:
        job = Path(directory) / "job.json"
        for label, release, root in (
            ("before", previous, before),
            ("after", working, after),
        ):
            output = Path(directory) / f"{label}.json"
            task = outcomes.Job(
                root=str(root.resolve()), files=files, output=str(output.resolve())
            )
            job.write_text(task.model_dump_json())
            try:
                done = run_module("outcomes", job, release, batches, timeout=75)
            except subprocess.TimeoutExpired:
                return [f"{label}: outcome comparison exceeded 75 seconds"]
            if done.returncode:
                return [f"{label}: {ending(done)}"]
            observed = json.loads(output.read_text())
            if set(observed) != set(files) or not all(observed.values()):
                return [f"{label}: missing outcomes for {files}"]
            observations.append(observed)
            for file in files:
                print(f"{label}: {file}: {len(observed[file])} outcomes")
    return outcomes.discrepancies(observations[0], observations[1], tolerance=TOLERANCE)


def unseen_controls(
    revision: str, previous: Release, working: Release
) -> list[Finding]:
    """The controls of a release that the comparison does not flag.

    Read each control without migration. A release that corrects a numerical
    error can use the same text twice. When a hop preserves all the old
    meanings, compare paired inputs with deliberate changes to the answer
    and score. A broken or refused replay cannot witness either change.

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
    before, after = controls / "before", controls / "after"
    expected = controls / "differences.toml"
    paired = before.exists() or after.exists() or expected.exists()
    if not paired:
        before = after = controls
    with tempfile.TemporaryDirectory(prefix="release-values-") as work:
        findings = compare(
            before, after, previous=previous, working=working, work=Path(work)
        )
    if not findings:
        raise ValueError(f"no control program ran for {revision}")
    if not paired:
        return [finding for finding in findings if finding.outcome != "differs"]
    kinds = {"value": "the value is ", "score": "the log joint density is "}
    wanted = {
        (file, name): kinds[kind]
        for file, programs in tomllib.loads(expected.read_text()).items()
        for name, kind in programs.items()
    }
    if set(wanted) != {(item.path, item.program) for item in findings} or set(
        wanted.values()
    ) != set(kinds.values()):
        raise ValueError(
            f"{revision} requires controls for both a changed value and a changed score"
        )
    return [
        item
        for item in findings
        if item.outcome != "differs"
        or item.disagrees
        or item.disagreed
        or item.runtime != "compiled"
        or not item.detail.startswith(wanted[item.path, item.program])
    ]


def lacks_density(item: Finding) -> bool:
    """Whether a compared program has no density of a tensor program unlisted.

    Parameters
    ----------
    item : Finding
        The finding.

    Returns
    -------
    bool
        Whether the reason has no entry.
    """
    return (
        item.outcome in ("agrees", "changed")
        and bool(item.uncompiled)
        and not item.density_listed
    )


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
        working release, of what was not finished, and of what the comparison
        does not reach and no entry lists. A migration row can refuse a source
        by mistake, so naming the row alone does not excuse the refusal.
    """
    return [
        item
        for item in findings
        if item.outcome in ("differs", "unfinished")
        or item.disagrees
        or lacks_density(item)
        or (item.apart > 0.0 and not item.rounding_listed)
        or (
            item.outcome in ("not compared", MEMBER)
            and item.cause != PIECE_REFUSED
            and not item.listed
        )
    ]


def write_sources(given: argparse.Namespace, target: Path) -> None:
    """Write the programs that a command line asks for.

    Parameters
    ----------
    given : argparse.Namespace
        The command line, with a revision or a directory.
    target : Path
        The directory they are written to, which must not exist.
    """
    if given.ref is not None:
        extract_revision(given.ref, target, REPOSITORY)
        extract_test_programs(given.ref, target / "embedded", REPOSITORY)
    else:
        copy_sources(given.directory, target)


def part_key(
    given: argparse.Namespace, working: Release, work: Path, batches: Batches
) -> str:
    """The key of the records that a command line asks for (`record_key`).

    Parameters
    ----------
    given : argparse.Namespace
        The command line.
    working : Release
        The working release.
    work : Path
        A directory that keeps its constraints.
    batches : Batches
        The command the process that asks for them is started under.

    Returns
    -------
    str
        The key.

    Raises
    ------
    LawsUnstated
        If the working release does not state its constraints.
    """
    laws = json.dumps(stated_laws(working, work, batches), sort_keys=True)
    return record_key(given.previous, given.revision, given.shard, laws)


def record_part(
    given: argparse.Namespace,
    before: Path,
    previous: Release,
    working: Release,
    work: Path,
    batches: Batches,
) -> int:
    """Run a part at the previous release and keep its records with their key.

    Parameters
    ----------
    given : argparse.Namespace
        The command line, with the directory the records are kept in.
    before : Path
        The directory that the part's programs are written to.
    previous : Release
        The previous release.
    working : Release
        The working release, whose constraints the inputs are held to.
    work : Path
        A directory that keeps the constraints.
    batches : Batches
        How the files are divided.

    Returns
    -------
    int
        One if a file was not finished, and zero where the records are kept
        or were there already.
    """
    directory = given.record.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    held, log = directory / "key.txt", directory / "before.jsonl"
    key = part_key(given, working, work, batches)
    if held.is_file() and held.read_text() == key:
        print(f"the records with the key {key} are there")
        return 0
    held.unlink(missing_ok=True)
    log.unlink(missing_ok=True)
    write_sources(given, before)
    records = read_programs(
        previous,
        before,
        [
            FileRecord(path=file)
            for unit in shard(import_units(before), given.shard)
            for file in unit
        ],
        repeat=False,
        log=log,
        batches=batches,
        laws=stated_laws(working, work, batches),
    )
    stopped = [record for record in records.values() if record.unfinished]
    for record in stopped:
        print(f"unfinished: {record.path}: {record.reason}")
    if stopped:
        return 1
    held.write_text(key)
    return 0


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
    parser.add_argument("--outcome", action="append", default=[], metavar="FILE")
    parser.add_argument("--require-pins", action="store_true")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--record", type=Path, metavar="DIRECTORY")
    parser.add_argument("--recorded", type=Path, metavar="DIRECTORY")
    parser.add_argument("--work", type=Path, metavar="DIRECTORY")
    parser.add_argument("--batch", type=int, default=20, metavar="FILES")
    parser.add_argument("--through", default="", metavar="COMMAND")
    parser.add_argument("--seconds", type=int, default=900)
    given = parser.parse_args(arguments)
    if len(given.outcome) > 4 or len(set(given.outcome)) != len(given.outcome):
        parser.error("choose at most four distinct outcome files")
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
        if given.record is not None:
            return record_part(given, before, previous, working, work, batches)
        if given.recorded is not None:
            key = part_key(given, working, work, batches)
            held = given.recorded / "key.txt"
            if not held.is_file() or held.read_text() != key:
                parser.error(f"{given.recorded} has no records with the key {key}")
            shutil.copyfile(given.recorded / "before.jsonl", work / "before.jsonl")
        unseen = unseen_controls(given.revision, previous, working)
        if unseen:
            print("the comparison does not flag its controls:\n" + report(unseen))
        if not kept.exists():
            write_sources(given, before)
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
        (work / "findings.jsonl").write_text(
            "".join(f"{item.model_dump_json()}\n" for item in findings)
        )
        miscount = False
        print(report(findings))
        print(reading_times(work))
        if given.require_pins:
            missing = entries_to_write(findings, reviewed)
            if missing:
                print(missing)
            asked_for = chain(*shard(import_units(before), given.shard))
            wrong = miscounted(findings, reviewed, asked_for)
            if wrong:
                print("\n".join(wrong))
            miscount = bool(wrong)
        if given.outcome:
            issues = compare_outcomes(
                tuple(given.outcome),
                before,
                given.migrated or work / "after",
                previous=previous,
                working=working,
                work=work,
                batches=batches,
            )
            if issues:
                print("outcome checks failed:\n" + "\n".join(issues))
                return 1
    return int(bool(failed(findings) or unseen or miscount))


if __name__ == "__main__":
    raise SystemExit(main())
