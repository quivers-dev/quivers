"""Generated content pins for local experiment data and references."""

from __future__ import annotations

import json
from shlex import quote
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import didactic.api as dx

from quivers._atomic import atomic_output
from quivers.dsl.ast_nodes.experiments import (
    ContentPin,
    ExperimentData,
    ExperimentDataDependency,
    ExperimentDataFile,
    ExperimentReference,
)
from quivers.experiments._dependencies import (
    ResolvedDependency,
    dependency_content,
    resolve_dependency,
)
from quivers.experiments.data import (
    PIN_ALGORITHM,
    check_pin,
    data_reader_key,
    file_digest,
)
from quivers.experiments.errors import ExperimentError
from quivers.incremental.store import StoreError, find_project_root

if TYPE_CHECKING:
    from collections.abc import Iterator

    from quivers.dsl.ast_nodes.experiments import ExperimentDecl


LOCK_NAME = "qvr.experiments.lock"
type Clause = ExperimentData | ExperimentReference
type PinKey = tuple[str, str, str, str]


class LockedInput(dx.Model):
    """The content pin for one experiment clause and what it reads.

    Parameters
    ----------
    module : str
        The module file, relative to the project root.
    experiment : str
        The experiment's name.
    role : {"data", "reference"}
        Whether the clause is a data clause or the reference clause.
    name : str
        The data clause's parameter, or empty for the reference.
    path : str
        The file the clause reads, as written, or empty when it reads a
        package data dependency.
    dependency : str
        The ``[data]`` entry the clause reads, or empty when it reads a
        file.
    reader : str
        The data reader the content is decoded with.
    pin : ContentPin
        The content's hash.
    """

    module: str
    experiment: str
    role: Literal["data", "reference", "relation"]
    name: str
    reader: str
    pin: ContentPin
    path: str = ""
    dependency: str = ""

    @dx.model_validator()
    def _validate_source(self) -> None:
        """Require exactly one of a path and a dependency.

        Raises
        ------
        ValueError
            If the entry names both or neither.
        """
        if bool(self.path) == bool(self.dependency):
            raise ValueError("a locked input names either a path or a dependency")

    @property
    def key(self) -> PinKey:
        """Identify a clause independently of its declared path."""
        return self.module, self.experiment, self.role, self.name


class RelationTable(dx.Model):
    """The file a table-backed relation of an experiment's program reads.

    Attributes
    ----------
    module : str
        The file of the module that declares the relation.
    name : str
        The relation's name in that module.
    path : str
        The table, relative to the declaring module's directory.
    table : str
        The table's absolute path.
    inline : bool
        Whether the declaration pins the table after its path.
    line : int
        The declaration's line in the declaring module.
    column : int
        Its column.
    """

    module: str
    name: str
    path: str
    table: str
    inline: bool
    line: int
    column: int


class ExperimentLock(dx.Model):
    """The pins managed by ``qvr experiment lock``."""

    version: Literal[1] = 1
    inputs: tuple[LockedInput, ...] = ()


def _location(file: str | Path) -> tuple[Path, str]:
    module = Path(file).resolve()
    try:
        root = find_project_root(module)
    except StoreError:
        root = module.parent
    return root / LOCK_NAME, module.relative_to(root).as_posix()


def _read(lock: Path) -> dict[PinKey, LockedInput]:
    try:
        raw = lock.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    except (OSError, UnicodeError) as error:
        raise ExperimentError(
            "experiment-lock", f"cannot read {lock}: {error}", file=str(lock)
        ) from error
    try:
        records = ExperimentLock.model_validate_json(raw).inputs
        entries = {entry.key: entry for entry in records}
        if len(entries) != len(records):
            raise ValueError("duplicate experiment inputs")
    except (ValueError, TypeError, dx.ValidationError) as error:
        raise ExperimentError(
            "experiment-lock", f"cannot read {lock}: {error}", file=str(lock)
        ) from error
    return entries


def _relation_key(relation: RelationTable) -> PinKey:
    """The lock key of a relation's table: its declaring module and name.

    A table belongs to its module, not to one experiment, so every
    experiment of a project that runs the relation shares one entry.
    """
    _, module = _location(relation.module)
    return module, "", "relation", relation.name


def _relation_reader(relation: RelationTable) -> str:
    return "relation" + Path(relation.table).suffix


def _relation_error(relation: RelationTable, message: str) -> ExperimentError:
    return ExperimentError(
        "experiment-data-pin",
        message,
        file=relation.module,
        line=relation.line,
        column=relation.column,
    )


def _relation_digest(relation: RelationTable) -> str:
    try:
        return file_digest(Path(relation.table).read_bytes())
    except OSError as error:
        raise ExperimentError(
            "experiment-data-read",
            f"cannot read {relation.path}: {error.strerror or error}",
            file=relation.module,
            line=relation.line,
            column=relation.column,
        ) from error


def check_relation_pins(
    file: str | Path,
    experiment: str,
    relations: tuple[RelationTable, ...],
    *,
    locked: bool,
) -> None:
    """Check the tables of an experiment's relations against their pins.

    A table pinned inline is checked when its module is elaborated. A
    table with an entry in the lockfile must still have the locked path
    and content, with or without ``--locked``, as a locked data clause
    must. Under ``--locked`` a table with neither pin is refused.

    Parameters
    ----------
    file : str | Path
        The experiment's module file.
    experiment : str
        The experiment.
    relations : tuple[RelationTable, ...]
        The table-backed relations its program reaches.
    locked : bool
        Whether every table must be pinned.

    Raises
    ------
    ExperimentError
        With code ``experiment-data-pin``, naming the relation, its table,
        and the pin or command that accepts the change.
    """
    if not relations:
        return
    lock, _ = _location(file)
    entries = _read(lock)
    for relation in relations:
        entry = entries.get(_relation_key(relation))
        if entry is None:
            if locked and not relation.inline:
                digest = _relation_digest(relation)
                raise _relation_error(
                    relation,
                    f"relation {relation.name!r} reads {relation.path}, which is "
                    f"not pinned; write {_render(digest)} after the path, or run "
                    f"qvr experiment lock {quote(f'{file}:{experiment}')}",
                )
            continue
        if entry.path != relation.path:
            raise _relation_error(
                relation,
                f"relation {relation.name!r} reads {relation.path}, and "
                f"{LOCK_NAME} pins {entry.path}; run "
                f"{update_command(file, experiment)} to accept the change",
            )
        digest = _relation_digest(relation)
        if entry.pin.digest != digest or entry.pin.algorithm != PIN_ALGORITHM:
            raise _relation_error(
                relation,
                f"{relation.path} has content hash {PIN_ALGORITHM}:{digest}, not "
                f"the {entry.pin.algorithm}:{entry.pin.digest} that {LOCK_NAME} "
                f"pins for relation {relation.name!r}; if this change is intended, "
                f"run {update_command(file, experiment)}",
            )


def _render(digest: str) -> str:
    return f"@{PIN_ALGORITHM}:{digest}"


def _key(module: str, experiment: str, clause: Clause) -> PinKey:
    if isinstance(clause, ExperimentData):
        return module, experiment, "data", clause.name
    return module, experiment, "reference", ""


def _error(file: str | Path, clause: Clause, message: str) -> ExperimentError:
    return ExperimentError(
        "experiment-data-pin",
        message,
        file=str(file),
        line=clause.line,
        column=clause.col,
    )


def update_command(file: str | Path, experiment: str) -> str:
    """Render the command that refreshes a selected experiment's lock entries."""
    return f"qvr experiment lock {quote(f'{file}:{experiment}')} --update"


def _written(clause: Clause) -> tuple[str, str]:
    """The path and the dependency a clause reads, one of them empty."""
    if isinstance(clause, ExperimentReference):
        return clause.path, ""
    source = clause.source
    if isinstance(source, ExperimentDataDependency):
        return "", source.name
    assert isinstance(source, ExperimentDataFile)
    return source.path, ""


def _shown(path: str, dependency: str) -> str:
    return path or f'dependency "{dependency}"'


def _inline_pin(clause: Clause) -> ContentPin | None:
    if isinstance(clause, ExperimentReference):
        return clause.pin
    source = clause.source
    return source.pin if isinstance(source, ExperimentDataFile) else None


def _resolved(
    file: str | Path, clause: ExperimentData, dependency: str
) -> ResolvedDependency:
    return resolve_dependency(
        str(file), clause.name, dependency, line=clause.line, column=clause.col
    )


def _reader(file: str | Path, clause: Clause) -> str:
    if isinstance(clause, ExperimentReference):
        return "reference-json"
    path, dependency = _written(clause)
    if dependency:
        return data_reader_key(Path(_resolved(file, clause, dependency).content))
    return data_reader_key((Path(file).resolve().parent / path).resolve())


def resolve_pin(
    file: str | Path,
    experiment: str,
    clause: Clause,
    *,
    locked: bool = False,
    digest: str | None = None,
) -> ContentPin:
    """Resolve a clause's content pin.

    The pin is the one written inline, or the one ``qvr.experiments.lock``
    records, which must agree. A clause that reads a package data dependency
    is pinned by ``qvr.lock``; the experiments lock must record that pin.

    Parameters
    ----------
    file : str | Path
        The experiment's file.
    experiment : str
        The experiment's name.
    clause : Clause
        The data or reference clause.
    locked : bool
        Whether a clause without an inline pin must have a lock entry.
    digest : str | None
        The file's digest when the caller has read it already.

    Returns
    -------
    ContentPin
        The pin the clause's content must have.

    Raises
    ------
    ExperimentError
        With code ``experiment-data-pin`` if the lock entry reads another
        source or reader, disagrees with the inline pin or with
        ``qvr.lock``, or is missing while ``locked``; with code
        ``experiment-data-read`` if a file or a dependency cannot be
        resolved.
    """
    lock, module = _location(file)
    entry = _read(lock).get(_key(module, experiment, clause))
    path, dependency = _written(clause)
    shown = _shown(path, dependency)
    current = (
        _resolved(file, clause, dependency).pin
        if dependency and isinstance(clause, ExperimentData)
        else None
    )
    if entry is not None:
        if (entry.path, entry.dependency) != (path, dependency):
            raise _error(
                file,
                clause,
                f"{shown} replaces {_shown(entry.path, entry.dependency)} in "
                f"{LOCK_NAME}; run {update_command(file, experiment)} to accept "
                "the change",
            )
        if entry.reader != _reader(file, clause):
            raise _error(
                file,
                clause,
                f"the reader for {shown} changed since it was locked; "
                f"run {update_command(file, experiment)} to accept the change",
            )
        inline = _inline_pin(clause)
        if inline is not None and inline != entry.pin:
            raise _error(file, clause, f"inline and lockfile pins disagree for {shown}")
        if current is not None and current != entry.pin:
            raise _error(
                file,
                clause,
                f"qvr.lock pins {shown} at {current.algorithm}:{current.digest}, "
                f"but {LOCK_NAME} records {entry.pin.algorithm}:"
                f"{entry.pin.digest}; run {update_command(file, experiment)} to "
                "accept the change",
            )
        return entry.pin
    inline = _inline_pin(clause)
    if inline is not None:
        return inline
    if locked:
        raise _error(
            file,
            clause,
            f"{shown} is not pinned; run qvr experiment lock "
            f"{quote(f'{file}:{experiment}')}",
        )
    if current is not None:
        return current
    if digest is None:
        digest = _file_digest(file, clause)
    return ContentPin(algorithm=PIN_ALGORITHM, digest=digest)


def _file_digest(file: str | Path, clause: Clause) -> str:
    path, dependency = _written(clause)
    if dependency and isinstance(clause, ExperimentData):
        return file_digest(
            dependency_content(
                str(file), clause.name, dependency, line=clause.line, column=clause.col
            )
        )
    try:
        return file_digest((Path(file).resolve().parent / path).read_bytes())
    except OSError as error:
        raise ExperimentError(
            "experiment-data-read",
            f"cannot read {path}: {error.strerror or error}",
            file=str(file),
            line=clause.line,
            column=clause.col,
        ) from error


@contextmanager
def _edit_lock(lock: Path) -> Iterator[None]:
    mutex = lock.with_suffix(".lock.write")
    try:
        with mutex.open("x", encoding="utf-8"):
            pass
    except FileExistsError as error:
        raise ExperimentError(
            "experiment-lock", f"another command is writing {lock}", file=str(lock)
        ) from error
    try:
        yield
    finally:
        mutex.unlink()


def _write(lock: Path, entries: dict[PinKey, LockedInput]) -> None:
    contents = ExperimentLock(
        inputs=tuple(entry for _, entry in sorted(entries.items()))
    )
    with atomic_output(lock, source_mode=0o644) as temporary:
        payload = json.dumps(json.loads(contents.model_dump_json()), indent=2)
        temporary.write_text(payload + "\n", encoding="utf-8")


def write_lock(
    file: str | Path,
    experiment: ExperimentDecl,
    *,
    update: bool,
    reference_only: bool = False,
    relations: tuple[RelationTable, ...] = (),
) -> Path:
    """Lock the selected experiment's file clauses without evaluating it.

    Parameters
    ----------
    file : str | Path
        The experiment's module file.
    experiment : ExperimentDecl
        The experiment.
    update : bool
        Whether a changed file replaces its entry instead of being refused.
    reference_only : bool
        Lock the reference clause only.
    relations : tuple[RelationTable, ...]
        The table-backed relations the experiment's program reaches; each
        table is recorded under its declaring module and relation name.

    Returns
    -------
    Path
        The lockfile.

    Raises
    ------
    ExperimentError
        If a locked file changed and ``update`` is false, or an inline pin
        disagrees with its file.
    """
    lock, module = _location(file)
    clauses: tuple[Clause, ...] = () if reference_only else experiment.content_data()
    if experiment.reference is not None:
        clauses += (experiment.reference,)
    with _edit_lock(lock):
        entries = _read(lock)
        selected: set[PinKey] = set()
        for clause in clauses:
            key = _key(module, experiment.name, clause)
            selected.add(key)
            previous = entries.get(key)
            digest = _file_digest(file, clause)
            reader = _reader(file, clause)
            pin = ContentPin(algorithm=PIN_ALGORITHM, digest=digest)
            path, dependency = _written(clause)
            inline = _inline_pin(clause)
            if inline is not None:
                check_pin(
                    Path(path),
                    inline,
                    digest,
                    origin=str(file),
                    line=clause.line,
                    column=clause.col,
                )
            if (
                previous is not None
                and not update
                and (
                    (previous.path, previous.dependency) != (path, dependency)
                    or previous.pin != pin
                    or previous.reader != reader
                )
            ):
                raise _error(
                    file,
                    clause,
                    f"{_shown(path, dependency)} changed since it was locked; "
                    f"run {update_command(file, experiment.name)} to accept the change",
                )
            entries[key] = LockedInput(
                module=module,
                experiment=experiment.name,
                role="data" if isinstance(clause, ExperimentData) else "reference",
                name=key[3],
                path=path,
                dependency=dependency,
                reader=reader,
                pin=pin,
            )
        modules: set[str] = set()
        for relation in () if reference_only else relations:
            key = _relation_key(relation)
            selected.add(key)
            modules.add(key[0])
            previous = entries.get(key)
            digest = _relation_digest(relation)
            reader = _relation_reader(relation)
            pin = ContentPin(algorithm=PIN_ALGORITHM, digest=digest)
            if (
                previous is not None
                and not update
                and (
                    previous.path != relation.path
                    or previous.pin != pin
                    or previous.reader != reader
                )
            ):
                raise _relation_error(
                    relation,
                    f"{relation.path}, read by relation {relation.name!r}, changed "
                    f"since it was locked; run "
                    f"{update_command(file, experiment.name)} to accept the change",
                )
            entries[key] = LockedInput(
                module=key[0],
                experiment="",
                role="relation",
                name=relation.name,
                path=relation.path,
                reader=reader,
                pin=pin,
            )
        if update and not reference_only:
            entries = {
                key: value
                for key, value in entries.items()
                if key in selected
                or (
                    key[:2] != (module, experiment.name)
                    and not (key[2] == "relation" and key[0] in modules)
                )
            }
        _write(lock, entries)
    return lock
