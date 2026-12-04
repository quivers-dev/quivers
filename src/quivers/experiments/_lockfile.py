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
    ExperimentReference,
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
    """The file and content pin for one experiment clause."""

    module: str
    experiment: str
    role: Literal["data", "reference"]
    name: str
    path: str
    reader: str
    pin: ContentPin

    @property
    def key(self) -> PinKey:
        """Identify a clause independently of its declared path."""
        return self.module, self.experiment, self.role, self.name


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


def _reader(file: str | Path, clause: Clause) -> str:
    if isinstance(clause, ExperimentReference):
        return "reference-json"
    return data_reader_key((Path(file).resolve().parent / clause.path).resolve())


def resolve_pin(
    file: str | Path,
    experiment: str,
    clause: Clause,
    *,
    locked: bool = False,
    digest: str | None = None,
) -> ContentPin:
    """Resolve an inline or lockfile pin, or hash an unlocked local input."""
    lock, module = _location(file)
    entry = _read(lock).get(_key(module, experiment, clause))
    if entry is not None:
        if entry.path != clause.path:
            raise _error(
                file,
                clause,
                f"{clause.path} replaces {entry.path} in {LOCK_NAME}; "
                f"run {update_command(file, experiment)} to accept the change",
            )
        if entry.reader != _reader(file, clause):
            raise _error(
                file,
                clause,
                f"the reader for {clause.path} changed since it was locked; "
                f"run {update_command(file, experiment)} to accept the change",
            )
        if clause.pin is not None and clause.pin != entry.pin:
            raise _error(
                file, clause, f"inline and lockfile pins disagree for {clause.path}"
            )
        return entry.pin
    if clause.pin is not None:
        return clause.pin
    if locked:
        raise _error(
            file,
            clause,
            f"{clause.path} is not pinned; run qvr experiment lock "
            f"{quote(f'{file}:{experiment}')}",
        )
    if digest is None:
        digest = _file_digest(file, clause)
    return ContentPin(algorithm=PIN_ALGORITHM, digest=digest)


def _file_digest(file: str | Path, clause: Clause) -> str:
    path = Path(file).resolve().parent / clause.path
    try:
        return file_digest(path.read_bytes())
    except OSError as error:
        raise ExperimentError(
            "experiment-data-read",
            f"cannot read {clause.path}: {error.strerror or error}",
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
) -> Path:
    """Lock the selected experiment's file clauses without evaluating it."""
    lock, module = _location(file)
    clauses: tuple[Clause, ...] = () if reference_only else experiment.data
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
            if clause.pin is not None:
                check_pin(
                    Path(clause.path),
                    clause.pin,
                    digest,
                    origin=str(file),
                    line=clause.line,
                    column=clause.col,
                )
            if (
                previous is not None
                and not update
                and (
                    previous.path != clause.path
                    or previous.pin != pin
                    or previous.reader != reader
                )
            ):
                raise _error(
                    file,
                    clause,
                    f"{clause.path} changed since it was locked; "
                    f"run {update_command(file, experiment.name)} to accept the change",
                )
            entries[key] = LockedInput(
                module=module,
                experiment=experiment.name,
                role="data" if isinstance(clause, ExperimentData) else "reference",
                name=key[3],
                path=clause.path,
                reader=reader,
                pin=pin,
            )
        if update and not reference_only:
            entries = {
                key: value
                for key, value in entries.items()
                if key[:2] != (module, experiment.name) or key in selected
            }
        _write(lock, entries)
    return lock
