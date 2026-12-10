"""Experiment data read from the ``[data]`` table of the experiment's package.

``data NAME <- dependency "DATUM"`` gives a parameter the content of the
entry ``DATUM`` of the ``[data]`` table in the nearest ``qvr.toml`` at or above
the experiment's file. ``qvr.lock`` pins that content (`quivers.packages.data`),
so the clause carries no pin of its own: its pin is the lockfile's, and its
content is read through `Workspace.data`, which refuses content that moved
under the pin.
"""

from __future__ import annotations

from pathlib import Path

import didactic.api as dx

from quivers.dsl.ast_nodes.experiments import (
    ContentPin,
    ExperimentData,
    ExperimentDataDependency,
    ExperimentDataFile,
)
from quivers.experiments.data import PIN_ALGORITHM
from quivers.experiments.errors import ExperimentError, ExperimentErrorCode
from quivers.packages.data import content_name
from quivers.packages.lockfile import LockfileError
from quivers.packages.manifest import ManifestError, find_package_root
from quivers.packages.workspace import PackageError, Workspace

_PIN_CODES = frozenset({"package-lock-stale", "package-data-mismatch"})
"""Package refusals that concern a pin rather than readable content."""


class ResolvedDependency(dx.Model):
    """A data dependency as an experiment's clause resolves it.

    Parameters
    ----------
    location : str
        The data's location, absolute: a file, or a Lairs dataset directory.
    content : str
        The file name its content reads as, whose suffix selects the reader.
    pin : ContentPin
        The content hash ``qvr.lock`` records.
    """

    location: str
    content: str
    pin: ContentPin


def _refusal(
    error: PackageError | ManifestError | LockfileError,
    *,
    file: str,
    name: str,
    line: int,
    column: int,
) -> ExperimentError:
    code: ExperimentErrorCode = (
        "experiment-data-pin"
        if isinstance(error, PackageError) and error.code in _PIN_CODES
        else "experiment-data-read"
    )
    message = error.message if isinstance(error, PackageError) else str(error)
    return ExperimentError(
        code, f"data {name}: {message}", file=file, line=line, column=column
    )


def _workspace(
    file: str, name: str, dependency: str, line: int, column: int
) -> Workspace:
    root = find_package_root(Path(file).resolve())
    if root is None:
        raise ExperimentError(
            "experiment-data-read",
            f"data {name} reads dependency {dependency!r}, but no qvr.toml at or "
            f"above {file} declares a [data] table",
            file=file,
            line=line,
            column=column,
        )
    return Workspace(root)


def resolve_dependency(
    file: str, name: str, dependency: str, *, line: int, column: int
) -> ResolvedDependency:
    """Look up a data dependency and its pin, reading no data.

    Parameters
    ----------
    file : str
        The experiment's file.
    name : str
        The parameter the clause gives a value to.
    dependency : str
        The ``[data]`` entry the clause names.
    line : int
        The clause's line.
    column : int
        The clause's column.

    Returns
    -------
    ResolvedDependency
        The data's location, content name, and pin.

    Raises
    ------
    ExperimentError
        With code ``experiment-data-read`` if no package encloses the file,
        its manifest is malformed, or it declares no such data; with code
        ``experiment-data-pin`` if ``qvr.lock`` does not pin the entry as
        the manifest declares it.
    """
    try:
        workspace = _workspace(file, name, dependency, line, column)
        spec, pin = workspace.data_pin(dependency)
        directory = Path(workspace.sources.root_package().directory)
    except (PackageError, ManifestError, LockfileError) as error:
        raise _refusal(error, file=file, name=name, line=line, column=column) from error
    return ResolvedDependency(
        location=str((directory / pin.location).resolve()),
        content=content_name(spec),
        pin=ContentPin(algorithm=PIN_ALGORITHM, digest=pin.blake3),
    )


def content_path(file: str, item: ExperimentData) -> Path:
    """The file a data clause's content reads as, whose suffix picks its reader.

    Parameters
    ----------
    file : str
        The experiment's file.
    item : ExperimentData
        The clause.

    Returns
    -------
    Path
        The file a clause reads, resolved beside the module, or the content
        name of the package data dependency it reads.

    Raises
    ------
    ExperimentError
        As `resolve_dependency`, for a dependency clause.
    """
    source = item.source
    if isinstance(source, ExperimentDataDependency):
        return Path(
            resolve_dependency(
                file, item.name, source.name, line=item.line, column=item.col
            ).content
        )
    assert isinstance(source, ExperimentDataFile)
    return (Path(file).resolve().parent / source.path).resolve()


def dependency_content(
    file: str, name: str, dependency: str, *, line: int, column: int
) -> bytes:
    """Read a data dependency's content, verified against ``qvr.lock``.

    Parameters
    ----------
    file : str
        The experiment's file.
    name : str
        The parameter the clause gives a value to.
    dependency : str
        The ``[data]`` entry the clause names.
    line : int
        The clause's line.
    column : int
        The clause's column.

    Returns
    -------
    bytes
        The content whose BLAKE3 digest ``qvr.lock`` pins: a file's bytes,
        or a Layers collection's portable snapshot.

    Raises
    ------
    ExperimentError
        As `resolve_dependency`, and with code ``experiment-data-read`` if
        the content cannot be read or ``experiment-data-pin`` if it differs
        from its pin.
    """
    try:
        return _workspace(file, name, dependency, line, column).data(dependency)
    except (PackageError, ManifestError, LockfileError) as error:
        raise _refusal(error, file=file, name=name, line=line, column=column) from error


def dependency_files(
    file: str, name: str, dependency: str, *, line: int, column: int
) -> tuple[Path, ...]:
    """The files a data dependency's content is read from.

    Parameters
    ----------
    file : str
        The experiment's file.
    name : str
        The parameter the clause gives a value to.
    dependency : str
        The ``[data]`` entry the clause names.
    line : int
        The clause's line.
    column : int
        The clause's column.

    Returns
    -------
    tuple[Path, ...]
        The file itself, or every file of a Lairs dataset directory, in
        path order.

    Raises
    ------
    ExperimentError
        As `resolve_dependency`.
    """
    location = Path(
        resolve_dependency(file, name, dependency, line=line, column=column).location
    )
    if location.is_dir():
        return tuple(sorted(path for path in location.rglob("*") if path.is_file()))
    return (location,)


__all__: list[str] = []
