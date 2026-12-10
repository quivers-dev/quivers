"""Data dependencies: pinning the data a package ships beside its code.

A manifest's ``[data]`` table names data the package depends on (see
`quivers.packages.manifest`). `pin_data` reads one entry and returns the pin
``qvr lock`` writes; `check_data` reads it again and refuses content that
moved under its pin; `read_data` returns the verified bytes to a caller.

Both kinds of data reuse the pinning experiments do (`quivers.experiments`):

* a file is pinned by the BLAKE3 digest of its bytes, the digest an
  experiment's ``@blake3:`` data pin records (`file_digest`);
* a Layers collection is read from a Lairs dataset directory into a portable
  `LayersSnapshot`, either at its complete dataset pin (which Lairs verifies
  record by record) or at a full repository commit, and pinned by the
  snapshot's BLAKE3 digest. That digest covers every record, the commit
  they were read at, and the lexicon tree that validated them, so a
  re-pull that changed upstream records, or an upgrade of the Layers
  lexicons, is refused until the package is locked again.

Reading a Layers collection needs the optional Lairs dependency
(``quivers[layers]``); a file never does.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from quivers.layers import SNAPSHOT_SUFFIX, LayersSnapshot, LayersSnapshotError
from quivers.layers.snapshot import pinned_corpus
from quivers.packages.lockfile import LockedData
from quivers.packages.manifest import DataSpec, FileData, LayersData
from quivers.qiec.content_hash import content_digest as file_digest

type DataErrorCode = Literal[
    "package-data-unreadable",
    "package-data-mismatch",
]
"""The codes a data refusal carries."""

PIN_ALGORITHM = "blake3"
"""The digest a data pin records, the one an experiment's data pin names.

`quivers.experiments.data` imports the package layer, so this module takes
the digest from `quivers.qiec.content_hash` (as ``file_digest`` does there)
rather than importing experiments at load time.
"""


class DataError(ValueError):
    """Data that cannot be read, or whose content differs from its pin.

    Parameters
    ----------
    code : DataErrorCode
        The stable code.
    message : str
        What is wrong, naming the data.
    """

    def __init__(self, code: DataErrorCode, message: str) -> None:
        self.code: DataErrorCode = code
        self.message = message
        super().__init__(f"error[{code}]: {message}")


def _read_file(name: str, path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError as error:
        raise DataError(
            "package-data-unreadable",
            f"data {name}: cannot read {path}: {error.strerror or error}",
        ) from error


def _snapshot(name: str, source: LayersData, directory: Path) -> LayersSnapshot:
    path = directory / source.path
    if not path.is_dir():
        raise DataError(
            "package-data-unreadable",
            f"data {name}: {path} is not a Lairs dataset directory; pull "
            f"{source.uri} into it with `lairs pull`",
        )

    try:
        if source.revision:
            snapshot = LayersSnapshot.from_repository(path, revision=source.revision)
        else:
            corpus = pinned_corpus(path)
            if corpus is not None and corpus != source.uri:
                raise DataError(
                    "package-data-unreadable",
                    f"data {name}: {path} pins the dataset of {corpus}, "
                    f"not {source.uri}",
                )

            snapshot = LayersSnapshot.from_repository(path)
    except DataError:
        raise
    except (LayersSnapshotError, OSError, RuntimeError, ValueError) as error:
        raise DataError("package-data-unreadable", f"data {name}: {error}") from error

    if source.uri not in snapshot.records:
        raise DataError(
            "package-data-unreadable",
            f"data {name}: the snapshot of {path} has no record {source.uri}",
        )

    return snapshot


def pin_data(spec: DataSpec, directory: Path) -> LockedData:
    """Read a data dependency and pin its content.

    Parameters
    ----------
    spec : DataSpec
        The manifest's entry.
    directory : Path
        The directory of the package that declares it.

    Returns
    -------
    LockedData
        The pin ``qvr lock`` writes.

    Raises
    ------
    DataError
        With code ``package-data-unreadable`` if the file or the Lairs
        dataset cannot be read, the dataset's pin does not verify or names
        another collection, or the snapshot lacks the collection's record.
    """
    source = spec.source
    if isinstance(source, FileData):
        data = _read_file(spec.name, directory / source.path)
        return LockedData(
            name=spec.name,
            source="file",
            location=source.path,
            blake3=file_digest(data),
        )

    assert isinstance(source, LayersData)
    return _layers_pin(spec.name, source, _snapshot(spec.name, source, directory))


def _layers_pin(name: str, source: LayersData, snapshot: LayersSnapshot) -> LockedData:
    return LockedData(
        name=name,
        source="layers",
        location=source.path,
        blake3=snapshot.digest,
        uri=source.uri,
        revision=snapshot.revision or "",
        schema=snapshot.schema,
        records=len(snapshot.records),
    )


def content_name(spec: DataSpec) -> str:
    """The file name a data dependency's content reads as.

    A reader of the content (an experiment's data reader, for instance) is
    chosen by this name's suffix, as it is for a file beside a module.

    Parameters
    ----------
    spec : DataSpec
        The manifest's entry.

    Returns
    -------
    str
        A file's own name, or ``<name>.layers.json`` for a Layers
        collection, whose content is its portable snapshot.
    """
    source = spec.source
    if isinstance(source, FileData):
        return Path(source.path).name

    assert isinstance(source, LayersData)
    return f"{spec.name}{SNAPSHOT_SUFFIX}"


def stale_data(
    specs: tuple[DataSpec, ...], pins: tuple[LockedData, ...], owner: str
) -> list[str]:
    """How a package's ``[data]`` table has moved away from its pins.

    Parameters
    ----------
    specs : tuple[DataSpec, ...]
        The manifest's entries.
    pins : tuple[LockedData, ...]
        The lockfile's pins for the same package.
    owner : str
        The package's name, for the messages.

    Returns
    -------
    list[str]
        One phrase per difference; empty when every entry has its pin.
    """
    stale: list[str] = []
    by_name = {pin.name: pin for pin in pins}
    for spec in specs:
        pin = by_name.pop(spec.name, None)
        if pin is None:
            stale.append(f"data {spec.name} of {owner} is new")
            continue

        source = spec.source
        if isinstance(source, FileData):
            current = ("file", source.path, "")
            recorded = (pin.source, pin.location, pin.uri)
        else:
            assert isinstance(source, LayersData)
            current = ("layers", source.path, source.uri)
            recorded = (pin.source, pin.location, pin.uri)
            if source.revision and source.revision != pin.revision:
                stale.append(
                    f"data {spec.name} of {owner} names revision "
                    f"{source.revision[:12]}, but the lockfile read "
                    f"{pin.revision[:12] or 'the dataset pin'}"
                )
                continue

        if current != recorded:
            stale.append(f"data {spec.name} of {owner} names another source")

    stale.extend(f"data {name} of {owner} is no longer declared" for name in by_name)
    return stale


def _mismatch(pin: LockedData, fresh: LockedData, owner: str) -> DataError:
    details: list[str] = []
    if pin.source == "layers":
        if fresh.schema != pin.schema:
            details.append(
                f"the installed Layers lexicon tree is {fresh.schema[:16]}, not "
                f"{pin.schema[:16]}"
            )

        if fresh.revision != pin.revision:
            details.append(
                f"the records were read at {fresh.revision[:12] or 'no commit'}, "
                f"not {pin.revision[:12] or 'no commit'}"
            )

        if fresh.records != pin.records:
            details.append(f"it holds {fresh.records} records, not {pin.records}")

    return DataError(
        "package-data-mismatch",
        f"qvr.lock pins data {pin.name} of {owner} ({pin.location}) at "
        f"{PIN_ALGORITHM}:{pin.blake3[:16]}, but its content has "
        f"{PIN_ALGORITHM}:{fresh.blake3[:16]}"
        + (f" ({'; '.join(details)})" if details else "")
        + "; if the change is intended, run `qvr lock` to pin it",
    )


def check_data(pin: LockedData, spec: DataSpec, directory: Path, owner: str) -> None:
    """Refuse a data dependency whose content differs from its pin.

    Parameters
    ----------
    pin : LockedData
        The lockfile's pin.
    spec : DataSpec
        The manifest's entry of the same name.
    directory : Path
        The directory of the package that declares it.
    owner : str
        The package's name, for the message.

    Raises
    ------
    DataError
        With code ``package-data-unreadable`` if the data cannot be read, or
        ``package-data-mismatch`` if its digest differs from the pin.
    """
    fresh = pin_data(spec, directory)
    if fresh.blake3 != pin.blake3:
        raise _mismatch(pin, fresh, owner)


def read_data(pin: LockedData, spec: DataSpec, directory: Path, owner: str) -> bytes:
    """Read a data dependency's content, verified against its pin.

    Parameters
    ----------
    pin : LockedData
        The lockfile's pin.
    spec : DataSpec
        The manifest's entry of the same name.
    directory : Path
        The directory of the package that declares it.
    owner : str
        The package's name, for the message.

    Returns
    -------
    bytes
        The bytes whose BLAKE3 digest is the pin: a file's content, or a
        Layers collection's portable snapshot, which
        ``LayersSnapshot.from_bytes(content, digest=pin.blake3)`` opens and
        an experiment's ``.layers.json`` reader decodes.

    Raises
    ------
    DataError
        As `check_data`.
    """
    source = spec.source
    if isinstance(source, FileData):
        data = _read_file(spec.name, directory / source.path)
        if file_digest(data) != pin.blake3:
            raise _mismatch(pin, pin.with_(blake3=file_digest(data)), owner)

        return data

    assert isinstance(source, LayersData)
    snapshot = _snapshot(spec.name, source, directory)
    if snapshot.digest != pin.blake3:
        raise _mismatch(pin, _layers_pin(spec.name, source, snapshot), owner)

    return snapshot.to_bytes()


__all__ = [
    "DataError",
    "DataErrorCode",
    "check_data",
    "content_name",
    "pin_data",
    "read_data",
    "stale_data",
]
