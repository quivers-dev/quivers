"""Data files of an experiment: pinned content hashes and readers.

A data clause names a file. Its reader and resolved content pin enter the
experiment's hash. Reading verifies the file against the pin, then decodes it
with the reader registered for its suffix. JSON and CSV readers are built in.
"""

from __future__ import annotations

from collections.abc import Callable
import csv
import io
import json
from pathlib import Path
import re
from typing import cast

from quivers.dsl.ast_nodes.experiments import ContentPin
from quivers.experiments._data_sources import CHECKED_READERS, CheckedDataReader
from quivers.experiments.errors import ExperimentError
from quivers.qiec.content_hash import content_digest
from quivers.qiec.serialization import JsonValue

PIN_ALGORITHM = "blake3"
"""The hash algorithm a data pin names: BLAKE3, the digest every content
identity of the language is built from."""

type DataReader = Callable[[bytes], JsonValue]
"""Reads a data file's bytes as a JSON-shaped value."""

_READERS: dict[str, DataReader] = {}
_INTEGER = re.compile(r"-?[0-9]+")


def file_digest(data: bytes) -> str:
    """The digest a data pin records for a file's bytes.

    Parameters
    ----------
    data : bytes
        The file's content.

    Returns
    -------
    str
        Its 64-character lowercase hexadecimal BLAKE3 digest.
    """
    return content_digest(data)


def render_pin(digest: str) -> str:
    """The pin to write for a digest.

    Parameters
    ----------
    digest : str
        A BLAKE3 digest.

    Returns
    -------
    str
        ``@blake3:<digest>``.
    """
    return ContentPin(algorithm=PIN_ALGORITHM, digest=digest).render()


def register_reader(suffix: str, reader: DataReader) -> None:
    """Teach experiments to read data files with another suffix.

    Parameters
    ----------
    suffix : str
        The file suffix, such as ``".parquet"``.
    reader : DataReader
        Reads a file's bytes as a JSON-shaped value (numbers, strings,
        Booleans, lists, and string-keyed objects).

    Raises
    ------
    ValueError
        If a reader for the suffix is already registered.
    """
    if suffix in _READERS or suffix in CHECKED_READERS:
        raise ValueError(f"a data reader for {suffix!r} is already registered")
    _READERS[suffix] = reader


def data_reader_key(path: Path) -> str:
    """Identify the data reader selected by the longest registered suffix."""
    return max(
        (
            suffix
            for suffix in (*_READERS, *CHECKED_READERS)
            if path.name.endswith(suffix)
        ),
        key=len,
        default=path.suffix,
    )


def checked_data_reader(path: Path) -> CheckedDataReader | None:
    """The checked reader selected for a typed data file, if any."""
    return CHECKED_READERS.get(data_reader_key(path))


def _read_json(data: bytes) -> JsonValue:
    """Read a JSON file.

    Parameters
    ----------
    data : bytes
        The file.

    Returns
    -------
    JsonValue
        The parsed value.
    """
    return cast(JsonValue, json.loads(data.decode("utf-8")))


def _cell(text: str) -> JsonValue:
    if _INTEGER.fullmatch(text):
        return int(text)
    try:
        return float(text)
    except ValueError:
        return text


def _read_csv(data: bytes) -> JsonValue:
    """Read a CSV file with a header row.

    Parameters
    ----------
    data : bytes
        The file.

    Returns
    -------
    JsonValue
        One list per column, keyed by its header; a file with one column is
        that column's list. A cell that reads as an integer or a float is
        that number; every other cell is a string.

    Raises
    ------
    ValueError
        If the file has no header or a row has another number of cells.
    """
    rows = list(csv.reader(io.StringIO(data.decode("utf-8"))))
    if not rows:
        raise ValueError("a CSV data file needs a header row")
    header, body = rows[0], rows[1:]
    for number, row in enumerate(body, start=2):
        if len(row) != len(header):
            raise ValueError(
                f"row {number} has {len(row)} cells and the header has {len(header)}"
            )
    columns: dict[str, JsonValue] = {
        name: [_cell(row[index]) for row in body] for index, name in enumerate(header)
    }
    if len(header) == 1:
        return columns[header[0]]
    return columns


register_reader(".json", _read_json)
register_reader(".csv", _read_csv)


def read_pinned(
    path: Path,
    pin: ContentPin | None,
    *,
    origin: str,
    line: int,
    column: int,
    remedy: str | None = None,
) -> tuple[str, JsonValue]:
    """Read a pinned data file, checking its content hash.

    Parameters
    ----------
    path : Path
        The file.
    pin : ContentPin | None
        The pin written in the experiment.
    origin : str
        The experiment's file, for the refusal's location.
    line : int
        The clause's line.
    column : int
        The clause's column.
    remedy : str or None
        How to accept an intentional digest change.

    Returns
    -------
    tuple[str, JsonValue]
        The file's digest and its value.

    Raises
    ------
    ExperimentError
        With code ``experiment-data-pin`` if the clause pins nothing, pins
        another algorithm, or pins a digest the file does not have (the
        message gives the pin to write); ``experiment-data-read`` if the
        file cannot be read or no reader knows its suffix.
    """
    digest, data = read_pinned_bytes(
        path, pin, origin=origin, line=line, column=column, remedy=remedy
    )
    return digest, decode_data(
        data,
        data_reader_key(path),
        shown=str(path),
        origin=origin,
        line=line,
        column=column,
    )


def decode_data(
    data: bytes, reader: str, *, shown: str, origin: str, line: int, column: int
) -> JsonValue:
    """Decode data content with the JSON-shaped reader of a suffix.

    Parameters
    ----------
    data : bytes
        The content.
    reader : str
        The suffix whose registered reader decodes it.
    shown : str
        The data's source as the refusal names it.
    origin : str
        The experiment's file, for the refusal's location.
    line : int
        The clause's line.
    column : int
        The clause's column.

    Returns
    -------
    JsonValue
        The decoded value.

    Raises
    ------
    ExperimentError
        With code ``experiment-data-read`` if no reader is registered for
        the suffix or the content does not decode.
    """
    decode = _READERS.get(reader)
    if decode is None:
        raise ExperimentError(
            "experiment-data-read",
            f"no data reader for {shown}; readers exist for "
            + ", ".join(sorted(_READERS)),
            file=origin,
            line=line,
            column=column,
        )
    try:
        return decode(data)
    except (ValueError, UnicodeDecodeError) as error:
        raise ExperimentError(
            "experiment-data-read",
            f"data {shown} does not read: {error}",
            file=origin,
            line=line,
            column=column,
        ) from error


def read_pinned_bytes(
    path: Path,
    pin: ContentPin | None,
    *,
    origin: str,
    line: int,
    column: int,
    remedy: str | None = None,
) -> tuple[str, bytes]:
    """Read the exact bytes of a data file and verify their content pin."""
    try:
        data = path.read_bytes()
    except OSError as error:
        raise ExperimentError(
            "experiment-data-read",
            f"cannot read data file {path}: {error.strerror or error}",
            file=origin,
            line=line,
            column=column,
        ) from error
    digest = file_digest(data)
    check_pin(path, pin, digest, origin=origin, line=line, column=column, remedy=remedy)
    return digest, data


def check_pin(
    path: Path,
    pin: ContentPin | None,
    digest: str,
    *,
    origin: str,
    line: int,
    column: int,
    remedy: str | None = None,
) -> None:
    """Refuse a file whose digest is not the one pinned.

    Parameters
    ----------
    path : Path
        The file.
    pin : ContentPin | None
        The pin written in the experiment.
    digest : str
        The file's BLAKE3 digest.
    origin : str
        The experiment's file.
    line : int
        The clause's line.
    column : int
        The clause's column.
    remedy : str or None
        How to accept an intentional digest change.

    Raises
    ------
    ExperimentError
        With code ``experiment-data-pin`` when the pin is missing, names
        another algorithm, or differs from the digest.
    """
    if pin is None:
        raise ExperimentError(
            "experiment-data-pin",
            f"{path.name} is not pinned, so the experiment's hash would not "
            f"cover its content; write {render_pin(digest)} after the path",
            file=origin,
            line=line,
            column=column,
        )
    if pin.algorithm != PIN_ALGORITHM:
        raise ExperimentError(
            "experiment-data-pin",
            f"{path.name} is pinned with {pin.algorithm}, and pins are "
            f"{PIN_ALGORITHM} digests; write {render_pin(digest)}",
            file=origin,
            line=line,
            column=column,
        )
    if pin.digest != digest:
        action = remedy or f"pin the new content with {render_pin(digest)}"
        raise ExperimentError(
            "experiment-data-pin",
            f"{path.name} has content hash {PIN_ALGORITHM}:{digest}, not the "
            f"pinned {PIN_ALGORITHM}:{pin.digest}; if this change is intended, {action}",
            file=origin,
            line=line,
            column=column,
        )


__all__ = [
    "DataReader",
    "PIN_ALGORITHM",
    "check_pin",
    "decode_data",
    "file_digest",
    "read_pinned",
    "register_reader",
    "render_pin",
]
