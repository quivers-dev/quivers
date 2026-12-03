"""``qvr cache``: inspect and manage a project's persistent cache.

The cache ([`ArtifactStore`][quivers.incremental.store.ArtifactStore]) lives
in ``.qvr/cache`` at the project root, or in ``$QVR_CACHE_DIR``, or in the
directory ``--dir`` names. It holds checked modules and query results, cached
fits, and cached runs, each addressed by the digest of what determines it.

Subcommands:

- ``info``: the directory, the limit, and the size of each namespace;
- ``list [--namespace NS]``: every entry, most recently used first;
- ``clear [--namespace NS]``: delete entries;
- ``prune [--max-size SIZE] [--older-than AGE]``: evict entries unused for
  ``AGE`` and then the least recently used until the cache fits ``SIZE``
  (its limit by default);
- ``limit [SIZE]``: show the limit, or set it and evict down to it.

Sizes take a ``K``, ``M``, or ``G`` suffix (powers of 1024); ages take ``s``,
``m``, ``h``, or ``d``.
"""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path
import re
import sys

from quivers.incremental.store import ArtifactStore, StoreEntry, StoreError

_SIZE = re.compile(r"(\d+)\s*([KMG]?)B?", re.IGNORECASE)
_AGE = re.compile(r"(\d+(?:\.\d+)?)\s*([smhd])", re.IGNORECASE)
_SIZE_UNITS = {"": 1, "K": 1024, "M": 1024**2, "G": 1024**3}
_AGE_UNITS = {"s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}


def parse_size(text: str) -> int:
    """Read a byte size.

    Parameters
    ----------
    text : str
        A number of bytes with an optional ``K``, ``M``, or ``G`` suffix.

    Returns
    -------
    int
        The size in bytes.

    Raises
    ------
    ValueError
        If the text is not a size, or the size is zero.
    """
    match = _SIZE.fullmatch(text.strip())
    if match is None:
        raise ValueError(f"not a size: {text!r} (write e.g. 512M or 2G)")
    size = int(match.group(1)) * _SIZE_UNITS[match.group(2).upper()]
    if size <= 0:
        raise ValueError("a cache size must be positive")
    return size


def parse_age(text: str) -> float:
    """Read an age.

    Parameters
    ----------
    text : str
        A number with an ``s``, ``m``, ``h``, or ``d`` suffix.

    Returns
    -------
    float
        The age in seconds.

    Raises
    ------
    ValueError
        If the text is not an age.
    """
    match = _AGE.fullmatch(text.strip())
    if match is None:
        raise ValueError(f"not an age: {text!r} (write e.g. 30m or 7d)")
    return float(match.group(1)) * _AGE_UNITS[match.group(2).lower()]


def _human(size: int) -> str:
    """Render a byte size.

    Parameters
    ----------
    size : int
        Bytes.

    Returns
    -------
    str
        The size in the largest unit that keeps it at least 1.
    """
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024 or unit == "GiB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} GiB"


def _entry_line(entry: StoreEntry) -> str:
    """Render one entry.

    Parameters
    ----------
    entry : StoreEntry
        The entry.

    Returns
    -------
    str
        Its namespace, key prefix, size, last use, and label.
    """
    used = datetime.datetime.fromtimestamp(entry.accessed).isoformat(timespec="seconds")
    return f"{entry.namespace:<12} {entry.key[:16]}  {_human(entry.size):>10}  {used}  {entry.label}"


def _store(args: argparse.Namespace) -> ArtifactStore:
    """The store the arguments select.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments, with an optional ``dir``.

    Returns
    -------
    ArtifactStore
        The store in ``--dir``, else the project's.

    Raises
    ------
    StoreError
        If no directory is given and no project root is found.
    """
    directory = getattr(args, "dir", None)
    if directory:
        return ArtifactStore(Path(str(directory)))
    return ArtifactStore.for_project()


def main(args: argparse.Namespace) -> int:
    """Run ``qvr cache`` on parsed arguments.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments: the action and its options.

    Returns
    -------
    int
        0 on success, 1 when the store refuses the request, 2 on a usage
        error.
    """
    action = str(getattr(args, "cache_cmd", "info") or "info")
    json_output = bool(getattr(args, "json", False))
    try:
        store = _store(args)
        if action == "info":
            usage = store.usage()
            if json_output:
                sys.stdout.write(
                    json.dumps(json.loads(usage.model_dump_json()), indent=2) + "\n"
                )
                return 0
            sys.stdout.write(
                f"{usage.root}\n  {usage.entries} entries, {_human(usage.size)} "
                f"of {_human(usage.max_bytes)}\n"
            )
            for item in usage.namespaces:
                sys.stdout.write(
                    f"  {item.namespace:<12} {item.entries:>6} entries  {_human(item.size):>10}\n"
                )
            return 0
        namespace = getattr(args, "namespace", None)
        if action == "list":
            entries = store.entries(namespace)
            if json_output:
                sys.stdout.write(
                    json.dumps(
                        [json.loads(entry.model_dump_json()) for entry in entries],
                        indent=2,
                    )
                    + "\n"
                )
            else:
                for entry in entries:
                    sys.stdout.write(_entry_line(entry) + "\n")
            return 0
        if action == "clear":
            removed = store.clear(namespace)
            sys.stdout.write(f"removed {removed} entries\n")
            return 0
        if action == "prune":
            size = getattr(args, "max_size", None)
            age = getattr(args, "older_than", None)
            evicted = store.prune(
                max_bytes=None if size is None else parse_size(str(size)),
                older_than=None if age is None else parse_age(str(age)),
            )
            sys.stdout.write(
                f"evicted {len(evicted)} entries, {_human(sum(entry.size for entry in evicted))}\n"
            )
            return 0
        if action == "limit":
            size = getattr(args, "size", None)
            if size is None:
                sys.stdout.write(
                    f"{store.max_bytes} bytes ({_human(store.max_bytes)})\n"
                )
                return 0
            evicted = store.set_max_bytes(parse_size(str(size)))
            sys.stdout.write(
                f"limit {_human(store.max_bytes)}; evicted {len(evicted)} entries\n"
            )
            return 0
    except (StoreError, ValueError) as error:
        sys.stderr.write(f"qvr cache: {error}\n")
        return 1
    sys.stderr.write(f"qvr cache: unknown action {action!r}\n")
    return 2


__all__: list[str] = []
