"""The identity of the engine that computes cached artifacts.

A cached artifact is reused only by the engine that computed it:
[`engine_identity`][quivers.incremental.engine.engine_identity] digests the
quivers version, the kernel ABI, the content-hash format, the grammar
revision, the content of the installed quivers package, the numerical
backends the engine can load (torch, NumPy, and ArcWeight's version and
build, or its absence), the Python version, and the platform, and every
cache key that depends on the engine includes it.
"""

from __future__ import annotations

import functools
import platform
from pathlib import Path

import numpy
import torch

from quivers import __version__
from quivers._grammar_manifest import GRAMMAR_ASSETS
from quivers.core.relations.engine.arcweight_backend import arcweight_module
from quivers.qiec.content_hash import (
    CONTENT_HASH_FORMAT,
    CoreJson,
    content_digest,
    tagged_digest,
)
from quivers.qiec.identifiers import QIEC_ABI
from quivers.qiec.serialization import QIEC_WIRE_FORMAT


_SOURCE_ROOT = Path(__file__).resolve().parents[1]
"""The directory holding the installed `quivers` package."""


@functools.cache
def _file_digest(path: Path, size: int, mtime_ns: int) -> str:
    """The content digest of a file, read once per process per file state.

    The size and modification time key the cache only: a file touched
    without change is read again and keeps its digest, and an edit that
    keeps both is still seen by a later process.

    Parameters
    ----------
    path : Path
        The file.
    size : int
        Its size in bytes when it was listed.
    mtime_ns : int
        Its modification time in nanoseconds when it was listed.

    Returns
    -------
    str
        The content digest of the file's bytes.
    """
    return content_digest(path.read_bytes())


def _package_files(root: Path) -> list[Path]:
    """The files of an installed package, in path order.

    A package's files are its modules and its package data: every file
    under its directory except hidden entries (a file or directory whose
    name begins with a dot) and the import system's bytecode caches
    (``__pycache__``), which are derived from the modules. Hidden entries
    are where filesystems keep their own metadata (the AppleDouble ``._*``
    files of a non-Apple volume, ``.DS_Store``), so a stray file never
    enters the set.

    Parameters
    ----------
    root : Path
        The package directory.

    Returns
    -------
    list[Path]
        The files, sorted by their path relative to ``root``.
    """
    files: list[Path] = []
    for directory, subdirectories, names in root.walk():
        subdirectories[:] = [
            name
            for name in subdirectories
            if not name.startswith(".") and name != "__pycache__"
        ]
        files.extend(
            directory / name
            for name in names
            if not name.startswith(".") and (directory / name).is_file()
        )
    return sorted(files, key=lambda path: path.relative_to(root).as_posix())


def _tree_digest(kind: str, root: Path, *, cache_files: bool = False) -> str:
    """The digest of an installed package's files, by content.

    Parameters
    ----------
    kind : str
        What the package is, digested with it.
    root : Path
        The package directory.
    cache_files : bool
        Reuse per-file digests for repeated backend lookups. The source
        tree already has a single process cache. A fresh fingerprint must
        read the bytes even when two writes share a filesystem clock tick.

    Returns
    -------
    str
        The digest of each of the package's files (`_package_files`): its
        path relative to ``root`` and the content digest of its bytes, in
        path order.
    """
    entries = []
    for path in _package_files(root):
        if cache_files:
            status = path.stat()
            digest = _file_digest(path, status.st_size, status.st_mtime_ns)
        else:
            digest = content_digest(path.read_bytes())
        entries.append([path.relative_to(root).as_posix(), digest])
    return tagged_digest(kind, entries)


@functools.cache
def source_fingerprint() -> str:
    """A digest of the installed quivers sources, read once per process.

    A released version names its sources, but a working checkout keeps
    one version across edits; the fingerprint digests the path and content
    of each of the package's files (its modules and package data, not the
    hidden files a filesystem adds), so an edited compiler, standard
    library, meta-phase library, or transpiler runtime misses every
    artifact the old one computed, and a file touched without change keeps
    every artifact.

    Returns
    -------
    str
        The digest.
    """
    return _tree_digest("engine-sources", _SOURCE_ROOT)


def backend_identities() -> dict[str, str]:
    """The identity of each numerical backend the engine can load.

    The identity names the ArcWeight build selected by the relation
    engine's `arcweight_module` loader.

    Returns
    -------
    dict[str, str]
        The torch and NumPy versions, and for ``"arcweight"`` the
        package's version and the digest of its installed files, or
        ``"absent"`` when it cannot be imported.

    Raises
    ------
    RuntimeError
        If the imported `arcweight` module has no file to identify its
        build by.
    """
    module = arcweight_module()
    if module is None:
        arcweight = "absent"
    else:
        location = module.__file__
        if location is None:
            raise RuntimeError(
                f"the arcweight module {module!r} has no file to identify its build by"
            )
        build = _tree_digest(
            "engine-backend", Path(location).resolve().parent, cache_files=True
        )
        arcweight = f"{module.__version__}+{build}"
    return {
        "torch": torch.__version__,
        "numpy": numpy.__version__,
        "arcweight": arcweight,
    }


def engine_identity() -> str:
    """The digest of the engine that computes cached artifacts.

    Returns
    -------
    str
        The digest of the quivers version, the kernel ABI, the evaluator
        revision, the content-hash and wire formats, the grammar revision, the
        source fingerprint (`source_fingerprint`), the numerical backends
        (`backend_identities`), the Python implementation and version, and
        the operating system and machine. An artifact computed under any
        other engine is not reused, since checked modules and floating-point
        results may differ.
    """
    backends: dict[str, CoreJson] = dict(backend_identities())
    return tagged_digest(
        "engine",
        {
            "quivers": __version__,
            "qiec_abi": QIEC_ABI,
            "qiec_evaluator": "finite-torch-row-reduction/v2",
            "content_hash": CONTENT_HASH_FORMAT,
            "wire": QIEC_WIRE_FORMAT,
            "grammar": GRAMMAR_ASSETS["HEAD"].compiled_inputs_sha256,
            "sources": source_fingerprint(),
            "backends": backends,
            "python": f"{platform.python_implementation()} {platform.python_version()}",
            "system": platform.system(),
            "machine": platform.machine(),
        },
    )


__all__ = ["backend_identities", "engine_identity", "source_fingerprint"]
