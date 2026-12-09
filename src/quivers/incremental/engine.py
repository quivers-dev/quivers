"""The identity of the engine that computes cached artifacts.

A cached artifact is reused only by the engine that computed it:
[`engine_identity`][quivers.incremental.engine.engine_identity] digests the
quivers version, the kernel ABI, the content-hash format, the grammar
revision, a fingerprint of the installed quivers sources, the torch and
Python versions, and the platform, and every cache key that depends on the
engine includes it.
"""

from __future__ import annotations

import functools
import platform
from pathlib import Path

import torch

from quivers import __version__
from quivers._grammar_manifest import GRAMMAR_ASSETS
from quivers.qiec.content_hash import CONTENT_HASH_FORMAT, tagged_digest
from quivers.qiec.identifiers import QIEC_ABI


_SOURCE_SUFFIXES = frozenset({".py", ".qvr", ".json", ".scm", ".so", ".jl", ".stan"})


@functools.cache
def source_fingerprint() -> str:
    """A digest of the installed quivers sources, read once per process.

    A released version names its sources, but a working checkout keeps
    one version across edits; the fingerprint digests each source file's
    path, size, and modification time, so an edited compiler, standard
    library, or meta-phase library misses every artifact the old one
    computed. A file touched without change misses too, which costs a
    recomputation and is never wrong.

    Returns
    -------
    str
        The digest.
    """
    root = Path(__file__).resolve().parents[1]
    entries = []
    for path in sorted(root.rglob("*")):
        if path.suffix not in _SOURCE_SUFFIXES or "__pycache__" in path.parts:
            continue
        status = path.stat()
        entries.append(
            [path.relative_to(root).as_posix(), status.st_size, status.st_mtime_ns]
        )
    return tagged_digest("engine-sources", entries)


def engine_identity() -> str:
    """The digest of the engine that computes cached artifacts.

    Returns
    -------
    str
        The digest of the quivers version, the kernel ABI, the evaluator
        revision, the content-hash format, the grammar revision, the source
        fingerprint (`source_fingerprint`), the torch version, the Python implementation and version, and
        the operating system and machine. An artifact computed under any
        other engine is not reused, since checked modules and floating-point
        results may differ.
    """
    return tagged_digest(
        "engine",
        {
            "quivers": __version__,
            "qiec_abi": QIEC_ABI,
            "qiec_evaluator": "finite-torch-row-reduction/v2",
            "content_hash": CONTENT_HASH_FORMAT,
            "grammar": GRAMMAR_ASSETS["HEAD"].compiled_inputs_sha256,
            "sources": source_fingerprint(),
            "torch": torch.__version__,
            "python": f"{platform.python_implementation()} {platform.python_version()}",
            "system": platform.system(),
            "machine": platform.machine(),
        },
    )


__all__ = ["engine_identity", "source_fingerprint"]
