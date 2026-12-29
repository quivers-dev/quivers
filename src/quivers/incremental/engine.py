"""The identity of the engine that computes cached artifacts.

A cached artifact is reused only by the engine that computed it:
[`engine_identity`][quivers.incremental.engine.engine_identity] digests the
quivers version, the kernel ABI, the content-hash format, the grammar
revision, the content of the installed quivers package, every installed
distribution its metadata requires, directly or through another, the numerical
backends the engine can load (torch, NumPy, and ArcWeight's version and
build, or its absence), the Python version, and the platform, and every
cache key that depends on the engine includes it. The files it is read from are
recorded, so that a process whose code may differ from them uses no stored
entry (`quivers._engine_files`).

[`compiler_identity`][quivers.incremental.engine.compiler_identity] is the part
of it that parsing, checking, and migrating read: it leaves out the packages of
Quivers' extras, and ArcWeight among them.
"""

from __future__ import annotations

import functools
import json
import platform
import uuid
from importlib import metadata
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import url2pathname

import numpy
import torch
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from quivers import __version__
from quivers._grammar_manifest import GRAMMAR_ASSETS
from quivers.core.relations.engine.arcweight_backend import arcweight_module
from quivers._engine_files import distrust_engine, watch_engine_file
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

_DISTRIBUTION = "quivers"
"""The distribution whose requirements the engine runs on."""

_UNRECORDED = uuid.uuid4().hex
"""What stands for the content of a distribution installed without a record of
its files. It is this process's own, so no other process has the identity."""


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


def _tree_digest(kind: str, root: Path) -> str:
    """The digest of an installed package's files, by content.

    Parameters
    ----------
    kind : str
        What the package is, digested with it.
    root : Path
        The package directory.

    Returns
    -------
    str
        The digest of each of the package's files (`_package_files`): its
        path relative to ``root`` and the content digest of its bytes, in
        path order.
    """
    entries = []
    for path in _package_files(root):
        status = path.stat()
        watch_engine_file(path, status)
        entries.append(
            [
                path.relative_to(root).as_posix(),
                _file_digest(path, status.st_size, status.st_mtime_ns),
            ]
        )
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


def required_distributions(
    *, optional: bool = True
) -> dict[str, metadata.Distribution | None]:
    """The distributions Quivers runs on, found from what each one declares.

    A distribution is required by the metadata of the installed Quivers, or by
    that of a distribution so required. The packages of every extra of Quivers
    are included: a run may load one without importing it by name, as xarray
    loads the engine it is told to use, and one that is not installed changes
    what a run can do. Of another distribution's extras, those that a
    requirement asks for are included. A requirement whose marker excludes this
    environment is not.

    Parameters
    ----------
    optional : bool
        Whether the packages of the extras of Quivers are included.

    Returns
    -------
    dict[str, Distribution or None]
        Each distribution by its normalized name, or ``None`` for one that is
        not installed. Quivers itself is left out.
    """
    root = metadata.distribution(_DISTRIBUTION)
    extras = (root.metadata.get_all("Provides-Extra") or []) if optional else []
    found: dict[str, metadata.Distribution | None] = {}
    pending = [(_DISTRIBUTION, extra) for extra in ("", *extras)]
    reached = set(pending)
    while pending:
        name, extra = pending.pop()
        if name not in found:
            try:
                found[name] = metadata.distribution(name)
            except metadata.PackageNotFoundError:
                found[name] = None
        distribution = found[name]
        if distribution is None:
            continue
        for line in distribution.requires or ():
            requirement = Requirement(line)
            marker = requirement.marker
            if marker is not None and not marker.evaluate({"extra": extra}):
                continue
            needed = str(canonicalize_name(requirement.name))
            for wanted in ("", *requirement.extras):
                if (needed, wanted) not in reached:
                    reached.add((needed, wanted))
                    pending.append((needed, wanted))
    del found[_DISTRIBUTION]
    return found


def _record_file(distribution: metadata.Distribution) -> Path | None:
    """The file an installer recorded a distribution's files in.

    Parameters
    ----------
    distribution : Distribution
        The distribution.

    Returns
    -------
    Path or None
        The file, or ``None`` when the distribution has none.
    """
    site = Path(str(distribution.locate_file("")))
    name = canonicalize_name(distribution.name)
    for info in site.glob(f"*-{distribution.version}.dist-info"):
        written = info.name.removesuffix(f"-{distribution.version}.dist-info")
        record = info / "RECORD"
        if canonicalize_name(written) == name and record.is_file():
            return record
    return None


def _distribution_identity(distribution: metadata.Distribution) -> str:
    """The version of an installed distribution and the digest of its content.

    An installer writes a ``RECORD`` with the digest of each file it installs,
    so the digest of that record identifies a build. A distribution installed
    from a directory has no published build to compare with: the directory is
    read by content when the install is editable, since that is the code that
    runs, and the installed files are read by content otherwise.

    Parameters
    ----------
    distribution : Distribution
        The distribution.

    Returns
    -------
    str
        The version and the digest, joined by ``+``. For a distribution with no
        record of its files the second part is this process's own.
    """
    record_file = _record_file(distribution)
    if record_file is not None:
        watch_engine_file(record_file, record_file.stat())
    record = distribution.read_text("RECORD")
    origin = json.loads(distribution.read_text("direct_url.json") or "{}")
    directory = origin.get("dir_info")
    if directory is not None and directory.get("editable"):
        source = Path(url2pathname(urlsplit(origin["url"]).path))
        content = _tree_digest("engine-dependency", source)
    elif record is None:
        content = _UNRECORDED
        distrust_engine(
            f"{distribution.name} was installed without a record of its files"
        )
    elif directory is not None:
        entries: list[CoreJson] = []
        for item in distribution.files or ():
            path = Path(str(distribution.locate_file(item)))
            if path.suffix != ".pyc" and path.is_file():
                status = path.stat()
                watch_engine_file(path, status)
                entries.append(
                    [
                        item.as_posix(),
                        _file_digest(path, status.st_size, status.st_mtime_ns),
                    ]
                )
        content = tagged_digest("engine-dependency", entries)
    else:
        content = content_digest(record.encode("utf-8"))
    return f"{distribution.version}+{content}"


@functools.cache
def dependency_identities(*, optional: bool = True) -> dict[str, str]:
    """The identity of every distribution Quivers runs on, read once per process.

    Parameters
    ----------
    optional : bool
        Whether the packages of the extras of Quivers are included.

    Returns
    -------
    dict[str, str]
        For each distribution of `required_distributions` its version and the
        digest of its content, or ``"absent"`` when it is not installed.
    """
    return {
        name: "absent" if item is None else _distribution_identity(item)
        for name, item in sorted(required_distributions(optional=optional).items())
    }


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
        build = _tree_digest("engine-backend", Path(location).resolve().parent)
        arcweight = f"{module.__version__}+{build}"
    return {
        "torch": torch.__version__,
        "numpy": numpy.__version__,
        "arcweight": arcweight,
    }


def _engine_parts(dependencies: dict[str, str]) -> dict[str, CoreJson]:
    """What identifies an engine that runs on some distributions.

    Parameters
    ----------
    dependencies : dict[str, str]
        The identity of each distribution.

    Returns
    -------
    dict[str, CoreJson]
        Each part by name.
    """
    return {
        "quivers": __version__,
        "qiec_abi": QIEC_ABI,
        "qiec_evaluator": "finite-torch-row-reduction/v2",
        "content_hash": CONTENT_HASH_FORMAT,
        "wire": QIEC_WIRE_FORMAT,
        "grammar": GRAMMAR_ASSETS["HEAD"].compiled_inputs_sha256,
        "sources": source_fingerprint(),
        "dependencies": dict[str, CoreJson](dependencies),
        "python": f"{platform.python_implementation()} {platform.python_version()}",
        "system": platform.system(),
        "machine": platform.machine(),
    }


def compiler_identity() -> str:
    """The digest of what a module's parse, check, and migration can read.

    An installation without extras compiles every module, so no package of an
    extra is part of what the compiler reads. ArcWeight is the one a relation
    may use when it is there: a result kept under this identity is computed
    within `without_arcweight`, which refuses the question.

    Returns
    -------
    str
        The digest of the parts of `engine_identity` other than the numerical
        backends and the packages of the extras. The whole source of Quivers is
        one of them, since the migrations run its checker. torch and NumPy are
        required distributions, so their builds are too.
    """
    return tagged_digest(
        "compiler", _engine_parts(dependency_identities(optional=False))
    )


def engine_identity() -> str:
    """The digest of the engine that computes cached artifacts.

    Returns
    -------
    str
        The digest of the quivers version, the kernel ABI, the evaluator
        revision, the content-hash and wire formats, the grammar revision, the
        source fingerprint (`source_fingerprint`), the distributions Quivers
        runs on (`dependency_identities`), the numerical backends
        (`backend_identities`), the Python implementation and version, and
        the operating system and machine. An artifact computed under any
        other engine is not reused, since checked modules and floating-point
        results may differ.
    """
    backends: dict[str, CoreJson] = dict(backend_identities())
    return tagged_digest(
        "engine", {**_engine_parts(dependency_identities()), "backends": backends}
    )


__all__ = [
    "backend_identities",
    "compiler_identity",
    "dependency_identities",
    "engine_identity",
    "required_distributions",
    "source_fingerprint",
]
