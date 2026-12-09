"""Checked modules kept in the project cache between commands.

A command that runs a module (``qvr run``) checks the module graph its
file roots, which for a module with many generated relation members costs
seconds, and then evaluates for milliseconds. The checked module is kept
in the project's artifact store
([`ArtifactStore`][quivers.incremental.store.ArtifactStore]) under a key of
the root file's path and bytes, the ``--root`` directories, and the
engine identity
([`engine_identity`][quivers.incremental.engine.engine_identity]); the
entry lists every other file the check read (each imported module's file,
each table of a table-backed relation, a package's manifest and lockfile)
with the BLAKE3 digest of its bytes. A later command with the same key
reads the entry and uses it only when every listed file still has its
digest; otherwise, and for an entry that does not read, it checks again
and replaces the entry.

The entry holds the checked module as Python's pickle, which only this
library writes, in the project's own cache directory, with the store's
digest of the payload checked on every read: a cache is as trusted as the
sources beside it.
"""

from __future__ import annotations

import pickle
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from quivers.qiec.content_hash import content_digest, tagged_digest

if TYPE_CHECKING:
    from quivers.dsl.modules.sites import SiteTies
    from quivers.qiec.module import QiecModule

NAMESPACE = "checked-module"
"""The store namespace of checked modules."""


@dataclass(frozen=True, slots=True)
class CheckedTarget:
    """A checked module with what a run reads beside it.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    root : str
        The root module's display path, which addresses its declarations.
    ties : SiteTies
        The program's declared site sharing.
    """

    module: QiecModule
    root: str
    ties: SiteTies


def module_key(
    path: Path, roots: Iterable[Path] | None, engine: str, command: str
) -> str | None:
    """The store key of a module file's checked module.

    Parameters
    ----------
    path : Path
        The root module's file.
    roots : Iterable[Path] or None
        The ``--root`` directories, or ``None`` when none is given.
    engine : str
        The engine identity.
    command : str
        The command, since commands check a module with their own options.

    Returns
    -------
    str or None
        The key, or ``None`` when the file cannot be read.
    """
    try:
        text = path.read_bytes()
    except OSError:
        return None
    return tagged_digest(
        NAMESPACE,
        {
            "engine": engine,
            "command": command,
            "file": str(path.resolve()),
            "text": content_digest(text),
            "roots": None
            if roots is None
            else [str(Path(root).resolve()) for root in roots],
        },
    )


def _digest(path: str) -> str | None:
    try:
        return content_digest(Path(path).read_bytes())
    except OSError:
        return None


def read_checked(store: object, key: str) -> CheckedTarget | None:
    """A stored checked module whose files are unchanged.

    Parameters
    ----------
    store : ArtifactStore
        The project's store.
    key : str
        The key (`module_key`).

    Returns
    -------
    CheckedTarget or None
        The stored module, or ``None`` when there is no entry, a file it
        read has changed or gone, or the entry does not read (which is
        then removed).
    """
    from quivers.incremental.store import ArtifactStore

    assert isinstance(store, ArtifactStore)
    try:
        payload = store.get(NAMESPACE, key)
        if payload is None:
            return None
        entry = pickle.loads(payload)
        files = entry["files"]
        target = CheckedTarget(
            module=entry["module"], root=entry["root"], ties=entry["ties"]
        )
    except Exception:
        # a corrupt entry (the store raises on a digest mismatch) is
        # discarded and the module checked again; never trusted
        store.remove(NAMESPACE, key)
        return None
    for path, digest in files:
        if _digest(path) != digest:
            return None
    from quivers.qiec.execution import trust_validated

    trust_validated(target.module)
    return target


def checked_files(flat: object, path: Path) -> list[str]:
    """Every file other than the root that a module graph's check read.

    Parameters
    ----------
    flat : FlatProgram
        The interpreted graph.
    path : Path
        The root module's file.

    Returns
    -------
    list[str]
        Absolute paths: each module's file, each relation table, and the
        manifest and lockfile of the package the root belongs to.
    """
    from quivers.dsl.ast_nodes.qiec import QiecRelationDecl
    from quivers.dsl.modules import FlatProgram

    assert isinstance(flat, FlatProgram)
    root = path.resolve()
    files: set[Path] = set()
    for span in flat.source_map.spans:
        candidate = Path(span.label)
        if candidate.is_file():
            files.add(candidate.resolve())
    for statement in flat.module.statements:
        source = getattr(statement, "source", None)
        if isinstance(statement, QiecRelationDecl) and isinstance(source, str):
            table = Path(source)
            files.add((table if table.is_absolute() else root.parent / table).resolve())
    directory = root.parent
    for parent in (directory, *directory.parents):
        for name in ("qvr.toml", "qvr.lock"):
            if (parent / name).is_file():
                files.add((parent / name).resolve())
    files.discard(root)
    return sorted(str(item) for item in files)


def write_checked(
    store: object, key: str, target: CheckedTarget, files: list[str], path: Path
) -> None:
    """Keep a checked module in the store.

    Parameters
    ----------
    store : ArtifactStore
        The project's store.
    key : str
        The key (`module_key`).
    target : CheckedTarget
        The checked module and what a run reads beside it.
    files : list[str]
        The files the check read (`checked_files`).
    path : Path
        The root module's file, which labels the entry.
    """
    from quivers.incremental.store import ArtifactStore

    assert isinstance(store, ArtifactStore)
    digests = [(item, _digest(item)) for item in files]
    payload = pickle.dumps(
        {
            "files": digests,
            "module": target.module,
            "root": target.root,
            "ties": target.ties,
        },
        protocol=pickle.HIGHEST_PROTOCOL,
    )
    store.put(NAMESPACE, key, payload, label=f"checked {path.name}")


MODEL_NAMESPACE = "checked-model"
"""The store namespace of the checked modules fits are compiled from."""


def model_key(source_json: str, table_files: list[str], engine: str) -> str:
    """The store key of a fit's checked module.

    Parameters
    ----------
    source_json : str
        The program source (`ProgramSource.to_json`): every module's text
        and the files they were read from.
    table_files : list[str]
        The relation tables the module reads, whose contents enter the key.
    engine : str
        The engine identity.

    Returns
    -------
    str
        The key.
    """
    return tagged_digest(
        MODEL_NAMESPACE,
        {
            "engine": engine,
            "source": content_digest(source_json.encode("utf-8")),
            "tables": [[item, _digest(item)] for item in table_files],
        },
    )


def table_files(flat: object, root_file: str | None) -> list[str]:
    """The relation tables a flat program reads, as absolute paths.

    Parameters
    ----------
    flat : FlatProgram
        The interpreted program.
    root_file : str or None
        The root module's file, which relative table paths are read
        against.

    Returns
    -------
    list[str]
        The tables, sorted; a relative path of a root not read from a file
        is left as written.
    """
    from quivers.dsl.ast_nodes.qiec import QiecRelationDecl
    from quivers.dsl.modules import FlatProgram

    assert isinstance(flat, FlatProgram)
    found: set[str] = set()
    for statement in flat.module.statements:
        source = getattr(statement, "source", None)
        if isinstance(statement, QiecRelationDecl) and isinstance(source, str):
            table = Path(source)
            if not table.is_absolute() and root_file is not None:
                table = Path(root_file).parent / table
            found.add(str(table))
    return sorted(found)


def read_payload(store: object, namespace: str, key: str) -> object | None:
    """A pickled entry of the store, or ``None``; an unreadable one is removed.

    Parameters
    ----------
    store : ArtifactStore
        The project's store.
    namespace : str
        The namespace.
    key : str
        The key.

    Returns
    -------
    object or None
        The entry's value.
    """
    from quivers.incremental.store import ArtifactStore

    assert isinstance(store, ArtifactStore)
    try:
        payload = store.get(namespace, key)
        return None if payload is None else pickle.loads(payload)
    except Exception:
        store.remove(namespace, key)
        return None


def write_payload(
    store: object, namespace: str, key: str, value: object, label: str
) -> None:
    """Keep a pickled entry in the store.

    Parameters
    ----------
    store : ArtifactStore
        The project's store.
    namespace : str
        The namespace.
    key : str
        The key.
    value : object
        The value.
    label : str
        The entry's label.
    """
    from quivers.incremental.store import ArtifactStore

    assert isinstance(store, ArtifactStore)
    store.put(
        namespace,
        key,
        pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL),
        label=label,
    )


__all__ = [
    "MODEL_NAMESPACE",
    "model_key",
    "read_payload",
    "table_files",
    "write_payload",
    "CheckedTarget",
    "NAMESPACE",
    "checked_files",
    "module_key",
    "read_checked",
    "write_checked",
]
