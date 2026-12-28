"""A persistent, size-limited, content-addressed store for a project's caches.

The store keeps every cached artifact of a project (checked modules, compiled
deductions, fitted runs) under one directory, ``.qvr/cache`` at the project
root by default. Entries are addressed by a namespace and a 64-character
digest of everything that determines them, so an entry is either exactly the
artifact its key describes or absent: a key never names stale content.

The store has a byte limit. Writing past it evicts the least recently used
entries until the store fits again, and `ArtifactStore.prune` and the
``qvr cache`` command evict on demand. Every payload is stored with its BLAKE3
digest and checked on every read.

An entry whose key depends on the engine is neither read nor written by a
process whose code may differ from the files its engine identity was read from
(`quivers._engine_files`): the process computes the artifact again.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import didactic.api as dx

from quivers._atomic import atomic_output, exclusive_file_lock
from quivers._engine_files import store_usable
from quivers.qiec.content_hash import content_digest

CACHE_FORMAT = "v1"
"""The layout version of the store directory; a store of another layout is a
sibling directory, never read."""

DEFAULT_MAX_BYTES = 2 * 1024**3
"""The byte limit of a store that has not been given one: 2 GiB."""

CACHE_DIRECTORY_VARIABLE = "QVR_CACHE_DIR"
"""The environment variable that overrides the cache directory."""

PROJECT_MARKERS = ("qvr.toml", ".qvr", ".git")
"""The entries whose presence marks a directory as a project root, in the
order a search checks them in each directory."""

_NAMESPACE = re.compile(r"[a-z][a-z0-9-]*")
_KEY = re.compile(r"[0-9a-f]{64}")


class StoreError(RuntimeError):
    """The store cannot honor a request: a bad key, a corrupt entry, a limit."""


class StoreEntry(dx.Model):
    """One cached artifact.

    Parameters
    ----------
    namespace : str
        The kind of artifact (``"check"``, ``"deduction"``, ``"fit"``, ...).
    key : str
        The digest of everything that determines the artifact.
    size : int
        The payload's size in bytes.
    digest : str
        The BLAKE3 digest of the payload, checked on every read.
    created : float
        When the entry was written, in seconds since the epoch.
    accessed : float
        When the entry was last written or read, in seconds since the epoch.
    label : str
        A human-readable description of what the entry holds.
    """

    namespace: str
    key: str
    size: int
    digest: str
    created: float
    accessed: float
    label: str = ""


class NamespaceUsage(dx.Model):
    """How much one namespace of a store holds.

    Parameters
    ----------
    namespace : str
        The namespace.
    entries : int
        Its number of entries.
    size : int
        Their total payload size in bytes.
    """

    namespace: str
    entries: int
    size: int


class StoreUsage(dx.Model):
    """How much a store holds.

    Parameters
    ----------
    root : str
        The store directory.
    entries : int
        The number of entries.
    size : int
        Their total payload size in bytes.
    max_bytes : int
        The store's byte limit.
    namespaces : tuple[NamespaceUsage, ...]
        Each namespace's usage, sorted by name.
    """

    root: str
    entries: int
    size: int
    max_bytes: int
    namespaces: tuple[NamespaceUsage, ...] = ()


def find_project_root(start: Path) -> Path:
    """The root of the project a path belongs to.

    Parameters
    ----------
    start : Path
        A file or directory inside the project.

    Returns
    -------
    Path
        The nearest directory, from ``start`` upward, that holds a project
        marker (`PROJECT_MARKERS`): a ``qvr.toml`` manifest, a ``.qvr``
        directory, or a ``.git`` checkout.

    Raises
    ------
    StoreError
        If no directory from ``start`` to the filesystem root holds a marker.
        A cache directory is never guessed, so it cannot land somewhere
        transient by accident.
    """
    current = start.resolve()
    if current.is_file():
        current = current.parent
    for directory in (current, *current.parents):
        if any((directory / marker).exists() for marker in PROJECT_MARKERS):
            return directory
    raise StoreError(
        f"no project root above {start}: none of {', '.join(PROJECT_MARKERS)} "
        f"exists there; create one or set {CACHE_DIRECTORY_VARIABLE}"
    )


def default_cache_directory(start: Path | None = None) -> Path:
    """The cache directory of the project a path belongs to.

    Parameters
    ----------
    start : Path or None
        A path inside the project; the working directory when None.

    Returns
    -------
    Path
        ``$QVR_CACHE_DIR`` when set, else ``<project root>/.qvr/cache``.

    Raises
    ------
    StoreError
        If the variable is unset and no project root is found.
    """
    override = os.environ.get(CACHE_DIRECTORY_VARIABLE)
    if override:
        return Path(override).expanduser().resolve()
    return find_project_root(start or Path.cwd()) / ".qvr" / "cache"


def _check_address(namespace: str, key: str) -> None:
    """Reject a malformed namespace or key.

    Parameters
    ----------
    namespace : str
        The namespace.
    key : str
        The key.

    Raises
    ------
    StoreError
        If the namespace is not lowercase letters, digits, and hyphens
        starting with a letter, or the key is not a 64-character lowercase
        hexadecimal digest. Both become path components, so they are checked
        before they touch the filesystem.
    """
    if _NAMESPACE.fullmatch(namespace) is None:
        raise StoreError(f"invalid cache namespace {namespace!r}")
    if _KEY.fullmatch(key) is None:
        raise StoreError(f"invalid cache key {key!r}")


class ArtifactStore:
    """A content-addressed artifact store rooted at one directory.

    Parameters
    ----------
    root : Path
        The store directory. It is created on the first write.
    """

    def __init__(self, root: Path) -> None:
        self.root = root.expanduser().resolve()

    @classmethod
    def for_project(cls, start: Path | None = None) -> ArtifactStore:
        """The store of the project a path belongs to.

        Parameters
        ----------
        start : Path or None
            A path inside the project; the working directory when None.

        Returns
        -------
        ArtifactStore
            The store at `default_cache_directory`.

        Raises
        ------
        StoreError
            If no project root is found and no override is set.
        """
        return cls(default_cache_directory(start))

    @property
    def _entries_root(self) -> Path:
        """The directory holding the entries of this layout version.

        Returns
        -------
        Path
            ``<root>/v1``.
        """
        return self.root / CACHE_FORMAT

    def _paths(self, namespace: str, key: str) -> tuple[Path, Path]:
        """Where an entry's payload and metadata live.

        Parameters
        ----------
        namespace : str
            The namespace.
        key : str
            The key.

        Returns
        -------
        tuple[Path, Path]
            The payload file and the metadata file.

        Raises
        ------
        StoreError
            If the address is malformed.
        """
        _check_address(namespace, key)
        directory = self._entries_root / namespace / key[:2]
        return directory / f"{key}.bin", directory / f"{key}.json"

    @property
    def max_bytes(self) -> int:
        """The store's byte limit.

        Returns
        -------
        int
            The limit recorded in the store's configuration, or
            `DEFAULT_MAX_BYTES` when none is recorded.

        Raises
        ------
        StoreError
            If the configuration file is not a valid limit record.
        """
        path = self.root / "config.json"
        if not path.exists():
            return DEFAULT_MAX_BYTES
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise StoreError(
                f"unreadable cache configuration {path}: {error}"
            ) from error
        limit = data.get("max_bytes") if isinstance(data, dict) else None
        if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
            raise StoreError(f"cache configuration {path} has no positive max_bytes")
        return limit

    def set_max_bytes(self, limit: int) -> tuple[StoreEntry, ...]:
        """Set the store's byte limit and evict down to it.

        Parameters
        ----------
        limit : int
            The new limit in bytes; must be positive.

        Returns
        -------
        tuple[StoreEntry, ...]
            The entries evicted to fit the new limit.

        Raises
        ------
        StoreError
            If the limit is not positive.
        """
        if limit <= 0:
            raise StoreError("a cache limit must be a positive number of bytes")
        with atomic_output(self.root / "config.json") as staging:
            staging.write_text(json.dumps({"max_bytes": limit}), encoding="utf-8")
        return self.prune(max_bytes=limit)

    def _read_entry(self, metadata: Path) -> StoreEntry:
        """Read one entry's metadata.

        Parameters
        ----------
        metadata : Path
            The metadata file.

        Returns
        -------
        StoreEntry
            The entry, with its access time taken from the payload file.

        Raises
        ------
        StoreError
            If the metadata is unreadable or its payload is missing.
        """
        try:
            data = json.loads(metadata.read_text(encoding="utf-8"))
            payload = metadata.with_suffix(".bin")
            accessed = payload.stat().st_mtime
            return StoreEntry(
                namespace=data["namespace"],
                key=data["key"],
                size=data["size"],
                digest=data["digest"],
                created=data["created"],
                accessed=accessed,
                label=data.get("label", ""),
            )
        except (
            OSError,
            KeyError,
            TypeError,
            json.JSONDecodeError,
            dx.ValidationError,
        ) as error:
            raise StoreError(
                f"corrupt cache entry {metadata}: {error}; remove it with "
                "`qvr cache clear`"
            ) from error

    def get(self, namespace: str, key: str, *, immutable: bool = False) -> bytes | None:
        """Read an entry's payload and mark it used.

        Parameters
        ----------
        namespace : str
            The namespace.
        key : str
            The key.
        immutable : bool
            Whether the key is derived from the entry's own content, so that
            no engine can have computed another value for it.

        Returns
        -------
        bytes or None
            The payload, or None when the store has no such entry, or when
            the entry depends on the engine and this process's code may
            differ from the engine its key names.

        Raises
        ------
        StoreError
            If the address is malformed, or the payload does not match the
            digest recorded with it. A corrupt entry is reported, never served
            and never silently replaced.
        """
        payload_path, metadata_path = self._paths(namespace, key)
        if not self.root.exists():
            return None
        with exclusive_file_lock(self.root / "entries.lock"):
            if not metadata_path.exists() or not payload_path.exists():
                return None
            entry = self._read_entry(metadata_path)
            payload = payload_path.read_bytes()
            if content_digest(payload) != entry.digest:
                raise StoreError(
                    f"cache entry {namespace}/{key} does not match its recorded "
                    "digest; remove it with `qvr cache clear`"
                )
            if not immutable and not store_usable(f"read {namespace}"):
                return None
            os.utime(payload_path)
            return payload

    def payload_path(self, namespace: str, key: str) -> Path | None:
        """The verified payload file of an entry, marked used.

        Parameters
        ----------
        namespace : str
            The namespace.
        key : str
            The key.

        Returns
        -------
        Path or None
            The payload file, for a reader that needs a path rather than
            bytes, or None when the store has no such entry. The file must be
            read, not modified.

        Raises
        ------
        StoreError
            If the address is malformed or the payload does not match its
            recorded digest.
        """
        if self.get(namespace, key) is None:
            return None
        payload_path, _ = self._paths(namespace, key)
        return payload_path

    def staging_path(self, label: str) -> Path:
        """A fresh file path inside the store for writing an artifact.

        Parameters
        ----------
        label : str
            A short name for the file, used as its prefix.

        Returns
        -------
        Path
            A path in the store's staging directory that does not exist yet.
            Staging lives with the store, on the project's disk, so an
            artifact is never written to a temporary directory.
        """
        directory = self.root / "staging"
        directory.mkdir(parents=True, exist_ok=True)
        return directory / f"{label}-{os.getpid()}-{time.monotonic_ns()}"

    def put(
        self,
        namespace: str,
        key: str,
        payload: bytes,
        *,
        label: str = "",
        immutable: bool = False,
    ) -> StoreEntry:
        """Write an entry, then evict down to the byte limit.

        Nothing is written for an entry that depends on the engine when this
        process's code may differ from the engine its key names.

        Parameters
        ----------
        namespace : str
            The namespace.
        key : str
            The key.
        payload : bytes
            The artifact.
        label : str
            A description shown by ``qvr cache list``.
        immutable : bool
            Whether the key is derived from the entry's own content, so that
            no engine can have computed another value for it.

        Returns
        -------
        StoreEntry
            The entry.

        Raises
        ------
        StoreError
            If the address is malformed or the payload alone exceeds the
            store's limit.
        """
        limit = self.max_bytes
        if len(payload) > limit:
            raise StoreError(
                f"a {len(payload)}-byte {namespace} artifact exceeds the cache "
                f"limit of {limit} bytes; raise it with `qvr cache limit`"
            )
        payload_path, metadata_path = self._paths(namespace, key)
        now = time.time()
        entry = StoreEntry(
            namespace=namespace,
            key=key,
            size=len(payload),
            digest=content_digest(payload),
            created=now,
            accessed=now,
            label=label,
        )
        if not immutable and not store_usable(f"write {namespace}"):
            return entry
        self.root.mkdir(parents=True, exist_ok=True)
        ignore = self.root / ".gitignore"
        if not ignore.exists():
            # a cache inside a repository is never committed
            ignore.write_text("*\n", encoding="utf-8")
        with exclusive_file_lock(self.root / "entries.lock"):
            with atomic_output(payload_path) as staging:
                staging.write_bytes(payload)
            with atomic_output(metadata_path) as staging:
                staging.write_text(
                    json.dumps(
                        {
                            "namespace": namespace,
                            "key": key,
                            "size": entry.size,
                            "digest": entry.digest,
                            "created": entry.created,
                            "label": label,
                        },
                        sort_keys=True,
                    ),
                    encoding="utf-8",
                )
        self.prune(max_bytes=limit, keep=(namespace, key))
        return entry

    def entries(self, namespace: str | None = None) -> tuple[StoreEntry, ...]:
        """Every entry, most recently used first.

        Parameters
        ----------
        namespace : str or None
            Only this namespace, or every namespace when None.

        Returns
        -------
        tuple[StoreEntry, ...]
            The entries.

        Raises
        ------
        StoreError
            If the namespace is malformed or an entry's metadata is corrupt.
        """
        if namespace is not None and _NAMESPACE.fullmatch(namespace) is None:
            raise StoreError(f"invalid cache namespace {namespace!r}")
        if not self._entries_root.exists():
            return ()
        with exclusive_file_lock(self.root / "entries.lock"):
            return self._entries(namespace)

    def _entries(self, namespace: str | None = None) -> tuple[StoreEntry, ...]:
        """Read the metadata of every entry, most recently used first.

        Parameters
        ----------
        namespace : str or None
            The namespace to list, or None for every namespace.

        Returns
        -------
        tuple[StoreEntry, ...]
            The entries, sorted by descending access time and then by key.

        Raises
        ------
        StoreError
            If an entry's metadata is corrupt.
        """
        found = [
            self._read_entry(self._paths(*address)[1])
            for address in self._addresses(namespace)
        ]
        return tuple(sorted(found, key=lambda entry: (-entry.accessed, entry.key)))

    def _addresses(self, namespace: str | None = None) -> list[tuple[str, str]]:
        """The address of every entry the store holds.

        An entry is a metadata file at the path `_paths` gives its
        namespace and key. Any other file under the store, such as an
        operating system's sidecar beside a written file, is not an
        entry, and is neither read nor removed.

        Parameters
        ----------
        namespace : str or None
            The namespace to list, or None for every namespace.

        Returns
        -------
        list[tuple[str, str]]
            Each entry's namespace and key.
        """
        addresses: list[tuple[str, str]] = []
        for metadata in self._entries_root.glob(f"{namespace or '*'}/*/*.json"):
            address = (metadata.parent.parent.name, metadata.stem)
            if (
                _NAMESPACE.fullmatch(address[0]) is not None
                and _KEY.fullmatch(address[1]) is not None
                and self._paths(*address)[1] == metadata
            ):
                addresses.append(address)
        return addresses

    def remove(self, namespace: str, key: str) -> bool:
        """Delete one entry.

        Parameters
        ----------
        namespace : str
            The namespace.
        key : str
            The key.

        Returns
        -------
        bool
            Whether the entry existed.

        Raises
        ------
        StoreError
            If the address is malformed.
        """
        payload_path, metadata_path = self._paths(namespace, key)
        if not self.root.exists():
            return False
        with exclusive_file_lock(self.root / "entries.lock"):
            return self._remove(payload_path, metadata_path)

    @staticmethod
    def _remove(payload_path: Path, metadata_path: Path) -> bool:
        existed = metadata_path.exists()
        metadata_path.unlink(missing_ok=True)
        payload_path.unlink(missing_ok=True)
        return existed

    def clear(self, namespace: str | None = None) -> int:
        """Delete every entry, or every entry of one namespace.

        An entry whose metadata is corrupt is deleted too. A file under the
        store that is not an entry is left in place, and so is a directory
        that holds one.

        Parameters
        ----------
        namespace : str or None
            The namespace to clear, or None for the whole store.

        Returns
        -------
        int
            How many entries were deleted.

        Raises
        ------
        StoreError
            If the namespace is malformed.
        """
        if namespace is not None and _NAMESPACE.fullmatch(namespace) is None:
            raise StoreError(f"invalid cache namespace {namespace!r}")
        if not self._entries_root.exists():
            return 0
        with exclusive_file_lock(self.root / "entries.lock"):
            addresses = self._addresses(namespace)
            directories: set[Path] = set()
            for address in addresses:
                payload_path, metadata_path = self._paths(*address)
                self._remove(payload_path, metadata_path)
                directories.update((metadata_path.parent, metadata_path.parent.parent))
            # the store's own directories go once nothing is left in them,
            # deepest first
            for directory in sorted(directories, key=lambda path: -len(path.parts)):
                if not any(directory.iterdir()):
                    directory.rmdir()
            return len(addresses)

    def prune(
        self,
        *,
        max_bytes: int | None = None,
        older_than: float | None = None,
        keep: tuple[str, str] | None = None,
    ) -> tuple[StoreEntry, ...]:
        """Evict entries by age and then by size.

        Parameters
        ----------
        max_bytes : int or None
            Evict least recently used entries until the store holds at most
            this many bytes; the store's limit when None.
        older_than : float or None
            First evict every entry not used for this many seconds; nothing is
            evicted by age when None.
        keep : tuple[str, str] or None
            The namespace and key of one entry never to evict, the one just
            written.

        Returns
        -------
        tuple[StoreEntry, ...]
            The evicted entries.

        Raises
        ------
        StoreError
            If an entry's metadata is corrupt.
        """
        if not self._entries_root.exists():
            return ()
        with exclusive_file_lock(self.root / "entries.lock"):
            limit = self.max_bytes if max_bytes is None else max_bytes
            entries = list(self._entries())
            evicted: list[StoreEntry] = []
            now = time.time()
            if older_than is not None:
                for entry in list(entries):
                    if (
                        now - entry.accessed > older_than
                        and (entry.namespace, entry.key) != keep
                    ):
                        self._remove(*self._paths(entry.namespace, entry.key))
                        evicted.append(entry)
                        entries.remove(entry)
            total = sum(entry.size for entry in entries)
            for entry in sorted(entries, key=lambda item: (item.accessed, item.key)):
                if total <= limit:
                    break
                if (entry.namespace, entry.key) == keep:
                    continue
                self._remove(*self._paths(entry.namespace, entry.key))
                evicted.append(entry)
                total -= entry.size
            return tuple(evicted)

    def usage(self) -> StoreUsage:
        """How much the store holds.

        Returns
        -------
        StoreUsage
            Entry counts and byte totals, overall and per namespace.

        Raises
        ------
        StoreError
            If an entry's metadata is corrupt.
        """
        entries = self.entries()
        by_namespace: dict[str, tuple[int, int]] = {}
        for entry in entries:
            count, size = by_namespace.get(entry.namespace, (0, 0))
            by_namespace[entry.namespace] = (count + 1, size + entry.size)
        return StoreUsage(
            root=str(self.root),
            entries=len(entries),
            size=sum(entry.size for entry in entries),
            max_bytes=self.max_bytes,
            namespaces=tuple(
                NamespaceUsage(namespace=name, entries=count, size=size)
                for name, (count, size) in sorted(by_namespace.items())
            ),
        )


__all__ = [
    "CACHE_DIRECTORY_VARIABLE",
    "CACHE_FORMAT",
    "DEFAULT_MAX_BYTES",
    "PROJECT_MARKERS",
    "ArtifactStore",
    "NamespaceUsage",
    "StoreEntry",
    "StoreError",
    "StoreUsage",
    "default_cache_directory",
    "find_project_root",
]
