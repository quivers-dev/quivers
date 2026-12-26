"""Sign cache entries with a key of the user's own.

Entries that hold Python objects as pickle run code when they are read,
so the project cache reads one only when it carries a signature made with
a key kept in the user's configuration directory
(``$XDG_CONFIG_HOME/quivers/cache-key``, by default
``~/.config/quivers/cache-key``), never inside a project. An entry written
by another user or on another machine, or copied into a project from
elsewhere, carries no signature this key makes, so it is never unpickled:
the reader ignores it and the entry is rebuilt.

A signed entry is the tag ``qvr-signed-1``, an HMAC-SHA256 of the tag and
the payload under the key, and the payload.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
from pathlib import Path

from quivers._atomic import publish_once
from quivers.incremental.store import StoreError

_TAG = b"qvr-signed-1\n"
"""The prefix of every signed entry."""

_KEY_BYTES = 32
"""The length of a signing key."""

_KEYS: dict[Path, bytes] = {}
"""The key read from each key file in this process."""


def config_directory() -> Path:
    """The user's Quivers configuration directory.

    Returns
    -------
    Path
        ``$XDG_CONFIG_HOME/quivers``, or ``~/.config/quivers`` when the
        variable is unset or empty.
    """
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "quivers"


def key_path() -> Path:
    """The file that holds the user's cache signing key.

    Returns
    -------
    Path
        ``cache-key`` in the configuration directory.
    """
    return config_directory() / "cache-key"


def signing_key() -> bytes:
    """The user's cache signing key, made on first use.

    A missing key is made from the operating system's random source and
    written to a private file of its own before it is published,
    so processes that start together agree on one key.

    Returns
    -------
    bytes
        The 32-byte key.

    Raises
    ------
    StoreError
        If the key file cannot be read or made, or does not hold a key.
    """
    path = key_path()
    known = _KEYS.get(path)
    if known is not None:
        return known
    try:
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            staged = path.with_name(f".cache-key-{secrets.token_hex(8)}")
            descriptor = os.open(staged, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            try:
                with os.fdopen(descriptor, "wb") as handle:
                    handle.write(secrets.token_bytes(_KEY_BYTES))
                try:
                    publish_once(staged, path)
                except FileExistsError:
                    # another process made the key first; read its key
                    pass
            finally:
                staged.unlink(missing_ok=True)
        key = path.read_bytes()
    except OSError as error:
        raise StoreError(
            f"cannot read or make the cache signing key {path}: {error}"
        ) from error
    if len(key) != _KEY_BYTES:
        raise StoreError(
            f"the cache signing key {path} holds {len(key)} bytes, not "
            f"{_KEY_BYTES}; remove it to make a new key"
        )
    _KEYS[path] = key
    return key


def _mac(key: bytes, payload: bytes) -> bytes:
    return hmac.new(key, _TAG + payload, hashlib.sha256).digest()


def sign(payload: bytes) -> bytes:
    """Sign an entry's payload with the user's key.

    Parameters
    ----------
    payload : bytes
        The payload.

    Returns
    -------
    bytes
        The signed entry.

    Raises
    ------
    StoreError
        If the key cannot be read or made.
    """
    return _TAG + _mac(signing_key(), payload) + payload


def verified(entry: bytes) -> bytes | None:
    """The payload of an entry signed with the user's key.

    Parameters
    ----------
    entry : bytes
        A stored entry.

    Returns
    -------
    bytes or None
        The payload, or None when the entry is unsigned or its signature
        is not this key's.

    Raises
    ------
    StoreError
        If the key cannot be read or made.
    """
    size = len(_TAG) + hashlib.sha256().digest_size
    if len(entry) < size or not entry.startswith(_TAG):
        return None
    payload = entry[size:]
    if not hmac.compare_digest(entry[len(_TAG) : size], _mac(signing_key(), payload)):
        return None
    return payload


__all__ = ["config_directory", "key_path", "sign", "signing_key", "verified"]
