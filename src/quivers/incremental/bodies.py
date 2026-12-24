"""Lowered bodies of imported modules, kept in the project's store.

A command, a later one, and the workers of a lock that import one module
lower its bodies once between them. The bodies are held under the digest of
everything the module can read (`quivers.dsl._imported_bodies`) and the
engine identity, so a store shared by several packages, or restored by a
continuous-integration cache, serves each of them. An entry is data, which
the store checks against its digest when it is read, and the kernel rechecks
each body read from it.
"""

from __future__ import annotations

from quivers.dsl._imported_bodies import (
    ModuleBodies,
    ProcessBodies,
    decode_bodies,
    encode_bodies,
)
from quivers.incremental.store import ArtifactStore, StoreError
from quivers.qiec.content_hash import tagged_digest
from quivers.qiec.serialization import SerializationError

BODIES_NAMESPACE = "imported-bodies"
"""The store namespace of the lowered bodies of imported modules."""


class StoredBodies:
    """Lowered bodies held for the process and in a store.

    Parameters
    ----------
    store : ArtifactStore or None
        The project's store, or None to hold bodies for the process only.
    engine : str
        The engine identity.
    """

    def __init__(self, store: ArtifactStore | None, engine: str) -> None:
        self._store = store
        self._engine = engine
        self._process = ProcessBodies()

    def bodies(self, closure: str) -> ModuleBodies:
        """The bodies held under a module's closure.

        Parameters
        ----------
        closure : str
            The closure.

        Returns
        -------
        ModuleBodies
            The bodies, empty when neither the process nor the store has one.
        """
        held = self._process.bodies(closure)
        if held or self._store is None:
            return held
        read = self._read(self._store, self._address(closure))
        if read:
            self._process.keep(closure, read)
        return read

    def keep(self, closure: str, bodies: ModuleBodies) -> None:
        """Hold bodies beside those the closure has, and store them all.

        Parameters
        ----------
        closure : str
            The closure.
        bodies : ModuleBodies
            The bodies.

        Raises
        ------
        SerializationError
            If a body does not read back as itself from its stored form.
        """
        self._process.keep(closure, bodies)
        if self._store is not None:
            self._store.put(
                BODIES_NAMESPACE,
                self._address(closure),
                encode_bodies(self._process.bodies(closure)),
                label="lowered bodies of an imported module",
            )

    def _address(self, closure: str) -> str:
        """The store key of a closure under this engine.

        Parameters
        ----------
        closure : str
            The closure.

        Returns
        -------
        str
            The key.
        """
        return tagged_digest(
            BODIES_NAMESPACE, {"engine": self._engine, "closure": closure}
        )

    @staticmethod
    def _read(store: ArtifactStore, address: str) -> ModuleBodies:
        """The bodies stored at an address.

        Parameters
        ----------
        store : ArtifactStore
            The store.
        address : str
            The entry's key.

        Returns
        -------
        ModuleBodies
            The bodies; empty when there is no entry, and for one that does
            not match its digest or does not decode, which is removed.
        """
        try:
            payload = store.get(BODIES_NAMESPACE, address)
            return {} if payload is None else decode_bodies(payload)
        except SerializationError, StoreError:
            store.remove(BODIES_NAMESPACE, address)
            return {}


__all__ = ["BODIES_NAMESPACE", "StoredBodies"]
