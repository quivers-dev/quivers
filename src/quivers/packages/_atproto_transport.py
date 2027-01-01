"""The lairs transport of atproto packages and indexes.

`PdsRepository` implements `quivers.packages.atrepo.RecordRepository` over
lairs' XRPC clients. lairs (and httpx with it) comes with the ``layers``
extra; `quivers.packages.atindex` imports this module at its top and
reports the missing extra when an atproto account is reached without it.
`quivers.packages.atindex` is the public surface.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping

import httpx
from lairs.atproto import (
    IdentityError,
    IdentityResolver,
    PdsClient,
    RecordNotFoundError,
    Session,
    SessionStore,
    authed_client,
    login,
)
from lairs._types import JsonValue as WireJsonValue
from lairs.author.publish import WriteClient, WriteError

from quivers.packages.atrepo import (
    IDENTIFIER_VARIABLE,
    PASSWORD_VARIABLE,
    JsonValue,
    StoredRecord,
    actor_of,
)
from quivers.packages.index import PackageIndexError


def _wire(value: JsonValue) -> WireJsonValue:
    """A record value in the shape lairs writes: every array a list.

    Parameters
    ----------
    value : JsonValue
        The value, whose arrays may be tuples.

    Returns
    -------
    WireJsonValue
        The same value with tuples rendered as lists.
    """
    if isinstance(value, list | tuple):
        return [_wire(item) for item in value]
    if isinstance(value, dict):
        return {key: _wire(item) for key, item in value.items()}
    return value


def _local(value: WireJsonValue) -> JsonValue:
    """A record value lairs read, in the index's JSON type.

    Parameters
    ----------
    value : WireJsonValue
        The value as lairs returns it.

    Returns
    -------
    JsonValue
        The same value.
    """
    if isinstance(value, list):
        return [_local(item) for item in value]
    if isinstance(value, dict):
        return {key: _local(item) for key, item in value.items()}
    return value


def _rkey_of(uri: str) -> str:
    return uri.rstrip("/").rsplit("/", 1)[-1]


def _not_found(response: httpx.Response) -> bool:
    if response.status_code == 404:
        return True

    try:
        body = response.json()
    except ValueError:
        return False

    return isinstance(body, dict) and body.get("error") == "RecordNotFound"


class PdsRepository:
    """A repository on a PDS, reached through lairs' XRPC clients.

    Parameters
    ----------
    did : str
        The repository's DID.
    endpoint : str
        The PDS's base URL.
    handle : str
        The repository's handle, when known.
    client : httpx.Client | None
        The HTTP client reads and writes go through; writes need one that
        carries an authenticated session (`lairs.atproto.authed_client`).
    """

    def __init__(
        self,
        did: str,
        endpoint: str,
        *,
        handle: str = "",
        client: httpx.Client | None = None,
    ) -> None:
        self._did = did
        self._handle = handle
        self.endpoint = endpoint.rstrip("/")
        self.client = client if client is not None else httpx.Client()

    @property
    def did(self) -> str:
        """The repository's DID."""
        return self._did

    @property
    def handle(self) -> str:
        """The repository's handle, or ``""``."""
        return self._handle

    def list_records(self, collection: str) -> Iterator[StoredRecord]:
        """Every record of a collection, across pages.

        Parameters
        ----------
        collection : str
            The collection NSID.

        Yields
        ------
        StoredRecord
            Each record.

        Raises
        ------
        PackageIndexError
            If the PDS cannot be reached or refuses the listing.
        """
        reader = PdsClient(self.endpoint, client=self.client)
        try:
            for envelope in reader.list_records(self._did, collection):
                yield StoredRecord(
                    rkey=_rkey_of(envelope.uri),
                    cid=envelope.cid,
                    value=_local(envelope.value),
                )

        except httpx.HTTPError as error:
            raise PackageIndexError(
                f"listing at://{self._did}/{collection} on {self.endpoint}: {error}"
            ) from error

    def get_record(self, collection: str, rkey: str) -> StoredRecord | None:
        """One record, or ``None`` when there is none.

        Parameters
        ----------
        collection : str
            The collection NSID.
        rkey : str
            The record key.

        Returns
        -------
        StoredRecord | None
            The record.
        """
        reader = PdsClient(self.endpoint, client=self.client)
        try:
            envelope = reader.get_record(self._did, collection, rkey)
        except RecordNotFoundError:
            return None
        except httpx.HTTPStatusError as error:
            if _not_found(error.response):
                return None

            raise PackageIndexError(
                f"reading at://{self._did}/{collection}/{rkey}: {error}"
            ) from error

        except httpx.HTTPError as error:
            raise PackageIndexError(
                f"reading at://{self._did}/{collection}/{rkey}: {error}"
            ) from error

        return StoredRecord(rkey=rkey, cid=envelope.cid, value=_local(envelope.value))

    def create_record(
        self, collection: str, rkey: str, value: Mapping[str, JsonValue]
    ) -> StoredRecord:
        """Create a record at a key.

        Parameters
        ----------
        collection : str
            The collection NSID.
        rkey : str
            The record key.
        value : Mapping[str, JsonValue]
            The record value.

        Returns
        -------
        StoredRecord
            The created record.

        Raises
        ------
        PackageIndexError
            If the PDS refuses the write, or does not report the created
            record's CID.
        """
        writer = WriteClient(self.endpoint, self._did, client=self.client)
        where = f"at://{self._did}/{collection}/{rkey}"
        record = {key: _wire(item) for key, item in value.items()}
        try:
            result = writer.create_record(collection, record, rkey=rkey)
        except WriteError as error:
            raise PackageIndexError(f"{where}: {error}") from error

        if not result.cid:
            raise PackageIndexError(f"{where}: the PDS did not report the record's CID")
        return StoredRecord(rkey=rkey, cid=result.cid, value=dict(value))

    def put_record(
        self,
        collection: str,
        rkey: str,
        value: Mapping[str, JsonValue],
        *,
        swap_record: str | None = None,
    ) -> StoredRecord:
        """Create or replace the record at a key.

        Parameters
        ----------
        collection : str
            The collection NSID.
        rkey : str
            The record key.
        value : Mapping[str, JsonValue]
            The record value.

        Returns
        -------
        StoredRecord
            The written record.

        Raises
        ------
        PackageIndexError
            If the PDS refuses the write, or does not report the written
            record's CID.
        """
        where = f"at://{self._did}/{collection}/{rkey}"
        record = {key: _wire(item) for key, item in value.items()}
        if swap_record is None:
            writer = WriteClient(self.endpoint, self._did, client=self.client)
            try:
                cid = writer.put_record(collection, rkey, record).cid
            except WriteError as error:
                raise PackageIndexError(f"{where}: {error}") from error
        else:
            result = self._swap(
                "com.atproto.repo.putRecord",
                {
                    "repo": self._did,
                    "collection": collection,
                    "rkey": rkey,
                    "record": record,
                    "swapRecord": swap_record,
                },
                where,
            )
            cid = result.get("cid") if isinstance(result, dict) else None
        if not isinstance(cid, str) or not cid:
            raise PackageIndexError(f"{where}: the PDS did not report the record's CID")
        return StoredRecord(rkey=rkey, cid=cid, value=dict(value))

    def _swap(
        self, method: str, body: dict[str, WireJsonValue], where: str
    ) -> WireJsonValue:
        """Send a write that requires the record's current CID.

        Lairs' write client does not expose ``swapRecord``, so the request is
        posted directly.

        Parameters
        ----------
        method : str
            The XRPC method.
        body : dict[str, WireJsonValue]
            Its input, with ``swapRecord``.
        where : str
            The record's AT-URI, for messages.

        Returns
        -------
        WireJsonValue
            The PDS's answer.

        Raises
        ------
        PackageIndexError
            If the record has another CID, or the PDS refuses the write.
        """
        try:
            response = self.client.post(f"{self.endpoint}/xrpc/{method}", json=body)
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as error:
            try:
                failure = error.response.json()
            except ValueError:
                failure = None
            if isinstance(failure, dict) and failure.get("error") == "InvalidSwap":
                raise PackageIndexError(
                    f"{where}: the record changed; retry the edit"
                ) from error
            raise PackageIndexError(f"{where}: {error}") from error
        except (httpx.RequestError, ValueError) as error:
            raise PackageIndexError(f"{where}: {error}") from error

    def delete_record(
        self, collection: str, rkey: str, *, swap_record: str | None = None
    ) -> None:
        """Delete the record at a key.

        Parameters
        ----------
        collection : str
            The collection NSID.
        rkey : str
            The record key.
        swap_record : str | None
            The CID the record must have; the record is deleted whatever its
            CID when ``None``, and deleting an absent record then succeeds.

        Raises
        ------
        PackageIndexError
            If the record has another CID, or the PDS refuses the write.
        """
        where = f"at://{self._did}/{collection}/{rkey}"
        if swap_record is None:
            writer = WriteClient(self.endpoint, self._did, client=self.client)
            try:
                writer.delete_record(collection, rkey)
            except WriteError as error:
                raise PackageIndexError(f"{where}: {error}") from error
            return
        self._swap(
            "com.atproto.repo.deleteRecord",
            {
                "repo": self._did,
                "collection": collection,
                "rkey": rkey,
                "swapRecord": swap_record,
            },
            where,
        )

    def collections(self) -> tuple[str, ...]:
        """Every collection the repository holds a record of.

        Returns
        -------
        tuple[str, ...]
            The collection NSIDs, sorted.

        Raises
        ------
        PackageIndexError
            If the PDS cannot be reached or refuses the description.
        """
        reader = PdsClient(self.endpoint, client=self.client)
        try:
            return tuple(sorted(reader.describe_repo(self._did).collections))
        except (httpx.HTTPError, ValueError) as error:
            raise PackageIndexError(
                f"describing at://{self._did} on {self.endpoint}: {error}"
            ) from error


def open_repository(url: str) -> PdsRepository:
    """Reach the repository an account's ``at://`` URL names, for reading.

    Parameters
    ----------
    url : str
        ``at://<did-or-handle>``.

    Returns
    -------
    PdsRepository
        The repository, on the PDS its DID document names.

    Raises
    ------
    PackageIndexError
        If the identity does not resolve.
    """
    actor = actor_of(url)
    try:
        with IdentityResolver() as resolver:
            identity = resolver.resolve(actor)
    except IdentityError as error:
        raise PackageIndexError(f"{url}: {error}") from error
    return PdsRepository(
        identity.did, identity.pds_endpoint, handle=identity.handle or ""
    )


def open_owned_repository(url: str | None = None) -> PdsRepository:
    """Reach the repository an account's ``at://`` URL names, signed in as its owner.

    The account is the one `IDENTIFIER_VARIABLE` and `PASSWORD_VARIABLE`
    name (an app password), else the session ``lairs login`` saved.

    Parameters
    ----------
    url : str
        ``at://<did-or-handle>``.

    Returns
    -------
    PdsRepository
        The repository, with a client that carries the session.

    Raises
    ------
    PackageIndexError
        If no account is signed in, or the account does not own the
        repository the URL names.
    """
    actor = actor_of(url) if url is not None else None
    session, store = _configured_session()
    if session is None:
        raise PackageIndexError(
            f"writing to {url or 'an atproto repository'} needs a signed-in account. "
            f"Set {IDENTIFIER_VARIABLE} and {PASSWORD_VARIABLE} (an app password), "
            "or run qvr login."
        )
    if actor is not None and actor not in (session.did, session.handle):
        raise PackageIndexError(
            f"{url} is not the signed-in account's repository ({session.did}); "
            "an atproto repository is written only by its owner"
        )
    return PdsRepository(
        session.did,
        session.pds_endpoint,
        handle=session.handle or "",
        client=authed_client(session, store=store),
    )


def _configured_session() -> tuple[Session | None, SessionStore | None]:
    identifier = os.environ.get(IDENTIFIER_VARIABLE, "")
    password = os.environ.get(PASSWORD_VARIABLE, "")
    if bool(identifier) != bool(password):
        raise PackageIndexError(
            f"set both {IDENTIFIER_VARIABLE} and {PASSWORD_VARIABLE}, or neither to use qvr login"
        )
    if identifier and password:
        try:
            return login(identifier, password), None
        except (httpx.HTTPError, IdentityError) as error:
            raise PackageIndexError(f"signing in as {identifier}: {error}") from error
    store = SessionStore()
    try:
        return store.load(), store
    except (OSError, ValueError) as error:
        raise PackageIndexError(
            "could not read the stored atproto session. Run qvr login."
        ) from error


def login_identity() -> tuple[str, str, str, str]:
    """Return the active handle, DID, PDS, and source of credentials."""
    session, store = _configured_session()
    if session is None:
        raise PackageIndexError("no publisher is signed in. Run qvr login.")
    return (
        session.handle or "",
        session.did,
        session.pds_endpoint,
        ("saved session" if store is not None else "environment"),
    )


def delete_login() -> bool:
    """Remove the shared saved atproto session."""
    try:
        return SessionStore().delete()
    except OSError as error:
        raise PackageIndexError(
            "could not remove the stored atproto session"
        ) from error


def save_login(identifier: str, password: str) -> str:
    """Authenticate with an app password and store only the resulting session."""
    try:
        session = login(identifier, password)
    except (httpx.HTTPError, IdentityError) as error:
        raise PackageIndexError(f"signing in as {identifier}: {error}") from error
    try:
        SessionStore().save(session.with_(password=None))
    except OSError as error:
        raise PackageIndexError("could not save the atproto session") from error
    return session.did


__all__ = ["PdsRepository", "open_owned_repository", "open_repository"]
