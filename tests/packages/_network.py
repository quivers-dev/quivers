"""A fake atproto network: every account's records, served over XRPC by one PDS.

`FakeNetwork` is an ``httpx.MockTransport`` that lairs' real XRPC clients
talk to, so records go through the same code paths as on a live PDS. Every
record written through ``createRecord`` or ``putRecord`` to a collection that
has a lexicon in the repository's ``lexicons/`` tree is validated against it
(`tests.packages._lexicons.assert_valid`); a test that writes a record of a
later lexicon version on purpose turns that off with ``validate_writes``.

Accounts: three publishers (alice, bob, carol) and two indexes (index, the
default the tests trust, and ``other-index``, which no manifest names).
Record CIDs have the real CIDv1 shape (`tests.packages._lexicons.content_cid`).
``deleteRecord`` and ``describeRepo`` are served as well, so tests can delete a
record and list an account's collections the way an account would.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest

from quivers.packages import atindex
from quivers.packages._atproto_transport import PdsRepository
from quivers.packages.atrepo import JsonObject, actor_of
from quivers.packages.index import PackageIndexError
from tests.packages._lexicons import assert_valid, content_cid, lexicon_path
from tests.packages._support import isolate_git

ALICE = "did:plc:alice"
BOB = "did:plc:bob"
CAROL = "did:plc:carol"
INDEX_DID = "did:plc:index"
OTHER_INDEX_DID = "did:plc:otherindex"
HANDLES = {
    "alice.test": ALICE,
    "bob.test": BOB,
    "carol.test": CAROL,
    "index.test": INDEX_DID,
    "other-index.test": OTHER_INDEX_DID,
}
INDEX = "at://index.test"
ENDPOINT = "https://pds.test"


class FakeNetwork:
    """Every account's records, served over XRPC by one PDS."""

    def __init__(self) -> None:
        self.records: dict[tuple[str, str, str], tuple[str, JsonObject]] = {}
        self.handles: dict[str, str] = dict(HANDLES)
        self.page_size_seen: list[int] = []
        self.validate_writes = True
        self.client = httpx.Client(transport=httpx.MockTransport(self.handle))

    def did(self, actor: str | None) -> str | None:
        if actor is None:
            return None
        if actor.startswith("did:"):
            return actor if actor in HANDLES.values() else None
        return self.handles.get(actor)

    def handle(self, request: httpx.Request) -> httpx.Response:
        method = request.url.path.removeprefix("/xrpc/")
        params = request.url.params
        if method == "com.atproto.repo.listRecords":
            did = self.did(params.get("repo"))
            if did is None:
                return httpx.Response(400, json={"error": "RepoNotFound"})
            collection = params["collection"]
            limit = int(params.get("limit", "50"))
            self.page_size_seen.append(limit)
            keys = sorted(
                rkey
                for owner, kind, rkey in self.records
                if owner == did and kind == collection
            )
            cursor = params.get("cursor")
            if cursor is not None:
                keys = [key for key in keys if key > cursor]
            page = keys[:limit]
            body: JsonObject = {
                "records": [self._record(did, collection, rkey) for rkey in page]
            }
            if len(keys) > limit:
                body["cursor"] = page[-1]
            return httpx.Response(200, json=body)
        if method == "com.atproto.repo.getRecord":
            did = self.did(params.get("repo"))
            key = (did or "", params["collection"], params["rkey"])
            if did is None or key not in self.records:
                return httpx.Response(400, json={"error": "RecordNotFound"})
            return httpx.Response(200, json=self._record(*key))
        if method in ("com.atproto.repo.createRecord", "com.atproto.repo.putRecord"):
            payload = json.loads(request.content)
            did = self.did(payload["repo"])
            if did is None:
                return httpx.Response(401, json={"error": "AuthRequired"})
            key = (did, payload["collection"], payload["rkey"])
            if method.endswith("createRecord") and key in self.records:
                return httpx.Response(400, json={"error": "InvalidRequest"})
            if (
                "swapRecord" in payload
                and self.records.get(key, (None,))[0] != payload["swapRecord"]
            ):
                return httpx.Response(400, json={"error": "InvalidSwap"})
            if self.validate_writes and lexicon_path(payload["collection"]).is_file():
                # Every record a command writes must satisfy its lexicon.
                assert_valid(payload["collection"], payload["record"])
            self.put(*key, payload["record"])
            return httpx.Response(200, json=self._record(*key))
        if method == "com.atproto.repo.deleteRecord":
            payload = json.loads(request.content)
            did = self.did(payload["repo"])
            if did is None:
                return httpx.Response(401, json={"error": "AuthRequired"})
            key = (did, payload["collection"], payload["rkey"])
            if (
                "swapRecord" in payload
                and self.records.get(key, (None,))[0] != payload["swapRecord"]
            ):
                return httpx.Response(400, json={"error": "InvalidSwap"})
            self.records.pop(key, None)
            return httpx.Response(200, json={})
        if method == "com.atproto.repo.describeRepo":
            did = self.did(params.get("repo"))
            if did is None:
                return httpx.Response(400, json={"error": "RepoNotFound"})
            held = sorted({kind for owner, kind, _ in self.records if owner == did})
            return httpx.Response(
                200, json={"did": did, "handle": "", "collections": held}
            )
        return httpx.Response(501, json={"error": "MethodNotImplemented"})

    def put(self, did: str, collection: str, rkey: str, value: JsonObject) -> None:
        self.records[(did, collection, rkey)] = (content_cid(value), value)

    def delete(self, did: str, collection: str, rkey: str) -> None:
        del self.records[(did, collection, rkey)]

    def value(self, did: str, collection: str, rkey: str) -> JsonObject:
        return self.records[(did, collection, rkey)][1]

    def cid(self, did: str, collection: str, rkey: str) -> str:
        return self.records[(did, collection, rkey)][0]

    def keys(self, did: str, collection: str) -> tuple[str, ...]:
        return tuple(
            sorted(
                rkey
                for owner, kind, rkey in self.records
                if owner == did and kind == collection
            )
        )

    def _record(self, did: str, collection: str, rkey: str) -> JsonObject:
        cid, value = self.records[(did, collection, rkey)]
        return {"uri": f"at://{did}/{collection}/{rkey}", "cid": cid, "value": value}

    def repository(self, actor: str) -> PdsRepository:
        did = self.did(actor)
        if did is None:
            raise PackageIndexError(f"{actor} does not resolve")
        handle = next(name for name, owner in HANDLES.items() if owner == did)
        return PdsRepository(did, ENDPOINT, handle=handle, client=self.client)


def fake_network(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Iterator[FakeNetwork]:
    """A fake network that `atindex.connect_repository` reaches.

    A test module turns it into its ``network`` fixture with
    ``yield from fake_network(monkeypatch, tmp_path)``.
    """
    isolate_git(monkeypatch, tmp_path)
    fake = FakeNetwork()
    monkeypatch.setattr(
        atindex, "connect_repository", lambda url: fake.repository(actor_of(url))
    )
    yield fake
    fake.client.close()
