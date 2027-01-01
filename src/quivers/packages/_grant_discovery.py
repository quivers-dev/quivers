"""Discover publishers through a relay and read requests from public PDSes."""

from __future__ import annotations

import ipaddress
import socket
from collections.abc import Iterator
from contextlib import contextmanager

import httpx
from lairs.atproto import IdentityError, IdentityResolver

from quivers.packages._atproto_transport import PdsRepository
from quivers.packages._grant_requests import REQUEST_COLLECTIONS
from quivers.packages.atnames import is_did
from quivers.packages.index import PackageIndexError


class _PublicTransport(httpx.HTTPTransport):
    """Pin each untrusted DID document and PDS request to a public HTTPS address."""

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        url = request.url
        if url.scheme != "https" or url.userinfo or not url.host:
            raise PackageIndexError("grant discovery requires public HTTPS endpoints")
        addresses = socket.getaddrinfo(
            url.host, url.port or 443, type=socket.SOCK_STREAM
        )
        for *_, address in addresses:
            ip = ipaddress.ip_address(address[0])
            if ip.is_global and not ip.is_multicast:
                # Keep the Host header and certificate check bound to the original host.
                request.extensions["sni_hostname"] = url.host
                request.url = url.copy_with(host=str(ip))
                try:
                    return super().handle_request(request)
                finally:
                    request.url = url
        raise PackageIndexError("grant discovery refused a non-public host")


def _holders(client: httpx.Client, url: str, collection: str) -> Iterator[str]:
    """The DIDs a relay lists as holding records of a collection.

    Parameters
    ----------
    client : httpx.Client
        The client to ask the relay with.
    url : str
        The relay's ``listReposByCollection`` endpoint.
    collection : str
        The collection's NSID.

    Yields
    ------
    str
        One DID, page after page.

    Raises
    ------
    PackageIndexError
        If a response is not a page of repositories or repeats a cursor.
    httpx.HTTPError
        If the relay does not answer.
    """
    params = {"collection": collection}
    cursors: set[str] = set()
    while True:
        response = client.get(url, params=params)
        response.raise_for_status()
        body = response.json()
        if not isinstance(body, dict) or not isinstance(body.get("repos"), list):
            raise PackageIndexError("invalid relay response for grant requests")
        for repo in body["repos"]:
            did = repo.get("did") if isinstance(repo, dict) else None
            if isinstance(did, str) and is_did(did):
                yield did
        cursor = body.get("cursor")
        if not cursor:
            return
        if not isinstance(cursor, str) or cursor in cursors:
            raise PackageIndexError("invalid relay cursor for grant requests")
        cursors.add(cursor)
        params["cursor"] = cursor


def discover(relay: str) -> Iterator[str]:
    """The accounts that hold a request for a package's or a workspace's name.

    Parameters
    ----------
    relay : str
        The relay's URL.

    Yields
    ------
    str
        One candidate DID, once across both collections and every page.

    Raises
    ------
    PackageIndexError
        If the relay does not answer or its response is malformed.
    """
    url = relay.rstrip("/") + "/xrpc/com.atproto.sync.listReposByCollection"
    seen: set[str] = set()
    try:
        with httpx.Client(timeout=20) as client:
            for collection in REQUEST_COLLECTIONS.values():
                for did in _holders(client, url, collection):
                    if did not in seen:
                        seen.add(did)
                        yield did
    except (httpx.HTTPError, ValueError) as error:
        raise PackageIndexError("could not list grant requests on the relay") from error


@contextmanager
def discovered_repository(did: str) -> Iterator[PdsRepository]:
    """Resolve an untrusted publisher with a separate unauthenticated client."""
    transport = _PublicTransport(limits=httpx.Limits(max_keepalive_connections=0))
    try:
        with httpx.Client(transport=transport, trust_env=False) as client:
            with IdentityResolver(client=client) as resolver:
                identity = resolver.resolve(did)
            yield PdsRepository(did, identity.pds_endpoint, client=client)
    except (IdentityError, httpx.HTTPError, ValueError, OSError) as error:
        raise PackageIndexError(f"could not scan requests for {did}") from error


__all__: list[str] = []
