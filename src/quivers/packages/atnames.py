"""The names atproto packages are reached by.

A package published to atproto is identified by its publisher's DID and its
name, written as the AT-URI of its package record::

    at://did:plc:abc123/dev.quivers.package.package/worlds

A manifest may name it by its publisher's handle instead, as a package
reference, ``@alice.example/worlds``; ``qvr lock`` resolves the handle to a
DID once and records the DID form. This module holds that syntax and the
record collections, and imports nothing else of quivers, so the manifest
reader can check references without reaching the network layer.
"""

from __future__ import annotations

import re
from typing import Literal

SCHEME = "at://"
"""The URL prefix of atproto accounts and records."""

DISCOVERY_ANCHOR = "https://quivers.dev/packages/"
"""Stable backlink target used to discover publications independently of grants."""

COLLECTION = "dev.quivers.package.version"
"""The record collection (lexicon NSID) of published package versions."""

YANK_COLLECTION = "dev.quivers.package.yank"
"""The publisher's per-version availability records."""

PACKAGE_COLLECTION = "dev.quivers.package.package"
"""The record collection of packages, one record per package per publisher."""

METADATA_COLLECTION = "dev.quivers.package.metadata"
"""The publisher's editable catalog metadata for a package."""

ENTRY_COLLECTION = "dev.quivers.index.entry"
"""The record collection of an index's grants of names to packages."""

WORKSPACE_COLLECTION = "dev.quivers.workspace.workspace"
"""The record collection of workspaces, one record per workspace per publisher."""

WORKSPACE_RELEASE_COLLECTION = "dev.quivers.workspace.release"
"""The record collection of published workspace releases."""

SUCCESSION_COLLECTION = "dev.quivers.package.succession"
"""Claims, in a successor's repository, that a publication of another account and
one of the same name in this repository are one package or workspace."""

DERIVATION_COLLECTION = "dev.quivers.package.derivation"
"""Claims relating the exported symbols of target releases to those of source
releases (or to files at a commit) that they were derived from."""

WORKSPACE_DERIVATION_COLLECTION = "dev.quivers.workspace.derivation"
"""Claims that a workspace release was factored, gathered, or merged from others."""

ENDORSEMENT_COLLECTION = "dev.quivers.provenance.endorsement"
"""A party's agreement with a provenance claim, pinning it by CID."""

REVOCATION_COLLECTION = "dev.quivers.provenance.revocation"
"""Withdrawals of an account's own claims, endorsements, or attestations."""

ATTESTATION_COLLECTION = "dev.quivers.index.attestation"
"""An index's attestation to, or dispute of, a provenance claim."""

PROVENANCE_DEFS = "dev.quivers.provenance.defs"
"""The lexicon of definitions the provenance claims share."""

type GrantStatus = Literal["active", "deprecated", "transferred"]
"""Where an index's grant of a name stands: in use, discouraged, or transferred
(recorded by an index that granted the name before an established succession
joined the package to another publication; resolution follows successions from
the granted package either way)."""

GRANT_STATUSES: tuple[GrantStatus, ...] = ("active", "deprecated", "transferred")
"""Every grant status, in the order the lexicon lists them."""

_DID = re.compile(r"did:[a-z]+:[A-Za-z0-9._:%-]+")
_LABEL = r"[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?"
_HANDLE = re.compile(rf"{_LABEL}(?:\.{_LABEL})+")
_NAME = re.compile(r"[a-z_][a-z0-9_]*")


def grant_status(text: str) -> GrantStatus:
    """Read a grant status.

    Parameters
    ----------
    text : str
        The status as a record or a lockfile writes it.

    Returns
    -------
    GrantStatus
        The status.

    Raises
    ------
    ValueError
        If the text is not one of `GRANT_STATUSES`.
    """
    for status in GRANT_STATUSES:
        if status == text:
            return status
    raise ValueError(f"status {text!r} is not one of " + ", ".join(GRANT_STATUSES))


def is_did(actor: str) -> bool:
    """Whether an actor is spelled as a DID.

    Parameters
    ----------
    actor : str
        A DID or a handle.

    Returns
    -------
    bool
        Whether it is a DID (``did:<method>:<identifier>``).
    """
    return _DID.fullmatch(actor) is not None


def is_actor(actor: str) -> bool:
    """Whether a string is a DID or a handle.

    Parameters
    ----------
    actor : str
        The string.

    Returns
    -------
    bool
        Whether it is a DID, or a handle (a domain name of two or more
        labels).
    """
    return is_did(actor) or _HANDLE.fullmatch(actor) is not None


def package_uri(did: str, name: str) -> str:
    """The AT-URI of a package: its publisher's DID and its name.

    Parameters
    ----------
    did : str
        The publisher's DID.
    name : str
        The package's name.

    Returns
    -------
    str
        ``at://<did>/dev.quivers.package.package/<name>``.
    """
    return f"{SCHEME}{did}/{PACKAGE_COLLECTION}/{name}"


def split_package_uri(uri: str) -> tuple[str, str]:
    """The publisher's DID and the package's name a package AT-URI names.

    Parameters
    ----------
    uri : str
        ``at://<did>/dev.quivers.package.package/<name>``.

    Returns
    -------
    tuple[str, str]
        The DID and the name.

    Raises
    ------
    ValueError
        If the URI is not a package record's AT-URI in DID form.
    """
    did, _, rest = uri.removeprefix(SCHEME).partition("/")
    collection, _, name = rest.partition("/")
    if (
        not uri.startswith(SCHEME)
        or not is_did(did)
        or collection != PACKAGE_COLLECTION
        or _NAME.fullmatch(name) is None
    ):
        raise ValueError(
            f"{uri} is not a package's AT-URI: a package is "
            f"at://<did>/{PACKAGE_COLLECTION}/<name>, named by its publisher's DID"
        )
    return did, name


def parse_package_reference(text: str) -> tuple[str, str]:
    """The publisher and the name a package reference names.

    Parameters
    ----------
    text : str
        ``@<handle-or-did>/<name>``, as a manifest's ``package`` key
        writes it.

    Returns
    -------
    tuple[str, str]
        The publisher (a handle or a DID) and the package's name.

    Raises
    ------
    ValueError
        If the text is not ``@`` followed by a handle or a DID, ``/``, and a
        package name.
    """
    actor, slash, name = text.removeprefix("@").rpartition("/")
    if (
        not text.startswith("@")
        or not slash
        or not is_actor(actor)
        or _NAME.fullmatch(name) is None
    ):
        raise ValueError(
            f"{text!r} is not a package reference: write @<handle>/<name> or "
            "@<did>/<name>, e.g. @alice.example/worlds"
        )
    return actor, name


__all__ = [
    "ATTESTATION_COLLECTION",
    "COLLECTION",
    "DERIVATION_COLLECTION",
    "ENDORSEMENT_COLLECTION",
    "ENTRY_COLLECTION",
    "PROVENANCE_DEFS",
    "REVOCATION_COLLECTION",
    "SUCCESSION_COLLECTION",
    "WORKSPACE_COLLECTION",
    "WORKSPACE_DERIVATION_COLLECTION",
    "WORKSPACE_RELEASE_COLLECTION",
    "GRANT_STATUSES",
    "METADATA_COLLECTION",
    "GrantStatus",
    "PACKAGE_COLLECTION",
    "SCHEME",
    "grant_status",
    "is_actor",
    "is_did",
    "package_uri",
    "parse_package_reference",
    "split_package_uri",
]
