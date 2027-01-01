"""The names packages and workspaces are reached by.

A package belongs to a workspace or to none. Its name (`PackageName`) is the
member name, the first segment of its module paths, together with the name of
its workspace when it has one::

    logics/worlds      the member worlds of the workspace logics
    counts             a package of no workspace

Published to atproto, it is identified by its publisher's DID and that name,
written as the AT-URI of its package record, whose key joins the two parts
with a period::

    at://did:plc:abc123/dev.quivers.package.package/logics.worlds
    at://did:plc:abc123/dev.quivers.package.package/counts

A manifest or a command names a package by a package reference, which is the
name alone (looked up in an index) or the name after its publisher's handle
or DID::

    name       = [a-z_][a-z0-9_]{0,127}
    package    = name | name "/" name
    publisher  = handle | did
    reference  = package | "@" publisher "/" package
    workspace  = name | "@" publisher "/" name
    release    = reference "@" N.N.N

A name holds neither a period, a colon, nor a slash, a handle always holds a
period, and a DID always holds a colon, so every form splits in one way.
``qvr lock`` resolves a handle to a DID once and records the DID form.

This module holds that syntax and the record collections, and imports nothing
else of quivers, so the manifest reader can check references without reaching
the network layer.
"""

from __future__ import annotations

import re
from typing import Literal

import didactic.api as dx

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

REQUEST_COLLECTION = "dev.quivers.package.grantRequest"
"""A publisher's requests that an index grant a package of no workspace its name."""

ENTRY_COLLECTION = "dev.quivers.index.entry"
"""The record collection of an index's grants of names to packages of no workspace."""

WORKSPACE_ENTRY_COLLECTION = "dev.quivers.index.workspaceEntry"
"""The record collection of an index's grants of names to workspaces."""

WORKSPACE_COLLECTION = "dev.quivers.workspace.workspace"
"""The record collection of workspaces, one record per workspace per publisher."""

WORKSPACE_RELEASE_COLLECTION = "dev.quivers.workspace.release"
"""The record collection of published workspace releases."""

WORKSPACE_METADATA_COLLECTION = "dev.quivers.workspace.metadata"
"""The publisher's editable catalog metadata for a workspace."""

WORKSPACE_REQUEST_COLLECTION = "dev.quivers.workspace.grantRequest"
"""A publisher's requests that an index grant a workspace its name."""

SUCCESSION_COLLECTION = "dev.quivers.package.succession"
"""Claims, in a successor's repository, that a publication of another account and
one in this repository are one package or workspace."""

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

PROFILE_COLLECTION = "dev.quivers.actor.profile"
"""The publisher's public profile."""

COLLECTIONS: tuple[str, ...] = (
    PROFILE_COLLECTION,
    ENTRY_COLLECTION,
    WORKSPACE_ENTRY_COLLECTION,
    ATTESTATION_COLLECTION,
    PACKAGE_COLLECTION,
    COLLECTION,
    METADATA_COLLECTION,
    YANK_COLLECTION,
    REQUEST_COLLECTION,
    SUCCESSION_COLLECTION,
    DERIVATION_COLLECTION,
    WORKSPACE_COLLECTION,
    WORKSPACE_RELEASE_COLLECTION,
    WORKSPACE_METADATA_COLLECTION,
    WORKSPACE_REQUEST_COLLECTION,
    WORKSPACE_DERIVATION_COLLECTION,
    ENDORSEMENT_COLLECTION,
    REVOCATION_COLLECTION,
)
"""Every record collection the Quivers lexicons define."""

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
_NAME = re.compile(r"[a-z_][a-z0-9_]{0,127}")
_VERSION = re.compile(r"(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}")
NAME_RULE = (
    "a name is a lowercase identifier (letters, digits, underscores) of at most "
    "128 characters"
)
"""What a name is, as refusals say it."""


class PackageName(dx.Model):
    """A package's name: its member name and its workspace, if it has one.

    Parameters
    ----------
    member : str
        The package's own name, the first segment of its module paths and
        the name its manifest declares.
    workspace : str
        The name of the workspace the package belongs to; empty for a
        package of no workspace.
    """

    member: str
    workspace: str = ""

    @dx.validates("member")
    def _check_member(self, value: str) -> str:
        """Refuse a member name that is not a name.

        Parameters
        ----------
        value : str
            The member name.

        Returns
        -------
        str
            The same name.

        Raises
        ------
        ValueError
            If it is not a name.
        """
        if not is_name(value):
            raise ValueError(f"{value!r} is not a package name: {NAME_RULE}")
        return value

    @dx.validates("workspace")
    def _check_workspace(self, value: str) -> str:
        """Refuse a workspace name that is neither empty nor a name.

        Parameters
        ----------
        value : str
            The workspace's name.

        Returns
        -------
        str
            The same name.

        Raises
        ------
        ValueError
            If it is neither empty nor a name.
        """
        if value and not is_name(value):
            raise ValueError(f"{value!r} is not a workspace name: {NAME_RULE}")
        return value

    def key(self) -> str:
        """The record key of the package, its metadata, and the stem of its versions'.

        Returns
        -------
        str
            ``<workspace>.<member>``, or ``<member>`` for a package of no
            workspace.
        """
        return f"{self.workspace}.{self.member}" if self.workspace else self.member

    def render(self) -> str:
        """The name as a reference, a manifest, and every message write it.

        Returns
        -------
        str
            ``<workspace>/<member>``, or ``<member>`` for a package of no
            workspace.
        """
        return f"{self.workspace}/{self.member}" if self.workspace else self.member


def is_name(text: str) -> bool:
    """Whether a string can name a package or a workspace.

    Parameters
    ----------
    text : str
        The string.

    Returns
    -------
    bool
        Whether it is ``[a-z_][a-z0-9_]*`` and at most 128 characters long.
    """
    return _NAME.fullmatch(text) is not None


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


def _split_name(text: str, separator: str) -> PackageName | None:
    """The package name two parts joined by a separator, or one part, spell.

    Parameters
    ----------
    text : str
        The name.
    separator : str
        What stands between a workspace and a member.

    Returns
    -------
    PackageName | None
        The name, or ``None`` when the text is not one.
    """
    parts = text.split(separator)
    if len(parts) > 2 or not all(is_name(part) for part in parts):
        return None
    return PackageName(member=parts[-1], workspace=parts[0] if len(parts) == 2 else "")


def parse_package_name(text: str) -> PackageName:
    """Read a package name without a publisher.

    Parameters
    ----------
    text : str
        ``<workspace>/<member>``, or ``<name>`` for a package of no workspace.

    Returns
    -------
    PackageName
        The name.

    Raises
    ------
    ValueError
        If the text is not one or two names joined by ``/``.
    """
    found = _split_name(text, "/")
    if found is None:
        raise ValueError(
            f"{text!r} is not a package name: write <workspace>/<member>, or <name> "
            f"for a package of no workspace; {NAME_RULE}"
        )
    return found


def package_name_of_key(key: str) -> PackageName:
    """The package a package record's key names.

    Parameters
    ----------
    key : str
        ``<workspace>.<member>``, or ``<name>`` for a package of no workspace.

    Returns
    -------
    PackageName
        The name.

    Raises
    ------
    ValueError
        If the key is not one or two names joined by ``.``.
    """
    found = _split_name(key, ".")
    if found is None:
        raise ValueError(
            f"{key!r} is not a package's record key: a package is keyed "
            "<workspace>.<member>, or <name> when it belongs to no workspace; "
            f"{NAME_RULE}"
        )
    return found


def split_version_key(key: str) -> tuple[PackageName, str]:
    """The package and the version text a version record's key names.

    Parameters
    ----------
    key : str
        ``<workspace>.<member>:<version>``, or ``<name>:<version>`` for a
        package of no workspace.

    Returns
    -------
    tuple[PackageName, str]
        The package and the version as the key writes it.

    Raises
    ------
    ValueError
        If the key has no version or does not name a package.
    """
    name, colon, version = key.partition(":")
    if not colon or not version:
        raise ValueError(
            f"{key!r} is not a version's record key: a version is keyed by its "
            "package's key, a colon, and the version"
        )
    return package_name_of_key(name), version


def package_uri(did: str, name: PackageName) -> str:
    """The AT-URI of a package: its publisher's DID and its name.

    Parameters
    ----------
    did : str
        The publisher's DID.
    name : PackageName
        The package's name.

    Returns
    -------
    str
        ``at://<did>/dev.quivers.package.package/<key>``.
    """
    return f"{SCHEME}{did}/{PACKAGE_COLLECTION}/{name.key()}"


def split_package_uri(uri: str) -> tuple[str, PackageName]:
    """The publisher's DID and the package's name a package AT-URI names.

    Parameters
    ----------
    uri : str
        ``at://<did>/dev.quivers.package.package/<key>``.

    Returns
    -------
    tuple[str, PackageName]
        The DID and the name.

    Raises
    ------
    ValueError
        If the URI is not a package record's AT-URI in DID form.
    """
    did, _, rest = uri.removeprefix(SCHEME).partition("/")
    collection, _, key = rest.partition("/")
    name = _split_name(key, ".")
    if (
        not uri.startswith(SCHEME)
        or not is_did(did)
        or collection != PACKAGE_COLLECTION
        or name is None
    ):
        raise ValueError(
            f"{uri} is not a package's AT-URI: a package is "
            f"at://<did>/{PACKAGE_COLLECTION}/<workspace>.<member>, or .../<name> when "
            "it belongs to no workspace, named by its publisher's DID"
        )
    return did, name


def _split_publisher(text: str) -> tuple[str, str] | None:
    """The publisher and the rest of a reference.

    A DID and a handle hold no slash, so the publisher of an ``@`` reference
    ends at the first one.

    Parameters
    ----------
    text : str
        The reference.

    Returns
    -------
    tuple[str, str] | None
        The publisher, empty for a reference without ``@``, and the text
        after it; ``None`` when what follows ``@`` is not a handle or a DID
        and a slash.
    """
    if not text.startswith("@"):
        return "", text
    actor, slash, rest = text[1:].partition("/")
    return (actor, rest) if slash and is_actor(actor) else None


def parse_package_reference(text: str) -> tuple[str, PackageName]:
    """The publisher and the package a package reference names.

    Parameters
    ----------
    text : str
        ``<package>`` or ``@<handle-or-did>/<package>``, where the package is
        ``<workspace>/<member>``, or ``<name>`` for a package of no
        workspace.

    Returns
    -------
    tuple[str, PackageName]
        The publisher (a handle or a DID; empty when the reference names
        none) and the package.

    Raises
    ------
    ValueError
        If the text has no such form.
    """
    found = _split_publisher(text)
    name = _split_name(found[1], "/") if found is not None else None
    if found is None or name is None:
        raise ValueError(
            f"{text!r} is not a package reference: write <workspace>/<member> (or "
            "<name> for a package of no workspace), alone or after @<handle>/ or "
            "@<did>/, e.g. @alice.example/logics/worlds"
        )
    return found[0], name


def split_release_reference(text: str) -> tuple[str, str]:
    """The reference and the version a release reference joins.

    No handle, DID, or name holds ``@``, so the version follows the last one
    that does not begin the text.

    Parameters
    ----------
    text : str
        A package or workspace reference, alone or followed by ``@N.N.N``.

    Returns
    -------
    tuple[str, str]
        The reference, for `parse_package_reference` or
        `parse_workspace_reference`, and the version's text, empty when the
        reference stands alone.

    Raises
    ------
    ValueError
        If what follows the reference is not a version.
    """
    reference, at, version = text.rpartition("@")
    if not reference:
        return text, ""
    if _VERSION.fullmatch(version) is None:
        raise ValueError(
            f"{text!r} is not a release reference: {version!r} is not a version, "
            "which is MAJOR.MINOR.PATCH, e.g. @alice.example/logics/worlds@1.0.0"
        )
    return reference, version


def parse_workspace_reference(text: str) -> tuple[str, str]:
    """The publisher and the workspace a workspace reference names.

    Parameters
    ----------
    text : str
        ``<name>`` or ``@<handle-or-did>/<name>``.

    Returns
    -------
    tuple[str, str]
        The publisher (a handle or a DID; empty when the reference names
        none) and the workspace's name.

    Raises
    ------
    ValueError
        If the text has no such form. One that names a member of a workspace
        is refused as a package reference.
    """
    found = _split_publisher(text)
    name = _split_name(found[1], "/") if found is not None else None
    if found is None or name is None:
        raise ValueError(
            f"{text!r} is not a workspace reference: write <name>, @<handle>/<name>, "
            "or @<did>/<name>, e.g. @alice.example/logics"
        )
    if name.workspace:
        raise ValueError(
            f"{text!r} names the package {name.member} of the workspace "
            f"{name.workspace}, not a workspace"
        )
    return found[0], name.member


__all__ = [
    "ATTESTATION_COLLECTION",
    "COLLECTION",
    "COLLECTIONS",
    "DERIVATION_COLLECTION",
    "DISCOVERY_ANCHOR",
    "ENDORSEMENT_COLLECTION",
    "ENTRY_COLLECTION",
    "GRANT_STATUSES",
    "GrantStatus",
    "NAME_RULE",
    "METADATA_COLLECTION",
    "PACKAGE_COLLECTION",
    "PROFILE_COLLECTION",
    "PROVENANCE_DEFS",
    "PackageName",
    "REQUEST_COLLECTION",
    "REVOCATION_COLLECTION",
    "SCHEME",
    "SUCCESSION_COLLECTION",
    "WORKSPACE_COLLECTION",
    "WORKSPACE_DERIVATION_COLLECTION",
    "WORKSPACE_ENTRY_COLLECTION",
    "WORKSPACE_METADATA_COLLECTION",
    "WORKSPACE_RELEASE_COLLECTION",
    "WORKSPACE_REQUEST_COLLECTION",
    "YANK_COLLECTION",
    "grant_status",
    "is_actor",
    "is_did",
    "is_name",
    "package_name_of_key",
    "package_uri",
    "parse_package_name",
    "parse_package_reference",
    "parse_workspace_reference",
    "split_package_uri",
    "split_release_reference",
    "split_version_key",
]
