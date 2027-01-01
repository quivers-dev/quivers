"""Rewrite package sources so that they name packages with their workspaces.

``qvr migrate --manifests`` reads a workspace or a package whose manifests name
the member of a workspace by its member name alone, and writes the qualified name
``<workspace>/<member>`` wherever a package is named:

* the dependencies of each ``qvr.toml``, whose ``quivers`` constraint is raised
  to the first release that reads such a name;
* ``qvr-workspace.toml``, which gains the workspace's name, and
  ``.github/qvr-ci.toml``, which loses it;
* the sources and targets of the claim declarations below ``.github``;
* the package references, commands, manifest fragments, and record URIs of each
  ``README.md`` and literate module, outside its QVR blocks.

Which workspace a package belongs to is read from the sources being migrated,
from the other checkouts given, and then from the workspace releases its
publisher has published. A package no workspace lists keeps its name when its
publisher has published it, and is reported. One that is not published either,
or that two workspaces list, is refused, and then no file is written.

A lockfile of an earlier layout supplies the versions and git commits the new
one prefers. Its record CIDs are not read: the new lockfile pins the records
found when it is written.
"""

from __future__ import annotations

import json
import re
import tomllib
from collections.abc import Callable, Iterable, Iterator, Mapping, MutableMapping
from pathlib import Path

import didactic.api as dx
import tomlkit
from packaging.specifiers import SpecifierSet
from tomlkit.exceptions import TOMLKitError
from tomlkit.items import Item

from quivers._atomic import atomic_output
from quivers.dsl.literate.tangle import LITERATE_SUFFIX
from quivers.packages._runtime import excludes_before
from quivers.packages.atindex import Publisher
from quivers.packages.atnames import (
    COLLECTION,
    ENTRY_COLLECTION,
    METADATA_COLLECTION,
    NAME_RULE,
    PACKAGE_COLLECTION,
    SCHEME,
    WORKSPACE_ENTRY_COLLECTION,
    WORKSPACE_RELEASE_COLLECTION,
    YANK_COLLECTION,
    PackageName,
    is_actor,
    is_did,
    is_name,
    package_uri,
    parse_package_reference,
    split_package_uri,
    split_release_reference,
    split_version_key,
)
from quivers.packages.atrepo import RecordRepository, actor_of, is_atproto_index
from quivers.packages.lockfile import (
    LOCK_FORMAT,
    LockedPackage,
    Lockfile,
    LockfileError,
)
from quivers.packages.manifest import (
    DEFAULT_INDEX_URL,
    LOCKFILE_NAME,
    MANIFEST_NAME,
    WORKSPACE_MANIFEST_NAME,
    IndexSource,
    TomlValue,
    parse_manifest,
    parse_workspace_manifest,
)
from quivers.packages.projects import RELEASE_CONFIGURATION, find_workspace_root
from quivers.packages.versions import Version, VersionError
from quivers.packages.workspace import Workspace

QUALIFIED_RELEASE = Version.parse("0.100.0")
"""The first Quivers release that reads workspace-qualified package names."""

_CONSTRAINT = f">={QUALIFIED_RELEASE.major}.{QUALIFIED_RELEASE.minor}"

_PASSED_OVER = frozenset({"__pycache__", "node_modules"})

_CLAIM_SOURCES = frozenset({"package", "package_move", "gathered"})
"""The claim kinds whose sources are packages; the others' are workspaces."""

_RECORD_URI = re.compile(
    r"at://(?P<did>did:[a-z]+:[A-Za-z0-9._:%-]*[A-Za-z0-9_])/"
    rf"(?P<collection>{'|'.join(re.escape(name) for name in (PACKAGE_COLLECTION, COLLECTION, METADATA_COLLECTION, YANK_COLLECTION))})"
    r"/(?P<key>[a-z_][a-z0-9_]*(?![a-z0-9_.])(?::\d+\.\d+\.\d+)?)"
)

_REFERENCE = re.compile(
    r"(?<![\w/@.])@(?P<actor>did:[a-z]+:[A-Za-z0-9._:%-]*[A-Za-z0-9_]"
    r"|[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+)/"
    r"(?P<name>[a-z_][a-z0-9_]*)(?P<version>@\d+\.\d+\.\d+)?(?![\w/-])"
)

_COMMAND = re.compile(
    r"(?P<verb>\bqvr (?:add|info|docs|yank|remove|update) )"
    r"(?P<name>[a-z_][a-z0-9_]*)(?P<version>@\d+\.\d+\.\d+)?(?P<rest>(?:[ \t][^\n`]*)?)"
    r"(?=$|\n|`)"
)

_FENCE = re.compile(r"^(?P<indent> {0,3})(?P<mark>`{3,}|~{3,})(?P<info>[^\n]*)$")

_SPAN = re.compile(r"(?<!`)(`+)(?!`)(.+?)(?<!`)\1(?!`)", re.DOTALL)


class ManifestMigrationError(ValueError):
    """Sources that cannot be rewritten; its message lists every reason."""


class SourceChange(dx.Model):
    """A file the migration rewrites.

    Parameters
    ----------
    path : str
        The file.
    before : str
        Its text.
    after : str
        The text that replaces it.
    """

    path: str
    before: str
    after: str


class SourceMigration(dx.Model):
    """What a migration does to one directory.

    Parameters
    ----------
    changes : tuple[SourceChange, ...]
        The files rewritten, by path.
    locks : tuple[str, ...]
        The packages whose lockfile is written again, by directory.
    notes : tuple[str, ...]
        What a reader checks: names kept as they are.
    """

    changes: tuple[SourceChange, ...] = ()
    locks: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()


class _Checkout(dx.Model):
    """A workspace's sources, as the migration reads them.

    Parameters
    ----------
    workspace : str
        The workspace's name.
    members : tuple[str, ...]
        Its members' names.
    publishers : tuple[str, ...]
        The DID and handle it is published by; empty when its sources name
        none, and then it is taken for every publisher's.
    index : str
        The DID of the index that grants it; empty when its sources name
        none.
    """

    workspace: str
    members: tuple[str, ...]
    publishers: tuple[str, ...] = ()
    index: str = ""


def _read_toml(path: Path) -> dict[str, TomlValue]:
    """Read a TOML file.

    Parameters
    ----------
    path : Path
        The file.

    Returns
    -------
    dict[str, TomlValue]
        Its document.

    Raises
    ------
    ManifestMigrationError
        If it is not TOML.
    """
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as error:
        raise ManifestMigrationError(f"{path}: {error}") from error


def _table(value: TomlValue | None) -> dict[str, TomlValue]:
    """A TOML value as a table.

    Parameters
    ----------
    value : TomlValue | None
        The value.

    Returns
    -------
    dict[str, TomlValue]
        The table; empty when the value is none.
    """
    return value if isinstance(value, dict) else {}


def _string(value: TomlValue | None) -> str:
    """A TOML value as a string.

    Parameters
    ----------
    value : TomlValue | None
        The value.

    Returns
    -------
    str
        The string; empty when the value is none.
    """
    return value if isinstance(value, str) else ""


def _checkout(root: Path, name: str = "") -> _Checkout:
    """Read a workspace's name, members, and publisher from its sources.

    Parameters
    ----------
    root : Path
        The directory holding ``qvr-workspace.toml``.
    name : str
        The name given on the command line; empty for none.

    Returns
    -------
    _Checkout
        The workspace.

    Raises
    ------
    ManifestMigrationError
        If the sources name no workspace, name two, or are malformed.
    """
    path = root / WORKSPACE_MANIFEST_NAME
    workspace = _table(_read_toml(path).get("workspace"))
    configuration = root / RELEASE_CONFIGURATION
    release = (
        _table(_read_toml(configuration).get("release"))
        if configuration.is_file()
        else {}
    )
    named = {
        place: text
        for place, text in (
            ("--name", name),
            (str(path), _string(workspace.get("name"))),
            (str(configuration), _string(release.get("workspace"))),
        )
        if text
    }
    if not named:
        raise ManifestMigrationError(
            f"{path} names no workspace: give its name with --name"
        )
    if len(set(named.values())) > 1:
        raise ManifestMigrationError(
            "the workspace has more than one name: "
            + ", ".join(f"{text} ({place})" for place, text in named.items())
        )
    chosen = next(iter(named.values()))
    if not is_name(chosen):
        raise ManifestMigrationError(
            f"{chosen!r} ({next(iter(named))}) is not a workspace's name: {NAME_RULE}"
        )
    listed = workspace.get("members")
    members: list[str] = []
    for member in listed if isinstance(listed, list) else ():
        manifest = root / str(member) / MANIFEST_NAME
        if not manifest.is_file():
            raise ManifestMigrationError(
                f"{path}: member {member!r} has no {MANIFEST_NAME}"
            )
        members.append(_string(_table(_read_toml(manifest).get("package")).get("name")))
    return _Checkout(
        workspace=chosen,
        members=tuple(sorted(members)),
        publishers=tuple(
            text
            for key in ("publisher", "handle")
            if (text := _string(release.get(key)))
        ),
        index=_string(release.get("index")),
    )


class _Names:
    """The workspaces packages belong to, from checkouts and then from records.

    Parameters
    ----------
    checkouts : Iterable[_Checkout]
        The workspaces whose sources are at hand.
    """

    def __init__(self, checkouts: Iterable[_Checkout]) -> None:
        self.checkouts = tuple(checkouts)
        self._repositories: dict[str, RecordRepository] = {}
        self._listed: dict[str, dict[str, set[str]]] = {}
        self._grants: dict[str, dict[str, str]] = {}

    def repository(self, actor: str) -> RecordRepository:
        """An account's repository, opened once.

        Parameters
        ----------
        actor : str
            The account's DID or handle.

        Returns
        -------
        RecordRepository
            The repository.

        Raises
        ------
        PackageIndexError
            If the account does not resolve.
        """
        found = self._repositories.get(actor)
        if found is None:
            found = Publisher.open(actor).repository
            self._repositories[actor] = found
        return found

    def _did(self, actor: str) -> str:
        """An account's DID.

        Parameters
        ----------
        actor : str
            The account's DID or handle.

        Returns
        -------
        str
            The DID.

        Raises
        ------
        PackageIndexError
            If the account does not resolve.
        """
        return actor if is_did(actor) else self.repository(actor).did

    def _publishes(self, checkout: _Checkout, actor: str) -> bool:
        """Whether an account publishes a checkout's workspace.

        Parameters
        ----------
        checkout : _Checkout
            The checkout.
        actor : str
            The account's DID or handle.

        Returns
        -------
        bool
            Whether it does; true when the checkout names no publisher.

        Raises
        ------
        PackageIndexError
            If the account does not resolve.
        """
        known = checkout.publishers
        if not known or actor in known:
            return True
        return self._did(actor) in {self._did(item) for item in known}

    def _releases(self, actor: str) -> dict[str, set[str]]:
        """The workspaces whose published releases list each member of an account.

        The records are read by their keys alone, so a release whose members'
        keys carry no workspace is read like one whose keys do.

        Parameters
        ----------
        actor : str
            The account's DID or handle.

        Returns
        -------
        dict[str, set[str]]
            The workspaces, by member name.

        Raises
        ------
        PackageIndexError
            If the account does not resolve.
        """
        did = self._did(actor)
        if did not in self._listed:
            listed: dict[str, set[str]] = {}
            for record in self.repository(did).list_records(
                WORKSPACE_RELEASE_COLLECTION
            ):
                workspace = record.rkey.partition(":")[0]
                value = record.value
                pins = value.get("members") if isinstance(value, dict) else None
                for pin in pins if isinstance(pins, list | tuple) else ():
                    release = pin.get("release") if isinstance(pin, dict) else None
                    uri = release.get("uri") if isinstance(release, dict) else None
                    if isinstance(uri, str) and uri.startswith(f"{SCHEME}{did}/"):
                        name, _version = split_version_key(uri.rpartition("/")[2])
                        listed.setdefault(name.member, set()).add(workspace)
            self._listed[did] = listed
        return self._listed[did]

    def workspaces(self, actor: str, member: str) -> tuple[str, ...]:
        """The workspaces an account's package belongs to.

        Parameters
        ----------
        actor : str
            The account's DID or handle.
        member : str
            The package's member name.

        Returns
        -------
        tuple[str, ...]
            Those of the checkouts at hand; when none has the member, those
            whose published releases list it.

        Raises
        ------
        PackageIndexError
            If the account does not resolve.
        """
        at_hand = {
            checkout.workspace
            for checkout in self.checkouts
            if member in checkout.members and self._publishes(checkout, actor)
        }
        return tuple(sorted(at_hand or self._releases(actor).get(member, set())))

    def granted(self, index: str, name: str) -> tuple[str, ...]:
        """The workspaces of the package an index's users reach by a bare name.

        Parameters
        ----------
        index : str
            The index's URL.
        name : str
            The package's member name.

        Returns
        -------
        tuple[str, ...]
            The workspaces.

        Raises
        ------
        PackageIndexError
            If the index or a publisher it grants a name to does not resolve.
        """
        if not is_atproto_index(index):
            return tuple(
                sorted(
                    checkout.workspace
                    for checkout in self.checkouts
                    if name in checkout.members and not checkout.index
                )
            )
        did = self._did(actor_of(index))
        at_hand = {
            checkout.workspace
            for checkout in self.checkouts
            if name in checkout.members and checkout.index in ("", did)
        }
        if at_hand:
            return tuple(sorted(at_hand))
        grants = self.grants(did)
        if name in grants:
            return self.workspaces(grants[name].split("/")[2], name)
        return tuple(
            sorted(
                subject.rpartition("/")[2]
                for subject in grants.values()
                if f"/{PACKAGE_COLLECTION}/" not in subject
                and subject.rpartition("/")[2]
                in self._releases(subject.split("/")[2]).get(name, set())
            )
        )

    def grants(self, did: str) -> dict[str, str]:
        """What an index grants each name to.

        Parameters
        ----------
        did : str
            The index's DID.

        Returns
        -------
        dict[str, str]
            The AT-URI of each granted package or workspace, by name.

        Raises
        ------
        PackageIndexError
            If the index does not resolve.
        """
        if did not in self._grants:
            found: dict[str, str] = {}
            for collection, field in (
                (ENTRY_COLLECTION, "package"),
                (WORKSPACE_ENTRY_COLLECTION, "workspace"),
            ):
                for record in self.repository(did).list_records(collection):
                    value = record.value
                    subject = value.get(field) if isinstance(value, dict) else None
                    if isinstance(subject, str):
                        found[record.rkey] = subject
            self._grants[did] = found
        return self._grants[did]

    def published_alone(self, actor: str, name: str) -> bool:
        """Whether an account has a standalone package.

        Parameters
        ----------
        actor : str
            The account's DID or handle.
        name : str
            The package's name.

        Returns
        -------
        bool
            Whether its package record exists.

        Raises
        ------
        PackageIndexError
            If the account does not resolve.
        """
        return (
            self.repository(self._did(actor)).get_record(PACKAGE_COLLECTION, name)
            is not None
        )

    def is_workspace(self, name: str) -> bool:
        """Whether a checkout at hand is a workspace of a name.

        Parameters
        ----------
        name : str
            The name.

        Returns
        -------
        bool
            Whether one is.
        """
        return any(checkout.workspace == name for checkout in self.checkouts)


class _Rewriter:
    """Rewrites the files of one directory, collecting problems and notes.

    Parameters
    ----------
    names : _Names
        The workspaces packages belong to.
    own : _Checkout | None
        The workspace the directory's sources are, or belong to.
    """

    def __init__(self, names: _Names, own: _Checkout | None) -> None:
        self.names = names
        self.own = own
        self.problems: list[str] = []
        self.notes: list[str] = []

    def qualify(
        self, actor: str, index: str, member: str, where: str, *, prose: bool = False
    ) -> PackageName:
        """The qualified name of a package named by its member name alone.

        Parameters
        ----------
        actor : str
            The publisher named with it; empty for one reached through an
            index.
        index : str
            The index's URL, when no publisher is named.
        member : str
            The package's member name.
        where : str
            The place, for messages.
        prose : bool
            Whether the place is running text, whose names may be examples:
            an unpublished one is then kept and noted.

        Returns
        -------
        PackageName
            The name; without a workspace when the package has none or is
            reported as a problem.
        """
        alone = PackageName(member=member)
        found = (
            self.names.workspaces(actor, member)
            if actor
            else self.names.granted(index, member)
        )
        shown = f"@{actor}/{member}" if actor else member
        if len(found) == 1:
            return PackageName(member=member, workspace=found[0])
        if found:
            self._problem(
                f"{where}: {shown} is a member of more than one workspace: "
                + ", ".join(f"{workspace}/{member}" for workspace in found)
            )
            return alone
        if actor:
            published = self.names.published_alone(actor, member)
        elif is_atproto_index(index):
            did = self.names.repository(actor_of(index)).did
            published = member in self.names.grants(did)
        else:
            published = True
        if published:
            self._note(f"{where}: {shown} belongs to no workspace and keeps its name")
        elif prose:
            self._note(f"{where}: {shown} is no published package and is left as it is")
        else:
            self._problem(
                f"{where}: no workspace lists {shown}, and it is not published; give "
                "its workspace's checkout with --from-workspace"
            )
        return alone

    def _problem(self, text: str) -> None:
        """Record a reason to refuse the migration, once.

        Parameters
        ----------
        text : str
            The message.
        """
        if text not in self.problems:
            self.problems.append(text)

    def _note(self, text: str) -> None:
        """Record something for a reader to check, once.

        Parameters
        ----------
        text : str
            The message.
        """
        if text not in self.notes:
            self.notes.append(text)

    def reference(
        self, text: str, where: str, *, own: bool = False, index: str = ""
    ) -> str:
        """A package reference, with a version or without, by its qualified name.

        Parameters
        ----------
        text : str
            The reference.
        where : str
            The place, for messages.
        own : bool
            Whether a name without a publisher is a member of the workspace
            being migrated.
        index : str
            Otherwise, the URL of the index it is looked up in.

        Returns
        -------
        str
            The reference.
        """
        try:
            reference, version = split_release_reference(text)
            actor, name = parse_package_reference(reference)
        except ValueError as error:
            self._problem(f"{where}: {error}")
            return text
        if name.workspace:
            return text
        if own and not actor:
            if self.own is None or name.member not in self.own.members:
                self._problem(
                    f"{where}: {name.member} is no member of the workspace being "
                    "migrated"
                )
                return text
            rewritten = name.with_(workspace=self.own.workspace)
        else:
            rewritten = self.qualify(actor, index, name.member, where)
        rendered = f"@{actor}/{rewritten.render()}" if actor else rewritten.render()
        return f"{rendered}@{version}" if version else rendered

    def manifest(self, text: str, where: str, *, fragment: bool = False) -> str:
        """A manifest with its dependencies under their qualified names.

        Parameters
        ----------
        text : str
            The manifest.
        where : str
            Its place, for messages.
        fragment : bool
            Whether the text is an excerpt in a document, which has no
            ``quivers`` constraint to raise.

        Returns
        -------
        str
            The text, formatted as it was.

        Raises
        ------
        ManifestMigrationError
            If the text is not TOML.
        ManifestError
            If it is a malformed manifest.
        """
        try:
            document = tomlkit.parse(text)
            read: dict[str, TomlValue] = tomllib.loads(text)
        except (TOMLKitError, tomllib.TOMLDecodeError) as error:
            raise ManifestMigrationError(f"{where}: {error}") from error
        dependencies = document.get("dependencies")
        if not isinstance(dependencies, MutableMapping):
            return text
        manifest = None if fragment else parse_manifest(text, where=where)
        changed = qualified = False
        for name, value in _table(read.get("dependencies")).items():
            fields = {"version": value} if isinstance(value, str) else _table(value)
            if "version" not in fields:
                continue
            here = f"{where}: dependency {name}"
            written = _string(fields.get("package"))
            stated = manifest.dependency(name) if manifest is not None else None
            index = (
                manifest.index_url(stated.source.index)
                if manifest is not None
                and stated is not None
                and isinstance(stated.source, IndexSource)
                else DEFAULT_INDEX_URL
            )
            rewritten = self.reference(written or name, here, index=index)
            qualified = qualified or rewritten.count("/") > rewritten.startswith("@")
            if rewritten == (written or name):
                continue
            changed = True
            entry = dependencies[name]
            if written:
                assert isinstance(entry, MutableMapping)
                entry["package"] = rewritten
            else:
                dependencies[name] = _dependency(
                    {**fields, "package": rewritten},
                    entry if isinstance(entry, Item) else None,
                )
        package = document.get("package")
        if qualified and not fragment and isinstance(package, MutableMapping):
            constraint = _string(_table(read.get("package")).get("quivers"))
            raised = _raised(constraint)
            if raised != constraint:
                package["quivers"] = raised
                changed = True
        return document.as_string() if changed else text

    def claim(self, text: str, where: str) -> str:
        """A claim declaration with its packages under their qualified names.

        Parameters
        ----------
        text : str
            The JSON file's text.
        where : str
            Its path, for messages.

        Returns
        -------
        str
            The text; unchanged when the file declares no claim.

        Raises
        ------
        ManifestMigrationError
            If the file is not JSON.
        """
        try:
            value = json.loads(text)
        except json.JSONDecodeError as error:
            raise ManifestMigrationError(f"{where}: {error}") from error
        if (
            not isinstance(value, dict)
            or not isinstance(value.get("kind"), str)
            or not isinstance(value.get("sources"), list)
        ):
            return text
        fields = ["targets", "new"]
        if value["kind"] in _CLAIM_SOURCES:
            fields.append("sources")
        edited = self.uris(text, where)
        for field in fields:
            items = value.get(field)
            for item in items if isinstance(items, list) else ():
                if not isinstance(item, str) or item.startswith(SCHEME):
                    continue
                rewritten = self.reference(item, f"{where}: {field}", own=True)
                if rewritten != item:
                    edited = _replace_item(edited, field, item, rewritten)
        return edited

    def uris(self, text: str, where: str) -> str:
        """Text whose record URIs of packages spell their workspaces.

        Parameters
        ----------
        text : str
            The text.
        where : str
            Its place, for messages.

        Returns
        -------
        str
            The text.
        """

        def rewrite(match: re.Match[str]) -> str:
            """One match, with its package under its qualified name.

            Parameters
            ----------
            match : re.Match[str]
                The match.

            Returns
            -------
            str
                The text that replaces it.
            """
            member, colon, version = match["key"].partition(":")
            name = self.qualify(match["did"], "", member, where, prose=True)
            return (
                f"{SCHEME}{match['did']}/{match['collection']}/{name.key()}"
                f"{colon}{version}"
            )

        return _RECORD_URI.sub(rewrite, text)

    def prose(self, text: str, where: str) -> str:
        """A Markdown document with its packages under their qualified names.

        Parameters
        ----------
        text : str
            The document.
        where : str
            Its path, for messages.

        Returns
        -------
        str
            The document, its QVR blocks untouched.
        """
        parts: list[str] = []
        for body, info in _blocks(text):
            language = info.split()[0].lower() if info.split() else ""
            if language == "qvr":
                parts.append(body)
                continue
            if language == "toml":
                body = self._toml_block(body, where)
            body = self._references(self.uris(body, where), where)
            if info:
                body = self._commands(body, where)
            else:
                body = _SPAN.sub(
                    lambda match: match[1] + self._commands(match[2], where) + match[1],
                    body,
                )
            parts.append(body)
        return "".join(parts)

    def _toml_block(self, body: str, where: str) -> str:
        """A fenced TOML block's text, edited when it is a manifest's.

        Parameters
        ----------
        body : str
            The block's text.
        where : str
            The document's path, for messages.

        Returns
        -------
        str
            The text.
        """
        try:
            read = tomllib.loads(body)
        except tomllib.TOMLDecodeError:
            return body
        if "dependencies" not in read:
            return body
        return self.manifest(body, where, fragment="package" not in read)

    def _references(self, text: str, where: str) -> str:
        """Text whose publisher-qualified references are workspace-qualified.

        Parameters
        ----------
        text : str
            The text.
        where : str
            The document's path, for messages.

        Returns
        -------
        str
            The text.
        """

        def rewrite(match: re.Match[str]) -> str:
            """One match, with its package under its qualified name.

            Parameters
            ----------
            match : re.Match[str]
                The match.

            Returns
            -------
            str
                The text that replaces it.
            """
            before = text[: match.start()]
            actor, member = match["actor"], match["name"]
            if (
                not is_actor(actor)
                or re.search(r"(--workspace[ =]|workspace = \")$", before)
                or self.names.is_workspace(member)
            ):
                return match[0]
            name = self.qualify(actor, "", member, where, prose=True)
            return f"@{actor}/{name.render()}{match['version'] or ''}"

        return _REFERENCE.sub(rewrite, text)

    def _commands(self, text: str, where: str) -> str:
        """Code whose ``qvr`` commands use qualified names.

        Parameters
        ----------
        text : str
            The code.
        where : str
            The document's path, for messages.

        Returns
        -------
        str
            The code.
        """

        def rewrite(match: re.Match[str]) -> str:
            """One match, with its package under its qualified name.

            Parameters
            ----------
            match : re.Match[str]
                The match.

            Returns
            -------
            str
                The text that replaces it.
            """
            rest = match["rest"]
            if re.search(r"--(path|git|workspace)\b", rest):
                return match[0]
            actor = re.search(r"--publisher[ =]@?(\S+)", rest)
            name = self.qualify(
                actor[1] if actor else "",
                DEFAULT_INDEX_URL,
                match["name"],
                where,
                prose=True,
            )
            return f"{match['verb']}{name.render()}{match['version'] or ''}{rest}"

        return _COMMAND.sub(rewrite, text)


def _dependency(fields: Mapping[str, TomlValue], old: Item | None) -> Item:
    """A dependency written as an inline table, with the replaced one's comment.

    Parameters
    ----------
    fields : Mapping[str, TomlValue]
        The dependency's keys, all strings.
    old : Item | None
        The value it replaces.

    Returns
    -------
    Item
        The TOML value.
    """
    body = ", ".join(
        f"{key} = {json.dumps(_string(value), ensure_ascii=False)}"
        for key, value in fields.items()
    )
    item = tomlkit.parse(f"value = {{ {body} }}\n").item("value")
    if old is not None:
        item.trivia.comment_ws = old.trivia.comment_ws
        item.trivia.comment = old.trivia.comment
        item.trivia.trail = old.trivia.trail
    return item


def _raised(constraint: str) -> str:
    """A ``quivers`` constraint that admits no release before `QUALIFIED_RELEASE`.

    Parameters
    ----------
    constraint : str
        The constraint; empty for none.

    Returns
    -------
    str
        The constraint itself when it admits none, else with its lower bound
        raised and its other bounds kept.
    """
    if excludes_before(constraint, QUALIFIED_RELEASE):
        return constraint
    kept = [
        text
        for part in constraint.split(",")
        if (text := part.strip())
        and next(iter(SpecifierSet(text))).operator not in (">=", ">", "~=", "==")
    ]
    return ",".join([_CONSTRAINT, *kept])


def _replace_item(text: str, field: str, old: str, new: str) -> str:
    """Replace one string of a JSON object's array, keeping the formatting.

    Parameters
    ----------
    text : str
        The JSON text.
    field : str
        The array's key.
    old, new : str
        The string and its replacement.

    Returns
    -------
    str
        The text.
    """
    array = re.compile(rf'("{re.escape(field)}"\s*:\s*\[)([^\]]*)(\])')
    return array.sub(
        lambda match: (
            match[1] + match[2].replace(json.dumps(old), json.dumps(new)) + match[3]
        ),
        text,
        count=1,
    )


def _blocks(text: str) -> Iterator[tuple[str, str]]:
    """Split a Markdown document into fenced bodies and the text around them.

    Parameters
    ----------
    text : str
        The document.

    Yields
    ------
    tuple[str, str]
        A stretch of text and the info string of the fence it is the body
        of, ``text`` for a fence without one; empty for text outside fences,
        which includes the fences' own lines. The stretches concatenate to
        the document.
    """
    outside: list[str] = []
    inside: list[str] = []
    fence: re.Match[str] | None = None
    for line in text.splitlines(keepends=True):
        found = _FENCE.match(line.rstrip("\r\n"))
        if fence is None:
            outside.append(line)
            if found is not None and not (
                found["mark"].startswith("`") and "`" in found["info"]
            ):
                fence = found
                yield "".join(outside), ""
                outside = []
            continue
        if (
            found is not None
            and not found["info"].strip()
            and found["mark"].startswith(fence["mark"])
        ):
            yield "".join(inside), fence["info"].strip() or "text"
            inside, fence = [], None
            outside.append(line)
            continue
        inside.append(line)
    if inside and fence is not None:
        yield "".join(inside), fence["info"].strip() or "text"
    if outside:
        yield "".join(outside), ""


def _workspace_text(text: str, name: str) -> str:
    """A workspace manifest that states its workspace's name.

    Parameters
    ----------
    text : str
        The manifest.
    name : str
        The name.

    Returns
    -------
    str
        The text, with ``name`` first in ``[workspace]`` when it was absent.
    """
    if "name" in _table(tomllib.loads(text).get("workspace")):
        return text
    return re.sub(
        r"^([ \t]*\[workspace\][^\n]*\n)",
        lambda match: f"{match[1]}name = {json.dumps(name)}\n",
        text,
        count=1,
        flags=re.MULTILINE,
    )


def _configuration_text(text: str) -> str:
    """A release configuration without the workspace's name.

    Parameters
    ----------
    text : str
        The configuration.

    Returns
    -------
    str
        The text, its ``[release]`` table without ``workspace``.
    """
    document = tomlkit.parse(text)
    release = document.get("release")
    if not isinstance(release, MutableMapping) or "workspace" not in release:
        return text
    del release["workspace"]
    return document.as_string()


def _files(directory: Path) -> Iterator[Path]:
    """The files below a directory a migration may read.

    Parameters
    ----------
    directory : Path
        The directory.

    Yields
    ------
    Path
        Each file, in order of path. Hidden directories other than
        ``.github``, caches, and symbolic links are passed over.
    """
    for path in sorted(directory.iterdir()):
        if path.is_symlink():
            continue
        if path.is_dir():
            if path.name == ".github" or (
                not path.name.startswith(".") and path.name not in _PASSED_OVER
            ):
                yield from _files(path)
        elif path.is_file():
            yield path


def _preferences(path: Path, names: _Names) -> Lockfile | None:
    """What a lockfile of an earlier layout says to prefer.

    Parameters
    ----------
    path : Path
        The lockfile.
    names : _Names
        The workspaces packages belong to.

    Returns
    -------
    Lockfile | None
        The packages' names, versions, and sources, with no record pins;
        ``None`` when the lockfile has the layout Quivers reads.

    Raises
    ------
    LockfileError
        If the file is no lockfile.
    """
    document = _read_toml(path)
    layout = document.get("lock-version")
    if layout == LOCK_FORMAT:
        return None
    if not isinstance(layout, int) or isinstance(layout, bool) or layout < 1:
        raise LockfileError(f"{path}: lock-version is {layout}")
    if layout > LOCK_FORMAT:
        raise LockfileError(
            f"{path}: lock-version is {layout}, and this Quivers reads {LOCK_FORMAT}"
        )
    tables = document.get("package", [])
    packages: list[LockedPackage] = []
    for table in tables if isinstance(tables, list) else ():
        fields = _table(table)
        source = fields.get("source")
        if source not in ("path", "git", "index", "atproto", "builtin"):
            raise LockfileError(f"{path}: source {source!r} is not a source kind")
        location = _string(fields.get("location"))
        name = _string(fields.get("name"))
        if source == "atproto":
            did, package = split_package_uri(location)
            found = () if package.workspace else names.workspaces(did, package.member)
            if len(found) == 1:
                location = package_uri(did, package.with_(workspace=found[0]))
        try:
            version = Version.parse(_string(fields.get("version")))
        except VersionError as error:
            raise LockfileError(f"{path}: package {name}: {error}") from error
        packages.append(
            LockedPackage(
                name=name,
                version=version,
                source=source,
                location=location,
                commit=_string(fields.get("commit")) if source == "git" else "",
                revision=_string(fields.get("rev")),
            )
        )
    features = document.get("features")
    return Lockfile(
        root=_string(document.get("root")),
        packages=tuple(packages),
        features=tuple(str(name) for name in features)
        if isinstance(features, list)
        else None,
    )


def plan_source_migration(
    directory: Path, *, name: str = "", from_workspaces: Iterable[Path] = ()
) -> SourceMigration:
    """Work out how a directory's sources name packages by their qualified names.

    Parameters
    ----------
    directory : Path
        A workspace, a package, or a directory of packages.
    name : str
        The name of the workspace, when its sources do not state it.
    from_workspaces : Iterable[Path]
        Checkouts of other workspaces, whose members are theirs whatever has
        been published.

    Returns
    -------
    SourceMigration
        The files to rewrite, the packages to lock again, and the notes.

    Raises
    ------
    ManifestMigrationError
        If a file is malformed, a workspace has no name, or a package's
        workspace is unknown or ambiguous, listing every such package.
    ManifestError
        If a manifest is malformed.
    PackageIndexError
        If a publisher or an index cannot be read.
    """
    directory = directory.resolve()
    if not directory.is_dir():
        raise ManifestMigrationError(f"{directory} is not a directory")
    others = [path.resolve() for path in from_workspaces]
    for other in others:
        if not (other / WORKSPACE_MANIFEST_NAME).is_file():
            raise ManifestMigrationError(f"{other} has no {WORKSPACE_MANIFEST_NAME}")
    root = find_workspace_root(directory)
    if name and root is None:
        raise ManifestMigrationError(
            f"--name names a workspace, and {directory} is in none"
        )
    own = _checkout(root, name) if root is not None else None
    names = _Names(
        [
            *([own] if own is not None else []),
            *(_checkout(other) for other in others if other != root),
        ]
    )
    rewriter = _Rewriter(names, own)
    changes: list[SourceChange] = []
    locks: list[str] = []
    manifests = 0
    for path in _files(directory):
        edit = _editor(path, directory, root, own, rewriter)
        if path.name == MANIFEST_NAME:
            manifests += 1
            lock = path.parent / LOCKFILE_NAME
            if lock.is_file() and _preferences(lock, names) is not None:
                locks.append(str(path.parent))
        if edit is None:
            continue
        before = path.read_bytes().decode("utf-8")
        after = edit(before)
        if after != before:
            changes.append(SourceChange(path=str(path), before=before, after=after))
    if not manifests:
        raise ManifestMigrationError(f"{directory} has no {MANIFEST_NAME} below it")
    if rewriter.problems:
        raise ManifestMigrationError("\n".join(rewriter.problems))
    for change in changes:
        path = Path(change.path)
        if path.name == MANIFEST_NAME:
            parse_manifest(change.after, where=change.path)
        elif path.name == WORKSPACE_MANIFEST_NAME:
            parse_workspace_manifest(change.after, where=change.path)
    return SourceMigration(
        changes=tuple(changes), locks=tuple(locks), notes=tuple(rewriter.notes)
    )


def _editor(
    path: Path,
    directory: Path,
    root: Path | None,
    own: _Checkout | None,
    rewriter: _Rewriter,
) -> Callable[[str], str] | None:
    """How a file is rewritten.

    Parameters
    ----------
    path : Path
        The file.
    directory : Path
        The directory being migrated.
    root : Path | None
        The workspace's directory.
    own : _Checkout | None
        The workspace.
    rewriter : _Rewriter
        The rewriter of references.

    Returns
    -------
    Callable[[str], str] | None
        The rewriting of its text, or ``None`` for a file that names no
        package.
    """
    where = str(path)
    if path.name == MANIFEST_NAME:
        return lambda text: rewriter.manifest(text, where)
    if root is not None and own is not None:
        if path == root / WORKSPACE_MANIFEST_NAME:
            return lambda text: _workspace_text(text, own.workspace)
        if path == root / RELEASE_CONFIGURATION:
            return _configuration_text
    if path.suffix == ".json" and ".github" in path.relative_to(directory).parts:
        return lambda text: rewriter.claim(text, where)
    if path.name == "README.md" or path.name.endswith(LITERATE_SUFFIX):
        return lambda text: rewriter.prose(text, where)
    return None


def apply_source_migration(
    migration: SourceMigration,
    *,
    from_workspaces: Iterable[Path] = (),
    jobs: int = 1,
) -> None:
    """Write a migration's files and then its lockfiles.

    A failure part way, such as a dependency that does not resolve, puts every
    file back as it was.

    Parameters
    ----------
    migration : SourceMigration
        The migration.
    from_workspaces : Iterable[Path]
        The checkouts the migration was planned with.
    jobs : int
        Maximum number of worker processes for module checks.

    Raises
    ------
    ManifestMigrationError
        If a file is not as it was when the migration was planned.
    PackageIndexError
        If a publisher or an index cannot be read.
    ResolutionError
        If a package does not resolve.
    """
    written: list[tuple[Path, bytes]] = []
    checkouts = [_checkout(path.resolve()) for path in from_workspaces]
    try:
        for change in migration.changes:
            path = Path(change.path)
            held = path.read_bytes()
            if held != change.before.encode("utf-8"):
                raise ManifestMigrationError(f"{path} changed during the migration")
            written.append((path, held))
            with atomic_output(path) as output:
                output.write_bytes(change.after.encode("utf-8"))
        for directory in map(Path, migration.locks):
            root = find_workspace_root(directory)
            own = [_checkout(root)] if root is not None else []
            lock = directory / LOCKFILE_NAME
            preferences = _preferences(lock, _Names([*own, *checkouts]))
            assert preferences is not None
            written.append((lock, lock.read_bytes()))
            Workspace(directory).relock(preferences, jobs=jobs)
    except BaseException:
        for path, held in reversed(written):
            with atomic_output(path) as output:
                output.write_bytes(held)
        raise


__all__ = [
    "ManifestMigrationError",
    "QUALIFIED_RELEASE",
    "SourceChange",
    "SourceMigration",
    "apply_source_migration",
    "plan_source_migration",
]
