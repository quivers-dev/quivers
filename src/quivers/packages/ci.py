"""Check a package repository and publish its verified releases from CI.

A repository holds either one package at its root or a workspace
(``qvr-workspace.toml``) whose members are directories under one directory,
``packages/`` by default. ``qvr ci`` runs the checks and the release of such
a repository from its configuration, ``.github/qvr-ci.toml``::

    [release]
    repository = "quivers-dev/grammars"   # GitHub slug, or a git URL
    branch = "main"
    publisher = "did:plc:..."             # the account that publishes
    index = "did:plc:..."                 # the index asked to grant the name
    version = "0.1.0"                     # the workspace release version
    exact_members = false
    display_name = "Grammars"
    description = "..."

    [bootstrap.grammar]                   # a dependency checked from source
    repository = "quivers-dev/grammars"
    commit = "<40 hex digits>"
    path = "packages/grammar"             # where its qvr.toml is; default "."

    [bootstrap.timeseries]                # a workspace checked from source
    repository = "quivers-dev/timeseries"
    commit = "<40 hex digits>"
    workspace = true                      # every member of the pinned workspace

    [layout]
    directory = "packages"                # where workspace members live
    private = "examples"                  # unpublished literate modules

    [source]
    packages = [".", "examples/proof_ports"]  # further packages checked from source
    environment = { HF_HUB_OFFLINE = "1" }

A workspace's name is the one ``qvr-workspace.toml`` gives in ``[workspace]
name``; its members are published as ``<workspace>/<member>``, so a dependency
on a sibling names it ``@<publisher>/<workspace>/<member>``. ``index`` may be
left out: then no name is asked for, and the packages are reached by their
publisher.

A workspace whose root directory is also a package lists ``.`` among the
further packages: the root package is then checked from source like any
other further package, locked as itself rather than as the workspace, and
never published.

    [checks]
    workflow = "check.yml"
    systems = ["ubuntu-latest"]

The source checks run on ``ubuntu-latest`` alone unless ``systems`` says
otherwise. Listing ``macos-15`` as well makes every release wait on a
passing source check on macOS runners.

The modes, one function each:

- `layout`: check every member (or the package) and list the source checks
  in dependency order.
- `source`: stage a copy of the repository in which every sibling is a path
  dependency and every pinned dependency a git dependency, then lock, fetch,
  build offline, and test one source check (or all of them).
  `prepare_source` and `check_prepared` divide it among jobs: one stages,
  locks, fetches and builds into a directory, and each of the others tests
  a share of the package from that directory.
- `require_main_ci`: require that every source check passed on the
  release commit's push to the release branch.
- `plan`, `publish`, `verify`: plan a release from a stable GitHub release
  event, write the planned version records (reusing those already written at
  the same source), publish the workspace release, request the workspace's (or
  the single package's) name, and replay the published records in a fresh
  consumer.

Every refusal raises `CiError`, whose message says what to change.
"""

from __future__ import annotations

import ast
import fnmatch
import graphlib
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Callable, Iterator, Mapping, Sequence
from datetime import date, datetime, time
from pathlib import Path
from typing import TYPE_CHECKING

import didactic.api as dx
import tomlkit

from quivers import __version__
from quivers._lazy import lazy_module
from quivers.dsl.modules.loader import MODULE_SUFFIXES
from quivers.dsl.parser import ParseError
from quivers.packages import atindex
from quivers.packages._grant_requests import request_grant, withdraw_granted
from quivers.packages._workspace_release import publish_workspace
from quivers.packages.bump import BumpError
from quivers.packages.ci_provenance import (
    CiError,
    ClaimResolution,
    Declaration,
    ResolvedClaim,
    active_declarations,
    completed_declaration,
    matches_approval,
    read_declaration_file,
    read_declarations,
)
from quivers.packages.atnames import (
    NAME_RULE,
    SCHEME,
    PackageName,
    is_did,
    is_name,
    package_uri,
    parse_package_reference,
)
from quivers.packages.atrepo import JsonObject, JsonValue, RecordRepository
from quivers.packages.git import GitCache, GitError, run_git
from quivers.packages.atworkspace import WorkspacePublisher, workspace_uri
from quivers.packages.index import IndexEntry, PackageIndexError
from quivers.packages.manifest import (
    EXAMPLES_DIRECTORY,
    GitSource,
    Manifest,
    ManifestError,
    WorkspaceDependency,
    parse_manifest,
    read_workspace_manifest,
    with_member_workspaces,
)
from quivers.packages.release import (
    ReleaseError,
    publish_record,
    published_name,
    release_content_differences,
)
from quivers.packages import _pin_reads
from quivers.packages._pin_reads import PinReads, PinRequest, StagedPin
from quivers.packages.surface import SURFACE_DIRECTORY_VARIABLE
from quivers.packages.versions import Version, VersionError, parse_requirement
from quivers.packages.workspace_versions import diff_workspace_members

if TYPE_CHECKING:
    from quivers.testing import runner as _runner
else:
    _runner = lazy_module("quivers.testing.runner")

CONFIG_PATH = Path(".github") / "qvr-ci.toml"
"""Where a repository keeps its CI configuration, relative to its root."""

WORKSPACE_MANIFEST = "qvr-workspace.toml"
"""The file that makes a repository root a workspace."""

SOURCE_ROOT_VARIABLE = "QVR_CI_SOURCE_ROOT"
"""The variable through which a source check reads the authored checkout."""

PACKAGES_VARIABLE = "QVR_CI_PACKAGES"
"""The variable through which a source check's commands find every staged package."""

DEFAULT_SYSTEMS: tuple[str, ...] = ("ubuntu-latest",)
"""The runners the source checks run on when ``[checks]`` names none."""

CHECKS_DIRECTORY = "checks"
"""A package's directory of pytest checks, which a source check runs."""

PREPARED_RECORD = "prepared.json"
"""The file that says what a prepared directory holds."""

TESTS_PER_SHARE = 12
"""The declared tests a share of a source check is sized for."""

_SHARE = re.compile(r"([1-9][0-9]*)/([1-9][0-9]*)")
_VERSION = re.compile(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")
_SHA = re.compile(r"[a-f0-9]{40}")
_SLUG = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
_DID = re.compile(r"did:(?:plc:[a-z2-7]{24}|web:[A-Za-z0-9.-]+)")
_LINK = re.compile(r"\]\((?!https?://|mailto:|#)([^)#\s]+)(?:#[^)]*)?\)")
_CODE_BLOCK = re.compile(r"(?ms)^```.*?^```\s*$")
_CODE_SPAN = re.compile(r"`[^`\n]*`")
_STAGING_IGNORED = (
    ".git",
    ".qvr",
    "qvr.lock",
    ".venv",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    "build",
    "dist",
    "*.egg-info",
)
_CREDENTIALS = ("QVR_ATPROTO_IDENTIFIER", "QVR_ATPROTO_APP_PASSWORD", "GH_TOKEN")

type TomlValue = (
    str
    | int
    | float
    | bool
    | datetime
    | date
    | time
    | list[TomlValue]
    | dict[str, TomlValue]
)
"""A value of a TOML document, as `tomllib` reads it."""

type TomlTable = dict[str, TomlValue]
"""A TOML table."""

type GitHubApi = Callable[[str], JsonObject]
"""Read one GitHub REST path (``repos/<slug>/...``) as JSON."""


class BootstrapPin(dx.Model):
    """A dependency checked from a reviewed commit instead of a release.

    A package pin provides one package, the directory ``path`` of the
    checkout. A workspace pin provides every member of a workspace
    repository that ``qvr ci`` checks: the checkout's root holds
    ``qvr-workspace.toml`` and ``.github/qvr-ci.toml``, whose
    ``[release].workspace`` is the pin's name. A manifest's ``[workspaces]``
    entry on that workspace is checked against the pinned configuration's
    publisher and version, then linked as one git dependency per member.

    Attributes
    ----------
    name : str
        The package's name, which the manifest at ``path`` must give; for a
        workspace pin, the workspace's name.
    repository : str
        A GitHub slug (``owner/repo``) or a git URL.
    commit : str
        The reviewed commit, forty hexadecimal digits.
    path : str
        The package directory in the repository, ``.`` for its root; always
        ``.`` for a workspace pin.
    workspace : bool
        Whether the pin provides a whole workspace rather than one package.
    """

    name: str
    repository: str
    commit: str
    path: str = "."
    workspace: bool = False

    def url(self) -> str:
        """The repository's git URL.

        Returns
        -------
        str
            ``https://github.com/<slug>.git`` for a slug, else the URL.
        """
        return _repository_url(self.repository)


class ReleaseSettings(dx.Model):
    """The ``[release]`` table: where and as whom releases are published.

    Attributes
    ----------
    repository : str
        The source repository, a GitHub slug or a git URL.
    branch : str
        The branch every release commit must be on.
    publisher : str
        The publishing account's DID.
    index : str
        The index account asked to grant the workspace, or the single
        package, its name, by DID; empty to ask none.
    handle : str
        The publisher's handle, for display.
    version : str
        The workspace release version; a single package's comes from its
        manifest.
    exact_members : bool
        Whether every member release must be at the release commit.
    display_name : str
        The workspace's display name.
    description : str
        The workspace's description.
    """

    repository: str
    branch: str
    publisher: str
    index: str = ""
    handle: str = ""
    version: str = ""
    exact_members: bool = False
    display_name: str = ""
    description: str = ""


class LayoutSettings(dx.Model):
    """The ``[layout]`` table.

    Attributes
    ----------
    directory : str
        The directory, relative to the root, directly under which every
        workspace member lives.
    private : str
        The directory, under ``<source>/<package name>``, of literate modules
        that are not published.
    """

    directory: str = "packages"
    private: str = "examples"


class SourceSettings(dx.Model):
    """The ``[source]`` table.

    Attributes
    ----------
    packages : tuple[str, ...]
        Further package directories, relative to the root, that are checked
        from source against the members but never published.
    environment : dict[str, str]
        Variables set for every command a source check runs.
    """

    packages: tuple[str, ...] = ()
    environment: dict[str, str] = {}


class CheckSettings(dx.Model):
    """The ``[checks]`` table: the jobs a release requires on its commit.

    Attributes
    ----------
    workflow : str
        The workflow file whose push run must have passed.
    systems : tuple[str, ...]
        The runners every source check runs on, ``DEFAULT_SYSTEMS`` unless
        the table names others.
    layout_job, layout_step : str
        The workspace layout job and its step; empty for a single package.
    source_job : str
        The source check job's name, with ``{member}`` and ``{system}``
        fields.
    source_step : str
        The step of each source check job that must have passed.
    """

    workflow: str = "check.yml"
    systems: tuple[str, ...] = DEFAULT_SYSTEMS
    layout_job: str = ""
    layout_step: str = ""
    source_job: str = ""
    source_step: str = ""


class CiConfig(dx.Model):
    """A repository's ``qvr-ci.toml``.

    Attributes
    ----------
    release : ReleaseSettings
        Where and as whom releases are published.
    bootstrap : tuple[BootstrapPin, ...]
        Dependencies checked from reviewed commits, by name.
    layout : LayoutSettings
        Where members and private modules live.
    source : SourceSettings
        Further source-checked packages and the checks' environment.
    checks : CheckSettings
        The jobs a release requires.
    provenance : tuple[str, ...]
        Release declaration files, relative to the repository root.
    workspace : str
        The name of the workspace at the repository root, which its
        ``qvr-workspace.toml`` gives; empty for a single package.
    """

    release: ReleaseSettings
    bootstrap: tuple[BootstrapPin, ...] = ()
    layout: LayoutSettings = LayoutSettings()
    source: SourceSettings = SourceSettings()
    checks: CheckSettings = CheckSettings()
    provenance: tuple[str, ...] = ()
    workspace: str = ""


class MemberDependency(dx.Model):
    """One dependency of a member, as its manifest declares it.

    Attributes
    ----------
    name : str
        The depended-on package's own name, which its modules begin with.
    version : str
        The minimum version.
    package : str
        The package reference, ``[@<publisher>/][<workspace>/]<name>``, or
        empty for a standalone package reached through an index.
    index : str
        The manifest index it is reached through, or empty.
    """

    name: str
    version: str
    package: str = ""
    index: str = ""

    def reference(self) -> tuple[str, PackageName]:
        """The publisher and the qualified name of the depended-on package.

        Returns
        -------
        tuple[str, PackageName]
            The publisher's handle or DID, empty for a package an index
            grants, and the package.
        """
        if not self.package:
            return "", PackageName(member=self.name)
        return parse_package_reference(self.package)


class Member(dx.Model):
    """A package the repository publishes.

    Attributes
    ----------
    name : str
        The package.
    version : str
        Its manifest version.
    path : str
        Its directory relative to the root, ``.`` for a single package.
    modules : tuple[str, ...]
        Its public modules, sorted.
    dependencies : tuple[MemberDependency, ...]
        Its dependencies, by name.
    workspace : str
        The name of the workspace it is published in; empty for a standalone
        package.
    """

    name: str
    version: str
    path: str
    modules: tuple[str, ...]
    dependencies: tuple[MemberDependency, ...] = ()
    workspace: str = ""

    def identity(self) -> PackageName:
        """The name the package is published under.

        Returns
        -------
        PackageName
            Its name, with its workspace's.
        """
        return PackageName(member=self.name, workspace=self.workspace)

    def subdir(self) -> str:
        """The ``subdir`` its version records carry.

        Returns
        -------
        str
            Its path, or empty for a package at the root.
        """
        return "" if self.path == "." else self.path


class ReleaseIdentity(dx.Model):
    """The release a stable GitHub release event names.

    Attributes
    ----------
    tag : str
        The release tag, ``v<version>``.
    git : str
        The repository's git URL.
    commit : str
        The tagged commit.
    version : str
        The release version: the workspace's, or the single package's.
    settings : ReleaseSettings
        The ``[release]`` table at that commit.
    """

    tag: str
    git: str
    commit: str
    version: str
    settings: ReleaseSettings


class Plan(dx.Model):
    """What a release will write, approved before any write.

    Attributes
    ----------
    identity : ReleaseIdentity
        The release.
    members : tuple[Member, ...]
        Every member, in publication order.
    records : dict[str, str]
        For each member whose record could be computed when planning (its
        siblings were already published), the JSON of that version record.
    versions : dict[str, dict[str, str]]
        Each member's published versions and their record CIDs when
        planning; a release refuses to write once they change.
    provenance : tuple[ResolvedClaim, ...]
        Reviewed claim bodies and evidence policies.
    """

    identity: ReleaseIdentity
    members: tuple[Member, ...]
    records: dict[str, str] = {}
    versions: dict[str, dict[str, str]] = {}
    provenance: tuple[ResolvedClaim, ...] = ()


def _repository_url(repository: str) -> str:
    if _SLUG.fullmatch(repository):
        return f"https://github.com/{repository}.git"
    if repository.startswith(("https://", "file://")):
        return repository
    raise CiError(
        f"{repository!r} is neither a GitHub slug (owner/repo) nor an https:// "
        "or file:// git URL"
    )


def _read_toml(path: Path) -> TomlTable:
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise CiError(f"{path} does not exist") from error
    except tomllib.TOMLDecodeError as error:
        raise CiError(f"{path} is not valid TOML: {error}") from error


def _table(value: TomlValue | None, where: str) -> TomlTable:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise CiError(f"{where} must be a table")
    return value


def _text(table: TomlTable, key: str, where: str, *, default: str | None = None) -> str:
    value = table.get(key)
    if value is None and default is not None:
        return default
    if not isinstance(value, str):
        raise CiError(f"{where}.{key} must be a string")
    return value


def _texts(table: TomlTable, key: str, where: str) -> tuple[str, ...] | None:
    value = table.get(key)
    if value is None:
        return None
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise CiError(f"{where}.{key} must be a list of strings")
    return tuple(str(item) for item in value)


def read_config(root: Path) -> CiConfig:
    """Read and validate a repository's ``.github/qvr-ci.toml``.

    Parameters
    ----------
    root : Path
        The repository root.

    Returns
    -------
    CiConfig
        The configuration, with the job names of its layout filled in.

    Raises
    ------
    CiError
        If the file is missing or a field is malformed.
    """
    path = root / CONFIG_PATH
    where = str(path)
    document = _read_toml(path)
    unknown = set(document) - {
        "release",
        "bootstrap",
        "layout",
        "source",
        "checks",
        "provenance",
    }
    if unknown:
        raise CiError(f"{where} has unknown tables: {', '.join(sorted(unknown))}")
    workspace = _workspace_name(root)
    row = _table(document.get("release"), f"{where} [release]")
    unknown = set(row) - set(ReleaseSettings.__field_specs__)
    if unknown:
        raise CiError(
            f"{where} [release] has unknown keys: {', '.join(sorted(unknown))}"
        )
    exact = row.get("exact_members", False)
    if not isinstance(exact, bool):
        raise CiError(f"{where} [release].exact_members must be true or false")
    release = ReleaseSettings(
        repository=_text(row, "repository", "[release]"),
        branch=_text(row, "branch", "[release]"),
        publisher=_text(row, "publisher", "[release]"),
        index=_text(row, "index", "[release]", default=""),
        handle=_text(row, "handle", "[release]", default=""),
        version=_text(row, "version", "[release]", default=""),
        exact_members=exact,
        display_name=_text(row, "display_name", "[release]", default=""),
        description=_text(row, "description", "[release]", default=""),
    )
    _repository_url(release.repository)
    if not release.branch:
        raise CiError(f"{where} [release].branch must name the release branch")
    for field, value in (("publisher", release.publisher), ("index", release.index)):
        if value and not _DID.fullmatch(value):
            raise CiError(
                f"{where} [release].{field} must be a public DID, not {value!r}"
            )
    if workspace:
        if not _VERSION.fullmatch(release.version):
            raise CiError(
                f"{where} [release].version must be the workspace release version "
                f"MAJOR.MINOR.PATCH, not {release.version!r}"
            )
    elif release.version:
        raise CiError(
            f"{where} [release] names a version, but the repository "
            f"root has no {WORKSPACE_MANIFEST}; a single package's version is its "
            "manifest's"
        )
    pins: list[BootstrapPin] = []
    for name, value in _table(document.get("bootstrap"), "[bootstrap]").items():
        table = _table(value, f"{where} [bootstrap.{name}]")
        unknown = set(table) - {"repository", "commit", "path", "workspace"}
        if unknown:
            raise CiError(
                f"{where} [bootstrap.{name}] has unknown keys: {', '.join(sorted(unknown))}"
            )
        whole = table.get("workspace", False)
        if not isinstance(whole, bool):
            raise CiError(f"{where} [bootstrap.{name}].workspace must be true or false")
        if whole and "path" in table:
            raise CiError(
                f"{where} [bootstrap.{name}] pins a workspace, which is read from "
                "the root of its repository; remove path"
            )
        pin = BootstrapPin(
            name=name,
            repository=_text(table, "repository", f"[bootstrap.{name}]"),
            commit=_text(table, "commit", f"[bootstrap.{name}]"),
            path=_relative(
                _text(table, "path", f"[bootstrap.{name}]", default="."),
                f"[bootstrap.{name}].path",
            ),
            workspace=whole,
        )
        if not is_name(name):
            raise CiError(
                f"{where}: invalid bootstrap package name {name!r}: {NAME_RULE}"
            )
        if not _SHA.fullmatch(pin.commit):
            raise CiError(f"{where} [bootstrap.{name}].commit must be a full commit id")
        pin.url()
        pins.append(pin)
    layout_row = _table(document.get("layout"), f"{where} [layout]")
    layout = LayoutSettings(
        directory=_relative(
            _text(layout_row, "directory", "[layout]", default="packages"),
            "[layout].directory",
        ),
        private=_relative(
            _text(layout_row, "private", "[layout]", default="examples"),
            "[layout].private",
        ),
    )
    source_row = _table(document.get("source"), f"{where} [source]")
    extra = tuple(
        _relative(item, "[source].packages")
        for item in _texts(source_row, "packages", "[source]") or ()
    )
    environment = _table(source_row.get("environment"), f"{where} [source].environment")
    variables: dict[str, str] = {}
    for key, value in environment.items():
        if not isinstance(value, str) or not re.fullmatch(r"[A-Z_][A-Z0-9_]*", key):
            raise CiError(
                f"{where} [source].environment maps upper-case names to strings"
            )
        variables[key] = value
    checks_row = _table(document.get("checks"), f"{where} [checks]")
    systems = _texts(checks_row, "systems", "[checks]")
    defaults = (
        (
            "Check the workspace layout",
            "Check the members and list them",
            "Check {member} ({system})",
            "Check the member against its path-linked siblings",
        )
        if workspace
        else (
            "",
            "",
            "Check literate sources ({system})",
            "Check the package from source",
        )
    )
    checks = CheckSettings(
        workflow=_text(checks_row, "workflow", "[checks]", default="check.yml"),
        systems=systems if systems is not None else DEFAULT_SYSTEMS,
        layout_job=_text(checks_row, "layout_job", "[checks]", default=defaults[0]),
        layout_step=_text(checks_row, "layout_step", "[checks]", default=defaults[1]),
        source_job=_text(checks_row, "source_job", "[checks]", default=defaults[2]),
        source_step=_text(checks_row, "source_step", "[checks]", default=defaults[3]),
    )
    if not checks.systems:
        raise CiError(f"{where} [checks].systems must name at least one runner")
    if workspace and "{member}" not in checks.source_job:
        raise CiError(
            f"{where} [checks].source_job must contain {{member}}, since each "
            "member has its own source check"
        )
    if len(checks.systems) > 1 and "{system}" not in checks.source_job:
        raise CiError(
            f"{where} [checks].source_job must contain {{system}} when the checks "
            "run on several systems"
        )
    provenance_row = _table(document.get("provenance"), f"{where} [provenance]")
    if unknown := set(provenance_row) - {"claims"}:
        raise CiError(
            f"{where} [provenance] has unknown keys: {', '.join(sorted(unknown))}"
        )
    provenance = tuple(
        _relative(item, "[provenance].claims")
        for item in _texts(provenance_row, "claims", "[provenance]") or ()
    )
    return CiConfig(
        release=release,
        bootstrap=tuple(sorted(pins, key=lambda pin: pin.name)),
        layout=layout,
        source=SourceSettings(packages=extra, environment=variables),
        checks=checks,
        provenance=provenance,
        workspace=workspace,
    )


def _workspace_name(root: Path) -> str:
    """The name of the workspace at a repository's root.

    Parameters
    ----------
    root : Path
        The repository root.

    Returns
    -------
    str
        The name, or empty when the root has no workspace manifest.

    Raises
    ------
    CiError
        If the workspace manifest is malformed or gives the workspace no
        name.
    """
    if not (root / WORKSPACE_MANIFEST).is_file():
        return ""
    try:
        name = read_workspace_manifest(root).name
    except ManifestError as error:
        raise CiError(str(error)) from error
    if not name:
        raise CiError(
            f"{root / WORKSPACE_MANIFEST} names no workspace: write name in its "
            "[workspace] table, which its members' published names begin with"
        )
    return name


def _relative(path: str, where: str) -> str:
    parts = Path(path).parts
    if Path(path).is_absolute() or ".." in parts or not path:
        raise CiError(f"{where} must be a path inside the repository, not {path!r}")
    return Path(path).as_posix()


def _check_literate(
    root: Path, directory: Path, name: str, package: TomlTable, private: str
) -> tuple[Path, ...]:
    """Check a package's public modules and return the pages to check for links."""
    modules = _texts(package, "modules", f"{name} [package]") or ()
    source = directory / _text(package, "source", f"{name} [package]", default=".")
    if not modules or not source.resolve().is_relative_to(directory.resolve()):
        raise CiError(
            f"{name} must expose at least one public module from inside its directory"
        )

    def outside_cache(file: Path) -> bool:
        return ".qvr" not in file.relative_to(source).parts

    literate = {file for file in source.rglob("*.qvr.md") if outside_cache(file)}
    hidden = source / name / private
    expected = {source / (module.replace(".", "/") + ".qvr.md") for module in modules}
    public = {file for file in literate if not file.is_relative_to(hidden)}
    if expected != public:
        missing = sorted(str(f.relative_to(root)) for f in expected - public)
        extra = sorted(str(f.relative_to(root)) for f in public - expected)
        detail = "; ".join(
            part
            for part in (
                f"declared but missing: {', '.join(missing)}" if missing else "",
                f"present but undeclared: {', '.join(extra)}" if extra else "",
            )
            if part
        )
        raise CiError(f"{name}'s public modules and literate files disagree ({detail})")
    plain = [file for file in source.rglob("*.qvr") if outside_cache(file)]
    if plain:
        raise CiError(
            f"{name} must keep its modules in .qvr.md; generated .qvr copies do not "
            f"belong in git: {', '.join(sorted(str(f.relative_to(root)) for f in plain))}"
        )
    return (directory / "README.md", directory / "CHANGELOG.md", *sorted(literate))


def _workspace_pages(directory: Path, manifest: Manifest) -> set[Path]:
    """The member pages another member can address in the package index."""
    source = directory / manifest.source
    examples = source / manifest.name / EXAMPLES_DIRECTORY
    return {
        directory / "README.md",
        *(
            source / (module.replace(".", "/") + ".qvr.md")
            for module in manifest.modules
        ),
        *(
            path
            for path in examples.glob("*.qvr.md")
            if re.fullmatch(r"[A-Za-z_]\w*\.qvr\.md", path.name, re.ASCII)
        ),
    }


def _check_links(
    root: Path,
    member: Member,
    pages: Sequence[Path],
    workspace_pages: set[Path],
) -> None:
    """Check links once every member has declared its public pages."""
    directory = root / member.path
    for page in pages:
        if not page.is_file():
            continue
        prose = _CODE_SPAN.sub(
            "", _CODE_BLOCK.sub("", page.read_text(encoding="utf-8"))
        )
        for link in _LINK.findall(prose):
            target = page.parent / link
            resolved = target.resolve()
            if resolved.is_relative_to(directory) and resolved.is_file():
                continue
            # A browser follows the path in the repository, not local symlinks.
            # Require both readings to identify the same published page.
            relative = Path(os.path.normpath(page.parent.relative_to(root) / link))
            if (
                not relative.is_absolute()
                and ".." not in relative.parts
                and resolved in workspace_pages
                and root / relative == resolved
                and resolved.is_file()
            ):
                continue
            raise CiError(
                f"{page.relative_to(root)} has a link that does not resolve "
                f"inside {member.name} or to a published workspace page: {link}"
            )


def _check_examples(
    root: Path, directory: Path, manifest: Manifest, private: str
) -> None:
    """Check a listed set of examples against the package's example files.

    A list in ``package.examples`` names every example the index shows, so a
    listed example needs its file, and an example file the list omits is
    refused rather than left out of the index unnoticed. Without a list
    nothing is checked: the publisher's metadata record, or the files
    themselves, decide what the index shows.
    """
    if manifest.examples is None:
        return
    if private != EXAMPLES_DIRECTORY:
        raise CiError(
            f"{manifest.name} lists package.examples, which names files in "
            f"<source>/{manifest.name}/{EXAMPLES_DIRECTORY}/; [layout].private "
            f"is {private!r}, so those files would be published modules"
        )
    folder = directory / manifest.source / manifest.name / EXAMPLES_DIRECTORY
    files = (
        {
            path.name.removesuffix(".qvr.md")
            for path in folder.glob("*.qvr.md")
            if path.is_file()
        }
        if folder.is_dir()
        else set()
    )
    where = folder.relative_to(root)
    missing = [name for name in manifest.examples if name not in files]
    if missing:
        raise CiError(
            f"{manifest.name} lists examples with no file in {where}: "
            + ", ".join(f"{name}.qvr.md" for name in missing)
        )
    unlisted = sorted(files - set(manifest.examples))
    if unlisted:
        raise CiError(
            f"{manifest.name}'s package.examples omits examples in {where}: "
            + ", ".join(f"{name}.qvr.md" for name in unlisted)
            + "; list each where it belongs, or move it out of the directory"
        )


def _check_manifest(root: Path, directory: Path, config: CiConfig) -> Manifest:
    """Parse a member's manifest as a build would, and check its examples."""
    path = directory / "qvr.toml"
    try:
        manifest = parse_manifest(path.read_text(encoding="utf-8"), where=str(path))
    except ManifestError as error:
        raise CiError(str(error)) from error
    _check_examples(root, directory, manifest, config.layout.private)
    return manifest


def _manifest(directory: Path) -> TomlTable:
    return _read_toml(directory / "qvr.toml")


def _read_text(path: Path) -> str:
    """Read a UTF-8 file of the repository.

    Parameters
    ----------
    path : Path
        The file.

    Returns
    -------
    str
        Its text.

    Raises
    ------
    CiError
        If the file does not exist.
    """
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError as error:
        raise CiError(f"{path} does not exist") from error


def _package_table(manifest: TomlTable, where: str) -> TomlTable:
    return _table(manifest.get("package"), f"{where} [package]")


def _member(
    root: Path, directory: Path, manifest: TomlTable, config: CiConfig
) -> tuple[Member, tuple[Path, ...]]:
    """Check one published package's manifest and literate files."""
    where = str(directory / "qvr.toml")
    package = _package_table(manifest, where)
    name = _text(package, "name", where)
    version = _text(package, "version", where)
    if not is_name(name):
        raise CiError(f"{where} names an invalid package {name!r}: {NAME_RULE}")
    if not _VERSION.fullmatch(version):
        raise CiError(
            f"{name} needs a stable version MAJOR.MINOR.PATCH, not {version!r}"
        )
    pages = _check_literate(root, directory, name, package, config.layout.private)
    dependencies: list[MemberDependency] = []
    for dependency, declaration in _table(
        manifest.get("dependencies"), f"{where} [dependencies]"
    ).items():
        dependencies.append(_dependency(name, dependency, declaration))
    relative = directory.resolve().relative_to(root.resolve()).as_posix()
    member = Member(
        name=name,
        version=version,
        path=relative or ".",
        modules=tuple(sorted(_texts(package, "modules", where) or ())),
        dependencies=tuple(sorted(dependencies, key=lambda item: item.name)),
        workspace=config.workspace,
    )
    return member, pages


def _dependency(owner: str, name: str, declaration: TomlValue) -> MemberDependency:
    if isinstance(declaration, str):
        return MemberDependency(name=name, version=declaration)
    table = _table(declaration, f"{owner}/{name}")
    if "path" in table or "git" in table:
        raise CiError(
            f"{owner}/{name} is a {'path' if 'path' in table else 'git'} dependency; "
            "a published release depends only on published packages"
        )
    unknown = set(table) - {"version", "package", "index"}
    if unknown or "version" not in table:
        raise CiError(
            f"{owner}/{name} must declare a version minimum and at most a package "
            "reference or an index"
        )
    package = _text(table, "package", f"{owner}/{name}", default="")
    if package:
        try:
            _publisher, named = parse_package_reference(package)
        except ValueError as error:
            raise CiError(f"{owner}/{name}: {error}") from error
        if named.member != name:
            raise CiError(f"{owner}/{name} names another package: {package}")
    return MemberDependency(
        name=name,
        version=_text(table, "version", f"{owner}/{name}"),
        package=package,
        index=_text(table, "index", f"{owner}/{name}", default=""),
    )


def member_manifests(root: Path, config: CiConfig) -> tuple[Member, ...]:
    """Check every published package of a repository.

    A workspace's members must be directories directly under
    ``config.layout.directory`` whose name is the package name; a single
    package is the root. Each must have a stable version, public modules
    equal to its literate files outside its private directory, no plain
    ``.qvr`` sources, relative links that resolve within the member or to
    pages published by the same workspace, and a manifest
    `parse_manifest` accepts. A manifest that lists ``package.examples``
    needs a file for each listed example, ``<source>/<name>/examples/
    <example>.qvr.md``, and may leave no example file of that directory
    unlisted.

    Parameters
    ----------
    root : Path
        The repository root.
    config : CiConfig
        Its configuration.

    Returns
    -------
    tuple[Member, ...]
        The members, in the order ``qvr-workspace.toml`` lists them.

    Raises
    ------
    CiError
        At the first violation, naming the member and the rule.
    """
    root = root.resolve()
    if not config.workspace:
        single, pages = _member(root, root, _manifest(root), config)
        _check_links(root, single, pages, set())
        _check_manifest(root, root, config)
        return (single,)
    workspace = _read_toml(root / WORKSPACE_MANIFEST)
    paths = _texts(
        _table(workspace.get("workspace"), f"{WORKSPACE_MANIFEST} [workspace]"),
        "members",
        f"{WORKSPACE_MANIFEST} [workspace]",
    )
    if not paths:
        raise CiError(f"{WORKSPACE_MANIFEST} must list at least one member")
    parent = root / config.layout.directory
    members: dict[str, Member] = {}
    documents: dict[str, tuple[Path, ...]] = {}
    targets = {root / "README.md"}
    for relative in paths:
        directory = (root / relative).resolve()
        if directory.parent != parent.resolve():
            raise CiError(
                f"member {relative} must be a directory directly under "
                f"{config.layout.directory}/"
            )
        member, pages = _member(root, directory, _manifest(directory), config)
        if member.name != directory.name:
            raise CiError(
                f"member {relative} names its package {member.name}; a member's "
                "directory is its package name"
            )
        if member.name in members:
            raise CiError(f"{WORKSPACE_MANIFEST} lists {member.name} twice")
        manifest = _check_manifest(root, directory, config)
        targets.update(_workspace_pages(directory, manifest))
        documents[member.name] = pages
        members[member.name] = member
    for name, member in members.items():
        _check_links(root, member, documents[name], targets)
    return tuple(members.values())


def ordered_members(
    members: Sequence[Member], publisher: str, handle: str = ""
) -> tuple[Member, ...]:
    """Order members so each follows the siblings it depends on.

    Every sibling dependency must name the sibling by its qualified name,
    after the workspace publisher (``@<publisher>/<workspace>/<name>``), with
    a minimum the sibling's version satisfies; a dependency on a package outside the
    repository may use any published form.

    Parameters
    ----------
    members : Sequence[Member]
        The checked members.
    publisher : str
        The workspace publisher's DID.
    handle : str
        The publisher's handle, by which a sibling may be named too; empty
        when the configuration gives none.

    Returns
    -------
    tuple[Member, ...]
        The members in dependency layers, each layer sorted by name.

    Raises
    ------
    CiError
        If a sibling is declared without its publisher, its workspace, or
        both, or as another publisher's or workspace's package, a sibling
        minimum is unsatisfied, or the dependencies have a cycle.
    """
    by_name = {member.name: member for member in members}
    for member in members:
        for dependency in member.dependencies:
            sibling = by_name.get(dependency.name)
            if sibling is None:
                continue
            actor, named = dependency.reference()
            if (
                named != sibling.identity()
                or not actor
                or actor not in (publisher, handle)
            ):
                raise CiError(
                    f"{member.name}/{dependency.name} is a sibling and must be "
                    f"declared as {{ version = ..., package = "
                    f'"@{handle or publisher}/{sibling.identity().render()}" }}, so '
                    "its published record names the workspace publisher"
                )
            minimum = _version(dependency.version, f"{member.name}/{dependency.name}")
            actual = Version.parse(sibling.version)
            if not minimum.compatible(actual) or actual.key() < minimum.key():
                raise CiError(
                    f"{member.name}/{dependency.name} requires {minimum.render()}, "
                    f"which the sibling's version {actual.render()} does not satisfy"
                )
    pending = dict(by_name)
    ordered: list[Member] = []
    while pending:
        ready = sorted(
            name
            for name, member in pending.items()
            if not ({d.name for d in member.dependencies} & pending.keys())
        )
        if not ready:
            raise CiError(
                "the members' dependencies contain a cycle among "
                + ", ".join(sorted(pending))
            )
        ordered.extend(pending.pop(name) for name in ready)
    return tuple(ordered)


def _ordered(root: Path, config: CiConfig) -> tuple[Member, ...]:
    """A repository's checked members in dependency order.

    Parameters
    ----------
    root : Path
        The repository root.
    config : CiConfig
        Its configuration.

    Returns
    -------
    tuple[Member, ...]
        The members.

    Raises
    ------
    CiError
        If a member or the order is refused.
    """
    return ordered_members(
        member_manifests(root, config), config.release.publisher, config.release.handle
    )


def _version(text: str, where: str) -> Version:
    try:
        return parse_requirement(text)
    except VersionError as error:
        raise CiError(f"{where}: {error}") from error


def source_checks(root: Path, config: CiConfig) -> tuple[str, ...]:
    """The names of the source checks, in dependency order.

    Every further package's manifest must parse as a build reads it. A
    source check tests the module files its package owns, those whose
    nearest ``qvr.toml`` is the package's, so a package directory that holds
    another package's module files (a workspace whose root is also a
    package holds every member) needs that package checked as well.

    Parameters
    ----------
    root : Path
        The repository root.
    config : CiConfig
        Its configuration.

    Returns
    -------
    tuple[str, ...]
        Every member, then every further package of ``[source].packages``.

    Raises
    ------
    CiError
        If a member or further package is malformed, a further package
        repeats a source check, or a module file below a checked package
        belongs to a package no source check runs.
    """
    root = root.resolve()
    members = _ordered(root, config)
    read_declarations(root, config.provenance, config.release, members)
    names = [member.name for member in members]
    directories = {(root / member.path).resolve() for member in members}
    for relative in config.source.packages:
        directory = (root / relative).resolve()
        path = directory / "qvr.toml"
        try:
            manifest = parse_manifest(_read_text(path), where=str(path))
        except ManifestError as error:
            raise CiError(str(error)) from error
        if manifest.name in names:
            raise CiError(
                f"[source].packages lists {relative}, whose package {manifest.name} "
                "is already a source check"
            )
        names.append(manifest.name)
        directories.add(directory)
    unchecked = sorted(
        {
            owner.relative_to(root).as_posix()
            for directory in directories
            for file in _module_files(directory, directories.__contains__)
            if (owner := _owner(file, directory)) not in directories
        }
    )
    if unchecked:
        raise CiError(
            "module files below a checked package belong to packages no source "
            f"check runs: {', '.join(unchecked)}; list each in [source].packages"
        )
    return tuple(names)


def _ignored(name: str) -> bool:
    """Whether staging leaves out a file or directory of this name.

    Parameters
    ----------
    name : str
        The entry's name.

    Returns
    -------
    bool
        Whether the name matches a pattern of ``_STAGING_IGNORED``.
    """
    return any(fnmatch.fnmatch(name, pattern) for pattern in _STAGING_IGNORED)


def _module_files(directory: Path, stop: Callable[[Path], bool]) -> Iterator[Path]:
    """The module files below a directory, outside ignored and stopping directories.

    Parameters
    ----------
    directory : Path
        The directory to walk.
    stop : Callable[[Path], bool]
        Whether the walk leaves out a directory below the one walked.

    Yields
    ------
    Path
        Each ``.qvr`` or ``.qvr.md`` file, in sorted walk order.
    """
    for current, children, names in directory.walk():
        children[:] = sorted(
            child
            for child in children
            if not _ignored(child) and not stop(current / child)
        )
        for name in sorted(names):
            if name.endswith(MODULE_SUFFIXES) and (current / name).is_file():
                yield current / name


def _owner(file: Path, top: Path) -> Path:
    """The package that owns a module file.

    Parameters
    ----------
    file : Path
        The module file, below ``top``.
    top : Path
        The directory the search stops at.

    Returns
    -------
    Path
        The nearest directory at or above the file's directory that holds a
        ``qvr.toml``, or ``top`` when none below it does.
    """
    current = file.parent
    while current != top and not (current / "qvr.toml").is_file():
        current = current.parent
    return current


def package_modules(directory: Path) -> tuple[Path, ...]:
    """The module files a package owns: those whose nearest ``qvr.toml`` is its own.

    The walk leaves out the directories a source stage leaves out (``.qvr``
    caches, virtual environments, and the like) and every directory below
    the package that holds a ``qvr.toml`` of its own.

    Parameters
    ----------
    directory : Path
        The package's directory.

    Returns
    -------
    tuple[Path, ...]
        The files, relative to the directory, in sorted walk order.
    """
    return tuple(
        file.relative_to(directory)
        for file in _module_files(
            directory, lambda below: (below / "qvr.toml").is_file()
        )
    )


def layout(
    root: Path,
    config: CiConfig,
    *,
    previous: Callable[[], tuple[Version, Mapping[str, Version]] | None] | None = None,
    environ: Mapping[str, str] | None = None,
) -> tuple[str, ...]:
    """Run ``qvr ci layout``: check the repository and list its source checks.

    The list is written as JSON to stdout and, under GitHub Actions, as the
    ``members`` output (``GITHUB_OUTPUT``) that the source matrix reads.

    Parameters
    ----------
    root : Path
        The repository root.
    config : CiConfig
        Its configuration.
    previous : Callable[[], tuple[Version, Mapping[str, Version]] | None] | None
        Reads the newest published workspace release before the configured
        version, with its member versions, or ``None`` when there is none;
        the configured version is checked against the member changes since.
        By default the publisher's public records are read.
    environ : Mapping[str, str] | None
        The environment; ``os.environ`` when ``None``.

    Returns
    -------
    tuple[str, ...]
        The source checks in dependency order.

    Raises
    ------
    CiError
        If a member, the order, or the workspace version is refused.
    """
    environ = os.environ if environ is None else environ
    checks = source_checks(root, config)
    if config.workspace:
        members = member_manifests(root, config)
        earlier = (previous or _published_previous(config))()
        if earlier is not None:
            earlier_version, earlier_members = earlier
            diff = diff_workspace_members(
                config.workspace,
                earlier_version,
                earlier_members,
                {member.name: Version.parse(member.version) for member in members},
            )
            try:
                diff.check(Version.parse(config.release.version))
            except BumpError as error:
                raise CiError(str(error)) from error
    output = environ.get("GITHUB_OUTPUT")
    if output:
        with Path(output).open("a", encoding="utf-8") as stream:
            stream.write(f"members={json.dumps(list(checks))}\n")
    return checks


def previous_workspace_release(
    repository: RecordRepository, name: str, version: Version
) -> tuple[Version, dict[str, Version]] | None:
    """The newest published release of a workspace before a version.

    Parameters
    ----------
    repository : RecordRepository
        The workspace publisher's repository.
    name : str
        The workspace.
    version : Version
        The version being released.

    Returns
    -------
    tuple[Version, dict[str, Version]] | None
        The earlier release's version and its members' versions by name, or
        ``None`` when the workspace has no earlier release.

    Raises
    ------
    CiError
        If the earlier release's record is malformed.
    """
    publisher = WorkspacePublisher(repository)
    earlier = [
        released
        for released in publisher.versions(name)
        if released.key() < version.key()
    ]
    if not earlier:
        return None
    try:
        release = publisher.release(name, earlier[-1])
    except PackageIndexError as error:
        raise CiError(str(error)) from error
    return release.version, {member.name: member.version for member in release.members}


def _published_previous(
    config: CiConfig,
) -> Callable[[], tuple[Version, dict[str, Version]] | None]:
    def read() -> tuple[Version, dict[str, Version]] | None:
        repository = atindex.connect_repository(f"{SCHEME}{config.release.publisher}")
        return previous_workspace_release(
            repository, config.workspace, Version.parse(config.release.version)
        )

    return read


def _qvr(*arguments: str) -> list[str]:
    return [sys.executable, "-m", "quivers.cli", *arguments]


def run_command(
    arguments: Sequence[str], cwd: Path, env: Mapping[str, str] | None = None
) -> None:
    """Run one command of a check, its output going to the console.

    Parameters
    ----------
    arguments : Sequence[str]
        The command and its arguments; no shell interpolates them.
    cwd : Path
        Where to run.
    env : Mapping[str, str] | None
        The environment; the current one when ``None``.

    Raises
    ------
    CiError
        If the command exits with a failure.
    """
    completed = subprocess.run(
        list(arguments), cwd=cwd, env=None if env is None else dict(env), check=False
    )
    if completed.returncode != 0:
        raise CiError(
            f"{' '.join(arguments)} failed in {cwd} with exit status "
            f"{completed.returncode}"
        )


def _git(cwd: Path, *arguments: str) -> str:
    try:
        return run_git(list(arguments), cwd=cwd).decode("utf-8").strip()
    except GitError as error:
        raise CiError(str(error)) from error


def _fetch_pin(url: str, commit: str, directory: Path) -> None:
    directory.mkdir(parents=True)
    _git(directory, "init", "--quiet")
    _git(directory, "fetch", "--quiet", "--no-tags", "--depth=1", url, commit)
    _git(directory, "checkout", "--quiet", "--detach", commit)


class PinnedWorkspace(dx.Model):
    """A workspace a ``[bootstrap]`` pin provides, as its own configuration names it.

    Attributes
    ----------
    name : str
        The workspace's name, which the pinned ``qvr-workspace.toml`` gives.
    publisher : str
        The pinned ``[release].publisher`` DID.
    handle : str
        The pinned ``[release].handle``, or empty.
    version : str
        The pinned workspace release version, ``[release].version``.
    members : tuple[str, ...]
        The member packages, in the order its ``qvr-workspace.toml`` lists
        them.
    """

    name: str
    publisher: str
    handle: str
    version: str
    members: tuple[str, ...]


def _pinned_package(pin: BootstrapPin, checkout: Path) -> Path:
    """The directory of the package a bootstrap pin provides.

    Parameters
    ----------
    pin : BootstrapPin
        The pin, whose ``path`` locates the package in its checkout.
    checkout : Path
        The pinned repository's checkout at the pinned commit.

    Returns
    -------
    Path
        The package's directory.

    Raises
    ------
    CiError
        If the path leaves the checkout or holds no ``qvr.toml``, or the
        manifest there names another package.
    """
    directory = (checkout / pin.path).resolve()
    if not directory.is_relative_to(checkout) or not (directory / "qvr.toml").is_file():
        raise CiError(
            f"[bootstrap.{pin.name}].path {pin.path!r} has no qvr.toml at "
            f"{pin.repository} {pin.commit[:12]}"
        )
    found = _text(
        _package_table(_manifest(directory), str(directory)), "name", pin.name
    )
    if found != pin.name:
        raise CiError(
            f"the bootstrap pin for {pin.name} names another package: "
            f"{pin.path!r} at {pin.repository} {pin.commit[:12]} is {found}"
        )
    return directory


def _pinned_workspace(
    pin: BootstrapPin, checkout: Path
) -> tuple[PinnedWorkspace, dict[str, Path]]:
    """The workspace a ``workspace = true`` bootstrap pin provides.

    Parameters
    ----------
    pin : BootstrapPin
        The pin, named after the workspace.
    checkout : Path
        The pinned repository's checkout at the pinned commit.

    Returns
    -------
    tuple[PinnedWorkspace, dict[str, Path]]
        The workspace release the checkout's configuration states, and the
        directory of each member by package name.

    Raises
    ------
    CiError
        If the checkout has no root workspace manifest, its configuration
        is invalid or releases another workspace, or a member lies outside
        the checkout or is listed twice.
    """
    where = f"[bootstrap.{pin.name}] at {pin.repository} {pin.commit[:12]}"
    if not (checkout / WORKSPACE_MANIFEST).is_file():
        raise CiError(f"{where} pins a workspace, but has no root {WORKSPACE_MANIFEST}")
    try:
        config = read_config(checkout)
    except CiError as error:
        raise CiError(f"{where}: {error}") from error
    settings = config.release
    if config.workspace != pin.name:
        raise CiError(
            f"the bootstrap pin for {pin.name} names another workspace: {where} "
            f"releases {config.workspace}"
        )
    try:
        listed = read_workspace_manifest(checkout)
    except ManifestError as error:
        raise CiError(f"{where}: {error}") from error
    members: dict[str, Path] = {}
    for relative in listed.members:
        directory = (checkout / relative).resolve()
        if not directory.is_relative_to(checkout):
            raise CiError(f"{where} lists a member outside the repository: {relative}")
        name = _text(_package_table(_manifest(directory), relative), "name", relative)
        if name in members:
            raise CiError(f"{where} lists {name} twice")
        members[name] = directory
    return (
        PinnedWorkspace(
            name=config.workspace,
            publisher=settings.publisher,
            handle=settings.handle,
            version=settings.version,
            members=tuple(members),
        ),
        members,
    )


def _workspace_requirements(
    directory: Path, text: str
) -> tuple[WorkspaceDependency, ...]:
    """A package's ``[workspaces]`` entries, with those its workspace manifest adds.

    Parameters
    ----------
    directory : Path
        The package's directory.
    text : str
        The text of its ``qvr.toml``.

    Returns
    -------
    tuple[WorkspaceDependency, ...]
        The workspace dependencies of the package.

    Raises
    ------
    CiError
        If the manifest or the workspace manifest is invalid.
    """
    where = str(directory / "qvr.toml")
    try:
        return with_member_workspaces(
            parse_manifest(text, where=where), directory
        ).workspaces
    except ManifestError as error:
        raise CiError(str(error)) from error


def stage_sources(root: Path, config: CiConfig, stage: Path) -> dict[str, Path]:
    """Copy the repository so every dependency is a sibling or a reviewed commit.

    The copy leaves out ``.git``, ``.qvr``, ``qvr.lock``, virtual
    environments, and caches. Each bootstrap pin is fetched once per
    repository and commit. A package pin's package is the directory ``path``
    of that checkout, whose manifest must name the pin; a workspace pin's
    packages are the members of the workspace at the checkout's root, whose
    ``qvr-workspace.toml`` must name the workspace the pin names. No two pins,
    and no pin and the repository, may provide one package.

    Every dependency of every member, further package, and pinned package
    reached from them is then rewritten to name a sibling or a pinned
    package of the qualified name it declares, whose version must satisfy the
    declared minimum. A sibling is
    source under development and becomes a path dependency, read as written.
    A pinned package is fetched source and becomes a git dependency on a
    commit in the staged checkout, so a build reads it at the running
    compiler's language surface (`quivers.packages.surface`), as it reads the
    same package fetched from its own repository. Every ``[workspaces]``
    entry, the package's own or one its workspace manifest adds, must name a
    pinned workspace by its publisher, with a minimum its pinned version
    satisfies, and becomes one git dependency per member; the entries are
    then removed from the staged manifests and workspace manifests, so no
    build resolves a workspace from the network.

    Parameters
    ----------
    root : Path
        The repository root.
    config : CiConfig
        Its configuration.
    stage : Path
        An empty directory to stage in.

    Returns
    -------
    dict[str, Path]
        Every staged package's directory, by name.

    Raises
    ------
    CiError
        If a pin names another package or workspace, two sources provide one
        package, a pin is unused, a dependency or workspace dependency has
        no sibling or pin, a minimum or publisher is unsatisfied, or a
        pinned package depends on a package of the repository or, through
        other pins, on itself.
    """
    members = member_manifests(root, config)
    name = members[0].name if not config.workspace else "source"
    copy = stage / name
    shutil.copytree(root, copy, ignore=shutil.ignore_patterns(*_STAGING_IGNORED))
    packages: dict[str, Path] = {
        member.name: (copy / member.path).resolve() for member in members
    }
    checked = list(packages)
    for relative in config.source.packages:
        directory = (copy / relative).resolve()
        package = _text(
            _package_table(_manifest(directory), relative), "name", relative
        )
        packages[package] = directory
        checked.append(package)
    checkouts: dict[tuple[str, str], Path] = {}
    pins = {pin.name: pin for pin in config.bootstrap}
    provider: dict[str, str] = {}
    workspaces: dict[str, PinnedWorkspace] = {}
    for pin in config.bootstrap:
        key = (pin.url(), pin.commit)
        if key not in checkouts:
            checkouts[key] = stage / "pins" / str(len(checkouts))
            _fetch_pin(*key, checkouts[key])
        checkout = checkouts[key].resolve()
        if pin.workspace:
            pinned, provided = _pinned_workspace(pin, checkout)
            workspaces[pin.name] = pinned
        else:
            provided = {pin.name: _pinned_package(pin, checkout)}
        for package, directory in provided.items():
            if package in provider:
                raise CiError(
                    f"[bootstrap.{provider[package]}] and [bootstrap.{pin.name}] "
                    f"both provide {package}; pin each package once"
                )
            if package in packages:
                raise CiError(
                    f"[bootstrap.{pin.name}] pins {package}, a package this "
                    "repository holds; siblings are linked from the repository itself"
                )
            packages[package] = directory
            provider[package] = pin.name
    links: dict[str, tuple[str, ...]] = {}
    frontier = list(checked)
    while frontier:
        current = frontier.pop()
        if current in links:
            continue
        links[current] = _links(current, packages, provider, workspaces)
        frontier.extend(links[current])
    for directory in (copy, *checkouts.values()):
        path = directory / WORKSPACE_MANIFEST
        if not path.is_file():
            continue
        document = tomlkit.parse(path.read_text(encoding="utf-8"))
        if "workspaces" in document:
            del document["workspaces"]
            path.write_text(tomlkit.dumps(document), encoding="utf-8")
    used = {provider[package] for package in links if package in provider}
    unused = sorted({pin.name for pin in config.bootstrap} - used)
    if unused:
        raise CiError(f"remove the unused bootstrap pins: {', '.join(unused)}")
    commits: dict[str, GitSource] = {}
    for package in _pin_order(links, provider):
        _write_links(packages[package], links[package], packages, commits)
        pin = pins[provider[package]]
        checkout = checkouts[pin.url(), pin.commit].resolve()
        commits[package] = _commit_package(package, packages[package], checkout)
    for package in links.keys() - provider.keys():
        _write_links(packages[package], links[package], packages, commits)
    return packages


def _pin_order(
    links: Mapping[str, tuple[str, ...]], provider: Mapping[str, str]
) -> tuple[str, ...]:
    """The pinned packages a build reaches, each after those it depends on.

    Parameters
    ----------
    links : Mapping[str, tuple[str, ...]]
        The dependencies of each reached package.
    provider : Mapping[str, str]
        The pin providing each pinned package.

    Returns
    -------
    tuple[str, ...]
        The reached packages a pin provides, in dependency order.

    Raises
    ------
    CiError
        If one of them depends on a package no pin provides, or on itself
        through others.
    """
    pinned = {name: links[name] for name in sorted(links) if name in provider}
    for name, dependencies in pinned.items():
        for dependency in dependencies:
            if dependency not in provider:
                raise CiError(
                    f"{name}, which [bootstrap.{provider[name]}] pins, depends on "
                    f"{dependency}, a package this repository holds; pin a release "
                    f"of {name} that does not depend on this repository's workspace"
                )
    try:
        return tuple(graphlib.TopologicalSorter(pinned).static_order())
    except graphlib.CycleError as error:
        raise CiError(
            f"the pinned packages depend on each other: {' -> '.join(error.args[1])}"
        ) from error


def _write_links(
    directory: Path,
    links: Sequence[str],
    packages: Mapping[str, Path],
    commits: Mapping[str, GitSource],
) -> None:
    """Rewrite one staged package's manifest to name its staged dependencies.

    Parameters
    ----------
    directory : Path
        The package's directory.
    links : Sequence[str]
        The packages it depends on.
    packages : Mapping[str, Path]
        Every staged package's directory, by name.
    commits : Mapping[str, GitSource]
        The staged commit of each pinned package. A dependency with none is
        a package of the repository, linked by path.
    """
    path = directory / "qvr.toml"
    document = tomlkit.parse(path.read_text(encoding="utf-8"))
    if links:
        if "dependencies" not in document:
            document["dependencies"] = tomlkit.table()
        dependencies = document["dependencies"]
        assert isinstance(dependencies, dict)
        for dependency in links:
            linked = tomlkit.inline_table()
            commit = commits.get(dependency)
            if commit is None:
                target = packages[dependency]
                linked["path"] = Path(os.path.relpath(target, directory)).as_posix()
            else:
                linked["git"] = commit.url
                linked["rev"] = commit.rev
            dependencies[dependency] = linked
    if "workspaces" in document:
        del document["workspaces"]
    path.write_text(tomlkit.dumps(document), encoding="utf-8")


def _commit_package(name: str, directory: Path, checkout: Path) -> GitSource:
    """Commit a pinned package to its checkout as a repository's top directory.

    The commit holds the package's files as the pinned commit has them, with
    the staged manifests in place of the authored ones. It is a branch of the
    checkout named after the package, so a fetch of the checkout has it.

    Parameters
    ----------
    name : str
        The package.
    directory : Path
        Its directory in the checkout, whose manifests are staged.
    checkout : Path
        The checkout, at the pinned commit.

    Returns
    -------
    GitSource
        The checkout's URL and the commit.

    Raises
    ------
    CiError
        If a git command fails.
    """
    relative = directory.relative_to(checkout).as_posix()
    _git(checkout, "read-tree", f"HEAD:{'' if relative == '.' else relative}")
    for manifest in ("qvr.toml", WORKSPACE_MANIFEST):
        file = directory / manifest
        if file.is_file():
            blob = _git(checkout, "hash-object", "-w", "--no-filters", str(file))
            entry = f"100644,{blob},{manifest}"
            _git(checkout, "update-index", "--add", "--cacheinfo", entry)
    commit = _git(
        checkout,
        *("-c", "user.name=qvr ci", "-c", "user.email=qvr-ci@localhost"),
        *("commit-tree", "-m", f"Stage {name}", _git(checkout, "write-tree")),
    )
    _git(checkout, "update-ref", f"refs/heads/{name}", commit)
    return GitSource(url=checkout.as_uri(), rev=commit)


def _check_staged_name(
    current: str, dependency: str, declaration: TomlValue, directory: Path
) -> None:
    """Refuse a dependency that names another package than the one staged for it.

    Parameters
    ----------
    current : str
        The depending package.
    dependency : str
        The name the dependency is declared under.
    declaration : TomlValue
        Its declaration.
    directory : Path
        The staged package's directory.

    Raises
    ------
    CiError
        If the declaration names a package of another workspace, or of none,
        or the staged package's workspace has no name.
    """
    if isinstance(declaration, dict) and {"path", "git"} & set(declaration):
        return
    _publisher, named = _dependency(current, dependency, declaration).reference()
    try:
        staged = published_name(directory)
    except (ManifestError, ReleaseError) as error:
        raise CiError(f"{current}/{dependency}: {error}") from error
    if named != staged:
        raise CiError(
            f"{current} depends on {named.render()}, but the package staged for it is "
            f"{staged.render()}; name that one in package, or pin the other"
        )


def _links(
    current: str,
    packages: Mapping[str, Path],
    provider: Mapping[str, str],
    workspaces: Mapping[str, PinnedWorkspace],
) -> tuple[str, ...]:
    """The staged packages one staged package depends on.

    Parameters
    ----------
    current : str
        The package.
    packages : Mapping[str, Path]
        Every staged package's directory, by name.
    provider : Mapping[str, str]
        The pin providing each pinned package.
    workspaces : Mapping[str, PinnedWorkspace]
        The pinned workspaces, by name.

    Returns
    -------
    tuple[str, ...]
        The siblings and pinned packages its dependencies name, then the
        members of the workspaces it depends on.

    Raises
    ------
    CiError
        If a dependency has no sibling or pin or names another package than
        the one it has, a workspace dependency no workspace pin, or a minimum
        or publisher is unsatisfied.
    """
    directory = packages[current]
    path = directory / "qvr.toml"
    text = path.read_text(encoding="utf-8")
    links: dict[str, None] = {}
    declared = _table(tomllib.loads(text).get("dependencies"), f"{path} [dependencies]")
    for dependency, declaration in declared.items():
        target = packages.get(dependency)
        if target is None:
            raise CiError(
                f"{current} depends on {dependency}, which is neither a "
                "package of this repository nor a [bootstrap] pin"
            )
        _check_staged_name(current, dependency, declaration, target)
        minimum_text = (
            declaration
            if isinstance(declaration, str)
            else _table(declaration, f"{current}/{dependency}").get("version")
        )
        if isinstance(minimum_text, str):
            minimum = _version(minimum_text, f"{current}/{dependency}")
            actual = Version.parse(
                _text(
                    _package_table(_manifest(target), dependency), "version", dependency
                )
            )
            if not minimum.compatible(actual) or actual.key() < minimum.key():
                raise CiError(
                    f"{current}/{dependency} requires {minimum.render()}, which "
                    f"the {'pinned' if dependency in provider else 'sibling'} "
                    f"version {actual.render()} does not satisfy"
                )
        links[dependency] = None
    for requirement in _workspace_requirements(directory, text):
        pinned = workspaces.get(requirement.name)
        if pinned is None:
            raise CiError(
                f"{current} depends on the workspace {requirement.reference()}, "
                f"which no [bootstrap.{requirement.name}] workspace pin provides"
            )
        if requirement.publisher not in {pinned.publisher, pinned.handle} - {""}:
            raise CiError(
                f"{current} depends on the workspace {requirement.reference()}, but "
                f"the workspace [bootstrap.{pinned.name}] pins is released by "
                f"{pinned.publisher}"
            )
        actual = Version.parse(pinned.version)
        if (
            not requirement.minimum.compatible(actual)
            or actual.key() < requirement.minimum.key()
        ):
            raise CiError(
                f"{current} requires the workspace {requirement.reference()} "
                f"{requirement.minimum.render()}, which the pinned version "
                f"{actual.render()} does not satisfy"
            )
        for member in pinned.members:
            links[member] = None
    return tuple(links)


class CheckPart(dx.Model):
    """One part of a package's tests, which a single share runs.

    Attributes
    ----------
    path : str
        A module file the package owns, or its ``checks`` directory, relative
        to the package.
    tests : int
        The tests it declares.
    """

    path: str
    tests: int


class Share(dx.Model):
    """One share of a source check's tests.

    Attributes
    ----------
    number : int
        Which share, from 1 to ``count``.
    count : int
        The number of shares.
    """

    number: int
    count: int


class StagedPackage(dx.Model):
    """A package of a prepared directory.

    Attributes
    ----------
    name : str
        The package.
    path : str
        Its directory, relative to the prepared directory.
    """

    name: str
    path: str


class PreparedCheck(dx.Model):
    """What a prepared directory holds, its ``prepared.json``.

    Attributes
    ----------
    commit : str
        The repository commit it was prepared from.
    member : str
        The source check it is of.
    quivers : str
        The Quivers version that locked and built it.
    packages : tuple[StagedPackage, ...]
        Every staged package, by name.
    parts : tuple[CheckPart, ...]
        The parts of the member's tests.
    """

    commit: str
    member: str
    quivers: str
    packages: tuple[StagedPackage, ...]
    parts: tuple[CheckPart, ...] = ()


def parse_share(text: str) -> Share:
    """Read a share written ``K/N``.

    Parameters
    ----------
    text : str
        The share, such as ``2/6``.

    Returns
    -------
    Share
        Share K of N.

    Raises
    ------
    CiError
        If the text is not two positive integers, or K is greater than N.
    """
    found = _SHARE.fullmatch(text)
    share = None if found is None else Share(number=int(found[1]), count=int(found[2]))
    if share is None or share.number > share.count:
        raise CiError(
            f"{text!r} is not a share: write K/N with K from 1 to N, such as 2/6"
        )
    return share


def check_parts(directory: Path) -> tuple[CheckPart, ...]:
    """The parts of a package's tests, each with the tests it declares.

    Parameters
    ----------
    directory : Path
        The package's directory.

    Returns
    -------
    tuple[CheckPart, ...]
        Every module file the package owns (`package_modules`), whether or
        not it declares a test, then its ``checks`` directory when it has
        one, whose tests are the ``test`` functions of its Python files.

    Raises
    ------
    CiError
        If a file does not parse, naming it.
    """
    parts: list[CheckPart] = []
    for module in package_modules(directory):
        try:
            count = _runner.declared_tests(directory / module)
        except (ParseError, ValueError) as error:
            raise CiError(f"{directory / module}: {error}") from error
        parts.append(CheckPart(path=module.as_posix(), tests=count))
    checks = directory / CHECKS_DIRECTORY
    if checks.is_dir():
        count = 0
        for file in sorted(checks.rglob("*.py")):
            try:
                tree = ast.parse(file.read_bytes(), filename=str(file))
            except SyntaxError as error:
                raise CiError(f"{file}: {error}") from error
            count += sum(
                isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
                and node.name.startswith("test")
                for node in ast.walk(tree)
            )
        parts.append(CheckPart(path=CHECKS_DIRECTORY, tests=count))
    return tuple(parts)


def share_count(parts: Sequence[CheckPart]) -> int:
    """The number of shares to divide a source check's tests into.

    Parameters
    ----------
    parts : Sequence[CheckPart]
        The parts of the tests.

    Returns
    -------
    int
        One for each `TESTS_PER_SHARE` declared tests, and no more than there
        are parts, so that no share is empty; 1 when there is nothing to test.
    """
    total = sum(part.tests for part in parts)
    return max(1, min(len(parts), -(-total // TESTS_PER_SHARE)))


def parts_of_share(parts: Sequence[CheckPart], share: Share) -> tuple[CheckPart, ...]:
    """The parts one share runs.

    The parts with the most tests are placed first, each in the share with the
    fewest tests so far, and of those in the one with the fewest parts. The
    division depends on the parts and the number of shares alone, so jobs that
    each compute their own share together run every part once.

    Parameters
    ----------
    parts : Sequence[CheckPart]
        The parts of the tests.
    share : Share
        The share.

    Returns
    -------
    tuple[CheckPart, ...]
        Its parts, in the order of ``parts``; none when there are fewer parts
        than shares and no part falls to it.
    """
    loads = [(0, 0)] * share.count
    placed: dict[str, int] = {}
    for part in sorted(parts, key=lambda part: (-part.tests, part.path)):
        least = min(range(share.count), key=lambda index: (loads[index], index))
        tests, held = loads[least]
        loads[least] = (tests + part.tests, held + 1)
        placed[part.path] = least + 1
    return tuple(part for part in parts if placed[part.path] == share.number)


def _command_environment(config: CiConfig) -> dict[str, str]:
    """The environment of every command of a source check."""
    return {
        **os.environ,
        **config.source.environment,
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
    }


def _packages_as_read(
    stage: Path, packages: Mapping[str, Path], environment: Mapping[str, str]
) -> dict[str, Path]:
    """The directories a check finds the staged packages in.

    A sibling is read as written, at its staged directory. A pinned package
    is read as a build reads a git dependency on its staged commit, at the
    running compiler's language surface (`quivers.packages._pin_reads`).

    Parameters
    ----------
    stage : Path
        The directory `stage_sources` staged in.
    packages : Mapping[str, Path]
        What it returned.
    environment : Mapping[str, str]
        The environment to read the pinned packages in.

    Returns
    -------
    dict[str, Path]
        The directory of each package by name. A member of a pinned workspace
        that no package of the repository reaches is not staged as a
        dependency, and is left out.

    Raises
    ------
    CiError
        If a pinned package cannot be read at the running surface.
    """
    root = (stage / "pins").resolve()
    found = {
        name: directory
        for name, directory in packages.items()
        if not directory.is_relative_to(root)
    }
    pins = tuple(
        StagedPin(
            name=name,
            directory=str(packages[name]),
            url=checkout.as_uri(),
            commit=commit,
        )
        for checkout in (sorted(root.iterdir()) if root.is_dir() else ())
        for name, commit in _staged_commits(checkout).items()
    )
    if not pins:
        return found
    request, answer = stage / "pins.json", stage / "pin-reads.json"
    request.write_text(
        PinRequest(cache=str(root), pins=pins).model_dump_json(), encoding="utf-8"
    )
    run_command(
        [sys.executable, "-m", _pin_reads.__name__, str(request), str(answer)],
        stage,
        environment,
    )
    reads = PinReads.model_validate_json(answer.read_text(encoding="utf-8"))
    return {**found, **{read.name: Path(read.directory) for read in reads.packages}}


def _staged_commits(checkout: Path) -> dict[str, str]:
    """The commit of each package `_commit_package` made a branch of a checkout for."""
    listed = _git(
        checkout,
        "for-each-ref",
        "--format=%(refname:short) %(objectname)",
        "refs/heads",
    )
    return dict(line.split() for line in listed.splitlines())


def _check_environment(
    config: CiConfig, packages: Mapping[str, Path], source_root: Path | None
) -> dict[str, str]:
    """The environment of the commands that lock, build, and test a package."""
    environment = {
        **_command_environment(config),
        PACKAGES_VARIABLE: json.dumps(
            {name: str(path) for name, path in sorted(packages.items())}
        ),
    }
    if source_root is not None:
        environment[SOURCE_ROOT_VARIABLE] = str(source_root.resolve())
    return environment


def _build_package(directory: Path, environment: Mapping[str, str]) -> None:
    """Lock, fetch, and build offline one staged package."""
    run_command(_qvr("lock", "--package", "."), directory, environment)
    run_command(_qvr("fetch", "--package", "."), directory, environment)
    run_command(
        _qvr("build", "--offline", "--package", "."),
        directory,
        {**environment, "GIT_ALLOW_PROTOCOL": ""},
    )


def _test_package(
    directory: Path, environment: Mapping[str, str], paths: Sequence[str]
) -> None:
    """Test module files of a built package, and its ``checks`` if among the paths."""
    offline = {**environment, "GIT_ALLOW_PROTOCOL": ""}
    modules = [path for path in paths if path != CHECKS_DIRECTORY]
    if modules:
        run_command(_qvr("test", "--no-cache", *modules), directory, offline)
    if CHECKS_DIRECTORY in paths:
        run_command(
            [sys.executable, "-m", "pytest", "-q", CHECKS_DIRECTORY], directory, offline
        )


def _test_paths(directory: Path) -> tuple[str, ...]:
    """The module files a package owns, and its ``checks`` when it has one."""
    modules = tuple(path.as_posix() for path in package_modules(directory))
    has_checks = (directory / CHECKS_DIRECTORY).is_dir()
    return (*modules, CHECKS_DIRECTORY) if has_checks else modules


def check_package(
    directory: Path,
    config: CiConfig,
    packages: Mapping[str, Path],
    *,
    source_root: Path | None = None,
    share: Share | None = None,
) -> None:
    """Lock, fetch, build offline, and test one staged package.

    Runs ``qvr lock``, ``qvr fetch``, and ``qvr build --offline`` with
    ``--package .``, so a package at a workspace's root is locked as itself
    rather than as the workspace's members; then ``qvr test --no-cache``
    over the module files the package owns (`package_modules`), when it owns
    any, and ``python -m pytest -q checks`` when the package has a
    ``checks`` directory. The build and the tests run with git transports
    disabled, so they read only what the lock fetched. Every command sees
    ``QVR_CI_PACKAGES``, a JSON object mapping each staged package's name to
    its directory, so a check can find a sibling or a pinned package. When provided,
    ``QVR_CI_SOURCE_ROOT`` names the original checkout so checks can inspect
    authored manifests before staging changes dependency declarations.

    Parameters
    ----------
    directory : Path
        The staged package.
    config : CiConfig
        The configuration, whose ``[source].environment`` is set.
    packages : Mapping[str, Path]
        Every staged package's directory, by name.
    source_root : Path | None
        The original checkout from which the source check was staged.
    share : Share | None
        The share of the tests to run; all of them when ``None``.

    Raises
    ------
    CiError
        If a command fails, or a share is asked for and a file with tests
        does not parse.
    """
    environment = _check_environment(config, packages, source_root)
    _build_package(directory, environment)
    paths = (
        _test_paths(directory)
        if share is None
        else tuple(part.path for part in parts_of_share(check_parts(directory), share))
    )
    _test_package(directory, environment, paths)


def source(
    root: Path,
    config: CiConfig,
    member: str | None = None,
    *,
    stage: Path | None = None,
    share: Share | None = None,
) -> tuple[str, ...]:
    """Run ``qvr ci source``: check members against their path-linked siblings.

    Parameters
    ----------
    root : Path
        The repository root.
    config : CiConfig
        Its configuration.
    member : str | None
        The one source check to run; every one, in dependency order, when
        ``None``.
    stage : Path | None
        An empty directory to stage in; a temporary one when ``None``.
    share : Share | None
        The share of each check's tests to run; all of them when ``None``.

    Returns
    -------
    tuple[str, ...]
        The checks that ran.

    Raises
    ------
    CiError
        If the member name is invalid or unknown, staging is refused, or a
        check fails.
    """
    selected = _selected_checks(root, config, member)
    if stage is None:
        with tempfile.TemporaryDirectory(prefix="qvr-ci-") as directory:
            return _source(root, config, selected, Path(directory), share)
    return _source(root, config, selected, stage, share)


def _selected_checks(
    root: Path, config: CiConfig, member: str | None
) -> tuple[str, ...]:
    """The source check of a name, or every one when it is ``None``."""
    checks = source_checks(root, config)
    if member is not None and (not is_name(member) or member not in checks):
        raise CiError(
            f"{member!r} is not a source check of this repository; choose one of "
            + ", ".join(checks)
        )
    return checks if member is None else (member,)


def _source(
    root: Path,
    config: CiConfig,
    selected: tuple[str, ...],
    stage: Path,
    share: Share | None,
) -> tuple[str, ...]:
    staged = stage_sources(root, config, stage)
    packages = _packages_as_read(stage, staged, _command_environment(config))
    for name in selected:
        print(f"checking {name} from source", flush=True)
        check_package(packages[name], config, packages, source_root=root, share=share)
    return selected


def _committed(root: Path) -> str:
    """The commit a repository's tracked files are at.

    Parameters
    ----------
    root : Path
        The repository root.

    Returns
    -------
    str
        The commit.

    Raises
    ------
    CiError
        If a tracked file differs from it, or the root is in no repository.
    """
    commit = _git(root, "rev-parse", "HEAD")
    if changed := _git(root, "status", "--porcelain", "--untracked-files=no"):
        raise CiError(
            f"a prepared directory is of a commit, and tracked files differ from "
            f"{commit[:12]}:\n{changed}\ncommit them first"
        )
    return commit


def prepare_source(
    root: Path, config: CiConfig, member: str, directory: Path
) -> tuple[str, ...]:
    """Run ``qvr ci source --prepare``: all of a source check but its tests.

    The directory then holds everything `check_prepared` reads: the staged
    repository and pins, the lock, the fetched sources, and the copies of the
    dependencies migrated to the running language surface. It may be moved,
    to another machine too. Checked modules the build stored are signed with
    a key of the user, so another user's run checks those modules again.

    Parameters
    ----------
    root : Path
        The repository root.
    config : CiConfig
        Its configuration.
    member : str
        The source check.
    directory : Path
        Where to prepare it: a directory that is absent or empty, outside the
        repository.

    Returns
    -------
    tuple[str, ...]
        The shares to divide the tests into, each as ``K/N`` (`share_count`).

    Raises
    ------
    CiError
        If the member is no source check, tracked files have uncommitted
        changes, the directory is inside the repository or not empty, staging
        is refused, a command fails, or a file with tests does not parse.
    """
    _selected_checks(root, config, member)
    commit = _committed(root)
    stage = directory.resolve()
    if stage.is_relative_to(root.resolve()):
        raise CiError(f"{directory} is inside the repository; prepare outside it")
    if stage.exists() and (not stage.is_dir() or any(stage.iterdir())):
        raise CiError(f"{directory} is not an empty directory")
    stage.mkdir(parents=True, exist_ok=True)
    print(f"preparing {member} from source", flush=True)
    packages = _packages_as_read(
        stage,
        stage_sources(root, config, stage),
        {**_command_environment(config), **_surfaces_in(stage)},
    )
    _build_package(
        packages[member], _prepared_environment(root, config, packages, stage)
    )
    record = PreparedCheck(
        commit=commit,
        member=member,
        quivers=__version__,
        packages=tuple(
            StagedPackage(name=name, path=path.relative_to(stage).as_posix())
            for name, path in sorted(packages.items())
        ),
        parts=check_parts(packages[member]),
    )
    (stage / PREPARED_RECORD).write_text(record.model_dump_json(), encoding="utf-8")
    count = share_count(record.parts)
    return tuple(f"{number}/{count}" for number in range(1, count + 1))


def _prepared_environment(
    root: Path, config: CiConfig, packages: Mapping[str, Path], stage: Path
) -> dict[str, str]:
    """The environment of the commands that write or read a prepared directory.

    The migrated copies of the dependencies are kept in the directory. No
    package's directory has a name that starts with a period.
    """
    return {
        **_check_environment(config, packages, root),
        **_surfaces_in(stage),
    }


def _surfaces_in(stage: Path) -> dict[str, str]:
    """The variable that keeps the migrated copies in a prepared directory."""
    return {SURFACE_DIRECTORY_VARIABLE: str(stage / ".surfaces")}


def check_prepared(
    root: Path,
    config: CiConfig,
    member: str,
    directory: Path,
    share: Share | None = None,
) -> tuple[str, ...]:
    """Run ``qvr ci source --prepared``: the tests of a prepared source check.

    Nothing is staged, resolved, or fetched.

    Parameters
    ----------
    root : Path
        The repository root, at the commit the directory was prepared from.
    config : CiConfig
        Its configuration.
    member : str
        The source check.
    directory : Path
        What `prepare_source` wrote, wherever it is now.
    share : Share | None
        The share of the tests to run; all of them when ``None``.

    Returns
    -------
    tuple[str, ...]
        The parts of the tests that ran.

    Raises
    ------
    CiError
        If the directory was not prepared to its end, or was prepared for
        another commit, member, or Quivers version, tracked files have
        uncommitted changes, or a test fails.
    """
    _selected_checks(root, config, member)
    stage = directory.resolve()
    path = stage / PREPARED_RECORD
    if not path.is_file():
        raise CiError(
            f"{directory} has no {PREPARED_RECORD}: `qvr ci source --prepare` did "
            "not write it, or did not finish"
        )
    record = PreparedCheck.model_validate_json(path.read_text(encoding="utf-8"))
    for what, prepared, wanted in (
        ("commit", record.commit, _committed(root)),
        ("member", record.member, member),
        ("Quivers version", record.quivers, __version__),
    ):
        if prepared != wanted:
            raise CiError(
                f"{directory} was prepared for the {what} {prepared}, and this run "
                f"is of {wanted}; prepare it again"
            )
    packages = {item.name: stage / item.path for item in record.packages}
    parts = record.parts if share is None else parts_of_share(record.parts, share)
    paths = tuple(part.path for part in parts)
    named = "" if share is None else f"share {share.number}/{share.count} of "
    print(f"checking {named}{member}: {', '.join(paths) or 'no part'}", flush=True)
    _test_package(
        packages[member], _prepared_environment(root, config, packages, stage), paths
    )
    return paths


def _event_release(environ: Mapping[str, str]) -> JsonObject:
    path = environ.get("GITHUB_EVENT_PATH")
    if not path:
        raise CiError("publication requires a GitHub release event (GITHUB_EVENT_PATH)")
    event = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(event, dict):
        raise CiError(f"{path} is not a GitHub event")
    return event


def release_identity(
    root: Path, config: CiConfig, environ: Mapping[str, str]
) -> ReleaseIdentity:
    """The release a stable GitHub release event names, checked against the checkout.

    The release must come from the configured repository, be published,
    neither a draft nor a prerelease, and be tagged exactly ``v<version>``
    (the workspace's version, or the single package's). The checkout, the
    tag, and the event must name one commit, which must be on the release
    branch.

    Parameters
    ----------
    root : Path
        The checkout.
    config : CiConfig
        Its configuration.
    environ : Mapping[str, str]
        The GitHub Actions environment.

    Returns
    -------
    ReleaseIdentity
        The release.

    Raises
    ------
    CiError
        If any of those conditions fails; a member tag such as
        ``grammar/v0.3.1`` and a tag of another version are named.
    """
    settings = config.release
    if not _SLUG.fullmatch(settings.repository):
        raise CiError(
            "publication runs from GitHub release events; [release].repository "
            "must be a GitHub slug"
        )
    if not _DID.fullmatch(settings.publisher):
        raise CiError("[release].publisher must be the publisher's public DID")
    version = (
        settings.version
        if config.workspace
        else member_manifests(root, config)[0].version
    )
    tag = f"v{version}"
    if (
        environ.get("GITHUB_REPOSITORY") != settings.repository
        or environ.get("GITHUB_EVENT_NAME") != "release"
    ):
        raise CiError(
            f"publication requires a release event from {settings.repository}"
        )
    event = _event_release(environ)
    release = event.get("release")
    if not isinstance(release, dict):
        raise CiError("the GitHub event carries no release")
    named = release.get("tag_name")
    if isinstance(named, str) and "/" in named:
        raise CiError(
            f"the release tag {named} is a member tag; a release of this "
            f"repository is tagged {tag}"
        )
    if named != tag:
        raise CiError(
            f"the release tag {named} differs from the configured version: "
            f"this release must be tagged {tag}"
        )
    if (
        event.get("action") != "published"
        or release.get("draft") is not False
        or release.get("prerelease") is not False
        or environ.get("GITHUB_REF") != f"refs/tags/{tag}"
    ):
        raise CiError(f"publication requires the published stable release {tag}")
    event_sha = environ.get("GITHUB_SHA", "")
    if not _SHA.fullmatch(event_sha):
        raise CiError("the release event must name a full commit id (GITHUB_SHA)")
    commit = _git(root, "rev-parse", f"{event_sha}^{{commit}}")
    if (
        _git(root, "rev-parse", "HEAD") != commit
        or _git(root, "rev-parse", f"refs/tags/{tag}^{{commit}}") != commit
    ):
        raise CiError(
            "the checkout, the tag, and the release event must name one commit"
        )
    try:
        run_git(
            [
                "merge-base",
                "--is-ancestor",
                commit,
                f"refs/remotes/origin/{settings.branch}",
            ],
            cwd=root,
        )
    except GitError as error:
        raise CiError(
            f"{tag} at {commit[:12]} is not on {settings.branch}; release from a "
            "commit of the release branch"
        ) from error
    return ReleaseIdentity(
        tag=tag,
        git=_repository_url(settings.repository),
        commit=commit,
        version=version,
        settings=settings,
    )


def required_jobs(config: CiConfig, checks: Sequence[str]) -> dict[str, str]:
    """The jobs a release requires on its commit, each with the step that must pass.

    Parameters
    ----------
    config : CiConfig
        The configuration, whose ``[checks]`` names the jobs.
    checks : Sequence[str]
        The source checks, from the manifests at the release commit.

    Returns
    -------
    dict[str, str]
        Job name to required step name: the layout job of a workspace, and
        one source job per check and system.
    """
    settings = config.checks
    jobs = {
        settings.source_job.format(member=check, system=system): settings.source_step
        for check in checks
        for system in settings.systems
    }
    if settings.layout_job:
        jobs[settings.layout_job] = settings.layout_step
    return jobs


def github_api(path: str) -> JsonObject:
    """Read a GitHub REST path with the ``gh`` command and the job's token.

    Parameters
    ----------
    path : str
        The path, ``repos/<slug>/...``.

    Returns
    -------
    JsonObject
        The response.

    Raises
    ------
    CiError
        If ``gh`` fails or returns something other than an object.
    """
    try:
        output = subprocess.check_output(["gh", "api", path], text=True)
    except (OSError, subprocess.CalledProcessError) as error:
        raise CiError(f"gh api {path} failed: {error}") from error
    value = json.loads(output)
    if not isinstance(value, dict):
        raise CiError(f"gh api {path} returned no object")
    return value


def _list(value: JsonValue, key: str, where: str) -> list[JsonObject]:
    if not isinstance(value, dict) or not isinstance(value.get(key), (list, tuple)):
        raise CiError(f"{where} has no {key} list")
    items = value[key]
    assert isinstance(items, (list, tuple))
    return [item for item in items if isinstance(item, dict)]


def require_main_ci(
    identity: ReleaseIdentity,
    config: CiConfig,
    checks: Sequence[str],
    api: GitHubApi = github_api,
) -> None:
    """Require every source check to have passed on the release commit's push.

    The repository must be public, and one completed, successful push run of
    the configured workflow at the release commit on the release branch must
    contain every job of `required_jobs`, each successful with its required
    step successful.

    Parameters
    ----------
    identity : ReleaseIdentity
        The release.
    config : CiConfig
        The configuration.
    checks : Sequence[str]
        The source checks at the release commit.
    api : GitHubApi
        Reads GitHub; ``gh api`` by default.

    Raises
    ------
    CiError
        If the repository is private, or no run has every required job,
        naming the jobs missing from the closest run.
    """
    slug = identity.settings.repository
    if api(f"repos/{slug}").get("private") is not False:
        raise CiError("make the repository public before publishing atproto records")
    required = required_jobs(config, checks)
    branch, commit = identity.settings.branch, identity.commit
    query = f"head_sha={commit}&branch={branch}&event=push&status=success&per_page=100"
    actions = f"repos/{slug}/actions"
    runs = _list(
        api(f"{actions}/workflows/{config.checks.workflow}/runs?{query}"),
        "workflow_runs",
        f"{config.checks.workflow} runs",
    )
    closest: set[str] = set(required)
    for run in runs:
        if (
            run.get("head_sha") != commit
            or run.get("head_branch") != branch
            or run.get("event") != "push"
            or run.get("status") != "completed"
            or run.get("conclusion") != "success"
        ):
            continue
        passed: set[str] = set()
        page = 1
        while True:
            jobs = _list(
                api(f"{actions}/runs/{run.get('id')}/jobs?per_page=100&page={page}"),
                "jobs",
                f"run {run.get('id')}",
            )
            for job in jobs:
                name = job.get("name")
                if (
                    isinstance(name, str)
                    and name in required
                    and job.get("head_sha") == commit
                    and job.get("conclusion") == "success"
                    and any(
                        step.get("name") == required[name]
                        and step.get("conclusion") == "success"
                        for step in _list(job, "steps", name)
                    )
                ):
                    passed.add(name)
            if len(jobs) < 100:
                break
            page += 1
        missing = set(required) - passed
        if not missing:
            return
        if len(missing) < len(closest):
            closest = missing
    raise CiError(
        f"every source check must pass on {branch} at {commit[:12]} before a "
        f"release; missing: {', '.join(sorted(closest))}"
    )


def check_existing(
    root: Path,
    identity: ReleaseIdentity,
    member: Member,
    publisher: atindex.Publisher,
) -> atindex.PublishedVersion | None:
    """The member's version record, when the publisher already wrote it.

    A record is reused only when it is available and is the member's content.
    With ``exact_members`` it must come from the release's repository, the
    member's directory, and the release commit. Otherwise a record from the
    member's directory at a commit whose member tree equals the release
    commit's is reused when it pins the member's modules and dependencies,
    and a record from any other source is reused when its content equals
    what the member directory at the release commit would publish
    (`release_content_differences`, built from the checkout).

    Parameters
    ----------
    root : Path
        The checkout, holding both commits.
    identity : ReleaseIdentity
        The release.
    member : Member
        The member.
    publisher : atindex.Publisher
        The publisher's public records.

    Returns
    -------
    atindex.PublishedVersion | None
        The reusable record, or ``None`` when the version is unpublished.

    Raises
    ------
    CiError
        If the version exists but is yanked or pins other content, naming
        each difference.
    """
    version = Version.parse(member.version)
    name = member.identity()
    if version not in publisher.versions(name):
        return None
    record = publisher.version(name, version)
    entry = record.entry
    if version not in publisher.available(name):
        raise CiError(
            f"{record.uri} is yanked; release a new version of {name.render()}"
        )
    same_source = (
        entry.url.removesuffix(".git") == identity.git.removesuffix(".git")
        and entry.subdir == member.subdir()
    )
    if identity.settings.exact_members and (
        not same_source or entry.commit != identity.commit
    ):
        raise CiError(
            f"{record.uri} must be at the release commit {identity.commit} of "
            f"{identity.git}"
        )
    if same_source and (
        entry.commit == identity.commit
        or _tree(root, entry.commit, member) == _tree(root, identity.commit, member)
    ):
        _check_pins(record, member)
        return record
    try:
        differences = release_content_differences(
            entry,
            str(root),
            identity.commit,
            member.subdir(),
            GitCache(root / ".qvr" / "publish"),
        )
    except ReleaseError as error:
        raise CiError(f"{member.path} at {identity.commit[:12]}: {error}") from error
    if differences:
        raise CiError(
            f"{record.uri} differs from {member.path} at {identity.commit[:12]}: "
            + "; ".join(differences)
            + f"; release a new version of {name.render()}"
        )
    return record


def _check_pins(record: atindex.PublishedVersion, member: Member) -> None:
    """Refuse a same-source record whose modules or dependencies differ.

    Parameters
    ----------
    record : atindex.PublishedVersion
        The record, from the member's directory at a commit whose member
        tree equals the release commit's.
    member : Member
        The member.

    Raises
    ------
    CiError
        If the record pins other modules or dependencies than the member's
        manifest.
    """
    entry = record.entry
    if tuple(sorted(module.path for module in entry.modules)) != member.modules:
        raise CiError(
            f"{record.uri} pins other modules; release a new version of "
            f"{member.identity().render()}"
        )
    expected = {
        dependency.name: (
            Version.parse(dependency.version).render(),
            _uri_of(dependency),
        )
        for dependency in member.dependencies
    }
    actual = {
        item.name: (
            item.minimum.render(),
            item.package if expected.get(item.name, ("", ""))[1] else "",
        )
        for item in entry.dependencies
    }
    if expected != actual:
        raise CiError(
            f"{record.uri} pins other dependencies than the manifest of "
            f"{member.identity().render()}"
        )


def _uri_of(dependency: MemberDependency) -> str:
    """The AT-URI a dependency names its package by, when it names a DID.

    Parameters
    ----------
    dependency : MemberDependency
        The dependency.

    Returns
    -------
    str
        The package's AT-URI; empty for a publisher given by handle or by an
        index, which only the network resolves.
    """
    publisher, name = dependency.reference()
    return package_uri(publisher, name) if is_did(publisher) else ""


def _tree(root: Path, commit: str, member: Member) -> str:
    spelled = f"{commit}:{member.subdir()}" if member.subdir() else f"{commit}^{{tree}}"
    return _git(root, "rev-parse", "--verify", "--end-of-options", spelled)


def _plan_bytes(plan: Plan) -> bytes:
    value = json.loads(plan.model_dump_json())
    if not plan.provenance:
        del value["provenance"]
    return json.dumps(value, sort_keys=True).encode()


def _release_declarations(
    root: Path,
    config: CiConfig,
    identity: ReleaseIdentity,
    members: Sequence[Member],
    cache: GitCache,
) -> tuple[Path, tuple[Declaration, ...]]:
    if not config.provenance:
        committed = tomllib.loads(
            _git(root, "show", f"{identity.commit}:{CONFIG_PATH}")
        )
        if not _table(committed.get("provenance"), "[provenance]").get("claims"):
            return root, ()
        raise CiError(
            f"{CONFIG_PATH} removes the tagged release's provenance declarations"
        )
    snapshot = cache.checkout(str(root), identity.commit)
    committed = read_config(snapshot)
    if committed != config:
        raise CiError(f"{CONFIG_PATH} differs from the tagged release")
    declared = read_declarations(
        snapshot, committed.provenance, committed.release, members
    )
    if declared != read_declarations(root, config.provenance, config.release, members):
        raise CiError(
            "the checkout's provenance declarations differ from the tagged release"
        )
    return snapshot, declared


def _plan_claims(
    snapshot: Path,
    config: CiConfig,
    identity: ReleaseIdentity,
    members: Sequence[Member],
    declarations: Sequence[Declaration],
    cache: GitCache,
    records: Mapping[str, str],
) -> tuple[ResolvedClaim, ...]:
    if not declarations:
        return ()
    identities = {member.name: member.identity() for member in members}
    republications = {
        item.targets[0].name.member for item in declarations if item.republish
    }
    planned_entries = {
        name: atindex.parse_record(
            json.loads(records[name]),
            where="publication plan",
            package=package_uri(identity.settings.publisher, identities[name]),
        )
        for name in sorted(republications & records.keys())
    }
    with tempfile.TemporaryDirectory(prefix="qvr-ci-provenance-") as staging:
        directories = stage_sources(snapshot, config, Path(staging))
        return ClaimResolution(config.release, cache).prepare(
            declarations,
            members,
            identity.git,
            identity.commit,
            directories,
            planned_entries,
        )


def draft_provenance(
    root: Path,
    config: CiConfig,
    name: str,
    sources: Sequence[str],
    targets: Sequence[str],
) -> JsonObject:
    """Draft a declaration using published sources and local working-tree targets.

    Parameters
    ----------
    root : Path
        The repository root.
    config : CiConfig
        The repository configuration.
    name : str
        The local claim name.
    sources : Sequence[str]
        Published releases written as ``@DID/[workspace/]name@version``.
    targets : Sequence[str]
        Local member names.

    Returns
    -------
    JsonObject
        A declaration draft with required pairs and unaccounted symbols.

    Raises
    ------
    CiError
        If a target is not local or the source or target cannot be built.
    """
    members = member_manifests(root, config)
    local = {member.name: member for member in members}
    for target in targets:
        if target not in local:
            raise CiError(f"{name}: {target} is not a local member")
    with tempfile.TemporaryDirectory(prefix="qvr-ci-provenance-") as staging:
        directory = Path(staging)
        packages = stage_sources(root, config, directory)
        return ClaimResolution(config.release, GitCache(directory / "git")).draft(
            name,
            config.release.version or members[0].version,
            sources,
            [
                f"{local[target].identity().render()}@{local[target].version}"
                for target in targets
            ],
            packages,
        )


def check_provenance(
    root: Path, config: CiConfig, files: Sequence[Path]
) -> tuple[JsonObject, ...]:
    """Check declarations against published sources and working-tree targets.

    The declarations are resolved as `plan` resolves those of
    ``[provenance].claims``, before the release exists: no tag, credential, or
    published target is needed, and no record is written.

    Parameters
    ----------
    root : Path
        The repository root.
    config : CiConfig
        The repository configuration.
    files : Sequence[Path]
        Declaration files, listed in ``[provenance].claims`` or not.

    Returns
    -------
    tuple[JsonObject, ...]
        Each declaration in the order given, with the relation and the change
        of every pair.

    Raises
    ------
    CiError
        If a declaration is malformed, is of another release, or fails a
        check, or a source or target cannot be built.
    """
    release = config.release
    members = _ordered(root, config)
    values = [(path, read_declaration_file(path)) for path in files]
    declarations = active_declarations(values, release, members, labeled=False)
    version = release.version or members[0].version
    written: list[JsonObject] = []
    for path, value in values:
        assert isinstance(value, dict)
        if value["release"] != version:
            raise CiError(
                f"{path}: declares release {value['release']}, and the "
                f"repository's release is {version}"
            )
        written.append(value)
    with tempfile.TemporaryDirectory(prefix="qvr-ci-provenance-") as staging:
        directory = Path(staging)
        packages = stage_sources(root, config, directory)
        claims = ClaimResolution(release, GitCache(directory / "git")).prepare(
            declarations,
            members,
            _repository_url(release.repository),
            _git(root, "rev-parse", "HEAD"),
            packages,
        )
    resolved = {claim.name: claim for claim in claims}
    return tuple(
        completed_declaration(value, resolved[str(value["name"])]) for value in written
    )


def _published_versions(
    publisher: atindex.Publisher, members: Sequence[Member]
) -> dict[str, dict[str, str]]:
    return {
        member.name: {
            version.render(): publisher.version(name, version).cid
            for version in publisher.versions(name)
            if version != Version.parse(member.version)
        }
        for member in members
        for name in (member.identity(),)
    }


def _check_external(member: Member, siblings: set[str]) -> None:
    for dependency in member.dependencies:
        publisher, name = dependency.reference()
        if dependency.name in siblings or not publisher:
            continue
        minimum = Version.parse(dependency.version)
        if not any(
            minimum.compatible(version) and version.key() >= minimum.key()
            for version in atindex.Publisher.open(publisher).available(name)
        ):
            raise CiError(
                "no available release satisfies the dependency of "
                f"{member.identity().render()} on "
                f"{dependency.package}@{dependency.version}"
            )


def _package_reference(
    identity: ReleaseIdentity, member: Member
) -> atindex.PublishedPackage:
    name = member.identity()
    return atindex.PublishedPackage(
        name=name,
        uri=package_uri(identity.settings.publisher, name),
        cid="",
        source=identity.git,
    )


def plan(
    root: Path,
    config: CiConfig,
    output: Path,
    *,
    environ: Mapping[str, str] | None = None,
    api: GitHubApi = github_api,
) -> Plan:
    """Run ``qvr ci plan``: check the release and write what it will publish.

    Each member already published at this source is reused. A member whose
    siblings are all published has its version record computed now (a dry
    run of ``qvr publish`` against the public records); the others are
    computed by `publish` immediately before they are written, once their
    siblings exist. The plan's SHA-256 is written as the ``sha256`` output
    for the approval step.

    Parameters
    ----------
    root : Path
        The checkout of the release commit.
    config : CiConfig
        Its configuration.
    output : Path
        Where to write the plan.
    environ : Mapping[str, str] | None
        The GitHub Actions environment; ``os.environ`` when ``None``.
    api : GitHubApi
        Reads GitHub.

    Returns
    -------
    Plan
        The plan written.

    Raises
    ------
    CiError
        If the release event, the CI runs, a reused record, or an external
        dependency is refused.
    """
    environ = os.environ if environ is None else environ
    identity = release_identity(root, config, environ)
    require_main_ci(identity, config, source_checks(root, config), api)
    members = _ordered(root, config)
    actor = f"{SCHEME}{identity.settings.publisher}"
    repository = atindex.connect_repository(actor)
    publisher = atindex.Publisher(repository)
    names = {member.name for member in members}
    published: set[str] = set()
    records: dict[str, str] = {}
    cache = GitCache(root / ".qvr" / "publish")
    for member in members:
        if check_existing(root, identity, member, publisher) is not None:
            published.add(member.name)
            continue
        _check_external(member, names)
        if {d.name for d in member.dependencies} & names <= published:
            entry, _ = publish_record(
                actor,
                identity.git,
                identity.commit,
                cache,
                repository=repository,
                subdir=member.subdir(),
                dry_run=True,
            )
            records[member.name] = json.dumps(
                atindex.entry_record(
                    entry, package=_package_reference(identity, member)
                ),
                sort_keys=True,
            )
    snapshot, declarations = _release_declarations(
        root, config, identity, members, cache
    )
    claims = _plan_claims(
        snapshot, config, identity, members, declarations, cache, records
    )
    planned = Plan(
        identity=identity,
        members=members,
        records=records,
        versions=_published_versions(publisher, members),
        provenance=claims,
    )
    data = _plan_bytes(planned)
    output.write_bytes(data)
    github_output = environ.get("GITHUB_OUTPUT")
    if github_output:
        with Path(github_output).open("a", encoding="utf-8") as stream:
            stream.write(f"sha256={hashlib.sha256(data).hexdigest()}\n")
    return planned


def read_plan(
    path: Path, digest: str, identity: ReleaseIdentity, members: Sequence[Member]
) -> Plan:
    """Read an approved plan, refusing one that drifted from the checkout.

    Parameters
    ----------
    path : Path
        The plan file.
    digest : str
        The SHA-256 the planning job reported.
    identity : ReleaseIdentity
        The release, as this job computes it.
    members : Sequence[Member]
        The members, as this job computes them.

    Returns
    -------
    Plan
        The plan.

    Raises
    ------
    CiError
        If its digest differs, or it names another release or other members.
    """
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise CiError("the approved plan does not match the planning job's digest")
    approved = Plan.model_validate(json.loads(data))
    if approved.identity != identity:
        raise CiError("the approved plan belongs to another release")
    if approved.members != tuple(members):
        raise CiError("the approved plan lists other members than this checkout")
    return approved


def _planned_entry(
    approved: Plan, identity: ReleaseIdentity, member: Member, where: Path
) -> IndexEntry:
    entry = atindex.parse_record(
        json.loads(approved.records[member.name]),
        where=str(where),
        package=package_uri(identity.settings.publisher, member.identity()),
    )
    if (
        entry.name != member.name
        or entry.version != Version.parse(member.version)
        or entry.url.removesuffix(".git") != identity.git.removesuffix(".git")
        or entry.commit != identity.commit
        or entry.subdir != member.subdir()
        or tuple(sorted(module.path for module in entry.modules)) != member.modules
    ):
        raise CiError(
            f"the approved record of {member.identity().render()} disagrees with "
            "the checkout"
        )
    return entry


def request_release_grant(config: CiConfig, members: Sequence[Member]) -> str:
    """Ask the configured index to grant the released name, unless it has.

    A workspace asks for its own name, which makes every member its releases
    list official; a single package asks for its name. An account that is its
    own index grants names itself and asks for none.

    Parameters
    ----------
    config : CiConfig
        The configuration; ``[release].index`` names the index, empty to ask
        none, and ``[release].publisher`` the publisher.
    members : Sequence[Member]
        The released members.

    Returns
    -------
    str
        The name requested; empty when none was, since the index grants it
        already, no index is configured, or the publisher is the index.

    Raises
    ------
    CiError
        If the index grants the name to another package or workspace.
    PackageIndexError
        If a record cannot be read or written.
    """
    release = config.release
    if release.index in ("", release.publisher):
        return ""
    url = f"{SCHEME}{release.index}"
    name = config.workspace or members[0].name
    subject = (
        workspace_uri(release.publisher, name)
        if config.workspace
        else package_uri(release.publisher, members[0].identity())
    )
    held = atindex.AtprotoIndex("release", url, atindex.connect_repository(url)).held(
        name
    )
    if held is None:
        request_grant(url, name, workspace=bool(config.workspace))
        return name
    if held.subject != subject:
        raise CiError(f"{url} already grants {name} to {held.subject}")
    return ""


def withdraw_requests(config: CiConfig) -> tuple[str, ...]:
    """Delete the publisher's requests for names the configured index grants.

    Parameters
    ----------
    config : CiConfig
        The configuration, whose publisher must be signed in.

    Returns
    -------
    tuple[str, ...]
        The deleted requests' AT-URIs.

    Raises
    ------
    PackageIndexError
        If the publisher is not signed in or a deletion is refused.
    """
    release = config.release
    if not release.index:
        return ()
    withdrawn = withdraw_granted(
        atindex.connect_repository(f"{SCHEME}{release.index}"),
        atindex.connect_owned_repository(f"{SCHEME}{release.publisher}"),
    )
    for uri in withdrawn:
        print(f"withdrew the granted request {uri}", flush=True)
    return withdrawn


def _workspace_release(
    identity: ReleaseIdentity,
    repository: RecordRepository,
    cache: GitCache,
    *,
    dry_run: bool = False,
    check: bool = False,
) -> JsonObject:
    settings = identity.settings
    return publish_workspace(
        repository,
        Version.parse(settings.version),
        identity.git,
        identity.commit,
        cache,
        documentation=(
            f"{identity.git.removesuffix('.git')}/blob/{identity.commit}/README.md"
        ),
        display_name=settings.display_name or None,
        description=settings.description or None,
        dry_run=dry_run,
        check=check,
        exact_members=settings.exact_members,
    )


def publish(
    root: Path,
    config: CiConfig,
    plan_path: Path,
    *,
    environ: Mapping[str, str] | None = None,
    api: GitHubApi = github_api,
) -> tuple[str, ...]:
    """Run ``qvr ci publish``: write the approved release.

    Members are written in dependency order. A member already written at
    this source (by an interrupted run) is reused; a planned member is
    written from its approved record; any other is computed by a dry run of
    ``qvr publish`` against the public records immediately before it is
    written, so its siblings exist. Each written record is read back. Then
    a fresh consumer installs every member, the workspace release is checked
    and published, and its name (or the single package's) is requested from
    the configured index unless it is granted (`request_release_grant`).
    Requests the index has granted are withdrawn.

    Parameters
    ----------
    root : Path
        The checkout of the release commit.
    config : CiConfig
        Its configuration.
    plan_path : Path
        The approved plan.
    environ : Mapping[str, str] | None
        The GitHub Actions environment, holding the credentials and
        ``QVR_PUBLICATION_PLAN_SHA256``; ``os.environ`` when ``None``.
    api : GitHubApi
        Reads GitHub.

    Returns
    -------
    tuple[str, ...]
        The qualified names of the members whose records this run wrote.

    Raises
    ------
    CiError
        If the release, the plan, a credential, a record, the consumer, or
        the workspace release is refused.
    """
    environ = os.environ if environ is None else environ
    identity = release_identity(root, config, environ)
    require_main_ci(identity, config, source_checks(root, config), api)
    if not all(environ.get(key) for key in _CREDENTIALS[:2]):
        raise CiError(
            "configure the publisher's credentials (QVR_ATPROTO_IDENTIFIER, "
            "QVR_ATPROTO_APP_PASSWORD) in the publishing environment"
        )
    members = _ordered(root, config)
    approved = read_plan(
        plan_path, environ.get("QVR_PUBLICATION_PLAN_SHA256", ""), identity, members
    )
    actor = f"{SCHEME}{identity.settings.publisher}"
    public = atindex.connect_repository(actor)
    if _published_versions(atindex.Publisher(public), members) != approved.versions:
        raise CiError("the members' published versions changed since planning")
    cache = GitCache(root / ".qvr" / "publish")
    snapshot, declarations = _release_declarations(
        root, config, identity, members, cache
    )
    claims = _plan_claims(
        snapshot, config, identity, members, declarations, cache, approved.records
    )
    by_name = {claim.name: claim for claim in claims}
    approved_by_name = {claim.name: claim for claim in approved.provenance}
    drift = set(by_name) ^ set(approved_by_name)
    drift.update(
        name
        for name in set(by_name) & set(approved_by_name)
        if not matches_approval(approved_by_name[name], by_name[name])
    )
    if drift:
        raise CiError(
            "the resolved provenance differs from the approved plan for "
            + ", ".join(sorted(drift))
        )
    owned = atindex.connect_owned_repository(actor)
    if declarations and owned.did != identity.settings.publisher:
        raise CiError(
            f"sign in as {identity.settings.publisher} to publish the declared claims"
        )
    written: list[str] = []
    records: dict[str, atindex.PublishedVersion] = {}
    for member in members:
        existing = check_existing(root, identity, member, atindex.Publisher(public))
        if existing is not None:
            print(f"reusing {existing.uri}", flush=True)
            records[member.name] = existing
            continue
        if member.name in approved.records:
            entry = _planned_entry(approved, identity, member, plan_path)
        else:
            entry, _ = publish_record(
                actor,
                identity.git,
                identity.commit,
                cache,
                repository=public,
                subdir=member.subdir(),
                dry_run=True,
            )
        atindex.Publisher(owned).publish(entry)
        readable = check_existing(root, identity, member, atindex.Publisher(public))
        if readable is None:
            raise CiError(
                f"the published record of {member.identity().render()} is not readable"
            )
        print(f"published {readable.uri}", flush=True)
        records[member.name] = readable
        written.append(member.identity().render())
    install_as_consumer(identity, members, records, environ)
    if config.workspace:
        _workspace_release(identity, public, cache, dry_run=True)
        result = _workspace_release(identity, owned, cache)
        print(f"{result['status']} {result['uri']}", flush=True)
    if declarations:
        ClaimResolution(config.release, cache).finish(
            declarations, approved.provenance, owned
        )
    requested = request_release_grant(config, members)
    if requested:
        print(f"requested a grant of {requested}", flush=True)
    withdraw_requests(config)
    return tuple(written)


def install_as_consumer(
    identity: ReleaseIdentity,
    members: Sequence[Member],
    records: Mapping[str, atindex.PublishedVersion],
    environ: Mapping[str, str],
) -> None:
    """Install every member from the public records into a fresh project.

    The project depends on each member by publisher and version and
    imports one public module of each. It is locked, fetched, and built
    offline without credentials; the lock must select exactly the given
    records.

    Parameters
    ----------
    identity : ReleaseIdentity
        The release.
    members : Sequence[Member]
        The members.
    records : Mapping[str, atindex.PublishedVersion]
        Each member's published record.
    environ : Mapping[str, str]
        The environment, from which the credentials are removed.

    Raises
    ------
    CiError
        If a command fails or the lock selects another release.
    """
    read_only = {
        key: value for key, value in environ.items() if key not in _CREDENTIALS
    }
    with tempfile.TemporaryDirectory(prefix="qvr-ci-consumer-") as directory:
        consumer = Path(directory)
        manifest = tomlkit.document()
        manifest["package"] = {
            "name": "release_check",
            "version": "0.1.0",
            "modules": ["release_check"],
        }
        manifest["dependencies"] = {
            member.name: {
                "version": member.version,
                "package": (
                    f"@{identity.settings.publisher}/{member.identity().render()}"
                ),
            }
            for member in members
        }
        (consumer / "qvr.toml").write_text(tomlkit.dumps(manifest), encoding="utf-8")
        (consumer / "release_check.qvr").write_text(
            "".join(f"import {member.modules[0]}\n" for member in members),
            encoding="utf-8",
        )
        run_command(_qvr("lock"), consumer, read_only)
        expected = dict(records)
        packages = _read_toml(consumer / "qvr.lock").get("package")
        if not isinstance(packages, list):
            raise CiError("the fresh consumer's qvr.lock pins no packages")
        for package in packages:
            if not isinstance(package, dict):
                raise CiError("the fresh consumer's qvr.lock has a malformed package")
            record = expected.pop(str(package.get("name")), None)
            if record is not None and (
                package.get("commit"),
                package.get("record"),
                package.get("version"),
            ) != (record.entry.commit, record.cid, record.entry.version.render()):
                raise CiError(
                    "the fresh consumer locked another release of "
                    f"{record.entry.identity().render()}"
                )
        if expected:
            raise CiError(
                "the fresh consumer did not lock " + ", ".join(sorted(expected))
            )
        run_command(_qvr("fetch"), consumer, read_only)
        run_command(
            _qvr("build", "--offline"),
            consumer,
            {**read_only, "GIT_ALLOW_PROTOCOL": ""},
        )


def verify(
    root: Path, config: CiConfig, *, environ: Mapping[str, str] | None = None
) -> None:
    """Run ``qvr ci verify``: replay the published release from the public records.

    With the publisher's credentials in the environment, requests the
    configured index has granted are withdrawn as well; the checks themselves
    read public records only.

    Parameters
    ----------
    root : Path
        The checkout of the release commit.
    config : CiConfig
        Its configuration.
    environ : Mapping[str, str] | None
        The GitHub Actions environment; ``os.environ`` when ``None``.

    Raises
    ------
    CiError
        If a member record is missing or refused, the consumer fails, or the
        workspace release is not public.
    """
    environ = os.environ if environ is None else environ
    identity = release_identity(root, config, environ)
    members = _ordered(root, config)
    cache = GitCache(root / ".qvr" / "publish")
    _, declarations = _release_declarations(root, config, identity, members, cache)
    public = atindex.connect_repository(f"{SCHEME}{identity.settings.publisher}")
    records: dict[str, atindex.PublishedVersion] = {}
    for member in members:
        record = check_existing(root, identity, member, atindex.Publisher(public))
        if record is None:
            raise CiError(
                f"{member.identity().render()} {member.version} is not published"
            )
        records[member.name] = record
    install_as_consumer(identity, members, records, environ)
    if config.workspace:
        _workspace_release(identity, public, cache, check=True)
    if declarations:
        ClaimResolution(config.release, cache).finish(declarations)
    if all(environ.get(key) for key in _CREDENTIALS[:2]):
        withdraw_requests(config)


__all__ = ["CiError"]
