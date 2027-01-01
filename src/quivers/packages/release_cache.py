"""Cache the atproto release records used when replaying a lockfile."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path

from quivers._atomic import atomic_output
from quivers.packages.atindex import PublishedVersion, record_key
from quivers.packages.atnames import COLLECTION
from quivers.packages.atworkspace import PublishedWorkspaceRelease
from quivers.packages.index import PackageIndexError
from quivers.packages.lineage import Succession
from quivers.packages.lockfile import Lockfile, render_lockfile


def _cache_file(directory: Path, locked: Lockfile, suffix: str = "") -> Path:
    digest = hashlib.sha256(render_lockfile(locked).encode("utf-8")).hexdigest()
    return directory / "releases" / f"{digest}{suffix}.json"


def store_cached_versions(
    directory: Path, locked: Lockfile, versions: Mapping[str, PublishedVersion]
) -> None:
    """Save the release records needed to reproduce a checked dependency graph."""
    if not versions:
        return
    text = json.dumps(
        {
            uri: json.loads(version.model_dump_json())
            for uri, version in versions.items()
        },
        sort_keys=True,
    )
    with atomic_output(_cache_file(directory, locked)) as output:
        output.write_text(text, encoding="utf-8")


def load_cached_versions(
    directory: Path, locked: Lockfile
) -> dict[str, PublishedVersion]:
    """Read the exact release snapshot for a lockfile, if it has been fetched."""
    path = _cache_file(directory, locked)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    try:
        values = json.loads(text)
        if not isinstance(values, dict):
            raise ValueError("expected a map of release records")
        versions: dict[str, PublishedVersion] = {}
        for uri, value in values.items():
            version = PublishedVersion.model_validate_json(json.dumps(value))
            entry = version.entry
            if version.uri != uri or not uri.endswith(
                f"/{COLLECTION}/{record_key(entry.identity(), entry.version)}"
            ):
                raise ValueError("a cached release does not match its AT-URI")
            versions[uri] = version
        return versions
    except (ValueError, TypeError) as error:
        raise PackageIndexError(
            f"invalid cached releases at {path}. Run qvr fetch online."
        ) from error


def store_cached_workspaces(
    directory: Path,
    locked: Lockfile,
    releases: Mapping[str, PublishedWorkspaceRelease],
) -> None:
    """Save the workspace release records needed to replay a lockfile offline.

    Parameters
    ----------
    directory : Path
        The project's cache directory.
    locked : Lockfile
        The lockfile the releases reproduce.
    releases : Mapping[str, PublishedWorkspaceRelease]
        The releases resolution read, keyed ``<workspace URI>@<version>``.
    """
    if not releases:
        return
    text = json.dumps(
        {
            key: json.loads(release.model_dump_json())
            for key, release in releases.items()
        },
        sort_keys=True,
    )
    with atomic_output(_cache_file(directory, locked, ".workspaces")) as output:
        output.write_text(text, encoding="utf-8")


def load_cached_workspaces(
    directory: Path, locked: Lockfile
) -> dict[str, PublishedWorkspaceRelease]:
    """Read the workspace release snapshot for a lockfile, if it has been fetched.

    Parameters
    ----------
    directory : Path
        The project's cache directory.
    locked : Lockfile
        The lockfile.

    Returns
    -------
    dict[str, PublishedWorkspaceRelease]
        The releases, keyed ``<workspace URI>@<version>``; empty when none
        were fetched.

    Raises
    ------
    PackageIndexError
        If the cached snapshot is malformed or a release disagrees with its
        key.
    """
    path = _cache_file(directory, locked, ".workspaces")
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    try:
        values = json.loads(text)
        if not isinstance(values, dict):
            raise ValueError("expected a map of workspace release records")
        releases: dict[str, PublishedWorkspaceRelease] = {}
        for key, value in values.items():
            release = PublishedWorkspaceRelease.model_validate_json(json.dumps(value))
            if key != f"{release.workspace}@{release.version.render()}":
                raise ValueError("a cached workspace release does not match its key")
            releases[key] = release
        return releases
    except (ValueError, TypeError) as error:
        raise PackageIndexError(
            f"invalid cached workspace releases at {path}. Run qvr fetch online."
        ) from error


def store_cached_successions(
    directory: Path, locked: Lockfile, successions: Mapping[str, Succession]
) -> None:
    """Save the succession claims a lockfile pins, for an offline replay.

    Parameters
    ----------
    directory : Path
        The project's cache directory.
    locked : Lockfile
        The lockfile the claims reproduce.
    successions : Mapping[str, Succession]
        The successions resolution read, by claim URI; only those the
        lockfile's ``[[succession]]`` entries name are stored.
    """
    pinned = {entry.claim for entry in locked.successions}
    kept = {uri: item for uri, item in successions.items() if uri in pinned}
    if not kept:
        return
    text = json.dumps(
        {uri: json.loads(item.model_dump_json()) for uri, item in kept.items()},
        sort_keys=True,
    )
    with atomic_output(_cache_file(directory, locked, ".successions")) as output:
        output.write_text(text, encoding="utf-8")


def load_cached_successions(directory: Path, locked: Lockfile) -> dict[str, Succession]:
    """Read the succession claims fetched for a lockfile.

    Parameters
    ----------
    directory : Path
        The project's cache directory.
    locked : Lockfile
        The lockfile.

    Returns
    -------
    dict[str, Succession]
        The claims by URI; empty when none were fetched.

    Raises
    ------
    PackageIndexError
        If the cached snapshot is malformed or a claim disagrees with its
        key.
    """
    path = _cache_file(directory, locked, ".successions")
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    try:
        values = json.loads(text)
        if not isinstance(values, dict):
            raise ValueError("expected a map of succession claims")
        found: dict[str, Succession] = {}
        for uri, value in values.items():
            item = Succession.model_validate_json(json.dumps(value))
            if item.claim.uri != uri:
                raise ValueError("a cached succession does not match its key")
            found[uri] = item
        return found
    except (ValueError, TypeError) as error:
        raise PackageIndexError(
            f"invalid cached successions at {path}. Run qvr fetch online."
        ) from error


__all__: list[str] = []
