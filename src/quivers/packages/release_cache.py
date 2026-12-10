"""Cache the atproto release records used when replaying a lockfile."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path

from quivers._atomic import atomic_output
from quivers.packages.atindex import PublishedVersion, record_key
from quivers.packages.atnames import COLLECTION
from quivers.packages.index import PackageIndexError
from quivers.packages.lockfile import Lockfile, render_lockfile


def _cache_file(directory: Path, locked: Lockfile) -> Path:
    digest = hashlib.sha256(render_lockfile(locked).encode("utf-8")).hexdigest()
    return directory / "releases" / f"{digest}.json"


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
                f"/{COLLECTION}/{record_key(entry.name, entry.version)}"
            ):
                raise ValueError("a cached release does not match its AT-URI")
            versions[uri] = version
        return versions
    except (ValueError, TypeError) as error:
        raise PackageIndexError(
            f"invalid cached releases at {path}. Run qvr fetch online."
        ) from error


__all__: list[str] = []
