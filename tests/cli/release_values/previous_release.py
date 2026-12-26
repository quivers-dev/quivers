"""Name the release that this checkout's programs are compared with.

    python -m tests.cli.release_values.previous_release

prints it. It is the newest release of the migration chain that the
repository's remote has a tag for, on another commit than the one checked out:
the chain names a release before it is tagged, and a commit that is a release
is compared with the release before it.
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path

from quivers.cli.migrations import CHAIN

REPOSITORY = Path(__file__).parents[3]
"""The repository this package is in."""


def release_number(name: str) -> tuple[int, ...]:
    """The numbers of a release's name, which order releases.

    Parameters
    ----------
    name : str
        The name, such as ``v0.10.0``.

    Returns
    -------
    tuple[int, ...]
        Its numbers, or none where the name is no release's.
    """
    parts = name.removeprefix("v").split(".")
    if not name.startswith("v") or not all(part.isdecimal() for part in parts):
        return ()
    return tuple(int(part) for part in parts)


def release_tags(repository: Path) -> dict[str, str]:
    """The releases that a repository's remote has tags for.

    Parameters
    ----------
    repository : Path
        The root of the repository's working tree.

    Returns
    -------
    dict[str, str]
        The commit of each release, by name.

    Raises
    ------
    subprocess.CalledProcessError
        If the remote does not answer.
    """
    if sys.platform == "emscripten":
        from tests.packages._support import git

        listed = git(repository, "ls-remote", "--tags", "origin")
    else:
        listed = subprocess.run(
            ["git", "-C", str(repository), "ls-remote", "--tags", "origin"],
            stdout=subprocess.PIPE,
            text=True,
            check=True,
        ).stdout
    tags: dict[str, str] = {}
    # An annotated tag is listed twice, its commit second and marked ``^{}``.
    for line in listed.splitlines():
        commit, _, reference = line.partition("\t")
        name = reference.removeprefix("refs/tags/").removesuffix("^{}")
        if release_number(name):
            tags[name] = commit
    return tags


def latest_release(names: Iterable[str], tags: Mapping[str, str], commit: str) -> str:
    """The newest of some releases that is tagged on another commit.

    Parameters
    ----------
    names : Iterable[str]
        The releases.
    tags : Mapping[str, str]
        The commit of each release that has a tag.
    commit : str
        The commit that is checked out.

    Returns
    -------
    str
        The release.

    Raises
    ------
    ValueError
        If there is none.
    """
    tagged = [name for name in names if tags.get(name, commit) != commit]
    if not tagged:
        raise ValueError("no release is tagged on another commit than this one")
    return max(tagged, key=release_number)


def checked_out(repository: Path) -> str:
    """The commit that a repository has checked out.

    Parameters
    ----------
    repository : Path
        The root of the repository's working tree.

    Returns
    -------
    str
        The commit.
    """
    return subprocess.run(
        ["git", "-C", str(repository), "rev-parse", "HEAD"],
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    ).stdout.strip()


if __name__ == "__main__":
    print(latest_release(CHAIN, release_tags(REPOSITORY), checked_out(REPOSITORY)))
