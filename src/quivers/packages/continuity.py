"""Evidence that a package's history continues across repositories.

A package may change repository under one account: later version records
name the new repository and commit, earlier ones keep naming the old. When
the new repository was formed by importing the old history without rewriting
it, the earlier record's commit is an ancestor of the later record's commit
in the new repository. That ancestry is *continuity evidence*: it shows that
the history continues, not only the name.

Continuity is evidence only. It never establishes identity (a lineage rests on
its publications and successions) and no check requires it. Source-level
provenance verification reports it on a ``lineage`` member edge of a
workspace claim, and between consecutive releases of one publication, when
the two releases name different repositories.

Three outcomes:

- ``continues``: the earlier commit is in the later repository and is an
  ancestor of the later commit.
- ``unrelated``: the later repository holds the later commit, and either
  lacks the earlier commit (a history imported by rewriting commits has the
  same trees under other commit ids) or holds it off the later commit's
  ancestry.
- ``unverifiable``: the later repository cannot be fetched or lacks the
  later commit, so nothing about its history can be said.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Literal

import didactic.api as dx

from quivers.packages.git import GitCache, GitError, is_commit

type ContinuityStatus = Literal["continues", "unrelated", "unverifiable"]
"""What the ancestry check found: the history continues, it does not, or the
later repository could not be read."""


class Continuity(dx.Model):
    """The ancestry of one release's commit in a later release's repository.

    Attributes
    ----------
    source_git : str
        The earlier release's repository.
    source_commit : str
        The earlier release's commit.
    target_git : str
        The later release's repository, where ancestry is checked.
    target_commit : str
        The later release's commit.
    status : ContinuityStatus
        ``continues``, ``unrelated``, or ``unverifiable``.
    detail : str
        Why the status holds, for display.
    """

    source_git: str
    source_commit: str
    target_git: str
    target_commit: str
    status: ContinuityStatus
    detail: str

    def render(self) -> str:
        """The finding as one line.

        Returns
        -------
        str
            ``history continues``, ``history does not continue``, or
            ``continuity unverifiable``, with the detail.
        """
        label = {
            "continues": "history continues",
            "unrelated": "history does not continue",
            "unverifiable": "continuity unverifiable",
        }[self.status]
        return f"{label}: {self.detail}"


def history_continues(
    source_git: str,
    source_commit: str,
    target_git: str,
    target_commit: str,
    cache: GitCache,
) -> Continuity:
    """Check whether an earlier release's commit is an ancestor of a later one's.

    The check runs in the later release's repository, which is fetched into
    ``cache``: the earlier repository is never consulted, since the question
    is whether the later repository carries the earlier history.

    Parameters
    ----------
    source_git : str
        The earlier release's repository.
    source_commit : str
        The earlier release's commit, a full commit id.
    target_git : str
        The later release's repository.
    target_commit : str
        The later release's commit, a full commit id.
    cache : GitCache
        The git cache to fetch the later repository into.

    Returns
    -------
    Continuity
        The finding.

    Raises
    ------
    ValueError
        If either commit is not spelled as a full commit id.
    """
    for label, commit in (("source", source_commit), ("target", target_commit)):
        if not is_commit(commit):
            raise ValueError(
                f"continuity needs full commit ids; the {label} commit is {commit!r}"
            )

    def finding(status: ContinuityStatus, detail: str) -> Continuity:
        return Continuity(
            source_git=source_git,
            source_commit=source_commit,
            target_git=target_git,
            target_commit=target_commit,
            status=status,
            detail=detail,
        )

    if not cache.has_commit(target_git, target_commit):
        try:
            cache.fetch(target_git)
        except GitError as error:
            return finding("unverifiable", f"{target_git} cannot be fetched ({error})")
    if not cache.has_commit(target_git, target_commit):
        return finding(
            "unverifiable", f"{target_git} has no commit {target_commit[:12]}"
        )
    if not cache.has_commit(target_git, source_commit):
        return finding(
            "unrelated",
            f"{target_git} does not contain {source_commit[:12]} from {source_git}",
        )
    if _is_ancestor(cache.mirror_path(target_git), source_commit, target_commit):
        return finding(
            "continues",
            f"{source_commit[:12]} from {source_git} is an ancestor of "
            f"{target_commit[:12]} in {target_git}",
        )
    return finding(
        "unrelated",
        f"{source_commit[:12]} is in {target_git} but not an ancestor of "
        f"{target_commit[:12]}",
    )


def _is_ancestor(mirror: Path, ancestor: str, descendant: str) -> bool:
    """Whether one commit is an ancestor of another in a repository.

    Parameters
    ----------
    mirror : Path
        The repository, holding both commits.
    ancestor, descendant : str
        Full commit ids.

    Returns
    -------
    bool
        Whether ``ancestor`` is reachable from ``descendant``.

    Raises
    ------
    GitError
        If git fails for any reason other than answering the question.
    """
    if sys.platform == "emscripten":
        from importlib import import_module

        try:
            backend = import_module("qvr_browser_git")
            with backend.Repo(mirror) as repo:
                return bool(backend.ancestor(repo, ancestor, descendant))
        except Exception as error:
            raise GitError(f"git merge-base failed in {mirror}: {error}") from error
    completed = subprocess.run(
        ["git", "merge-base", "--is-ancestor", ancestor, descendant],
        cwd=mirror,
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0", "LC_ALL": "C"},
        capture_output=True,
        check=False,
    )
    if completed.returncode in (0, 1):
        return completed.returncode == 0
    detail = completed.stderr.decode("utf-8", errors="replace").strip()
    raise GitError(f"git merge-base --is-ancestor failed in {mirror}: {detail}")


__all__ = ["Continuity", "ContinuityStatus", "history_continues"]
