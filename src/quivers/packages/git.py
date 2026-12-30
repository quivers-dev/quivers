"""Git repositories in the project cache, through the ``git`` command.

Git dependencies and package indexes are git repositories. The cache keeps a
bare mirror of each repository under ``<root>/.qvr/packages/git`` and
extracts each commit a build uses under ``<root>/.qvr/packages/src``, so a
build that has every pinned commit runs without the network: a revision that
names a commit already in the mirror is never fetched.
"""

from __future__ import annotations

import hashlib
import io
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path
from urllib.parse import unquote, urlparse

from quivers.packages.manifest import member_workspace_root

_COMMIT = re.compile(r"[0-9a-f]{40}")

CACHE_DIRECTORY = Path(".qvr") / "packages"
"""Where a project's package cache lives, relative to its root package or, for a
workspace member, to the workspace."""


class GitError(OSError):
    """A git command that failed, or a revision that names no commit.

    Its message says the command and what git reported.
    """


def _environment() -> dict[str, str]:
    environment = dict(os.environ)
    environment["GIT_TERMINAL_PROMPT"] = "0"
    environment["GIT_NO_LAZY_FETCH"] = "1"
    environment["LC_ALL"] = "C"
    return environment


def run_git(arguments: list[str], *, cwd: Path | None = None) -> bytes:
    """Run one git command and return its standard output.

    Parameters
    ----------
    arguments : list[str]
        The arguments after ``git``.
    cwd : Path | None
        The directory to run in.

    Returns
    -------
    bytes
        What the command wrote to standard output.

    Raises
    ------
    GitError
        If git is not installed or the command exits with a failure.
    """
    command = ["git", *arguments]
    try:
        completed = subprocess.run(
            command,
            cwd=cwd,
            env=_environment(),
            capture_output=True,
            check=False,
        )
    except FileNotFoundError as error:
        raise GitError(
            "the git command is not installed; git dependencies and package "
            "indexes are read with it"
        ) from error
    if completed.returncode != 0:
        detail = completed.stderr.decode("utf-8", errors="replace").strip()
        raise GitError(f"git {' '.join(arguments)} failed: {detail}")
    return completed.stdout


def is_commit(revision: str) -> bool:
    """Whether a revision is spelled as a full commit id.

    Parameters
    ----------
    revision : str
        A revision.

    Returns
    -------
    bool
        Whether it is forty lowercase hexadecimal digits.
    """
    return _COMMIT.fullmatch(revision) is not None


def same_repository(left: str, right: str) -> bool:
    """Whether two spellings name one repository.

    A local repository may be spelled as a path or as a ``file://`` URL;
    both name the same directory. Remote URLs are compared as written.

    Parameters
    ----------
    left, right : str
        Two repository spellings.

    Returns
    -------
    bool
        Whether they name the same repository.
    """
    return _canonical(left) == _canonical(right)


def _canonical(url: str) -> str:
    if url.startswith("file://"):
        return str(Path(unquote(urlparse(url).path)).resolve())
    if "://" not in url and not re.match(r"^[^/]+@[^:]+:", url):
        return str(Path(url).expanduser().resolve())
    return url


class GitCache:
    """The git repositories and extracted commits of one project.

    Parameters
    ----------
    directory : Path
        The cache directory, ``<root>/.qvr/packages``.
    """

    def __init__(self, directory: Path, *, offline: bool = False) -> None:
        self.directory = directory
        self.offline = offline

    @classmethod
    def for_package(cls, root: Path) -> GitCache:
        """The cache of the project whose root package is a directory.

        The members of a workspace share the workspace's cache, so what
        ``qvr fetch`` reads for a member is there for every later command,
        whichever directory it starts from.

        Parameters
        ----------
        root : Path
            The root package's directory, or a workspace's.

        Returns
        -------
        GitCache
            The cache under the workspace that lists the package as a member,
            or under the directory itself when none does.

        Raises
        ------
        ManifestError
            If the workspace manifest at or above the directory is malformed.
        """
        return cls((member_workspace_root(root) or root) / CACHE_DIRECTORY)

    @staticmethod
    def _key(url: str) -> str:
        return hashlib.sha256(url.encode("utf-8")).hexdigest()[:24]

    def mirror_path(self, url: str) -> Path:
        """Where the mirror of a repository lives.

        Parameters
        ----------
        url : str
            The repository.

        Returns
        -------
        Path
            Its bare mirror's directory.
        """
        return self.directory / "git" / f"{self._key(url)}.git"

    def has_commit(self, url: str, commit: str) -> bool:
        """Whether the mirror of a repository holds a commit.

        Parameters
        ----------
        url : str
            The repository.
        commit : str
            A full commit id.

        Returns
        -------
        bool
            Whether the commit is present without fetching.
        """
        mirror = self.mirror_path(url)
        if not mirror.is_dir():
            return False
        try:
            run_git(["cat-file", "-e", f"{commit}^{{commit}}"], cwd=mirror)
        except GitError:
            return False
        return True

    def fetch(self, url: str) -> Path:
        """Bring a repository's mirror up to date, cloning it when absent.

        Parameters
        ----------
        url : str
            The repository.

        Returns
        -------
        Path
            The mirror.

        Raises
        ------
        GitError
            If the repository cannot be cloned or fetched.
        """
        if self.offline:
            raise GitError(f"{url} needs a git fetch. Run qvr fetch while online.")
        mirror = self.mirror_path(url)
        if mirror.is_dir():
            run_git(["remote", "update", "--prune"], cwd=mirror)
            return mirror
        mirror.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".clone-", dir=mirror.parent))
        try:
            run_git(["clone", "--mirror", "--quiet", url, str(staging / "repo.git")])
            (staging / "repo.git").rename(mirror)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
        return mirror

    def resolve(self, url: str, revision: str) -> str:
        """The commit a revision of a repository names.

        A full commit id already in the mirror resolves without the
        network; any other revision (a tag, a branch, a short id, or the
        default branch for ``""``) fetches first.

        Parameters
        ----------
        url : str
            The repository.
        revision : str
            A commit, tag, or branch; empty for the default branch.

        Returns
        -------
        str
            The full commit id.

        Raises
        ------
        GitError
            If the repository cannot be fetched or the revision names no
            commit.
        """
        if is_commit(revision) and self.has_commit(url, revision):
            return revision
        if self.offline:
            raise GitError(
                f"{url} at {revision or 'HEAD'} is missing from the git cache. Run qvr fetch online."
            )
        mirror = self.fetch(url)
        spelled = revision or "HEAD"
        try:
            output = run_git(
                ["rev-parse", "--verify", "--quiet", f"{spelled}^{{commit}}"],
                cwd=mirror,
            )
        except GitError as error:
            raise GitError(
                f"{url} has no revision {spelled!r}: name a commit, a tag, or a "
                "branch of the repository"
            ) from error
        return output.decode("ascii").strip()

    def read(self, url: str, commit: str, path: str) -> str | None:
        """A file's text at a commit.

        Parameters
        ----------
        url : str
            The repository.
        commit : str
            A commit in its mirror.
        path : str
            The file's path in the repository, POSIX spelling.

        Returns
        -------
        str | None
            The file's text, or ``None`` when the commit has no such file.

        Raises
        ------
        GitError
            If the commit is not in the mirror.
        """
        mirror = self._mirror_with(url, commit)
        try:
            return run_git(["show", f"{commit}:{path}"], cwd=mirror).decode("utf-8")
        except GitError:
            listing = self.files(url, commit)
            if path in listing:
                raise
            return None

    def files(self, url: str, commit: str) -> tuple[str, ...]:
        """Every file of a commit.

        Parameters
        ----------
        url : str
            The repository.
        commit : str
            A commit in its mirror.

        Returns
        -------
        tuple[str, ...]
            The files' paths, sorted.

        Raises
        ------
        GitError
            If the commit is not in the mirror.
        """
        mirror = self._mirror_with(url, commit)
        output = run_git(["ls-tree", "-r", "--name-only", "-z", commit], cwd=mirror)
        return tuple(
            sorted(item for item in output.decode("utf-8").split("\0") if item)
        )

    def checkout(self, url: str, commit: str) -> Path:
        """A directory holding a commit's files, extracted once.

        Parameters
        ----------
        url : str
            The repository.
        commit : str
            A full commit id.

        Returns
        -------
        Path
            The extracted tree, ``<cache>/src/<repository key>-<commit>``.

        Raises
        ------
        GitError
            If the commit is not in the repository.
        """
        target = self.directory / "src" / f"{self._key(url)}-{commit}"
        if target.is_dir():
            return target
        mirror = self._mirror_with(url, commit)
        archive = run_git(["archive", "--format=tar", commit], cwd=mirror)
        target.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".extract-", dir=target.parent))
        try:
            with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
                tar.extractall(staging / "tree", filter="data")
            (staging / "tree").rename(target)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
        return target

    def _mirror_with(self, url: str, commit: str) -> Path:
        if not self.has_commit(url, commit):
            if self.offline:
                raise GitError(
                    f"{url} at {commit} is missing from the git cache. Run qvr fetch online."
                )
            self.fetch(url)
            if not self.has_commit(url, commit):
                raise GitError(f"{url} has no commit {commit}")
        return self.mirror_path(url)


__all__ = [
    "CACHE_DIRECTORY",
    "GitCache",
    "GitError",
    "is_commit",
    "run_git",
    "same_repository",
]
