"""The directories the pinned packages of a source check are read from.

``python -m quivers.packages._pin_reads REQUEST ANSWER`` reads each staged pin
as a build reads a git dependency on its staged commit: at the running
compiler's language surface, through `Workspace.read_package`. A source check
runs it as a command, so it sees the check's environment, and gives the
directories to the other commands as ``QVR_CI_PACKAGES``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import didactic.api as dx

from quivers.packages.git import CACHE_DIRECTORY, GitCache, GitError
from quivers.packages.manifest import ManifestError
from quivers.packages.resolve import ResolutionError
from quivers.packages.workspace import PackageError, Workspace


class StagedPin(dx.Model):
    """A pinned package, committed to its staged checkout.

    Attributes
    ----------
    name : str
        The package.
    directory : str
        Its directory in the checkout, whose manifest is staged.
    url : str
        The checkout, as git fetches it.
    commit : str
        The staged commit, whose top directory is the package.
    """

    name: str
    directory: str
    url: str
    commit: str


class PinRequest(dx.Model):
    """The pinned packages to read.

    Attributes
    ----------
    cache : str
        The directory whose git cache their commits are extracted into.
    pins : tuple[StagedPin, ...]
        The packages.
    """

    cache: str
    pins: tuple[StagedPin, ...]


class PinRead(dx.Model):
    """Where one pinned package is read.

    Attributes
    ----------
    name : str
        The package.
    directory : str
        The directory of its modules at the running surface: its migrated
        copy, or its extracted commit when it is written at that surface.
    """

    name: str
    directory: str


class PinReads(dx.Model):
    """Where each pinned package of a request is read.

    Attributes
    ----------
    packages : tuple[PinRead, ...]
        The packages, in the order of the request.
    """

    packages: tuple[PinRead, ...]


def read_pins(request: PinRequest) -> PinReads:
    """Read each pinned package at the running language surface.

    Parameters
    ----------
    request : PinRequest
        The packages.

    Returns
    -------
    PinReads
        The directory each is read from.

    Raises
    ------
    ResolutionError
        If a package states no surface it is written at, or does not migrate
        to the running one, or its dependencies do not resolve.
    PackageError
        If a module of a package does not load.
    ManifestError
        If a staged manifest is malformed.
    GitError
        If a staged commit cannot be read.
    """
    cache = GitCache(Path(request.cache) / CACHE_DIRECTORY)
    reads: list[PinRead] = []
    for pin in request.pins:
        workspace = Workspace(Path(pin.directory), cache=cache)
        package = workspace.sources.git(pin.url, pin.commit, revision=pin.commit)
        read = workspace.read_package(package, workspace.resolve())
        reads.append(PinRead(name=pin.name, directory=read.directory))
    return PinReads(packages=tuple(reads))


def main(arguments: list[str]) -> int:
    """Answer a request file.

    Parameters
    ----------
    arguments : list[str]
        The file that holds a `PinRequest`, and the one to write its
        `PinReads` to.

    Returns
    -------
    int
        0, or 1 when a package cannot be read, after its refusal is printed.
    """
    request, answer = (Path(argument) for argument in arguments)
    try:
        reads = read_pins(
            PinRequest.model_validate_json(request.read_text(encoding="utf-8"))
        )
    except (GitError, ManifestError, PackageError, ResolutionError) as error:
        print(f"qvr ci: {error}", file=sys.stderr)
        return 1
    answer.write_text(reads.model_dump_json(), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
