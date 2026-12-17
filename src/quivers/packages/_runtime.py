"""The Quivers runtime shared by all packages in one build."""

from __future__ import annotations

from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import InvalidVersion
from packaging.version import Version as ReleaseNumber

import quivers
from quivers.packages.versions import Version, VersionError


def runtime_version() -> Version:
    """The release version pinned as the implicit standard library."""
    return Version.parse(quivers.__version__.split("+")[0].split(".dev")[0])


def constraint(text: str) -> str:
    """Check an explicit nonempty specifier, retaining its spelling for publication."""
    try:
        specifiers = SpecifierSet(text)
    except InvalidSpecifier as error:
        raise VersionError(f"invalid Quivers version constraint {text!r}") from error
    if not specifiers:
        raise VersionError("an explicit Quivers version constraint cannot be empty")
    return text


def compatible(requirement: str) -> bool:
    """Whether this runtime meets a package's optional constraint."""
    return not requirement or SpecifierSet(requirement).contains(
        runtime_version().render()
    )


def excludes_before(requirement: str, minimum: Version) -> bool:
    """Whether a constraint admits no Quivers release before a version.

    The check is conservative: it holds when one specifier of the constraint
    bounds every release it admits from below by ``minimum`` (``>=``, ``>``,
    ``~=``, or ``==`` with a version, or a ``.*`` prefix, at or above it). A
    conjunction that excludes the earlier releases only jointly is not
    recognised, so a manifest states the bound directly.

    Parameters
    ----------
    requirement : str
        The constraint, as `constraint` accepts it, or the empty string for
        none.
    minimum : Version
        The earliest release the constraint must require.

    Returns
    -------
    bool
        Whether every release the constraint admits is ``minimum`` or later.
    """
    if not requirement:
        return False
    floor = ReleaseNumber(minimum.render())
    for specifier in SpecifierSet(requirement):
        if specifier.operator not in (">=", ">", "~=", "=="):
            continue
        try:
            bound = ReleaseNumber(specifier.version.removesuffix(".*"))
        except InvalidVersion:
            continue
        if bound >= floor:
            return True
    return False


__all__: list[str] = []
