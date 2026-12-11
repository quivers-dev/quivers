"""The Quivers runtime shared by all packages in one build."""

from __future__ import annotations

from packaging.specifiers import InvalidSpecifier, SpecifierSet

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


__all__: list[str] = []
