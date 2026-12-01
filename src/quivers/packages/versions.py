"""Semantic versions, compatibility lines, and version requirements.

A package version is ``MAJOR.MINOR.PATCH``. Two versions are *compatible*
when they share a compatibility line: the leftmost nonzero component and
everything before it (``1.4.2`` is on line ``1``, ``0.3.7`` on ``0.3``,
``0.0.4`` on ``0.0.4``). A change that breaks dependents moves a package to
a new line; any other change stays on its line. A dependency names the
*minimum* version it was built against, and any later version on the same
line satisfies it, which is what minimal version selection needs: a
requirement is a lower bound within a line, never a range.
"""

from __future__ import annotations

import re
from typing import Literal

import didactic.api as dx

_VERSION = re.compile(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")
_RANGE_MARKS = ("<", ">", "=", "~", "^", "*", ",", "|", " ")

type ChangeLevel = Literal["major", "minor", "patch", "none"]
"""How much a change to a package moves its version: ``major`` breaks
dependents, ``minor`` adds to the interface (or changes the meaning of a
program fit to data), ``patch`` changes bodies only, ``none`` changes
nothing."""

CHANGE_LEVELS: tuple[ChangeLevel, ...] = ("none", "patch", "minor", "major")
"""The change levels from least to most."""


class VersionError(ValueError):
    """A version or a requirement that does not parse.

    Parameters
    ----------
    message : str
        What is malformed, quoting the text.
    """


class Version(dx.Model):
    """A semantic version ``MAJOR.MINOR.PATCH``.

    Attributes
    ----------
    major, minor, patch : int
        The components.
    """

    major: int
    minor: int
    patch: int

    @classmethod
    def parse(cls, text: str) -> Version:
        """Read a version.

        Parameters
        ----------
        text : str
            ``MAJOR.MINOR.PATCH`` with no leading zeros.

        Returns
        -------
        Version
            The version.

        Raises
        ------
        VersionError
            If the text is not a version.
        """
        match = _VERSION.fullmatch(text.strip())
        if match is None:
            raise VersionError(
                f"{text!r} is not a version: write MAJOR.MINOR.PATCH, e.g. 1.2.0"
            )
        return cls(
            major=int(match.group(1)),
            minor=int(match.group(2)),
            patch=int(match.group(3)),
        )

    def key(self) -> tuple[int, int, int]:
        """The version as a sortable key.

        Returns
        -------
        tuple[int, int, int]
            ``(major, minor, patch)``.
        """
        return (self.major, self.minor, self.patch)

    def render(self) -> str:
        """The version as text.

        Returns
        -------
        str
            ``MAJOR.MINOR.PATCH``.
        """
        return f"{self.major}.{self.minor}.{self.patch}"

    def line(self) -> tuple[int, ...]:
        """The compatibility line: components up to the leftmost nonzero one.

        Returns
        -------
        tuple[int, ...]
            ``(major,)`` from ``1.0.0`` on, ``(0, minor)`` for ``0.y.z``
            with ``y > 0``, and ``(0, 0, patch)`` below that.
        """
        if self.major:
            return (self.major,)
        if self.minor:
            return (0, self.minor)
        return (0, 0, self.patch)

    def render_line(self) -> str:
        """The compatibility line as text.

        Returns
        -------
        str
            ``1.x`` for line ``(1,)``, ``0.3.x`` for ``(0, 3)``, and the
            exact version for ``0.0.z``.
        """
        line = self.line()
        if len(line) == 3:
            return self.render()
        return ".".join(str(part) for part in line) + ".x"

    def compatible(self, other: Version) -> bool:
        """Whether two versions share a compatibility line.

        Parameters
        ----------
        other : Version
            Another version.

        Returns
        -------
        bool
            Whether one may stand in for the other.
        """
        return self.line() == other.line()

    def bumped(self, level: ChangeLevel) -> Version:
        """The next version after a change of a given level.

        The leftmost nonzero component is the one a breaking change moves,
        so on line ``0.y`` a breaking change bumps ``y`` and any other change
        bumps the patch; on line ``0.0.z`` every change bumps ``z``.

        Parameters
        ----------
        level : ChangeLevel
            The change.

        Returns
        -------
        Version
            The version that publishes it (this version for ``none``).
        """
        if level == "none":
            return self
        if self.major:
            if level == "major":
                return Version(major=self.major + 1, minor=0, patch=0)
            if level == "minor":
                return Version(major=self.major, minor=self.minor + 1, patch=0)
            return Version(major=self.major, minor=self.minor, patch=self.patch + 1)
        if self.minor:
            if level == "major":
                return Version(major=0, minor=self.minor + 1, patch=0)
            return Version(major=0, minor=self.minor, patch=self.patch + 1)
        return Version(major=0, minor=0, patch=self.patch + 1)

    def level_to(self, later: Version) -> ChangeLevel:
        """The largest change a later version may publish over this one.

        Parameters
        ----------
        later : Version
            A version greater than this one.

        Returns
        -------
        ChangeLevel
            ``major`` when the line changes; otherwise ``minor`` when the
            component after the line's leading one grows (on line ``1.x``,
            the minor component), else ``patch``; ``none`` for equal
            versions.

        Raises
        ------
        VersionError
            If ``later`` is not greater than this version.
        """
        if later.key() == self.key():
            return "none"
        if later.key() < self.key():
            raise VersionError(
                f"{later.render()} does not follow {self.render()}: a published "
                "version only moves forward"
            )
        if not self.compatible(later):
            return "major"
        if self.major and later.minor != self.minor:
            return "minor"
        return "patch"


def parse_requirement(text: str) -> Version:
    """Read a dependency's version requirement: the minimum version it needs.

    Parameters
    ----------
    text : str
        A version such as ``1.2.0``.

    Returns
    -------
    Version
        The minimum; any later version on its compatibility line satisfies
        the requirement.

    Raises
    ------
    VersionError
        If the text is a range or not a version: minimal version selection
        reads a requirement as the version the dependent was built against.
    """
    stripped = text.strip()
    if any(mark in stripped for mark in _RANGE_MARKS):
        raise VersionError(
            f"{text!r} is a version range; a dependency names the minimum version "
            "it was built against (e.g. 1.2.0), and any later version on that "
            "compatibility line satisfies it"
        )
    return Version.parse(stripped)


def level_at_least(level: ChangeLevel, floor: ChangeLevel) -> ChangeLevel:
    """The larger of two change levels.

    Parameters
    ----------
    level, floor : ChangeLevel
        Two levels.

    Returns
    -------
    ChangeLevel
        The one further along `CHANGE_LEVELS`.
    """
    return level if CHANGE_LEVELS.index(level) >= CHANGE_LEVELS.index(floor) else floor


__all__ = [
    "CHANGE_LEVELS",
    "ChangeLevel",
    "Version",
    "VersionError",
    "level_at_least",
    "parse_requirement",
]
