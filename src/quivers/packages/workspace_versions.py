"""Workspace release versions computed from member changes.

A workspace release pins one release of each member. A manifest may depend
on a workspace (``[workspaces]``), which resolves by minimal version
selection over the workspace's releases on one compatibility line and
expands into one requirement per member, the pinned version being the
member's minimum. For that to compose, two releases on one compatibility
line must pin compatible member versions: a later compatible workspace
release must satisfy everything an earlier one did.

So a workspace release's version states its change from the previous
release, member by member, with the levels of package versions
(`quivers.packages.versions`):

=============================================================  =========
Member change                                                  Level
=============================================================  =========
member removed                                                 major
member's version moved to another compatibility line           major
member's version moved back                                    major
member added                                                   minor
member's version moved within its line by a minor change       minor
member's version moved by a patch                              patch
=============================================================  =========

The required version is the previous one bumped at the largest level, by the
leftmost-nonzero rule (`Version.bumped`); `WorkspaceDiff.check` refuses a
proposed version that understates the change, naming each member change it
understates, as ``qvr bump`` does for a package.
"""

from __future__ import annotations

from collections.abc import Mapping

import didactic.api as dx

from quivers.packages.bump import BumpError
from quivers.packages.versions import (
    CHANGE_LEVELS,
    ChangeLevel,
    Version,
    level_at_least,
)


class MemberChange(dx.Model):
    """One member's change between two workspace releases.

    Attributes
    ----------
    member : str
        The member package's name.
    level : ChangeLevel
        The level the change requires of the workspace version.
    old : Version | None
        The member's version in the previous release; ``None`` when added.
    new : Version | None
        The member's version in the new release; ``None`` when removed.
    """

    member: str
    level: ChangeLevel
    old: Version | None = None
    new: Version | None = None

    def render(self) -> str:
        """The change as a diagnostic line.

        Returns
        -------
        str
            ``<level>: <member> <what happened>``.
        """
        if self.old is None:
            assert self.new is not None
            what = f"added at {self.new.render()}"
        elif self.new is None:
            what = f"removed (was {self.old.render()})"
        elif self.new.key() < self.old.key():
            what = f"moved back from {self.old.render()} to {self.new.render()}"
        elif not self.old.compatible(self.new):
            what = (
                f"moved from {self.old.render()} to {self.new.render()}, another "
                "compatibility line"
            )
        else:
            what = f"moved from {self.old.render()} to {self.new.render()}"
        return f"{self.level}: {self.member} {what}"


class WorkspaceDiff(dx.Model):
    """The member changes between a workspace's previous release and a new one.

    Attributes
    ----------
    workspace : str
        The workspace's name.
    old_version : Version
        The previous release's version.
    changes : tuple[MemberChange, ...]
        One change per member whose pin differs, by member name.
    """

    workspace: str
    old_version: Version
    changes: tuple[MemberChange, ...] = ()

    @property
    def level(self) -> ChangeLevel:
        """The largest change.

        Returns
        -------
        ChangeLevel
            ``none`` when no member's pin changed.
        """
        level: ChangeLevel = "none"
        for change in self.changes:
            level = level_at_least(change.level, level)
        return level

    def required(self) -> Version:
        """The smallest version that states the change.

        Returns
        -------
        Version
            The previous version bumped at the largest change's level.
        """
        return self.old_version.bumped(self.level)

    def check(self, proposed: Version) -> None:
        """Refuse a version that understates the member changes.

        Parameters
        ----------
        proposed : Version
            The version to publish.

        Raises
        ------
        BumpError
            If ``proposed`` does not follow the previous version, or is
            below the required version; the message names every member
            change the proposed version understates.
        """
        if proposed.key() <= self.old_version.key():
            raise BumpError(
                f"workspace {self.workspace} {proposed.render()} does not follow "
                f"{self.old_version.render()}; a release follows the previous one"
            )
        required = self.required()
        if proposed.key() >= required.key():
            return
        stated = self.old_version.level_to(proposed)
        understated = [
            change
            for change in self.changes
            if CHANGE_LEVELS.index(change.level) > CHANGE_LEVELS.index(stated)
        ]
        raise BumpError(
            f"workspace {self.workspace} {proposed.render()} understates the change "
            f"from {self.old_version.render()}: it is a {self.level} change, so the "
            f"version must be at least {required.render()}:\n"
            + "\n".join(f"  {change.render()}" for change in understated)
        )


def _moved(old: Version, new: Version) -> ChangeLevel:
    if new.key() < old.key():
        return "major"
    return old.level_to(new)


def diff_workspace_members(
    workspace: str,
    old_version: Version,
    old: Mapping[str, Version],
    new: Mapping[str, Version],
) -> WorkspaceDiff:
    """Classify the member changes between two workspace releases.

    Parameters
    ----------
    workspace : str
        The workspace's name.
    old_version : Version
        The previous release's version.
    old : Mapping[str, Version]
        The previous release's member pins, by member name.
    new : Mapping[str, Version]
        The new release's member pins, by member name.

    Returns
    -------
    WorkspaceDiff
        The changes, by member name.
    """
    changes: list[MemberChange] = []
    for member in sorted(set(old) | set(new)):
        before, after = old.get(member), new.get(member)
        if before is None:
            assert after is not None
            changes.append(MemberChange(member=member, level="minor", new=after))
        elif after is None:
            changes.append(MemberChange(member=member, level="major", old=before))
        elif before != after:
            changes.append(
                MemberChange(
                    member=member,
                    level=_moved(before, after),
                    old=before,
                    new=after,
                )
            )
    return WorkspaceDiff(
        workspace=workspace, old_version=old_version, changes=tuple(changes)
    )


__all__ = ["MemberChange", "WorkspaceDiff", "diff_workspace_members"]
