"""Semantic versions computed from interface diffs.

A package's version says how a dependent is affected by moving to it, so it
is computed rather than chosen [@lam2020putting]. `diff_interfaces` compares
the interfaces of two versions (`quivers.packages.interface`) symbol by
symbol and classifies every change:

| change | level |
| --- | --- |
| an export or sample site removed or renamed | major |
| a type, a family's shape, a support, an effect row, or a data parameter's index type changed | major |
| a symbol's kind changed | major |
| a site added that must be observed, or a data parameter added | major |
| an export added, or a sample site added (it has a default: its prior) | minor |
| the body of an exported program fit to data changed | minor |
| a body changed under an unchanged interface | patch |

The version a change needs is the old version bumped at the largest level
(`Version.bumped`). `InterfaceDiff.check` refuses a proposed version that
understates the change, naming every change it understates.
"""

from __future__ import annotations

from typing import Literal

import didactic.api as dx

from quivers.packages.interface import (
    SIGNATURE_KINDS,
    InterfaceSymbol,
    PackageInterface,
)
from quivers.packages.lenses import DependencyLens
from quivers.packages.versions import (
    CHANGE_LEVELS,
    ChangeLevel,
    Version,
    level_at_least,
)

type ChangeCategory = Literal[
    "removed",
    "renamed",
    "added",
    "added-site",
    "kind",
    "type",
    "effects",
    "support",
    "index",
    "fitted-body",
    "body",
]
"""What kind of change one `InterfaceChange` is."""


class BumpError(ValueError):
    """A proposed version that understates its interface change.

    Its message says the proposed and required versions, and the changes that require more.
    """


class InterfaceChange(dx.Model):
    """One change between two interfaces.

    Attributes
    ----------
    level : ChangeLevel
        How much it moves the version.
    category : ChangeCategory
        What changed.
    symbol : str
        The symbol's old path (its new path for an addition).
    renamed_to : str
        For a rename, the new path.
    detail : str
        A sentence describing the change.
    """

    level: ChangeLevel
    category: ChangeCategory
    symbol: str
    renamed_to: str = ""
    detail: str

    def render(self) -> str:
        """The change as one line.

        Returns
        -------
        str
            ``level  symbol: detail``.
        """
        return f"{self.level:<5}  {self.symbol}: {self.detail}"


class InterfaceDiff(dx.Model):
    """The changes from one version of a package's interface to another.

    Attributes
    ----------
    package : str
        The package.
    old_version : Version
        The version compared against.
    changes : tuple[InterfaceChange, ...]
        Every change, by symbol.
    lens : DependencyLens
        The lens dependents migrate along.
    """

    package: str
    old_version: Version
    changes: tuple[InterfaceChange, ...] = ()
    lens: DependencyLens

    @property
    def level(self) -> ChangeLevel:
        """The largest change.

        Returns
        -------
        ChangeLevel
            ``none`` when nothing changed.
        """
        level: ChangeLevel = "none"
        for change in self.changes:
            level = level_at_least(change.level, level)
        return level

    def required(self) -> Version:
        """The smallest version that publishes the change.

        Returns
        -------
        Version
            The old version bumped at the largest change's level.
        """
        return self.old_version.bumped(self.level)

    def check(self, proposed: Version) -> None:
        """Refuse a version that understates the change.

        Parameters
        ----------
        proposed : Version
            The version to publish.

        Raises
        ------
        BumpError
            If ``proposed`` is below the required version, or does not
            follow the old version although something changed.
        """
        required = self.required()
        if self.level == "none":
            return
        if proposed.key() <= self.old_version.key():
            raise BumpError(
                f"{self.package} {proposed.render()} does not follow "
                f"{self.old_version.render()}, but the interface changed; publish "
                f"{required.render()} or later"
            )
        if proposed.key() < required.key():
            published = self.old_version.level_to(proposed)
            understated = [
                change
                for change in self.changes
                if CHANGE_LEVELS.index(change.level) > CHANGE_LEVELS.index(published)
            ]
            raise BumpError(
                f"{self.package} {proposed.render()} understates the change from "
                f"{self.old_version.render()}: it is a {self.level} change, so the "
                f"version must be at least {required.render()}:\n"
                + "\n".join(f"  {change.render()}" for change in understated)
            )


def _facts(
    old: InterfaceSymbol, new: InterfaceSymbol
) -> list[tuple[ChangeCategory, str]]:
    found: list[tuple[ChangeCategory, str]] = []
    if old.kind != new.kind:
        found.append(("kind", f"its kind changed from {old.kind} to {new.kind}"))
        return found
    if old.type != new.type:
        what = "shape" if old.kind not in SIGNATURE_KINDS else "type"
        found.append(("type", f"its {what} changed ({new.display or new.path})"))
    if old.effects != new.effects:
        found.append(("effects", "its effect row changed"))
    if old.support != new.support:
        found.append(("support", f"its support changed to {new.support}"))
    if old.index != new.index:
        found.append(("index", f"its index type changed ({new.display})"))
    return found


def _added(symbol: InterfaceSymbol) -> InterfaceChange:
    if symbol.kind == "site:observe":
        return InterfaceChange(
            level="major",
            category="added-site",
            symbol=symbol.path,
            detail="an observed site was added, which dependents must supply "
            "observations for",
        )
    if symbol.kind.startswith("site:"):
        return InterfaceChange(
            level="minor",
            category="added-site",
            symbol=symbol.path,
            detail=f"a {symbol.kind.removeprefix('site:')} site was added; it has a "
            "default, its prior",
        )
    if symbol.kind.startswith("data:"):
        return InterfaceChange(
            level="major",
            category="added",
            symbol=symbol.path,
            detail="a data parameter was added, which dependents must bind",
        )
    return InterfaceChange(
        level="minor",
        category="added",
        symbol=symbol.path,
        detail=f"the {symbol.kind} was added",
    )


def diff_interfaces(old: PackageInterface, new: PackageInterface) -> InterfaceDiff:
    """Classify every change from one interface to another.

    Parameters
    ----------
    old : PackageInterface
        The interface compared against.
    new : PackageInterface
        The new interface.

    Returns
    -------
    InterfaceDiff
        The changes and the lens dependents migrate along.

    Raises
    ------
    LensError
        If panproto cannot derive the lens.
    """
    lens = DependencyLens.between(old, new)
    changes: list[InterfaceChange] = []
    for rename in lens.renames:
        changes.append(
            InterfaceChange(
                level="major",
                category="renamed",
                symbol=rename.old,
                renamed_to=rename.new,
                detail=f"the {rename.kind} was renamed to {rename.new}; dependents "
                "migrate along the lens",
            )
        )
    for path in lens.removed:
        symbol = old.symbol(path)
        kind = symbol.kind if symbol is not None else "symbol"
        changes.append(
            InterfaceChange(
                level="major",
                category="removed",
                symbol=path,
                detail=f"the {kind} was removed with no replacement",
            )
        )
    for path in lens.added:
        symbol = new.symbol(path)
        assert symbol is not None
        changes.append(_added(symbol))
    for symbol in old.symbols:
        target = lens.image(symbol.path)
        if target is None:
            continue
        counterpart = new.symbol(target)
        if counterpart is None:
            continue
        facts = _facts(symbol, counterpart)
        for category, detail in facts:
            changes.append(
                InterfaceChange(
                    level="major", category=category, symbol=symbol.path, detail=detail
                )
            )
        if facts or symbol.body == counterpart.body:
            continue
        if symbol.kind.startswith(("site:", "data:")):
            # A site or data parameter follows its program, whose own body
            # change is reported once, on the program.
            continue
        if symbol.fitted or counterpart.fitted:
            changes.append(
                InterfaceChange(
                    level="minor",
                    category="fitted-body",
                    symbol=symbol.path,
                    detail="the body of a program fit to data changed, so fits of "
                    "it change meaning",
                )
            )
        else:
            changes.append(
                InterfaceChange(
                    level="patch",
                    category="body",
                    symbol=symbol.path,
                    detail="its body changed under the same interface",
                )
            )
    return InterfaceDiff(
        package=new.package,
        old_version=old.version,
        changes=tuple(
            sorted(changes, key=lambda change: (change.symbol, change.category))
        ),
        lens=lens,
    )


def symbol_change_level(old: InterfaceSymbol, new: InterfaceSymbol) -> ChangeLevel:
    """The level the interface diff rules give the change from one symbol to another.

    The two symbols are compared as a one-symbol interface diff, whatever
    their paths: a change of kind, type, effect row, support, or index type
    is major; a changed body of a program fit to data is minor; any other
    change of body or identity is a patch; equal symbols are ``none``. A
    site or data parameter whose body alone changed is a patch here (in a
    whole-interface diff it follows its program's own change).

    Parameters
    ----------
    old : InterfaceSymbol
        The earlier symbol.
    new : InterfaceSymbol
        The later symbol.

    Returns
    -------
    ChangeLevel
        ``major``, ``minor``, ``patch``, or ``none``.
    """
    if _facts(old, new):
        return "major"
    if old.body != new.body:
        return "minor" if old.fitted or new.fitted else "patch"
    if old.identity != new.identity:
        return "patch"
    return "none"


__all__ = [
    "BumpError",
    "ChangeCategory",
    "InterfaceChange",
    "InterfaceDiff",
    "diff_interfaces",
    "symbol_change_level",
]
