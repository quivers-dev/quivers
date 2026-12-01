"""Dependency lenses: how a package's interface change maps its dependents.

When a package moves from one version to another, every dependent module and
every stored run record that names one of its symbols must follow. A
`DependencyLens` describes the move in panproto's terms [@foster2007combinators;
@litt2020cambria]:

* each interface is an *inventory*, a panproto schema (in the ``json-schema``
  protocol) with one vertex per symbol, and a dependent's *usage* is an
  instance of it: each symbol the dependent names, with the places it names
  it;
* a *rename* is a symbol whose identity (`quivers.packages.interface`) the
  new interface keeps under a new path; the renames form a theory morphism
  ``phi`` from the old inventory's theory to the new one's;
* the *residual chain* is ``diff_to_protolens`` of the old inventory and the
  new inventory spelled in old names, so it holds exactly the symbols that
  were removed (with no image under ``phi``) and the ones that were added;
* the chain is lifted along ``phi`` (``lift_protolens``) and applied to the
  usages of every dependent at once (``apply_to_fleet``). Getting a usage
  through the lens drops exactly the places that name a removed symbol: the
  lens's *complement* lists every place no lens reaches, so nothing is
  dropped silently.

A place the lens keeps is renamed to the image of its symbol under ``phi``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping

import didactic.api as dx
import panproto

from quivers.packages.interface import InterfaceSymbol, PackageInterface
from quivers.packages.versions import Version

INVENTORY_PROTOCOL = "json-schema"
"""The panproto protocol inventories and usages are written in."""

_ROOT = "interface"
_USE = "#use"


class LensError(ValueError):
    """A lens that cannot be built or applied.

    Parameters
    ----------
    message : str
        What failed.
    """


class Rename(dx.Model):
    """A symbol the new interface keeps under another path.

    Attributes
    ----------
    old : str
        Its old path.
    new : str
        Its new path.
    kind : str
        Its kind.
    """

    old: str
    new: str
    kind: str


class Use(dx.Model):
    """One place a dependent names a symbol.

    Attributes
    ----------
    symbol : str
        The symbol's old path.
    place : str
        Where (a key the dependent understands: a byte span of a module, or
        a site key of a run record).
    """

    symbol: str
    place: str


class Unmigratable(dx.Model):
    """A place no lens reaches.

    Attributes
    ----------
    use : Use
        The place.
    reason : str
        Why: the symbol was removed with no replacement, or the dependent's
        usage did not satisfy the lens.
    """

    use: Use
    reason: str


class RenamedUse(dx.Model):
    """A kept place and its symbol's new path.

    Attributes
    ----------
    use : Use
        The place.
    new : str
        The symbol's path in the new interface.
    """

    use: Use
    new: str


class MemberOutcome(dx.Model):
    """What a lens does to one dependent.

    Attributes
    ----------
    member : str
        The dependent.
    renames : tuple[RenamedUse, ...]
        Each kept place with its symbol's new path.
    unmigratable : tuple[Unmigratable, ...]
        Each place no lens reaches.
    """

    member: str
    renames: tuple[RenamedUse, ...] = ()
    unmigratable: tuple[Unmigratable, ...] = ()


def _inventory(paths: list[str]) -> panproto.Schema:
    protocol = panproto.get_builtin_protocol(INVENTORY_PROTOCOL)
    builder = protocol.schema()
    builder.vertex(_ROOT, "object")
    for path in sorted(set(paths)):
        builder.vertex(path, "array")
        builder.edge(_ROOT, path, "prop", path)
        builder.vertex(path + _USE, "string")
        builder.edge(path, path + _USE, "items")
    return builder.build()


def inventory_schema(interface: PackageInterface) -> panproto.Schema:
    """The inventory of an interface: one vertex per symbol.

    Parameters
    ----------
    interface : PackageInterface
        The interface.

    Returns
    -------
    panproto.Schema
        A ``json-schema`` schema whose root object has one array property
        per symbol path, holding the places a dependent names it.
    """
    return _inventory([symbol.path for symbol in interface.symbols])


def _renames(
    old: PackageInterface, new: PackageInterface
) -> tuple[tuple[Rename, ...], tuple[str, ...], tuple[str, ...]]:
    old_paths = {symbol.path for symbol in old.symbols}
    new_paths = {symbol.path for symbol in new.symbols}
    removed = [symbol for symbol in old.symbols if symbol.path not in new_paths]
    added = [symbol for symbol in new.symbols if symbol.path not in old_paths]

    def key(symbol: InterfaceSymbol) -> tuple[str, str]:
        return (symbol.kind, symbol.identity)

    removed_by: dict[tuple[str, str], list[InterfaceSymbol]] = {}
    for symbol in removed:
        removed_by.setdefault(key(symbol), []).append(symbol)
    added_by: dict[tuple[str, str], list[InterfaceSymbol]] = {}
    for symbol in added:
        added_by.setdefault(key(symbol), []).append(symbol)
    renames: list[Rename] = []
    for identity, sources in removed_by.items():
        targets = added_by.get(identity, [])
        # A rename is a symbol kept by exactly one symbol of the new
        # interface; equal content under two new names is no rename.
        if len(sources) == 1 and len(targets) == 1:
            renames.append(
                Rename(old=sources[0].path, new=targets[0].path, kind=identity[0])
            )
    renamed_old = {rename.old for rename in renames}
    renamed_new = {rename.new for rename in renames}
    return (
        tuple(sorted(renames, key=lambda rename: rename.old)),
        tuple(
            sorted(symbol.path for symbol in removed if symbol.path not in renamed_old)
        ),
        tuple(
            sorted(symbol.path for symbol in added if symbol.path not in renamed_new)
        ),
    )


class DependencyLens(dx.Model):
    """The lens from one version of a package's interface to another.

    Attributes
    ----------
    package : str
        The package.
    old_version, new_version : Version
        The versions.
    renames : tuple[Rename, ...]
        The symbols kept under new paths, by old path.
    removed : tuple[str, ...]
        The old paths with no image.
    added : tuple[str, ...]
        The new paths no old symbol maps to.
    old_paths : tuple[str, ...]
        Every old path.
    chain : str
        The residual protolens chain, as panproto's JSON.
    morphism : str
        The renaming theory morphism, as panproto's JSON.
    """

    package: str
    old_version: Version
    new_version: Version
    renames: tuple[Rename, ...] = ()
    removed: tuple[str, ...] = ()
    added: tuple[str, ...] = ()
    old_paths: tuple[str, ...] = ()
    chain: str = ""
    morphism: str = ""

    @classmethod
    def between(cls, old: PackageInterface, new: PackageInterface) -> DependencyLens:
        """The lens from an old interface to a new one.

        Parameters
        ----------
        old, new : PackageInterface
            The interfaces.

        Returns
        -------
        DependencyLens
            The renames, the residual chain, and the renaming morphism.

        Raises
        ------
        LensError
            If panproto cannot derive the residual chain.
        """
        renames, removed, added = _renames(old, new)
        back = {rename.new: rename.old for rename in renames}
        old_paths = [symbol.path for symbol in old.symbols]
        new_in_old = [back.get(symbol.path, symbol.path) for symbol in new.symbols]
        try:
            chain = panproto.diff_to_protolens(
                _inventory(old_paths), _inventory(new_in_old)
            )
        except panproto.LensError as error:
            raise LensError(
                f"panproto cannot derive the interface chain of {old.package}: {error}"
            ) from error
        image = {rename.old: rename.new for rename in renames}
        sort_map = {_ROOT: _ROOT}
        for path in old_paths:
            if path in removed:
                continue
            target = image.get(path, path)
            sort_map[path] = target
            sort_map[path + _USE] = target + _USE
        morphism = panproto.TheoryMorphism(
            f"{old.package}@{old.version.render()}..{new.version.render()}",
            f"{old.package}@{old.version.render()}",
            f"{new.package}@{new.version.render()}",
            sort_map,
        )
        return cls(
            package=old.package,
            old_version=old.version,
            new_version=new.version,
            renames=renames,
            removed=removed,
            added=added,
            old_paths=tuple(sorted(old_paths)),
            chain=chain.to_json(),
            morphism=morphism.to_json(),
        )

    def image(self, path: str) -> str | None:
        """Where an old symbol is in the new interface.

        Parameters
        ----------
        path : str
            An old symbol path.

        Returns
        -------
        str | None
            Its new path, or ``None`` when it was removed.
        """
        if path in self.removed:
            return None
        for rename in self.renames:
            if rename.old == path:
                return rename.new
        return path

    def is_identity(self) -> bool:
        """Whether the lens renames, removes, and adds nothing.

        Returns
        -------
        bool
            Whether dependents need no change.
        """
        return not (self.renames or self.removed or self.added)

    def apply(self, fleet: Mapping[str, tuple[Use, ...]]) -> tuple[MemberOutcome, ...]:
        """Apply the lens to the usages of every dependent at once.

        The residual chain is fused, lifted along the renaming morphism, and
        applied to each dependent's usage schema; each usage is read through
        the lens it instantiates, and the places its complement holds are
        the ones no lens reaches. With no residual change, the morphism
        alone maps every place.

        Parameters
        ----------
        fleet : Mapping[str, tuple[Use, ...]]
            Each dependent's places, by name.

        Returns
        -------
        tuple[MemberOutcome, ...]
            Each dependent's renamed and unmigratable places, by name.

        Raises
        ------
        LensError
            If a use names a symbol the old interface does not have.
        """
        known = set(self.old_paths)
        for member, uses in fleet.items():
            for use in uses:
                if use.symbol not in known:
                    raise LensError(
                        f"{member} names {use.symbol}, which {self.package} "
                        f"{self.old_version.render()} does not provide"
                    )
        chain = panproto.ProtolensChain.from_json(self.chain)
        kept_by: dict[str, set[str]] = {}
        reasons: dict[str, str] = {}
        if len(chain):
            morphism = panproto.TheoryMorphism.from_json(self.morphism)
            lifted = panproto.lift_protolens(chain.fuse(), morphism)
            protocol = panproto.get_builtin_protocol(INVENTORY_PROTOCOL)
            schemas = {
                member: _inventory([use.symbol for use in uses])
                for member, uses in fleet.items()
            }
            result = panproto.apply_to_fleet(lifted, schemas, protocol)
            for member, lens in result.applied.items():
                uses = fleet[member]
                document: dict[str, list[str]] = {}
                for use in uses:
                    document.setdefault(use.symbol, []).append(use.place)
                instance = panproto.Instance.from_json(
                    schemas[member], _ROOT, json.dumps(document, sort_keys=True)
                )
                view, _complement = lens.get(instance)
                kept = json.loads(view.to_json())
                kept_by[member] = {
                    f"{symbol}\0{place}"
                    for symbol, places in kept.items()
                    for place in places
                }
            for member, failures in result.skipped.items():
                reasons[member] = "; ".join(failures)
        outcomes: list[MemberOutcome] = []
        for member in sorted(fleet):
            renamed: list[RenamedUse] = []
            dropped: list[Unmigratable] = []
            kept_places = kept_by.get(member)
            for use in fleet[member]:
                target = self.image(use.symbol)
                if member in reasons:
                    dropped.append(Unmigratable(use=use, reason=reasons[member]))
                    continue
                survives = (
                    target is not None
                    if kept_places is None
                    else f"{use.symbol}\0{use.place}" in kept_places
                )
                if not survives or target is None:
                    dropped.append(
                        Unmigratable(
                            use=use,
                            reason=f"{use.symbol} was removed from {self.package} in "
                            f"{self.new_version.render()} and has no replacement",
                        )
                    )
                    continue
                renamed.append(RenamedUse(use=use, new=target))
            outcomes.append(
                MemberOutcome(
                    member=member, renames=tuple(renamed), unmigratable=tuple(dropped)
                )
            )
        return tuple(outcomes)

    def to_json(self) -> str:
        """The lens as the JSON document `qvr bump` emits.

        Returns
        -------
        str
            Canonical JSON.
        """
        return json.dumps(json.loads(self.model_dump_json()), sort_keys=True, indent=2)

    @classmethod
    def from_json(cls, text: str) -> DependencyLens:
        """Read an emitted lens.

        Parameters
        ----------
        text : str
            What `to_json` wrote.

        Returns
        -------
        DependencyLens
            The lens.
        """
        return cls.model_validate_json(text)


__all__ = [
    "DependencyLens",
    "INVENTORY_PROTOCOL",
    "LensError",
    "MemberOutcome",
    "Rename",
    "RenamedUse",
    "Unmigratable",
    "Use",
    "inventory_schema",
]
