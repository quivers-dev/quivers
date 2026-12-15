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

The lens between two versions of one package (`DependencyLens.between`) is
the special case of a lens built from a relation between two
[coproducts](https://ncatlab.org/nlab/show/coproduct) of interfaces
(`DependencyLens.from_relation`): each side is a family of package
interfaces whose symbol paths, which start with their package's name, are
disjoint, and the relation pairs old paths with their images. A derivation
between packages (`quivers.packages.derivation_lens`) yields such a relation.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence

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

    Its message says what failed.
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


def _summand_paths(side: str, interfaces: Sequence[PackageInterface]) -> list[str]:
    """Every symbol path of a coproduct, refusing summands whose paths meet."""
    packages = [interface.package for interface in interfaces]
    for package in packages:
        if packages.count(package) > 1:
            raise LensError(
                f"the {side} side names {package} twice; a lens relates one "
                "release of each package"
            )
    owner: dict[str, str] = {}
    for interface in interfaces:
        for symbol in interface.symbols:
            previous = owner.setdefault(symbol.path, interface.package)
            if previous != interface.package:
                raise LensError(
                    f"the {side} interfaces of {previous} and {interface.package} "
                    f"both have {symbol.path}; a coproduct of interfaces needs "
                    "disjoint symbol paths"
                )
    return list(owner)


def _side_name(interfaces: Sequence[PackageInterface]) -> str:
    return ", ".join(
        f"{interface.package}@{interface.version.render()}" for interface in interfaces
    )


def _side_version(interfaces: Sequence[PackageInterface]) -> Version | None:
    """A side's version: its release's, when the side is one release."""
    if len(interfaces) == 1:
        return interfaces[0].version
    return None


_ADDED = "#added"
"""Marks a new path that spells an old path with no image: it is not that
old symbol, so the residual chain must add it rather than keep it."""


class DependencyLens(dx.Model):
    """The lens from one family of package interfaces to another.

    For a version change of one package (`between`) each side is one
    interface; for a derivation (`from_relation`) each side is a coproduct
    of interfaces, and ``package`` is a label naming both sides.

    Attributes
    ----------
    package : str
        The package, or the label of a lens between coproducts.
    old_version, new_version : Version | None
        The versions, when each side is one release; ``None`` for a side
        that is a coproduct of several releases.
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
    old_version: Version | None = None
    new_version: Version | None = None
    renames: tuple[Rename, ...] = ()
    removed: tuple[str, ...] = ()
    added: tuple[str, ...] = ()
    old_paths: tuple[str, ...] = ()
    chain: str = ""
    morphism: str = ""

    @classmethod
    def between(cls, old: PackageInterface, new: PackageInterface) -> DependencyLens:
        """The lens from an old interface to a new one.

        It is `from_relation` over the one-summand coproducts, whose
        relation keeps every path both interfaces have and pairs each
        rename (a removed symbol whose kind and identity exactly one added
        symbol shares) with its new path.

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
        renames, _removed, _added = _renames(old, new)
        new_paths = {symbol.path for symbol in new.symbols}
        pairs = [
            (symbol.path, symbol.path)
            for symbol in old.symbols
            if symbol.path in new_paths
        ]
        pairs.extend((rename.old, rename.new) for rename in renames)
        return cls.from_relation(
            (old,),
            (new,),
            pairs,
            f"{old.package}@{old.version.render()}..{new.version.render()}",
            package=old.package,
        )

    @classmethod
    def from_relation(
        cls,
        old: Sequence[PackageInterface],
        new: Sequence[PackageInterface],
        pairs: Iterable[tuple[str, str]],
        label: str,
        *,
        package: str = "",
    ) -> DependencyLens:
        """The lens of a relation between two coproducts of interfaces.

        A pair ``(s, t)`` says the old symbol at path ``s`` is the new
        symbol at path ``t``. The relation must be a partial function: an
        old symbol has at most one image. Several old symbols may share an
        image (a merge). ``renames`` are the pairs whose paths differ,
        ``removed`` the old paths with no image, and ``added`` the new
        paths that are no old symbol's image; the residual chain and the
        renaming morphism are built from them as for a version change.

        Parameters
        ----------
        old, new : Sequence[PackageInterface]
            The summands of each side; their symbol paths must be disjoint
            (each starts with its package's name) and each package appears
            once.
        pairs : Iterable[tuple[str, str]]
            The relation, as (old path, new path) pairs.
        label : str
            The name of the lens's morphism, e.g.
            ``response_models@0.1.0..eeg, meg``.
        package : str
            What the lens reports as its package; defaults to ``label``.

        Returns
        -------
        DependencyLens
            The lens.

        Raises
        ------
        LensError
            If a summand repeats a path or a package, a pair names a path
            its side does not have, an old path has two images, or panproto
            cannot derive the residual chain.
        """
        if not old or not new:
            raise LensError(f"the lens {label} needs at least one interface per side")
        old_paths = _summand_paths("old", old)
        new_paths = _summand_paths("new", new)
        old_known = set(old_paths)
        new_known = set(new_paths)
        kinds = {symbol.path: symbol.kind for side in old for symbol in side.symbols}
        image: dict[str, str] = {}
        for source, target in pairs:
            if source not in old_known:
                raise LensError(
                    f"the lens {label} relates {source}, which no old interface has"
                )
            if target not in new_known:
                raise LensError(
                    f"the lens {label} relates {source} to {target}, which no new "
                    "interface has"
                )
            previous = image.get(source)
            if previous is not None and previous != target:
                raise LensError(
                    f"the lens {label} relates {source} to both {previous} and "
                    f"{target}; a lens gives each old symbol one image"
                )
            image[source] = target
        renames = tuple(
            sorted(
                (
                    Rename(old=source, new=target, kind=kinds[source])
                    for source, target in image.items()
                    if source != target
                ),
                key=lambda rename: rename.old,
            )
        )
        removed = tuple(sorted(path for path in old_paths if path not in image))
        images = set(image.values())
        added = tuple(sorted(path for path in new_paths if path not in images))
        # The new side spelled in old names: every old symbol with an image
        # keeps its old name; an added path that happens to spell an old
        # path is marked, since it is not that symbol.
        new_in_old = list(image)
        new_in_old.extend(
            path + _ADDED if path in old_known else path for path in added
        )
        try:
            chain = panproto.diff_to_protolens(
                _inventory(old_paths), _inventory(new_in_old)
            )
        except panproto.LensError as error:
            raise LensError(
                f"panproto cannot derive the interface chain of {label}: {error}"
            ) from error
        sort_map = {_ROOT: _ROOT}
        for source, target in image.items():
            sort_map[source] = target
            sort_map[source + _USE] = target + _USE
        morphism = panproto.TheoryMorphism(
            label, _side_name(old), _side_name(new), sort_map
        )
        return cls(
            package=package or label,
            old_version=_side_version(old),
            new_version=_side_version(new),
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

    def _old_side(self) -> str:
        if self.old_version is None:
            return f"the source of {self.package}"
        return f"{self.package} {self.old_version.render()}"

    def _new_side(self) -> str:
        if self.new_version is None:
            return f"by {self.package}"
        return f"from {self.package} in {self.new_version.render()}"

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
                        f"{member} names {use.symbol}, which {self._old_side()} "
                        "does not provide"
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
                            reason=f"{use.symbol} was removed {self._new_side()} "
                            "and has no replacement",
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
