"""Mixin linking: holes, their signatures, and the modules that fill them.

A package declares a *hole* with ``hole Worlds : WorldModel``: the module
path ``Worlds`` is a module of the package known only by the signature
``WorldModel``. Every module of the package imports it like any module, so
a hole is one parameter of the whole package rather than of each module
that uses it, and the package is checked once, with every hole abstract
(`quivers.dsl.modules.elaborate.ModuleSystem` gives a hole's abstract
families declarations of their own in the checking program, as it does for
a functor parameter).

*Linking* fills holes: ``link Worlds = worlds.boolean`` in a module of the
graph, or the ``links`` a caller passes to graph loading. A module that
depends on holes, directly or through the modules it imports (and through
the modules that fill those holes), is then the module applied to its
fillings, `quivers.dsl.modules.identity.AppliedModule` with one argument
per hole it needs, keyed by the hole's path. Two modules with the same
fillings are one module, so each distinct filling compiles once. A filling
may itself depend on holes, so links may be mutually recursive; the linked
program must be well founded, which `check_well_founded` decides on the
declarations: no declaration may depend on itself through declarations of
other modules.

This module holds what the graph needs before any module is checked: the
hole and link records, the syntactic interface of a hole (its signature's
items), and the identities of linked modules.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import didactic.api as dx

from quivers.dsl.modules.errors import SourceLocation, module_error, near_misses
from quivers.dsl.modules.identity import (
    AppliedModule,
    HoleModule,
    ModuleArgument,
    ModuleIdentity,
    SourceModule,
    module_display,
    parse_module_path,
)
from quivers.dsl.modules.interface import InterfaceEntry, ModuleInterface
from quivers.dsl.modules.resolve import CheckedModule
from quivers.dsl.parser._registry import _Tree
from quivers.dsl.parser.scopes import FileNames, ModuleHole, ModuleLink


class HoleDeclaration(dx.Model):
    """A ``hole`` statement of the graph, with its signature resolved.

    Attributes
    ----------
    hole : HoleModule
        The hole.
    module : ModuleIdentity
        The module whose ``hole`` statement declares it.
    signature_module : ModuleIdentity
        The module that declares the hole's signature.
    signature_name : str
        The signature's name there.
    location : SourceLocation
        The ``hole`` statement's path token.
    """

    hole: HoleModule
    module: ModuleIdentity
    signature_module: ModuleIdentity
    signature_name: str
    location: SourceLocation


class LinkDeclaration(dx.Model):
    """One filling of a hole.

    Attributes
    ----------
    hole : HoleModule
        The hole filled.
    filler : ModuleIdentity
        The module that fills it.
    location : SourceLocation
        Where the link is written (the ``link`` statement, or the caller
        that passed it).
    """

    hole: HoleModule
    filler: ModuleIdentity
    location: SourceLocation


def hole_of(path: str) -> HoleModule:
    """The hole a dotted module path names.

    Parameters
    ----------
    path : str
        The path as a ``hole`` or ``link`` statement writes it.

    Returns
    -------
    HoleModule
        The hole.

    Raises
    ------
    ValueError
        If the path is not a module path.
    """
    return HoleModule(path=parse_module_path(path))


def hole_records(names: FileNames) -> tuple[ModuleHole, ...]:
    """The ``hole`` statements of a module, at top level only.

    Parameters
    ----------
    names : FileNames
        The module's names.

    Returns
    -------
    tuple[ModuleHole, ...]
        Its ``hole`` statements.
    """
    return names.holes


def link_records(names: FileNames) -> tuple[ModuleLink, ...]:
    """The ``link`` statements of a module.

    Parameters
    ----------
    names : FileNames
        The module's names.

    Returns
    -------
    tuple[ModuleLink, ...]
        Its ``link`` statements.
    """
    return names.links


def _signature_region(names: FileNames, name: str) -> str | None:
    for region in names.regions:
        if region.kind == "signature" and region.name == name and not region.parent:
            return region.vid
    return None


def resolve_signature(
    module: ModuleIdentity,
    reference: str,
    names_of: Mapping[ModuleIdentity, FileNames],
    location: SourceLocation,
) -> tuple[ModuleIdentity, str]:
    """Find the signature a hole names, from the declaring module's text.

    A hole's signature is found before any module is checked, since the
    modules importing the hole are checked against it. ``S`` names a
    signature the module declares; ``L.S`` (or ``a.b.S``) names one that
    the module imported as ``L`` (or as ``a.b``) declares.

    Parameters
    ----------
    module : ModuleIdentity
        The module whose ``hole`` statement names the signature.
    reference : str
        The signature as written.
    names_of : Mapping[ModuleIdentity, FileNames]
        The loaded modules' names.
    location : SourceLocation
        The ``hole`` statement, for diagnostics.

    Returns
    -------
    tuple[ModuleIdentity, str]
        The declaring module and the signature's name there.

    Raises
    ------
    ModuleError
        With code ``hole-signature`` if the reference names no signature.
    """
    names = names_of[module]
    head, _, last = reference.rpartition(".")
    candidates: list[ModuleIdentity] = []
    if not head:
        candidates.append(module)
        candidates.extend(
            SourceModule(path=parse_module_path(record.path))
            for record in names.imports
            if record.items is not None
            and any(item.name == last for item in record.items)
        )
    else:
        candidates.extend(
            SourceModule(path=parse_module_path(record.path))
            for record in names.imports
            if head in (record.alias, record.path)
        )
    for candidate in candidates:
        found = names_of.get(candidate)
        if found is not None and _signature_region(found, last) is not None:
            return candidate, last
    known = [
        region.name
        for region in names.regions
        if region.kind == "signature" and not region.parent
    ]
    raise module_error(
        "hole-signature",
        f"{reference!r} names no signature a hole can have: a hole's signature is "
        "declared in the module of the `hole` statement or in a module it imports",
        location,
        suggestions=near_misses(reference, known),
    )


def hole_interface(
    hole: HoleModule,
    signature_module: ModuleIdentity,
    signature_name: str,
    names_of: Mapping[ModuleIdentity, FileNames],
    trees: Mapping[ModuleIdentity, _Tree],
    location: SourceLocation,
) -> ModuleInterface:
    """What modules importing a hole see: its signature's items.

    A signature written ``S = Base with ...`` has the items of ``Base``.

    Parameters
    ----------
    hole : HoleModule
        The hole.
    signature_module : ModuleIdentity
        The module declaring the signature.
    signature_name : str
        The signature's name.
    names_of : Mapping[ModuleIdentity, FileNames]
        The loaded modules' names.
    trees : Mapping[ModuleIdentity, _Tree]
        The loaded modules' parse trees, which hold a signature's
        definition.
    location : SourceLocation
        The ``hole`` statement, for diagnostics.

    Returns
    -------
    ModuleInterface
        One entry per item, each declared by the hole itself.

    Raises
    ------
    ModuleError
        If the signature (or one it is defined from) is not found.
    """
    seen: set[tuple[ModuleIdentity, str]] = set()
    module, name = signature_module, signature_name
    while True:
        if (module, name) in seen:
            raise module_error(
                "hole-signature",
                f"signature {name!r} is defined in terms of itself",
                location,
            )
        seen.add((module, name))
        names = names_of[module]
        vid = _signature_region(names, name)
        if vid is None:
            raise module_error(
                "hole-signature", f"no signature {name!r} in its module", location
            )
        region = names.region(vid)
        tree = trees[module]
        definition = tree.field(vid, "definition")
        base = tree.field(definition, "base") if definition is not None else None
        if base is None:
            break
        start = int(tree.consts(base)["start-byte"])
        end = int(tree.consts(base)["end-byte"])
        written = tree.source[start:end].decode("utf-8")
        module, name = resolve_signature(module, written, names_of, location)
    entries: dict[str, set[str]] = {}
    for declared in region.declarations:
        entries.setdefault(declared.name, set()).add(declared.kind)
    return ModuleInterface(
        identity=hole,
        entries=tuple(
            InterfaceEntry(
                name=item,
                origin=hole,
                origin_name=item,
                kinds=tuple(sorted(entries[item])),
            )
            for item in sorted(entries)
        ),
    )


def hole_closure(
    order: Iterable[ModuleIdentity],
    imports: Mapping[ModuleIdentity, tuple[ModuleIdentity, ...]],
    links: Mapping[HoleModule, ModuleIdentity],
) -> dict[ModuleIdentity, tuple[HoleModule, ...]]:
    """The holes each module needs, through imports and fillings.

    Parameters
    ----------
    order : Iterable[ModuleIdentity]
        Every module of the graph.
    imports : Mapping[ModuleIdentity, tuple[ModuleIdentity, ...]]
        What each module imports directly (holes included).
    links : Mapping[HoleModule, ModuleIdentity]
        The filler of each filled hole.

    Returns
    -------
    dict[ModuleIdentity, tuple[HoleModule, ...]]
        Each module's holes, sorted by path: the holes it imports, the
        holes of the modules it imports, and the holes of the fillers of
        those holes, to a fixed point (fillings may be recursive).
    """
    modules = list(order)
    needs: dict[ModuleIdentity, set[HoleModule]] = {module: set() for module in modules}
    changed = True
    while changed:
        changed = False
        for module in modules:
            found = set(needs[module])
            for target in imports.get(module, ()):
                if isinstance(target, HoleModule):
                    found.add(target)
                    filler = links.get(target)
                    if filler is not None:
                        found |= needs.get(filler, set())
                else:
                    found |= needs.get(target, set())
            if found != needs[module]:
                needs[module] = found
                changed = True
    return {
        module: tuple(sorted(holes, key=lambda hole: hole.path))
        for module, holes in needs.items()
    }


def linked_identity(
    module: ModuleIdentity,
    closure: Mapping[ModuleIdentity, tuple[HoleModule, ...]],
    links: Mapping[HoleModule, ModuleIdentity],
) -> ModuleIdentity:
    """The identity a module has in a linked program.

    Parameters
    ----------
    module : ModuleIdentity
        A module of the graph.
    closure : Mapping[ModuleIdentity, tuple[HoleModule, ...]]
        The holes each module needs (`hole_closure`).
    links : Mapping[HoleModule, ModuleIdentity]
        The fillings.

    Returns
    -------
    ModuleIdentity
        The module itself when it needs no hole; otherwise the module
        applied to the filler of each hole it needs, keyed by the hole's
        path. The fillers are named by their own source identities, so the
        identity is finite even when fillings are recursive: the whole
        program is linked by one map, and that map restricted to the holes
        the module needs is what tells two of its instances apart.
    """
    needed = closure.get(module, ())
    if not needed:
        return module
    return AppliedModule(
        functor=module,
        arguments=tuple(
            ModuleArgument(parameter=".".join(hole.path), module=links[hole])
            for hole in needed
        ),
    )


def unfilled(
    closure: Mapping[ModuleIdentity, tuple[HoleModule, ...]],
    links: Mapping[HoleModule, ModuleIdentity],
    module: ModuleIdentity,
) -> tuple[HoleModule, ...]:
    """The holes a module needs that no link fills.

    Parameters
    ----------
    closure : Mapping[ModuleIdentity, tuple[HoleModule, ...]]
        The holes each module needs.
    links : Mapping[HoleModule, ModuleIdentity]
        The fillings.
    module : ModuleIdentity
        The module.

    Returns
    -------
    tuple[HoleModule, ...]
        The unfilled holes, sorted by path.
    """
    return tuple(hole for hole in closure.get(module, ()) if hole not in links)


def describe_links(links: Mapping[HoleModule, ModuleIdentity]) -> str:
    """The fillings as people read them.

    Parameters
    ----------
    links : Mapping[HoleModule, ModuleIdentity]
        The fillings.

    Returns
    -------
    str
        ``Worlds = worlds.boolean, ...``, sorted by hole.
    """
    return ", ".join(
        f"{'.'.join(hole.path)} = {module_display(filler)}"
        for hole, filler in sorted(links.items(), key=lambda item: item[0].path)
    )


class _DeclarationNode(dx.Model):
    """One declaration of the linked program: its module and name."""

    module: ModuleIdentity
    name: str

    def render(self) -> str:
        return f"{module_display(self.module)}.{self.name}"


def check_well_founded(
    order: Iterable[ModuleIdentity],
    checked: Mapping[ModuleIdentity, CheckedModule],
    links: Mapping[HoleModule, LinkDeclaration],
    filler_interface: Mapping[ModuleIdentity, ModuleInterface],
) -> None:
    """Refuse a linked program in which a declaration depends on itself
    through declarations of other modules.

    Imports alone never form a cycle (the module graph is acyclic), but a
    filling can: ``worlds.boolean`` may use the hole ``Lexicon`` that
    ``lex.core`` fills, while ``lex.core`` uses the hole ``Worlds`` that
    ``worlds.boolean`` fills. Such mutually recursive linking is well
    founded when the declarations themselves are: every declaration of the
    linked program is defined from declarations that are defined before
    it, across modules. A declaration that reaches itself through another
    module's declaration has no such definition, and the link is refused
    with the cycle's path.

    Parameters
    ----------
    order : Iterable[ModuleIdentity]
        The graph's modules.
    checked : Mapping[ModuleIdentity, CheckedModule]
        Each module's resolutions.
    links : Mapping[HoleModule, LinkDeclaration]
        The fillings.
    filler_interface : Mapping[ModuleIdentity, ModuleInterface]
        Each filler's interface, which tells which declaration a hole's
        item is in the filler.

    Raises
    ------
    ModuleError
        With code ``link-recursion`` and the path of the cycle.
    """
    edges: dict[_DeclarationNode, list[tuple[_DeclarationNode, HoleModule | None]]] = {}
    for module in order:
        result = checked[module]
        statements: dict[int, list[str]] = {}
        for declared in result.names.declarations:
            statements.setdefault(declared.statement, []).append(declared.name)
        starts = {item.start: item.statement for item in result.names.occurrences}
        for resolution in result.resolutions:
            symbol = resolution.symbol
            if resolution.role != "reference" or symbol is None:
                continue
            statement = starts.get(resolution.start)
            if statement is None:
                continue
            through: HoleModule | None = None
            target_module = symbol.module
            target_name = symbol.name
            if isinstance(target_module, HoleModule):
                link = links.get(target_module)
                if link is None:
                    continue
                through = target_module
                entry = filler_interface[link.filler].get(symbol.name)
                if entry is None:
                    continue
                target_module, target_name = entry.origin, entry.origin_name
            elif not isinstance(target_module, SourceModule):
                continue
            target = _DeclarationNode(module=target_module, name=target_name)
            for name in statements.get(statement, ()):
                source = _DeclarationNode(module=module, name=name)
                if source != target:
                    edges.setdefault(source, []).append((target, through))
    for start in sorted(edges, key=lambda node: node.render()):
        cycle = _cycle_through(start, edges)
        if cycle is None:
            continue
        modules = {node.module for node, _ in cycle}
        if len(modules) < 2:
            continue
        holes = [hole for _, hole in cycle if hole is not None]
        location = links[holes[0]].location if holes else SourceLocation(file="<links>")
        raise module_error(
            "link-recursion",
            "the link is not well founded: "
            + " -> ".join(node.render() for node, _ in [*cycle, cycle[0]])
            + " defines a declaration in terms of itself across modules"
            + (
                " (through the holes "
                + ", ".join(sorted({".".join(hole.path) for hole in holes}))
                + ")"
                if holes
                else ""
            ),
            location,
            related=tuple(links[hole].location for hole in holes[1:]),
        )


def _cycle_through(
    start: _DeclarationNode,
    edges: Mapping[_DeclarationNode, list[tuple[_DeclarationNode, HoleModule | None]]],
) -> list[tuple[_DeclarationNode, HoleModule | None]] | None:
    """A shortest cycle from a declaration back to itself, if any.

    Each step is the declaration and the hole the edge leaving it goes
    through (``None`` for an ordinary reference).
    """
    previous: dict[_DeclarationNode, tuple[_DeclarationNode, HoleModule | None]] = {}
    frontier = [start]
    seen = {start}
    while frontier:
        following: list[_DeclarationNode] = []
        for node in frontier:
            for target, hole in edges.get(node, ()):
                if target == start:
                    path: list[tuple[_DeclarationNode, HoleModule | None]] = [
                        (node, hole)
                    ]
                    current = node
                    while current != start:
                        parent, parent_hole = previous[current]
                        path.append((parent, parent_hole))
                        current = parent
                    return list(reversed(path))
                if target not in seen:
                    seen.add(target)
                    previous[target] = (node, hole)
                    following.append(target)
        frontier = following
    return None


__all__ = [
    "HoleDeclaration",
    "check_well_founded",
    "LinkDeclaration",
    "describe_links",
    "hole_closure",
    "hole_interface",
    "hole_of",
    "hole_records",
    "link_records",
    "linked_identity",
    "resolve_signature",
    "unfilled",
]
