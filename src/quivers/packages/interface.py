"""The semantic interface of a package version.

What dependents of a package rely on is more than the names its modules
export. A `PackageInterface` lists one `InterfaceSymbol` per exported
declaration, per constructor, per sample site of an exported program, and
per data parameter of an exported program, each with:

* a *path*, how dependents spell it (``worlds.boolean.World``,
  ``worlds.boolean.model.prior``);
* an *identity* that no spelling enters: the declaration's content hash
  (`quivers.qiec.content_hash`), a constructor's family hash and ordinal, a
  site's identity (`quivers.dsl.modules.sites`), or a data parameter's
  program hash and ordinal, so a renamed symbol keeps its identity;
* *facts* dependents can observe, each a digest in which references to other
  declarations are their content hashes, so renaming a family does not
  change the type of a computation over it: the ``type`` (a computation's
  parameter and result types, a family's shape, a program's arguments), the
  ``effects`` row, a site's ``support`` (its family, plate, and axes), and a
  data parameter's ``index`` type;
* the ``body``, the declaration's whole content hash, which a change to a
  body alone moves.

`qvr bump` compares two interfaces symbol by symbol; the dependency lenses
(`quivers.packages.lenses`) map one onto the other.
"""

from __future__ import annotations

import json
from collections.abc import Iterable

import didactic.api as dx

from quivers.dsl.modules import (
    InterfaceEntry,
    ModuleIdentity,
    flat_name,
    module_display,
    site_table,
)
from quivers.packages.versions import Version
from quivers.packages.workspace import BuiltModule
from quivers.qiec.content_hash import (
    DeclarationKind,
    ModuleContent,
    ModuleHashes,
    module_hashes,
    tagged_digest,
)
from quivers.qiec.module import QiecModule
from quivers.qiec.programs import ProgramEntry
from quivers.qiec.terms import PlateAxis
from quivers.qiec.types import TypeExpr, render_static

DATA_ROLES: frozenset[str] = frozenset({"data", "observation", "index_map"})
"""Program parameter roles a dependent binds to data rather than passes."""

_HASHED_KINDS: dict[str, tuple[DeclarationKind, ...]] = {
    "computation": ("computation",),
    "program": ("entry", "program"),
    "family": ("family",),
    "effect": ("effect",),
    "instance": ("instance",),
    "handler": ("handler",),
    "index": ("index-sort",),
    "define": ("define",),
    "object": ("object",),
    "morphism": ("morphism",),
    "deduction": ("deduction",),
    "syntax": ("syntax",),
    "encoder": ("encoder",),
    "decoder": ("decoder",),
    "loss": ("loss",),
    "category": ("category",),
    "rule": ("rule",),
    "schema": ("schema",),
    "bundle": ("bundle",),
    "contraction": ("contraction",),
    "composition": ("composition",),
    "judgment": ("judgment",),
    "relation": ("relation", "relation-composition", "relation-transform"),
    "string_graph": ("string-graph",),
    "theory": ("theory",),
    "view": ("view",),
    "model": ("model",),
}
"""The core declaration kinds an interface entry's kind is hashed under."""

SIGNATURE_KINDS: frozenset[str] = frozenset({"computation", "handler", "program"})
"""Declaration kinds with a signature apart from their body: a change to the
body alone keeps their interface. Any change to a declaration of another
kind changes its shape, which dependents see."""


class InterfaceSymbol(dx.Model):
    """One thing a dependent of a package can name or rely on.

    Attributes
    ----------
    path : str
        How dependents spell it: the exposing module's path, then the
        name, then (for a site or data parameter) its label.
    kind : str
        ``family``, ``constructor``, ``computation``, ``program``, ...;
        ``site:sample``, ``site:observe``, ``site:marginal`` for a site;
        ``data:<role>`` for a data parameter.
    module : str
        The exposing module.
    origin : str
        The declaring module's path and the name there, as name resolution
        reports it (empty for a site or data parameter).
    identity : str
        The rename-stable identity.
    type : str
        The digest of its type or shape.
    effects : str
        The digest of its effect row (computations).
    support : str
        What fixes a site's support: its family, plate, and axes.
    index : str
        The digest of a data parameter's index type and axes.
    body : str
        The declaration's whole content hash.
    fitted : bool
        For a program: whether it is fit to data (it observes, or takes
        data parameters).
    display : str
        How messages show it: the declaring line, or a site's family.
    """

    path: str
    kind: str
    module: str
    identity: str
    origin: str = ""
    type: str = ""
    effects: str = ""
    support: str = ""
    index: str = ""
    body: str = ""
    fitted: bool = False
    display: str = ""


class PackageInterface(dx.Model):
    """The semantic interface of one package version.

    Attributes
    ----------
    package : str
        The package.
    version : Version
        The version.
    symbols : tuple[InterfaceSymbol, ...]
        Every symbol, by path.
    """

    package: str
    version: Version
    symbols: tuple[InterfaceSymbol, ...] = ()

    def symbol(self, path: str) -> InterfaceSymbol | None:
        """The symbol at a path.

        Parameters
        ----------
        path : str
            A symbol path.

        Returns
        -------
        InterfaceSymbol | None
            The symbol, or ``None`` when the interface has none there.
        """
        for symbol in self.symbols:
            if symbol.path == path:
                return symbol
        return None

    def to_data(self) -> dict[str, object]:
        """The interface as JSON-compatible data.

        Returns
        -------
        dict[str, object]
            The package, version, and symbols.
        """
        return {
            "package": self.package,
            "version": self.version.render(),
            "symbols": [
                json.loads(symbol.model_dump_json()) for symbol in self.symbols
            ],
        }


def _entry_flat_name(entry: InterfaceEntry, root: ModuleIdentity) -> str:
    if entry.origin == root:
        return entry.origin_name
    return flat_name(entry.origin, entry.origin_name)


def _declaration(
    hashes: ModuleHashes, kinds: tuple[DeclarationKind, ...], name: str
) -> tuple[DeclarationKind, str] | None:
    for kind in kinds:
        for declaration in hashes.declarations:
            if declaration.kind == kind and declaration.name == name:
                return kind, declaration.hash
    return None


def _program_entry(module: QiecModule, name: str) -> ProgramEntry | None:
    for entry in module.entries:
        if entry.name == name:
            return entry
    return None


def _plates(axes: tuple[PlateAxis, ...]) -> list[dict[str, str]]:
    return [{"name": axis.name, "size": render_static(axis.size)} for axis in axes]


class _ModuleSymbols:
    """The symbols one built module exposes."""

    def __init__(self, built: BuiltModule, qiec: QiecModule) -> None:
        self.built = built
        self.qiec = qiec
        self.hashes = module_hashes(qiec)
        self.content = ModuleContent(qiec)
        self.root = built.flat.root

    def symbols(self) -> Iterable[InterfaceSymbol]:
        for entry in self.built.interface.entries:
            yield from self._entry(entry)

    def _entry(self, entry: InterfaceEntry) -> Iterable[InterfaceSymbol]:
        path = f"{self.built.path}.{entry.name}"
        origin = f"{module_display(entry.origin)}.{entry.origin_name}"
        flat = _entry_flat_name(entry, self.root)
        kind = "/".join(entry.kinds) or "name"
        primary = entry.kinds[0] if entry.kinds else ""
        if primary == "constructor":
            yield self._constructor(path, flat, entry).with_(origin=origin)
            return
        found = _declaration(self.hashes, _HASHED_KINDS.get(primary, ()), flat)
        if found is None:
            # A declaration with no core form (a signature, a nested
            # module, a notation, a record) is known by its declaring line.
            digest = tagged_digest("interface-declaration", [entry.signature])
            yield InterfaceSymbol(
                path=path,
                kind=kind,
                module=self.built.path,
                origin=origin,
                identity=digest,
                type=digest,
                body=digest,
                display=entry.signature,
            )
            return
        _hashed_kind, digest = found
        if primary == "computation" or primary == "handler":
            yield self._computation(path, kind, flat, digest, entry).with_(
                origin=origin
            )
            return
        if primary == "program":
            for symbol in self._program(path, kind, flat, digest, entry):
                yield symbol if symbol.path != path else symbol.with_(origin=origin)
            return
        yield InterfaceSymbol(
            path=path,
            kind=kind,
            module=self.built.path,
            origin=origin,
            identity=digest,
            type=digest,
            body=digest,
            display=entry.signature,
        )

    def _constructor(
        self, path: str, flat: str, entry: InterfaceEntry
    ) -> InterfaceSymbol:
        for constructor in self.qiec.constructors:
            if constructor.name != flat:
                continue
            for family in self.qiec.families:
                if family.id != constructor.family:
                    continue
                family_hash = self.hashes.declaration("family", family.name).hash
                ordinal = family.constructors.index(constructor.id)
                identity = tagged_digest(
                    "interface-constructor", [family_hash, ordinal]
                )
                shape = self.content.value_hash(
                    "interface-constructor-shape",
                    (
                        constructor.telescope,
                        constructor.fields,
                        constructor.result_indices,
                    ),
                )
                return InterfaceSymbol(
                    path=path,
                    kind="constructor",
                    module=self.built.path,
                    identity=identity,
                    type=shape,
                    body=identity,
                    display=entry.signature,
                )
        # Closed index sorts keep their constructors on the sort itself.
        # Each argument to an index constructor has the enclosing sort.
        for sort in self.qiec.index_sorts:
            if flat not in sort.constructors:
                continue
            ordinal = sort.constructors.index(flat)
            sort_hash = self.hashes.declaration("index-sort", sort.name).hash
            identity = tagged_digest(
                "interface-index-constructor", [sort_hash, ordinal]
            )
            shape = tagged_digest(
                "interface-index-constructor-shape", [sort_hash, sort.arities[ordinal]]
            )
            return InterfaceSymbol(
                path=path,
                kind="constructor",
                module=self.built.path,
                identity=identity,
                type=shape,
                body=identity,
                display=entry.signature,
            )
        raise ValueError(
            f"module {self.built.path} exports the constructor {entry.name}, which "
            "its checked core does not declare"
        )

    def _computation(
        self, path: str, kind: str, flat: str, digest: str, entry: InterfaceEntry
    ) -> InterfaceSymbol:
        for computation in self.qiec.computations:
            if computation.name != flat:
                continue
            signature = self.content.value_hash(
                "interface-signature",
                (
                    computation.telescope,
                    tuple(local.type for local in computation.parameters),
                    computation.type.result,
                ),
            )
            effects = self.content.value_hash(
                "interface-effects", computation.type.effects
            )
            return InterfaceSymbol(
                path=path,
                kind=kind,
                module=self.built.path,
                identity=digest,
                type=signature,
                effects=effects,
                body=digest,
                display=entry.signature,
            )
        raise ValueError(
            f"module {self.built.path} exports the {kind} {entry.name}, which its "
            "checked core does not declare"
        )

    def _program(
        self, path: str, kind: str, flat: str, digest: str, entry: InterfaceEntry
    ) -> Iterable[InterfaceSymbol]:
        program = _program_entry(self.qiec, flat)
        if program is None:
            # A program the core records only as a structure has no entry
            # signature; its whole content is its shape.
            yield InterfaceSymbol(
                path=path,
                kind=kind,
                module=self.built.path,
                identity=digest,
                type=digest,
                body=digest,
                display=entry.signature,
            )
            return
        arguments = tuple(
            parameter.type
            for parameter in program.parameters
            if parameter.role not in DATA_ROLES
        )
        computation = next(
            (item for item in self.qiec.computations if item.id == program.computation),
            None,
        )
        result = () if computation is None else (computation.type.result,)
        signature = self.content.value_hash(
            "interface-program", (program.telescope, arguments, result)
        )
        effects = (
            ""
            if computation is None
            else self.content.value_hash("interface-effects", computation.type.effects)
        )
        fitted = any(
            parameter.role in DATA_ROLES for parameter in program.parameters
        ) or any(site.kind == "observe" for site in program.sites)
        body = tagged_digest(
            "interface-program-body",
            [digest, "" if computation is None else self._body(computation.name)],
        )
        yield InterfaceSymbol(
            path=path,
            kind=kind,
            module=self.built.path,
            identity=digest,
            type=signature,
            effects=effects,
            body=body,
            fitted=fitted,
            display=entry.signature,
        )
        table = site_table(self.qiec, flat, root=module_display(self.root))
        data = {
            parameter.name: parameter
            for parameter in program.parameters
            if parameter.role in DATA_ROLES
        }
        observed: set[str] = set()
        for site, record in zip(program.sites, table.sites, strict=False):
            support = json.dumps(
                {
                    "family": site.family,
                    "batch": _plates(site.batch),
                    "event": _plates(site.event),
                },
                sort_keys=True,
            )
            # An observed site is read from the data parameter of its name,
            # so the site carries that parameter's index type too.
            observation = data.get(site.name) if site.kind == "observe" else None
            if observation is not None:
                observed.add(site.name)
            yield InterfaceSymbol(
                path=f"{path}.{site.name}",
                kind=f"site:{site.kind}",
                module=self.built.path,
                identity=record.identity,
                support=support,
                index=""
                if observation is None
                else self._index(observation.type, observation.axes),
                body=record.identity,
                display=f"{site.kind} {site.name} ~ {site.family}",
            )
        for ordinal, parameter in enumerate(program.parameters):
            if parameter.role not in DATA_ROLES or parameter.name in observed:
                continue
            identity = tagged_digest("interface-data", [digest, ordinal])
            yield InterfaceSymbol(
                path=f"{path}.{parameter.name}",
                kind=f"data:{parameter.role}",
                module=self.built.path,
                identity=identity,
                index=self._index(parameter.type, parameter.axes),
                body=identity,
                display=f"{parameter.role} {parameter.name} over "
                + (", ".join(parameter.axes) or "no axes"),
            )

    def _index(self, type_: TypeExpr, axes: tuple[str, ...]) -> str:
        return self.content.value_hash("interface-data-index", (type_, axes))

    def _body(self, name: str) -> str:
        for declaration in self.hashes.declarations:
            if declaration.kind == "computation" and declaration.name == name:
                return declaration.hash
        return ""


def _declared_only(built: BuiltModule) -> Iterable[InterfaceSymbol]:
    """The symbols of a module with no core: each known by its declaring line."""
    for entry in built.interface.entries:
        digest = tagged_digest("interface-declaration", [entry.signature])
        yield InterfaceSymbol(
            path=f"{built.path}.{entry.name}",
            kind="/".join(entry.kinds) or "name",
            module=built.path,
            origin=f"{module_display(entry.origin)}.{entry.origin_name}",
            identity=digest,
            type=digest,
            body=digest,
            display=entry.signature,
        )


def package_interface(
    package: str, version: Version, modules: Iterable[BuiltModule]
) -> PackageInterface:
    """The semantic interface of a package's exposed modules.

    Parameters
    ----------
    package : str
        The package's name.
    version : Version
        Its version.
    modules : Iterable[BuiltModule]
        Its exposed modules, checked.

    Returns
    -------
    PackageInterface
        Every symbol of every module, by path.
    """
    symbols: list[InterfaceSymbol] = []
    for built in modules:
        if built.qiec is None:
            symbols.extend(_declared_only(built))
            continue
        symbols.extend(_ModuleSymbols(built, built.qiec).symbols())
    return PackageInterface(
        package=package,
        version=version,
        symbols=tuple(sorted(symbols, key=lambda symbol: symbol.path)),
    )


__all__ = [
    "DATA_ROLES",
    "InterfaceSymbol",
    "PackageInterface",
    "SIGNATURE_KINDS",
    "package_interface",
]
