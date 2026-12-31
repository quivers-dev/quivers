"""The semantic interface of a package version.

What dependents of a package rely on is more than the names its modules
export. A `PackageInterface` lists one `InterfaceSymbol` per exported
declaration, per export of an exported module (at any depth, so the members
of ``module Classic = Scale(Fast)`` are ``...Classic.rates``), per
constructor, per sample site of an exported program, and per data parameter
of an exported program, each with:

* a *path*, how dependents spell it (``worlds.boolean.World``,
  ``worlds.boolean.model.prior``);
* an *identity* that no spelling enters: the declaration's content hash
  (`quivers.qiec.content_hash`), a constructor's family hash and ordinal, a
  site's identity (`quivers.dsl.modules.sites`), or a data parameter's
  program hash and ordinal, so a renamed symbol keeps its identity;
* *facts* dependents can observe, each a digest in which references to other
  declarations are their content hashes, so renaming a family does not
  change the type of a computation over it: the ``type`` (a computation's
  parameter and result types, a handler's effect, clauses, and types, a
  family's shape, a program's arguments), the ``effects`` row, a site's ``support`` (its family, plate, and axes), and a
  data parameter's ``index`` type;
* the ``body``, the declaration's whole content hash, which a change to a
  body alone moves.

A declaration the checked core does not keep (a record, a signature, a
nested module, a notation, a pattern synonym, a deduction signature, a
``meta`` definition, a theory or semiring the core does not lower) is
identified by its *resolved syntax*: the syntax tree of its declaring
statements, with positions, layout, and comments dropped, its own name
dropped, each local binder replaced by the ordinal of its first binding,
and each reference to another declaration replaced by that declaration's
identity (its content hash, or recursively its resolved syntax). Import
aliases, module paths, and the declaration's name therefore never enter,
so moving such a declaration to another module or package keeps its
identity, while a change to anything it says or refers to changes it.
A name its statement declares after another, as a family's statement
declares its constructors, is identified by the first name's identity and
its ordinal in the statement.

`qvr bump` compares two interfaces symbol by symbol; the dependency lenses
(`quivers.packages.lenses`) map one onto the other.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping

import didactic.api as dx

from quivers.dsl.loading import lower_flat_to_qiec
from quivers.dsl.modules import (
    AppliedModule,
    HoleModule,
    InterfaceEntry,
    ModuleGraph,
    ModuleIdentity,
    NestedModule,
    ParameterModule,
    SealedModule,
    SourceModule,
    flat_name,
    module_display,
    site_table,
)
from quivers.dsl.modules.elaborate import ModuleSystem, RegionRef
from quivers.dsl.modules.resolve import Resolution as NameResolution
from quivers.dsl.parser.scopes import CONSTRUCTOR_KINDS, Declared, Occurrence, Region
from quivers.dsl.semirings import STANDARD_MODULE
from quivers.packages.versions import Version
from quivers.packages.workspace import BuiltModule
from quivers.qiec.content_hash import (
    CoreJson,
    DeclarationKind,
    ModuleContent,
    ModuleHashes,
    module_hashes,
    tagged_digest,
)
from quivers.qiec.kinds import INT_SORT, NAT, TEXT, UserIndexSort
from quivers.qiec.module import QiecModule
from quivers.qiec.programs import ProgramEntry
from quivers.qiec.terms import PlateAxis
from quivers.qiec.types import TypeExpr, render_static

DATA_ROLES: frozenset[str] = frozenset({"data", "observation", "index_map"})
"""Program parameter roles a dependent binds to data rather than passes."""

_HASHED_KINDS: dict[str, tuple[DeclarationKind, ...]] = {
    "computation": ("computation",),
    "distribution": ("distribution",),
    "bijector": ("bijector",),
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
    "semiring": ("semiring",),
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


def index_constructor_shape(sort: UserIndexSort, sort_hash: str, name: str) -> str:
    """Digest the field layout of a closed index sort's constructor.

    Each field of an index constructor ranges over the enclosing sort or,
    for a natural-number, string or integer field, over that sort. A sort
    with only recursive fields digests the constructor's arity alone.

    Parameters
    ----------
    sort : UserIndexSort
        The sort declaring the constructor.
    sort_hash : str
        The content hash of the sort's declaration.
    name : str
        The constructor's name.

    Returns
    -------
    str
        The digest of the sort, the arity, the positions of any
        natural-number, string and integer fields, and, for a sort
        with binders, how many variables each argument binds and whether
        the constructor's terms are variables, and, for a sort with
        reference fields, the positions of the constructor's.

    Raises
    ------
    ValueError
        If the sort has no constructor of that name.
    """
    arity = sort.constructor_arity(name)
    layout: list[CoreJson] = [sort_hash, arity]
    fields = sort.argument_sorts(name, arity)
    if sort.nat_fields or sort.text_fields:
        layout.append([index for index, field in enumerate(fields) if field == NAT])
    if sort.text_fields:
        layout.append([index for index, field in enumerate(fields) if field == TEXT])
    if sort.int_fields:
        layout.append(
            ["int", [index for index, field in enumerate(fields) if field == INT_SORT]]
        )
    if sort.binding_fields or sort.variable_constructors:
        layout.append([list(scope) for scope in sort.binds(name)])
        layout.append(sort.variable_space(name))
    if sort.reference_fields:
        constructor = sort.constructors.index(name)
        layout.append(
            [
                [index, space]
                for owner, index, space in sort.reference_fields
                if owner == constructor
            ]
        )
    return tagged_digest("interface-index-constructor-shape", layout)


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
        The digest of its effect row (a computation's), or of the effects
        its clauses introduce (a handler's).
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


class InterfaceError(ValueError):
    """An interface that cannot be computed.

    Its message names the declaration and what is missing.
    """


def _constructor_identity(
    qiec: QiecModule, hashes: ModuleHashes, flat: str
) -> str | None:
    """The rename-stable identity of a constructor, by its flat name.

    Parameters
    ----------
    qiec : QiecModule
        A checked core.
    hashes : ModuleHashes
        Its declarations' hashes.
    flat : str
        The constructor's flat name.

    Returns
    -------
    str | None
        The hash of its family (or index sort) with its ordinal, or ``None``
        when the core declares no such constructor.
    """
    for constructor in qiec.constructors:
        if constructor.name != flat:
            continue
        for family in qiec.families:
            if family.id == constructor.family:
                family_hash = hashes.declaration("family", family.name).hash
                ordinal = family.constructors.index(constructor.id)
                return tagged_digest("interface-constructor", [family_hash, ordinal])
    for sort in qiec.index_sorts:
        if flat in sort.constructors:
            ordinal = sort.constructors.index(flat)
            sort_hash = hashes.declaration("index-sort", sort.name).hash
            return tagged_digest("interface-index-constructor", [sort_hash, ordinal])
    return None


def _core_identity(
    qiec: QiecModule, hashes: ModuleHashes, flat: str, kinds: tuple[str, ...]
) -> str | None:
    """The identity a checked core gives a declaration, if it keeps one.

    Parameters
    ----------
    qiec : QiecModule
        A checked core.
    hashes : ModuleHashes
        Its declarations' hashes.
    flat : str
        The declaration's flat name in that core.
    kinds : tuple[str, ...]
        Its declaration kinds, as name resolution reports them.

    Returns
    -------
    str | None
        Its content hash (a constructor's family hash and ordinal), or
        ``None`` when the core does not keep it.
    """
    primary = kinds[0] if kinds else ""
    if primary in CONSTRUCTOR_KINDS:
        return _constructor_identity(qiec, hashes, flat)
    found = _declaration(hashes, _HASHED_KINDS.get(primary, ()), flat)
    return None if found is None else found[1]


def _source_root(identity: ModuleIdentity) -> SourceModule | None:
    """The source module a module identity is declared in, if any."""
    while isinstance(identity, NestedModule):
        identity = identity.parent
    return identity if isinstance(identity, SourceModule) else None


class _File:
    """What one loaded file says about its names, indexed by token span."""

    def __init__(
        self, graph: ModuleGraph, system: ModuleSystem, identity: ModuleIdentity
    ) -> None:
        loaded = graph.loaded.get(identity)
        if loaded is None:
            raise InterfaceError(
                f"module {module_display(identity)} is not in the graph of "
                f"{module_display(graph.root)}"
            )
        self.identity = identity
        self.tree = loaded.tree
        self.names = loaded.names
        resolutions: list[NameResolution] = list(graph.checked[identity].resolutions)
        for region in loaded.names.regions:
            resolutions.extend(
                system.checked(RegionRef(file=identity, vid=region.vid)).resolutions
            )
        self.resolutions: dict[tuple[int, int], NameResolution] = {}
        for resolution in resolutions:
            self.resolutions.setdefault((resolution.start, resolution.end), resolution)
        self.occurrences: dict[tuple[int, int], Occurrence] = {
            (occurrence.start, occurrence.end): occurrence
            for occurrence in (*loaded.names.occurrences, *loaded.names.nested)
        }
        parents = {edge.tgt for edges in self.tree.children.values() for edge in edges}
        roots = [vid for vid in self.tree.vertices if vid not in parents]
        if len(roots) != 1:
            raise InterfaceError(
                f"module {module_display(identity)} has no single syntax tree root"
            )
        self.root = roots[0]

    def span(self, vid: str) -> tuple[int, int]:
        constants = self.tree.consts(vid)
        return int(constants.get("start-byte", "-1")), int(
            constants.get("end-byte", "-1")
        )

    def region(self, vid: str) -> Region:
        for region in self.names.regions:
            if region.vid == vid:
                return region
        raise InterfaceError(f"no region {vid} in {module_display(self.identity)}")


class _Declaring:
    """Where a name is declared.

    Parameters
    ----------
    file : _File
        The file.
    scope : tuple[Declared, ...]
        Every declaration of the module's body.
    statements : tuple[str, ...]
        The statements that declare the name.
    own : frozenset[tuple[int, int]]
        The byte spans of the tokens that declare it.
    """

    def __init__(
        self,
        file: _File,
        scope: tuple[Declared, ...],
        statements: tuple[str, ...],
        own: frozenset[tuple[int, int]],
    ) -> None:
        self.file = file
        self.scope = scope
        self.statements = statements
        self.own = own


_WRAPPERS = frozenset({"exported_decl"})
"""Statement wrappers that say who may see a declaration, not what it is."""


class _OpenIdentity:
    """An identity that refers to declarations whose encoding encloses it.

    Such an identity holds wherever the walk would repeat its encoding: each
    enclosing declaration it refers to is as many levels up, no other
    declaration it encoded encloses it, and none it encoded openly has been
    given an identity of its own since.

    Parameters
    ----------
    digest : str
        The identity.
    distances : dict[tuple[str, str], int]
        How many levels up each enclosing declaration it refers to is.
    entered : frozenset[tuple[str, str]]
        The declarations its encoding read, itself included.
    opened : frozenset[tuple[str, str]]
        Those of them whose own identities were open there.
    """

    def __init__(
        self,
        digest: str,
        distances: dict[tuple[str, str], int],
        entered: frozenset[tuple[str, str]],
        opened: frozenset[tuple[str, str]],
    ) -> None:
        self.digest = digest
        self.distances = distances
        self.entered = entered
        self.opened = opened

    def holds(
        self, active: list[tuple[str, str]], done: Mapping[tuple[str, str], str]
    ) -> bool:
        """Whether encoding the declaration again would give this identity.

        Parameters
        ----------
        active : list[tuple[str, str]]
            The declarations being encoded, outermost first.
        done : Mapping[tuple[str, str], str]
            The identities that hold everywhere.

        Returns
        -------
        bool
            Whether the declaration has this identity below ``active``.
        """
        depth = len(active)
        return (
            all(
                distance <= depth and active[depth - distance] == key
                for key, distance in self.distances.items()
            )
            and self.entered.isdisjoint(active)
            and self.opened.isdisjoint(done)
        )


class _Walk:
    """What the encoding of one declaration has read so far.

    Parameters
    ----------
    key : tuple[str, str]
        The module and name of the declaration being encoded.

    Attributes
    ----------
    reached : dict[tuple[str, str], int]
        The position, among the declarations being encoded, of each one
        referred to.
    entered : set[tuple[str, str]]
        The declarations read.
    opened : set[tuple[str, str]]
        Those of them whose own identities are open.
    """

    def __init__(self, key: tuple[str, str]) -> None:
        self.reached: dict[tuple[str, str], int] = {}
        self.entered: set[tuple[str, str]] = {key}
        self.opened: set[tuple[str, str]] = {key}


class SyntaxIdentities:
    """Identities of declarations by their resolved syntax.

    See the module docstring: the syntax tree of a declaration's declaring
    statements, with its own name, positions, layout, and comments dropped,
    local binders as ordinals, and references as the identities of what
    they refer to. A reference to a declaration the checked core keeps is
    its content hash; any other reference is the referent's resolved
    syntax identity, computed the same way, so a cycle of references is
    closed by the depth of the declaration it returns to.

    Parameters
    ----------
    built : BuiltModule
        The exposing module, whose core is read first.
    load : Callable[[str], ModuleGraph]
        The module graph of a module path in the same build.
    build : Callable[[str], BuiltModule]
        The checked module of a module path in the same build.
    """

    def __init__(
        self,
        built: BuiltModule,
        load: Callable[[str], ModuleGraph],
        build: Callable[[str], BuiltModule],
    ) -> None:
        self.built = built
        self._load = load
        self._build = build
        self._graph: ModuleGraph | None = None
        self._system: ModuleSystem | None = None
        self._files: dict[str, _File] = {}
        self._cores: dict[str, tuple[QiecModule, ModuleHashes] | None] = {}
        self._done: dict[tuple[str, str], str] = {}
        self._open: dict[tuple[str, str], list[_OpenIdentity]] = {}
        self._active: list[tuple[str, str]] = []
        self._walks: list[_Walk] = []

    # -- sources --------------------------------------------------------------

    def _graph_of(self) -> tuple[ModuleGraph, ModuleSystem]:
        if self._graph is None or self._system is None:
            self._graph = self._load(self.built.path)
            self._system = ModuleSystem(self._graph)
        return self._graph, self._system

    def _file(self, identity: ModuleIdentity) -> _File:
        key = module_display(identity)
        found = self._files.get(key)
        if found is None:
            graph, system = self._graph_of()
            found = _File(graph, system, identity)
            self._files[key] = found
        return found

    def _core_of(self, built: BuiltModule) -> tuple[QiecModule, ModuleHashes] | None:
        if built.path not in self._cores:
            self._cores[built.path] = (
                None if built.qiec is None else (built.qiec, module_hashes(built.qiec))
            )
        return self._cores[built.path]

    def _core(
        self, module: ModuleIdentity, name: str, kinds: tuple[str, ...]
    ) -> str | None:
        """The content hash of a declaration its module's core keeps."""
        core = self._core_of(self.built)
        qualified = flat_name(module, name)
        if core is not None:
            flat = name if module == self.built.flat.root else qualified
            identity = _core_identity(core[0], core[1], flat, kinds)
            if identity is not None:
                return identity

        source = _source_root(module)
        if source is None or module_display(source) == self.built.path:
            return None
        path = module_display(source)
        if source == STANDARD_MODULE:
            # The semiring laws identify std.semiring:Semiring nominally.
            # Building std.semiring as a root strips that qualification.
            # A module exporting only a functor can have no execution core,
            # even though its checked imports have QIEC declarations.
            if path not in self._cores:
                imported = lower_flat_to_qiec(
                    self.built.flat, module_name=self.built.path
                )
                self._cores[path] = (imported, module_hashes(imported))
            core = self._cores[path]
            flat = qualified
        else:
            built = self._build(path)
            core = self._core_of(built)
            flat = name if module == built.flat.root else qualified
        return None if core is None else _core_identity(core[0], core[1], flat, kinds)

    # -- identities -----------------------------------------------------------

    def identity(self, module: ModuleIdentity, name: str) -> str:
        """The resolved-syntax identity of a declaration.

        Parameters
        ----------
        module : ModuleIdentity
            The declaring module (a source module or a nested module).
        name : str
            The declaration's name there.

        Returns
        -------
        str
            The digest of its resolved syntax.

        Raises
        ------
        InterfaceError
            If the declaration's statements cannot be found.
        """
        key = (module_display(module), name)
        cached = self._done.get(key)
        if cached is not None:
            if self._walks:
                self._walks[-1].entered.add(key)
            return cached
        owned = self._owned(module, name)
        if owned is not None:
            return tagged_digest("interface-declaration-syntax", owned)
        for known in self._open.get(key, ()):
            if known.holds(self._active, self._done):
                self._read_open(known)
                return known.digest
        depth = len(self._active)
        walk = _Walk(key)
        self._active.append(key)
        self._walks.append(walk)
        try:
            form = self._declaration_form(module, name)
        finally:
            self._active.pop()
            self._walks.pop()
        digest = tagged_digest("interface-declaration-syntax", form)
        distances = {
            enclosing: depth - position
            for enclosing, position in walk.reached.items()
            if position < depth
        }
        if not distances:
            # It refers to no declaration still being encoded, so its
            # identity does not depend on where the walk entered.
            self._done[key] = digest
            if self._walks:
                self._walks[-1].entered.add(key)
            return digest
        known = _OpenIdentity(
            digest, distances, frozenset(walk.entered), frozenset(walk.opened)
        )
        self._open.setdefault(key, []).append(known)
        self._read_open(known)
        return digest

    def _read_open(self, known: _OpenIdentity) -> None:
        """Record that the innermost encoding read an open identity.

        Parameters
        ----------
        known : _OpenIdentity
            The identity, which holds below the declarations being encoded.
        """
        walk, depth = self._walks[-1], len(self._active)
        walk.reached.update(
            (key, depth - distance) for key, distance in known.distances.items()
        )
        walk.entered |= known.entered
        walk.opened |= known.opened

    def member(self, module: ModuleIdentity, name: str, kinds: tuple[str, ...]) -> str:
        """The identity of a declaration the exposing core does not keep.

        A declaration of a source or nested module is known by its resolved
        syntax. A member of any other module (an application, a sealing) is
        known by what that module is made of and the member's name there,
        so equal applications give equal identities and a change to the
        functor or to an argument changes them.

        Parameters
        ----------
        module : ModuleIdentity
            The declaring module.
        name : str
            The declaration's name there.
        kinds : tuple[str, ...]
            Its declaration kinds, as name resolution reports them.

        Returns
        -------
        str
            The digest.

        Raises
        ------
        InterfaceError
            If a declaration's statements, or a module's content, cannot be
            found.
        """
        if isinstance(module, SourceModule | NestedModule):
            return self.identity(module, name)
        return tagged_digest(
            "interface-member-syntax", self._reference(module, name, kinds)
        )

    def members(self, module: ModuleIdentity, name: str) -> tuple[InterfaceEntry, ...]:
        """The exports of a module a module declares, as its importers see them.

        Parameters
        ----------
        module : ModuleIdentity
            The declaring module.
        name : str
            The nested module's name there.

        Returns
        -------
        tuple[InterfaceEntry, ...]
            The entries of a structure or a sealed module, each with the
            module it is instantiated in as its origin; none for a functor,
            whose members cannot be named until it is applied.
        """
        _graph, system = self._graph_of()
        value = system.value(NestedModule(parent=module, name=name))
        if value.form not in ("structure", "sealed"):
            return ()
        return value.interface.entries

    def _reference(
        self, module: ModuleIdentity, name: str, kinds: tuple[str, ...]
    ) -> CoreJson:
        key = (module_display(module), name)
        if key in self._active:
            index = self._active.index(key)
            self._walks[-1].reached[key] = index
            return ["recursive", len(self._active) - 1 - index]
        core = self._core(module, name, kinds)
        if core is not None:
            return ["core", core]
        if isinstance(module, SourceModule | NestedModule):
            return ["declaration", self.identity(module, name)]
        return ["member", self._module_form(module), name]

    def _module_form(self, identity: ModuleIdentity) -> CoreJson:
        """A module as what it contains, never as how it is spelled."""
        if isinstance(identity, SourceModule):
            graph, _system = self._graph_of()
            checked = graph.checked.get(identity)
            if checked is None:
                raise InterfaceError(
                    f"module {module_display(identity)} is not in the graph of "
                    f"{module_display(graph.root)}"
                )
            return [
                "module",
                [
                    [
                        entry.name,
                        list(entry.kinds),
                        self._reference(entry.origin, entry.origin_name, entry.kinds),
                    ]
                    for entry in checked.interface.entries
                ],
            ]
        if isinstance(identity, NestedModule):
            return ["nested", self._reference(identity.parent, identity.name, ())]
        if isinstance(identity, ParameterModule):
            return ["parameter", self._module_form(identity.functor), identity.name]
        if isinstance(identity, HoleModule):
            # A hole is a package's named slot: linking fills it by its path.
            return ["hole", list(identity.path)]
        if isinstance(identity, AppliedModule):
            return [
                "applied",
                self._module_form(identity.functor),
                [
                    [argument.parameter, self._module_form(argument.module)]
                    for argument in identity.arguments
                ],
                bool(identity.instance),
            ]
        if isinstance(identity, SealedModule):
            module, _, name = identity.signature.rpartition(".")
            graph, _system = self._graph_of()
            for candidate in graph.loaded:
                if module_display(candidate) == module:
                    return [
                        "sealed",
                        self._module_form(identity.module),
                        self._reference(candidate, name, ("signature",)),
                    ]
            raise InterfaceError(
                f"the signature {identity.signature} sealing "
                f"{module_display(identity.module)} is not in the graph"
            )
        raise InterfaceError(
            f"no content form for module identity {type(identity).__name__}"
        )

    # -- syntax ---------------------------------------------------------------

    def _owned(self, module: ModuleIdentity, name: str) -> CoreJson | None:
        """A name another declaration's statement declares, as its place there.

        A family's statement declares its constructors after it. Such a name
        is what the statement's first name is and its ordinal among the
        statement's names, as the core identifies a constructor by its
        family and ordinal, so the statement is encoded once for all of
        them.

        Parameters
        ----------
        module : ModuleIdentity
            A module with the name.
        name : str
            The name there.

        Returns
        -------
        CoreJson | None
            The form, or None for the first name of a statement, a name
            several statements declare, or an item of a module with no body
            of statements.

        Raises
        ------
        InterfaceError
            If no statement declares the name, or the first name's
            declaration cannot be found.
        """
        declaring = self._declaring(module, name)
        declared = self._statements(declaring, name)
        if declared is None or len(declared.statements) != 1:
            return None
        start, end = declared.file.span(declared.statements[0])
        together = sorted(
            (item for item in declared.scope if start <= item.start < end),
            key=lambda item: item.start,
        )
        first = together[0]
        if first.name == name:
            return None
        names = tuple(dict.fromkeys(item.name for item in together))
        return [
            "declared-with",
            self._reference(declaring, first.name, (first.kind,)),
            names.index(name),
        ]

    def _declaring(self, module: ModuleIdentity, name: str) -> ModuleIdentity:
        """The module whose own text declares an item of a module.

        A signature includes the items of others without repeating their
        declarations. Such an item is resolved in the same scope the
        checker used, to the module that declares it.

        Parameters
        ----------
        module : ModuleIdentity
            A module with the item.
        name : str
            The item's name.

        Returns
        -------
        ModuleIdentity
            The declaring module; ``module`` itself for an item it does not
            include.
        """
        if not isinstance(module, NestedModule):
            return module
        found = self._region(module)
        if found is None:
            return module
        file, region = found
        if region.kind != "signature" or any(
            item.name == name and item.region == region.vid
            for item in file.names.nested_declarations
        ):
            return module
        _graph, system = self._graph_of()
        member = system.signature(module).item(name)
        if member is None or member.origin is None or member.origin == module:
            return module
        return self._declaring(member.origin, name)

    def _statements(self, module: ModuleIdentity, name: str) -> _Declaring | None:
        """The statements that declare a name.

        Parameters
        ----------
        module : ModuleIdentity
            The module whose own text declares it.
        name : str
            The declaration's name there.

        Returns
        -------
        _Declaring | None
            Where the name is declared, or None when the module has no body
            of statements.

        Raises
        ------
        InterfaceError
            If the module's body has no statement declaring the name.
        """
        if isinstance(module, SourceModule):
            file = self._file(module)
            declarations: tuple[Declared, ...] = file.names.declarations
            containers = tuple(
                vid
                for vid in file.tree.positional(file.root)
                if "comment" not in file.tree.kind(vid)
            )
        elif isinstance(module, NestedModule):
            opened = self._region(module)
            if opened is None:
                return None
            file, region = opened
            declarations = tuple(
                item
                for item in file.names.nested_declarations
                if item.region == region.vid
            )
            containers = region.statements
        else:
            return None
        found = [item for item in declarations if item.name == name]
        statements: list[str] = []
        for item in found:
            for vid in containers:
                start, end = file.span(vid)
                if start <= item.start < end and vid not in statements:
                    statements.append(vid)
        if not statements:
            raise InterfaceError(
                f"no statement of {module_display(module)} declares {name}"
            )
        own = frozenset((item.start, item.end) for item in found)
        return _Declaring(file, declarations, tuple(statements), own)

    def _region(self, module: NestedModule) -> tuple[_File, Region] | None:
        """The body of statements a nested module's declaration opens.

        Parameters
        ----------
        module : NestedModule
            The nested module.

        Returns
        -------
        tuple[_File, Region] | None
            Its file and region, or None when no source text opens one: a
            theory states its items in its declaration, and a module of an
            application is written in the functor.
        """
        parent = module.parent
        if isinstance(parent, SourceModule):
            file, parent_vid = self._file(parent), ""
        elif isinstance(parent, NestedModule):
            enclosing = self._region(parent)
            if enclosing is None:
                return None
            file, parent_vid = enclosing[0], enclosing[1].vid
        else:
            return None
        for region in file.names.regions:
            if region.parent == parent_vid and region.name == module.name:
                return file, region
        return None

    def _declaration_form(self, module: ModuleIdentity, name: str) -> CoreJson:
        """A declaration as its resolved syntax.

        Parameters
        ----------
        module : ModuleIdentity
            A module with the declaration.
        name : str
            Its name there.

        Returns
        -------
        CoreJson
            The forms of its declaring statements. An item of a module with
            no body of statements is what that module is made of and the
            item's name there.

        Raises
        ------
        InterfaceError
            If neither the item's statements nor its module's declaration
            can be found.
        """
        declaring = self._declaring(module, name)
        declared = self._statements(declaring, name)
        if declared is None:
            return ["item", self._module_form(declaring), name]
        file = declared.file
        binders: dict[str, int] = {}
        forms: list[CoreJson] = []
        for vid in declared.statements:
            while file.tree.kind(vid) in _WRAPPERS:
                inner = file.tree.field(vid, "declaration")
                if inner is None:
                    break
                vid = inner
            forms.append(self._node(file, vid, declared.own, binders))
        return forms

    def _node(
        self,
        file: _File,
        vid: str,
        own: frozenset[tuple[int, int]],
        binders: dict[str, int],
    ) -> CoreJson:
        tree = file.tree
        edges = [
            edge
            for edge in tree.children.get(vid, [])
            if edge.kind != "docs" and "comment" not in tree.kind(edge.tgt)
        ]
        if not tree.children.get(vid):
            return self._leaf(file, vid, own, binders)
        edges.sort(key=lambda edge: (file.span(edge.tgt)[0], edge.kind))
        return [
            tree.kind(vid),
            [[edge.kind, self._node(file, edge.tgt, own, binders)] for edge in edges],
        ]

    def _leaf(
        self,
        file: _File,
        vid: str,
        own: frozenset[tuple[int, int]],
        binders: dict[str, int],
    ) -> CoreJson:
        span = file.span(vid)
        if span in own:
            return ["self"]
        start, end = span
        if start >= 0 and end >= 0:
            text = file.tree.source[start:end].decode("utf-8")
        else:
            text = file.tree.consts(vid).get("literal-value", "")
        resolution = file.resolutions.get(span)
        segments = text.split(".")
        if resolution is not None and resolution.symbol is not None:
            members = (
                segments[len(segments) - resolution.members :]
                if resolution.members
                else []
            )
            symbol = resolution.symbol
            return [
                "ref",
                self._reference(symbol.module, symbol.name, symbol.kinds),
                list(resolution.path),
                list(members),
            ]
        if resolution is not None and resolution.module is not None:
            members = (
                segments[len(segments) - resolution.members :]
                if resolution.members
                else []
            )
            return ["module-ref", self._module_form(resolution.module), list(members)]
        occurrence = file.occurrences.get(span)
        if occurrence is not None and occurrence.role == "binder":
            ordinal = binders.setdefault(text, len(binders))
            return ["bind", ordinal]
        if occurrence is not None and occurrence.local and segments[0] in binders:
            members_of_local: list[CoreJson] = list(segments[1:])
            return ["local", binders[segments[0]], members_of_local]
        return [file.tree.kind(vid), text]


class _ModuleSymbols:
    """The symbols one built module exposes."""

    def __init__(
        self, built: BuiltModule, qiec: QiecModule, syntax: SyntaxIdentities
    ) -> None:
        self.built = built
        self.qiec = qiec
        self.content = ModuleContent(qiec)
        self.hashes = self.content.hashes
        self.root = built.flat.root
        self.syntax = syntax

    def symbols(self) -> Iterable[InterfaceSymbol]:
        for entry in self.built.interface.entries:
            yield from self._entry(entry, self.built.path)

    def _entry(self, entry: InterfaceEntry, module: str) -> Iterable[InterfaceSymbol]:
        path = f"{module}.{entry.name}"
        yield from self._declared(entry, path)
        if "module" in entry.kinds:
            # A module's exports are symbols under its path, each identified
            # by its declaration in the module it is instantiated in.
            for member in self.syntax.members(entry.origin, entry.origin_name):
                yield from self._entry(member, path)

    def _declared(self, entry: InterfaceEntry, path: str) -> Iterable[InterfaceSymbol]:
        origin = f"{module_display(entry.origin)}.{entry.origin_name}"
        flat = _entry_flat_name(entry, self.root)
        kind = "/".join(entry.kinds) or "name"
        primary = entry.kinds[0] if entry.kinds else ""
        if primary in CONSTRUCTOR_KINDS:
            yield self._constructor(path, flat, entry).with_(origin=origin)
            return
        found = _declaration(self.hashes, _HASHED_KINDS.get(primary, ()), flat)
        if found is None:
            # A declaration with no core form is known by its resolved
            # syntax, in which no spelling enters.
            digest = self.syntax.member(entry.origin, entry.origin_name, entry.kinds)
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
        if primary == "computation":
            yield self._computation(path, kind, flat, digest, entry).with_(
                origin=origin
            )
            return
        if primary == "handler":
            yield self._handler(path, kind, flat, digest, entry).with_(origin=origin)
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
        for sort in self.qiec.index_sorts:
            if flat not in sort.constructors:
                continue
            ordinal = sort.constructors.index(flat)
            sort_hash = self.hashes.declaration("index-sort", sort.name).hash
            identity = tagged_digest(
                "interface-index-constructor", [sort_hash, ordinal]
            )
            shape = index_constructor_shape(sort, sort_hash, flat)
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

    def _handler(
        self, path: str, kind: str, flat: str, digest: str, entry: InterfaceEntry
    ) -> InterfaceSymbol:
        """The symbol of an exported handler.

        Parameters
        ----------
        path : str
            How dependents spell it.
        kind : str
            Its declaration kinds, as name resolution reports them.
        flat : str
            Its name in the core.
        digest : str
            Its content hash.
        entry : InterfaceEntry
            The export.

        Returns
        -------
        InterfaceSymbol
            The symbol. Its type is what a use of the handler is checked
            against: the effect it handles, how often each clause resumes,
            its parameters, the types it takes and answers, and whether it
            covers or forwards every operation. Its effects are the ones its
            clauses introduce.

        Raises
        ------
        ValueError
            If the core declares no such handler.
        """
        for handler in self.qiec.handlers:
            if handler.name != flat:
                continue
            clauses = tuple(
                sorted(
                    self.content.value_hash(
                        "interface-handler-clause", (clause.operation, clause.grade)
                    )
                    for clause in handler.clauses
                )
            )
            signature = self.content.value_hash(
                "interface-handler",
                (
                    handler.telescope,
                    handler.effect,
                    tuple(local.type for local in handler.parameters),
                    handler.input_type,
                    handler.output_type,
                    handler.total,
                    handler.forwards_unknown,
                ),
            )
            return InterfaceSymbol(
                path=path,
                kind=kind,
                module=self.built.path,
                identity=digest,
                type=tagged_digest(
                    "interface-handler-signature", [signature, list(clauses)]
                ),
                effects=self.content.value_hash(
                    "interface-effects", handler.introduced
                ),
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


def _declared_only(
    built: BuiltModule, syntax: SyntaxIdentities
) -> Iterable[InterfaceSymbol]:
    """The symbols of a module with no core: each known by its resolved syntax."""
    pending = [(entry, built.path) for entry in built.interface.entries]
    while pending:
        entry, module = pending.pop()
        path = f"{module}.{entry.name}"
        digest = syntax.member(entry.origin, entry.origin_name, entry.kinds)
        yield InterfaceSymbol(
            path=path,
            kind="/".join(entry.kinds) or "name",
            module=built.path,
            origin=f"{module_display(entry.origin)}.{entry.origin_name}",
            identity=digest,
            type=digest,
            body=digest,
            display=entry.signature,
        )
        if "module" in entry.kinds:
            members = syntax.members(entry.origin, entry.origin_name)
            pending.extend((member, path) for member in members)


def package_interface(
    package: str,
    version: Version,
    modules: Iterable[BuiltModule],
    *,
    load: Callable[[str], ModuleGraph],
    build: Callable[[str], BuiltModule],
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
    load : Callable[[str], ModuleGraph]
        The module graph of a module path, in the same build: where the
        resolved syntax of a declaration with no core form is read.
    build : Callable[[str], BuiltModule]
        The checked module of a module path, in the same build: where the
        content hash of a declaration such syntax refers to is read when
        the exposing module's own core does not hold it.

    Returns
    -------
    PackageInterface
        Every symbol of every module, by path.

    Raises
    ------
    InterfaceError
        If a declaration's declaring statement cannot be found in its
        module's source.
    """
    symbols: list[InterfaceSymbol] = []
    for built in modules:
        syntax = SyntaxIdentities(built, load, build)
        if built.qiec is None:
            symbols.extend(_declared_only(built, syntax))
            continue
        symbols.extend(_ModuleSymbols(built, built.qiec, syntax).symbols())
    return PackageInterface(
        package=package,
        version=version,
        symbols=tuple(sorted(symbols, key=lambda symbol: symbol.path)),
    )


__all__ = [
    "DATA_ROLES",
    "InterfaceError",
    "InterfaceSymbol",
    "PackageInterface",
    "SIGNATURE_KINDS",
    "SyntaxIdentities",
    "package_interface",
]
