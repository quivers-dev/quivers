"""The compiler as incremental queries over a module graph.

[`ModuleBuild`][quivers.incremental.pipeline.ModuleBuild] runs the stages of
compiling a QVR module graph as queries of a
[`QueryEngine`][quivers.incremental.queries.QueryEngine], keyed by module
path:

| query | key | reads | result |
| --- | --- | --- | --- |
| ``parse`` | module | its source | the parse tree |
| ``declared`` | module | ``parse`` | its name analysis |
| ``imports`` | module | ``declared`` | the modules it imports |
| ``names`` | module | ``declared``, imports' ``interface`` | its names, constructors in scope included |
| ``check`` | module | ``names``, ``imports``, imports' ``interface`` and ``private`` | its resolutions and interface |
| ``interface`` | module | ``check`` | its public interface |
| ``private`` | module | ``declared``, ``interface`` | the names it declares without exporting |
| ``order`` | root | ``imports`` | the graph's modules, dependencies first |
| ``program`` | root | every ``parse``, ``names``, ``check`` | the flat program |
| ``elaborate`` | root | ``program`` | the checked QIEC module (persisted) |
| ``hashes`` | root | ``elaborate`` | the core hashes |
| ``specialize`` | root, computation, static arguments | ``elaborate`` | the static arguments and the specialized type |

A module is checked against the *interfaces* of the modules it imports,
never their bodies, and an interface's fingerprint is its digest, so an edit
to a module's private body re-runs that module's ``check`` and stops at its
``interface`` (early cutoff): no dependent is checked again. Elaboration
needs every body and runs on the flat program; its result is persisted in
the store, so a later process reuses the checked module (and the deductions
compiled into it) for an unchanged program without elaborating again. The
checked meta-phase library persists in the same store
([`persisting_meta_library`][quivers.dsl.meta.persisting_meta_library]),
so a later process elaborating a changed program does not check it again.
"""

from __future__ import annotations

from contextlib import nullcontext
import json

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE, ValueModel

from quivers.dsl.modules import (
    CheckedModule,
    FlatProgram,
    LoadedModule,
    ModuleGraph,
    ModuleIdentity,
    ModuleInterface,
    ModuleLoader,
    ModuleSource,
    ResolvedImport,
    SourceLocation,
    SourceModule,
    check_module,
    interpret,
    module_display,
    near_misses,
    parse_module_path,
)
from quivers.dsl.modules.errors import module_error
from quivers.dsl.modules.graph import visible_constructors
from quivers.dsl.parser._registry import _Tree
from quivers.dsl.parser.core import file_names, parse_tree
from quivers.dsl.parser.scopes import FileNames
from quivers.dsl.qiec_tooling import analyze_module
from quivers.incremental.identity import IdentityError
from quivers.incremental.queries import Input, Query, QueryCodec, QueryEngine
from quivers.dsl.meta import persisting_meta_library
from quivers.incremental.engine import engine_identity
from quivers.incremental.store import ArtifactStore
from quivers.qiec.content_hash import ModuleHashes, content_digest, module_hashes
from quivers.qiec.effects import ComputationType
from quivers.qiec.execution import parse_static_arguments
from quivers.qiec.module import QiecModule
from quivers.qiec.serialization import dumps, loads
from quivers.qiec.substitution import (
    instantiate_telescope,
    substitute_row,
    substitute_type,
)
from quivers.qiec.types import StaticArgument


def _json_fingerprint(value: dx.Model) -> str:
    """The digest of a record's JSON form.

    Parameters
    ----------
    value : dx.Model
        The record.

    Returns
    -------
    str
        The BLAKE3 digest of its JSON serialization.
    """
    return content_digest(value.model_dump_json().encode("utf-8"))


def _tuple_fingerprint(value: tuple[str, ...]) -> str:
    """The digest of a tuple of strings.

    Parameters
    ----------
    value : tuple[str, ...]
        The strings.

    Returns
    -------
    str
        The digest of their NUL-joined UTF-8 bytes.
    """
    return content_digest("\x00".join(value).encode("utf-8"))


def _decode_module(payload: bytes) -> QiecModule:
    """Read a persisted checked module.

    Parameters
    ----------
    payload : bytes
        Its qiec-json text.

    Returns
    -------
    QiecModule
        The module.

    Raises
    ------
    TypeError
        If the payload holds something else.
    """
    module = loads(payload)
    if not isinstance(module, QiecModule):
        raise TypeError("a persisted elaboration is not a QIEC module")
    return module


class ImportEdges(dx.Model):
    """The resolved imports of one module.

    Parameters
    ----------
    imports : tuple[ResolvedImport, ...]
        Each import with the module it names.
    """

    imports: tuple[ResolvedImport, ...] = ()


class Specialization(ValueModel):
    """A computation instantiated at closed static arguments.

    Parameters
    ----------
    computation : str
        The computation's name.
    arguments : tuple[StaticArgument, ...]
        The checked static arguments, in telescope order.
    type : ComputationType
        The computation's type with its telescope instantiated.
    """

    computation: str
    arguments: tuple[StaticArgument, ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    type: ComputationType = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


def specialization_key(root: str, computation: str, statics: tuple[str, ...]) -> str:
    """The ``specialize`` key of a computation at static arguments.

    Parameters
    ----------
    root : str
        The root module's path.
    computation : str
        The computation's name.
    statics : tuple[str, ...]
        ``NAME=TERM`` assignments, in any order.

    Returns
    -------
    str
        A key that names the same specialization however the assignments
        are ordered.
    """
    return json.dumps([root, computation, sorted(statics)])


class ModuleBuild:
    """Incremental compilation of the module graphs a loader provides.

    Parameters
    ----------
    loader : ModuleLoader
        Finds a module's source by its path.
    store : ArtifactStore or None
        Where elaborations persist across processes, or None to keep them in
        memory.
    """

    def __init__(
        self, loader: ModuleLoader, *, store: ArtifactStore | None = None
    ) -> None:
        self.loader = loader
        self.engine = QueryEngine(store=store, namespace="qvr-modules")
        engine = self.engine
        self.sources: Input[ModuleSource] = engine.input("source", _json_fingerprint)
        self.parse: Query[_Tree] = engine.query(
            "parse",
            self._parse,
            lambda tree: content_digest(tree.source),
        )
        self.declared: Query[FileNames] = engine.query(
            "declared", self._declared, _json_fingerprint
        )
        self.imports: Query[ImportEdges] = engine.query(
            "imports", self._imports, _json_fingerprint
        )
        self.names: Query[FileNames] = engine.query(
            "names", self._names, _json_fingerprint
        )
        self.check: Query[CheckedModule] = engine.query(
            "check", self._check, _json_fingerprint
        )
        self.interface: Query[ModuleInterface] = engine.query(
            "interface",
            lambda key: self.check.get(key).interface,
            lambda interface: content_digest(interface.to_artifact()),
        )
        self.private: Query[tuple[str, ...]] = engine.query(
            "private", self._private, _tuple_fingerprint
        )
        self.order: Query[tuple[str, ...]] = engine.query(
            "order", self._order, _tuple_fingerprint
        )
        self.program: Query[FlatProgram] = engine.query(
            "program",
            self._program,
            lambda flat: content_digest(flat.module.model_dump_json().encode("utf-8")),
        )
        self.elaborate: Query[QiecModule] = engine.query(
            "elaborate",
            self._elaborate,
            lambda module: content_digest(dumps(module).encode("utf-8")),
            codec=QueryCodec(
                lambda module: dumps(module).encode("utf-8"),
                _decode_module,
                "qiec-json",
            ),
        )
        self.hashes: Query[ModuleHashes] = engine.query(
            "hashes",
            lambda key: module_hashes(self.elaborate.get(key)),
            _json_fingerprint,
        )
        self.specialize: Query[Specialization] = engine.query(
            "specialize",
            self._specialize,
            lambda item: content_digest(
                dumps((item.computation, item.arguments, item.type)).encode("utf-8")
            ),
        )

    # -- loading ----------------------------------------------------------

    def load(self, module: str) -> None:
        """Set the source of a module and of everything it imports.

        Parameters
        ----------
        module : str
            The module's dotted path.

        Raises
        ------
        ModuleError
            If a module is not found or is provided by two roots.
        """
        pending = [module]
        while pending:
            key = pending.pop()
            if key not in self.sources.keys():
                self.sources.set(key, self._find(key, None))
            for edge in self.imports.get(key).imports:
                target = module_display(edge.module)
                if target not in self.sources.keys():
                    pending.append(target)

    def reload(self, module: str) -> bool:
        """Read a module's source again, as after an edit.

        Parameters
        ----------
        module : str
            The module's dotted path.

        Returns
        -------
        bool
            Whether its source changed.

        Raises
        ------
        ModuleError
            If the module is no longer found.
        """
        changed = self.sources.set(module, self._find(module, None))
        self.load(module)
        return changed

    def _find(self, module: str, location: SourceLocation | None) -> ModuleSource:
        """The single source of a module path.

        Parameters
        ----------
        module : str
            The dotted path.
        location : SourceLocation or None
            Where the module was named, for diagnostics.

        Returns
        -------
        ModuleSource
            The source.

        Raises
        ------
        ModuleError
            If no root, or more than one, provides it.
        """
        found = self.loader.find(parse_module_path(module))
        where = location or SourceLocation(file=module)
        if not found:
            raise module_error(
                "module-unknown",
                f"no module {module}",
                where,
                suggestions=near_misses(module, self.loader.available()),
            )
        if len(found) > 1:
            raise module_error(
                "module-ambiguous-path",
                f"module {module} is provided by "
                + " and by ".join(item.label for item in found),
                where,
            )
        return next(iter(found))

    # -- queries ----------------------------------------------------------

    def _parse(self, key: str) -> _Tree:
        """Parse one module.

        Parameters
        ----------
        key : str
            The module path.

        Returns
        -------
        _Tree
            Its parse tree.
        """
        source = self.sources.get(key)
        return parse_tree(source.text, source.label)

    def _declared(self, key: str) -> FileNames:
        """The name analysis of one module on its own.

        Parameters
        ----------
        key : str
            The module path.

        Returns
        -------
        FileNames
            Its occurrences, declarations, imports, and exports.
        """
        return file_names(self.parse.get(key), self.sources.get(key).label)

    def _imports(self, key: str) -> ImportEdges:
        """The modules one module imports.

        Parameters
        ----------
        key : str
            The module path.

        Returns
        -------
        ImportEdges
            Each import with the identity it names.

        Raises
        ------
        ModuleError
            If an import names a malformed path.
        """
        source = self.sources.get(key)
        edges: list[ResolvedImport] = []
        for record in self.declared.get(key).imports:
            location = SourceLocation(
                file=source.label, line=record.line, column=record.column
            )
            try:
                path = parse_module_path(record.path)
            except ValueError as error:
                raise module_error("module-unknown", str(error), location) from error
            edges.append(ResolvedImport(record=record, module=SourceModule(path=path)))
        return ImportEdges(imports=tuple(edges))

    def _interfaces(self, key: str) -> dict[ModuleIdentity, ModuleInterface]:
        """The interfaces of a module's imports.

        Parameters
        ----------
        key : str
            The module path.

        Returns
        -------
        dict[ModuleIdentity, ModuleInterface]
            Each imported module's interface.
        """
        return {
            edge.module: self.interface.get(module_display(edge.module))
            for edge in self.imports.get(key).imports
        }

    def _names(self, key: str) -> FileNames:
        """The names of one module with imported constructors in scope.

        Parameters
        ----------
        key : str
            The module path.

        Returns
        -------
        FileNames
            The name analysis, redone when an import brings constructors a
            bare pattern name may refer to.
        """
        names = self.declared.get(key)
        constructors = visible_constructors(
            names, self.imports.get(key).imports, self._interfaces(key)
        )
        if not constructors:
            return names
        return file_names(
            self.parse.get(key),
            self.sources.get(key).label,
            constructors=constructors
            | frozenset(
                item.name for item in names.declarations if item.kind == "constructor"
            ),
        )

    def _check(self, key: str) -> CheckedModule:
        """Resolve one module against its imports' interfaces.

        Parameters
        ----------
        key : str
            The module path.

        Returns
        -------
        CheckedModule
            Its resolutions and interface.

        Raises
        ------
        ModuleError
            If a name does not resolve.
        """
        imports = self.imports.get(key).imports
        private = {
            edge.module: frozenset(self.private.get(module_display(edge.module)))
            for edge in imports
        }
        return check_module(
            self.sources.get(key),
            self.names.get(key),
            imports,
            self._interfaces(key),
            private,
        )

    def _private(self, key: str) -> tuple[str, ...]:
        """The names a module declares without exporting.

        Parameters
        ----------
        key : str
            The module path.

        Returns
        -------
        tuple[str, ...]
            The names, sorted.
        """
        declared = {item.name for item in self.declared.get(key).declarations}
        return tuple(sorted(declared - set(self.interface.get(key).names())))

    def _order(self, key: str) -> tuple[str, ...]:
        """The modules a root reaches, dependencies first.

        Parameters
        ----------
        key : str
            The root module's path.

        Returns
        -------
        tuple[str, ...]
            Every reachable module, each after the modules it imports.

        Raises
        ------
        ModuleError
            If the imports form a cycle.
        """
        order: list[str] = []
        done: set[str] = set()

        def visit(module: str, path: tuple[str, ...]) -> None:
            """Place a module after the modules it imports.

            Parameters
            ----------
            module : str
                The module path.
            path : tuple[str, ...]
                The modules on the import path that reached it.

            Raises
            ------
            ModuleError
                If the module is already on the path, a cycle.
            """
            if module in done:
                return
            if module in path:
                cycle = [*path[path.index(module) :], module]
                raise module_error(
                    "module-cycle",
                    "import cycle: "
                    + " -> ".join(cycle)
                    + "; the module graph must be acyclic",
                    SourceLocation(file=self.sources.get(module).label),
                )
            for edge in self.imports.get(module).imports:
                visit(module_display(edge.module), (*path, module))
            done.add(module)
            order.append(module)

        visit(key, ())
        return tuple(order)

    def _program(self, key: str) -> FlatProgram:
        """Interpret a root's module graph as one flat program.

        Parameters
        ----------
        key : str
            The root module's path.

        Returns
        -------
        FlatProgram
            The flat program.
        """
        order = self.order.get(key)
        identities = {module: self.check.get(module).identity for module in order}
        loaded = {
            identities[module]: LoadedModule(
                self.sources.get(module), self.parse.get(module), self.names.get(module)
            )
            for module in order
        }
        checked = {identities[module]: self.check.get(module) for module in order}
        graph = ModuleGraph(
            identities[key],
            tuple(identities[module] for module in order),
            loaded,
            checked,
        )
        return interpret(graph)

    def _elaborate(self, key: str) -> QiecModule:
        """Elaborate and check a root's flat program into QIEC.

        Parameters
        ----------
        key : str
            The root module's path.

        Returns
        -------
        QiecModule
            The checked module.

        Raises
        ------
        IdentityError
            If the program's QIEC lowering reports a diagnostic or it has no
            QIEC module.
        """
        flat = self.program.get(key)
        store = self.engine.store
        with (
            nullcontext()
            if store is None
            else persisting_meta_library(store, engine=engine_identity())
        ):
            analysis = analyze_module(
                flat.module,
                module_name=key,
                file_path=self.sources.get(key).label,
                compile_categorical=False,
            )
        if analysis.qiec_diagnostics:
            diagnostic = analysis.qiec_diagnostics[0]
            raise IdentityError(f"{key}: [{diagnostic.code}] {diagnostic.message}")
        if analysis.qiec_module is None:
            raise IdentityError(f"{key}: the program has no checked QIEC module")
        return analysis.qiec_module

    def _specialize(self, key: str) -> Specialization:
        """Instantiate a computation's telescope at closed static arguments.

        Parameters
        ----------
        key : str
            A `specialization_key`.

        Returns
        -------
        Specialization
            The checked arguments and the instantiated type.

        Raises
        ------
        ExecutionFailure
            If the computation is unknown or an assignment is malformed,
            repeated, missing, or of the wrong sort.
        """
        root, computation, statics = json.loads(key)
        module = self.elaborate.get(root)
        arguments = parse_static_arguments(module, computation, tuple(statics))
        selected = next(
            item for item in module.computations if item.name == computation
        )
        substitution = instantiate_telescope(selected.telescope, arguments)
        return Specialization(
            computation=computation,
            arguments=arguments,
            type=ComputationType(
                effects=substitute_row(selected.type.effects, substitution),
                result=substitute_type(selected.type.result, substitution),
            ),
        )

    # -- reading the log --------------------------------------------------

    def executed(self, query: str, *, since: int = 0) -> tuple[str, ...]:
        """The keys a query ran for, in order.

        Parameters
        ----------
        query : str
            The query name.
        since : int
            Skip the first ``since`` log entries.

        Returns
        -------
        tuple[str, ...]
            The keys of its ``execute`` and ``cutoff`` steps: every time its
            function actually ran.
        """
        return tuple(
            event.key
            for event in self.engine.events(since=since)
            if event.query == query and event.action in {"execute", "cutoff"}
        )


__all__ = ["ImportEdges", "ModuleBuild", "Specialization", "specialization_key"]
