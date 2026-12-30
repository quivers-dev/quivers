"""Per-document state for the QVR language server.

A `DocumentState` holds the latest source bytes, the parsed
`Module`, the elaborated environment, and the diagnostic list
for one open document. Re-analysis runs synchronously on every
``didOpen`` / ``didChange`` so subsequent capabilities (hover,
documentSymbol, completion) read from a coherent snapshot.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import didactic.api as dx

from quivers.dsl.modules.elaborate import name_writer
from quivers._document_evidence import EvidenceError, display, requests
from quivers.cli.repl_session import Diagnostic
from quivers.dsl import Compiler, ParseError
from quivers.dsl.ast_nodes import (
    DefineDecl,
    ExportDecl,
    ImportDecl,
    Module,
    OptionName,
    ProgramDecl,
    ProgramParam,
    SpliceDecl,
    Statement,
)
from quivers.dsl.ast_nodes.experiments import ExperimentDecl
from quivers.dsl.ast_nodes.program_steps import (
    CallStep,
    LetStep,
    MarginalizeStep,
    ObserveStep,
    ProgramStep,
    SampleStep,
)
from quivers.dsl.ast_nodes.qiec import (
    QiecBindComputation,
    QiecBinder,
    QiecCaseComputation,
    QiecComputation,
    QiecComputationDecl,
    QiecEffectDecl,
    QiecEffectInstanceDecl,
    QiecFamilyDecl,
    QiecHandleComputation,
    QiecHandlerDecl,
    QiecHandlerOperationClause,
    QiecHandlerReturnClause,
    QiecIfComputation,
    QiecIndexBinder,
    QiecIndexMapDecl,
    QiecInterpretationDecl,
    QiecLocalBinding,
    QiecPatternBind,
    QiecPatternBinding,
    QiecSequenceComputation,
    QiecTypeName,
    QiecValueParameter,
)
from quivers.dsl.constraints import check_constraints
from quivers.dsl.literate.tangle import is_literate_path, tangle
from quivers.dsl.modules import (
    ModuleError,
    SourceMap,
    interpret,
    interpret_source,
    needs_interpretation,
)
from quivers.dsl._symbol_families import enumerated_root, enumerated_symbols
from quivers.dsl.parser import (
    FileNames,
    ParseTree,
    file_names,
    local_name_view,
    parse_tree,
    top_level_statements,
    walk_tree,
)
from quivers.dsl.qiec_tooling import (
    QiecBinding,
    analyze_module,
    compile_error_code,
    pattern_bound_names,
    qiec_binding_candidates,
    qiec_binding_map,
    root_module_name,
    target_diagnostics,
)
from quivers.literate.publication import verify_document
from quivers.lsp._experiments import analyze_experiment_bindings
from quivers.lsp.holes import hole_diagnostics
from quivers.lsp.workspace import Workspace, file_of_uri
from quivers.qiec import QiecModule
from quivers.qiec.checking import KernelRegistry
from quivers.qiec.module import validate_module
from quivers.qiec.names import source_spelling, split_member, unquote_member

if TYPE_CHECKING:
    from quivers.dsl.meta.provenance import GeneratedDeclaration


class EnvBinding(Protocol):
    """Any value the compiler binds in the environment.

    The language server never calls into a binding; it only reports
    the binding's class name in hover output, so the protocol is
    intentionally empty.
    """


type QiecLocalDecl = (
    QiecBinder | QiecValueParameter | QiecLocalBinding | QiecTypeName | ProgramParam
)
"""A source binder whose identity is lexical rather than module-level."""


class SymbolSite(dx.Model):
    """A spelling of one symbol of an enumerated object in a document.

    Parameters
    ----------
    line : int
        The 0-based line.
    start, end : int
        The byte columns of the symbol as written: the member of
        ``Sigma.a`` or ``Sigma."tʃ"``, or an element of the object's
        ``{...}`` declaration.
    owner : str
        The object the spelling names it through, as written.
    root : str
        The enumerated object that declares it.
    symbol : str
        The symbol.
    index : int
        Its 0-based position among the object's symbols.
    count : int
        The number of the object's symbols.
    """

    line: int
    start: int
    end: int
    owner: str
    root: str
    symbol: str
    index: int
    count: int


class _ExperimentBinding(dx.Model):
    """A binding and the source extent of its clause."""

    start: int
    end: int
    binder: QiecLocalBinding


class _ExperimentScope(dx.Model):
    """An experiment's source extent and the lexical extents of its clauses."""

    start: int
    end: int
    inputs: tuple[QiecLocalBinding, ...]
    bindings: tuple[_ExperimentBinding, ...]

    def visible(self, offset: int, line: int, col: int) -> tuple[QiecLocalBinding, ...]:
        earlier: list[QiecLocalBinding] = []
        for binding in self.bindings:
            binder = binding.binder
            if binding.start <= offset < binding.end:
                current = (binder,) if _position_covers_name(binder, line, col) else ()
                return (*self.inputs, *earlier, *current)
            if binding.start > offset:
                break
            earlier.append(binder)
        return tuple(
            binder for binder in self.inputs if _position_covers_name(binder, line, col)
        )


def _experiment_scopes(
    tree: ParseTree, experiments: tuple[ExperimentDecl, ...]
) -> tuple[_ExperimentScope, ...]:
    """Read clause extents and local declaration tokens from the source tree."""

    def span(vertex: str) -> tuple[int, int]:
        location = tree.consts(vertex)
        return int(location["start-byte"]), int(location["end-byte"])

    vertices = (
        node
        for node in top_level_statements(tree)
        if tree.kind(node) == "experiment_decl"
    )
    scopes = []
    for vertex, experiment in zip(vertices, experiments, strict=True):
        clauses = tree.fields(vertex, "clauses")
        inputs = []
        for clause in clauses:
            if tree.kind(clause) not in {
                "experiment_data",
                "experiment_fix",
                "experiment_sweep",
            }:
                continue
            name = tree.field(clause, "name")
            assert name is not None
            line, col = tree.line_col(name)
            inputs.append(QiecLocalBinding(name=tree.text(name), line=line, col=col))
        lets = (clause for clause in clauses if tree.kind(clause) == "experiment_let")
        bindings = []
        for clause, binding in zip(lets, experiment.bindings, strict=True):
            start, end = span(clause)
            bindings.append(
                _ExperimentBinding(start=start, end=end, binder=binding.binder)
            )
        start, end = span(vertex)
        scopes.append(
            _ExperimentScope(
                start=start,
                end=end,
                inputs=tuple(inputs),
                bindings=tuple(bindings),
            )
        )
    return tuple(scopes)


class DocumentState:
    """Per-document mutable cache for the language server.

    Each LSP document open by an editor has one of these. ``update``
    re-parses and re-elaborates in place; the resulting snapshot is
    what subsequent hover / definition / diagnostic capabilities read.
    """

    uri: str
    target: str | None
    version: int
    source: str
    module: Module
    compiler: Compiler | None
    qiec_module: QiecModule | None
    env: dict[str, EnvBinding]
    diagnostics: list[Diagnostic]

    def __init__(
        self,
        uri: str,
        *,
        target: str | None = None,
        workspace: Workspace | None = None,
    ) -> None:
        self.uri = uri
        file = file_of_uri(uri)
        self.is_publication = file is not None and file.suffix == ".qmd"
        self.is_literate = file is not None and is_literate_path(file)
        self.target = target
        #: The module roots and open buffers a document with imports
        #: resolves them through; its own directory is the root without one.
        self.workspace = workspace if workspace is not None else Workspace()
        self._source_map: SourceMap | None = None
        self._root_lines = 0
        #: The program the document's analysis read: its own statements,
        #: or the flat program of its module graph.
        self.flat_module: Module | None = None
        self.version = 0
        self.source = ""
        self.module = Module(statements=())
        self.compiler = None
        self.qiec_module = None
        self.spellings = None
        self.env = {}
        self.diagnostics = []
        #: The diagnostics of the parse and the check, before any target's
        #: capability pass adds its own.
        self._base_diagnostics: list[Diagnostic] = []
        self._registry: KernelRegistry | None = None
        self._experiments: tuple[_ExperimentScope, ...] = ()
        self._experiment_types: dict[tuple[int, int], str] = {}
        self._experiment_references: dict[int, tuple[tuple[int, str], ...]] = {}
        self._member_spans: dict[int, list[tuple[int, int]]] = {}
        self._symbol_sites: dict[int, list[SymbolSite]] = {}
        self._symbol_declarations: dict[tuple[str, str], SymbolSite] = {}
        self.result_hovers: dict[int, str] = {}

    def update(self, *, source: str, version: int) -> None:
        """Re-parse + re-elaborate after a text change."""
        self.source = source
        self.version = version
        self.diagnostics = []
        self.module = Module(statements=())
        self.compiler = None
        self.qiec_module = None
        self.spellings = None
        self._registry = None
        self.env = {}
        self._source_map = None
        self.flat_module = None
        self._experiments = ()
        self._experiment_types = {}
        self._experiment_references = {}
        self._member_spans = {}
        self._symbol_sites = {}
        self._symbol_declarations = {}
        self.result_hovers = {}
        file = file_of_uri(self.uri)
        if (
            file is not None
            and (self.is_publication or self.is_literate)
            and "{qvr-result}" in source
        ):
            self._inspect_results(file)
        if self.is_publication:
            self._base_diagnostics = list(self.diagnostics)
            return
        code = tangle(source) if self.is_literate else source
        try:
            tree = parse_tree(code, file_path=self.uri)
            names = file_names(tree, file_path=self.uri)
            name_view = local_name_view(names)
            tree.set_view(name_view)
            module = walk_tree(tree, names, file_path=self.uri)
        except ParseError as e:
            line, col = _extract_position(str(e))
            self.diagnostics.append(
                Diagnostic(
                    message=str(e),
                    severity="error",
                    code="parse",
                    line=line,
                    col=col,
                )
            )
            self._base_diagnostics = list(self.diagnostics)
            return
        self.module = module
        resolved_members = {use.start: use.members for use in name_view.uses}
        for occurrence in names.occurrences:
            member_count = resolved_members.get(occurrence.start, 0)
            if (occurrence.parent_kind, occurrence.field) == ("let_postfix", "member"):
                member_count = len(occurrence.segments)
            if member_count:
                suffix = ".".join(occurrence.segments[-member_count:])
                end = occurrence.column + occurrence.end - occurrence.start
                self._member_spans.setdefault(occurrence.line - 1, []).append(
                    (end - len(suffix.encode("utf-8")), end)
                )
        self._index_symbols(tree, names, module)
        if module.experiments:
            self._experiments = _experiment_scopes(tree, module.experiments)
            references: dict[int, list[tuple[int, str]]] = {}
            for occurrence in names.occurrences:
                if occurrence.role == "reference" and occurrence.local:
                    references.setdefault(occurrence.line, []).append(
                        (occurrence.column, occurrence.segments[0])
                    )
            self._experiment_references = {
                line: tuple(items) for line, items in references.items()
            }
        analyzed = self._flat_module(module)
        self.flat_module = analyzed
        if analyzed is None:
            self._base_diagnostics = list(self.diagnostics)
            return
        analysis = analyze_module(
            analyzed,
            module_name=root_module_name(analyzed, self.uri),
            file_path=self.uri,
        )
        for v in check_constraints(analysis.non_qiec_module):
            self.diagnostics.append(
                Diagnostic(
                    message=v.message,
                    severity="error",
                    line=v.line,
                    col=v.col,
                    code=v.code,
                )
            )
        for diagnostic in analysis.qiec_diagnostics:
            self.diagnostics.append(
                Diagnostic(
                    message=diagnostic.message,
                    severity="error",
                    line=diagnostic.line,
                    col=diagnostic.col,
                    code=diagnostic.code,
                )
            )
        if analysis.compile_error is not None:
            error = analysis.compile_error
            self.diagnostics.append(
                Diagnostic(
                    message=error.message,
                    severity="error",
                    line=error.line,
                    col=error.col,
                    code=compile_error_code(error),
                )
            )
        self.env = analysis.env
        self.compiler = analysis.compiler
        self.qiec_module = analysis.qiec_module
        if analysis.qiec_module is not None:
            self.spellings = analyzed.spellings
            self.diagnostics.extend(
                hole_diagnostics(analysis.qiec_module, name_writer(analyzed.spellings))
            )
            if analyzed.experiments:
                diagnostics, self._experiment_types = analyze_experiment_bindings(
                    analyzed, analysis.qiec_module, self.uri
                )
                self.diagnostics.extend(diagnostics)
        if self._source_map is not None:
            self.diagnostics = [self._located(item) for item in self.diagnostics]
        self._base_diagnostics = list(self.diagnostics)
        self.retarget(self.target)

    def _inspect_results(self, file: Path) -> None:
        values, problems = verify_document(file, source=self.source)
        for error in problems:
            self.diagnostics.append(
                Diagnostic(
                    message=str(error),
                    code=error.code,
                    line=error.line,
                    col=error.column,
                    severity="error",
                )
            )
            self.result_hovers[error.line - 1] = f"{error.code}: {error}"
        try:
            for request in requests(self.source):
                projection = values.get(request.anchor)
                if projection is not None:
                    hover = (
                        f"`{display(projection, request.digits)}` · "
                        f"{projection.schema.family} · {projection.evidence}\n\n"
                        f"Run `{projection.run.record}`"
                    )
                    self.result_hovers[request.line - 1] = hover
                    self.result_hovers[request.line] = hover
        except EvidenceError:
            # The verifier has already reported the malformed request.
            pass

    def _located(self, diagnostic: Diagnostic) -> Diagnostic:
        """Place a diagnostic of an imported module at the first import.

        Parameters
        ----------
        diagnostic : Diagnostic
            A diagnostic whose line is a line of the flat program.

        Returns
        -------
        Diagnostic
            The diagnostic unchanged when it lies in this document;
            otherwise at the first import, naming the module's file and
            line.
        """
        source_map = self._source_map
        if source_map is None or diagnostic.line <= self._root_lines:
            return diagnostic
        location = source_map.locate(diagnostic.line, diagnostic.col)
        imports = [
            item for item in self.module.statements if isinstance(item, ImportDecl)
        ]
        if location is None or not imports:
            return diagnostic
        return diagnostic.with_(
            message=f"{location.render()}: {diagnostic.message}",
            line=imports[0].line,
            col=imports[0].col,
        )

    def _flat_module(self, module: Module) -> Module | None:
        """The program the document's diagnostics are computed on.

        A document is checked as the root of a module graph, which resolves
        its imports and nested modules and checks its exports. One with none
        of them is its own program. The workspace reads open buffers over the files
        below its roots. A refusal of the module system becomes a
        diagnostic at its position in this document or at the first
        import for a refusal elsewhere.

        Parameters
        ----------
        module : Module
            The document's parsed statements.

        Returns
        -------
        Module | None
            The program to analyze, or ``None`` when the graph did not load
            (the refusal is then recorded).
        """
        if not needs_interpretation(module) and not any(
            isinstance(item, ExportDecl) for item in module.statements
        ):
            return module
        imports = [item for item in module.statements if isinstance(item, ImportDecl)]
        file = file_of_uri(self.uri)
        if imports and file is None:
            self.diagnostics.append(
                Diagnostic(
                    message="a document with imports must be a file below a module root",
                    severity="error",
                    code="module-unknown",
                    line=imports[0].line,
                    col=imports[0].col,
                )
            )
            return None
        try:
            if file is None:
                text = tangle(self.source) if self.is_literate else self.source
                flat = interpret_source(text, label=self.uri)
            else:
                self.workspace.open(file, self.source)
                flat = interpret(self.workspace.graph_for(file))
            self._source_map = flat.source_map
            self._root_lines = flat.source_map.spans[0].line_count
        except ModuleError as error:
            location = error.diagnostic.location
            here = not imports or (
                file is not None and Path(location.file).resolve() == file.resolve()
            )
            self.diagnostics.append(
                Diagnostic(
                    message=error.diagnostic.message
                    if here
                    else f"{location.render()}: {error.diagnostic.message}",
                    severity="error",
                    code=error.code,
                    line=location.line if here else imports[0].line,
                    col=location.column if here else imports[0].col,
                )
            )
            return None
        except (ParseError, ValueError, OSError) as error:
            self.diagnostics.append(
                Diagnostic(
                    message=str(error),
                    severity="error",
                    code="parse",
                    line=imports[0].line if imports else 0,
                    col=imports[0].col if imports else 0,
                )
            )
            return None
        return flat.module

    @property
    def source_map(self) -> SourceMap | None:
        """Where each line of the analyzed program comes from.

        Returns
        -------
        SourceMap | None
            The module graph's source map, or ``None`` for a document
            without imports.
        """
        return self._source_map

    def registry(self) -> KernelRegistry | None:
        """The registry the checked module validates against.

        Returns
        -------
        KernelRegistry | None
            The registry, resolved once per checked module and reused
            until the document changes; ``None`` when the document has
            no checked module.
        """
        if self.qiec_module is None:
            return None
        if self._registry is None:
            self._registry = validate_module(self.qiec_module)
        return self._registry

    def retarget(self, target: str | None) -> None:
        """Recompute the target-capability diagnostics against ``target``.

        The parsed module and its checked projection are kept: only the
        target preflight runs again, so a configuration change costs no
        reparse and cannot change the grammar the document was read
        with.

        Parameters
        ----------
        target : str | None
            The transpile target, or ``None`` for no capability
            diagnostics.
        """
        self.target = target
        self.diagnostics = list(self._base_diagnostics)
        if target is None or self.qiec_module is None:
            return
        self.diagnostics.extend(
            Diagnostic(
                message=diagnostic.message,
                severity="error",
                line=diagnostic.line,
                col=diagnostic.col,
                code=diagnostic.code,
            )
            for diagnostic in target_diagnostics(self.qiec_module, self.module, target)
        )

    def find_decl(
        self,
        name: str,
        *,
        line: int | None = None,
        col: int | None = None,
    ) -> object | None:
        """Return the statement binding ``name``, or ``None``.

        A plural-name declaration (``morphism f, g : ...``) binds every
        name in its ``names`` tuple, so several names may resolve to
        the same statement. ``define`` where-blocks are searched after
        their enclosing statement.
        """
        local = self.find_qiec_local(name, line=line, col=col)
        if local is not None:
            return local
        binding = self.find_qiec_binding(name, line=line, col=col)
        if binding is not None:
            return binding.declaration
        return _find_non_qiec_decl_in(self.module.statements, name)

    def find_computation_splice(self, name: str) -> SpliceDecl | None:
        """Find the local source splice that produced a checked computation.

        Parameters
        ----------
        name
            The computation's unqualified source name.

        Returns
        -------
        SpliceDecl or None
            The authored invocation at the origin recorded by the checker.
        """
        module = self.qiec_module
        if module is None or not name.isidentifier():
            return None
        origin = next(
            (item.origin for item in module.computations if item.name == name),
            None,
        )
        if origin is None or origin.file != self.uri:
            return None
        return self.splice_at(origin.line, origin.column)

    @property
    def generated_declarations(self) -> tuple[GeneratedDeclaration, ...]:
        """The checked declarations produced by this document's splices.

        Returns
        -------
        tuple[GeneratedDeclaration, ...]
            The generated statements in the document's own scope. A flat
            module locates imported splices outside the root document.
        """
        if self.compiler is None:
            return ()
        positions = {
            (item.line, item.col)
            for item in self.module.statements
            if isinstance(item, SpliceDecl)
        }
        return tuple(
            item
            for item in self.compiler.qiec_generated_declarations
            if (item.provenance.site_line, item.provenance.site_col) in positions
        )

    def splice_at(self, line: int, col: int) -> SpliceDecl | None:
        """Find an authored splice by its one-based line and byte column.

        Parameters
        ----------
        line, col
            The source location recorded for the splice during checking.

        Returns
        -------
        SpliceDecl or None
            The matching invocation, when it belongs to this document.
        """
        return next(
            (
                statement
                for statement in self.module.statements
                if isinstance(statement, SpliceDecl)
                and (statement.line, statement.col) == (line, col)
            ),
            None,
        )

    def inferred_experiment_type(self, binder: QiecLocalBinding) -> str | None:
        """Return the checked carrier of a let binding in an experiment."""
        return self._experiment_types.get((binder.line, binder.col))

    def _experiment_at(self, offset: int) -> _ExperimentScope | None:
        return next(
            (scope for scope in self._experiments if scope.start <= offset < scope.end),
            None,
        )

    def _source_position(self, line: int, col: int | None) -> tuple[int, int]:
        """Return the byte offset and column for an LSP source position."""
        lines = self.source.split("\n")
        byte_col = len(lines[line][:col].encode("utf-8")) if line < len(lines) else 0
        offset = sum(len(text.encode("utf-8")) + 1 for text in lines[:line])
        return offset + byte_col, byte_col

    def find_qiec_local(
        self,
        name: str,
        *,
        line: int | None,
        col: int | None = None,
    ) -> QiecLocalDecl | None:
        """Resolve the innermost QIEC binder visible at a source position."""

        if line is None:
            return None
        visible = self.visible_qiec_locals(line=line, col=col)
        local = next(
            (
                local
                for local in reversed(visible)
                if getattr(local, "name", None) == name
            ),
            None,
        )
        if local is not None and self._experiments and col is not None:
            offset, source_col = self._source_position(line, col)
            if self._experiment_at(offset) is not None and not (
                _position_covers_name(local, line + 1, source_col)
                or any(
                    name == spelling
                    and start <= source_col < start + len(spelling.encode())
                    for start, spelling in self._experiment_references.get(line + 1, ())
                )
            ):
                return None
        return local

    def visible_qiec_locals(
        self,
        *,
        line: int,
        col: int | None = None,
    ) -> tuple[QiecLocalDecl, ...]:
        """Return lexical QIEC binders visible at an LSP source position.

        The tuple is ordered outermost-to-innermost. Shadowed spellings remain
        in the tuple so navigation can retain declaration identity; callers
        presenting completion should keep the last declaration for each name.
        """

        source_line = line + 1
        if self._experiments:
            offset, source_col = self._source_position(line, col)
            experiment = self._experiment_at(offset)
            if experiment is not None:
                return experiment.visible(offset, source_line, source_col)
        owner = _top_level_statement_at(self.module.statements, source_line)
        if owner is None:
            return ()
        source_lines = self.source.splitlines()
        if line >= len(source_lines):
            return ()
        source_col = len(source_lines[line][:col].encode("utf-8"))
        visible: list[QiecLocalDecl] = []

        if isinstance(owner, ProgramDecl):
            from quivers.dsl.program_templates import (
                runtime_program_parameters,
                static_program_parameters,
            )

            runtime_parameters = runtime_program_parameters(owner)
            visible.extend(
                local
                for local in (
                    *static_program_parameters(owner),
                    *runtime_parameters,
                )
                if _binder_has_entered_scope(local, source_line, source_col)
            )
            visible.extend(
                _visible_step_locals(
                    owner.draws,
                    source_lines,
                    source_line,
                    source_col,
                    frozenset(parameter.name for parameter in runtime_parameters),
                )
            )
        elif isinstance(owner, QiecFamilyDecl):
            visible.extend(
                local
                for local in (*owner.parameters, *owner.indices)
                if _binder_has_entered_scope(local, source_line, source_col)
            )
            constructor = next(
                (
                    candidate
                    for candidate in owner.constructors
                    if candidate.line == source_line
                ),
                None,
            )
            if constructor is not None:
                visible.extend(
                    local
                    for local in constructor.binders
                    if _binder_has_entered_scope(local, source_line, source_col)
                )
        elif isinstance(owner, QiecEffectDecl):
            visible.extend(
                local
                for local in owner.binders
                if _binder_has_entered_scope(local, source_line, source_col)
            )
            operation = next(
                (
                    candidate
                    for candidate in owner.operations
                    if candidate.line == source_line
                ),
                None,
            )
            if operation is not None:
                visible.extend(
                    local
                    for local in operation.binders
                    if _binder_has_entered_scope(local, source_line, source_col)
                )
        elif isinstance(owner, QiecHandlerDecl):
            visible.extend(
                local
                for local in owner.binders
                if _binder_has_entered_scope(local, source_line, source_col)
            )
            # A clause's binders and parameters, and the locals of its
            # body, are visible from the clause's own line to the line
            # before the next clause.
            clauses = sorted(owner.clauses, key=lambda clause: clause.line)
            for index, clause in enumerate(clauses):
                following = (
                    clauses[index + 1].line if index + 1 < len(clauses) else None
                )
                if source_line < clause.line or (
                    following is not None and source_line >= following
                ):
                    continue
                if isinstance(clause, QiecHandlerOperationClause):
                    visible.extend(
                        local
                        for local in (*clause.binders, *clause.parameters)
                        if _binder_has_entered_scope(local, source_line, source_col)
                    )
                elif isinstance(clause, QiecHandlerReturnClause):
                    if _binder_has_entered_scope(
                        clause.binder, source_line, source_col
                    ):
                        visible.append(clause.binder)
                body = getattr(clause, "body", None)
                if body is not None:
                    visible.extend(
                        _visible_computation_locals(body, source_line, source_col)
                    )
        elif isinstance(owner, QiecComputationDecl):
            visible.extend(
                local
                for local in (*owner.binders, *owner.parameters)
                if _binder_has_entered_scope(local, source_line, source_col)
            )
            visible.extend(
                _visible_computation_locals(owner.body, source_line, source_col)
            )
        elif isinstance(owner, QiecInterpretationDecl):
            binder = self._mapped_index_binder(owner, source_lines)
            if binder is not None and (
                _position_covers_name(binder, source_line, source_col)
                or (
                    source_line == owner.carrier.line
                    and owner.carrier.col <= source_col
                )
            ):
                visible.append(binder)
        return tuple(visible)

    def _mapped_index_binder(
        self, declaration: QiecInterpretationDecl, source_lines: list[str]
    ) -> QiecIndexBinder | None:
        """Find the declared name and target sort of a reindexed carrier binder.

        Parameters
        ----------
        declaration
            The interpretation containing the map and binder options.
        source_lines
            The authored document's lines, used to locate the option value.

        Returns
        -------
        QiecIndexBinder or None
            The named static index, when its options resolve to a map.
        """
        options = {option.key: option for option in declaration.options}
        mapped = options.get("mapped")
        reindex = options.get("reindex")
        if (
            mapped is None
            or reindex is None
            or not isinstance(mapped.value, OptionName)
            or not isinstance(reindex.value, OptionName)
            or not 1 <= mapped.line <= len(source_lines)
        ):
            return None
        name = mapped.value.value
        position = (
            source_lines[mapped.line - 1]
            .encode("utf-8")
            .find(name.encode("utf-8"), mapped.col + len(mapped.key))
        )
        if position < 0:
            return None

        maps = {
            statement.name: statement.target
            for statement in self.module.statements
            if isinstance(statement, QiecIndexMapDecl)
        }
        target = maps.get(reindex.value.value)
        if target is None and self.flat_module is not None:
            map_name = next(
                (
                    option.value.value
                    for item in self.flat_module.statements
                    if isinstance(item, QiecInterpretationDecl)
                    and item.name == declaration.name
                    for option in item.options
                    if option.key == "reindex" and isinstance(option.value, OptionName)
                ),
                None,
            )
            target = next(
                (
                    item.target
                    for item in self.flat_module.statements
                    if isinstance(item, QiecIndexMapDecl) and item.name == map_name
                ),
                None,
            )
        if target is None:
            return None
        return QiecIndexBinder(
            name=name,
            sort=target.with_(name=source_spelling(target.name)),
            line=mapped.line,
            col=position,
        )

    def find_qiec_binding(
        self,
        name: str,
        *,
        line: int | None = None,
        col: int | None = None,
    ) -> QiecBinding | None:
        """Resolve a QIEC identity, using source context when needed.

        Operation names are scoped by their effect interfaces. At a source
        position, a lexical ``instance.operation`` request, an operation
        declaration, or a handler clause supplies the missing owner. Without
        that context, ambiguous bare member names deliberately do not resolve.
        """

        candidates = qiec_binding_candidates(self.module, name)
        if len(candidates) <= 1:
            return candidates[0] if candidates else None
        if line is None:
            return qiec_binding_map(self.module).get(name)

        source_lines = self.source.splitlines()
        source_line = source_lines[line] if line < len(source_lines) else ""
        if col is not None:
            name_start = min(col, len(source_line))
            while name_start > 0 and _is_ident_char(source_line[name_start - 1]):
                name_start -= 1
            prefix = source_line[:name_start]
            qualifier = re.search(
                r"([A-Za-z_][A-Za-z0-9_]*)\s*\.\s*$",
                prefix,
            )
            if qualifier is not None:
                owner = qualifier.group(1)
                qualified = qiec_binding_map(self.module).get(f"{owner}.{name}")
                if qualified is not None:
                    return qualified
                instance = qiec_binding_map(self.module).get(owner)
                if instance is not None and isinstance(
                    instance.declaration, QiecEffectInstanceDecl
                ):
                    effect_name = instance.declaration.effect.name
                    qualified = qiec_binding_map(self.module).get(
                        f"{effect_name}.{name}"
                    )
                    if qualified is not None:
                        return qualified

        source_line_number = line + 1
        declared_here = [
            binding
            for binding in candidates
            if getattr(binding.declaration, "line", 0) == source_line_number
        ]
        if len(declared_here) == 1:
            return declared_here[0]

        owner = _top_level_statement_at(self.module.statements, source_line_number)
        if owner is not None:
            owner_name = getattr(owner, "name", None)
            if isinstance(owner, QiecHandlerDecl):
                owner_name = owner.effect.name
            if isinstance(owner_name, str):
                qualified = qiec_binding_map(self.module).get(f"{owner_name}.{name}")
                if qualified is not None:
                    return qualified
        return None

    def _index_symbols(self, tree: ParseTree, names: FileNames, module: Module) -> None:
        """Index every declared and referenced symbol of an enumerated object.

        Parameters
        ----------
        tree : ParseTree
            The document's parse.
        names : FileNames
            Its name occurrences.
        module : Module
            Its walked module, whose objects resolve the owners.
        """
        statements = module.statements
        sites: list[SymbolSite] = []

        def site(start: int, end: int, owner: str, symbol: str) -> None:
            root = enumerated_root(statements, owner)
            if root is None:
                return
            symbols = enumerated_symbols(statements, root)
            if symbol not in symbols:
                return
            line, column = tree.line_col_at(start)
            sites.append(
                SymbolSite(
                    line=line - 1,
                    start=column,
                    end=column + end - start,
                    owner=owner,
                    root=root,
                    symbol=symbol,
                    index=symbols.index(symbol),
                    count=len(symbols),
                )
            )

        for vid in tree.vertices:
            kind = tree.kind(vid)
            if kind == "symbol_name":
                start, end = _byte_span(tree, vid)
                text = tree.source[start:end].decode("utf-8")
                owner, spelled = text.split('."', 1)
                member = start + len(owner.encode("utf-8")) + 1
                site(member, end, owner, unquote_member('"' + spelled))
            elif kind == "object_decl":
                value = tree.field(vid, "value")
                if value is None or tree.kind(value) != "enum_set_literal":
                    continue
                for name in tree.fields(vid, "names"):
                    first, last = _byte_span(tree, name)
                    owner = tree.source[first:last].decode("utf-8")
                    for element in tree.fields(value, "elements"):
                        start, end = _byte_span(tree, element)
                        spelled = tree.source[start:end].decode("utf-8")
                        declared = len(sites)
                        site(start, end, owner, unquote_member(spelled))
                        if len(sites) > declared:
                            entry = sites[-1]
                            self._symbol_declarations.setdefault(
                                (entry.root, entry.symbol), entry
                            )
        for occurrence in names.occurrences:
            parts = split_member(occurrence.text)
            if occurrence.role != "reference" or occurrence.local or parts is None:
                continue
            owner, member = parts
            site(
                occurrence.end - len(member.encode("utf-8")),
                occurrence.end,
                owner,
                member,
            )
        for entry in sites:
            self._symbol_sites.setdefault(entry.line, []).append(entry)

    def symbol_at(self, line: int, col: int) -> SymbolSite | None:
        """The symbol of an enumerated object spelled at a position.

        Parameters
        ----------
        line : int
            The 0-based line.
        col : int
            The 0-based character column.

        Returns
        -------
        SymbolSite or None
            The site covering the position: a reference ``Sigma.a`` or
            ``Sigma."tʃ"`` (its member part) or an element of the object's
            declaration; None elsewhere.
        """
        sites = self._symbol_sites.get(line)
        if not sites:
            return None
        byte_col = len(self.source.splitlines()[line][:col].encode("utf-8"))
        return next(
            (entry for entry in sites if entry.start <= byte_col < entry.end), None
        )

    def symbol_declaration(self, root: str, symbol: str) -> SymbolSite | None:
        """Where an enumerated object declares one of its symbols.

        Parameters
        ----------
        root : str
            The enumerated object.
        symbol : str
            The symbol.

        Returns
        -------
        SymbolSite or None
            The element of the object's ``{...}`` declaration, or None when
            the document does not declare it.
        """
        return self._symbol_declarations.get((root, symbol))

    def character_column(self, line: int, byte_col: int) -> int:
        """The character column of a byte column of a line.

        Parameters
        ----------
        line : int
            The 0-based line.
        byte_col : int
            A byte offset into the line's UTF-8 encoding.

        Returns
        -------
        int
            The number of characters before it.
        """
        text = self.source.splitlines()[line]
        return len(text.encode("utf-8")[:byte_col].decode("utf-8"))

    def is_member_at(self, line: int, col: int) -> bool:
        """Return whether this position selects a value's member."""
        spans = self._member_spans.get(line)
        if not spans:
            return False
        byte_col = len(self.source.splitlines()[line][:col].encode("utf-8"))
        return any(start <= byte_col < end for start, end in spans)

    def name_at_position(self, line: int, col: int) -> str | None:
        """Return the identifier naming a declaration or local at the position."""
        lines = self.source.splitlines()
        if line >= len(lines):
            return None
        text = lines[line]
        if col > len(text):
            return None
        # Expand left and right to grab the identifier characters.
        i = col
        while i > 0 and _is_ident_char(text[i - 1]):
            i -= 1
        j = col
        while j < len(text) and _is_ident_char(text[j]):
            j += 1
        if j <= i or self.is_member_at(line, i):
            return None
        return text[i:j] or None

    def qualified_name_at_position(self, line: int, col: int) -> str | None:
        """The ``owner.member`` spelling covering a position, if any.

        Parameters
        ----------
        line : int
            The 0-based line.
        col : int
            The 0-based column.

        Returns
        -------
        str | None
            ``owner.member`` when the identifier at the position is the
            member of such a spelling, as the operation of a
            ``perform instance.operation(...)`` request is; ``None``
            when the identifier stands alone.
        """
        lines = self.source.splitlines()
        if line >= len(lines):
            return None
        text = lines[line]
        i = col
        while i > 0 and _is_ident_char(text[i - 1]):
            i -= 1
        j = col
        while j < len(text) and _is_ident_char(text[j]):
            j += 1
        if j <= i or i == 0 or text[i - 1] != ".":
            return None
        k = i - 1
        while k > 0 and _is_ident_char(text[k - 1]):
            k -= 1
        owner = text[k : i - 1]
        if not owner:
            return None
        return f"{owner}.{text[i:j]}"

    def scoped_path_at_position(self, line: int, col: int) -> str | None:
        """The ``::`` scope path covering a position, up to its segment.

        Parameters
        ----------
        line : int
            The 0-based line.
        col : int
            The 0-based column.

        Returns
        -------
        str | None
            ``prog::site`` when the identifier at the position is a
            segment of such a path, cut after that segment: the cursor
            on ``z`` in ``lda::z::w`` gives ``lda::z``. ``None`` when
            the identifier is not part of a ``::`` path.
        """
        lines = self.source.splitlines()
        if line >= len(lines):
            return None
        text = lines[line]
        if col > len(text):
            return None
        i = col
        while i > 0 and (_is_ident_char(text[i - 1]) or text[i - 1] == ":"):
            i -= 1
        j = col
        while j < len(text) and _is_ident_char(text[j]):
            j += 1
        spelled = text[i:j].lstrip(":")
        if "::" not in spelled:
            return None
        segments = spelled.split("::")
        if any(not segment or ":" in segment for segment in segments):
            return None
        return spelled


def decl_names(stmt: Statement) -> tuple[str, ...]:
    """Every name bound by ``stmt``.

    Plural-name declarations (``morphism f, g : ...``, ``object A, B :
    ...``, ``category NP, S``) carry a ``names`` tuple and bind one
    name per entry; single-name declarations carry ``name``;
    expression-only statements (``export``) bind nothing.
    """
    names = getattr(stmt, "names", None)
    if isinstance(names, tuple):
        return tuple(n for n in names if isinstance(n, str))
    single = getattr(stmt, "name", None)
    if isinstance(single, str):
        return (single,)
    return ()


def _find_non_qiec_decl_in(
    statements: tuple[Statement, ...], name: str
) -> object | None:
    for stmt in statements:
        if name in decl_names(stmt):
            return stmt
        if isinstance(stmt, DefineDecl):
            nested = _find_non_qiec_decl_in(stmt.where, name)
            if nested is not None:
                return nested
    return None


def _step_binder_names(step: ProgramStep) -> tuple[str, ...]:
    """The names a program step binds.

    Parameters
    ----------
    step : ProgramStep
        The step.

    Returns
    -------
    tuple[str, ...]
        The bound names, in source order; empty for a step that binds
        none.
    """
    if isinstance(step, SampleStep | ObserveStep):
        return step.vars
    if isinstance(step, MarginalizeStep):
        return (step.var,)
    if isinstance(step, LetStep | CallStep):
        return (step.name,)
    return ()


def _visible_step_locals(
    steps: tuple[ProgramStep, ...],
    source_lines: list[str],
    source_line: int,
    source_col: int,
    runtime_parameters: frozenset[str],
) -> tuple[QiecLocalBinding, ...]:
    """Return the program step binders visible at a source position.

    A step's names are in scope from the line after the step, and at
    their own tokens. A step's right-hand side reads the names bound
    before it, and an observation of a runtime parameter uses that
    parameter's binding. The binders of a marginalization's scope are
    visible after them in the same way.

    Parameters
    ----------
    steps : tuple[ProgramStep, ...]
        The program's steps, in source order.
    source_lines : list[str]
        The document's lines.
    source_line : int
        The 1-based line of the position.
    source_col : int
        The 0-based byte column of the position.
    runtime_parameters : frozenset[str]
        The names bound in the program's runtime telescope.

    Returns
    -------
    tuple[QiecLocalBinding, ...]
        One binding per visible name, with the line and byte column of
        its binding token, outermost first.
    """
    visible: list[QiecLocalBinding] = []
    for step in steps:
        line = getattr(step, "line", 0)
        if not line or line > len(source_lines):
            continue
        encoded = source_lines[line - 1].encode("utf-8")
        cursor = len(source_lines[line - 1][: getattr(step, "col", 0)].encode("utf-8"))
        for name in _step_binder_names(step):
            match = re.compile(
                rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])".encode()
            ).search(encoded, cursor)
            if match is None:
                continue
            cursor = match.end()
            if isinstance(step, ObserveStep) and name in runtime_parameters:
                continue
            binding = QiecLocalBinding(name=name, line=line, col=match.start())
            if source_line > line or _position_covers_name(
                binding, source_line, source_col
            ):
                visible.append(binding)
        if isinstance(step, MarginalizeStep):
            visible.extend(
                _visible_step_locals(
                    step.scope,
                    source_lines,
                    source_line,
                    source_col,
                    runtime_parameters,
                )
            )
    return tuple(visible)


def _visible_computation_locals(
    computation: QiecComputation,
    source_line: int,
    source_col: int,
) -> tuple[QiecLocalDecl, ...]:
    """Return lexically visible local binders along one source-position path."""

    if isinstance(computation, QiecBindComputation):
        then_line = getattr(computation.then, "line", 0)
        if then_line and source_line >= then_line:
            return (
                computation.binder,
                *_visible_computation_locals(computation.then, source_line, source_col),
            )
        if _position_covers_name(computation.binder, source_line, source_col):
            return (computation.binder,)
        return _visible_computation_locals(computation.first, source_line, source_col)
    if isinstance(computation, QiecPatternBinding | QiecPatternBind):
        then_line = getattr(computation.then, "line", 0)
        if then_line and source_line >= then_line:
            return (
                *pattern_bound_names(computation.pattern),
                *_visible_computation_locals(computation.then, source_line, source_col),
            )
        if isinstance(computation, QiecPatternBind):
            return _visible_computation_locals(
                computation.first, source_line, source_col
            )
        return ()
    if isinstance(computation, QiecSequenceComputation):
        then_line = getattr(computation.then, "line", 0)
        child = (
            computation.then
            if then_line and source_line >= then_line
            else computation.first
        )
        return _visible_computation_locals(child, source_line, source_col)
    if isinstance(computation, QiecHandleComputation):
        return _visible_computation_locals(computation.body, source_line, source_col)
    if isinstance(computation, QiecIfComputation):
        otherwise_line = getattr(computation.otherwise, "line", 0)
        branch = (
            computation.otherwise
            if otherwise_line and source_line >= otherwise_line
            else computation.then
        )
        return _visible_computation_locals(branch, source_line, source_col)
    if isinstance(computation, QiecCaseComputation):
        # Motive indices scope only over the motive result on the case line;
        # branches receive fresh constructor-pattern statics instead.
        if computation.motive is not None and source_line == computation.motive.line:
            return tuple(
                binder
                for binder in computation.motive.indices
                if _binder_has_entered_scope(binder, source_line, source_col)
            )
        eligible = [
            branch for branch in computation.branches if branch.line <= source_line
        ]
        if not eligible:
            return ()
        branch = max(eligible, key=lambda candidate: candidate.line)
        branch_locals: tuple[QiecLocalDecl, ...] = tuple(
            binder
            for binder in pattern_bound_names(branch.pattern)
            if _binder_has_entered_scope(binder, source_line, source_col)
        )
        return (
            *branch_locals,
            *_visible_computation_locals(branch.body, source_line, source_col),
        )
    return ()


def _binder_has_entered_scope(
    binder: QiecLocalDecl,
    source_line: int,
    source_col: int,
) -> bool:
    """Whether ``binder`` has been declared by the requested position."""

    binder_line = getattr(binder, "line", 0)
    binder_col = getattr(binder, "col", 0)
    return binder_line < source_line or (
        binder_line == source_line and binder_col <= source_col
    )


def _position_covers_name(
    binder: QiecLocalDecl,
    source_line: int,
    source_col: int,
) -> bool:
    """Whether the cursor covers a binder's own declaration token."""

    name = getattr(binder, "name", "")
    binder_line = getattr(binder, "line", 0)
    binder_col = getattr(binder, "col", 0)
    return (
        bool(name)
        and source_line == binder_line
        and binder_col <= source_col <= binder_col + len(name)
    )


def _top_level_statement_at(
    statements: tuple[Statement, ...], source_line: int
) -> Statement | None:
    """Return the top-level statement whose source span contains ``source_line``."""

    located = sorted(
        (statement for statement in statements if getattr(statement, "line", 0)),
        key=lambda statement: getattr(statement, "line", 0),
    )
    current: Statement | None = None
    for statement in located:
        if getattr(statement, "line", 0) > source_line:
            break
        current = statement
    return current


def _byte_span(tree: ParseTree, vid: str) -> tuple[int, int]:
    """The source bytes a vertex spans.

    Parameters
    ----------
    tree : ParseTree
        The parse.
    vid : str
        A vertex.

    Returns
    -------
    tuple of int
        Its start and end byte offsets.
    """
    consts = tree.consts(vid)
    return int(consts["start-byte"]), int(consts["end-byte"])


def _is_ident_char(c: str) -> bool:
    return c.isalnum() or c == "_"


_POSITION_PATTERN = re.compile(r"line\s+(\d+),\s*col\s+(\d+)")


def _extract_position(msg: str) -> tuple[int, int]:
    """``(line, col)`` extraction from a `ParseError` message.

    The parser's syntax-error messages carry ``line L, col C`` with a
    1-based line and a 0-based column; walker-invariant messages carry
    no position, in which case ``(0, 0)`` selects the whole-file span.
    """
    m = _POSITION_PATTERN.search(msg)
    if m:
        return int(m.group(1)), int(m.group(2))
    return 0, 0


__all__ = []
