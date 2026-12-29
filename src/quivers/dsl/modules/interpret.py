"""Static interpretation of a module graph into one flat program.

Compilation never sees modules. Every module of the graph is walked into
statements whose names are already resolved, and the statements are
concatenated, dependencies first, into one flat `Module`, so the compiler,
the reference machine, and every transpile target see a single, fully
qualified program.

A module reached only through ``meta import`` serves the meta phase: its
computations, families, index sorts, and meta declarations enter the flat
program as meta declarations and its other declarations do not enter it.

A declaration of the root module keeps its name; a declaration of any
other module is named by the module and its name, ``syntax.lambda:Term``
(`quivers.qiec.names.module_qualified`). A module reached along two
import paths is walked once, so its declarations appear once. The
imported modules' lines are numbered after the root's, and the
`SourceMap` maps a line of the flat program back to its file.

A builtin an imported module's body names stays the bare name it is
written as, the spelling a root declaration of that name keeps too. The
flat module records the imported modules' lines and the builtins their
code names (`Module.imported`), and the lowering reads such a name on those
lines without the root's declarations (`quivers.dsl._import_scope`), so it
is the builtin there.
"""

from __future__ import annotations

from pathlib import Path

import didactic.api as dx

from quivers._values import ValueModel
from quivers.dsl.ast_nodes import (
    MODULE_STATEMENT_TYPES,
    ExportDecl,
    MetaDecl,
    CallStep,
    LetExprCall,
    LetExprVar,
    QiecIndexName,
    QiecTypeName,
    TypeName,
    Module,
    ProgramDecl,
    QiecComputationDecl,
    QiecFamilyDecl,
    QiecIndexDecl,
    QiecRelationDecl,
    SpliceDecl,
    Statement,
    StaticAssertDecl,
)
from quivers.dsl.modules.elaborate import (
    ast_children,
    at_line,
    LawObligation,
    ModuleSystem,
    merged_spellings,
    uses_module_language,
)
from quivers.dsl.modules.errors import SourceLocation, module_error
from quivers.dsl.modules.graph import ModuleGraph
from quivers.dsl.modules.identity import (
    HoleModule,
    ModuleIdentity,
    flat_name,
    module_display,
)
from quivers.dsl.modules.interface import ModuleInterface
from quivers.dsl.modules.quoted_names import (
    NameParameters,
    NameResolver,
    module_name_resolver,
    resolve_quoted_names,
)
from quivers.dsl.modules.resolve import CheckedModule, Symbol
from quivers.dsl.parser._registry import NameUse, NameView
from quivers.dsl.ast_nodes.module import (
    ImportedCode,
    ImportedModule,
    LineSpan,
    Spellings,
)
from quivers.dsl.ast_nodes.notation import OpenNotationDecl
from quivers.dsl.notation.elaborate import has_notation_surface
from quivers.dsl.notation.scoping import (
    ModuleNotations,
    root_spellings,
    scope_module_notation,
)
from quivers.dsl.parser.core import walk_tree
from quivers.dsl.parser.scopes import admits_kinds
from quivers.dsl.syntax_extension import SyntaxExtensionError, compose_syntaxes
from quivers.qiec.names import member_name, split_module


class SourceSpan(dx.Model):
    """The lines one module occupies in a flat program.

    Attributes
    ----------
    module : ModuleIdentity
        The module.
    label : str
        Its file (or label).
    first_line : int
        The first flat line of the module.
    line_count : int
        How many lines it has.
    """

    module: ModuleIdentity
    label: str
    first_line: int
    line_count: int


class SourceMap(dx.Model):
    """Maps a line of a flat program to its module's file and line.

    Attributes
    ----------
    spans : tuple[SourceSpan, ...]
        Each module's lines; the root's start at line 1.
    """

    spans: tuple[SourceSpan, ...] = ()

    def locate(self, line: int, column: int = 0) -> SourceLocation | None:
        """The source location of a flat line.

        Parameters
        ----------
        line : int
            A 1-based line of the flat program.
        column : int
            The column, passed through.

        Returns
        -------
        SourceLocation | None
            The file and the line in it, or ``None`` for line 0 (no
            location) or a line outside every module.
        """
        for span in self.spans:
            if span.first_line <= line < span.first_line + span.line_count:
                return SourceLocation(
                    file=span.label,
                    line=line - span.first_line + 1,
                    column=column,
                )
        return None

    def module_at(self, line: int) -> ModuleIdentity | None:
        """The module a flat line belongs to.

        Parameters
        ----------
        line : int
            A 1-based flat line.

        Returns
        -------
        ModuleIdentity | None
            The module, or ``None`` outside every module.
        """
        for span in self.spans:
            if span.first_line <= line < span.first_line + span.line_count:
                return span.module
        return None


class CheckSite(dx.Model):
    """Generated code of the checking program that witnesses a match.

    Attributes
    ----------
    line : int
        The witness's line in the checking program (past every source
        line).
    message : str
        The mismatch the witness reports when it does not check.
    location : SourceLocation
        Where the match is required.
    """

    line: int
    message: str
    location: SourceLocation


class FlatProgram(ValueModel):
    """The module graph interpreted as one program.

    Attributes
    ----------
    module : Module
        The flat program: every module's statements, dependencies first,
        with every name resolved.
    root : ModuleIdentity
        The root module.
    source_map : SourceMap
        Where each flat line comes from.
    interfaces : tuple[ModuleInterface, ...]
        Every module's interface, in dependency order.
    checking : Module | None
        For a program that uses signatures, functors, sealing, or module
        parameters, the *checking program*: the same declarations, except
        that the abstract items of functor parameters and sealed modules
        are declarations of their own, generic code is included once at
        those, and every signature match is witnessed by generated code.
        It is compiled to check the module layer and discarded.
    checks : tuple[CheckSite, ...]
        The witnesses of the checking program.
    laws : tuple[LawObligation, ...]
        The laws of signatures that matching modules owe, checked once the
        program is compiled.
    unfilled : tuple[HoleModule, ...]
        The holes the root needs that no link fills. The checking program
        checks the package with them abstract; the run-time program then
        holds only the modules that need none of them, and compiling it
        is refused.
    """

    module: Module
    root: ModuleIdentity
    source_map: SourceMap
    interfaces: tuple[ModuleInterface, ...] = ()
    checking: Module | None = None
    checks: tuple[CheckSite, ...] = ()
    laws: tuple[LawObligation, ...] = ()
    unfilled: tuple[HoleModule, ...] = ()

    def interface(self, identity: ModuleIdentity) -> ModuleInterface:
        """One module's interface.

        Parameters
        ----------
        identity : ModuleIdentity
            The module.

        Returns
        -------
        ModuleInterface
            Its interface.

        Raises
        ------
        KeyError
            If the module is not part of the program.
        """
        for interface in self.interfaces:
            if interface.identity == identity:
                return interface
        raise KeyError(identity)

    @property
    def root_name(self) -> str:
        """The root module's path, which its declarations' identities derive from.

        Returns
        -------
        str
            The dotted module path, the one an importer of the root names
            it by.
        """
        return module_display(self.root)

    @property
    def root_interface(self) -> ModuleInterface:
        """The root module's interface.

        Returns
        -------
        ModuleInterface
            What an importer of the root would see.
        """
        return self.interface(self.root)


def symbol_flat_name(symbol: Symbol, root: ModuleIdentity) -> str:
    """The flat-program name of a module-level name.

    Parameters
    ----------
    symbol : Symbol
        The name and its declaring module.
    root : ModuleIdentity
        The root of the program.

    Returns
    -------
    str
        The bare name for a root declaration; ``module:name`` otherwise.
    """
    if symbol.module == root:
        return symbol.name
    return flat_name(symbol.module, symbol.name)


def name_view(
    checked: CheckedModule, root: ModuleIdentity, line_offset: int
) -> NameView:
    """The view one module's walk reads its names through.

    Parameters
    ----------
    checked : CheckedModule
        The resolved module.
    root : ModuleIdentity
        The program's root.
    line_offset : int
        Added to the module's lines.

    Returns
    -------
    NameView
        Each resolved token's flat reference and member split.
    """
    uses: list[NameUse] = []
    opened: list[NameUse] = []
    for resolution in checked.resolutions:
        if resolution.role == "import":
            continue
        if resolution.opened and resolution.symbol is not None:
            opened.append(
                NameUse(
                    start=resolution.start,
                    end=resolution.end,
                    reference=symbol_flat_name(resolution.symbol, root),
                )
            )
            continue
        if resolution.symbol is None:
            original = checked.source.text.encode("utf-8")[
                resolution.start : resolution.end
            ].decode("utf-8")
            segments = original.split(".")
            uses.append(
                NameUse(
                    start=resolution.start,
                    end=resolution.end,
                    reference=".".join(segments[: len(segments) - resolution.members]),
                    members=resolution.members,
                )
            )
            continue
        reference = symbol_flat_name(resolution.symbol, root)
        if resolution.path:
            reference = member_name(reference, *resolution.path)
        uses.append(
            NameUse(
                start=resolution.start,
                end=resolution.end,
                reference=reference,
                members=resolution.members,
            )
        )
    return NameView(uses=tuple(uses), line_offset=line_offset, opened=tuple(opened))


def _line_count(text: str) -> int:
    return text.count("\n") + 1


def _imported_code(graph: ModuleGraph, spans: list[SourceSpan]) -> ImportedCode | None:
    """The flat lines of the imported modules and the builtins they name.

    Parameters
    ----------
    graph : ModuleGraph
        The checked graph.
    spans : list[SourceSpan]
        Each module's lines, the root's first and the imported modules'
        following them without a gap.

    Returns
    -------
    ImportedCode | None
        The lines from the first after the root's to the last of the last
        imported module, with the head of every reference an imported
        module writes that names nothing the module declares in the
        reference's namespace (`quivers.dsl.parser.scopes.admits_kinds`), binds, or
        resolves to a module-level name: the builtins its code names; and
        the flat-name prefixes of the graph's source modules, the root's
        first, with the lines of each and the modules it can reach. ``None``
        when the root imports nothing.
    """
    if len(spans) < 2:
        return None
    builtins: set[str] = set()
    for identity in graph.order:
        if identity == graph.root:
            continue
        checked = graph.checked[identity]
        names = checked.names
        resolved = {resolution.start for resolution in checked.resolutions}
        declared: dict[str, set[str]] = {}
        for declaration in (*names.declarations, *names.nested_declarations):
            declared.setdefault(declaration.name, set()).add(declaration.kind)
        for region in names.regions:
            for parameter in region.parameters:
                declared.setdefault(parameter.name, set()).add("module")
        for occurrence in (*names.occurrences, *names.nested):
            if (
                occurrence.role != "reference"
                or occurrence.local
                or occurrence.start in resolved
            ):
                continue
            head = occurrence.text.split(".", 1)[0]
            if head not in declared or not admits_kinds(occurrence, declared[head]):
                builtins.add(head)
    last = spans[-1]
    return ImportedCode(
        lines=LineSpan(
            first=spans[1].first_line, last=last.first_line + last.line_count - 1
        ),
        builtins=tuple(sorted(builtins)),
        sources=tuple(
            module_display(identity)
            for identity in (
                graph.root,
                *(item for item in graph.order if item != graph.root),
            )
        ),
        modules=tuple(
            ImportedModule(
                name=module_display(span.module),
                lines=LineSpan(
                    first=span.first_line, last=span.first_line + span.line_count - 1
                ),
                imports=_reachable(graph, span.module),
            )
            for span in spans
        ),
    )


def _reachable(graph: ModuleGraph, identity: ModuleIdentity) -> tuple[str, ...]:
    """The modules and holes a module's code can reach.

    Parameters
    ----------
    graph : ModuleGraph
        The checked graph.
    identity : ModuleIdentity
        A source module of it.

    Returns
    -------
    tuple[str, ...]
        The paths of everything it imports, directly or not, sorted. What a
        hole is filled with is not followed: the hole's own path stands for
        it.
    """
    reached: set[ModuleIdentity] = set()
    pending = list(graph.imports_of(identity))
    while pending:
        current = pending.pop()
        if current in reached:
            continue
        reached.add(current)
        if current in graph.checked:
            pending.extend(graph.imports_of(current))
    return tuple(sorted(module_display(item) for item in reached))


class _Hygiene:
    """Resolve the quoted names of one module's meta code.

    Parameters
    ----------
    graph : ModuleGraph
        The checked graph.
    identity : ModuleIdentity
        The module whose statements are resolved.
    line_offset : int
        How far the module's lines are shifted in the flat program.
    names : NameParameters
        The name parameters of the computations of this module and of
        every module before it.
    """

    def __init__(
        self,
        graph: ModuleGraph,
        identity: ModuleIdentity,
        line_offset: int,
        names: NameParameters,
    ) -> None:
        self.graph = graph
        self.identity = identity
        self.line_offset = line_offset
        self.names = names
        self._resolver: NameResolver | None = None

    def apply(self, statement: Statement) -> Statement:
        """A statement with its quoted names resolved where it was written.

        Parameters
        ----------
        statement : Statement
            A statement of the module.

        Returns
        -------
        Statement
            A meta declaration, splice, or static assertion of a file-level
            module with each quoted name resolved in the module's scope
            (`quivers.dsl.modules.quoted_names`); any other statement
            unchanged. A module an application or a sealing produces has no
            file scope; its meta code is its source module's, resolved there.
        """
        if isinstance(statement, QiecRelationDecl):
            return self._anchor_table(statement)
        if (
            isinstance(statement, SpliceDecl)
            and "declared_payloads" not in self.names.computations
        ):
            # Before concatenating files, require the selector to denote
            # a computation this file's text declares: a public computation
            # of a dependency can mention instances private to that module.
            for arg in statement.arguments:
                if (
                    isinstance(arg, LetExprCall)
                    and arg.func == "declared_payloads"
                    and arg.args
                    and isinstance(arg.args[0], LetExprVar)
                ):
                    source = self.graph.checked.get(self.identity)
                    if source is None or not self._declared_here(arg.args[0].name):
                        raise module_error(
                            "name-unknown",
                            "declared_payloads requires a computation declared in this file",
                            SourceLocation(
                                file=source.source.label
                                if source is not None
                                else "<module>",
                                line=max(arg.line - self.line_offset, 1),
                                column=arg.col,
                            ),
                        )
        if (
            not isinstance(statement, MetaDecl | SpliceDecl | StaticAssertDecl)
            or self.identity not in self.graph.checked
        ):
            return statement
        if self._resolver is None:
            self._resolver = module_name_resolver(
                self.graph, self.identity, self.line_offset
            )
        return resolve_quoted_names(statement, self._resolver, names=self.names)

    def _declared_here(self, name: str) -> bool:
        """Whether a flat name is declared by this file's text.

        A member of the file, of a module the file declares, or of an
        application of a functor the file declares is written in the file,
        since an application's members are its functor's body.

        Parameters
        ----------
        name : str
            A resolved flat-program name.

        Returns
        -------
        bool
            Whether the declaration's text is in this file.
        """
        module, _ = split_module(name)
        if module is None:
            return self.identity == self.graph.root
        home = module_display(self.identity)
        return module == home or module.startswith(f"{home}.")

    def _anchor_table(self, statement: QiecRelationDecl) -> QiecRelationDecl:
        """A table-backed relation of a dependency, read beside its own file.

        The flat program is compiled against the root module's file, so a
        relative ``from`` path of a relation an imported module declares
        is made absolute here, against the directory of the file that
        declares it.

        Parameters
        ----------
        statement : QiecRelationDecl
            A relation declaration of this module.

        Returns
        -------
        QiecRelationDecl
            The declaration, its table path absolute when it is relative,
            the module is not the root, and the module was read from a
            file; otherwise unchanged.
        """
        if (
            statement.source is None
            or self.identity == self.graph.root
            or Path(statement.source).is_absolute()
        ):
            return statement
        loaded = self.graph.loaded.get(self.identity)
        if loaded is None:
            return statement
        declaring = Path(loaded.source.label)
        if not declaring.is_file():
            return statement
        anchored = declaring.resolve().parent / statement.source
        return statement.with_(source=str(anchored))


def meta_only_modules(graph: ModuleGraph) -> frozenset[ModuleIdentity]:
    """The modules of a graph that serve its meta phase only.

    A module serves the meta phase alone when the root reaches it, and
    every path from the root to it crosses a ``meta import``. An import of a
    hole reaches the hole's filler. A module the root does not reach at
    all, such as the filler of a hole no module imports, is not meta code:
    the ``link`` that brings it into the program is run-time code, so it is
    checked against its hole's signature as run-time code, like every other
    filler.

    Parameters
    ----------
    graph : ModuleGraph
        The loaded graph.

    Returns
    -------
    frozenset[ModuleIdentity]
        The modules reached, but only through meta imports.
    """
    run_time = _reached(graph, through_meta=False)
    reached = _reached(graph, through_meta=True)
    return frozenset(
        identity
        for identity in graph.order
        if identity in reached and identity not in run_time
    )


def _reached(graph: ModuleGraph, *, through_meta: bool) -> frozenset[ModuleIdentity]:
    """The modules the root of a graph reaches along its imports.

    Parameters
    ----------
    graph : ModuleGraph
        The loaded graph.
    through_meta : bool
        Whether ``meta import`` edges are followed too.

    Returns
    -------
    frozenset[ModuleIdentity]
        The root and every module reached, each import of a filled hole
        reaching the hole's filler.
    """
    reached: set[ModuleIdentity] = {graph.root}
    pending = [graph.root]
    fillings = graph.fillings()
    while pending:
        identity = pending.pop()
        for resolved in graph.checked[identity].imports:
            if resolved.record.meta and not through_meta:
                continue
            target = resolved.module
            if isinstance(target, HoleModule):
                filler = fillings.get(target)
                if filler is None:
                    continue
                target = filler
            if target not in reached:
                reached.add(target)
                pending.append(target)
    return frozenset(reached)


def refuse_unfilled(flat: FlatProgram, file_path: str) -> None:
    """Refuse a flat program that needs a hole no link fills.

    Such a program is checked through its checking program, but has no
    run-time program to compile or run.

    Parameters
    ----------
    flat : FlatProgram
        The interpreted module graph.
    file_path : str
        The root module's file.

    Raises
    ------
    ModuleError
        With code ``hole-unfilled`` naming every unfilled hole.
    """
    if flat.unfilled:
        raise module_error(
            "hole-unfilled",
            "the program needs holes no link fills: "
            + ", ".join(".".join(hole.path) for hole in flat.unfilled)
            + "; fill each with `link <hole> = <module>`",
            SourceLocation(file=file_path),
        )


def interpret(graph: ModuleGraph) -> FlatProgram:
    """Interpret a checked module graph as one flat program.

    Parameters
    ----------
    graph : ModuleGraph
        The loaded, checked graph.

    Returns
    -------
    FlatProgram
        The flat program and its source map.
    """
    root_source = graph.loaded[graph.root].source
    spans = [
        SourceSpan(
            module=graph.root,
            label=root_source.label,
            first_line=1,
            line_count=_line_count(root_source.text),
        )
    ]
    next_line = 1 + _line_count(root_source.text)
    offsets: dict[ModuleIdentity, int] = {graph.root: 0}
    for identity in graph.order:
        if identity == graph.root:
            continue
        source = graph.loaded[identity].source
        offsets[identity] = next_line - 1
        spans.append(
            SourceSpan(
                module=identity,
                label=source.label,
                first_line=next_line,
                line_count=_line_count(source.text),
            )
        )
        next_line += _line_count(source.text)
    statements: list[Statement] = []
    tests = ()
    experiments = ()
    phase_one = meta_only_modules(graph)
    interfaces = {
        identity: graph.checked[identity].interface for identity in graph.order
    }
    if uses_module_language(graph):
        return _interpret_module_language(
            graph, offsets, phase_one, interfaces, spans, next_line
        )
    names = NameParameters()
    for identity in graph.order:
        loaded = graph.loaded[identity]
        checked = graph.checked[identity]
        loaded.tree.set_view(name_view(checked, graph.root, offsets[identity]))
        walked = walk_tree(loaded.tree, checked.names, loaded.source.label)
        if has_notation_surface(walked):
            scoped, scoped_tests = scope_module_notation(
                walked.statements,
                walked.tests,
                ModuleNotations(checked, interfaces, graph.root),
            )
            if identity != graph.root:
                # A dependency's activations scoped its own quotations; only
                # the root's decide the program's printing.
                scoped = tuple(
                    item for item in scoped if not isinstance(item, OpenNotationDecl)
                )
            walked = walked.with_(statements=scoped, tests=scoped_tests)
        is_root = identity == graph.root
        names = names.learn(walked.statements)
        hygiene = _Hygiene(graph, identity, offsets[identity], names)
        for statement in walked.statements:
            if isinstance(statement, MODULE_STATEMENT_TYPES):
                continue
            if not is_root and isinstance(statement, ExportDecl):
                continue
            if identity in phase_one:
                meta = _meta_declaration(statement)
                if meta is not None:
                    statements.append(hygiene.apply(meta))
                continue
            statements.append(hygiene.apply(statement))
        if is_root:
            tests = walked.tests
            experiments = walked.experiments
    spellings = root_spellings(statements, graph.checked[graph.root])
    if spellings is not None:
        statements.append(spellings)
    return FlatProgram(
        module=_extended(
            Module(
                statements=tuple(statements),
                tests=tests,
                experiments=experiments,
                imported=_imported_code(graph, spans),
                spellings=file_spellings(graph, offsets),
            ),
            spans,
        ),
        root=graph.root,
        source_map=SourceMap(spans=tuple(spans)),
        interfaces=tuple(graph.checked[identity].interface for identity in graph.order),
    )


def _extended(module: Module, spans: list[SourceSpan]) -> Module:
    """Compose the syntaxes of a flat program with those they extend.

    Parameters
    ----------
    module : Module
        The flat program.
    spans : list[SourceSpan]
        The lines of its modules.

    Returns
    -------
    Module
        The program with its extensions composed
        (`quivers.dsl.syntax_extension.compose_syntaxes`).

    Raises
    ------
    ModuleError
        With code ``syntax-extension``, at the offending declaration, if an
        extension is no signature over the syntaxes it extends; a
        declaration it conflicts with is named in the message and listed
        as related.
    """
    try:
        return compose_syntaxes(module)
    except SyntaxExtensionError as error:
        source_map = SourceMap(spans=tuple(spans))

        def place(line: int, column: int) -> SourceLocation:
            found = source_map.locate(line, column)
            if found is None:
                raise TypeError(f"flat line {line} is in no module")
            return found

        raise module_error(
            "syntax-extension",
            error.describe(lambda line, column: place(line, column).render()),
            place(error.line, error.col),
            related=tuple(place(*position) for position, _ in error.related),
        ) from error


def _meta_declaration(statement: Statement) -> MetaDecl | None:
    """The meta declaration a statement of a meta-only module contributes.

    A meta-only module serves the meta phase of the modules that reach it.
    Its computations, families, and index sorts become meta declarations,
    and the declarations it already writes as ``meta`` stay meta
    declarations. Its other statements have no meta-phase meaning.

    Parameters
    ----------
    statement : Statement
        A statement of a module reached only through meta imports.

    Returns
    -------
    MetaDecl or None
        The meta declaration, or ``None`` for a statement that does not
        enter the meta phase.
    """
    if isinstance(statement, MetaDecl):
        return statement
    if isinstance(statement, QiecComputationDecl | QiecFamilyDecl | QiecIndexDecl):
        return MetaDecl(declaration=statement, line=statement.line, col=statement.col)
    return None


def _assemble(
    graph: ModuleGraph,
    files: list[tuple[ModuleIdentity, list[Statement]]],
    phase_one: frozenset[ModuleIdentity],
    interfaces: dict[ModuleIdentity, ModuleInterface],
) -> list[Statement]:
    """Concatenate the files' statements of an elaborated program.

    Elaboration has already scoped each region's notation lexically.
    """
    statements: list[Statement] = []
    names = NameParameters()
    for identity, emitted in files:
        names = names.learn(emitted)
        hygiene = _Hygiene(graph, identity, 0, names)
        for statement in emitted:
            if identity in phase_one:
                meta = _meta_declaration(statement)
                if meta is not None:
                    statements.append(hygiene.apply(meta))
                continue
            statements.append(hygiene.apply(statement))
    return statements


def _place_programs(
    statements: list[Statement], programs: list[ProgramDecl]
) -> list[Statement]:
    """Insert programs into a flat program where their headers are declared.

    Programs are compiled in order, so a program follows every declaration
    its header names and precedes every program that draws from it. Each
    program goes right after the last statement declaring a name its
    header mentions, and before the first program after that point.

    Parameters
    ----------
    statements : list[Statement]
        The flat program.
    programs : list[ProgramDecl]
        The programs to insert, in order.

    Returns
    -------
    list[Statement]
        The flat program with the programs inserted.
    """
    placed = list(statements)
    for program in programs:
        mentioned = _header_names(program)
        position = 0
        for index, statement in enumerate(placed):
            if _declared_names(statement) & mentioned:
                position = index + 1
        while position < len(placed) and not isinstance(placed[position], ProgramDecl):
            position += 1
        placed.insert(position, program)
    return placed


def _header_names(program: ProgramDecl) -> frozenset[str]:
    """The names a program's header mentions."""
    found: set[str] = set()
    stack: list[dx.Model] = [
        program.domain,
        program.codomain,
        *program.value_parameters,
        *(program.type_params or ()),
        *program.binders,
    ]
    while stack:
        node = stack.pop()
        if isinstance(node, TypeName | QiecTypeName | QiecIndexName):
            found.add(node.name)
        stack.extend(ast_children(node))
    return frozenset(found)


def _declared_names(statement: Statement) -> frozenset[str]:
    """The names a flat statement declares."""
    fields = statement.model_dump()
    names = fields.get("names")
    if isinstance(names, list | tuple):
        return frozenset(item for item in names if isinstance(item, str))
    name = fields.get("name")
    return frozenset({name}) if isinstance(name, str) else frozenset()


def file_spellings(graph: ModuleGraph, offsets: dict[ModuleIdentity, int]) -> Spellings:
    """How each file of a graph without module language writes what it reaches.

    Parameters
    ----------
    graph : ModuleGraph
        The loaded, checked graph.
    offsets : dict[ModuleIdentity, int]
        Each file's first flat line, less one.

    Returns
    -------
    Spellings
        One record per file, read from its scope as module elaboration
        reads a file region's (`ModuleSystem.scope_spelling`).
    """
    system = ModuleSystem(graph, offsets)
    return merged_spellings(
        [system.scope_spelling(system.context(identity)) for identity in graph.order]
    )


def _interpret_module_language(
    graph: ModuleGraph,
    offsets: dict[ModuleIdentity, int],
    phase_one: frozenset[ModuleIdentity],
    interfaces: dict[ModuleIdentity, ModuleInterface],
    spans: list[SourceSpan],
    next_line: int,
) -> FlatProgram:
    """Interpret a graph whose modules use signatures, functors, or sealing.

    Elaboration (`quivers.dsl.modules.elaborate`) builds both the run-time
    program and the checking program; witnesses of the checking program
    get lines past every source line, so a diagnostic at one names its
    match.
    """
    system = ModuleSystem(graph, offsets)
    runtime_files, _ = system.program("runtime")
    runtime = _assemble(graph, runtime_files, phase_one, interfaces)
    spellings = root_spellings(runtime, graph.checked[graph.root])
    if spellings is not None:
        runtime.append(spellings)
    checking_files, skolems = system.program("checking")
    # Signatures are registered before any computation body is lowered. Check
    # each match before a linked caller can fail on the mismatched item.
    checking = [item for item in skolems if not isinstance(item, ProgramDecl)]
    checks: list[CheckSite] = []
    # A program witness calls the matched program, so it follows the
    # declarations a program draws from.
    programs: list[Statement] = []
    for index, witness in enumerate(system.witnesses):
        line = next_line + index
        for generated in witness.statements:
            statement = (
                at_line(generated, line)
                if isinstance(generated, QiecComputationDecl)
                else generated.with_(line=line)
            )
            if isinstance(statement, ProgramDecl):
                programs.append(
                    statement.with_(
                        draws=tuple(
                            step.with_(line=line, call=step.call.with_(line=line))
                            if isinstance(step, CallStep)
                            else step.with_(line=line)
                            for step in statement.draws
                        )
                    )
                )
            else:
                checking.append(statement)
        checks.append(
            CheckSite(line=line, message=witness.message, location=witness.location)
        )
    checking.extend(_assemble(graph, checking_files, phase_one, interfaces))
    # An interpretation at an argument is checked after the one at the
    # parameter it is an instance of, whose refusals name the clause.
    for witness in system.interpretations:
        line = next_line + len(checks)
        checking.extend(at_line(statement, line) for statement in witness.statements)
        checks.append(
            CheckSite(line=line, message=witness.message, location=witness.location)
        )
    checking = _place_programs(
        checking, [item for item in skolems if isinstance(item, ProgramDecl)]
    )
    checking.extend(programs)
    spellings = system.spellings()
    return FlatProgram(
        module=_extended(
            Module(
                statements=tuple(runtime),
                tests=system.tests,
                experiments=system.experiments,
                imported=_imported_code(graph, spans),
                specialized=tuple(system.specialized),
                spellings=spellings,
            ),
            spans,
        ),
        root=graph.root,
        source_map=SourceMap(spans=tuple(spans)),
        interfaces=tuple(graph.checked[identity].interface for identity in graph.order),
        checking=_extended(
            Module(
                statements=tuple(checking),
                imported=_imported_code(graph, spans),
                checking=True,
                specialized=tuple(system.checking_specialized),
                spellings=spellings,
                abstract=(*system.abstract, *system.bound_folds),
                deduction_families=tuple(system.deduction_families),
                bounds=tuple(system.bounds.values()),
            ),
            spans,
        ),
        checks=tuple(checks),
        laws=tuple(system.laws),
        unfilled=tuple(
            hole
            for hole in graph.hole_closure().get(graph.root, ())
            if hole not in graph.links
        ),
    )


__all__ = [
    "refuse_unfilled",
    "CheckSite",
    "FlatProgram",
    "SourceMap",
    "SourceSpan",
    "interpret",
    "meta_only_modules",
    "name_view",
    "symbol_flat_name",
]
