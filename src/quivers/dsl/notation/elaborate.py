"""Elaborating quotations into the values and patterns they stand for.

A quotation is read against the notations active where it stands, expanded
hygienically to a de Bruijn term, and then written as the ordinary surface
syntax of that term: a constructor tree of the signature's families, each
variable the sort's variable constructor ``Sig.S.var(i)``, and each
antiquotation the host value it splices. The ordinary elaborator then
checks the result like hand-written code, so an antiquotation of the wrong
type is refused where it is written. A spliced value that must be weakened
past a binder its author cannot see is bound first with the generated
``Sig.S.shift.V``; a pattern cannot weaken, so such a pattern is refused.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import didactic.api as dx


from quivers.dsl.ast_nodes import (
    LetExprCall,
    LetExprLiteral,
    LetExprNode,
    LetExprString,
    LetExprVar,
    Module,
    QiecAnnotatedValue,
    QiecBindComputation,
    QiecCallComputation,
    QiecComputation,
    QiecComputationDecl,
    QiecConstructorPattern,
    QiecLiteralPattern,
    QiecLocalBinding,
    QiecNamePattern,
    QiecPattern,
    QiecReturnComputation,
    QiecTypeApplication,
    QiecTypeExpr,
    QiecTypeName,
    QiecWildcardPattern,
    Statement,
    SyntaxDecl,
    TestDecl,
)
from quivers.dsl.ast_nodes.notation import (
    NameSpelling,
    NameSpellingsDecl,
    NotationDecl,
    OpenNotationDecl,
    QiecQuotation,
    QiecQuotationPattern,
)
from quivers.dsl.compiler.structural import (
    _signature_from_declaration,
    syntax_refusal,
)
from quivers.dsl.compiler._prelude import CompileError
from quivers.dsl.notation.code import CODE_FAMILIES, code_quotation
from quivers.dsl.notation.enforest import (
    ParseAntiquote,
    Reading,
    ParseName,
    SortKey,
    enforest,
)
from quivers.dsl.notation.hygiene import (
    CoreAntiquote,
    CoreApply,
    CoreBinding,
    CoreLeaf,
    CoreNode,
    CoreVariable,
    core_term,
    expand_reading,
    variable_sorts,
)
from quivers.dsl.notation.table import (
    NotationTable,
    SyntaxInfo,
    build_table,
    describe_notation,
    fail,
    written_member,
)
from quivers.dsl.notation.show import printer_statements
from quivers.dsl.notation.syntax_values import SyntaxValue
from quivers.dsl.notation.tokens import read_quotation
from quivers.dsl.parser.core import parse
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.syntax_extension import SyntaxExtensionError, compose_syntaxes
from quivers.qiec.names import member_name, split_module
from quivers.structural.binding import Binding
from quivers.structural.families import family_name, variable_name
from quivers.structural.signature import Term


class NotationProgram:
    """The notations and signatures of a program, and the tables they form.

    Parameters
    ----------
    notations : Mapping[str, NotationDecl]
        Every notation declaration, by flat name.
    syntaxes : Mapping[str, SyntaxInfo]
        Every binding signature, by flat name.
    files : Mapping[str, str]
        The file each notation is declared in.
    """

    def __init__(
        self,
        notations: Mapping[str, NotationDecl],
        syntaxes: Mapping[str, SyntaxInfo],
        files: Mapping[str, str],
    ) -> None:
        self.notations = dict(notations)
        self.syntaxes = dict(syntaxes)
        self.files = dict(files)
        self._tables: dict[tuple[str, ...], NotationTable] = {}

    def table(
        self, active: tuple[str, ...], *, file: str, line: int, col: int
    ) -> NotationTable:
        """The table of a set of active notations.

        Parameters
        ----------
        active : tuple[str, ...]
            The flat names of the active notations, in activation order.
        file : str
            The file of the point that needs it.
        line, col : int
            That point's location.

        Returns
        -------
        NotationTable
            The table, built once per set.

        Raises
        ------
        QiecDiagnosticError
            If no notation is active, or the active notations do not form a
            table.
        """
        if not active:
            raise fail(
                "no notation is active here; activate one with `open notation N`",
                file=file,
                line=line,
                col=col,
            )
        found = self._tables.get(active)
        if found is None:
            found = build_table(
                active,
                self.notations,
                self.syntaxes,
                self.files,
                file=file,
                line=line,
                col=col,
            )
            self._tables[active] = found
        return found

    def sort_of_type(self, type_expr: QiecTypeExpr) -> SortKey:
        """The signature sort a type names, if it names one.

        Parameters
        ----------
        type_expr : QiecTypeExpr
            A type.

        Returns
        -------
        SortKey
            ``(signature, sort)`` when the type is a signature family.
        """
        if isinstance(type_expr, QiecTypeName):
            name = type_expr.name
        elif isinstance(type_expr, QiecTypeApplication) and not type_expr.arguments:
            name = type_expr.constructor
        else:
            return None
        for info in self.syntaxes.values():
            for sort in info.signature.sorts_t:
                key = info.key(sort.name)
                if family_name(*key) == name:
                    return key
        return None


class Quoted(dx.Model):
    """A quotation read and expanded.

    Parameters
    ----------
    core : CoreNode
        Its meaning.
    syntax : str
        The flat name of its signature, empty for a bare antiquotation.
    sort : str
        Its sort, empty for a bare antiquotation.
    context : tuple[str, ...]
        The names of its free variables, outermost first.
    context_sorts : tuple[str, ...]
        The sort of each, empty for a name it does not use.
    reading : Reading | None
        How it was read, for tooling.
    """

    core: CoreNode
    syntax: str = ""
    sort: str = ""
    context: tuple[str, ...] = ()
    context_sorts: tuple[str, ...] = ()
    reading: Reading | None = None

    def term(self) -> Term:
        """The host term of a quotation that splices nothing.

        Returns
        -------
        Term
            The de Bruijn term.
        """
        return core_term(self.core)

    @property
    def bindings(self) -> tuple[Binding, ...]:
        """The name and the sort of each free variable, outermost first."""
        return tuple(zip(self.context, self.context_sorts, strict=True))


def read_quoted(
    quotation: QiecQuotation | QiecQuotationPattern,
    program: NotationProgram,
    active: tuple[str, ...],
    expected: SortKey,
    *,
    file: str,
) -> Quoted:
    """Read and expand one quotation.

    Parameters
    ----------
    quotation : QiecQuotation | QiecQuotationPattern
        The quotation.
    program : NotationProgram
        The program's notations.
    active : tuple[str, ...]
        The notations active where it stands.
    expected : SortKey
        The sort an annotation gives it, if any.
    file : str
        The file, for diagnostics.

    Returns
    -------
    Quoted
        Its meaning and sort.

    Raises
    ------
    QiecDiagnosticError
        If it does not read, reads two ways, does not resolve, or its sort
        is decided by nothing.
    """
    table = program.table(active, file=file, line=quotation.line, col=quotation.col)
    text = read_quotation(quotation.items, table, file=file)
    reading = enforest(
        text.tokens, table, expected, file=file, line=quotation.line, col=quotation.col
    )
    context = tuple(name.text for name in text.context)
    if reading.sort:
        info = table.syntax(reading.syntax)
        sort = reading.sort
    elif expected is not None:
        info = table.syntax(expected[0])
        sort = expected[1]
    elif isinstance(reading.node, ParseAntiquote) and not context:
        return Quoted(
            core=CoreAntiquote(
                antiquote=reading.node.token.antiquote, syntax="", sort=""
            ),
            context=context,
            reading=reading,
        )
    else:
        candidates = [
            (info, sort)
            for info in table.syntaxes
            for sort in sorted(variable_sorts(info))
            if info.is_object(sort) and info.key(sort) == (info.name, sort)
        ]
        if isinstance(reading.node, ParseName):
            name = reading.node.token.text
            constants = [
                (table.syntax(info.name), constructor.codomain)
                for info in table.syntaxes
                for constructor in info.declared
                if not constructor.arity and written_member(constructor) == name
            ]
            if constants and name not in context:
                candidates = constants
        if len(candidates) != 1:
            raise fail(
                "nothing in the quotation decides its sort; annotate it, as in "
                "`([| ... |] : Sig.S)`",
                file=file,
                line=quotation.line,
                col=quotation.col,
            )
        info, sort = candidates[0]
    core, sorts = expand_reading(
        reading.node, table, info, sort, text.context, file=file
    )
    return Quoted(
        core=core,
        syntax=info.name,
        sort=sort,
        context=context,
        context_sorts=sorts,
        reading=reading,
    )


# ---------------------------------------------------------------------------
# surface syntax of a meaning


type Hoist = Callable[[CoreAntiquote, LetExprNode], LetExprNode]
"""Binds a weakened splice before the statement and returns its name."""


def _antiquoted(antiquote: CoreAntiquote) -> LetExprNode:
    written = antiquote.antiquote
    if written.value is not None:
        return written.value
    assert written.name is not None
    return LetExprVar(name=written.name, line=written.line, col=written.col)


def core_value(core: CoreNode, hoist: Hoist, *, line: int, col: int) -> LetExprNode:
    """The surface value of a meaning.

    Parameters
    ----------
    core : CoreNode
        The meaning.
    hoist : Hoist
        Binds a splice that must be weakened.
    line, col : int
        The quotation's location, given to the nodes it becomes.

    Returns
    -------
    LetExprNode
        A constructor tree over the signature's families.
    """
    if isinstance(core, CoreAntiquote):
        value = _antiquoted(core)
        if core.shifts:
            return hoist(core, value)
        return value
    if isinstance(core, CoreVariable):
        return LetExprCall(
            func=variable_name(core.syntax, core.sort),
            args=(LetExprLiteral(value=core.index, integral=True, line=line, col=col),),
            line=line,
            col=col,
        )
    if isinstance(core, CoreLeaf):
        if core.is_text:
            return LetExprString(value=core.text, line=line, col=col)
        return LetExprLiteral(value=core.number, integral=True, line=line, col=col)
    if isinstance(core, CoreBinding):
        return core_value(core.body, hoist, line=line, col=col)
    assert isinstance(core, CoreApply)
    if not core.args:
        return LetExprVar(name=core.path, line=line, col=col)
    return LetExprCall(
        func=core.path,
        args=tuple(core_value(a, hoist, line=line, col=col) for a in core.args),
        line=line,
        col=col,
    )


def core_pattern(core: CoreNode, *, file: str, line: int, col: int) -> QiecPattern:
    """The surface pattern of a meaning.

    Parameters
    ----------
    core : CoreNode
        The meaning of a pattern quotation.
    file : str
        The file, for diagnostics.
    line, col : int
        The quotation's location.

    Returns
    -------
    QiecPattern
        A constructor pattern; a variable matches the sort's variable
        constructor at its index, and ``$x`` binds ``x``.

    Raises
    ------
    QiecDiagnosticError
        If an antiquotation lies under a binder its author cannot see, so
        the matched subterm would have to be strengthened.
    """
    if isinstance(core, CoreAntiquote):
        written = core.antiquote
        if core.shifts:
            raise fail(
                f"`${written.name}` lies under a binder a notation introduces, which "
                "a pattern cannot strengthen past; match the expansion with "
                "constructor patterns",
                file=file,
                line=written.line,
                col=written.col,
            )
        assert written.name is not None
        if written.name == "_":
            return QiecWildcardPattern(line=written.line, col=written.col)
        return QiecNamePattern(name=written.name, line=written.line, col=written.col)
    if isinstance(core, CoreVariable):
        return QiecConstructorPattern(
            constructor=variable_name(core.syntax, core.sort),
            arguments=(
                QiecLiteralPattern(
                    value=LetExprLiteral(
                        value=core.index, integral=True, line=line, col=col
                    ),
                    line=line,
                    col=col,
                ),
            ),
            line=line,
            col=col,
        )
    if isinstance(core, CoreLeaf):
        value: LetExprNode = (
            LetExprString(value=core.text, line=line, col=col)
            if core.is_text
            else LetExprLiteral(value=core.number, integral=True, line=line, col=col)
        )
        return QiecLiteralPattern(value=value, line=line, col=col)
    if isinstance(core, CoreBinding):
        # A binding field holds its body in the extended scope; the bound
        # variables have no names in the host program, so the field is
        # matched directly.
        return core_pattern(core.body, file=file, line=line, col=col)
    assert isinstance(core, CoreApply)
    return QiecConstructorPattern(
        constructor=core.path,
        arguments=tuple(
            core_pattern(a, file=file, line=line, col=col) for a in core.args
        ),
        line=line,
        col=col,
    )


# ---------------------------------------------------------------------------
# rewriting a module


class _Rewriter:
    """Replace every quotation of a statement by its elaboration."""

    def __init__(
        self,
        program: NotationProgram,
        active: tuple[str, ...],
        *,
        file: str,
    ) -> None:
        self.program = program
        self.active = active
        self.file = file
        self.counter = 0

    def statement(self, statement: Statement) -> Statement:
        sink: list[tuple[str, QiecCallComputation]] = []
        rewritten = self.node(statement, sink)
        if sink:
            self.refuse_hoist(sink)
        assert isinstance(rewritten, Statement)
        return rewritten

    def refuse_hoist(self, sink: list[tuple[str, QiecCallComputation]]) -> None:
        _, call = sink[0]
        raise fail(
            "this splice must be weakened past a binder a notation introduces, "
            "which a computation body does; quote it inside a computation",
            file=self.file,
            line=call.line,
            col=call.col,
        )

    def quotation(
        self,
        quotation: QiecQuotation,
        expected: SortKey,
        sink: list[tuple[str, QiecCallComputation]],
    ) -> LetExprNode:
        active = quotation.notations if quotation.scoped else self.active
        quoted = read_quoted(quotation, self.program, active, expected, file=self.file)

        def hoist(antiquote: CoreAntiquote, value: LetExprNode) -> LetExprNode:
            family = family_name(antiquote.syntax, antiquote.sort)
            current = value
            for step in antiquote.shifts:
                shift = member_name(family, "shift", step.sort)
                self.counter += 1
                name = f"__spliced_{self.counter}"
                sink.append(
                    (
                        name,
                        QiecCallComputation(
                            callee=shift,
                            arguments=(
                                current,
                                LetExprLiteral(value=step.cutoff, integral=True),
                                LetExprLiteral(value=step.amount, integral=True),
                            ),
                            line=antiquote.antiquote.line,
                            col=antiquote.antiquote.col,
                        ),
                    )
                )
                current = LetExprVar(
                    name=name,
                    line=antiquote.antiquote.line,
                    col=antiquote.antiquote.col,
                )
            return current

        value = core_value(quoted.core, hoist, line=quotation.line, col=quotation.col)
        return self.splices(value, sink)

    def splices(
        self, value: LetExprNode, sink: list[tuple[str, QiecCallComputation]]
    ) -> LetExprNode:
        rewritten = self.node(value, sink)
        assert isinstance(rewritten, LetExprNode)
        return rewritten

    def node(
        self,
        node: SyntaxValue,
        sink: list[tuple[str, QiecCallComputation]],
    ) -> SyntaxValue:
        if isinstance(node, tuple):
            return tuple(self.node(item, sink) for item in node)
        if not isinstance(node, dx.Model):
            return node
        if (
            isinstance(node, QiecAnnotatedValue)
            and isinstance(node.value, QiecQuotation)
            and isinstance(node.type_expr, QiecTypeName)
            and node.type_expr.name in CODE_FAMILIES
        ):
            quoted = code_quotation(node.value, node.type_expr.name, file=self.file)
            return node.with_(value=self.splices(quoted, sink))
        if isinstance(node, QiecAnnotatedValue) and isinstance(
            node.value, QiecQuotation
        ):
            expected = self.program.sort_of_type(node.type_expr)
            return node.with_(value=self.quotation(node.value, expected, sink))
        if isinstance(node, QiecQuotation):
            return self.quotation(node, None, sink)
        if isinstance(node, QiecQuotationPattern):
            active = node.notations if node.scoped else self.active
            quoted = read_quoted(node, self.program, active, None, file=self.file)
            return core_pattern(
                quoted.core, file=self.file, line=node.line, col=node.col
            )
        if isinstance(node, QiecComputation):
            own: list[tuple[str, QiecCallComputation]] = []
            changes = self.fields(node, own)
            rewritten = node.with_(**changes) if changes else node
            for name, call in reversed(own):
                rewritten = QiecBindComputation(
                    binder=QiecLocalBinding(name=name, line=call.line, col=call.col),
                    first=call,
                    then=rewritten,
                    line=call.line,
                    col=call.col,
                )
            return rewritten
        changes = self.fields(node, sink)
        return node.with_(**changes) if changes else node

    def fields(
        self, node: dx.Model, sink: list[tuple[str, QiecCallComputation]]
    ) -> dict[str, SyntaxValue]:
        changes: dict[str, SyntaxValue] = {}
        for name in type(node).__field_specs__:
            value = getattr(node, name)
            rewritten = self.node(value, sink)
            if rewritten is not value:
                changes[name] = rewritten
        return changes


def has_notation_surface(module: Module) -> bool:
    """Whether a module declares, opens, or quotes notation.

    Parameters
    ----------
    module : Module
        A parsed module.

    Returns
    -------
    bool
        True when some statement or test holds notation surface.
    """
    pending: list[SyntaxValue] = [*module.statements, *module.tests]
    while pending:
        node = pending.pop()
        if isinstance(
            node,
            NotationDecl
            | OpenNotationDecl
            | NameSpellingsDecl
            | QiecQuotation
            | QiecQuotationPattern,
        ):
            return True
        if isinstance(node, tuple):
            pending.extend(node)
        elif isinstance(node, dx.Model):
            pending.extend(getattr(node, name) for name in type(node).__field_specs__)
    return False


def notation_program(
    statements: Sequence[Statement],
    files: Mapping[str, str] | None = None,
    *,
    file: str,
) -> NotationProgram:
    """The notations and signatures a program declares.

    Parameters
    ----------
    statements : Sequence[Statement]
        The program's statements.
    files : Mapping[str, str] | None
        The file each notation is declared in; ``file`` for every notation
        not listed.
    file : str
        The program's file.

    Returns
    -------
    NotationProgram
        Its notations and signatures.

    Raises
    ------
    QiecDiagnosticError
        If a syntax of the program does not build.
    """
    statements = _composed(Module(statements=tuple(statements)), file).statements
    from_files = dict(files or {})
    notations: dict[str, NotationDecl] = {}
    syntaxes: dict[str, SyntaxInfo] = {}
    for statement in statements:
        if isinstance(statement, NotationDecl):
            notations[statement.name] = statement
            from_files.setdefault(statement.name, file)
        elif isinstance(statement, SyntaxDecl):
            try:
                signature = _signature_from_declaration(statement)
            except CompileError as error:
                raise syntax_refusal(error, file) from error
            syntaxes[statement.name] = SyntaxInfo(
                name=statement.name, signature=signature
            )
    return NotationProgram(notations, syntaxes, from_files)


def _composed(module: Module, file_path: str) -> Module:
    """A module with its extensions of syntaxes composed.

    Parameters
    ----------
    module : Module
        The module.
    file_path : str
        The path recorded on diagnostics.

    Returns
    -------
    Module
        The module (`quivers.dsl.syntax_extension.compose_syntaxes`).

    Raises
    ------
    QiecDiagnosticError
        With code ``qvr-syntax-extension`` if an extension is no signature
        over the syntaxes it extends.
    """
    try:
        return compose_syntaxes(module)
    except SyntaxExtensionError as error:
        raise QiecDiagnosticError(
            str(error),
            code="qvr-syntax-extension",
            file=file_path,
            line=error.line,
            column=error.col,
        ) from error


def expand_notation(module: Module, *, file_path: str) -> Module:
    """Elaborate every quotation of a module and drop its notation statements.

    A quotation whose module scoping already named its active notations
    uses them; any other reads the notations the ``open notation``
    statements before it activate, in this module.

    Parameters
    ----------
    module : Module
        A parsed (or flat) module.
    file_path : str
        Its file, for diagnostics.

    Returns
    -------
    Module
        The module with every quotation replaced by the value or pattern it
        stands for, and without notation declarations or ``open
        notation`` statements.

    Raises
    ------
    QiecDiagnosticError
        If an ``open notation`` names no notation of the module, or a
        quotation does not elaborate.
    """
    if not has_notation_surface(module):
        return module
    module = _composed(module, file_path)
    program = notation_program(module.statements, file=file_path)
    active: tuple[str, ...] = ()
    opened_at = (0, 0)
    statements: list[Statement] = []
    for statement in module.statements:
        if isinstance(statement, OpenNotationDecl):
            targets = statement.notations or (statement.target,)
            for target in targets:
                if target not in program.notations:
                    raise fail(
                        f"`{statement.target}` names no notation of this module",
                        file=file_path,
                        line=statement.line,
                        col=statement.col,
                    )
                if target not in active:
                    active = (*active, target)
            opened_at = (statement.line, statement.col)
            continue
        if isinstance(statement, NameSpellingsDecl):
            continue
        if isinstance(statement, NotationDecl):
            program.table(
                (statement.name,),
                file=file_path,
                line=statement.line,
                col=statement.col,
            )
            continue
        statements.append(
            _Rewriter(program, active, file=file_path).statement(statement)
        )
    tests: list[TestDecl] = []
    for test in module.tests:
        rewriter = _Rewriter(program, active, file=file_path)
        sink: list[tuple[str, QiecCallComputation]] = []
        rewritten = rewriter.node(test, sink)
        if sink:
            rewriter.refuse_hoist(sink)
        assert isinstance(rewritten, TestDecl)
        tests.append(rewritten)
    line, col = opened_at
    printers = (
        printer_statements(
            program.table(active, file=file_path, line=line, col=col),
            line=line,
            col=col,
        )
        if active
        else ()
    )
    return module.with_(statements=(*statements, *printers), tests=tuple(tests))


def describe_active(active: Sequence[str]) -> str:
    """The active notations for messages.

    Parameters
    ----------
    active : Sequence[str]
        Flat notation names.

    Returns
    -------
    str
        Each notation with its module.
    """
    return ", ".join(describe_notation(name) for name in active)


__all__ = [
    "NotationProgram",
    "Quoted",
    "core_pattern",
    "core_value",
    "describe_active",
    "expand_notation",
    "has_notation_surface",
    "name_spellings",
    "notation_program",
    "parse_quotation",
    "render_core",
    "scope_local_notation",
    "quote",
    "read_quoted",
]


def parse_quotation(text: str) -> QiecQuotation:
    """Read the text of a quotation's contents into its token tree.

    Parameters
    ----------
    text : str
        What stands between ``[|`` and ``|]``, on one line.

    Returns
    -------
    QiecQuotation
        The quotation, unscoped.

    Raises
    ------
    ParseError
        If the text is not a token tree.
    """
    module = parse(f"define __quoted() : Unit !{{}} =\n    return [| {text} |]\n")
    (declaration,) = module.statements
    assert isinstance(declaration, QiecComputationDecl)
    body = declaration.body
    assert isinstance(body, QiecReturnComputation)
    assert isinstance(body.value, QiecQuotation)
    return body.value


def quote(
    program: NotationProgram,
    active: tuple[str, ...],
    text: str,
    *,
    sort: SortKey = None,
    file: str = "<quotation>",
) -> Quoted:
    """Read and expand the contents of a quotation.

    Parameters
    ----------
    program : NotationProgram
        The program's notations and signatures.
    active : tuple[str, ...]
        The flat names of the active notations.
    text : str
        The quotation's contents.
    sort : SortKey
        The sort it must build, if known.
    file : str
        The file, for diagnostics.

    Returns
    -------
    Quoted
        Its meaning and sort.
    """
    return read_quoted(parse_quotation(text), program, active, sort, file=file)


def scope_local_notation(module: Module) -> Module:
    """Record on each quotation the notations its own module has opened.

    A module read alone (no module graph) opens only its own notations;
    each quotation records the ones ``open notation`` statements before it
    activate, as module scoping does for a graph.

    Parameters
    ----------
    module : Module
        A parsed module.

    Returns
    -------
    Module
        The module, every quotation scoped.
    """
    if not has_notation_surface(module):
        return module
    active: tuple[str, ...] = ()
    statements: list[Statement] = []
    for statement in module.statements:
        if isinstance(statement, OpenNotationDecl):
            targets = statement.notations or (statement.target,)
            active = (*active, *(name for name in targets if name not in active))
            statements.append(statement)
            continue
        scoped = _scope(statement, active)
        assert isinstance(scoped, Statement)
        statements.append(scoped)
    return module.with_(statements=tuple(statements))


def _scope(node: SyntaxValue, active: tuple[str, ...]) -> SyntaxValue:
    """Scope the unscoped quotations below a node.

    Parameters
    ----------
    node : SyntaxValue
        A syntax node, a tuple of them, or a leaf.
    active : tuple[str, ...]
        The active notations.

    Returns
    -------
    SyntaxValue
        The node, each unscoped quotation naming ``active``.
    """
    if isinstance(node, tuple):
        items = tuple(_scope(item, active) for item in node)
        return node if all(a is b for a, b in zip(items, node, strict=True)) else items
    if isinstance(node, QiecQuotation | QiecQuotationPattern) and not node.scoped:
        node = node.with_(notations=active, scoped=True)
    if not isinstance(node, dx.Model):
        return node
    changes: dict[str, SyntaxValue] = {}
    for name in type(node).__field_specs__:
        value = getattr(node, name)
        scoped = _scope(value, active)
        if scoped is not value:
            changes[name] = scoped
    return node.with_(**changes) if changes else node


def render_core(core: CoreNode) -> str:
    """The surface text of a quotation's meaning.

    Parameters
    ----------
    core : CoreNode
        The meaning.

    Returns
    -------
    str
        Its constructor tree, each variable written ``Sig.S.var(i)``, each
        splice ``$x`` (or ``$(...)``), weakened by ``Sig.S.shift.V`` for binders of sort ``V``.
    """
    if isinstance(core, CoreAntiquote):
        written = core.antiquote
        text = f"${written.name}" if written.name is not None else "$(...)"
        for step in core.shifts:
            shift = member_name(family_name(core.syntax, core.sort), "shift", step.sort)
            text = f"{_local_name(shift)}({text}, {step.cutoff}, {step.amount})"
        return text
    if isinstance(core, CoreVariable):
        return f"{_local_name(variable_name(core.syntax, core.sort))}({core.index})"
    if isinstance(core, CoreLeaf):
        return f'"{core.text}"' if core.is_text else str(core.number)
    if isinstance(core, CoreBinding):
        return render_core(core.body)
    assert isinstance(core, CoreApply)
    head = core.path.rpartition(".")[2]
    if not core.args:
        return head
    return f"{head}({', '.join(render_core(a) for a in core.args)})"


def _local_name(name: str) -> str:
    """A flat-program name without its module.

    Parameters
    ----------
    name : str
        A flat name.

    Returns
    -------
    str
        The name within its module.
    """
    return split_module(name)[1]


def name_spellings(module: Module) -> tuple[NameSpelling, ...]:
    """The root module's spellings of imported names a flat program records.

    Parameters
    ----------
    module : Module
        A flat program.

    Returns
    -------
    tuple[NameSpelling, ...]
        Its spellings, or none for a program read from one module.
    """
    return tuple(
        entry
        for statement in module.statements
        if isinstance(statement, NameSpellingsDecl)
        for entry in statement.entries
    )
