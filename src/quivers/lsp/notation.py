"""Language-server support for notation: hover on quotations, definition of operators.

Hovering a quotation shows the term it elaborates to (its constructor
tree, with de Bruijn variables), its sort, and its text printed back
through the active notations. Go-to-definition on a token of a quotation
reaches the production of the notation that read it, in whichever module
declares it.
"""

from __future__ import annotations

from collections.abc import Iterator

import didactic.api as dx

from quivers.dsl.ast_nodes import Module
from quivers.dsl.ast_nodes.notation import (
    QiecQuotation,
    QiecQuotationPattern,
)
from quivers.dsl.modules import SourceMap
from quivers.dsl.notation import print_term
from quivers.dsl.notation.elaborate import (
    NotationProgram,
    Quoted,
    has_notation_surface,
    notation_program,
    read_quoted,
    render_core,
    scope_local_notation,
)
from quivers.dsl.notation.enforest import (
    ArgumentAbstraction,
    ArgumentTerm,
    FillOperand,
    FillToken,
    ParseConstructor,
    ParseNode,
    ParseUse,
)
from quivers.dsl.notation.hygiene import CoreAntiquote, core_term
from quivers.dsl.notation.syntax_values import SyntaxValue
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec.names import split_module


class NotationTarget(dx.Model):
    """Where a production is declared.

    Parameters
    ----------
    file : str
        Its file, or empty for the document itself.
    line : int
        Its 0-based line in that file.
    col : int
        Its 0-based column.
    length : int
        The length of the production's name.
    """

    file: str = ""
    line: int
    col: int
    length: int


Quotation = QiecQuotation | QiecQuotationPattern


def _quotations(node: SyntaxValue) -> Iterator[Quotation]:
    pending: list[SyntaxValue] = [node]
    while pending:
        current = pending.pop()
        if isinstance(current, QiecQuotation | QiecQuotationPattern):
            yield current
        if isinstance(current, tuple):
            pending.extend(current)
        elif isinstance(current, dx.Model):
            pending.extend(
                getattr(current, name) for name in type(current).__field_specs__
            )


def _byte_offset(source: str, line: int, col: int) -> int:
    lines = source.split("\n")
    if line >= len(lines):
        return len(source.encode("utf-8"))
    before = sum(len(text.encode("utf-8")) + 1 for text in lines[:line])
    return before + len(lines[line][:col].encode("utf-8"))


def _line_start(source: bytes, line: int) -> int:
    start = 0
    for _ in range(line - 1):
        start = source.index(b"\n", start) + 1
    return start


class _Located(dx.Model):
    quotation: Quotation
    start: int
    end: int


def quotation_at(
    module: Module, source: str, line: int, col: int
) -> tuple[Quotation, int] | None:
    """The quotation of a document's own module at a position.

    Parameters
    ----------
    module : Module
        The program (the document's own statements come first).
    source : str
        The document's text.
    line : int
        The 0-based line.
    col : int
        The 0-based character column.

    Returns
    -------
    tuple[Quotation, int] | None
        The innermost quotation covering the position and the position's
        byte offset, or ``None``.
    """
    data = source.encode("utf-8")
    offset = _byte_offset(source, line, col)
    found: list[_Located] = []
    total = source.count("\n") + 1
    for statement in module.statements:
        for quotation in _quotations(statement):
            if not 0 < quotation.line <= total:
                continue
            start = _line_start(data, quotation.line) + quotation.col
            end = start + len(quotation.source.encode("utf-8"))
            if data[start:end].decode("utf-8", errors="replace") != quotation.source:
                continue
            if start <= offset < end:
                found.append(_Located(quotation=quotation, start=start, end=end))
    if not found:
        return None
    best = min(found, key=lambda item: item.end - item.start)
    return best.quotation, offset


def _program(module: Module, file: str) -> tuple[Module, NotationProgram]:
    scoped = scope_local_notation(module)
    return scoped, notation_program(scoped.statements, file=file)


class _Read(dx.Model):
    quoted: Quoted
    offset: int
    active: tuple[str, ...]


def _read(
    module: Module, source: str, line: int, col: int, file: str
) -> tuple[_Read, NotationProgram] | None:
    if (
        not has_notation_surface(module)
        or quotation_at(module, source, line, col) is None
    ):
        return None
    scoped, program = _program(module, file)
    located = quotation_at(scoped, source, line, col)
    if located is None:
        return None
    quotation, offset = located
    quoted = read_quoted(quotation, program, quotation.notations, None, file=file)
    return _Read(quoted=quoted, offset=offset, active=quotation.notations), program


def notation_hover(
    module: Module, source: str, line: int, col: int, *, file: str
) -> str | None:
    """The hover text of a quotation: the term it elaborates to.

    Parameters
    ----------
    module : Module
        The document's program.
    source : str
        The document's text.
    line : int
        The 0-based line.
    col : int
        The 0-based character column.
    file : str
        The document, for diagnostics.

    Returns
    -------
    str | None
        Markdown naming the sort, the elaborated constructor tree, and the
        printed form; the refusal when the quotation does not elaborate;
        ``None`` off a quotation.
    """
    try:
        read = _read(module, source, line, col, file)
    except QiecDiagnosticError as error:
        return f"**Quotation**\n\n{error.message}"
    if read is None:
        return None
    found, program = read
    quoted = found.quoted
    sort = (
        f"{split_module(quoted.syntax)[1]}.{quoted.sort}" if quoted.sort else "spliced"
    )
    lines = [
        f"**Quotation** : `{sort}`",
        "",
        "```qvr",
        render_core(quoted.core),
        "```",
    ]
    if quoted.sort and not _splices(quoted):
        table = program.table(found.active, file=file, line=0, col=0)
        printed = print_term(
            core_term(quoted.core), table, quoted.syntax, quoted.sort, quoted.context
        )
        lines.extend(["", f"Prints as `{printed}`"])
    return "\n".join(lines)


def _splices(quoted: Quoted) -> bool:
    pending = [quoted.core]
    while pending:
        node = pending.pop()
        if isinstance(node, CoreAntiquote):
            return True
        for name in type(node).__field_specs__:
            value = getattr(node, name)
            if isinstance(value, tuple):
                pending.extend(item for item in value if isinstance(item, dx.Model))
            elif isinstance(value, dx.Model) and name == "body":
                pending.append(value)
    return False


def _use_with_token(node: ParseNode, offset: int) -> ParseUse | None:
    pending: list[ParseNode] = [node]
    while pending:
        current = pending.pop()
        if isinstance(current, ParseUse):
            for fill in current.fills:
                if isinstance(fill, FillToken):
                    if fill.token.start <= offset < fill.token.end:
                        return current
                elif isinstance(fill, FillOperand):
                    pending.append(fill.node)
        elif isinstance(current, ParseConstructor):
            for argument in current.args:
                if isinstance(argument, ArgumentTerm):
                    pending.append(argument.node)
                elif isinstance(argument, ArgumentAbstraction):
                    pending.append(argument.body)
    return None


def notation_definition(
    module: Module,
    source: str,
    line: int,
    col: int,
    *,
    file: str,
    source_map: SourceMap | None = None,
) -> NotationTarget | None:
    """The production that read the token of a quotation at a position.

    Parameters
    ----------
    module : Module
        The document's program.
    source : str
        The document's text.
    line : int
        The 0-based line.
    col : int
        The 0-based character column.
    file : str
        The document.
    source_map : SourceMap | None
        Maps a line of the flat program to its file, when the program is a
        module graph.

    Returns
    -------
    NotationTarget | None
        The production's name in its declaration, or ``None`` when the
        position is not on a token a production read.
    """
    try:
        read = _read(module, source, line, col, file)
    except QiecDiagnosticError:
        return None
    if read is None:
        return None
    found, program = read
    reading = found.quoted.reading
    if reading is None:
        return None
    use = _use_with_token(reading.node, found.offset)
    if use is None:
        return None
    notation, _, name = use.production.rpartition(".")
    declaration = program.notations[notation]
    production = next(p for p in declaration.productions if p.name == name)
    target_file = ""
    target_line = production.line
    if source_map is not None:
        located = source_map.locate(production.line, production.col)
        root = source_map.spans[0] if source_map.spans else None
        if located is not None and root is not None and located.file != root.label:
            target_file = located.file
            target_line = located.line
    return NotationTarget(
        file=target_file, line=target_line - 1, col=production.col, length=len(name)
    )


__all__ = [
    "NotationTarget",
    "notation_definition",
    "notation_hover",
    "quotation_at",
]
