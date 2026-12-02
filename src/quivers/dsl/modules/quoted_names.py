"""Hygienic names in quoted syntax: a quoted name means what its module means.

Meta code builds quoted syntax with constructors of the meta prelude, and a
string in a name position, as ``"Atom"`` in ``ValueCall("Atom", args)``,
names a declaration. When a program is assembled from its modules, such a
string in a meta declaration is resolved in the scope of the module that
wrote it, as an identifier written there would be, so ``Atom`` written in
``grammar.ccg`` means ``grammar.ccg``'s ``Atom`` wherever the quoted syntax
is spliced, in the manner of the sets-of-scopes hygiene of Racket's macro
expander [@flatt2016binding]. A string the module does not bind is left for
the splice site to resolve.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import re

import didactic.api as dx

from quivers.dsl.ast_nodes import Statement
from quivers.dsl.ast_nodes.let_expressions import (
    LetExprCall,
    LetExprNode,
    LetExprString,
)
from quivers.dsl.ast_nodes.qiec import QiecConstructorValue
from quivers.dsl.modules.graph import ModuleGraph
from quivers.dsl.modules.identity import HoleModule, ModuleIdentity, flat_name
from quivers.dsl.modules.resolve import file_scope, resolve_occurrence
from quivers.dsl.parser.scopes import Occurrence
from quivers.qiec.names import member_name

QUOTED_NAME_POSITIONS: Mapping[str, int] = {
    "ValueCall": 0,
    "ValueConstruct": 0,
    "TypeName": 0,
    "TypeApply": 0,
    "IndexApply": 0,
    "PatternConstructor": 0,
    "CompCall": 0,
    "MorphClause": 0,
}
"""The quoted-syntax constructors whose argument at the given position is a
reference to a declaration: a callee, a constructor, a type, an index sort's
constructor, or a source constructor of a signature morphism."""

_WRITTEN_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")
"""A name as source writes it: identifiers joined by dots."""

type NameResolver = Callable[[str, int, int], str | None]
"""Resolve a name written at a line and column of a module to its flat name,
or ``None`` when the module binds no such name."""


def resolve_quoted_names(statement: Statement, resolve: NameResolver) -> Statement:
    """Resolve every string literal in a quoted name position of a statement.

    Parameters
    ----------
    statement : Statement
        A statement of one module, typically a meta declaration.
    resolve : NameResolver
        Resolution in that module's scope.

    Returns
    -------
    Statement
        The statement with each such literal replaced by the flat name it
        resolves to; literals the module does not bind are unchanged.
    """
    rewritten = _rewrite(statement, resolve)
    assert isinstance(rewritten, Statement)
    return rewritten


type _Node = dx.Model | tuple[_Node, ...] | str | int | float | bool | None


def _rewrite(node: _Node, resolve: NameResolver) -> _Node:
    """Rewrite a syntax tree bottom up.

    Parameters
    ----------
    node : _Node
        A node, a tuple of nodes, or a leaf.
    resolve : NameResolver
        Resolution in the module's scope.

    Returns
    -------
    _Node
        The node with quoted names resolved; the same object when nothing
        changed.
    """
    if isinstance(node, tuple):
        items = tuple(_rewrite(item, resolve) for item in node)
        return node if all(a is b for a, b in zip(items, node, strict=True)) else items
    if not isinstance(node, dx.Model):
        return node
    changes: dict[str, _Node] = {}
    for name in type(node).__field_specs__:
        value = getattr(node, name)
        rewritten = _rewrite(value, resolve)
        if rewritten is not value:
            changes[name] = rewritten
    if changes:
        node = node.with_(**changes)
    if isinstance(node, LetExprCall):
        arguments = _resolved_arguments(node.func, node.args, resolve)
        if arguments is not node.args:
            return node.with_(args=arguments)
    if isinstance(node, QiecConstructorValue):
        fields = _resolved_arguments(node.constructor, node.fields, resolve)
        if fields is not node.fields:
            return node.with_(fields=fields)
    return node


def _resolved_arguments[T: LetExprNode](
    constructor: str, arguments: tuple[T | LetExprString, ...], resolve: NameResolver
) -> tuple[T | LetExprString, ...]:
    """A quoted-syntax constructor's arguments with its name resolved.

    Parameters
    ----------
    constructor : str
        The constructor applied.
    arguments : tuple[T | LetExprString, ...]
        Its arguments.
    resolve : NameResolver
        Resolution in the module's scope.

    Returns
    -------
    tuple[T | LetExprString, ...]
        The arguments, the name position's literal replaced when the
        constructor has one and the module binds the name; the same tuple
        otherwise.
    """
    position = QUOTED_NAME_POSITIONS.get(constructor)
    if position is None or position >= len(arguments):
        return arguments
    literal = arguments[position]
    if not isinstance(literal, LetExprString):
        return arguments
    resolved = resolve(literal.value, literal.line, literal.col)
    if resolved is None or resolved == literal.value:
        return arguments
    replaced = literal.with_(value=resolved)
    return (*arguments[:position], replaced, *arguments[position + 1 :])


def module_name_resolver(
    graph: ModuleGraph, identity: ModuleIdentity, line_offset: int
) -> NameResolver:
    """Resolve names as a file-level module of a graph resolves identifiers.

    Parameters
    ----------
    graph : ModuleGraph
        The checked graph.
    identity : ModuleIdentity
        A module of the graph.
    line_offset : int
        How far the module's lines are shifted in the flat program, so a
        diagnostic points into the module's own file.

    Returns
    -------
    NameResolver
        Maps a name written at a flat-program line and column to the flat
        name of what it denotes: a declaration of the module, or a member
        of a module it imports, possibly with a generated member path such
        as ``G.Item``. ``None`` when the module binds no such name, or when
        the name denotes a module or reads a field of a value.

    Raises
    ------
    ModuleError
        From the returned resolver, when a name selects a member that its
        module does not have or does not export.
    """
    checked = graph.checked[identity]
    interfaces = {item.module: graph.interface(item.module) for item in checked.imports}
    private = {
        item.module: (
            frozenset()
            if isinstance(item.module, HoleModule)
            else frozenset(
                declared.name
                for declared in graph.loaded[item.module].names.declarations
            )
            - frozenset(graph.checked[item.module].interface.names())
        )
        for item in checked.imports
    }
    scope = file_scope(
        checked.source, checked.names, checked.imports, interfaces, private
    )

    def resolve(text: str, line: int, col: int) -> str | None:
        """Resolve one written name.

        Parameters
        ----------
        text : str
            The name, possibly dotted.
        line : int
            Its flat-program line.
        col : int
            Its column.

        Returns
        -------
        str | None
            Its flat name, or ``None`` when the module binds no such name
            or the text is not a name as source writes one (a flat name
            such as ``grammar.ccg:Atom`` is already resolved).
        """
        if not _WRITTEN_NAME.fullmatch(text):
            return None
        occurrence = Occurrence(
            start=0,
            end=len(text.encode("utf-8")),
            text=text,
            role="reference",
            parent_kind="",
            field="",
            statement=0,
            line=max(line - line_offset, 1),
            column=col,
        )
        resolution = resolve_occurrence(scope, occurrence)
        if resolution is None or resolution.symbol is None or resolution.members:
            return None
        symbol = resolution.symbol
        flat = (
            symbol.name
            if symbol.module == graph.root
            else flat_name(symbol.module, symbol.name)
        )
        return member_name(flat, *resolution.path) if resolution.path else flat

    return resolve


__all__ = [
    "QUOTED_NAME_POSITIONS",
    "NameResolver",
    "module_name_resolver",
    "resolve_quoted_names",
]
