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

A string is a quoted name by how it is used. One written at a quoted-name
position is one, and so is one passed to a computation whose parameter
reaches such a position, so a helper such as ``define binary(image :
String) = return ValueCall(image, ...)`` resolves ``binary("Over")`` in the
module that writes ``"Over"``, not in the one that defines ``binary``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import re

import didactic.api as dx

from quivers.dsl.ast_nodes import Statement
from quivers.dsl.ast_nodes.axes import LetExprReduction, LetExprTabulation
from quivers.dsl.ast_nodes.let_expressions import (
    LetExprCall,
    LetExprLambda,
    LetExprNode,
    LetExprString,
    LetExprVar,
)
from quivers.dsl.ast_nodes.meta import MetaDecl, SpliceDecl
from quivers.dsl.ast_nodes.qiec import (
    QiecAsPattern,
    QiecBindComputation,
    QiecBinderPattern,
    QiecCallComputation,
    QiecCaseBranch,
    QiecComputationDecl,
    QiecConstructorValue,
    QiecHandlerOperationClause,
    QiecHandlerReturnClause,
    QiecNamePattern,
    QiecPatternBind,
    QiecPatternBinding,
    QiecPureBinding,
    QiecRecordFieldPattern,
)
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


class NameParameter(dx.Model):
    """How a computation receives quoted names through its value parameters.

    Parameters
    ----------
    parameters : tuple[str, ...]
        The names of its value parameters, in order, so a named argument
        finds its position.
    names : tuple[int, ...]
        The positions of the parameters that carry a quoted name: those
        whose value reaches a quoted-name position, directly or through
        another computation's name parameter.
    """

    parameters: tuple[str, ...] = ()
    names: tuple[int, ...] = ()


class NameParameters(dx.Model):
    """The name parameters of the computations a program has declared so far.

    A string is a quoted name when it reaches a quoted-name position, so a
    computation whose parameter flows into one, as ``image`` does in
    ``define binary(image : String) = return ValueCall(image, ...)``,
    receives a quoted name there, and a literal written as that argument
    is resolved where it is written, as a literal written at the position
    itself is. This infers which strings are names from how they are used,
    the way a type system with a separate type of names would check them.

    Parameters
    ----------
    computations : dict[str, NameParameter]
        Each module-level computation, under the name the flat program
        gives it.
    local_computations : dict[str, dict[str, NameParameter]]
        Each module-level computation's ``where`` definitions, by name.
    """

    computations: dict[str, NameParameter] = {}
    local_computations: dict[str, dict[str, NameParameter]] = {}

    def learn(self, statements: Sequence[Statement]) -> NameParameters:
        """Add the computations one module declares.

        Modules are learned in dependency order, so every computation a
        module calls from another module is already known; the module's
        own computations, which may call each other in any order, are
        solved together as a least fixed point.

        Parameters
        ----------
        statements : Sequence[Statement]
            The module's statements, with names as the flat program spells
            them.

        Returns
        -------
        NameParameters
            The table with the module's computations added.
        """
        declared: list[QiecComputationDecl] = []
        for statement in statements:
            item = (
                statement.declaration if isinstance(statement, MetaDecl) else statement
            )
            if isinstance(item, QiecComputationDecl):
                declared.append(item)
        computations = dict(self.computations)
        local_computations = dict(self.local_computations)
        for decl in declared:
            computations[decl.name] = _unknown(decl)
            local_computations[decl.name] = {
                local.name: _unknown(local) for local in decl.locals
            }
        changed = True
        while changed:
            changed = False
            for decl in declared:
                locals_ = local_computations[decl.name]
                for local in decl.locals:
                    found = _carried(local, computations, locals_)
                    if found != locals_[local.name].names:
                        locals_ = {
                            **locals_,
                            local.name: locals_[local.name].with_(names=found),
                        }
                        local_computations[decl.name] = locals_
                        changed = True
                found = _carried(decl, computations, locals_)
                if found != computations[decl.name].names:
                    computations[decl.name] = computations[decl.name].with_(names=found)
                    changed = True
        return self.with_(
            computations=computations, local_computations=local_computations
        )


def _unknown(decl: QiecComputationDecl) -> NameParameter:
    """A computation's entry before any of its parameters is known to carry a name.

    Parameters
    ----------
    decl : QiecComputationDecl
        The computation.

    Returns
    -------
    NameParameter
        Its parameter names and no name parameters.
    """
    return NameParameter(parameters=tuple(item.name for item in decl.parameters))


def resolve_quoted_names(
    statement: Statement, resolve: NameResolver, *, names: NameParameters
) -> Statement:
    """Resolve every string literal a statement writes as a quoted name.

    A literal is a quoted name when it is written at a quoted-name position
    of a quoted-syntax constructor (`QUOTED_NAME_POSITIONS`), as the
    argument of a computation's name parameter (`NameParameters`), or as
    the value of a ``let`` whose variable reaches either.

    Parameters
    ----------
    statement : Statement
        A statement of one module, typically a meta declaration or a splice.
    resolve : NameResolver
        Resolution in that module's scope.
    names : NameParameters
        The name parameters of every computation the statement can call.

    Returns
    -------
    Statement
        The statement with each such literal replaced by the flat name it
        resolves to; literals the module does not bind are unchanged.
    """
    rewritten = _rewrite(statement, resolve, names, frozenset(), None)
    assert isinstance(rewritten, Statement)
    return rewritten


type _Node = dx.Model | tuple[_Node, ...] | str | int | float | bool | None

type _Call = tuple[str, tuple[LetExprNode, ...], tuple[str, ...]]
"""A callee as written, its arguments, and the names of named arguments."""


def _call(node: dx.Model) -> _Call | None:
    """The application a node makes, if it is one.

    Parameters
    ----------
    node : dx.Model
        A syntax node.

    Returns
    -------
    _Call | None
        The callee, arguments, and argument names of a function call, a
        constructor application, a computation call, or a splice; ``None``
        for any other node.
    """
    if isinstance(node, LetExprCall):
        return node.func, node.args, node.arg_names
    if isinstance(node, QiecConstructorValue):
        return node.constructor, node.fields, ()
    if isinstance(node, QiecCallComputation):
        return node.callee, node.arguments, ()
    if isinstance(node, SpliceDecl):
        return node.generator, node.arguments, ()
    return None


def _entry(
    callee: str,
    bound: frozenset[str],
    computations: Mapping[str, NameParameter],
    locals_: Mapping[str, NameParameter],
) -> NameParameter | None:
    """What a callee does with quoted names.

    Parameters
    ----------
    callee : str
        The callee as the flat program spells it.
    bound : frozenset[str]
        The local variables in scope; a callee among them is a function
        value, which receives no quoted name.
    computations : Mapping[str, NameParameter]
        The module-level computations.
    locals_ : Mapping[str, NameParameter]
        The enclosing computation's ``where`` definitions.

    Returns
    -------
    NameParameter | None
        The callee's name parameters, a quoted-syntax constructor's name
        position, or ``None`` when the callee receives no quoted name.
    """
    if callee in bound:
        return None
    if callee in locals_:
        return locals_[callee]
    if callee in computations:
        return computations[callee]
    position = QUOTED_NAME_POSITIONS.get(callee)
    return None if position is None else NameParameter(names=(position,))


def _name_arguments(entry: NameParameter, call: _Call) -> tuple[int, ...]:
    """The arguments of a call that the callee receives as quoted names.

    Parameters
    ----------
    entry : NameParameter
        The callee's name parameters.
    call : _Call
        The call.

    Returns
    -------
    tuple[int, ...]
        The indices into the call's arguments, a named argument placed at
        the parameter it names.
    """
    _, arguments, argument_names = call
    found: list[int] = []
    for index in range(len(arguments)):
        name = argument_names[index] if index < len(argument_names) else ""
        if not name:
            position = index
        elif name in entry.parameters:
            position = entry.parameters.index(name)
        else:
            continue
        if position in entry.names:
            found.append(index)
    return tuple(found)


def _pattern_names(pattern: _Node) -> tuple[str, ...]:
    """The variables a pattern may bind.

    A bare name in a pattern may be a nullary constructor, which only
    elaboration can tell; it is counted as a variable, so it can only hide
    a computation or a name parameter, never invent one.

    Parameters
    ----------
    pattern : _Node
        A pattern, or a piece of one.

    Returns
    -------
    tuple[str, ...]
        The names, in source order.
    """
    if isinstance(pattern, tuple):
        return tuple(name for item in pattern for name in _pattern_names(item))
    if not isinstance(pattern, dx.Model):
        return ()
    own: tuple[str, ...] = ()
    if isinstance(pattern, QiecNamePattern | QiecAsPattern):
        own = (pattern.name,)
    elif isinstance(pattern, QiecBinderPattern):
        own = pattern.binders
    elif isinstance(pattern, QiecRecordFieldPattern) and pattern.pattern is None:
        own = (pattern.label,)
    return own + tuple(
        name
        for field in type(pattern).__field_specs__
        for name in _pattern_names(getattr(pattern, field))
    )


def _scopes(node: dx.Model) -> Mapping[str, tuple[str, ...]]:
    """The variables a node binds, by the field they scope over.

    Parameters
    ----------
    node : dx.Model
        A syntax node.

    Returns
    -------
    Mapping[str, tuple[str, ...]]
        For each field of the node that is in the scope of a binder the
        node introduces, the names it binds there.
    """
    if isinstance(node, QiecPureBinding | QiecBindComputation):
        return {"then": (node.binder.name,)}
    if isinstance(node, QiecPatternBinding | QiecPatternBind):
        return {"then": _pattern_names(node.pattern)}
    if isinstance(node, QiecCaseBranch):
        names = _pattern_names(node.pattern)
        return {"guard": names, "body": names}
    if isinstance(node, LetExprLambda):
        return {"body": (node.param,)}
    if isinstance(node, LetExprTabulation | LetExprReduction):
        return {"body": tuple(binder.name for binder in node.binders)}
    if isinstance(node, QiecHandlerReturnClause):
        return {"body": (node.binder.name,)}
    if isinstance(node, QiecHandlerOperationClause):
        return {"body": tuple(item.name for item in node.parameters)}
    if isinstance(node, QiecComputationDecl):
        return {"body": tuple(item.name for item in node.parameters)}
    return {}


def _alias(node: dx.Model) -> tuple[str, str] | None:
    """The variable a binding makes another name for, if it does.

    Parameters
    ----------
    node : dx.Model
        A syntax node.

    Returns
    -------
    tuple[str, str] | None
        The new variable and the variable it names, for ``let x = y``;
        ``None`` otherwise.
    """
    if isinstance(node, QiecPureBinding) and isinstance(node.value, LetExprVar):
        return node.binder.name, node.value.name
    return None


def _carried(
    decl: QiecComputationDecl,
    computations: Mapping[str, NameParameter],
    locals_: Mapping[str, NameParameter],
) -> tuple[int, ...]:
    """The parameters of a computation that reach a quoted-name position.

    Parameters
    ----------
    decl : QiecComputationDecl
        The computation.
    computations : Mapping[str, NameParameter]
        The module-level computations as known so far.
    locals_ : Mapping[str, NameParameter]
        Its owner's ``where`` definitions as known so far.

    Returns
    -------
    tuple[int, ...]
        The positions of its name parameters, ascending.
    """
    carriers = {item.name: index for index, item in enumerate(decl.parameters)}
    found: set[int] = set()
    bound = frozenset(carriers)
    _flow(decl.body, carriers, bound, computations, locals_, found)
    # A where definition may capture an outer argument even when the
    # function itself is passed to a higher-order computation such as fold.
    for local in decl.locals:
        shadowed = frozenset(item.name for item in local.parameters)
        captured = {k: i for k, i in carriers.items() if k not in shadowed}
        if captured:
            _flow(local.body, captured, bound | shadowed, computations, locals_, found)
    return tuple(sorted(found))


def _flow(
    node: _Node,
    carriers: Mapping[str, int],
    bound: frozenset[str],
    computations: Mapping[str, NameParameter],
    locals_: Mapping[str, NameParameter],
    found: set[int],
) -> None:
    """Record which tracked variables a piece of syntax uses as quoted names.

    Parameters
    ----------
    node : _Node
        The syntax walked.
    carriers : Mapping[str, int]
        The variables in scope that denote a tracked value, each with the
        index it is recorded under.
    bound : frozenset[str]
        The local variables in scope.
    computations : Mapping[str, NameParameter]
        The module-level computations.
    locals_ : Mapping[str, NameParameter]
        The enclosing computation's ``where`` definitions.
    found : set[int]
        Accumulates the indices of tracked values that reach a quoted-name
        position.
    """
    if isinstance(node, tuple):
        for item in node:
            _flow(item, carriers, bound, computations, locals_, found)
        return
    if not isinstance(node, dx.Model) or isinstance(node, QiecComputationDecl):
        return
    call = _call(node)
    if call is not None:
        entry = _entry(call[0], bound, computations, locals_)
        if entry is not None:
            for index in _name_arguments(entry, call):
                argument = call[1][index]
                if isinstance(argument, LetExprVar) and argument.name in carriers:
                    found.add(carriers[argument.name])
    scopes = _scopes(node)
    alias = _alias(node)
    for field in type(node).__field_specs__:
        introduced = scopes.get(field, ())
        inner = {
            name: index for name, index in carriers.items() if name not in introduced
        }
        if alias is not None and field == "then" and alias[1] in carriers:
            inner[alias[0]] = carriers[alias[1]]
        _flow(
            getattr(node, field),
            inner,
            bound | frozenset(introduced),
            computations,
            locals_,
            found,
        )


def _rewrite(
    node: _Node,
    resolve: NameResolver,
    names: NameParameters,
    bound: frozenset[str],
    locals_: Mapping[str, NameParameter] | None,
) -> _Node:
    """Rewrite a syntax tree bottom up.

    Parameters
    ----------
    node : _Node
        A node, a tuple of nodes, or a leaf.
    resolve : NameResolver
        Resolution in the module's scope.
    names : NameParameters
        The name parameters of the module-level computations.
    bound : frozenset[str]
        The local variables in scope, which shadow computations.
    locals_ : Mapping[str, NameParameter] | None
        The ``where`` definitions of the enclosing computation, or ``None``
        outside every computation.

    Returns
    -------
    _Node
        The node with quoted names resolved; the same object when nothing
        changed.
    """
    if isinstance(node, tuple):
        items = tuple(_rewrite(item, resolve, names, bound, locals_) for item in node)
        return node if all(a is b for a, b in zip(items, node, strict=True)) else items
    if not isinstance(node, dx.Model):
        return node
    if isinstance(node, QiecComputationDecl) and locals_ is None:
        locals_ = names.local_computations.get(node.name, {})
    scopes = _scopes(node)
    changes: dict[str, _Node] = {}
    for field in type(node).__field_specs__:
        value = getattr(node, field)
        inner = bound | frozenset(scopes.get(field, ()))
        rewritten = _rewrite(value, resolve, names, inner, locals_)
        if rewritten is not value:
            changes[field] = rewritten
    if changes:
        node = node.with_(**changes)
    visible = locals_ or {}
    call = _call(node)
    if call is not None:
        entry = _entry(call[0], bound, names.computations, visible)
        if entry is not None:
            arguments = _resolved_arguments(call, _name_arguments(entry, call), resolve)
            if arguments is not call[1]:
                return _with_arguments(node, arguments)
    if isinstance(node, QiecPureBinding) and isinstance(node.value, LetExprString):
        found: set[int] = set()
        _flow(
            node.then,
            {node.binder.name: 0},
            bound | {node.binder.name},
            names.computations,
            visible,
            found,
        )
        if found:
            value = _resolved_literal(node.value, resolve)
            if value is not node.value:
                return node.with_(value=value)
    return node


def _resolved_literal(literal: LetExprString, resolve: NameResolver) -> LetExprString:
    """A literal quoted name resolved in the module's scope.

    Parameters
    ----------
    literal : LetExprString
        The literal.
    resolve : NameResolver
        Resolution in the module's scope.

    Returns
    -------
    LetExprString
        The literal holding the flat name it resolves to; the same literal
        when the module binds no such name.
    """
    resolved = resolve(literal.value, literal.line, literal.col)
    if resolved is None or resolved == literal.value:
        return literal
    return literal.with_(value=resolved)


def _resolved_arguments(
    call: _Call, positions: tuple[int, ...], resolve: NameResolver
) -> tuple[LetExprNode, ...]:
    """A call's arguments with the literals at name positions resolved.

    Parameters
    ----------
    call : _Call
        The call.
    positions : tuple[int, ...]
        The indices of the arguments the callee receives as quoted names.
    resolve : NameResolver
        Resolution in the module's scope.

    Returns
    -------
    tuple[LetExprNode, ...]
        The arguments, each literal at a name position replaced when the
        module binds its name; the same tuple when none is.
    """
    arguments = call[1]
    replaced = list(arguments)
    for index in positions:
        literal = arguments[index]
        if isinstance(literal, LetExprString):
            replaced[index] = _resolved_literal(literal, resolve)
    if all(a is b for a, b in zip(replaced, arguments, strict=True)):
        return arguments
    return tuple(replaced)


def _with_arguments(node: dx.Model, arguments: tuple[LetExprNode, ...]) -> dx.Model:
    """A call node with new arguments.

    Parameters
    ----------
    node : dx.Model
        A node `_call` reads as a call.
    arguments : tuple[LetExprNode, ...]
        Its new arguments.

    Returns
    -------
    dx.Model
        The node with the arguments in the field it keeps them in.

    Raises
    ------
    TypeError
        When the node is not a call.
    """
    if isinstance(node, LetExprCall):
        return node.with_(args=arguments)
    if isinstance(node, QiecConstructorValue):
        return node.with_(fields=arguments)
    if isinstance(node, QiecCallComputation | SpliceDecl):
        return node.with_(arguments=arguments)
    raise TypeError(f"{type(node).__name__} is not a call")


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
    "NameParameter",
    "NameParameters",
    "NameResolver",
    "module_name_resolver",
    "resolve_quoted_names",
]
