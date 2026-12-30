"""Exhaustive, binder-aware operations over the shared let-expression AST.

The native compiler, QIEC elaborator, and transpilation preflight all consume
the same expression nodes.  Keeping their recursive walks here makes adding a
new node an explicit cross-surface change: an unrecognised variant raises
instead of being silently treated as a leaf.
"""

from __future__ import annotations

from collections.abc import Callable, Container, Iterator, Mapping
from typing import Protocol, runtime_checkable

import didactic.api as dx

from quivers.dsl import ast_nodes as surface
from quivers.dsl.ast_nodes.axes import LetExprReduction, LetExprTabulation
from quivers.dsl.ast_nodes.holes import LetExprHole
from quivers.dsl.ast_nodes.rows import (
    LetExprCaseBranch,
    LetExprCaseValue,
    LetExprInjection,
    LetExprProjection,
    LetExprRecord,
)


@runtime_checkable
class SelfTraversingExpression(Protocol):
    """A binder-free downstream expression that carries its own traversal.

    A node of a downstream IR, such as a checked kernel value or an affine
    map, states its expression children and rebuilds itself over rewritten
    ones, so every walk here covers it wherever it occurs, with no adapter
    at the call site. It cannot introduce a binder; binder scope and capture
    avoidance are defined by the shared surface AST.
    """

    def let_children(self) -> tuple[surface.LetExprNode, ...]:
        """Read the node's expression children.

        Returns
        -------
        tuple[LetExprNode, ...]
            Every expression child, in a stable order; for a node that holds
            its operands in a representation of its own, a variable for each
            name it reads.
        """
        ...

    def with_let_children(
        self, children: tuple[surface.LetExprNode, ...]
    ) -> surface.LetExprNode:
        """Rebuild the node over rewritten children.

        Parameters
        ----------
        children : tuple[LetExprNode, ...]
            The rewritten form of each child `let_children` gives, in the
            same order.

        Returns
        -------
        LetExprNode
            The rebuilt node, its other fields unchanged.

        Raises
        ------
        TypeError
            If the node cannot hold a rewritten child, as a node that reads
            names cannot hold an expression in place of a name.
        """
        ...


def let_expr_children(expr: surface.LetExprNode) -> tuple[surface.LetExprNode, ...]:
    """Return the immediate expression children of ``expr`` in source order.

    Parameters
    ----------
    expr : LetExprNode
        The expression to take apart.

    Returns
    -------
    tuple[LetExprNode, ...]
        The direct subexpressions, empty for a leaf.

    Raises
    ------
    TypeError
        If ``expr`` is a let-expression variant this function does not
        cover.
    """
    if isinstance(
        expr,
        surface.LetExprLiteral
        | surface.LetExprImaginary
        | surface.LetExprBool
        | surface.LetExprUnit
        | surface.LetExprVar
        | surface.LetExprString
        | LetExprHole,
    ):
        return ()
    if isinstance(expr, surface.LetExprBinOp):
        return (expr.left, expr.right)
    if isinstance(expr, surface.LetExprUnaryOp):
        return (expr.operand,)
    if isinstance(expr, surface.LetExprCall):
        return expr.args
    if isinstance(expr, surface.LetExprIndex):
        return (expr.array, *expr.indices)
    if isinstance(expr, surface.LetExprList | surface.LetExprTuple):
        return expr.items
    if isinstance(expr, surface.LetExprLambda):
        return (expr.body,)
    if isinstance(expr, surface.LetExprFactor):
        body = () if expr.body is None else (expr.body,)
        return (*body, *(case.value for case in expr.cases))
    if isinstance(expr, surface.LetExprMethodCall):
        return (expr.receiver, *expr.args)
    if isinstance(expr, surface.QiecConstructorValue):
        return expr.fields
    if isinstance(expr, surface.QiecAnnotatedValue):
        return (expr.value,)
    if isinstance(expr, LetExprRecord):
        base = () if expr.base is None else (expr.base,)
        return (*base, *(field.value for field in expr.fields))
    if isinstance(expr, LetExprInjection):
        return () if expr.payload is None else (expr.payload,)
    if isinstance(expr, LetExprProjection):
        return (expr.record,)
    if isinstance(expr, LetExprCaseValue):
        return tuple(branch.body for branch in expr.branches)
    if isinstance(expr, LetExprTabulation | LetExprReduction):
        return (expr.body,)
    if isinstance(expr, SelfTraversingExpression):
        return expr.let_children()
    raise TypeError(
        f"let_expr_children: unsupported let-expression variant {type(expr).__name__}"
    )


def walk_let_expr(expr: surface.LetExprNode) -> Iterator[surface.LetExprNode]:
    """Yield ``expr`` and all descendants in preorder.

    Parameters
    ----------
    expr : LetExprNode
        The root of the walk.

    Yields
    ------
    LetExprNode
        ``expr`` first, then each subexpression before its own children.

    Raises
    ------
    TypeError
        If the walk reaches an unsupported let-expression variant.
    """
    yield expr
    for child in let_expr_children(expr):
        yield from walk_let_expr(child)


def map_let_expr(
    expr: surface.LetExprNode,
    transform: Callable[[surface.LetExprNode], surface.LetExprNode],
    *,
    descend: Callable[[surface.LetExprNode], bool] | None = None,
) -> surface.LetExprNode:
    """Rebuild ``expr`` bottom-up, applying ``transform`` at every node.

    Each node is first rebuilt over its rewritten children and then
    passed to ``transform``, so ``transform`` sees a node whose
    subexpressions are already rewritten. The rebuild is structural and
    does not track binders, so a rewrite of variable names belongs in
    `substitute_let_expr`.

    Parameters
    ----------
    expr : LetExprNode
        The root of the rewrite.
    transform : Callable[[LetExprNode], LetExprNode]
        The rewrite applied to each rebuilt node.
    descend : Callable[[LetExprNode], bool] or None
        Whether to rewrite a node's children before applying ``transform``.
        A false result leaves child traversal to the transform, for instance
        when a target indexes subscripts but keeps an existing array opaque.

    Returns
    -------
    LetExprNode
        The rewritten expression.

    Raises
    ------
    TypeError
        If the rewrite reaches an unsupported let-expression variant.
    """

    def rebuild(node: surface.LetExprNode) -> surface.LetExprNode:
        """Rebuild an expression with the rewrite applied below it.

        Parameters
        ----------
        node : surface.LetExprNode
            The expression.

        Returns
        -------
        surface.LetExprNode
            The rebuilt expression.
        """
        if descend is not None and not descend(node):
            return transform(node)
        if isinstance(
            node,
            surface.LetExprLiteral
            | surface.LetExprImaginary
            | surface.LetExprBool
            | surface.LetExprUnit
            | surface.LetExprVar
            | surface.LetExprString
            | LetExprHole,
        ):
            return transform(node)
        if isinstance(node, surface.LetExprBinOp):
            return transform(
                node.with_(left=rebuild(node.left), right=rebuild(node.right))
            )
        if isinstance(node, surface.LetExprUnaryOp):
            return transform(node.with_(operand=rebuild(node.operand)))
        if isinstance(node, surface.LetExprCall):
            return transform(node.with_(args=tuple(map(rebuild, node.args))))
        if isinstance(node, surface.LetExprIndex):
            return transform(
                node.with_(
                    array=rebuild(node.array),
                    indices=tuple(map(rebuild, node.indices)),
                )
            )
        if isinstance(node, surface.LetExprList | surface.LetExprTuple):
            return transform(node.with_(items=tuple(map(rebuild, node.items))))
        if isinstance(node, surface.LetExprLambda):
            return transform(node.with_(body=rebuild(node.body)))
        if isinstance(node, surface.LetExprFactor):
            return transform(
                node.with_(
                    body=None if node.body is None else rebuild(node.body),
                    cases=tuple(
                        case.with_(value=rebuild(case.value)) for case in node.cases
                    ),
                )
            )
        if isinstance(node, surface.LetExprMethodCall):
            return transform(
                node.with_(
                    receiver=rebuild(node.receiver),
                    args=tuple(map(rebuild, node.args)),
                )
            )
        if isinstance(node, surface.QiecConstructorValue):
            return transform(node.with_(fields=tuple(map(rebuild, node.fields))))
        if isinstance(node, surface.QiecAnnotatedValue):
            return transform(node.with_(value=rebuild(node.value)))
        if isinstance(node, LetExprRecord):
            return transform(
                node.with_(
                    base=None if node.base is None else rebuild(node.base),
                    fields=tuple(
                        field.with_(value=rebuild(field.value)) for field in node.fields
                    ),
                )
            )
        if isinstance(node, LetExprInjection):
            return transform(
                node.with_(
                    payload=None if node.payload is None else rebuild(node.payload)
                )
            )
        if isinstance(node, LetExprProjection):
            return transform(node.with_(record=rebuild(node.record)))
        if isinstance(node, LetExprCaseValue):
            return transform(
                node.with_(
                    branches=tuple(
                        branch.with_(body=rebuild(branch.body))
                        for branch in node.branches
                    )
                )
            )
        if isinstance(node, LetExprTabulation | LetExprReduction):
            return transform(node.with_(body=rebuild(node.body)))
        if isinstance(node, SelfTraversingExpression):
            return transform(
                node.with_let_children(tuple(map(rebuild, node.let_children())))
            )
        raise TypeError(
            f"map_let_expr: unsupported let-expression variant {type(node).__name__}"
        )

    return rebuild(expr)


def free_let_names(
    expr: surface.LetExprNode,
    *,
    bound: frozenset[str] = frozenset(),
    include_callees: bool = False,
) -> tuple[str, ...]:
    """Return free value names in first-use order.

    Lambda parameters and factor indices bind in their bodies, and a path
    of fields ``x.l`` reads its head, so it is free exactly when ``x`` is,
    as `substitute_let_expr` reads it. Call names are declarations by
    default; callers that model a callee as a host value can include them
    explicitly.

    Parameters
    ----------
    expr : LetExprNode
        The expression to scan.
    bound : frozenset[str]
        Names already bound around ``expr``, which are not free.
    include_callees : bool
        Whether the function name of a call counts as a free name.

    Returns
    -------
    tuple[str, ...]
        Each free name once, in the order of its first occurrence.

    Raises
    ------
    TypeError
        If the scan reaches an unsupported let-expression variant.
    """
    found: list[str] = []

    def visit(node: surface.LetExprNode, local_bound: frozenset[str]) -> None:
        if isinstance(node, surface.LetExprVar):
            if (
                node.name not in local_bound
                and node.name.partition(".")[0] not in local_bound
                and node.name not in found
            ):
                found.append(node.name)
            return
        if isinstance(node, surface.LetExprCall):
            if (
                include_callees
                and node.func not in local_bound
                and node.func not in found
            ):
                found.append(node.func)
            for argument in node.args:
                visit(argument, local_bound)
            return
        if isinstance(node, surface.LetExprLambda):
            visit(node.body, local_bound | {node.param})
            return
        if isinstance(node, surface.LetExprFactor):
            inner = local_bound | {binder.var for binder in node.binders}
            if node.body is not None:
                visit(node.body, inner)
            for case in node.cases:
                visit(case.value, inner)
            return
        if isinstance(node, LetExprTabulation | LetExprReduction):
            visit(node.body, local_bound | {binder.name for binder in node.binders})
            return
        if isinstance(node, LetExprCaseValue):
            for branch in node.branches:
                visit(
                    branch.body,
                    local_bound
                    if branch.binder is None
                    else local_bound | {branch.binder},
                )
            return
        for child in let_expr_children(node):
            visit(child, local_bound)

    visit(expr, bound)
    return tuple(found)


class GatherIndex(dx.Model):
    """One index of a subscript, as far as it is a name in scope.

    Parameters
    ----------
    name
        The name the index reads, or ``None`` for any other expression.
    position
        Whether the index is the name's position, written ``int(name)``.
    """

    name: str | None = None
    position: bool = False


def gather_index(
    index: surface.LetExprNode, bound: frozenset[str] = frozenset()
) -> GatherIndex:
    """Read an index as a name in scope or a name's position.

    Parameters
    ----------
    index : LetExprNode
        The index.
    bound : frozenset of str
        The names bound around it, which are not in the program's scope.

    Returns
    -------
    GatherIndex
        The name of ``x`` and of ``int(x)``; no name for another index.
    """
    if (
        isinstance(index, surface.LetExprCall)
        and index.func == "int"
        and len(index.args) == 1
    ):
        inner = gather_index(index.args[0], bound)
        return inner if inner.position else inner.with_(position=True)
    if isinstance(index, surface.LetExprVar) and index.name not in bound:
        return GatherIndex(name=index.name)
    return GatherIndex()


def positional_application(
    expr: surface.LetExprNode,
) -> surface.QiecCallComputation | None:
    """An application of a name to positional arguments, as a call.

    ``f(a, b)`` and ``f[S](a, b)`` are two forms of one application, the
    second giving its static arguments. Which kind of declaration the
    name is, a builtin, a constructor or a computation, is the reader's to
    decide.

    Parameters
    ----------
    expr : LetExprNode
        The expression.

    Returns
    -------
    QiecCallComputation | None
        The call of the applied name with its static and value arguments,
        or ``None`` when the expression is no application or names an
        argument.
    """
    if isinstance(expr, surface.LetExprCall) and not expr.arg_names:
        return surface.QiecCallComputation(
            callee=expr.func, arguments=expr.args, line=expr.line, col=expr.col
        )
    if isinstance(expr, surface.QiecConstructorValue) and not expr.field_names:
        return surface.QiecCallComputation(
            callee=expr.constructor,
            static_arguments=expr.static_arguments,
            arguments=expr.fields,
            line=expr.line,
            col=expr.col,
        )
    return None


def call_binding_name(call: surface.QiecCallComputation, taken: Container[str]) -> str:
    """The name the result of a call written inside an expression is bound to.

    The checked elaboration and the compiled runtime each bind such a call
    before the expression that reads it. The name is a function of where
    the call is written, so the runtime finds the checked binding of the
    call it lowers.

    Parameters
    ----------
    call : QiecCallComputation
        The call.
    taken : Container[str]
        The names already bound, which the result does not take.

    Returns
    -------
    str
        ``f__call_<line>_<col>``, numbered when it is taken, as it is for
        a program drawn from twice.
    """
    base = f"{call.callee.replace('.', '_')}__call_{call.line}_{call.col}"
    name, repeat = base, 0
    while name in taken:
        repeat += 1
        name = f"{base}_{repeat}"
    return name


def free_gathers(
    expr: surface.LetExprNode,
) -> tuple[tuple[str, tuple[GatherIndex, ...]], ...]:
    """Return the free names an expression subscripts, with their free indices.

    A subscript chain ``t[i, j][k]`` reads the free name ``t`` at the
    flattened indices ``(i, j, k)``. An index that is a free name, or its
    position ``int(i)``, is given by that name (`gather_index`); any other
    index, or a name a lambda, factor, tabulation, reduction or case branch
    binds around the subscript, has none. A
    chain whose base is bound inside the expression, or is not a name, is
    not listed, though the subscripts in its indices are.

    Parameters
    ----------
    expr : LetExprNode
        The expression to scan.

    Returns
    -------
    tuple[tuple[str, tuple[GatherIndex, ...]], ...]
        Each subscript chain over a free name, in document order, with the
        name and one entry per index.

    Raises
    ------
    TypeError
        If the scan reaches an unsupported let-expression variant.
    """
    found: list[tuple[str, tuple[GatherIndex, ...]]] = []

    def visit(node: surface.LetExprNode, local_bound: frozenset[str]) -> None:
        if isinstance(node, surface.LetExprIndex):
            groups: list[tuple[surface.LetExprNode, ...]] = []
            array: surface.LetExprNode = node
            while isinstance(array, surface.LetExprIndex):
                groups.append(tuple(array.indices))
                array = array.array
            indices = tuple(index for group in reversed(groups) for index in group)
            if isinstance(array, surface.LetExprVar) and (
                array.name not in local_bound
                and array.name.partition(".")[0] not in local_bound
            ):
                found.append(
                    (
                        array.name,
                        tuple(gather_index(index, local_bound) for index in indices),
                    )
                )
            else:
                visit(array, local_bound)
            for index in indices:
                visit(index, local_bound)
            return
        if isinstance(node, surface.LetExprLambda):
            visit(node.body, local_bound | {node.param})
            return
        if isinstance(node, surface.LetExprFactor):
            inner = local_bound | {binder.var for binder in node.binders}
            if node.body is not None:
                visit(node.body, inner)
            for case in node.cases:
                visit(case.value, inner)
            return
        if isinstance(node, LetExprTabulation | LetExprReduction):
            visit(node.body, local_bound | {binder.name for binder in node.binders})
            return
        if isinstance(node, LetExprCaseValue):
            for branch in node.branches:
                visit(
                    branch.body,
                    local_bound
                    if branch.binder is None
                    else local_bound | {branch.binder},
                )
            return
        for child in let_expr_children(node):
            visit(child, local_bound)

    visit(expr, frozenset())
    return tuple(found)


def free_let_callees(
    expr: surface.LetExprNode,
    *,
    bound: frozenset[str] = frozenset(),
) -> tuple[str, ...]:
    """Return the free callee names of calls in first-use order.

    A call ``f(...)`` whose ``f`` is not bound by an enclosing lambda
    parameter or factor index contributes ``f``.

    Parameters
    ----------
    expr : LetExprNode
        The expression to scan.
    bound : frozenset[str]
        Names already bound around ``expr``, which are not free.

    Returns
    -------
    tuple[str, ...]
        Each free callee once, in the order of its first occurrence.

    Raises
    ------
    TypeError
        If the scan reaches an unsupported let-expression variant.
    """
    found: list[str] = []

    def visit(node: surface.LetExprNode, local_bound: frozenset[str]) -> None:
        if isinstance(node, surface.LetExprCall):
            if node.func not in local_bound and node.func not in found:
                found.append(node.func)
        elif isinstance(node, surface.LetExprLambda):
            visit(node.body, local_bound | {node.param})
            return
        elif isinstance(node, surface.LetExprFactor):
            inner = local_bound | {binder.var for binder in node.binders}
            for child in let_expr_children(node):
                visit(child, inner)
            return
        elif isinstance(node, LetExprTabulation | LetExprReduction):
            visit(node.body, local_bound | {binder.name for binder in node.binders})
            return
        elif isinstance(node, LetExprCaseValue):
            for branch in node.branches:
                visit(
                    branch.body,
                    local_bound
                    if branch.binder is None
                    else local_bound | {branch.binder},
                )
            return
        for child in let_expr_children(node):
            visit(child, local_bound)

    visit(expr, bound)
    return tuple(found)


def substitute_let_expr(
    expr: surface.LetExprNode,
    substitution: Mapping[str, surface.LetExprNode],
    *,
    callees: Mapping[str, str] | None = None,
    index_substitution: Mapping[str, surface.LetExprNode] | None = None,
) -> surface.LetExprNode:
    """Substitute expressions for free variables in ``expr`` without capture.

    A lambda parameter or factor binder that would capture a free name of a
    replacement is renamed to a fresh name first. A replacement that is a
    name without a position takes that of the name it replaces.

    Parameters
    ----------
    expr : LetExprNode
        The expression to rewrite.
    substitution : Mapping[str, LetExprNode]
        The replacement for each free variable name.
    callees : Mapping[str, str] or None
        The replacement name for each free callee of a call
        ``f(...)``. A callee bound by an enclosing lambda or factor is
        not free and keeps its name; a binder that would capture a
        replacement callee name is renamed like any other capture.
    index_substitution : Mapping[str, LetExprNode] or None
        Optional overrides in the direct index positions of an indexing node.
        All other positions use ``substitution``. This preserves the separate
        value and index origins of a target language without a second walk.

    Returns
    -------
    LetExprNode
        ``expr`` with every free occurrence of a key replaced.

    Raises
    ------
    TypeError
        If the rewrite reaches an unsupported let-expression variant.
    """
    callee_map: Mapping[str, str] = {} if callees is None else callees
    index_map = (
        substitution
        if index_substitution is None
        else dict(substitution) | dict(index_substitution)
    )

    occupied = set(free_let_names(expr, include_callees=True))
    replacement_maps = (
        (substitution,) if index_map is substitution else (substitution, index_map)
    )
    for replacements in replacement_maps:
        for replacement in replacements.values():
            occupied.update(free_let_names(replacement, include_callees=True))
    occupied.update(callee_map.values())
    for node in walk_let_expr(expr):
        if isinstance(node, surface.LetExprLambda):
            occupied.add(node.param)
        elif isinstance(node, surface.LetExprFactor):
            occupied.update(binder.var for binder in node.binders)
        elif isinstance(node, LetExprTabulation | LetExprReduction):
            occupied.update(binder.name for binder in node.binders)
        elif isinstance(node, LetExprCaseValue):
            occupied.update(
                branch.binder for branch in node.branches if branch.binder is not None
            )

    def fresh(base: str) -> str:
        suffix = 1
        candidate = f"{base}_{suffix}"
        while candidate in occupied:
            suffix += 1
            candidate = f"{base}_{suffix}"
        occupied.add(candidate)
        return candidate

    def replacement_names(
        active: Mapping[str, surface.LetExprNode],
        active_indices: Mapping[str, surface.LetExprNode],
        active_callees: Mapping[str, str],
        body: surface.LetExprNode,
    ) -> set[str]:
        used_keys = set(free_let_names(body))
        replacements_by_slot = (
            (active,) if active_indices is active else (active, active_indices)
        )
        names = {
            name
            for replacements in replacements_by_slot
            for key in used_keys & replacements.keys()
            for name in free_let_names(replacements[key], include_callees=True)
        }
        used_callees = set(free_let_names(body, include_callees=True))
        names.update(
            active_callees[key] for key in used_callees & active_callees.keys()
        )
        return names

    def replace(
        node: surface.LetExprNode,
        active: Mapping[str, surface.LetExprNode],
        active_callees: Mapping[str, str],
        active_indices: Mapping[str, surface.LetExprNode],
        *,
        in_index_slot: bool = False,
    ) -> surface.LetExprNode:
        if isinstance(node, surface.LetExprVar):
            table = active_indices if in_index_slot else active
            replaced = table.get(node.name)
            if replaced is not None:
                if isinstance(replaced, surface.LetExprVar) and not replaced.line:
                    return replaced.with_(line=node.line, col=node.col)
                return replaced
            head, _, members = node.name.partition(".")
            if members and head in table:
                return _member_access(table[head], members, node)
            return node

        def rewrite(child: surface.LetExprNode) -> surface.LetExprNode:
            """Recurse into an ordinary value position, retaining active scopes."""
            return replace(child, active, active_callees, active_indices)

        if isinstance(
            node,
            surface.LetExprLiteral
            | surface.LetExprImaginary
            | surface.LetExprBool
            | surface.LetExprUnit
            | surface.LetExprString
            | LetExprHole,
        ):
            return node
        if isinstance(node, surface.LetExprBinOp):
            return node.with_(
                left=rewrite(node.left),
                right=rewrite(node.right),
            )
        if isinstance(node, surface.LetExprUnaryOp):
            return node.with_(operand=rewrite(node.operand))
        if isinstance(node, surface.LetExprCall):
            return node.with_(
                func=active_callees.get(node.func, node.func),
                args=tuple(map(rewrite, node.args)),
            )
        if isinstance(node, surface.LetExprIndex):
            return node.with_(
                array=rewrite(node.array),
                indices=tuple(
                    replace(
                        item, active, active_callees, active_indices, in_index_slot=True
                    )
                    for item in node.indices
                ),
            )
        if isinstance(node, surface.LetExprList | surface.LetExprTuple):
            return node.with_(items=tuple(map(rewrite, node.items)))
        if isinstance(node, surface.LetExprLambda):
            inner = {key: value for key, value in active.items() if key != node.param}
            inner_indices = (
                inner
                if active_indices is active
                else {
                    key: value
                    for key, value in active_indices.items()
                    if key != node.param
                }
            )
            inner_callees = {
                key: value for key, value in active_callees.items() if key != node.param
            }
            param = node.param
            body = node.body
            if param in replacement_names(inner, inner_indices, inner_callees, body):
                renamed = fresh(param)
                alpha = {
                    param: surface.LetExprVar(
                        name=renamed, line=node.line, col=node.col
                    )
                }
                body = replace(
                    body,
                    alpha,
                    {param: renamed},
                    alpha,
                )
                param = renamed
            return node.with_(
                param=param, body=replace(body, inner, inner_callees, inner_indices)
            )
        if isinstance(node, surface.LetExprFactor):
            bound = {binder.var for binder in node.binders}
            inner = {key: value for key, value in active.items() if key not in bound}
            inner_indices = (
                inner
                if active_indices is active
                else {
                    key: value
                    for key, value in active_indices.items()
                    if key not in bound
                }
            )
            inner_callees = {
                key: value for key, value in active_callees.items() if key not in bound
            }
            bodies = (() if node.body is None else (node.body,)) + tuple(
                case.value for case in node.cases
            )
            captures = {
                name
                for body in bodies
                for name in replacement_names(inner, inner_indices, inner_callees, body)
            }
            binders = list(node.binders)
            body = node.body
            cases = node.cases
            for position, binder in enumerate(binders):
                if binder.var not in captures:
                    continue
                renamed = fresh(binder.var)
                alpha = {
                    binder.var: surface.LetExprVar(
                        name=renamed,
                        line=binder.line,
                        col=binder.col,
                    )
                }
                alpha_callees = {binder.var: renamed}
                body = (
                    None if body is None else replace(body, alpha, alpha_callees, alpha)
                )
                cases = tuple(
                    case.with_(value=replace(case.value, alpha, alpha_callees, alpha))
                    for case in cases
                )
                binders[position] = binder.with_(var=renamed)
            return node.with_(
                binders=tuple(binders),
                body=None
                if body is None
                else replace(body, inner, inner_callees, inner_indices),
                cases=tuple(
                    case.with_(
                        value=replace(case.value, inner, inner_callees, inner_indices)
                    )
                    for case in cases
                ),
            )
        if isinstance(node, LetExprTabulation | LetExprReduction):
            bound = {binder.name for binder in node.binders}
            inner = {key: value for key, value in active.items() if key not in bound}
            inner_indices = (
                inner
                if active_indices is active
                else {
                    key: value
                    for key, value in active_indices.items()
                    if key not in bound
                }
            )
            inner_callees = {
                key: value for key, value in active_callees.items() if key not in bound
            }
            captures = replacement_names(inner, inner_indices, inner_callees, node.body)
            axis_binders = list(node.binders)
            body = node.body
            for position, binder in enumerate(axis_binders):
                if binder.name not in captures:
                    continue
                renamed = fresh(binder.name)
                alpha = {
                    binder.name: surface.LetExprVar(
                        name=renamed, line=binder.line, col=binder.col
                    )
                }
                body = replace(body, alpha, {binder.name: renamed}, alpha)
                axis_binders[position] = binder.with_(name=renamed)
            return node.with_(
                binders=tuple(axis_binders),
                body=replace(body, inner, inner_callees, inner_indices),
            )
        if isinstance(node, surface.LetExprMethodCall):
            return node.with_(
                receiver=rewrite(node.receiver),
                args=tuple(map(rewrite, node.args)),
            )
        if isinstance(node, surface.QiecConstructorValue):
            return node.with_(fields=tuple(map(rewrite, node.fields)))
        if isinstance(node, surface.QiecAnnotatedValue):
            return node.with_(value=rewrite(node.value))
        if isinstance(node, LetExprRecord):
            return node.with_(
                base=None if node.base is None else rewrite(node.base),
                fields=tuple(
                    field.with_(value=rewrite(field.value)) for field in node.fields
                ),
            )
        if isinstance(node, LetExprInjection):
            return node.with_(
                payload=None if node.payload is None else rewrite(node.payload)
            )
        if isinstance(node, LetExprProjection):
            return node.with_(record=rewrite(node.record))
        if isinstance(node, LetExprCaseValue):
            branches = []
            for branch in node.branches:
                if branch.binder is None:
                    branches.append(branch.with_(body=rewrite(branch.body)))
                    continue
                binder = branch.binder
                inner = {key: value for key, value in active.items() if key != binder}
                inner_indices = (
                    inner
                    if active_indices is active
                    else {
                        key: value
                        for key, value in active_indices.items()
                        if key != binder
                    }
                )
                inner_callees = {
                    key: value for key, value in active_callees.items() if key != binder
                }
                body = branch.body
                if binder in replacement_names(
                    inner, inner_indices, inner_callees, body
                ):
                    renamed = fresh(binder)
                    alpha = {
                        binder: surface.LetExprVar(
                            name=renamed, line=branch.line, col=branch.col
                        )
                    }
                    body = replace(body, alpha, {binder: renamed}, alpha)
                    binder = renamed
                branches.append(
                    branch.with_(
                        binder=binder,
                        body=replace(body, inner, inner_callees, inner_indices),
                    )
                )
            return node.with_(branches=tuple(branches))
        if isinstance(node, SelfTraversingExpression):
            return node.with_let_children(tuple(map(rewrite, node.let_children())))
        raise TypeError(
            f"substitute_let_expr: unsupported let-expression variant "
            f"{type(node).__name__}"
        )

    return replace(expr, substitution, callee_map, index_map)


def pattern_bound_names(
    pattern: surface.QiecPattern,
) -> tuple[surface.QiecLocalBinding | surface.QiecTypeName, ...]:
    """The names a pattern may bind, as the parser sees them.

    A bare name in a pattern is a variable unless the matched type
    declares a nullary constructor of that name, which only elaboration
    can tell; tools offer every bare name as a possible binder.

    Parameters
    ----------
    pattern : surface.QiecPattern
        The pattern.

    Returns
    -------
    tuple[surface.QiecLocalBinding | surface.QiecTypeName, ...]
        The value names as local bindings (with their annotations) and the
        static names as type names, in source order.
    """
    if isinstance(pattern, surface.QiecNamePattern):
        return (
            surface.QiecLocalBinding(
                name=pattern.name,
                type_expr=pattern.type_expr,
                line=pattern.line,
                col=pattern.col,
            ),
        )
    if isinstance(pattern, surface.QiecConstructorPattern):
        return (
            *pattern.static_binders,
            *(name for item in pattern.arguments for name in pattern_bound_names(item)),
        )
    if isinstance(pattern, surface.QiecBinderPattern):
        return (
            *(
                surface.QiecLocalBinding(name=name, line=pattern.line, col=pattern.col)
                for name in pattern.binders
            ),
            *pattern_bound_names(pattern.body),
        )
    if isinstance(pattern, surface.QiecTuplePattern):
        return tuple(
            name for item in pattern.items for name in pattern_bound_names(item)
        )
    if isinstance(pattern, surface.QiecRecordPattern):
        names: list[surface.QiecLocalBinding | surface.QiecTypeName] = []
        for field in pattern.fields:
            if field.pattern is None:
                names.append(
                    surface.QiecLocalBinding(
                        name=field.label, line=field.line, col=field.col
                    )
                )
            else:
                names.extend(pattern_bound_names(field.pattern))
        return tuple(names)
    if isinstance(pattern, surface.QiecOrPattern):
        return pattern_bound_names(pattern.alternatives[0])
    if isinstance(pattern, surface.QiecAsPattern):
        return (
            *pattern_bound_names(pattern.pattern),
            surface.QiecLocalBinding(
                name=pattern.name, line=pattern.line, col=pattern.col
            ),
        )
    return ()


def scoped_names(node: dx.Model) -> Mapping[str, tuple[str, ...]]:
    """The value names a node binds, by the field they scope over.

    A bare name in a pattern is counted as a variable, as
    `pattern_bound_names` reads it.

    Parameters
    ----------
    node : dx.Model
        A node of an expression, of a computation, or of a declaration of one.

    Returns
    -------
    Mapping[str, tuple[str, ...]]
        For each field of the node that is in the scope of a binder the
        node introduces, the names it binds there; empty for a node that
        binds none.
    """
    if isinstance(node, surface.QiecPureBinding | surface.QiecBindComputation):
        return {"then": (node.binder.name,)}
    if isinstance(node, surface.QiecPatternBinding | surface.QiecPatternBind):
        return {"then": _pattern_variables(node.pattern)}
    if isinstance(node, surface.QiecCaseBranch):
        names = _pattern_variables(node.pattern)
        return {"guard": names, "body": names}
    if isinstance(node, surface.LetExprLambda):
        return {"body": (node.param,)}
    if isinstance(node, surface.LetExprFactor):
        names = tuple(binder.var for binder in node.binders)
        return {"body": names, "cases": names}
    if isinstance(node, LetExprTabulation | LetExprReduction):
        return {"body": tuple(binder.name for binder in node.binders)}
    if isinstance(node, LetExprCaseBranch):
        return {} if node.binder is None else {"body": (node.binder,)}
    if isinstance(node, surface.QiecHandlerReturnClause):
        return {"body": (node.binder.name,)}
    if isinstance(node, surface.QiecHandlerOperationClause):
        return {"body": tuple(item.name for item in node.parameters)}
    if isinstance(node, surface.QiecComputationDecl):
        names = tuple(item.name for item in node.parameters)
        return {"body": names, "locals": names}
    return {}


def _pattern_variables(pattern: surface.QiecPattern) -> tuple[str, ...]:
    """The value variables a pattern may bind.

    Parameters
    ----------
    pattern : surface.QiecPattern
        The pattern.

    Returns
    -------
    tuple[str, ...]
        The names `pattern_bound_names` gives, without the static ones.
    """
    return tuple(
        item.name
        for item in pattern_bound_names(pattern)
        if isinstance(item, surface.QiecLocalBinding)
    )


def _member_access(
    record: surface.LetExprNode, members: str, at: surface.LetExprVar
) -> surface.LetExprNode:
    """Read dotted fields of an expression substituted for a name.

    Parameters
    ----------
    record : LetExprNode
        The expression replacing the head of a dotted name ``x.l.m``.
    members : str
        The field path after the head, ``l.m``.
    at : LetExprVar
        The dotted name, for its position.

    Returns
    -------
    LetExprNode
        A dotted name when the replacement is a name, else one projection
        per field.
    """
    if isinstance(record, surface.LetExprVar):
        return record.with_(name=f"{record.name}.{members}")
    result = record
    for label in members.split("."):
        result = LetExprProjection(record=result, label=label, line=at.line, col=at.col)
    return result


__all__ = [
    "call_binding_name",
    "SelfTraversingExpression",
    "free_let_callees",
    "free_let_names",
    "let_expr_children",
    "map_let_expr",
    "pattern_bound_names",
    "positional_application",
    "substitute_let_expr",
    "walk_let_expr",
]
