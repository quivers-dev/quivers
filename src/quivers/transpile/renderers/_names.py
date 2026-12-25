"""The names a plan reads, each declared before it is read.

A plan reads a name in a distribution's argument, in a computed value, a
score or a call's argument, and in its return. A target program is written
from the plan in order, so a name the plan reads must be an input or a value
bound earlier; otherwise the emitted program would read a variable it never
defines.
"""

from __future__ import annotations

from collections.abc import Iterator

from quivers.dsl.let_expr_traversal import free_let_names
from quivers.transpile._api import UnsupportedConstruct
from quivers.transpile.ir import (
    IRArg,
    IRArgBroadcast,
    IRArgKernel,
    IRArgList,
    IRArgMatrix,
    IRArgRef,
    IRCall,
    IRDataInput,
    IRDeterministic,
    IRMarginalize,
    IRNode,
    IRObserve,
    IRProgram,
    IRReturn,
    IRSample,
    IRScore,
)


def _argument_reads(argument: IRArg) -> Iterator[str]:
    """The names a distribution's argument reads.

    A family reference names a morphism of the module, which the renderer
    resolves in the module, so it is no read of the program's names.

    Parameters
    ----------
    argument : IRArg
        The argument.

    Yields
    ------
    str
        Each name, in the order of its occurrence.
    """
    parts: tuple[IRArg, ...] = ()
    if isinstance(argument, IRArgRef):
        yield argument.name
        parts = argument.indices
    elif isinstance(argument, IRArgBroadcast):
        parts = (argument.value,)
    elif isinstance(argument, IRArgList):
        parts = argument.elements
    elif isinstance(argument, IRArgMatrix):
        parts = argument.rows
    elif isinstance(argument, IRArgKernel):
        parts = (argument.length_scale, argument.amplitude, argument.inputs)
    for part in parts:
        yield from _argument_reads(part)


def _node_reads(node: IRNode) -> Iterator[str]:
    """The names a plan's node reads itself, a marginalize's scope apart.

    Parameters
    ----------
    node : IRNode
        The node.

    Yields
    ------
    str
        Each name, in the order of its occurrence.
    """
    if isinstance(node, IRSample | IRObserve | IRMarginalize):
        for argument in node.args:
            yield from _argument_reads(argument)
    elif isinstance(node, IRDeterministic | IRScore):
        yield from free_let_names(node.expr)
    elif isinstance(node, IRCall):
        for value in node.arguments:
            yield from free_let_names(value)
    elif isinstance(node, IRReturn):
        yield from node.names


def _undeclared(body: tuple[IRNode, ...], declared: frozenset[str]) -> Iterator[str]:
    """The names a body reads that nothing before the read declares.

    A marginalize's latent, and what its scope binds, are declared within
    the scope alone: the block sums them out.

    Parameters
    ----------
    body : tuple[IRNode, ...]
        The nodes, in order.
    declared : frozenset[str]
        The names declared before the body.

    Yields
    ------
    str
        Each such name, once per read.
    """
    for node in body:
        yield from (name for name in _node_reads(node) if name not in declared)
        if isinstance(node, IRMarginalize):
            yield from _undeclared(node.scope, declared | {node.latent})
        elif isinstance(
            node,
            IRDataInput | IRSample | IRObserve | IRDeterministic | IRScore | IRCall,
        ):
            declared = declared | {node.name}


def refuse_undeclared_names(ir: IRProgram, target: str) -> None:
    """Refuse a plan that reads a name it does not declare.

    Parameters
    ----------
    ir : IRProgram
        The plan.
    target : str
        The transpile target.

    Raises
    ------
    UnsupportedConstruct
        If a node reads a name that is no input and that no earlier node
        binds, with one ``program:undeclared-name:<program>:<name>`` for
        each.
    """
    names = dict.fromkeys(
        _undeclared(ir.body, frozenset(item.name for item in ir.inputs))
    )
    if names:
        raise UnsupportedConstruct(
            f"qvr-{target}",
            [f"program:undeclared-name:{ir.name}:{name}" for name in names],
        )


__all__ = ["refuse_undeclared_names"]
