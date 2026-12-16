"""The squared-exponential covariance on the BUGS-language targets.

BUGS and JAGS state a matrix only through relations on its entries, so a
Gaussian-process covariance argument
([`IRArgKernel`][quivers.transpile.ir.IRArgKernel]) is bound first, as
one deterministic relation over a pair of loops,

``gp_K_<site>[i, j] <- pow(amplitude, 2) * exp(-0.5 * D / pow(length_scale, 2))
+ equals(i, j) * jitter``

where ``D`` sums ``pow(x[i, d] - x[j, d], 2)`` over the features ``d``
(``pow(x[i] - x[j], 2)`` for locations of one feature). The site then
reads the bound matrix by name, as it reads any covariance.
"""

from __future__ import annotations

from collections.abc import Callable

from quivers.dsl.ast_nodes.let_expressions import (
    LetExprBinOp,
    LetExprCall,
    LetExprIndex,
    LetExprLiteral,
    LetExprNode,
    LetExprUnaryOp,
    LetExprVar,
)
from quivers.transpile._api import UnsupportedConstruct
from quivers.transpile.ir import (
    CSReal,
    DimStatic,
    IRArg,
    IRArgKernel,
    IRArgRef,
    IRDeterministic,
    Plate,
)
from quivers.transpile.renderers._bugs_helpers import irarg_letexpr

#: The kernels the relation below spells.
RENDERED_KERNELS: frozenset[str] = frozenset({"rbf"})

#: The axis names of the covariance relation's two loops; the renderers
#: name a loop over an axis ``a`` ``m_a``.
_ROW_AXIS = "i"
_COLUMN_AXIS = "j"


def _square(operand: LetExprNode) -> LetExprNode:
    """``pow(operand, 2)``.

    Parameters
    ----------
    operand : LetExprNode
        The expression squared.

    Returns
    -------
    LetExprNode
        The square.
    """
    return LetExprCall(func="pow", args=(operand, LetExprLiteral(value=2.0)))


def _location(inputs: str, point: LetExprNode, feature: int | None) -> LetExprNode:
    """One coordinate of one input location.

    Parameters
    ----------
    inputs : str
        The name of the input locations, a vector or a matrix.
    point : LetExprNode
        The location's one-based loop variable.
    feature : int | None
        The feature, counted from zero as every QVR index is, or
        ``None`` for locations of one feature held as a vector.

    Returns
    -------
    LetExprNode
        ``x[point]`` or ``x[point, feature]``.
    """
    array = LetExprVar(name=inputs)
    if feature is None:
        return LetExprIndex(array=array, indices=(point,))
    return LetExprIndex(
        array=array,
        indices=(point, LetExprLiteral(value=float(feature), integral=True)),
    )


def kernel_relation(name: str, kernel: IRArgKernel, backend: str) -> IRDeterministic:
    """The deterministic relation that binds a kernel covariance.

    Parameters
    ----------
    name : str
        The name the covariance is bound to.
    kernel : IRArgKernel
        The covariance argument.
    backend : str
        The target, for refusals.

    Returns
    -------
    IRDeterministic
        The entrywise relation binding one ``grid_size`` by
        ``grid_size`` matrix, looped over a pair of axes whose loop
        variables its expression reads; a later relation reads the
        matrix whole, by its name.

    Raises
    ------
    UnsupportedConstruct
        If the kernel is not the squared-exponential one, or the inputs
        are not a named array: a loop reads its locations by subscript,
        and these languages subscript only a name.
    """
    if kernel.kernel not in RENDERED_KERNELS:
        raise UnsupportedConstruct(f"qvr-{backend}", [f"arg:kernel:{kernel.kernel}"])
    inputs = kernel.inputs
    if not isinstance(inputs, IRArgRef) or inputs.indices:
        raise UnsupportedConstruct(
            f"qvr-{backend}",
            [
                f"arg:kernel:inputs:{type(inputs).__name__}: the covariance "
                f"relation subscripts its input locations inside a loop, and "
                f"{backend} subscripts only a named array"
            ],
        )
    row = LetExprVar(name=f"m_{_ROW_AXIS}")
    column = LetExprVar(name=f"m_{_COLUMN_AXIS}")
    features: tuple[int | None, ...] = (
        (None,) if kernel.features == 1 else tuple(range(kernel.features))
    )
    distance: LetExprNode | None = None
    for feature in features:
        term = _square(
            LetExprBinOp(
                op="-",
                left=_location(inputs.name, row, feature),
                right=_location(inputs.name, column, feature),
            )
        )
        distance = (
            term
            if distance is None
            else LetExprBinOp(op="+", left=distance, right=term)
        )
    assert distance is not None
    exponent = LetExprBinOp(
        op="/",
        left=LetExprBinOp(
            op="*",
            left=LetExprUnaryOp(operand=LetExprLiteral(value=0.5)),
            right=distance,
        ),
        right=_square(irarg_letexpr(backend, kernel.length_scale, {})),
    )
    entry = LetExprBinOp(
        op="+",
        left=LetExprBinOp(
            op="*",
            left=_square(irarg_letexpr(backend, kernel.amplitude, {})),
            right=LetExprCall(func="exp", args=(exponent,)),
        ),
        right=LetExprBinOp(
            op="*",
            left=LetExprCall(func="equals", args=(row, column)),
            right=LetExprLiteral(value=kernel.jitter),
        ),
    )
    return IRDeterministic(
        name=name,
        expr=entry,
        constraint=CSReal(),
        plate=Plate(
            event_dims=(),
            batch_dims=(
                DimStatic(size=kernel.grid_size, name=_ROW_AXIS),
                DimStatic(size=kernel.grid_size, name=_COLUMN_AXIS),
            ),
        ),
    )


def bind_kernels(
    site: str,
    args: tuple[IRArg, ...],
    backend: str,
    emit: Callable[[IRDeterministic], None],
) -> tuple[IRArg, ...]:
    """Bind each kernel covariance a site reads, and refer to it by name.

    Parameters
    ----------
    site : str
        The site's name, from which the bound matrix is named.
    args : tuple[IRArg, ...]
        The site's arguments.
    backend : str
        The target, for refusals.
    emit : Callable[[IRDeterministic], None]
        The renderer's emission of a deterministic relation.

    Returns
    -------
    tuple[IRArg, ...]
        The arguments, each kernel replaced by a reference to its bound
        matrix ``gp_K<position>_<site>``.
    """
    bound: list[IRArg] = []
    for position, arg in enumerate(args):
        if not isinstance(arg, IRArgKernel):
            bound.append(arg)
            continue
        name = f"gp_K{position}_{site}"
        emit(kernel_relation(name, arg, backend))
        bound.append(IRArgRef(name=name))
    return tuple(bound)


__all__ = ["RENDERED_KERNELS", "bind_kernels", "kernel_relation"]
