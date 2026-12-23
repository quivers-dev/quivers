"""Reshaping axes as tensor kernels: ``flatten``, ``unflatten``, ``reindex_axis``.

A tensor over two adjacent axes ``A`` and ``B`` holds the same entries as
one over the single axis ``A * B``, whose elements are the pairs with ``A``
varying slowest. ``flatten`` merges two adjacent axes into their product
and ``unflatten`` splits a product axis into its outermost factor and the
rest, so each undoes the other and neither moves an entry.

The product of two positional extents is the size polynomial of their
product, ``Fin nat_mul(n, m)``, and the product of two axes named by finite
types is the axis over the product type; an axis named by a type is never
merged with a positional one. ``unflatten`` reads its two factors from the
options ``outer`` and ``inner``, whose product must be the split axis: the
checked lowering fills both for a named product axis, from the factor
types, and the source writes ``inner`` (and may write ``outer``) for a
positional one, the other then being the exact quotient.

``reindex_axis`` moves one axis from its type ``T`` to a type ``U`` of the
same size along the order isomorphism, the element at position ``k`` of
``T`` going to the element at position ``k`` of ``U``: ``Real[Fin 3 * Fin
2]`` to ``Real[Fin 6]`` and back, or ``Real[Fin 2 + Fin 3]`` to ``Real[Fin
5]``. The two sizes must have one normal form. It moves no entry, so its
implementation is the identity.

All three act along the ``axis`` option, a position counted from the
outermost axis or, when negative, from the innermost; the core stores it
counted from the innermost, as the axis catalogue does.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import torch

from quivers.qiec.tensor_kernels import (
    KernelCall,
    KernelExample,
    KernelOutput,
    KernelTypeError,
    KernelTyping,
    OperandSpec,
    OptionSpec,
    TensorKernelSpec,
    axis_product,
    split_tensor,
    tensor,
)
from quivers.qiec.terms import KernelOptionValue
from quivers.qiec.kinds import NAT
from quivers.qiec.types import (
    AbstractAxisExtent,
    AxisExtent,
    IndexLiteral,
    IndexTerm,
    TypeExpr,
    multiply_indices,
    render_static,
)

_FAMILY = "reshape"


def _position(kernel: str, axis: KernelOptionValue, positions: int) -> int:
    """The outermost-first position an ``axis`` option names.

    Parameters
    ----------
    kernel : str
        For the diagnostic.
    axis : KernelOptionValue
        The option, counted from the outermost axis, or from the innermost
        when negative.
    positions : int
        How many positions the option may name.

    Returns
    -------
    int
        The position, in ``range(positions)``.

    Raises
    ------
    KernelTypeError
        If the option names no admissible position.
    """
    if (
        not isinstance(axis, int)
        or isinstance(axis, bool)
        or not -positions <= axis < positions
    ):
        raise KernelTypeError(
            f"kernel:{kernel}:axis",
            f"{kernel} acts at axis {axis!r}, which is not one of its "
            f"{positions} admissible positions",
        )
    return axis % positions


def _named(axis: IndexTerm) -> bool:
    """Whether an axis is named by a type.

    Parameters
    ----------
    axis : IndexTerm
        The axis.

    Returns
    -------
    bool
        True for a named or an abstract named extent.
    """
    return isinstance(axis, AxisExtent | AbstractAxisExtent)


def _flatten_rule(typing: KernelTyping) -> TypeExpr:
    """``F[..., A, B, ...]`` to ``F[..., A * B, ...]``.

    Parameters
    ----------
    typing : KernelTyping
        The call.

    Returns
    -------
    TypeExpr
        The operand's type with the axis at ``axis`` and the next one
        replaced by their product.

    Raises
    ------
    KernelTypeError
        If the operand has fewer than two axes, ``axis`` names its last
        axis, or the two axes mix a named and a positional extent.
    """
    element, axes = split_tensor("flatten", "x", typing.operands[0], rank=2)
    position = _position("flatten", typing.options["axis"], len(axes) - 1)
    merged = axis_product("flatten", axes[position], axes[position + 1])
    return tensor(element, (*axes[:position], merged, *axes[position + 2 :]))


def _flatten_canonical(typing: KernelTyping) -> Mapping[str, KernelOptionValue]:
    """The options of a checked ``flatten``, its axis counted from the end.

    Parameters
    ----------
    typing : KernelTyping
        The call.

    Returns
    -------
    Mapping[str, KernelOptionValue]
        The options with ``axis`` negative.
    """
    _, axes = split_tensor("flatten", "x", typing.operands[0], rank=2)
    positions = len(axes) - 1
    position = _position("flatten", typing.options["axis"], positions)
    return {**typing.options, "axis": position - positions}


def _flatten(call: KernelCall) -> KernelOutput:
    """Run ``flatten``.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    KernelOutput
        The operand with the two axes merged, row-major.
    """
    operand = _tensor(call)
    start = _negative(call, "flatten") - 1
    return torch.flatten(operand, start, start + 1)


def _unflatten_rule(typing: KernelTyping) -> TypeExpr:
    """``F[..., A * B, ...]`` to ``F[..., A, B, ...]``.

    Parameters
    ----------
    typing : KernelTyping
        The call.

    Returns
    -------
    TypeExpr
        The operand's type with the axis at ``axis`` replaced by the
        ``outer`` and ``inner`` axes.

    Raises
    ------
    KernelTypeError
        If ``axis`` names no axis, a factor is not an extent of the axis's
        kind, or the factors' product is not the axis.
    """
    element, axes = split_tensor("unflatten", "x", typing.operands[0], rank=1)
    position = _position("unflatten", typing.options["axis"], len(axes))
    split = axes[position]
    outer = _factor(typing, "outer")
    inner = _factor(typing, "inner")
    if _named(split) != _named(outer) or _named(split) != _named(inner):
        raise KernelTypeError(
            "kernel:unflatten:extent",
            f"unflatten splits {render_static(split)} into factors of its own "
            f"kind, not {render_static(outer)} and {render_static(inner)}",
        )
    if not _is_product(split, outer, inner):
        raise KernelTypeError(
            "kernel:unflatten:extent",
            f"unflatten splits {render_static(split)}, which is not the product "
            f"of {render_static(outer)} and {render_static(inner)}",
        )
    return tensor(element, (*axes[:position], outer, inner, *axes[position + 1 :]))


def _factor(typing: KernelTyping, name: str) -> IndexTerm:
    """One factor option of a checked ``unflatten``.

    Parameters
    ----------
    typing : KernelTyping
        The call.
    name : str
        ``"outer"`` or ``"inner"``.

    Returns
    -------
    IndexTerm
        The option's extent.

    Raises
    ------
    KernelTypeError
        If the option is not an extent.
    """
    value = typing.options[name]
    if isinstance(value, bool | int | float | str):
        raise KernelTypeError(
            "kernel:unflatten:option", f"unflatten's option {name!r} is an extent"
        )
    return value


def _is_product(split: IndexTerm, outer: IndexTerm, inner: IndexTerm) -> bool:
    """Whether an axis is the product of two factors, outer-major.

    Parameters
    ----------
    split : IndexTerm
        The axis split.
    outer, inner : IndexTerm
        The factors, of the axis's kind.

    Returns
    -------
    bool
        For positional extents, whether the size polynomials agree; for
        named ones, whether the axis is over the product of the factors'
        types with the product of their cardinalities.
    """
    if not _named(split):
        return multiply_indices(outer, inner) == multiply_indices(split)
    try:
        product = axis_product("unflatten", outer, inner)
    except KernelTypeError:
        return False
    assert isinstance(product, AxisExtent | AbstractAxisExtent)
    assert isinstance(split, AxisExtent | AbstractAxisExtent)
    if product.axis != split.axis:
        return False
    if isinstance(product, AxisExtent) and isinstance(split, AxisExtent):
        return product.value == split.value
    return isinstance(product, AbstractAxisExtent) == isinstance(
        split, AbstractAxisExtent
    )


def _unflatten_canonical(typing: KernelTyping) -> Mapping[str, KernelOptionValue]:
    """The options of a checked ``unflatten``, its axis counted from the end.

    Parameters
    ----------
    typing : KernelTyping
        The call.

    Returns
    -------
    Mapping[str, KernelOptionValue]
        The options with ``axis`` negative.
    """
    _, axes = split_tensor("unflatten", "x", typing.operands[0], rank=1)
    position = _position("unflatten", typing.options["axis"], len(axes))
    return {**typing.options, "axis": position - len(axes)}


def _unflatten(call: KernelCall) -> KernelOutput:
    """Run ``unflatten``.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    KernelOutput
        The operand with the axis split, row-major.

    Raises
    ------
    ValueError
        If a factor is not an extent.
    """
    operand = _tensor(call)
    sizes = []
    for name in ("outer", "inner"):
        size = call.options[name]
        if not isinstance(size, int) or isinstance(size, bool):
            raise ValueError(f"unflatten's option {name!r} is not an extent")
        sizes.append(size)
    return torch.unflatten(operand, _negative(call, "unflatten"), tuple(sizes))


def _size(axis: IndexTerm) -> IndexTerm | None:
    """The number of positions of an axis, as a size polynomial.

    Parameters
    ----------
    axis : IndexTerm
        A positional extent or an axis named by a finite type.

    Returns
    -------
    IndexTerm or None
        The extent itself for a positional axis, the cardinality of a named
        one, and its size polynomial for one whose size is symbolic; None
        for an axis whose type reaches an abstract family.
    """
    if isinstance(axis, AxisExtent):
        return IndexLiteral(value=axis.value, sort=NAT)
    if isinstance(axis, AbstractAxisExtent):
        return axis.size
    return multiply_indices(axis)


def _reindex_rule(typing: KernelTyping) -> TypeExpr:
    """``F[..., T, ...]`` to ``F[..., U, ...]`` for ``|T| = |U|``.

    Parameters
    ----------
    typing : KernelTyping
        The call.

    Returns
    -------
    TypeExpr
        The operand's type with the axis at ``axis`` replaced by ``to``.

    Raises
    ------
    KernelTypeError
        If ``axis`` names no axis, ``to`` is not an axis, or the two sizes
        do not have one normal form.
    """
    element, axes = split_tensor("reindex_axis", "x", typing.operands[0], rank=1)
    position = _position("reindex_axis", typing.options["axis"], len(axes))
    source = axes[position]
    target = typing.options["to"]
    if isinstance(target, bool | int | float | str):
        raise KernelTypeError(
            "kernel:reindex_axis:option", "reindex_axis's option 'to' is an axis"
        )
    sizes = (_size(source), _size(target))
    if sizes[0] is None or sizes[1] is None:
        abstract = render_static(source if sizes[0] is None else target)
        raise KernelTypeError(
            "kernel:reindex_axis:size",
            f"reindex_axis moves {render_static(source)} to "
            f"{render_static(target)}, and the size of {abstract} is fixed only "
            "once the abstract family it reaches is realized",
        )
    if multiply_indices(sizes[0]) != multiply_indices(sizes[1]):
        raise KernelTypeError(
            "kernel:reindex_axis:size",
            f"reindex_axis moves {render_static(source)}, of size "
            f"{render_static(sizes[0])}, to {render_static(target)}, of size "
            f"{render_static(sizes[1])}; an order isomorphism needs equal sizes",
        )
    return tensor(element, (*axes[:position], target, *axes[position + 1 :]))


def _reindex_canonical(typing: KernelTyping) -> Mapping[str, KernelOptionValue]:
    """The options of a checked ``reindex_axis``, its axis counted from the end.

    Parameters
    ----------
    typing : KernelTyping
        The call.

    Returns
    -------
    Mapping[str, KernelOptionValue]
        The options with ``axis`` negative.
    """
    _, axes = split_tensor("reindex_axis", "x", typing.operands[0], rank=1)
    position = _position("reindex_axis", typing.options["axis"], len(axes))
    return {**typing.options, "axis": position - len(axes)}


def _reindex(call: KernelCall) -> KernelOutput:
    """Run ``reindex_axis``, which moves no entry.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    KernelOutput
        The operand.
    """
    return _tensor(call)


def _tensor(call: KernelCall) -> torch.Tensor:
    """The operand of a reshape call.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    torch.Tensor
        The operand.

    Raises
    ------
    ValueError
        If the operand is not a tensor.
    """
    operand = call.operands[0]
    if not isinstance(operand, torch.Tensor):
        raise ValueError("a reshape kernel's operand is a tensor")
    return operand


def _negative(call: KernelCall, kernel: str) -> int:
    """The canonical axis option, counted from the innermost axis.

    Parameters
    ----------
    call : KernelCall
        The call.
    kernel : str
        For the diagnostic.

    Returns
    -------
    int
        The axis, negative.

    Raises
    ------
    ValueError
        If the axis is not canonical.
    """
    axis = call.options["axis"]
    if not isinstance(axis, int) or isinstance(axis, bool) or axis >= 0:
        raise ValueError(f"{kernel} reads a canonical negative axis, not {axis!r}")
    return axis


def _kernel(
    name: str,
    summary: str,
    options: tuple[OptionSpec, ...],
    rule: Callable[[KernelTyping], TypeExpr],
    implementation: Callable[[KernelCall], KernelOutput],
    canonical: Callable[[KernelTyping], Mapping[str, KernelOptionValue]],
    example: KernelExample | None = None,
    exact: bool = False,
) -> TensorKernelSpec:
    """Declare one reshape kernel.

    Parameters
    ----------
    name : str
        The builtin name.
    summary : str
        The one-sentence result.
    options : tuple[OptionSpec, ...]
        The static options.
    rule : Callable[[KernelTyping], TypeExpr]
        The type rule.
    implementation : Callable[[KernelCall], KernelOutput]
        The implementation.
    canonical : Callable[[KernelTyping], Mapping[str, KernelOptionValue]]
        The canonical spelling of its options.
    example : KernelExample | None
        A call the kernel computes, for a kernel with a required option.
    exact : bool
        Whether the implementation accepts exact rational operands.

    Returns
    -------
    TensorKernelSpec
        The declaration.
    """
    return TensorKernelSpec(
        name=name,
        family=_FAMILY,
        summary=summary,
        operands=(OperandSpec(name="x"),),
        options=options,
        rule=rule,
        implementation=implementation,
        canonical=canonical,
        example=example,
        exact=exact,
    )


KERNELS: tuple[TensorKernelSpec, ...] = (
    _kernel(
        "flatten",
        "two adjacent axes merged into their product axis, the first varying slowest",
        (OptionSpec(name="axis", kind="int", default=-1),),
        _flatten_rule,
        _flatten,
        _flatten_canonical,
    ),
    _kernel(
        "unflatten",
        "a product axis split into its outer and inner factors",
        (
            OptionSpec(name="axis", kind="int", default=-1),
            OptionSpec(name="outer", kind="index"),
            OptionSpec(name="inner", kind="index"),
        ),
        _unflatten_rule,
        _unflatten,
        _unflatten_canonical,
        example=KernelExample(
            operands=(torch.arange(12, dtype=torch.float64).reshape(2, 6),),
            options=(("outer", 2), ("inner", 3)),
        ),
    ),
    _kernel(
        "reindex_axis",
        "an axis moved to another finite type of the same size, position by position",
        (
            OptionSpec(name="axis", kind="int", default=-1),
            OptionSpec(name="to", kind="index"),
        ),
        _reindex_rule,
        _reindex,
        _reindex_canonical,
        example=KernelExample(
            operands=(torch.arange(6, dtype=torch.float64),),
            options=(("to", 6),),
        ),
        exact=True,
    ),
)
"""The reshape catalogue."""


__all__: list[str] = []
