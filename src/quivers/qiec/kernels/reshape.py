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

from typing import cast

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
    dimension_type,
    product_dimension,
    split_tensor,
    tensor,
)
from quivers.qiec.axes import dimension_size, product_components
from quivers.qiec.phrases import (
    Mention,
    mention_axis,
    mention_size,
    mention_static,
    phrase,
)
from quivers.qiec.terms import KernelOptionValue
from quivers.qiec.types import (
    AbstractAxisExtent,
    AxisExtent,
    IndexTerm,
    TypeExpr,
    multiply_indices,
    product_type,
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

    The merged axis ranges over the product of the two axes' types, a
    positional extent ``e`` ranging over ``Fin e``, so ``Real[Fin 3, Fin 2]``
    flattens to ``Real[Fin 3 * Fin 2]`` and ``Real[A, Fin 2]`` to
    ``Real[A * Fin 2]``.

    Raises
    ------
    KernelTypeError
        If the operand has fewer than two axes, ``axis`` names its last
        axis, or an axis ranges over an index sort.
    """
    element, axes = split_tensor("flatten", "x", typing.operands[0], rank=2)
    position = _position("flatten", typing.options["axis"], len(axes) - 1)
    merged = product_dimension("flatten", axes[position], axes[position + 1])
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

    A positional axis splits into two positional factors whose sizes
    multiply to its own. An axis over a product type splits into the axes
    over its factors, ``Fin e`` among them as the positional extent ``e``.

    Raises
    ------
    KernelTypeError
        If ``axis`` names no axis, a positional axis is split into a named
        factor, or the factors' product is not the axis.
    """
    element, axes = split_tensor("unflatten", "x", typing.operands[0], rank=1)
    position = _position("unflatten", typing.options["axis"], len(axes))
    split = axes[position]
    outer = _factor(typing, "outer")
    inner = _factor(typing, "inner")
    if not _named(split) and (_named(outer) or _named(inner)):
        raise KernelTypeError(
            "kernel:unflatten:extent",
            phrase(
                "unflatten splits the positional axis ",
                mention_static(split),
                " into positional factors, not ",
                mention_static(outer),
                " and ",
                mention_static(inner),
            ),
        )
    if not _is_product(split, outer, inner):
        raise KernelTypeError(
            "kernel:unflatten:extent",
            phrase(
                "unflatten splits ",
                mention_static(split),
                ", which is not the product of ",
                mention_static(outer),
                " and ",
                mention_static(inner),
            ),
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
        The factors.

    Returns
    -------
    bool
        For a positional axis, whether the size polynomials agree. For one
        over a product type, whether the outer factor ranges over its first
        component and the inner one over the rest: the second component of
        a binary product, the product of the remaining components of a
        longer one, whose layout is the same. A dimension's size is that
        of the type it ranges over, so the sizes then agree.
    """
    if not _named(split):
        return multiply_indices(outer, inner) == multiply_indices(split)
    assert isinstance(split, AxisExtent | AbstractAxisExtent)
    if not isinstance(split.axis, TypeExpr.__value__):
        return False
    components = product_components(cast(TypeExpr, split.axis))
    if components is None:
        return False
    try:
        first = dimension_type("unflatten", outer)
        second = dimension_type("unflatten", inner)
    except KernelTypeError:
        return False
    rest = components[1] if len(components) == 2 else product_type(*components[1:])
    return first == components[0] and second == rest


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


def _written(dimension: IndexTerm) -> tuple[str | Mention, ...]:
    """A dimension as a diagnostic writes it: its type, ``Fin e`` if positional.

    Parameters
    ----------
    dimension : IndexTerm
        A tensor dimension.

    Returns
    -------
    tuple[str | Mention, ...]
        The pieces of a phrase that mention it.
    """
    if isinstance(dimension, AxisExtent | AbstractAxisExtent):
        return (mention_axis(dimension.axis),)
    return ("Fin ", mention_size(dimension))


def _reindex_rule(typing: KernelTyping) -> TypeExpr:
    """``F[..., T, ...]`` to ``F[..., U, ...]`` for ``|T| = |U|``.

    The sizes are compared as polynomials in the static variables and the
    size atoms of abstract families, so ``|W| + |S|`` and ``|S| + |W|``
    are one size and a family's size is no number.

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
    assert not isinstance(target, bool | int | float | str), (
        "an index option is normalized to an index term of sort Nat"
    )
    sizes = (
        multiply_indices(dimension_size(source)),
        multiply_indices(dimension_size(target)),
    )
    if sizes[0] != sizes[1]:
        raise KernelTypeError(
            "kernel:reindex_axis:size",
            phrase(
                "reindex_axis moves ",
                *_written(source),
                ", of size ",
                mention_size(sizes[0]),
                ", to ",
                *_written(target),
                ", of size ",
                mention_size(sizes[1]),
                "; an order isomorphism needs equal sizes",
            ),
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
    statics: tuple[str, ...] = (),
    identity: bool = False,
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
    statics : tuple[str, ...]
        The options its static arguments fill, in order.
    identity : bool
        Whether it leaves every entry where it is at the same shape, so a
        target renders a call as its operand.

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
        statics=statics,
        identity=identity,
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
        statics=("to",),
        identity=True,
    ),
)
"""The reshape catalogue."""


__all__: list[str] = []
