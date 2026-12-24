"""Axis-generic tensor operations as tensor kernels.

Every kernel here acts along one axis of its first operand, named by the
``axis`` option: a position counted from the outermost axis (``0``) or,
when negative, from the innermost (``-1``, the default). The rule checks
the position against the operand's rank and the call's canonical options
store it counted from the innermost axis, so ``axis=0`` and ``axis=-3`` of
a rank-three operand are one term, and leading axes a runtime adds (a
batch of runs, positions under [`torch.func.vmap`][torch.func.vmap]) never
shift it. Each implementation is one function of
[`quivers.qiec.axis_kernels`][quivers.qiec.axis_kernels].

Two kinds of kernel are declared:

* source builtins of their own name: ``median``, ``quantile``, ``argsort``,
  ``topk``, ``gather``, ``scatter_add``, ``segment_sum``, ``segment_max``,
  ``segment_min``, ``interpolate``, ``compact`` and ``runs``;
* kernels without a builtin entry (``surface=False``) that the checked
  lowering builds when an existing builtin is called with an ``axis``
  (``sum(x, axis=0)`` is the kernel ``sum_axis``), when ``slice`` reads a
  start computed at run time (``window``), and when ``concat`` joins along
  another axis (``concat_axis``). An existing builtin called without an
  axis keeps its own term.

A check of the data (an index outside its axis, a quantile level outside
``[0, 1]``, more entries than a capacity holds) aborts the run with a
[`KernelAbort`][quivers.qiec.tensor_kernels.KernelAbort] and a stable code,
stated before any entry is read.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Literal, cast

import torch

from quivers.qiec import axis_kernels as K
from quivers.qiec.axes import dimension_size, named_extent
from quivers.qiec.kinds import NAT, UserIndexSort
from quivers.qiec.tensor_kernels import (
    HostOption,
    KernelCall,
    KernelExample,
    KernelNative,
    KernelSpelling,
    KernelOutput,
    KernelTypeError,
    KernelTyping,
    OperandSpec,
    OptionSpec,
    TensorKernelSpec,
    literal_extent,
    position_type,
    record,
    require_axis,
    split_tensor,
    tensor,
)
from quivers.qiec.terms import KernelOptionValue
from quivers.qiec.types import (
    BOOL,
    INT,
    REAL,
    AbstractAxisExtent,
    AxisExtent,
    IndexLiteral,
    IndexTerm,
    TypeExpr,
    add_indices,
    fin_type,
    render_static,
    sum_type,
)
from quivers.qiec.phrases import mention_static, phrase

_FAMILY = "axis"

_AXIS = OptionSpec(name="axis", kind="int", default=-1)
"""The axis an operation acts along; the last by default."""

_NUMBERS: frozenset[TypeExpr] = frozenset({REAL, INT})
"""The element types an order or sum operation admits."""


# ---------------------------------------------------------------------------
# Rule helpers
# ---------------------------------------------------------------------------


def _elements(
    kernel: str, operand: str, element: TypeExpr, admitted: frozenset[TypeExpr]
) -> TypeExpr:
    """Require an element type to be admitted.

    Parameters
    ----------
    kernel, operand : str
        For the diagnostic.
    element : TypeExpr
        The element type.
    admitted : frozenset[TypeExpr]
        The admitted element types.

    Returns
    -------
    TypeExpr
        The element type.

    Raises
    ------
    KernelTypeError
        If the element is not admitted.
    """
    if element not in admitted:
        names = " or ".join(sorted(render_static(item) for item in admitted))
        raise KernelTypeError(
            f"kernel:{kernel}:element",
            phrase(
                f"{kernel} takes {operand} with {names} entries, not ",
                mention_static(element),
            ),
            operand=element,
        )
    return element


def _position(kernel: str, axis: KernelOptionValue, rank: int) -> int:
    """The outermost-first position of an ``axis`` option.

    Parameters
    ----------
    kernel : str
        For the diagnostic.
    axis : KernelOptionValue
        The option, counted from the outermost axis, or from the innermost
        when negative.
    rank : int
        The operand's rank.

    Returns
    -------
    int
        The position, in ``range(rank)``.

    Raises
    ------
    KernelTypeError
        If the option names no axis of the operand.
    """
    if not isinstance(axis, int) or isinstance(axis, bool) or not -rank <= axis < rank:
        raise KernelTypeError(
            f"kernel:{kernel}:axis",
            f"{kernel} acts along axis {axis!r}, which a tensor of {rank} axes "
            f"does not have",
        )
    return axis % rank


def _axis_of(
    kernel: str, typing: KernelTyping, operand: str = "x", index: int = 0
) -> tuple[TypeExpr, tuple[IndexTerm, ...], int]:
    """Split an operand and locate its ``axis``.

    Parameters
    ----------
    kernel : str
        The kernel.
    typing : KernelTyping
        The call.
    operand : str
        The operand's name.
    index : int
        The operand's position.

    Returns
    -------
    tuple[TypeExpr, tuple[IndexTerm, ...], int]
        The element type, the axes, and the axis position.

    Raises
    ------
    KernelTypeError
        If the operand is not a tensor or has no such axis.
    """
    element, axes = split_tensor(kernel, operand, typing.operands[index], rank=1)
    return element, axes, _position(kernel, typing.options["axis"], len(axes))


def _canonical_axis(
    kernel: str, index: int = 0
) -> Callable[[KernelTyping], Mapping[str, KernelOptionValue]]:
    """The canonical options of an axis kernel: the axis counted from the end.

    Parameters
    ----------
    kernel : str
        The kernel.
    index : int
        The position of the operand the axis belongs to.

    Returns
    -------
    Callable[[KernelTyping], Mapping[str, KernelOptionValue]]
        Maps a checked call to its options with ``axis`` negative.
    """

    def canonical(typing: KernelTyping) -> Mapping[str, KernelOptionValue]:
        """Express the selected axis as an offset from the end.

        Parameters
        ----------
        typing : KernelTyping
            The operand type and authored axis option.

        Returns
        -------
        Mapping[str, KernelOptionValue]
            The checked options with a canonical negative axis.
        """
        _, axes = split_tensor(kernel, "x", typing.operands[index], rank=1)
        rank = len(axes)
        position = _position(kernel, typing.options["axis"], rank)
        return {**typing.options, "axis": position - rank}

    return canonical


def _dim(call: KernelCall) -> int:
    """The canonical axis an implementation acts along.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    int
        The axis counted from the end, negative.

    Raises
    ------
    ValueError
        If the axis is not canonical.
    """
    axis = call.options["axis"]
    if not isinstance(axis, int) or isinstance(axis, bool) or axis >= 0:
        raise ValueError(
            f"an axis kernel reads a canonical negative axis, not {axis!r}"
        )
    return axis


def _operand(call: KernelCall, index: int) -> torch.Tensor:
    """A required operand of a call.

    Parameters
    ----------
    call : KernelCall
        The call.
    index : int
        The operand's position.

    Returns
    -------
    torch.Tensor
        The operand.

    Raises
    ------
    ValueError
        If the operand is absent.
    """
    operand = call.operands[index]
    if operand is None:
        raise ValueError(f"operand {index} of an axis kernel is absent")
    return operand


def _extent_option(call: KernelCall, name: str) -> int:
    """An index option as an integer.

    Parameters
    ----------
    call : KernelCall
        The call.
    name : str
        The option.

    Returns
    -------
    int
        Its value.

    Raises
    ------
    ValueError
        If the option is not an integer.
    """
    value = call.options[name]
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"the option {name!r} is not an extent")
    return value


def _without(axes: tuple[IndexTerm, ...], position: int) -> tuple[IndexTerm, ...]:
    """Axes with one position removed.

    Parameters
    ----------
    axes : tuple[IndexTerm, ...]
        The axes.
    position : int
        The position removed.

    Returns
    -------
    tuple[IndexTerm, ...]
        The remaining axes.
    """
    return (*axes[:position], *axes[position + 1 :])


def _replaced(
    axes: tuple[IndexTerm, ...], position: int, *replacement: IndexTerm
) -> tuple[IndexTerm, ...]:
    """Axes with one position replaced.

    Parameters
    ----------
    axes : tuple[IndexTerm, ...]
        The axes.
    position : int
        The position replaced.
    *replacement : IndexTerm
        The axes written in its place.

    Returns
    -------
    tuple[IndexTerm, ...]
        The new axes.
    """
    return (*axes[:position], *replacement, *axes[position + 1 :])


def _extent(typing: KernelTyping, name: str) -> IndexTerm:
    """An index option of a checked call.

    Parameters
    ----------
    typing : KernelTyping
        The call.
    name : str
        The option.

    Returns
    -------
    IndexTerm
        The option's index term.

    Raises
    ------
    KernelTypeError
        If the option is not an index term.
    """
    value = typing.options[name]
    if isinstance(value, bool | int | float | str):
        raise KernelTypeError(f"kernel:axis:{name}", f"{name} is an extent")
    return value


def _same_frame(
    kernel: str,
    left: tuple[IndexTerm, ...],
    right: tuple[IndexTerm, ...],
    position: int,
    what: str,
) -> None:
    """Require two operands to share their axes except one.

    Parameters
    ----------
    kernel : str
        For the diagnostic.
    left, right : tuple[IndexTerm, ...]
        The operands' axes.
    position : int
        The axis whose extents may differ.
    what : str
        The operands, for the diagnostic.

    Raises
    ------
    KernelTypeError
        If the ranks or another axis differ.
    """
    if len(left) != len(right):
        raise KernelTypeError(
            f"kernel:{kernel}:rank",
            f"{kernel} takes {what} of one rank, not {len(left)} and {len(right)}",
        )
    for axis, (first, second) in enumerate(zip(left, right, strict=True)):
        if axis != position:
            require_axis(kernel, f"{what} to agree on axis {axis}", second, first)


# ---------------------------------------------------------------------------
# Spellings
# ---------------------------------------------------------------------------

_JAX_NN = (("jax", "nn"), "jnn")
_JAX_SPECIAL = (("jax", "scipy", "special"), "jsp")


def _native(
    *path: str,
    module: tuple[tuple[str, ...], str] | None = None,
    keywords: tuple[tuple[str, str], ...] = (("axis", "axis"),),
    sequences: tuple[str, ...] = (),
    constants: tuple[tuple[str, HostOption], ...] = (),
    outputs: tuple[int, ...] = (),
) -> KernelNative:
    """A native spelling that passes the axis by keyword.

    Parameters
    ----------
    *path : str
        The function's dotted path.
    module : tuple[tuple[str, ...], str] or None
        The import the path needs and its alias, or ``None``.
    keywords : tuple[tuple[str, str], ...]
        Each operand or option passed by keyword and the target's keyword;
        the axis as ``axis`` by default.
    sequences : tuple[str, ...]
        The options the target reads as a one-item sequence.
    constants : tuple[tuple[str, HostOption], ...]
        Keyword arguments always passed.
    outputs : tuple[int, ...]
        The native tuple positions of a record's declared outputs.

    Returns
    -------
    KernelNative
        The spelling.
    """
    import_path, alias = module if module is not None else ((), "")
    return KernelNative(
        path=path,
        import_path=import_path,
        import_alias=alias,
        keywords=keywords,
        sequences=sequences,
        constants=constants,
        outputs=outputs,
    )


_DIM = (("axis", "dim"),)
"""torch names the axis ``dim``."""

#: Each kernel's spelling per transpile target. A spelling is recorded only
#: where the target's function computes the kernel's declared value along
#: the canonical (negative) axis on batched operands: a native sort or
#: top-k whose order among ties is unspecified, a cumulative maximum that
#: returns a pair, quantiles whose levels lead the result, or a gather that
#: clamps an index out of range instead of failing is not a spelling. A
#: target absent from a kernel's table refuses it with the declaration's
#: reason.
_SPELLINGS: Mapping[str, Mapping[str, KernelSpelling]] = {
    "sum_axis": {
        "pyro": _native("torch", "sum", keywords=_DIM),
        "numpyro": _native("jnp", "sum"),
    },
    "prod_axis": {
        "pyro": _native("torch", "prod", keywords=_DIM),
        "numpyro": _native("jnp", "prod"),
    },
    "mean_axis": {
        "pyro": _native("torch", "mean", keywords=_DIM),
        "numpyro": _native("jnp", "mean"),
    },
    "logsumexp_axis": {
        "pyro": _native("torch", "logsumexp", keywords=_DIM),
        "numpyro": _native("jsp", "logsumexp", module=_JAX_SPECIAL),
    },
    "amax": {
        "pyro": _native("torch", "amax", keywords=_DIM),
        "numpyro": _native("jnp", "max"),
    },
    "amin": {
        "pyro": _native("torch", "amin", keywords=_DIM),
        "numpyro": _native("jnp", "min"),
    },
    "var": {
        "pyro": _native(
            "torch", "var", keywords=(("axis", "dim"), ("correction", "correction"))
        ),
        "numpyro": _native(
            "jnp", "var", keywords=(("axis", "axis"), ("correction", "ddof"))
        ),
    },
    "std": {
        "pyro": _native(
            "torch", "std", keywords=(("axis", "dim"), ("correction", "correction"))
        ),
        "numpyro": _native(
            "jnp", "std", keywords=(("axis", "axis"), ("correction", "ddof"))
        ),
    },
    "argmax": {
        "pyro": _native("torch", "argmax", keywords=_DIM),
        "numpyro": _native("jnp", "argmax"),
    },
    "argmin": {
        "pyro": _native("torch", "argmin", keywords=_DIM),
        "numpyro": _native("jnp", "argmin"),
    },
    "median": {
        "pyro": _native("torch", "quantile", keywords=_DIM, constants=(("q", 0.5),)),
        "numpyro": _native("jnp", "median"),
    },
    "cumsum_axis": {
        "pyro": _native("torch", "cumsum", keywords=_DIM),
        "numpyro": _native("jnp", "cumsum"),
    },
    "cumprod": {
        "pyro": _native("torch", "cumprod", keywords=_DIM),
        "numpyro": _native("jnp", "cumprod"),
    },
    "flip": {
        "pyro": _native(
            "torch", "flip", keywords=(("axis", "dims"),), sequences=("axis",)
        ),
        "numpyro": _native("jnp", "flip"),
    },
    "sort_axis": {
        "numpyro": _native(
            "jnp",
            "sort",
            keywords=(("axis", "axis"), ("descending", "descending")),
            constants=(("stable", True),),
        ),
    },
    "argsort": {
        "pyro": _native(
            "torch",
            "argsort",
            keywords=(("axis", "dim"), ("descending", "descending")),
            constants=(("stable", True),),
        ),
        "numpyro": _native(
            "jnp",
            "argsort",
            keywords=(("axis", "axis"), ("descending", "descending")),
            constants=(("stable", True),),
        ),
    },
    "softmax_axis": {
        "pyro": _native("torch", "softmax", keywords=_DIM),
        "numpyro": _native("jnn", "softmax", module=_JAX_NN),
    },
    "log_softmax_axis": {
        "pyro": _native("torch", "log_softmax", keywords=_DIM),
        "numpyro": _native("jnn", "log_softmax", module=_JAX_NN),
    },
    "softmin": {
        "pyro": _native("torch", "nn", "functional", "softmin", keywords=_DIM),
    },
    "glu": {
        "pyro": _native("torch", "nn", "functional", "glu", keywords=_DIM),
        "numpyro": _native("jnn", "glu", module=_JAX_NN),
    },
    "gather": {
        "pyro": _native(
            "torch", "gather", keywords=(("axis", "dim"), ("index", "index"))
        ),
    },
    "scatter_add": {
        "pyro": _native(
            "torch",
            "scatter_add",
            keywords=(("axis", "dim"), ("index", "index"), ("values", "src")),
        ),
    },
}


# ---------------------------------------------------------------------------
# Reductions and scans along an axis
# ---------------------------------------------------------------------------

type _Result = TypeExpr | Literal["positions"] | None
"""A result element: a type, the positions along the axis, or the operand's."""

_REDUCTION_ELEMENTS: Mapping[str, tuple[frozenset[TypeExpr], _Result]] = {
    "sum": (_NUMBERS, None),
    "prod": (_NUMBERS, None),
    "max": (_NUMBERS, None),
    "min": (_NUMBERS, None),
    "mean": (frozenset({REAL}), None),
    "logsumexp": (frozenset({REAL}), None),
    "var": (frozenset({REAL}), None),
    "std": (frozenset({REAL}), None),
    "amax": (_NUMBERS, None),
    "amin": (_NUMBERS, None),
    "argmax": (_NUMBERS, "positions"),
    "argmin": (_NUMBERS, "positions"),
    "median": (frozenset({REAL}), None),
}
"""Each reduction's admitted elements and its result element: ``"positions"``
for positions along the axis, ``None`` for the operand's element."""

_SCAN_ELEMENTS: Mapping[str, tuple[frozenset[TypeExpr], _Result]] = {
    "cumsum": (_NUMBERS, None),
    "cumprod": (_NUMBERS, None),
    "cummax": (_NUMBERS, None),
    "cummin": (_NUMBERS, None),
    "flip": (frozenset({REAL, INT, BOOL}), None),
    "sort": (_NUMBERS, None),
    "argsort": (_NUMBERS, "positions"),
    "softmax": (frozenset({REAL}), None),
    "softmin": (frozenset({REAL}), None),
    "log_softmax": (frozenset({REAL}), None),
    "normalize": (frozenset({REAL}), None),
}
"""Each shape-keeping operation's admitted elements and result element."""


_NONEMPTY = frozenset(
    {"mean", "max", "min", "amax", "amin", "argmax", "argmin", "median"}
)
"""The reductions that have no value over an empty axis."""


def _reduction_rule(operator: str, kernel: str) -> Callable[[KernelTyping], TypeExpr]:
    """The rule of a reduction along an axis.

    Parameters
    ----------
    operator : str
        The reduction.
    kernel : str
        The kernel's name.

    Returns
    -------
    Callable[[KernelTyping], TypeExpr]
        The rule: the operand without the axis.
    """
    admitted, result = _REDUCTION_ELEMENTS[operator]

    def rule(typing: KernelTyping) -> TypeExpr:
        """Type an axis reduction.

        Parameters
        ----------
        typing : KernelTyping
            The element type, shape, and selected reduction axis.

        Returns
        -------
        TypeExpr
            The operand shape with that axis removed and the reduction element type.

        Raises
        ------
        KernelTypeError
            If an axis is empty and the chosen reduction has no result there,
            or the reduction returns positions along an axis over an index
            sort, whose terms are no values.
        """
        element, axes, position = _axis_of(kernel, typing)
        _elements(kernel, "x", element, admitted)
        if operator in _NONEMPTY and (literal_extent(axes[position]) == 0):
            raise KernelTypeError(
                f"kernel:{kernel}:empty",
                f"{kernel} of an empty axis has no value",
            )
        if result == "positions":
            return tensor(
                position_type(kernel, axes[position]), _without(axes, position)
            )
        return tensor(result or element, _without(axes, position))

    return rule


def _reduction_implementation(operator: str) -> Callable[[KernelCall], KernelOutput]:
    """The implementation of a reduction along an axis.

    Parameters
    ----------
    operator : str
        The reduction.

    Returns
    -------
    Callable[[KernelCall], KernelOutput]
        The implementation.
    """

    def implementation(call: KernelCall) -> KernelOutput:
        """Reduce the selected tensor axis.

        Parameters
        ----------
        call : KernelCall
            The tensor, axis, and variance correction when applicable.

        Returns
        -------
        KernelOutput
            One result per position in the unreduced axes.
        """
        value = _operand(call, 0)
        dim = _dim(call)
        if operator in ("var", "std"):
            correction = _extent_option(call, "correction")
            reduce = torch.var if operator == "var" else torch.std
            return reduce(value, dim=dim, correction=correction)
        if operator == "argmax":
            return torch.argmax(value, dim=dim)
        if operator == "argmin":
            return torch.argmin(value, dim=dim)
        if operator == "amax":
            return torch.amax(value, dim=dim)
        if operator == "amin":
            return torch.amin(value, dim=dim)
        return K.reduce_axis(cast(K.AxisReduction, operator), value, dim)

    return implementation


def _scan_rule(operator: str, kernel: str) -> Callable[[KernelTyping], TypeExpr]:
    """The rule of a shape-keeping operation along an axis.

    Parameters
    ----------
    operator : str
        The operation.
    kernel : str
        The kernel's name.

    Returns
    -------
    Callable[[KernelTyping], TypeExpr]
        The rule: the operand's shape, with the result element.
    """
    admitted, result = _SCAN_ELEMENTS[operator]

    def rule(typing: KernelTyping) -> TypeExpr:
        """Type a scan without removing its scanned axis.

        Parameters
        ----------
        typing : KernelTyping
            The operand element type and the axis to scan.

        Returns
        -------
        TypeExpr
            A tensor with the same axes and the scan result element type.

        Raises
        ------
        KernelTypeError
            If the operation returns positions along an axis over an index
            sort, whose terms are no values.
        """
        element, axes, position = _axis_of(kernel, typing)
        _elements(kernel, "x", element, admitted)
        if result == "positions":
            return tensor(position_type(kernel, axes[position]), axes)
        return tensor(result or element, axes)

    return rule


def _positions_along(
    kernel: str, output: str
) -> Callable[[KernelTyping], Mapping[str, IndexTerm]]:
    """The axis a kernel's output holds positions along.

    Parameters
    ----------
    kernel : str
        The kernel.
    output : str
        The output that holds the positions, or the empty label for a
        tensor result.

    Returns
    -------
    Callable[[KernelTyping], Mapping[str, IndexTerm]]
        Maps a checked call to the output and the operand's ``axis``.
    """

    def positions(typing: KernelTyping) -> Mapping[str, IndexTerm]:
        """Locate the axis of a checked call.

        Parameters
        ----------
        typing : KernelTyping
            The call.

        Returns
        -------
        Mapping[str, IndexTerm]
            The output and the axis.
        """
        _, axes, position = _axis_of(kernel, typing)
        return {output: axes[position]}

    return positions


def _scan_implementation(operator: str) -> Callable[[KernelCall], KernelOutput]:
    """The implementation of a shape-keeping operation along an axis.

    Parameters
    ----------
    operator : str
        The operation.

    Returns
    -------
    Callable[[KernelCall], KernelOutput]
        The implementation.
    """

    def implementation(call: KernelCall) -> KernelOutput:
        """Apply the operation along the selected tensor axis.

        Parameters
        ----------
        call : KernelCall
            The input tensor, axis and scan direction when applicable.

        Returns
        -------
        KernelOutput
            The transformed tensor with the same axis lengths.
        """
        value = _operand(call, 0)
        dim = _dim(call)
        if operator == "flip":
            return torch.flip(value, dims=(dim,))
        if operator == "softmin":
            return torch.softmax(-value, dim=dim)
        descending = bool(call.options.get("descending", False))
        return K.scan_axis(
            cast(K.AxisScan, operator), value, dim, descending=descending
        )

    return implementation


def _axis_kernel(
    name: str,
    operator: str,
    *,
    reduction: bool,
    surface: bool,
    summary: str,
    gradient: str = "",
) -> TensorKernelSpec:
    """Declare one reduction or shape-keeping operation along an axis.

    Parameters
    ----------
    name : str
        The kernel's name.
    operator : str
        The operation.
    reduction : bool
        Whether it removes the axis.
    surface : bool
        Whether it is a source builtin of its own name.
    summary : str
        One sentence for completion and documentation.
    gradient : str
        Where the derivative is undefined, or empty.

    Returns
    -------
    TensorKernelSpec
        The declaration. An operation that returns positions along its axis
        is computed by comparing entries, which the rationals order exactly,
        so it accepts exact operands.
    """
    positional = (_REDUCTION_ELEMENTS if reduction else _SCAN_ELEMENTS)[operator][
        1
    ] == "positions"
    options = [_AXIS]
    if operator in ("var", "std"):
        options.append(OptionSpec(name="correction", kind="int", default=1))
    if operator in ("sort", "argsort"):
        options.append(OptionSpec(name="descending", kind="bool", default=False))
    return TensorKernelSpec(
        name=name,
        family=_FAMILY,
        summary=summary,
        operands=(OperandSpec(name="x"),),
        options=tuple(sorted(options, key=lambda option: option.name)),
        rule=(_reduction_rule if reduction else _scan_rule)(operator, operator),
        implementation=(
            _reduction_implementation if reduction else _scan_implementation
        )(operator),
        canonical=_canonical_axis(operator),
        gradient=gradient,
        surface=surface,
        spellings=_SPELLINGS.get(name, {}),
        positions=_positions_along(operator, "") if positional else None,
        exact=positional,
    )


_FIRST_TIE = "ties pass the gradient to one tied entry"
_SHARED_TIE = "ties share the gradient equally"

_REDUCTIONS: tuple[tuple[str, bool, str, str], ...] = (
    ("sum", False, "the sum", ""),
    ("prod", False, "the product", ""),
    ("max", False, "the greatest entry", _FIRST_TIE),
    ("min", False, "the least entry", _FIRST_TIE),
    ("mean", False, "the mean", ""),
    ("logsumexp", False, "the log of the sum of exponentials", ""),
    ("var", True, "the variance with a correction to the count", ""),
    ("std", True, "the standard deviation with a correction to the count", ""),
    ("amax", True, "the greatest entry", _SHARED_TIE),
    ("amin", True, "the least entry", _SHARED_TIE),
    ("argmax", True, "the position of the first greatest entry", ""),
    ("argmin", True, "the position of the first least entry", ""),
    (
        "median",
        True,
        "the middle order statistic, or the mean of the two middle ones for an "
        "even extent",
        "the gradient passes to the middle order statistics",
    ),
)
"""Each reduction: its operator, whether it is a builtin of its own name, what
it computes, and how its gradient treats ties. A reduction that is not its own
builtin is the ``axis`` form of the builtin of its operator's name, whose
call without an axis keeps its own term."""

_SCANS: tuple[tuple[str, bool, str], ...] = (
    ("cumsum", False, "the running sum"),
    ("cumprod", True, "the running product"),
    ("cummax", True, "the running greatest entry"),
    ("cummin", True, "the running least entry"),
    ("flip", True, "the entries in reverse order"),
    ("sort", False, "the entries in ascending order, or descending, stably"),
    ("argsort", True, "the positions that sort the entries, stably"),
    ("softmax", False, "the softmax"),
    ("softmin", True, "the softmax of the negated entries"),
    ("log_softmax", False, "the log of the softmax"),
    ("normalize", False, "the entries divided by their sum"),
)
"""Each shape-keeping operation: its operator, whether it is a builtin of its
own name, and what it computes."""


def axis_kernel_name(operator: str) -> str:
    """The kernel of an operator along an explicit axis.

    Parameters
    ----------
    operator : str
        A reduction or shape-keeping operation.

    Returns
    -------
    str
        The kernel's name: the operator itself when it is a builtin of its
        own name, else ``<operator>_axis``.
    """
    own = {name for name, surface, *_ in (*_REDUCTIONS, *_SCANS) if surface}
    return operator if operator in own else f"{operator}_axis"


_REDUCTION_KERNELS = tuple(
    _axis_kernel(
        axis_kernel_name(operator),
        operator,
        reduction=True,
        surface=surface,
        summary=f"{meaning} along one axis, which the result drops",
        gradient=gradient,
    )
    for operator, surface, meaning, gradient in _REDUCTIONS
)

_SCAN_KERNELS = tuple(
    _axis_kernel(
        axis_kernel_name(operator),
        operator,
        reduction=False,
        surface=surface,
        summary=f"{meaning} along one axis",
    )
    for operator, surface, meaning in _SCANS
)

#: The builtins whose call with an ``axis`` applies another kernel, by name.
AXIS_FORMS: Mapping[str, str] = {
    operator: axis_kernel_name(operator)
    for operator, surface, *_ in (*_REDUCTIONS, *_SCANS)
    if not surface
}


def _glu_rule(typing: KernelTyping) -> TypeExpr:
    """``Real[..., Fin 2m, ...]`` to ``Real[..., Fin m, ...]``.

    Parameters
    ----------
    typing : KernelTyping
        The call.

    Returns
    -------
    TypeExpr
        The operand with the axis halved.

    Raises
    ------
    KernelTypeError
        If the operand is not real or the axis's extent is not an even
        literal.
    """
    element, axes, position = _axis_of("glu", typing)
    _elements("glu", "x", element, frozenset({REAL}))
    extent = literal_extent(axes[position])
    if extent is None or extent % 2:
        raise KernelTypeError(
            "kernel:glu:extent",
            phrase(
                "glu halves its axis, whose extent ",
                mention_static(axes[position]),
                " is not an even literal",
            ),
        )
    return tensor(
        REAL, _replaced(axes, position, IndexLiteral(value=extent // 2, sort=NAT))
    )


def _glu(call: KernelCall) -> KernelOutput:
    """Run ``glu``.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    KernelOutput
        The first half gated by the sigmoid of the second.
    """
    return torch.nn.functional.glu(_operand(call, 0), dim=_dim(call))


# ---------------------------------------------------------------------------
# Quantiles and order selection
# ---------------------------------------------------------------------------


def _slope_medians_rule(typing: KernelTyping) -> TypeExpr:
    """Require two aligned real coordinate vectors.

    Parameters
    ----------
    typing : KernelTyping
        The two coordinate types.

    Returns
    -------
    TypeExpr
        The real vector of within-row slope medians.

    Raises
    ------
    KernelTypeError
        If the arguments are not equally shaped real vectors.
    """
    x, axes = split_tensor("pairwise_slope_medians", "x", typing.operands[0])
    y, other = split_tensor("pairwise_slope_medians", "y", typing.operands[1])
    if x != REAL or y != REAL or len(axes) != 1 or axes != other:
        raise KernelTypeError(
            "slope-medians:coordinates",
            "slope medians require equally shaped real vectors",
        )
    return tensor(REAL, axes)


def _slope_medians(call: KernelCall) -> KernelOutput:
    """Compute the pairwise slope medians of two coordinate vectors.

    Parameters
    ----------
    call : KernelCall
        The checked coordinates.

    Returns
    -------
    KernelOutput
        The median slope through each of the points.
    """
    return K._pairwise_slope_medians(_operand(call, 0), _operand(call, 1))


def _quantile_rule(typing: KernelTyping) -> TypeExpr:
    """``Real[..., A, ...]`` at a ``Real`` level, or ``Real[Fin m]`` levels.

    Parameters
    ----------
    typing : KernelTyping
        The call.

    Returns
    -------
    TypeExpr
        The operand without the axis for one level, or with the axis
        replaced by the levels' axis.

    Raises
    ------
    KernelTypeError
        If the operand or the level is not real, or the levels are not a
        vector.
    """
    element, axes, position = _axis_of("quantile", typing)
    _elements("quantile", "x", element, frozenset({REAL}))
    level = typing.operands[1]
    if level == REAL:
        return tensor(REAL, _without(axes, position))
    level_element, level_axes = split_tensor("quantile", "q", level, rank=1)
    _elements("quantile", "q", level_element, frozenset({REAL}))
    if len(level_axes) != 1:
        raise KernelTypeError(
            "kernel:quantile:level",
            "quantile takes a Real level or a vector of Real levels",
        )
    return tensor(REAL, _replaced(axes, position, level_axes[0]))


def _quantile(call: KernelCall) -> KernelOutput:
    """Run ``quantile``.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    KernelOutput
        The quantiles.
    """
    value = _operand(call, 0)
    level = torch.as_tensor(_operand(call, 1), dtype=value.dtype, device=value.device)
    return K.quantile(value, level, _dim(call))


def _topk_rule(typing: KernelTyping) -> TypeExpr:
    """The ``k`` extreme entries along an axis and their positions.

    Parameters
    ----------
    typing : KernelTyping
        The call.

    Returns
    -------
    TypeExpr
        ``{indices : Fin s[...], values : T[...]}`` with the axis replaced
        by ``Fin k``, for ``s`` the axis's size: the indices are positions
        along it.

    Raises
    ------
    KernelTypeError
        If ``k`` exceeds a statically known extent, or the axis ranges over
        an index sort, whose terms are no values.
    """
    element, axes, position = _axis_of("topk", typing)
    _elements("topk", "x", element, _NUMBERS)
    count = _extent(typing, "k")
    known, available = literal_extent(count), literal_extent(axes[position])
    if known is not None and available is not None and known > available:
        raise KernelTypeError(
            "kernel:topk:k",
            f"topk keeps {known} of an axis of {available} entries",
        )
    kept = _replaced(axes, position, count)
    return record(
        indices=tensor(position_type("topk", axes[position]), kept),
        values=tensor(element, kept),
    )


def _topk(call: KernelCall) -> KernelOutput:
    """Run ``topk``.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    KernelOutput
        The kept values and their positions.
    """
    return K.topk(
        _operand(call, 0),
        _extent_option(call, "k"),
        _dim(call),
        largest=bool(call.options["largest"]),
    )


# ---------------------------------------------------------------------------
# Indexing
# ---------------------------------------------------------------------------


def _gather_rule(typing: KernelTyping) -> TypeExpr:
    """Entries of ``x`` along an axis at ``index``, shaped like ``index``.

    Parameters
    ----------
    typing : KernelTyping
        The call.

    Returns
    -------
    TypeExpr
        ``x``'s element over ``index``'s axes.

    Raises
    ------
    KernelTypeError
        If the index is not an Int tensor of ``x``'s rank whose other axes
        are ``x``'s.
    """
    element, axes, position = _axis_of("gather", typing)
    index_element, index_axes = split_tensor("gather", "index", typing.operands[1])
    _elements("gather", "index", index_element, frozenset({INT}))
    _same_frame("gather", axes, index_axes, position, "x and index")
    return tensor(element, index_axes)


def _gather(call: KernelCall) -> KernelOutput:
    """Run ``gather``.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    KernelOutput
        The selection.
    """
    return K.gather(_operand(call, 0), _operand(call, 1), _dim(call))


def _scatter_rule(typing: KernelTyping) -> TypeExpr:
    """``target`` with ``values`` added along an axis at ``index``.

    Parameters
    ----------
    typing : KernelTyping
        The call.

    Returns
    -------
    TypeExpr
        ``target``'s type.

    Raises
    ------
    KernelTypeError
        If the index and the values differ in shape, the index is not of
        Int, or the values' other axes or element differ from the target's.
    """
    element, axes, position = _axis_of("scatter_add", typing, "target")
    _elements("scatter_add", "target", element, _NUMBERS)
    index_element, index_axes = split_tensor("scatter_add", "index", typing.operands[1])
    _elements("scatter_add", "index", index_element, frozenset({INT}))
    value_element, value_axes = split_tensor(
        "scatter_add", "values", typing.operands[2]
    )
    if value_element != element:
        raise KernelTypeError(
            "kernel:scatter_add:element",
            phrase(
                "scatter_add adds ",
                mention_static(value_element),
                " values into a ",
                mention_static(element),
                " target",
            ),
            expected=element,
            actual=value_element,
        )
    if index_axes != value_axes:
        raise KernelTypeError(
            "kernel:scatter_add:index",
            "scatter_add takes an index of the values' shape",
        )
    _same_frame("scatter_add", axes, value_axes, position, "target and values")
    operand = typing.operands[0]
    assert operand is not None
    return operand


def _scatter(call: KernelCall) -> KernelOutput:
    """Run ``scatter_add``.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    KernelOutput
        The target with the values added.
    """
    return K.scatter_add(
        _operand(call, 0), _operand(call, 1), _operand(call, 2), _dim(call)
    )


def _segment_rule(operator: str) -> Callable[[KernelTyping], TypeExpr]:
    """The rule of a segment reduction.

    Parameters
    ----------
    operator : str
        The combination.

    Returns
    -------
    Callable[[KernelTyping], TypeExpr]
        The rule: ``values`` with the axis replaced by ``Fin count``.
    """
    kernel = f"segment_{operator}"

    def rule(typing: KernelTyping) -> TypeExpr:
        """Replace one axis by its segment index space.

        Parameters
        ----------
        typing : KernelTyping
            The values, segment-ID vector, and number of segments.

        Returns
        -------
        TypeExpr
            A tensor with one entry per segment along the selected axis.

        Raises
        ------
        KernelTypeError
            If the segment IDs are not a single vector with one entry per axis position.
        """
        element, axes, position = _axis_of(kernel, typing, "values")
        _elements(kernel, "values", element, _NUMBERS)
        id_element, id_axes = split_tensor(kernel, "ids", typing.operands[1], rank=1)
        _elements(kernel, "ids", id_element, frozenset({INT}))
        if len(id_axes) != 1:
            raise KernelTypeError(
                f"kernel:{kernel}:ids",
                f"{kernel} takes a vector of segment ids, one per entry of its axis",
            )
        require_axis(kernel, "one segment id per entry", id_axes[0], axes[position])
        return tensor(element, _replaced(axes, position, _extent(typing, "count")))

    return rule


def _segment_implementation(operator: str) -> Callable[[KernelCall], KernelOutput]:
    """The implementation of a segment reduction.

    Parameters
    ----------
    operator : str
        The combination.

    Returns
    -------
    Callable[[KernelCall], KernelOutput]
        The implementation.
    """

    def implementation(call: KernelCall) -> KernelOutput:
        """Reduce groups of entries identified by segment IDs.

        Parameters
        ----------
        call : KernelCall
            The values, the IDs along one axis, and the number of segments.

        Returns
        -------
        KernelOutput
            The reduced values along the segment axis.
        """
        return K.segment_reduce(
            cast(K.SegmentReduction, operator),
            _operand(call, 0),
            _operand(call, 1),
            _extent_option(call, "count"),
            _dim(call),
        )

    return implementation


def _window_rule(typing: KernelTyping) -> TypeExpr:
    """Windows of ``length`` entries along an axis at run-time starts.

    Parameters
    ----------
    typing : KernelTyping
        The call.

    Returns
    -------
    TypeExpr
        The starts' axes, then ``x``'s axes with the axis replaced by
        ``Fin length``.

    Raises
    ------
    KernelTypeError
        If the start is not of Int, the length is zero, or a statically
        known length or start exceeds the axis.
    """
    element, axes, position = _axis_of("slice", typing)
    start = typing.operands[1]
    if start == INT:
        start_axes: tuple[IndexTerm, ...] = ()
    else:
        start_element, start_axes = split_tensor("slice", "start", start)
        _elements("slice", "start", start_element, frozenset({INT}))
    length = _extent(typing, "length")
    size, available = literal_extent(length), literal_extent(axes[position])
    if size == 0:
        raise KernelTypeError("kernel:slice:length", "a slice keeps at least one entry")
    if size is not None and available is not None and size > available:
        raise KernelTypeError(
            "kernel:slice:length",
            f"a slice of {size} entries does not fit an axis of {available}",
        )
    return tensor(element, (*start_axes, *_replaced(axes, position, length)))


def _window(call: KernelCall) -> KernelOutput:
    """Run ``window``.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    KernelOutput
        The windows.
    """
    return K.window(
        _operand(call, 0), _operand(call, 1), _extent_option(call, "length"), _dim(call)
    )


_PARTS = 64
"""The most tensors one ``concat`` joins."""


def _concat_rule(typing: KernelTyping) -> TypeExpr:
    """Join tensors along an axis: the joined axis is the sum of theirs.

    For parts ``E[F, A_0, G]``, ..., ``E[F, A_m, G]`` over one frame, the
    join is ``E[F, A_0 + ... + A_m, G]``: its axis ranges over the
    positional sum of the parts' axis types in their order, whose layout
    is the parts' entries one part after another. A part's axis type is
    the finite type that names its axis, or ``Fin e`` for a positional
    extent ``e``. The sum's size is the size sum of the parts' sizes, and
    the joined axis is named by it as every axis over a finite type is
    (`named_extent`): by the number when the size is one, and otherwise
    by the size polynomial, in static variables and in the size atoms of
    abstract families. A join is thus the authored ``E[A + B]`` exactly,
    and a definition generic in its parts' sizes has the one result type
    each of its instances has.

    Parameters
    ----------
    typing : KernelTyping
        The call.

    Returns
    -------
    TypeExpr
        The first part's type with the axis the sum of the parts' axes.

    Raises
    ------
    KernelTypeError
        If the parts differ in element, rank, or another axis, an axis
        along the join ranges over an index sort, or a positional extent
        along it is not a size.
    """
    element, axes, position = _axis_of("concat", typing, "part0")
    dimensions: list[IndexTerm] = []
    for index, operand in enumerate(typing.operands):
        if operand is None:
            continue
        part_element, part_axes = split_tensor("concat", f"part{index}", operand)
        if part_element != element:
            raise KernelTypeError(
                "kernel:concat:element",
                phrase(
                    "concat joins tensors of one element type, not ",
                    mention_static(element),
                    " and ",
                    mention_static(part_element),
                ),
                expected=element,
                actual=part_element,
            )
        _same_frame("concat", axes, part_axes, position, "the parts")
        dimensions.append(part_axes[position])
    joined = joined_dimension("concat", tuple(dimensions))
    return tensor(element, _replaced(axes, position, joined))


def joined_dimension(kernel: str, dimensions: tuple[IndexTerm, ...]) -> IndexTerm:
    """The dimension that lays axes end to end: the axis over their sum.

    The joined axis ranges over the positional sum of the parts' axis
    types, in their order, as one sum however many parts there are; its
    size is the size sum of theirs, and it is named by that size as every
    axis over a finite type is (`named_extent`).

    Parameters
    ----------
    kernel : str
        The kernel or builtin that joins them, for the diagnostic.
    dimensions : tuple[IndexTerm, ...]
        The parts' dimensions along the join, at least two.

    Returns
    -------
    IndexTerm
        The joined dimension.

    Raises
    ------
    KernelTypeError
        If a dimension ranges over an index sort, or is a positional
        extent that is not a size.
    """
    return named_extent(
        sum_type(*(_summand(kernel, dimension) for dimension in dimensions)),
        add_indices(*(dimension_size(dimension) for dimension in dimensions)),
    )


def _summand(kernel: str, dimension: IndexTerm) -> TypeExpr:
    """The finite type a tensor dimension ranges over, as a summand.

    A dimension named by a finite type ranges over that type, and a
    positional extent ``e`` over ``Fin e``.

    Parameters
    ----------
    kernel : str
        For the diagnostic.
    dimension : IndexTerm
        The dimension.

    Returns
    -------
    TypeExpr
        The type.

    Raises
    ------
    KernelTypeError
        If the dimension ranges over an index sort, whose values are
        indices and so no summand of a type; or it is a positional extent
        that is not a size.
    """
    if isinstance(dimension, AxisExtent | AbstractAxisExtent):
        axis = dimension.axis
        if isinstance(axis, UserIndexSort):
            raise KernelTypeError(
                f"kernel:{kernel}:extent",
                phrase(
                    f"{kernel} joins axes into the axis over the sum of their types, "
                    "and ",
                    mention_static(dimension),
                    " ranges over the index sort "
                    f"{axis.name}: no type has the terms of an index sort as its "
                    "elements, so an index sort is no summand",
                ),
            )
        return axis
    try:
        add_indices(dimension)
    except TypeError:
        raise KernelTypeError(
            f"kernel:{kernel}:extent",
            phrase(
                f"{kernel} joins the axes along its axis, and ",
                mention_static(dimension),
                " is not a size: write a literal, a "
                "static Nat binder, or a sum or product of them",
            ),
        ) from None
    return fin_type(dimension)


def _concat(call: KernelCall) -> KernelOutput:
    """Run ``concat_axis``.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    KernelOutput
        The joined tensor.
    """
    parts = tuple(part for part in call.operands if part is not None)
    return K.concat(parts, _dim(call))


# ---------------------------------------------------------------------------
# Interpolation
# ---------------------------------------------------------------------------


def _interpolate_rule(typing: KernelTyping) -> TypeExpr:
    """A grid read at real coordinates.

    Parameters
    ----------
    typing : KernelTyping
        The call.

    Returns
    -------
    TypeExpr
        The coordinates' leading axes followed by the grid's channel axes.

    Raises
    ------
    KernelTypeError
        If the grid or the coordinates are not real, the coordinates' last
        extent is not a literal, or it exceeds the grid's rank.
    """
    grid_element, grid_axes = split_tensor(
        "interpolate", "grid", typing.operands[0], rank=1
    )
    _elements("interpolate", "grid", grid_element, frozenset({REAL}))
    point_element, point_axes = split_tensor(
        "interpolate", "coords", typing.operands[1], rank=1
    )
    _elements("interpolate", "coords", point_element, frozenset({REAL}))
    rank = literal_extent(point_axes[-1])
    if rank is None or not 1 <= rank <= len(grid_axes):
        raise KernelTypeError(
            "kernel:interpolate:coords",
            phrase(
                f"interpolate reads coordinates whose last axis is a literal number of "
                f"grid axes, at most {len(grid_axes)}, not ",
                mention_static(point_axes[-1]),
            ),
        )
    return tensor(REAL, (*point_axes[:-1], *grid_axes[rank:]))


def _interpolate(call: KernelCall) -> KernelOutput:
    """Run ``interpolate``.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    KernelOutput
        The values at the coordinates.
    """
    padding = call.options["padding"]
    order = call.options["order"]
    assert padding in ("border", "zeros") and order in ("linear", "nearest")
    return K.interpolate(
        _operand(call, 0), _operand(call, 1), padding=padding, order=order
    )


# ---------------------------------------------------------------------------
# Compaction
# ---------------------------------------------------------------------------


def _compact_rule(typing: KernelTyping) -> TypeExpr:
    """The masked entries in order, at a static capacity.

    Parameters
    ----------
    typing : KernelTyping
        The call.

    Returns
    -------
    TypeExpr
        ``{count : Int[S...], valid : Bool[S..., Fin c], values :
        T[S..., Fin c, R...]}`` for a mask ``Bool[S..., Fin n]`` and values
        ``T[S..., Fin n, R...]``.

    Raises
    ------
    KernelTypeError
        If the mask is not Boolean or does not lead the values' axes.
    """
    mask_element, mask_axes = split_tensor(
        "compact", "mask", typing.operands[0], rank=1
    )
    _elements("compact", "mask", mask_element, frozenset({BOOL}))
    element, axes = split_tensor("compact", "values", typing.operands[1], rank=1)
    if axes[: len(mask_axes)] != mask_axes:
        raise KernelTypeError(
            "kernel:compact:mask",
            "compact takes values whose leading axes are the mask's",
        )
    capacity = _extent(typing, "capacity")
    lead = mask_axes[:-1]
    return record(
        count=tensor(INT, lead),
        valid=tensor(BOOL, (*lead, capacity)),
        values=tensor(element, (*lead, capacity, *axes[len(mask_axes) :])),
    )


def _compact(call: KernelCall) -> KernelOutput:
    """Run ``compact``.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    KernelOutput
        The kept values, the count, and the validity.
    """
    values, count, valid = K.compact(
        _operand(call, 0), _operand(call, 1), _extent_option(call, "capacity")
    )
    return values, count, valid


def _runs_rule(typing: KernelTyping) -> TypeExpr:
    """The runs of equal labels along the last axis, at a static capacity.

    Parameters
    ----------
    typing : KernelTyping
        The call.

    Returns
    -------
    TypeExpr
        ``{count, lengths, starts, valid, values}`` over the labels' leading
        axes and ``Fin capacity``.

    Raises
    ------
    KernelTypeError
        If the labels are not a tensor of Int, Real, or Bool.
    """
    element, axes = split_tensor("runs", "labels", typing.operands[0], rank=1)
    _elements("runs", "labels", element, frozenset({INT, REAL, BOOL}))
    capacity = _extent(typing, "capacity")
    slots = (*axes[:-1], capacity)
    return record(
        count=tensor(INT, axes[:-1]),
        lengths=tensor(INT, slots),
        starts=tensor(INT, slots),
        valid=tensor(BOOL, slots),
        values=tensor(element, slots),
    )


def _runs(call: KernelCall) -> KernelOutput:
    """Run ``runs``.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    KernelOutput
        The starts, lengths, values, count, and validity.
    """
    return K.runs(_operand(call, 0), _extent_option(call, "capacity"))


# ---------------------------------------------------------------------------
# The catalogue
# ---------------------------------------------------------------------------


def _segment_kernel(operator: str, identity: str) -> TensorKernelSpec:
    """Declare one segment reduction.

    Parameters
    ----------
    operator : str
        The combination.
    identity : str
        The value of an empty segment, in words.

    Returns
    -------
    TensorKernelSpec
        The declaration.
    """
    return TensorKernelSpec(
        name=f"segment_{operator}",
        family=_FAMILY,
        summary=(
            f"the {operator} of the entries of one axis sharing a segment id, "
            f"{identity} for an empty segment"
        ),
        operands=(OperandSpec(name="values"), OperandSpec(name="ids")),
        options=(_AXIS, OptionSpec(name="count", kind="index")),
        rule=_segment_rule(operator),
        implementation=_segment_implementation(operator),
        canonical=_canonical_axis(f"segment_{operator}"),
        gradient=(
            ""
            if operator == "sum"
            else "the gradient is shared equally among members equal to the result"
        ),
    )


KERNELS: tuple[TensorKernelSpec, ...] = (
    *_REDUCTION_KERNELS,
    *_SCAN_KERNELS,
    TensorKernelSpec(
        name="glu",
        spellings=_SPELLINGS["glu"],
        family=_FAMILY,
        summary=(
            "the gated linear unit along one axis: its first half times the "
            "sigmoid of its second"
        ),
        operands=(OperandSpec(name="x"),),
        options=(_AXIS,),
        rule=_glu_rule,
        implementation=_glu,
        canonical=_canonical_axis("glu"),
    ),
    TensorKernelSpec(
        name="pairwise_slope_medians",
        family=_FAMILY,
        summary="the median slope from each point to points with distinct source coordinates",
        operands=(OperandSpec(name="x"), OperandSpec(name="y")),
        rule=_slope_medians_rule,
        implementation=_slope_medians,
        exact=True,
        gradient="nonunique at coincident source coordinates or ties at selected ranks",
        example=KernelExample(
            operands=(torch.tensor([0.0, 1.0, 2.0]), torch.tensor([1.0, 3.0, 7.0])),
        ),
    ),
    TensorKernelSpec(
        name="quantile",
        family=_FAMILY,
        summary="quantiles along one axis by linear interpolation of order statistics",
        operands=(OperandSpec(name="x"), OperandSpec(name="q")),
        options=(_AXIS,),
        rule=_quantile_rule,
        implementation=_quantile,
        canonical=_canonical_axis("quantile"),
    ),
    TensorKernelSpec(
        name="topk",
        family=_FAMILY,
        summary="the k largest or smallest entries along one axis, in order, stably",
        operands=(OperandSpec(name="x"),),
        options=(
            _AXIS,
            OptionSpec(name="k", kind="index"),
            OptionSpec(name="largest", kind="bool", default=True),
        ),
        rule=_topk_rule,
        implementation=_topk,
        outputs=("values", "indices"),
        positions=_positions_along("topk", "indices"),
        exact=True,
        canonical=_canonical_axis("topk"),
        gradient="the gradient passes to the kept entries",
        example=KernelExample(
            operands=(torch.linspace(-0.9, 0.9, 6, dtype=torch.float64).reshape(2, 3),),
            options=(("k", 2),),
        ),
    ),
    TensorKernelSpec(
        name="gather",
        spellings=_SPELLINGS["gather"],
        family=_FAMILY,
        summary="entries of x along one axis at integer positions",
        operands=(OperandSpec(name="x"), OperandSpec(name="index")),
        options=(_AXIS,),
        rule=_gather_rule,
        implementation=_gather,
        canonical=_canonical_axis("gather"),
    ),
    TensorKernelSpec(
        name="scatter_add",
        spellings=_SPELLINGS["scatter_add"],
        family=_FAMILY,
        summary="target with values added along one axis at integer positions",
        operands=(
            OperandSpec(name="target"),
            OperandSpec(name="index"),
            OperandSpec(name="values"),
        ),
        options=(_AXIS,),
        rule=_scatter_rule,
        implementation=_scatter,
        canonical=_canonical_axis("scatter_add"),
    ),
    _segment_kernel("sum", "zero"),
    _segment_kernel("max", "the least value of the element type"),
    _segment_kernel("min", "the greatest value of the element type"),
    TensorKernelSpec(
        name="window",
        family=_FAMILY,
        summary="windows of a static length along one axis at run-time starts",
        operands=(OperandSpec(name="x"), OperandSpec(name="start")),
        options=(_AXIS, OptionSpec(name="length", kind="index")),
        rule=_window_rule,
        implementation=_window,
        canonical=_canonical_axis("slice"),
        surface=False,
    ),
    TensorKernelSpec(
        name="concat_axis",
        family=_FAMILY,
        summary="tensors joined along one axis",
        operands=tuple(
            OperandSpec(name=f"part{index}", optional=index >= 2)
            for index in range(_PARTS)
        ),
        options=(_AXIS,),
        rule=_concat_rule,
        implementation=_concat,
        canonical=_canonical_axis("concat"),
        surface=False,
        exact=True,
    ),
    TensorKernelSpec(
        name="interpolate",
        family=_FAMILY,
        summary="a grid read at real coordinates by multilinear or nearest interpolation",
        operands=(OperandSpec(name="grid"), OperandSpec(name="coords")),
        options=(
            OptionSpec(
                name="order",
                kind="str",
                choices=("linear", "nearest"),
                default="linear",
            ),
            OptionSpec(name="padding", kind="str", choices=("border", "zeros")),
        ),
        rule=_interpolate_rule,
        implementation=_interpolate,
        gradient=(
            "linear: piecewise linear in the coordinates, one-sided at grid points; "
            "nearest: no gradient in the coordinates"
        ),
    ),
    TensorKernelSpec(
        name="compact",
        family=_FAMILY,
        summary="the entries a mask keeps, in order, at a static capacity",
        operands=(OperandSpec(name="mask"), OperandSpec(name="values")),
        options=(OptionSpec(name="capacity", kind="index"),),
        rule=_compact_rule,
        implementation=_compact,
        outputs=("values", "count", "valid"),
    ),
    TensorKernelSpec(
        name="runs",
        family=_FAMILY,
        summary="the runs of equal labels along the last axis, at a static capacity",
        operands=(OperandSpec(name="labels"),),
        options=(OptionSpec(name="capacity", kind="index"),),
        rule=_runs_rule,
        implementation=_runs,
        outputs=("starts", "lengths", "values", "count", "valid"),
        example=KernelExample(
            operands=(torch.tensor([0, 0, 1, 1, 1, 2]),),
            options=(("capacity", 6),),
        ),
    ),
)
"""The axis catalogue."""


__all__ = [
    "AXIS_FORMS",
    "axis_kernel_name",
]
