"""Spectral analysis and linear filtering as tensor kernels.

Every kernel here is one function of [`quivers.core.signal`][quivers.core.signal]:
the discrete Fourier transforms and their frequency grids, the analytic
signal, convolution and correlation, rational-transfer-function filtering
(causal and zero phase, as one polynomial pair or as second-order
sections), polyphase rational resampling, and the classical data tapers.

A kernel that acts along an axis names it by the ``axis`` option, counted
from the outermost axis (``0``) or, when negative, from the innermost
(``-1``, the default); the canonical options store it counted from the
innermost axis, so leading axes a runtime adds never shift it. Operands
are ``Real`` or ``Complex`` tensors; a result is ``Complex`` when a
transform makes it so or an operand is. A result axis whose length a
kernel changes is stated from literal extents (``full`` convolution of
``T`` and ``K`` samples has ``T + K - 1``), and a call whose result length
depends on an abstract extent is refused by the rule.

An argument outside a kernel's domain at run time (a zero leading
denominator coefficient, a padding longer than the signal) aborts with a
[`KernelAbort`][quivers.qiec.tensor_kernels.KernelAbort] whose code is
``signal:<kernel>``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import cast

import torch

from quivers.core import signal as S
from quivers.qiec.kinds import NAT
from quivers.qiec.tensor_kernels import (
    KernelAbort,
    KernelCall,
    KernelExample,
    KernelNative,
    KernelOutput,
    KernelSpelling,
    KernelTypeError,
    KernelTyping,
    OperandSpec,
    OptionSpec,
    TensorKernelSpec,
    split_tensor,
    tensor,
)
from quivers.qiec.terms import KernelOptionValue
from quivers.qiec.types import (
    BOOL,
    COMPLEX,
    INT,
    REAL,
    AxisExtent,
    IndexLiteral,
    IndexTerm,
    TypeExpr,
    render_static,
)
from quivers.qiec.phrases import mention_static, phrase

_FAMILY = "spectral"

_NUMBERS: frozenset[TypeExpr] = frozenset({REAL, COMPLEX})
"""The element types a spectral kernel admits."""

type _Rule = Callable[[KernelTyping], TypeExpr]
type _Implementation = Callable[[KernelCall], KernelOutput]


# ---------------------------------------------------------------------------
# Rule helpers
# ---------------------------------------------------------------------------


def _number(
    kernel: str, operand: str, element: TypeExpr, *, real: bool = False
) -> TypeExpr:
    """Require an element type to be ``Real`` or, unless ``real``, ``Complex``.

    Parameters
    ----------
    kernel, operand : str
        For the diagnostic.
    element : TypeExpr
        The element type.
    real : bool
        Whether only ``Real`` is admitted.

    Returns
    -------
    TypeExpr
        The element type.

    Raises
    ------
    KernelTypeError
        If the element is not admitted.
    """
    admitted = frozenset({REAL}) if real else _NUMBERS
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


def _promoted(*elements: TypeExpr) -> TypeExpr:
    """``Complex`` when any element is, otherwise ``Real``.

    Parameters
    ----------
    *elements : TypeExpr
        Admitted element types.

    Returns
    -------
    TypeExpr
        Their promotion.
    """
    return COMPLEX if COMPLEX in elements else REAL


def _position(kernel: str, axis: KernelOptionValue, rank: int) -> int:
    """The outermost-first position an ``axis`` option names.

    Parameters
    ----------
    kernel : str
        For the diagnostic.
    axis : KernelOptionValue
        The option.
    rank : int
        The operand's rank.

    Returns
    -------
    int
        The position in ``range(rank)``.

    Raises
    ------
    KernelTypeError
        If the operand has no such axis.
    """
    if not isinstance(axis, int) or isinstance(axis, bool) or not -rank <= axis < rank:
        raise KernelTypeError(
            f"kernel:{kernel}:axis",
            f"{kernel} acts along axis {axis!r}, which a tensor of {rank} axes "
            "does not have",
        )
    return axis % rank


def _extent(axis: IndexTerm) -> int | None:
    """The length of an axis when it is a literal or a named finite extent.

    Parameters
    ----------
    axis : IndexTerm
        The axis.

    Returns
    -------
    int | None
        Its length, or ``None`` for an abstract extent.
    """
    if isinstance(axis, IndexLiteral | AxisExtent) and isinstance(axis.value, int):
        return axis.value
    return None


def _length_axis(original: IndexTerm, length: int) -> IndexTerm:
    """The axis of a result of a given length along an operand's axis.

    Parameters
    ----------
    original : IndexTerm
        The operand's axis.
    length : int
        The result's length.

    Returns
    -------
    IndexTerm
        The operand's axis itself when the length is unchanged, otherwise
        a positional extent of the length.
    """
    if _extent(original) == length:
        return original
    return IndexLiteral(value=length, sort=NAT)


def _known(kernel: str, axis: IndexTerm, purpose: str) -> int:
    """Require an axis length known statically.

    Parameters
    ----------
    kernel : str
        For the diagnostic.
    axis : IndexTerm
        The axis.
    purpose : str
        What the length determines, for the diagnostic.

    Returns
    -------
    int
        The length.

    Raises
    ------
    KernelTypeError
        If the axis is an abstract extent.
    """
    extent = _extent(axis)
    if extent is None:
        raise KernelTypeError(
            f"kernel:{kernel}:extent",
            phrase(
                f"{kernel} needs the length of the axis ",
                mention_static(axis),
                f" to state {purpose}, and it is not known statically",
            ),
        )
    return extent


def _positive(
    kernel: str, name: str, value: KernelOptionValue, *, zero: bool = False
) -> int:
    """Require an integer option to be positive (or zero when admitted).

    Parameters
    ----------
    kernel, name : str
        For the diagnostic.
    value : KernelOptionValue
        The option.
    zero : bool
        Whether zero is admitted.

    Returns
    -------
    int
        The value.

    Raises
    ------
    KernelTypeError
        If it is not such an integer.
    """
    least = 0 if zero else 1
    if not isinstance(value, int) or isinstance(value, bool) or value < least:
        raise KernelTypeError(
            f"kernel:{kernel}:{name}",
            f"{kernel} takes {name} an integer of at least {least}, not {value!r}",
        )
    return value


def _replaced(
    axes: tuple[IndexTerm, ...], position: int, axis: IndexTerm
) -> tuple[IndexTerm, ...]:
    """The axes with one replaced.

    Parameters
    ----------
    axes : tuple[IndexTerm, ...]
        The axes.
    position : int
        Which.
    axis : IndexTerm
        The replacement.

    Returns
    -------
    tuple[IndexTerm, ...]
        The new axes.
    """
    return (*axes[:position], axis, *axes[position + 1 :])


def _signal(
    kernel: str, typing: KernelTyping, index: int, *, real: bool = False
) -> tuple[TypeExpr, tuple[IndexTerm, ...], int]:
    """An operand acted on along ``axis``: element, axes, position.

    Parameters
    ----------
    kernel : str
        The kernel.
    typing : KernelTyping
        The call.
    index : int
        The operand's position.
    real : bool
        Whether only ``Real`` entries are admitted.

    Returns
    -------
    tuple[TypeExpr, tuple[IndexTerm, ...], int]
        The element, the axes and the axis position.

    Raises
    ------
    KernelTypeError
        If the operand is not such a tensor or has no such axis.
    """
    element, axes = split_tensor(kernel, "the signal", typing.operands[index], rank=1)
    _number(kernel, "the signal", element, real=real)
    return element, axes, _position(kernel, typing.options["axis"], len(axes))


def _aligned(
    kernel: str,
    operand: str,
    type_: TypeExpr | None,
    axes: tuple[IndexTerm, ...],
    position: int,
) -> tuple[TypeExpr, IndexTerm]:
    """An operand aligned with a signal: a vector, or of the signal's rank.

    A non-vector operand has its own length at the signal's axis and, at
    every other axis, the signal's axis or a single entry broadcast over it.

    Parameters
    ----------
    kernel, operand : str
        For the diagnostic.
    type_ : TypeExpr | None
        The operand's type.
    axes : tuple[IndexTerm, ...]
        The signal's axes.
    position : int
        The signal's axis.

    Returns
    -------
    tuple[TypeExpr, IndexTerm]
        The element and the operand's axis along the signal's axis.

    Raises
    ------
    KernelTypeError
        If the operand does not align.
    """
    element, own = split_tensor(kernel, operand, type_, rank=1)
    _number(kernel, operand, element)
    if len(own) == 1:
        return element, own[0]
    if len(own) != len(axes):
        raise KernelTypeError(
            f"kernel:{kernel}:rank",
            f"{kernel} takes {operand} as a vector or with the signal's "
            f"{len(axes)} axes, not {len(own)}",
        )
    for index, (mine, theirs) in enumerate(zip(own, axes, strict=True)):
        if index != position and mine != theirs and _extent(mine) != 1:
            raise KernelTypeError(
                f"kernel:{kernel}:axis",
                phrase(
                    f"{kernel} takes {operand} with axis {index} the signal's ",
                    mention_static(theirs),
                    " or a single entry, not ",
                    mention_static(mine),
                ),
            )
    return element, own[position]


def _canonical(
    index: int, kernel: str
) -> Callable[[KernelTyping], Mapping[str, KernelOptionValue]]:
    """Canonical options: ``axis`` counted from the innermost axis, and a
    transform length of zero replaced by the axis's known extent.

    Parameters
    ----------
    index : int
        The position of the operand the axis belongs to.
    kernel : str
        For the diagnostic.

    Returns
    -------
    Callable[[KernelTyping], Mapping[str, KernelOptionValue]]
        The rewrite.
    """

    def canonical(typing: KernelTyping) -> Mapping[str, KernelOptionValue]:
        """Canonicalize the transform axis and an implicit length.

        Parameters
        ----------
        typing : KernelTyping
            The signal axes and the transform’s axis and length options.

        Returns
        -------
        Mapping[str, KernelOptionValue]
            The resolved options with a negative axis and a known implicit length when available.
        """
        _, axes = split_tensor(kernel, "the signal", typing.operands[index], rank=1)
        position = _position(kernel, typing.options["axis"], len(axes))
        options = {**typing.options, "axis": position - len(axes)}
        known = _extent(axes[position])
        if options.get("n") == 0 and known is not None:
            # A length of zero keeps the axis's own; a known extent says
            # so in one spelling every host's transform reads.
            options["n"] = known
        return options

    return canonical


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------


def _transform_rule(kernel: str) -> _Rule:
    """The rule of ``dft`` and ``idft``: Complex, length ``n`` or kept.

    Parameters
    ----------
    kernel : str
        The kernel.

    Returns
    -------
    _Rule
        The rule.
    """

    def rule(typing: KernelTyping) -> TypeExpr:
        """Type a complex Fourier transform along one axis.

        Parameters
        ----------
        typing : KernelTyping
            The signal axes and the optional transform length.

        Returns
        -------
        TypeExpr
            Complex coefficients with the requested length on the transformed axis.
        """
        _, axes, position = _signal(kernel, typing, 0)
        n = _positive(kernel, "n", typing.options["n"], zero=True)
        axis = axes[position] if n == 0 else _length_axis(axes[position], n)
        return tensor(COMPLEX, _replaced(axes, position, axis))

    return rule


def _rdft_rule(typing: KernelTyping) -> TypeExpr:
    """``rdft``: Real samples to ``n // 2 + 1`` Complex coefficients.

    Parameters
    ----------
    typing : KernelTyping
        The call.

    Returns
    -------
    TypeExpr
        The result type.
    """
    _, axes, position = _signal("rdft", typing, 0, real=True)
    n = _positive("rdft", "n", typing.options["n"], zero=True)
    length = n or _known("rdft", axes[position], "the number of coefficients")
    axis = IndexLiteral(value=length // 2 + 1, sort=NAT)
    return tensor(COMPLEX, _replaced(axes, position, axis))


def _irdft_rule(typing: KernelTyping) -> TypeExpr:
    """``irdft``: ``n // 2 + 1`` coefficients to ``n`` Real samples.

    Parameters
    ----------
    typing : KernelTyping
        The call.

    Returns
    -------
    TypeExpr
        The result type.

    Raises
    ------
    KernelTypeError
        If the coefficient axis has a known length other than ``n // 2 + 1``.
    """
    _, axes, position = _signal("irdft", typing, 0)
    n = _positive("irdft", "n", typing.options["n"])
    known = _extent(axes[position])
    if known is not None and known != n // 2 + 1:
        raise KernelTypeError(
            "kernel:irdft:extent",
            f"irdft of {n} samples takes {n // 2 + 1} coefficients, not {known}",
        )
    return tensor(REAL, _replaced(axes, position, IndexLiteral(value=n, sort=NAT)))


def _frequencies_rule(kernel: str, half: bool) -> _Rule:
    """The rule of ``dft_frequencies`` and ``rdft_frequencies``.

    Parameters
    ----------
    kernel : str
        The kernel.
    half : bool
        Whether the grid is the nonnegative half.

    Returns
    -------
    _Rule
        The rule.
    """

    def rule(typing: KernelTyping) -> TypeExpr:
        """Type a Fourier frequency grid.

        Parameters
        ----------
        typing : KernelTyping
            The transform length and sample spacing options.

        Returns
        -------
        TypeExpr
            The real frequency vector, with only nonnegative-frequency bins for a half grid.

        Raises
        ------
        KernelTypeError
            If the length is not an index or the spacing is not positive.
        """
        length = typing.options["n"]
        if not isinstance(length, IndexTerm.__value__):
            raise KernelTypeError(f"kernel:{kernel}:n", f"{kernel} takes n an index")
        spacing = typing.options["spacing"]
        if (
            not isinstance(spacing, int | float)
            or isinstance(spacing, bool)
            or spacing <= 0
        ):
            raise KernelTypeError(
                f"kernel:{kernel}:spacing",
                f"{kernel} takes a positive sample spacing, not {spacing!r}",
            )
        axis = cast("IndexTerm", length)
        if half:
            axis = IndexLiteral(
                value=_known(kernel, axis, "the number of frequencies") // 2 + 1,
                sort=NAT,
            )
        return tensor(REAL, (axis,))

    return rule


def _analytic_rule(typing: KernelTyping) -> TypeExpr:
    """``analytic``: Real samples to the Complex analytic signal.

    Parameters
    ----------
    typing : KernelTyping
        The call.

    Returns
    -------
    TypeExpr
        The result type.
    """
    _, axes, position = _signal("analytic", typing, 0, real=True)
    n = _positive("analytic", "n", typing.options["n"], zero=True)
    axis = axes[position] if n == 0 else _length_axis(axes[position], n)
    return tensor(COMPLEX, _replaced(axes, position, axis))


def _convolution_rule(kernel: str) -> _Rule:
    """The rule of ``convolve`` and ``correlate``.

    Parameters
    ----------
    kernel : str
        The kernel.

    Returns
    -------
    _Rule
        The rule.
    """

    def rule(typing: KernelTyping) -> TypeExpr:
        """Type a convolution on a selected signal axis.

        Parameters
        ----------
        typing : KernelTyping
            The signal and convolution kernel types, output mode and axis.

        Returns
        -------
        TypeExpr
            The promoted element type with that axis sized by the convolution mode.
        """
        element, axes, position = _signal(kernel, typing, 0)
        other, width = _aligned(
            kernel, "the kernel", typing.operands[1], axes, position
        )
        mode = typing.options["mode"]
        if mode == "same":
            axis = axes[position]
        else:
            length = _known(kernel, axes[position], f"a {mode} result")
            taps = _known(kernel, width, f"a {mode} result")
            total = length + taps - 1 if mode == "full" else abs(length - taps) + 1
            axis = _length_axis(axes[position], total)
        return tensor(_promoted(element, other), _replaced(axes, position, axis))

    return rule


def _coefficients(
    kernel: str,
    typing: KernelTyping,
    axes: tuple[IndexTerm, ...],
    position: int,
    count: int,
) -> list[TypeExpr]:
    """Check the leading coefficient operands of a filter kernel.

    Parameters
    ----------
    kernel : str
        The kernel.
    typing : KernelTyping
        The call.
    axes : tuple[IndexTerm, ...]
        The signal's axes.
    position : int
        The signal's axis.
    count : int
        How many leading operands are coefficients.

    Returns
    -------
    list[TypeExpr]
        Their element types.
    """
    names = ("the numerator", "the denominator")
    return [
        _aligned(kernel, names[index], typing.operands[index], axes, position)[0]
        for index in range(count)
    ]


def _segmented_fir_rule(typing: KernelTyping) -> TypeExpr:
    """Require a shared real tap vector and Boolean starts on the time axis.

    Parameters
    ----------
    typing : KernelTyping
        The signal, coefficient, reset and optional active count types.

    Returns
    -------
    TypeExpr
        The signal's real tensor type.

    Raises
    ------
    KernelTypeError
        If the tap, start or active count type does not fit the filter.
    """
    name = "segmented_fir"
    _, axes, position = _signal(name, typing, 0, real=True)
    taps, tap_axes = split_tensor(name, "taps", typing.operands[1])
    _number(name, "taps", taps, real=True)
    if len(tap_axes) != 1:
        raise KernelTypeError("signal:segmented_fir:taps", "the taps must be a vector")
    starts, start_axes = split_tensor(name, "starts", typing.operands[2])
    if starts != BOOL or start_axes != (axes[position],):
        raise KernelTypeError(
            "signal:segmented_fir:starts", "the starts must be Boolean on the time axis"
        )
    if typing.operands[3] not in (None, INT):
        raise KernelTypeError(
            "signal:segmented_fir:count", "the count must be an Int scalar"
        )
    return tensor(REAL, axes)


def _lfilter_rule(typing: KernelTyping) -> TypeExpr:
    """``lfilter(b, a, x, zi)``: the signal's shape.

    Parameters
    ----------
    typing : KernelTyping
        The call.

    Returns
    -------
    TypeExpr
        The result type.
    """
    element, axes, position = _signal("lfilter", typing, 2)
    elements = _coefficients("lfilter", typing, axes, position, 2)
    if typing.operands[3] is not None:
        elements.append(
            _aligned(
                "lfilter", "the initial state", typing.operands[3], axes, position
            )[0]
        )
    return tensor(_promoted(element, *elements), axes)


def _filtfilt_rule(typing: KernelTyping) -> TypeExpr:
    """``filtfilt(b, a, x)``: the signal's shape.

    Parameters
    ----------
    typing : KernelTyping
        The call.

    Returns
    -------
    TypeExpr
        The result type.
    """
    element, axes, position = _signal("filtfilt", typing, 2)
    elements = _coefficients("filtfilt", typing, axes, position, 2)
    _padlen("filtfilt", typing)
    return tensor(_promoted(element, *elements), axes)


def _padlen(kernel: str, typing: KernelTyping) -> None:
    """Require ``padlen`` to be ``-1`` (the default rule) or nonnegative.

    Parameters
    ----------
    kernel : str
        The kernel.
    typing : KernelTyping
        The call.

    Raises
    ------
    KernelTypeError
        If it is neither.
    """
    padlen = typing.options["padlen"]
    if not isinstance(padlen, int) or isinstance(padlen, bool) or padlen < -1:
        raise KernelTypeError(
            f"kernel:{kernel}:padlen",
            f"{kernel} takes padlen a nonnegative integer, or -1 for the "
            f"default, not {padlen!r}",
        )


def _lfilter_zi_rule(typing: KernelTyping) -> TypeExpr:
    """``lfilter_zi(b, a)``: ``max(len(a), len(b)) - 1`` states.

    Parameters
    ----------
    typing : KernelTyping
        The call.

    Returns
    -------
    TypeExpr
        The result type.

    Raises
    ------
    KernelTypeError
        If either filter coefficient operand has more than one axis.
    """
    lengths: list[int] = []
    elements: list[TypeExpr] = []
    for index, name in enumerate(("the numerator", "the denominator")):
        element, axes = split_tensor("lfilter_zi", name, typing.operands[index], rank=1)
        if len(axes) != 1:
            raise KernelTypeError(
                "kernel:lfilter_zi:rank", f"lfilter_zi takes {name} as a vector"
            )
        elements.append(_number("lfilter_zi", name, element))
        lengths.append(_known("lfilter_zi", axes[0], "the number of states"))
    states = IndexLiteral(value=max(lengths) - 1, sort=NAT)
    return tensor(_promoted(*elements), (states,))


def _sections(kernel: str, type_: TypeExpr | None) -> TypeExpr:
    """Require second-order sections, a matrix of six columns.

    Parameters
    ----------
    kernel : str
        The kernel.
    type_ : TypeExpr | None
        The operand's type.

    Returns
    -------
    TypeExpr
        Its element type.

    Raises
    ------
    KernelTypeError
        If it is not such a matrix.
    """
    element, axes = split_tensor(kernel, "the sections", type_, rank=2)
    if len(axes) != 2 or _extent(axes[1]) != 6:
        raise KernelTypeError(
            f"kernel:{kernel}:sections",
            f"{kernel} takes the sections as a matrix of six columns "
            "[b0, b1, b2, a0, a1, a2]",
        )
    return _number(kernel, "the sections", element)


def _sosfilt_rule(kernel: str) -> _Rule:
    """The rule of ``sosfilt`` and ``sosfiltfilt``: the signal's shape.

    Parameters
    ----------
    kernel : str
        The kernel.

    Returns
    -------
    _Rule
        The rule.
    """

    def rule(typing: KernelTyping) -> TypeExpr:
        """Type filtering through second-order sections.

        Parameters
        ----------
        typing : KernelTyping
            The section coefficients, input signal and padding option.

        Returns
        -------
        TypeExpr
            The signal shape with the element type promoted against the coefficients.
        """
        element, axes, _ = _signal(kernel, typing, 1)
        sections = _sections(kernel, typing.operands[0])
        if "padlen" in typing.options:
            _padlen(kernel, typing)
        return tensor(_promoted(element, sections), axes)

    return rule


def _resample_rule(typing: KernelTyping) -> TypeExpr:
    """``resample_poly``: ``ceil(T up / down)`` samples.

    Parameters
    ----------
    typing : KernelTyping
        The call.

    Returns
    -------
    TypeExpr
        The result type.

    Raises
    ------
    KernelTypeError
        If the filter taps do not form one vector.
    """
    element, axes, position = _signal("resample_poly", typing, 0)
    taps, own = split_tensor("resample_poly", "the taps", typing.operands[1], rank=1)
    if len(own) != 1:
        raise KernelTypeError(
            "kernel:resample_poly:rank", "resample_poly takes the taps as a vector"
        )
    _number("resample_poly", "the taps", taps)
    up = _positive("resample_poly", "up", typing.options["up"])
    down = _positive("resample_poly", "down", typing.options["down"])
    length = _known("resample_poly", axes[position], "the resampled length")
    axis = _length_axis(axes[position], S.resample_length(length, up, down))
    return tensor(_promoted(element, taps), _replaced(axes, position, axis))


def _taper_axis(kernel: str, typing: KernelTyping) -> IndexTerm:
    """The ``length`` option of a taper as its axis.

    Parameters
    ----------
    kernel : str
        The kernel.
    typing : KernelTyping
        The call.

    Returns
    -------
    IndexTerm
        The axis.

    Raises
    ------
    KernelTypeError
        If the length is a literal below one.
    """
    length = cast("IndexTerm", typing.options["length"])
    known = _extent(length)
    if known is not None and known < 1:
        raise KernelTypeError(
            f"kernel:{kernel}:length", f"{kernel} takes a positive length, not {known}"
        )
    return length


def _taper_rule(typing: KernelTyping) -> TypeExpr:
    """``taper`` and ``kaiser_taper``: ``Real[length]``.

    Parameters
    ----------
    typing : KernelTyping
        The call.

    Returns
    -------
    TypeExpr
        The result type.
    """
    return tensor(REAL, (_taper_axis("taper", typing),))


def _dpss_rule(typing: KernelTyping) -> TypeExpr:
    """``dpss``: ``Real[count, length]``.

    Parameters
    ----------
    typing : KernelTyping
        The call.

    Returns
    -------
    TypeExpr
        The result type.
    """
    count = cast("IndexTerm", typing.options["count"])
    return tensor(REAL, (count, _taper_axis("dpss", typing)))


# ---------------------------------------------------------------------------
# Implementations
# ---------------------------------------------------------------------------


def _operand(call: KernelCall, index: int) -> torch.Tensor:
    """A given operand.

    Parameters
    ----------
    call : KernelCall
        The call.
    index : int
        Its position.

    Returns
    -------
    torch.Tensor
        The operand.

    Raises
    ------
    KernelAbort
        If it was omitted, which the rule has already refused.
    """
    operand = call.operands[index]
    if operand is None:
        raise KernelAbort("signal:operand", f"operand {index} was not given")
    return operand


def _guarded(
    name: str, function: Callable[[KernelCall], torch.Tensor]
) -> _Implementation:
    """An implementation whose domain refusals abort with a stable code.

    Parameters
    ----------
    name : str
        The kernel.
    function : Callable[[KernelCall], torch.Tensor]
        The implementation.

    Returns
    -------
    _Implementation
        The guarded implementation.
    """

    def run(call: KernelCall) -> KernelOutput:
        """Run the signal kernel within the QIEC error interface.

        Parameters
        ----------
        call : KernelCall
            The kernel’s operands and validated options.

        Returns
        -------
        KernelOutput
            The value produced by the signal implementation.

        Raises
        ------
        KernelAbort
            If the signal implementation refuses the input.
        """
        try:
            return function(call)
        except S.SignalError as error:
            raise KernelAbort(f"signal:{name}", f"{name}: {error}") from error

    run.__name__ = name
    return run


def _int(call: KernelCall, name: str) -> int:
    """An integer option.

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
    """
    return int(call.options[name])


def _norm(call: KernelCall) -> S.Norm:
    """The ``norm`` option.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    S.Norm
        Its value.
    """
    return cast("S.Norm", call.options["norm"])


def _padtype(call: KernelCall) -> S.PadType:
    """The ``padtype`` option.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    S.PadType
        Its value.
    """
    return cast("S.PadType", call.options["padtype"])


def _padlen_value(call: KernelCall) -> int | None:
    """The ``padlen`` option, ``None`` for SciPy's default.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    int | None
        The padding.
    """
    padlen = _int(call, "padlen")
    return None if padlen < 0 else padlen


def _length(call: KernelCall) -> int | None:
    """The ``n`` option, ``None`` for the axis's own length.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    int | None
        The transform length.
    """
    return _int(call, "n") or None


def _dft(call: KernelCall) -> torch.Tensor:
    """Apply `quivers.core.signal` for the ``dft`` kernel.

    Parameters
    ----------
    call : KernelCall
        The operands and host options.

    Returns
    -------
    torch.Tensor
        The result.
    """
    return S.dft(_operand(call, 0), _int(call, "axis"), _length(call), _norm(call))


def _idft(call: KernelCall) -> torch.Tensor:
    """Apply `quivers.core.signal` for the ``idft`` kernel.

    Parameters
    ----------
    call : KernelCall
        The operands and host options.

    Returns
    -------
    torch.Tensor
        The result.
    """
    return S.idft(_operand(call, 0), _int(call, "axis"), _length(call), _norm(call))


def _rdft(call: KernelCall) -> torch.Tensor:
    """Apply `quivers.core.signal` for the ``rdft`` kernel.

    Parameters
    ----------
    call : KernelCall
        The operands and host options.

    Returns
    -------
    torch.Tensor
        The result.
    """
    return S.rdft(_operand(call, 0), _int(call, "axis"), _length(call), _norm(call))


def _irdft(call: KernelCall) -> torch.Tensor:
    """Apply `quivers.core.signal` for the ``irdft`` kernel.

    Parameters
    ----------
    call : KernelCall
        The operands and host options.

    Returns
    -------
    torch.Tensor
        The result.
    """
    return S.irdft(_operand(call, 0), _int(call, "n"), _int(call, "axis"), _norm(call))


def _dft_frequencies(call: KernelCall) -> torch.Tensor:
    """Apply `quivers.core.signal` for the ``dft_frequencies`` kernel.

    Parameters
    ----------
    call : KernelCall
        The operands and host options.

    Returns
    -------
    torch.Tensor
        The result.
    """
    return S.dft_frequencies(
        _int(call, "n"), float(call.options["spacing"]), dtype=torch.float64
    )


def _rdft_frequencies(call: KernelCall) -> torch.Tensor:
    """Apply `quivers.core.signal` for the ``rdft_frequencies`` kernel.

    Parameters
    ----------
    call : KernelCall
        The operands and host options.

    Returns
    -------
    torch.Tensor
        The result.
    """
    return S.rdft_frequencies(
        _int(call, "n"), float(call.options["spacing"]), dtype=torch.float64
    )


def _analytic(call: KernelCall) -> torch.Tensor:
    """Apply `quivers.core.signal` for the ``analytic`` kernel.

    Parameters
    ----------
    call : KernelCall
        The operands and host options.

    Returns
    -------
    torch.Tensor
        The result.
    """
    return S.analytic(_operand(call, 0), _int(call, "axis"), _length(call))


def _convolve(call: KernelCall) -> torch.Tensor:
    """Apply `quivers.core.signal` for the ``convolve`` kernel.

    Parameters
    ----------
    call : KernelCall
        The operands and host options.

    Returns
    -------
    torch.Tensor
        The result.
    """
    return S.convolve(
        _operand(call, 0),
        _operand(call, 1),
        _int(call, "axis"),
        cast("S.ConvolutionMode", call.options["mode"]),
        cast("S.ConvolutionMethod", call.options["method"]),
    )


def _correlate(call: KernelCall) -> torch.Tensor:
    """Apply `quivers.core.signal` for the ``correlate`` kernel.

    Parameters
    ----------
    call : KernelCall
        The operands and host options.

    Returns
    -------
    torch.Tensor
        The result.
    """
    return S.correlate(
        _operand(call, 0),
        _operand(call, 1),
        _int(call, "axis"),
        cast("S.ConvolutionMode", call.options["mode"]),
        cast("S.ConvolutionMethod", call.options["method"]),
    )


def _segmented_fir(call: KernelCall) -> torch.Tensor:
    """Filter each segment from rest along the checked time axis.

    Parameters
    ----------
    call : KernelCall
        The signal, coefficients, resets and options.

    Returns
    -------
    torch.Tensor
        The filter's output, laid out like the signal.
    """
    return S.segmented_fir(
        _operand(call, 0),
        _operand(call, 1),
        _operand(call, 2),
        cast("torch.Tensor | None", call.operands[3]),
        axis=_int(call, "axis"),
        transpose=bool(call.options["transpose"]),
    )


def _lfilter(call: KernelCall) -> torch.Tensor:
    """Apply `quivers.core.signal` for the ``lfilter`` kernel.

    Parameters
    ----------
    call : KernelCall
        The operands and host options.

    Returns
    -------
    torch.Tensor
        The result.
    """
    return S.lfilter(
        _operand(call, 0),
        _operand(call, 1),
        _operand(call, 2),
        _int(call, "axis"),
        call.operands[3],
    )


def _lfilter_zi(call: KernelCall) -> torch.Tensor:
    """Apply `quivers.core.signal` for the ``lfilter_zi`` kernel.

    Parameters
    ----------
    call : KernelCall
        The operands and host options.

    Returns
    -------
    torch.Tensor
        The result.
    """
    return S.lfilter_zi(_operand(call, 0), _operand(call, 1))


def _filtfilt(call: KernelCall) -> torch.Tensor:
    """Apply `quivers.core.signal` for the ``filtfilt`` kernel.

    Parameters
    ----------
    call : KernelCall
        The operands and host options.

    Returns
    -------
    torch.Tensor
        The result.
    """
    return S.filtfilt(
        _operand(call, 0),
        _operand(call, 1),
        _operand(call, 2),
        _int(call, "axis"),
        _padtype(call),
        _padlen_value(call),
    )


def _sosfilt(call: KernelCall) -> torch.Tensor:
    """Apply `quivers.core.signal` for the ``sosfilt`` kernel.

    Parameters
    ----------
    call : KernelCall
        The operands and host options.

    Returns
    -------
    torch.Tensor
        The result.
    """
    return S.sosfilt(_operand(call, 0), _operand(call, 1), _int(call, "axis"))


def _sosfiltfilt(call: KernelCall) -> torch.Tensor:
    """Apply `quivers.core.signal` for the ``sosfiltfilt`` kernel.

    Parameters
    ----------
    call : KernelCall
        The operands and host options.

    Returns
    -------
    torch.Tensor
        The result.
    """
    return S.sosfiltfilt(
        _operand(call, 0),
        _operand(call, 1),
        _int(call, "axis"),
        _padtype(call),
        _padlen_value(call),
    )


def _resample_poly(call: KernelCall) -> torch.Tensor:
    """Apply `quivers.core.signal` for the ``resample_poly`` kernel.

    Parameters
    ----------
    call : KernelCall
        The operands and host options.

    Returns
    -------
    torch.Tensor
        The result.
    """
    return S.resample_poly(
        _operand(call, 0),
        _int(call, "up"),
        _int(call, "down"),
        _operand(call, 1),
        _int(call, "axis"),
    )


def _taper(call: KernelCall) -> torch.Tensor:
    """Apply `quivers.core.signal` for the ``taper`` kernel.

    Parameters
    ----------
    call : KernelCall
        The operands and host options.

    Returns
    -------
    torch.Tensor
        The result.
    """
    return S.window(
        cast("S.WindowName", call.options["kind"]),
        _int(call, "length"),
        symmetric=bool(call.options["symmetric"]),
        dtype=torch.float64,
    )


def _kaiser_taper(call: KernelCall) -> torch.Tensor:
    """Apply `quivers.core.signal` for the ``kaiser_taper`` kernel.

    Parameters
    ----------
    call : KernelCall
        The operands and host options.

    Returns
    -------
    torch.Tensor
        The result.
    """
    return S.kaiser(
        _int(call, "length"),
        float(call.options["beta"]),
        symmetric=bool(call.options["symmetric"]),
        dtype=torch.float64,
    )


def _dpss(call: KernelCall) -> torch.Tensor:
    """Apply `quivers.core.signal` for the ``dpss`` kernel.

    Parameters
    ----------
    call : KernelCall
        The operands and host options.

    Returns
    -------
    torch.Tensor
        The result.
    """
    return S.dpss(
        _int(call, "length"),
        float(call.options["half_bandwidth"]),
        _int(call, "count"),
        symmetric=bool(call.options["symmetric"]),
        dtype=torch.float64,
    )


# ---------------------------------------------------------------------------
# The catalogue
# ---------------------------------------------------------------------------

_AXIS = OptionSpec(name="axis", kind="int", default=-1)
_N = OptionSpec(name="n", kind="int", default=0)
_NORM = OptionSpec(
    name="norm",
    kind="str",
    choices=("backward", "ortho", "forward"),
    default="backward",
)
_MODE = OptionSpec(
    name="mode", kind="str", choices=("full", "same", "valid"), default="full"
)
_METHOD = OptionSpec(
    name="method", kind="str", choices=("auto", "direct", "fft"), default="auto"
)
_PADTYPE = OptionSpec(
    name="padtype",
    kind="str",
    choices=("odd", "even", "constant", "none"),
    default="odd",
)
_PADLEN = OptionSpec(name="padlen", kind="int", default=-1)
_SYMMETRIC = OptionSpec(name="symmetric", kind="bool", default=True)
_SPACING = OptionSpec(name="spacing", kind="float", default=1.0)
_X = OperandSpec(name="x")


def _transform_spelling(*path: str, axis: str) -> KernelNative:
    """A host's discrete Fourier transform, called with every option.

    Parameters
    ----------
    *path : str
        The function's dotted path.
    axis : str
        The host's keyword for the transformed axis.

    Returns
    -------
    KernelNative
        The spelling: ``n`` (a known length, which the canonical options
        always give), the axis counted from the innermost, and ``norm``,
        whose names the hosts share.
    """
    return KernelNative(
        path=path, keywords=(("n", "n"), ("axis", axis), ("norm", "norm"))
    )


def _frequency_spelling(*path: str) -> KernelNative:
    """A host's sample frequencies of a transform.

    Parameters
    ----------
    *path : str
        The function's dotted path.

    Returns
    -------
    KernelNative
        The spelling, passing the length and the sample spacing.
    """
    return KernelNative(path=path, keywords=(("n", "n"), ("spacing", "d")))


def _julia_helper(
    name: str, positional: tuple[str, ...], ranks: tuple[tuple[int, ...], ...]
) -> dict[str, KernelSpelling]:
    """The Turing and Gen spellings of a kernel as a Julia helper.

    Parameters
    ----------
    name : str
        The kernel, which names the helper ``qvr_<name>`` of
        ``runtime_julia_spectral.jl``; the transforms call FFTW.
    positional : tuple[str, ...]
        The options the helper takes after the operands, a named choice
        as its name.
    ranks : tuple[tuple[int, ...], ...]
        The ranks each operand may have.

    Returns
    -------
    dict[str, KernelSpelling]
        The two spellings.
    """
    spelling = KernelNative(
        path=(f"qvr_{name}",),
        ranks=ranks,
        positional=positional,
    )
    return {"turing": spelling, "gen": spelling}


#: The integer each normalization is passed to Stan's helpers as.
_NORM_CODES = (("backward", 0), ("ortho", 1), ("forward", 2))


def _stan_transform(helper: str) -> KernelNative:
    """A Stan helper over one vector, given its length and normalization.

    Parameters
    ----------
    helper : str
        The helper of ``runtime_stan_functions.stan``, which wraps Stan's
        ``fft`` or ``inv_fft`` of a ``complex_vector``.

    Returns
    -------
    KernelNative
        The spelling: the signal must be a vector, so the axis is its
        only one, and ``n`` and the normalization's code follow it.
    """
    return KernelNative(
        path=(helper,),
        ranks=((1,),),
        positional=("n", "norm"),
        codes=(("norm", _NORM_CODES),),
    )


#: The spectral kernels a target computes exactly with a function of its
#: own: torch's and JAX's ``fft`` modules hold every transform and its
#: frequencies with the kernels' options and batching, Stan's helpers
#: wrap its ``fft`` and ``inv_fft`` of one vector, and the Julia helpers
#: FFTW's ``fft`` and ``bfft`` of one vector. The filters,
#: convolutions, the analytic signal, resampling and the tapers have no
#: batched host function with the same meaning, so every target refuses
#: them, as it refuses every spectral kernel absent here.
_SPELLINGS: dict[str, dict[str, KernelSpelling]] = {
    name: {
        "pyro": _transform_spelling("torch", "fft", host, axis="dim"),
        "numpyro": _transform_spelling("jnp", "fft", host, axis="axis"),
        "stan": _stan_transform(f"qvr_{name}"),
        **_julia_helper(name, ("n", "norm"), ((1,),)),
    }
    for name, host in (
        ("dft", "fft"),
        ("idft", "ifft"),
        ("rdft", "rfft"),
        ("irdft", "irfft"),
    )
} | {
    name: {
        "pyro": _frequency_spelling("torch", "fft", host),
        "numpyro": _frequency_spelling("jnp", "fft", host),
        "stan": KernelNative(path=(f"qvr_{name}",), positional=("n", "spacing")),
        **_julia_helper(name, ("n", "spacing"), ()),
    }
    for name, host in (
        ("dft_frequencies", "fftfreq"),
        ("rdft_frequencies", "rfftfreq"),
    )
}


def _kernel(
    name: str,
    summary: str,
    operands: tuple[OperandSpec, ...],
    options: tuple[OptionSpec, ...],
    rule: _Rule,
    implementation: Callable[[KernelCall], torch.Tensor],
    *,
    signal: int | None = None,
    gradient: str = "",
    example: KernelExample | None = None,
    linear: bool = False,
    exact: bool = False,
) -> TensorKernelSpec:
    """Declare one spectral kernel.

    Parameters
    ----------
    name, summary : str
        The builtin name and its one-sentence result.
    operands : tuple[OperandSpec, ...]
        The operands.
    options : tuple[OptionSpec, ...]
        The options.
    rule : _Rule
        The shape and sort rule.
    implementation : Callable[[KernelCall], torch.Tensor]
        The implementation.
    signal : int | None
        The operand whose ``axis`` the kernel acts along, or ``None``.
    gradient : str
        Where the derivative is undefined.
    example : KernelExample | None
        A call the kernel computes, for a kernel with a required option.
    linear : bool
        Whether the value is a real-linear map of the one operand along
        the axis the kernel acts on.
    exact : bool
        Whether the implementation supports exact rational arithmetic.

    Returns
    -------
    TensorKernelSpec
        The declaration.
    """
    return TensorKernelSpec(
        name=name,
        family=_FAMILY,
        summary=summary,
        operands=operands,
        options=options,
        rule=rule,
        implementation=_guarded(name, implementation),
        gradient=gradient,
        canonical=None if signal is None else _canonical(signal, name),
        spellings=_SPELLINGS.get(name, {}),
        example=example,
        linear=linear,
        exact=exact,
    )


KERNELS: tuple[TensorKernelSpec, ...] = (
    _kernel(
        "dft",
        "the discrete Fourier transform along an axis",
        (_X,),
        (_AXIS, _N, _NORM),
        _transform_rule("dft"),
        _dft,
        signal=0,
        linear=True,
    ),
    _kernel(
        "idft",
        "the inverse discrete Fourier transform along an axis",
        (_X,),
        (_AXIS, _N, _NORM),
        _transform_rule("idft"),
        _idft,
        signal=0,
        linear=True,
    ),
    _kernel(
        "rdft",
        "the nonnegative-frequency DFT coefficients of real samples",
        (_X,),
        (_AXIS, _N, _NORM),
        _rdft_rule,
        _rdft,
        signal=0,
        linear=True,
    ),
    _kernel(
        "irdft",
        "the real samples of a nonnegative-frequency half spectrum",
        (_X,),
        (_AXIS, OptionSpec(name="n", kind="int"), _NORM),
        _irdft_rule,
        _irdft,
        signal=0,
        linear=True,
        gradient="the imaginary parts of the zero and Nyquist coefficients "
        "do not enter the result, so their gradient is zero",
        example=KernelExample(
            operands=(torch.tensor([1.0 + 0.0j, 0.5 - 0.25j, 0.25 + 0.0j]),),
            options=(("n", 4),),
        ),
    ),
    _kernel(
        "dft_frequencies",
        "the frequency of each DFT coefficient, in cycles per unit of spacing",
        (),
        (OptionSpec(name="n", kind="index"), _SPACING),
        _frequencies_rule("dft_frequencies", half=False),
        _dft_frequencies,
    ),
    _kernel(
        "rdft_frequencies",
        "the frequency of each nonnegative-frequency DFT coefficient",
        (),
        (OptionSpec(name="n", kind="index"), _SPACING),
        _frequencies_rule("rdft_frequencies", half=True),
        _rdft_frequencies,
    ),
    _kernel(
        "analytic",
        "the analytic signal, whose real part is the signal and imaginary part "
        "its Hilbert transform",
        (_X,),
        (_AXIS, _N),
        _analytic_rule,
        _analytic,
        signal=0,
        linear=True,
    ),
    _kernel(
        "convolve",
        "the linear convolution of two tensors along an axis",
        (_X, OperandSpec(name="kernel")),
        (_AXIS, _MODE, _METHOD),
        _convolution_rule("convolve"),
        _convolve,
        signal=0,
    ),
    _kernel(
        "correlate",
        "the cross-correlation of two tensors along an axis",
        (_X, OperandSpec(name="kernel")),
        (_AXIS, _MODE, _METHOD),
        _convolution_rule("correlate"),
        _correlate,
        signal=0,
    ),
    _kernel(
        "segmented_fir",
        "a finite impulse response starting at rest in each marked segment",
        (
            _X,
            OperandSpec(name="taps"),
            OperandSpec(name="starts"),
            OperandSpec(name="count", optional=True),
        ),
        (_AXIS, OptionSpec(name="transpose", kind="bool", default=False)),
        _segmented_fir_rule,
        _segmented_fir,
        signal=0,
        exact=True,
        example=KernelExample(
            operands=(
                torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64),
                torch.tensor([1.0, 0.5], dtype=torch.float64),
                torch.tensor([False, False, True]),
            ),
        ),
    ),
    _kernel(
        "lfilter",
        "the signal filtered by a rational transfer function b / a",
        (
            OperandSpec(name="b"),
            OperandSpec(name="a"),
            _X,
            OperandSpec(name="zi", optional=True),
        ),
        (_AXIS,),
        _lfilter_rule,
        _lfilter,
        signal=2,
    ),
    _kernel(
        "lfilter_zi",
        "the initial filter state of the steady response to a unit step",
        (OperandSpec(name="b"), OperandSpec(name="a")),
        (),
        _lfilter_zi_rule,
        _lfilter_zi,
        gradient="undefined where the filter has a pole at one",
    ),
    _kernel(
        "filtfilt",
        "the signal filtered forward and backward by b / a, with zero phase",
        (OperandSpec(name="b"), OperandSpec(name="a"), _X),
        (_AXIS, _PADTYPE, _PADLEN),
        _filtfilt_rule,
        _filtfilt,
        signal=2,
    ),
    _kernel(
        "sosfilt",
        "the signal filtered by a cascade of second-order sections",
        (OperandSpec(name="sos"), _X),
        (_AXIS,),
        _sosfilt_rule("sosfilt"),
        _sosfilt,
        signal=1,
    ),
    _kernel(
        "sosfiltfilt",
        "the signal filtered forward and backward by second-order sections",
        (OperandSpec(name="sos"), _X),
        (_AXIS, _PADTYPE, _PADLEN),
        _sosfilt_rule("sosfiltfilt"),
        _sosfiltfilt,
        signal=1,
    ),
    _kernel(
        "resample_poly",
        "the signal resampled by up / down through a polyphase FIR filter",
        (_X, OperandSpec(name="taps")),
        (
            _AXIS,
            OptionSpec(name="up", kind="int"),
            OptionSpec(name="down", kind="int"),
        ),
        _resample_rule,
        _resample_poly,
        signal=0,
    ),
    _kernel(
        "taper",
        "a classical data window of a given length",
        (),
        (
            OptionSpec(
                name="kind",
                kind="str",
                choices=("hann", "hamming", "blackman", "bartlett", "boxcar"),
            ),
            OptionSpec(name="length", kind="index"),
            _SYMMETRIC,
        ),
        _taper_rule,
        _taper,
    ),
    _kernel(
        "kaiser_taper",
        "the Kaiser window of a given length and shape",
        (),
        (
            OptionSpec(name="length", kind="index"),
            OptionSpec(name="beta", kind="float"),
            _SYMMETRIC,
        ),
        _taper_rule,
        _kaiser_taper,
    ),
    _kernel(
        "dpss",
        "the discrete prolate spheroidal (Slepian) tapers, most concentrated first",
        (),
        (
            OptionSpec(name="length", kind="index"),
            OptionSpec(name="half_bandwidth", kind="float"),
            OptionSpec(name="count", kind="index"),
            _SYMMETRIC,
        ),
        _dpss_rule,
        _dpss,
    ),
)


__all__: list[str] = []
