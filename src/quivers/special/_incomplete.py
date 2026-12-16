"""The regularized incomplete gamma and beta functions as differentiable tensors.

Every function here broadcasts its arguments, evaluates in binary64 whatever
the argument dtype, returns the arguments' promoted floating dtype, and has
derivatives of every order in every argument. Arguments outside the domain
give NaN, as in [`scipy.special`](https://docs.scipy.org/doc/scipy/reference/special.html).
The CPU dispatch kernels evaluate the value and its first point derivative
in a single pass. The tensor expansions provide shape derivatives and
higher derivatives on the input device.
"""

from __future__ import annotations

import math
from typing import Literal, cast

import torch

from quivers.special._beta import log_incomplete_beta
from quivers.special._beta import log_prefactor as beta_log_prefactor
from quivers.special._derivatives import (
    BoundaryRule,
    ClosedPartial,
    Kernel,
    MultiIndex,
    NativeEvaluation,
    make_derivative_function,
)
from quivers.special._elementary import log1mexp
from quivers.special._gamma import (
    UNIFORM_SHAPE,
    UNIFORM_WIDTH,
    log_incomplete_gamma,
)
from quivers.special._gamma import log_prefactor as gamma_log_prefactor
from quivers.special._iterate import NonConvergence
from quivers.special._native_incomplete import SpecialOperator, beta_cpu, gamma_cpu

type GammaKind = Literal["p", "q", "log_p", "log_q"]
"""Which incomplete gamma function: ``P``, ``Q``, or a logarithm of one."""

type BetaKind = Literal["i", "ic", "log_i", "log_ic"]
"""Which incomplete beta function: ``I``, ``1 - I``, or a logarithm of one."""


def _native_evaluation(
    operator: SpecialOperator, *, upper: bool, logarithm: bool
) -> NativeEvaluation:
    """Bind one tail of an incomplete function to the CPU evaluator.

    Parameters
    ----------
    operator : SpecialOperator
        The function's Torch dispatcher operation.
    upper, logarithm : bool
        Whether to evaluate the upper tail and whether to return a logarithm.

    Returns
    -------
    NativeEvaluation
        A CPU value and point-derivative evaluator.
    """

    def evaluate(
        arguments: tuple[torch.Tensor, ...], density: bool
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Dispatch the selected tail on broadcast binary64 operands.

        Parameters
        ----------
        arguments : tuple[torch.Tensor, ...]
            The broadcast binary64 arguments.
        density : bool
            Whether the point derivative is requested.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor | None]
            The value and, if requested, its point derivative.

        Raises
        ------
        NonConvergence
            If a native series or continued fraction does not converge.
        """
        try:
            return operator(*arguments, upper, logarithm, density)
        except RuntimeError as error:
            prefix = "quivers special-function nonconvergence: "
            if str(error).startswith(prefix):
                raise NonConvergence(str(error).removeprefix(prefix)) from error
            raise

    return evaluate


def _from_native(
    value: torch.Tensor, complemented: torch.Tensor, complement: bool, logarithm: bool
) -> torch.Tensor:
    """One of a pair of complementary probabilities from the smaller one's logarithm.

    Parameters
    ----------
    value : torch.Tensor
        The logarithm of the probability computed directly.
    complemented : torch.Tensor
        Where that probability is the complement of the first of the pair.
    complement : bool
        Whether the complement is wanted.
    logarithm : bool
        Whether its logarithm is wanted.

    Returns
    -------
    torch.Tensor
        The wanted value: the direct one where it is the wanted side, and
        ``1 - exp(value)`` (through ``expm1`` and ``log1mexp``) elsewhere.
    """
    direct = complemented if complement else ~complemented
    if logarithm:
        return torch.where(direct, value, log1mexp(value))
    return torch.where(direct, torch.exp(value), _one_minus_exp(value))


def _one_minus_exp(value: torch.Tensor) -> torch.Tensor:
    """``1 - exp(value)`` with derivatives accurate where ``exp(value)`` is tiny.

    Parameters
    ----------
    value : torch.Tensor
        Log values, at most zero.

    Returns
    -------
    torch.Tensor
        ``-expm1(value)``. Torch differentiates ``expm1`` as ``expm1 + 1``,
        which keeps no relative precision when ``exp(value)`` is far below
        one, so the derivatives are taken from ``-exp(value)``, which has the
        same derivatives of every order.
    """
    growth = torch.exp(value)
    return (-torch.expm1(value)).detach() - (growth - growth.detach())


def _floating(*arguments: torch.Tensor | float) -> tuple[torch.Tensor, ...]:
    """Broadcast arguments to one floating shape and dtype.

    Parameters
    ----------
    *arguments : torch.Tensor | float
        Tensors or Python numbers.

    Returns
    -------
    tuple[torch.Tensor, ...]
        The broadcast tensors, of the promoted floating dtype (the default
        dtype when no argument is a floating tensor).
    """
    first = arguments[0]
    if (
        type(first) is torch.Tensor
        and first.is_floating_point()
        and all(
            type(argument) is torch.Tensor
            and argument.shape == first.shape
            and argument.dtype == first.dtype
            and argument.device == first.device
            for argument in arguments[1:]
        )
    ):
        return cast("tuple[torch.Tensor, ...]", arguments)
    tensors = [
        argument
        if isinstance(argument, torch.Tensor)
        else torch.as_tensor(argument, dtype=torch.float64)
        for argument in arguments
    ]
    floating = [tensor.dtype for tensor in tensors if tensor.is_floating_point()]
    dtype = torch.get_default_dtype()
    if any(
        isinstance(argument, torch.Tensor) and argument.is_floating_point()
        for argument in arguments
    ):
        dtype = floating[0]
        for other in floating[1:]:
            dtype = torch.promote_types(dtype, other)
    device = next(
        (
            argument.device
            for argument in arguments
            if isinstance(argument, torch.Tensor)
        ),
        torch.device("cpu"),
    )
    converted = [tensor.to(dtype=dtype, device=device) for tensor in tensors]
    return tuple(torch.broadcast_tensors(*converted))


def _gamma_boundary(kind: GammaKind) -> BoundaryRule:
    def boundary(
        arguments: tuple[torch.Tensor, ...], index: MultiIndex
    ) -> tuple[torch.Tensor, torch.Tensor]:
        shape, point = arguments
        invalid = (
            shape.isnan() | point.isnan() | (shape <= 0) | shape.isinf() | (point < 0)
        )
        zero = (point == 0) & ~invalid
        infinite = point.isinf() & ~invalid
        mask = invalid | zero | infinite
        value = torch.full_like(shape, math.nan)
        order_a, order_x = index
        lower = kind in ("p", "log_p")
        if order_a == 0 and order_x == 0:
            at_zero = {"p": 0.0, "q": 1.0, "log_p": -math.inf, "log_q": 0.0}[kind]
            at_infinity = {"p": 1.0, "q": 0.0, "log_p": 0.0, "log_q": -math.inf}[kind]
            value = torch.where(zero, torch.full_like(shape, at_zero), value)
            value = torch.where(infinite, torch.full_like(shape, at_infinity), value)
            return mask, value
        # Derivatives at the infinite end vanish, except those of log Q.
        if kind != "log_q":
            value = torch.where(infinite, torch.zeros_like(shape), value)
        if kind == "log_p":
            # log P has a logarithmic singularity at x = 0.
            return mask, value
        sign = 1.0 if lower else -1.0
        if order_x == 0:
            limit = torch.zeros_like(shape)
        elif order_a == 0 and order_x == 1:
            limit = (
                torch.where(
                    shape > 1,
                    torch.zeros_like(shape),
                    torch.where(
                        shape == 1,
                        torch.ones_like(shape),
                        torch.full_like(shape, math.inf),
                    ),
                )
                * sign
            )
        else:
            limit = torch.where(
                shape > order_x,
                torch.zeros_like(shape),
                torch.full_like(shape, math.nan),
            )
        value = torch.where(zero, limit, value)
        return mask, value

    return boundary


def _gamma_kernel(kind: GammaKind) -> Kernel:
    def kernel(arguments: tuple[torch.Tensor, ...]) -> torch.Tensor:
        shape, point = arguments
        value, upper = log_incomplete_gamma(shape, point)
        return _from_native(
            value, upper, kind in ("q", "log_q"), kind.startswith("log_")
        )

    return kernel


#: The shapes on which Torch's own ``gammainc`` and ``gammaincc`` (the Cephes
#: series and continued fraction) are accurate to ``5e-13`` relative, away
#: from the uniform region: below ``1e-4`` the complement loses digits to
#: cancellation, and from ``200`` the prefactor ``x^a e^{-x}`` loses about
#: ``a`` units in the last place.
TRUSTED_SHAPES = (1e-4, 200.0)


def _gamma_value(kind: GammaKind) -> Kernel:
    """The value evaluator of an incomplete gamma function on the interior.

    Parameters
    ----------
    kind : GammaKind
        The function.

    Returns
    -------
    Kernel
        Evaluates the function without a graph: by ``torch.special.gammainc``
        and ``gammaincc`` at shapes in ``TRUSTED_SHAPES`` outside the uniform
        region (the logarithm taken of whichever of ``P`` and ``Q`` is below
        one half, through ``log1p`` of the other, and only where that one is
        above ``1e-300``), and by the region-wise kernel everywhere else.
    """
    kernel = _gamma_kernel(kind)

    def value(arguments: tuple[torch.Tensor, ...]) -> torch.Tensor:
        shape, point = arguments
        low, high = TRUSTED_SHAPES
        trusted = (
            (shape >= low)
            & (shape < high)
            & ~(
                (shape >= UNIFORM_SHAPE)
                & ((point - shape).abs() < UNIFORM_WIDTH * shape)
            )
        )
        if kind == "p":
            result = torch.special.gammainc(shape, point)
        elif kind == "q":
            result = torch.special.gammaincc(shape, point)
        else:
            lower = torch.special.gammainc(shape, point)
            upper = torch.special.gammaincc(shape, point)
            own, other = (lower, upper) if kind == "log_p" else (upper, lower)
            result = torch.where(own <= 0.5, torch.log(own), torch.log1p(-other))
            trusted = trusted & ((own > 0.5) | (own > 1e-300))
        if bool(trusted.all()):
            return result
        positions = torch.nonzero(~trusted).squeeze(-1)
        rest = kernel((shape[positions], point[positions]))
        return result.index_put((positions,), rest)

    return value


def _gamma_density(kind: GammaKind) -> ClosedPartial:
    """The derivative of an incomplete gamma function in its point.

    Parameters
    ----------
    kind : GammaKind
        The function.

    Returns
    -------
    ClosedPartial
        ``x^{a-1} e^{-x} / Gamma(a)``, negated for ``Q``, divided by the
        value for a logarithm (``exp`` of a difference of logarithms).
    """

    def partial(
        arguments: tuple[torch.Tensor, ...], value: torch.Tensor
    ) -> torch.Tensor:
        shape, point = arguments
        log_density = (
            gamma_log_prefactor(shape, point) + torch.log(shape) - torch.log(point)
        )
        sign = 1.0 if kind in ("p", "log_p") else -1.0
        if kind.startswith("log_"):
            return sign * torch.exp(log_density - value)
        return sign * torch.exp(log_density)

    return partial


_GAMMA = {
    kind: make_derivative_function(
        f"IncompleteGamma{kind.title().replace('_', '')}",
        _gamma_kernel(kind),
        _gamma_boundary(kind),
        2,
        value=_gamma_value(kind),
        closed={(0, 1): _gamma_density(kind)},
        native_cpu=_native_evaluation(
            gamma_cpu, upper=kind in ("q", "log_q"), logarithm=kind.startswith("log_")
        ),
    )
    for kind in ("p", "q", "log_p", "log_q")
}


def _gamma(
    kind: GammaKind, a: torch.Tensor | float, x: torch.Tensor | float
) -> torch.Tensor:
    """An incomplete gamma function with its derivatives.

    Parameters
    ----------
    kind : GammaKind
        The function.
    a, x : torch.Tensor | float
        Shapes and points.

    Returns
    -------
    torch.Tensor
        The value, differentiable to every order.
    """
    return _GAMMA[kind]((0, 0), _floating(a, x), None)


def gammainc(a: torch.Tensor | float, x: torch.Tensor | float) -> torch.Tensor:
    """The regularized lower incomplete gamma function ``P(a, x)``.

    Parameters
    ----------
    a : torch.Tensor | float
        Shapes, positive and finite.
    x : torch.Tensor | float
        Points, nonnegative (``inf`` gives one).

    Returns
    -------
    torch.Tensor
        ``P(a, x)``, differentiable to every order in both arguments; NaN
        outside the domain.
    """
    return _gamma("p", a, x)


def gammaincc(a: torch.Tensor | float, x: torch.Tensor | float) -> torch.Tensor:
    """The regularized upper incomplete gamma function ``Q(a, x) = 1 - P(a, x)``.

    Parameters
    ----------
    a : torch.Tensor | float
        Shapes, positive and finite.
    x : torch.Tensor | float
        Points, nonnegative.

    Returns
    -------
    torch.Tensor
        ``Q(a, x)``, computed without cancellation where it is small.
    """
    return _gamma("q", a, x)


def log_gammainc(a: torch.Tensor | float, x: torch.Tensor | float) -> torch.Tensor:
    """The logarithm of ``P(a, x)``, finite where ``P`` underflows.

    Parameters
    ----------
    a : torch.Tensor | float
        Shapes, positive and finite.
    x : torch.Tensor | float
        Points, nonnegative.

    Returns
    -------
    torch.Tensor
        ``log P(a, x)``.
    """
    return _gamma("log_p", a, x)


def log_gammaincc(a: torch.Tensor | float, x: torch.Tensor | float) -> torch.Tensor:
    """The logarithm of ``Q(a, x)``, finite where ``Q`` underflows.

    Parameters
    ----------
    a : torch.Tensor | float
        Shapes, positive and finite.
    x : torch.Tensor | float
        Points, nonnegative.

    Returns
    -------
    torch.Tensor
        ``log Q(a, x)``.
    """
    return _gamma("log_q", a, x)


def _beta_boundary(kind: BetaKind) -> BoundaryRule:
    def boundary(
        arguments: tuple[torch.Tensor, ...], index: MultiIndex
    ) -> tuple[torch.Tensor, torch.Tensor]:
        a, b, x = arguments
        invalid = (
            a.isnan()
            | b.isnan()
            | x.isnan()
            | (a <= 0)
            | (b <= 0)
            | a.isinf()
            | b.isinf()
            | (x < 0)
            | (x > 1)
        )
        low = (x == 0) & ~invalid
        high = (x == 1) & ~invalid
        mask = invalid | low | high
        value = torch.full_like(a, math.nan)
        if index == (0, 0, 0):
            ends = {
                "i": (0.0, 1.0),
                "ic": (1.0, 0.0),
                "log_i": (-math.inf, 0.0),
                "log_ic": (0.0, -math.inf),
            }[kind]
            value = torch.where(low, torch.full_like(a, ends[0]), value)
            value = torch.where(high, torch.full_like(a, ends[1]), value)
            return mask, value
        if index[2] == 0 and kind in ("i", "ic"):
            # The ends are fixed at 0 and 1 for every shape.
            value = torch.where(low | high, torch.zeros_like(a), value)
        return mask, value

    return boundary


def _beta_kernel(kind: BetaKind) -> Kernel:
    def kernel(arguments: tuple[torch.Tensor, ...]) -> torch.Tensor:
        a, b, x = arguments
        value, complemented = log_incomplete_beta(a, b, x)
        return _from_native(
            value, complemented, kind in ("ic", "log_ic"), kind.startswith("log_")
        )

    return kernel


def _beta_density(kind: BetaKind) -> ClosedPartial:
    """The derivative of an incomplete beta function in its point.

    Parameters
    ----------
    kind : BetaKind
        The function.

    Returns
    -------
    ClosedPartial
        ``x^{a-1} (1 - x)^{b-1} / B(a, b)``, negated for ``1 - I``, divided
        by the value for a logarithm (``exp`` of a difference of logarithms).
    """

    def partial(
        arguments: tuple[torch.Tensor, ...], value: torch.Tensor
    ) -> torch.Tensor:
        a, b, x = arguments
        y = 1.0 - x
        log_density = beta_log_prefactor(a, b, x, y) - torch.log(x) - torch.log(y)
        sign = 1.0 if kind in ("i", "log_i") else -1.0
        if kind.startswith("log_"):
            return sign * torch.exp(log_density - value)
        return sign * torch.exp(log_density)

    return partial


_BETA = {
    kind: make_derivative_function(
        f"IncompleteBeta{kind.title().replace('_', '')}",
        _beta_kernel(kind),
        _beta_boundary(kind),
        3,
        closed={(0, 0, 1): _beta_density(kind)},
        native_cpu=_native_evaluation(
            beta_cpu, upper=kind in ("ic", "log_ic"), logarithm=kind.startswith("log_")
        ),
    )
    for kind in ("i", "ic", "log_i", "log_ic")
}


def betainc(
    a: torch.Tensor | float, b: torch.Tensor | float, x: torch.Tensor | float
) -> torch.Tensor:
    """The regularized incomplete beta function ``I_x(a, b)``.

    Parameters
    ----------
    a, b : torch.Tensor | float
        Shapes, positive and finite.
    x : torch.Tensor | float
        Points in ``[0, 1]``.

    Returns
    -------
    torch.Tensor
        ``I_x(a, b)``, differentiable to every order in all three arguments;
        NaN outside the domain.
    """
    return _BETA["i"]((0, 0, 0), _floating(a, b, x), None)


def betaincc(
    a: torch.Tensor | float, b: torch.Tensor | float, x: torch.Tensor | float
) -> torch.Tensor:
    """The complement ``1 - I_x(a, b) = I_{1-x}(b, a)``, without cancellation.

    Parameters
    ----------
    a, b : torch.Tensor | float
        Shapes, positive and finite.
    x : torch.Tensor | float
        Points in ``[0, 1]``.

    Returns
    -------
    torch.Tensor
        ``1 - I_x(a, b)``.
    """
    return _BETA["ic"]((0, 0, 0), _floating(a, b, x), None)


def log_betainc(
    a: torch.Tensor | float, b: torch.Tensor | float, x: torch.Tensor | float
) -> torch.Tensor:
    """The logarithm of ``I_x(a, b)``, finite where it underflows.

    Parameters
    ----------
    a, b : torch.Tensor | float
        Shapes, positive and finite.
    x : torch.Tensor | float
        Points in ``[0, 1]``.

    Returns
    -------
    torch.Tensor
        ``log I_x(a, b)``.
    """
    return _BETA["log_i"]((0, 0, 0), _floating(a, b, x), None)


def log_betaincc(
    a: torch.Tensor | float, b: torch.Tensor | float, x: torch.Tensor | float
) -> torch.Tensor:
    """The logarithm of ``1 - I_x(a, b)``, finite where it underflows.

    Parameters
    ----------
    a, b : torch.Tensor | float
        Shapes, positive and finite.
    x : torch.Tensor | float
        Points in ``[0, 1]``.

    Returns
    -------
    torch.Tensor
        ``log(1 - I_x(a, b))``.
    """
    return _BETA["log_ic"]((0, 0, 0), _floating(a, b, x), None)


__all__ = [
    "betainc",
    "betaincc",
    "gammainc",
    "gammaincc",
    "log_betainc",
    "log_betaincc",
    "log_gammainc",
    "log_gammaincc",
]
