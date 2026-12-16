"""Integrators of stochastic differential equations over PyTorch tensors.

An equation

.. math::

    dY = a(t, Y)\\,dt + \\sum_{j=1}^{d} b_j(t, Y) \\circ_{\\star} dW_j

is given by its drift ``a`` and its diffusion ``b``, read in the Itô sense
or in the [Stratonovich](https://en.wikipedia.org/wiki/Stratonovich_integral)
sense. The diffusion is *diagonal* (one Brownian motion per coordinate,
``b`` of the state's shape, the noise of coordinate ``i`` depending on
coordinate ``i`` only), or *general* (``d`` Brownian motions, ``b`` of
shape ``(..., d, n)``: one state-shaped column per motion; ``d = 1`` is
*scalar* noise). Noise is *additive* when ``b`` does not depend on the
state.

The Brownian increments enter as standard normal innovations ``z``, one
row per step: the increment of a step ``h`` is ``\\Delta W = \\sqrt{h}
z_1``, and a scheme of strong order 1.5 also reads the iterated integral
``\\Delta Z = \\int\\!\\int dW\\,ds = \\tfrac12 h^{3/2}(z_1 + z_2/\\sqrt{3})``,
which has the right joint law with ``\\Delta W``. The path is then a
deterministic, differentiable function of the innovations, so a model
draws them as a latent and infers through them.

Each scheme reads the equation in its *native* sense; the other sense is
obtained by the drift correction

.. math::

    a_{\\text{Itô}} = a_{\\text{Strat}} + \\tfrac12 \\sum_j
        \\frac{\\partial b_j}{\\partial y} b_j ,

whose directional derivatives are taken by automatic differentiation,
so every scheme serves both readings.

The schemes are

* ``euler_maruyama`` (Itô; any noise; strong order 1/2, 1 for additive
  noise; weak order 1);
* ``heun``, the stochastic Heun method (Stratonovich; any noise; strong
  order 1 for commutative noise);
* ``milstein`` (Itô; diagonal or commutative general noise; strong order
  1), with the derivative ``\\partial b_j / \\partial y\\, b_k`` by
  automatic differentiation;
* ``platen``, the derivative-free Milstein scheme of Platen (Itô;
  diagonal or scalar noise; strong order 1);
* ``sriw1``, Rößler's stochastic Runge-Kutta method SRIW1 (Itô; diagonal
  or scalar noise; strong order 1.5, weak order 2);
* ``sra1``, Rößler's SRA1 (additive noise; strong order 1.5, weak order 2).

The last three are instances of Rößler's tableau families SRI and SRA
([Rößler, 2010](https://doi.org/10.1137/09076636X)), which integrate any
tableau of those families.
"""

from __future__ import annotations

import math
from typing import Literal, Protocol

import didactic.api as dx
import torch

from quivers._values import OPAQUE_BY_IDENTITY, OPAQUE_BY_VALUE, ValueModel
from quivers.ode.solvers import IntegrationAbort, Parameters, _all_finite, check_times

type Calculus = Literal["ito", "stratonovich"]
"""How the stochastic integral is read."""

type NoiseKind = Literal["diagonal", "general"]
"""The shape of the diffusion: the state's, or ``d`` state-shaped columns."""


class Coefficient(Protocol):
    """A drift or diffusion ``c(t, y, \\theta)``."""

    def __call__(
        self, time: torch.Tensor, state: torch.Tensor, parameters: Parameters
    ) -> torch.Tensor:
        """The coefficient at a time and state.

        Parameters
        ----------
        time : torch.Tensor
            The time, a scalar tensor.
        state : torch.Tensor
            The state, coordinates on the last axis.
        parameters : Parameters
            The tensors the coefficient depends on.

        Returns
        -------
        torch.Tensor
            The drift, of the state's shape, or the diffusion, of the
            state's shape (diagonal noise) or ``(..., d, n)`` (general).
        """
        ...


type Matrix = tuple[tuple[float, ...], ...]
"""A table of coefficients, row ``i`` for stage ``i``."""


class StochasticTableau(ValueModel):
    """A tableau of Rößler's SRI (diagonal or scalar noise) or SRA (additive) family.

    The stages are ``H^{(0)}_i = y + h \\sum_j A^{(0)}_{ij} a_j + \\sum_j
    B^{(0)}_{ij} b_j \\chi_2`` and, for SRI, ``H^{(1)}_i = y + h \\sum_j
    A^{(1)}_{ij} a_j + \\sqrt{h} \\sum_j B^{(1)}_{ij} b_j``, with ``a_j =
    a(t + c^{(0)}_j h, H^{(0)}_j)`` and ``b_j = b(t + c^{(1)}_j h,
    H^{(1)}_j)`` (for SRA, ``b_j = b(t + c^{(1)}_j h)``); the step is

    .. math::

        y_1 = y + h \\sum_i \\alpha_i a_i + \\sum_i \\big(\\beta^{(1)}_i
        \\Delta W + \\beta^{(2)}_i \\chi_1 + \\beta^{(3)}_i \\chi_2 +
        \\beta^{(4)}_i \\chi_3\\big) b_i

    with ``\\chi_1 = (\\Delta W^2 - h) / (2\\sqrt h)``, ``\\chi_2 = \\Delta Z /
    h`` and ``\\chi_3 = (\\Delta W^3 - 3 h \\Delta W) / (6h)`` (an SRA
    tableau has ``\\beta^{(2)} = \\beta^{(4)} = 0``, and its ``\\beta^{(2)}``
    in Rößler's notation is ``\\beta^{(3)}`` here).

    Parameters
    ----------
    name
        The method's name.
    family
        ``"sri"`` or ``"sra"``.
    c0, c1
        The nodes of the drift and diffusion stages.
    A0, A1, B0, B1
        The stage coefficients, strictly lower triangular (``A1`` and
        ``B1`` are unused by SRA).
    alpha
        The drift weights.
    beta1, beta2, beta3, beta4
        The weights of ``\\Delta W``, ``\\chi_1``, ``\\chi_2`` and ``\\chi_3``.
    strong_order
        The strong order of convergence.
    weak_order
        The weak order of convergence.
    """

    name: str
    family: Literal["sri", "sra"]
    c0: tuple[float, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    c1: tuple[float, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    A0: Matrix = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    A1: Matrix = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    B0: Matrix = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    B1: Matrix = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    alpha: tuple[float, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    beta1: tuple[float, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    beta2: tuple[float, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    beta3: tuple[float, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    beta4: tuple[float, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    strong_order: float
    weak_order: float

    @property
    def stages(self) -> int:
        """The number of stages.

        Returns
        -------
        int
            The length of ``alpha``.
        """
        return len(self.alpha)


def _table(rows: list[list[float]], size: int) -> Matrix:
    """A square table from rows padded with zeros.

    Parameters
    ----------
    rows : list[list[float]]
        The rows, each at most ``size`` long; missing rows are zero.
    size : int
        The number of rows and columns.

    Returns
    -------
    Matrix
        The table.
    """
    padded = [list(row) + [0.0] * (size - len(row)) for row in rows]
    padded += [[0.0] * size] * (size - len(padded))
    return tuple(tuple(float(value) for value in row) for row in padded)


PLATEN = StochasticTableau(
    name="platen",
    family="sri",
    c0=(0.0, 0.0),
    c1=(0.0, 0.0),
    A0=_table([], 2),
    A1=_table([[], [1.0]], 2),
    B0=_table([], 2),
    B1=_table([[], [1.0]], 2),
    alpha=(1.0, 0.0),
    beta1=(1.0, 0.0),
    beta2=(-1.0, 1.0),
    beta3=(0.0, 0.0),
    beta4=(0.0, 0.0),
    strong_order=1.0,
    weak_order=1.0,
)
"""Platen's derivative-free Milstein scheme as an SRI tableau.

``y_1 = y + h a + b \\Delta W + (b(\\Upsilon) - b(y)) \\chi_1`` with the
supporting state ``\\Upsilon = y + h a + \\sqrt h\\, b``
([Kloeden & Platen, 1992](https://doi.org/10.1007/978-3-662-12616-5), §11.1).
"""

SRIW1 = StochasticTableau(
    name="sriw1",
    family="sri",
    c0=(0.0, 0.75, 0.0, 0.0),
    c1=(0.0, 0.25, 1.0, 0.25),
    A0=_table([[], [0.75]], 4),
    A1=_table([[], [0.25], [1.0], [0.0, 0.0, 0.25]], 4),
    B0=_table([[], [1.5]], 4),
    B1=_table([[], [0.5], [-1.0], [-5.0, 3.0, 0.5]], 4),
    alpha=(1.0 / 3.0, 2.0 / 3.0, 0.0, 0.0),
    beta1=(-1.0, 4.0 / 3.0, 2.0 / 3.0, 0.0),
    beta2=(-1.0, 4.0 / 3.0, -1.0 / 3.0, 0.0),
    beta3=(2.0, -4.0 / 3.0, -2.0 / 3.0, 0.0),
    beta4=(-2.0, 5.0 / 3.0, -2.0 / 3.0, 1.0),
    strong_order=1.5,
    weak_order=2.0,
)
"""Rößler's SRIW1: strong order 1.5 for diagonal and scalar noise."""

SRA1 = StochasticTableau(
    name="sra1",
    family="sra",
    c0=(0.0, 0.75),
    c1=(1.0, 0.0),
    A0=_table([[], [0.75]], 2),
    A1=_table([], 2),
    B0=_table([[], [1.5]], 2),
    B1=_table([], 2),
    alpha=(1.0 / 3.0, 2.0 / 3.0),
    beta1=(1.0, 0.0),
    beta2=(0.0, 0.0),
    beta3=(-1.0, 1.0),
    beta4=(0.0, 0.0),
    strong_order=1.5,
    weak_order=2.0,
)
"""Rößler's SRA1: strong order 1.5 for additive noise."""


class Scheme(ValueModel):
    """A stochastic scheme and the properties that decide where it applies.

    Parameters
    ----------
    name
        The scheme's name.
    kind
        The algorithm: ``"euler_maruyama"``, ``"heun"``, ``"milstein"``,
        or a tableau of the SRI or SRA family (``"tableau"``).
    native
        The calculus the scheme integrates without a drift correction.
    normals
        Standard normals per Brownian motion per step: 1, or 2 for a
        scheme that reads ``\\Delta Z``.
    noises
        The diffusion shapes it applies to; ``"scalar"`` admits general
        noise with one Brownian motion.
    additive_only
        Whether it requires additive noise.
    strong_order
        Its strong order of convergence under its requirements.
    tableau
        The tableau of a ``"tableau"`` scheme.
    """

    name: str
    kind: Literal["euler_maruyama", "heun", "milstein", "tableau"]
    native: Calculus
    normals: int
    noises: frozenset[Literal["diagonal", "scalar", "general"]]
    additive_only: bool = False
    strong_order: float
    tableau: StochasticTableau | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )


SCHEMES: dict[str, Scheme] = {
    scheme.name: scheme
    for scheme in (
        Scheme(
            name="euler_maruyama",
            kind="euler_maruyama",
            native="ito",
            normals=1,
            noises=frozenset({"diagonal", "scalar", "general"}),
            strong_order=0.5,
        ),
        Scheme(
            name="heun",
            kind="heun",
            native="stratonovich",
            normals=1,
            noises=frozenset({"diagonal", "scalar", "general"}),
            strong_order=1.0,
        ),
        Scheme(
            name="milstein",
            kind="milstein",
            native="ito",
            normals=1,
            noises=frozenset({"diagonal", "scalar", "general"}),
            strong_order=1.0,
        ),
        Scheme(
            name="platen",
            kind="tableau",
            native="ito",
            normals=1,
            noises=frozenset({"diagonal", "scalar"}),
            strong_order=1.0,
            tableau=PLATEN,
        ),
        Scheme(
            name="sriw1",
            kind="tableau",
            native="ito",
            normals=2,
            noises=frozenset({"diagonal", "scalar"}),
            strong_order=1.5,
            tableau=SRIW1,
        ),
        Scheme(
            name="sra1",
            kind="tableau",
            native="ito",
            normals=2,
            noises=frozenset({"diagonal", "scalar", "general"}),
            additive_only=True,
            strong_order=1.5,
            tableau=SRA1,
        ),
    )
}
"""The catalogue of schemes by name."""


class StochasticMethod(ValueModel):
    """A complete choice of stochastic integrator.

    Parameters
    ----------
    scheme
        The scheme.
    noise
        The diffusion's shape.
    calculus
        How the equation is read.
    additive
        Whether the diffusion is declared not to depend on the state.
    substeps
        The number of equal steps between requested times.
    """

    scheme: Scheme = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    noise: NoiseKind = "diagonal"
    calculus: Calculus = "ito"
    additive: bool = False
    substeps: int = 1


def scheme_named(name: str) -> Scheme:
    """A catalogue scheme by name.

    Parameters
    ----------
    name : str
        The scheme's name.

    Returns
    -------
    Scheme
        The scheme.

    Raises
    ------
    IntegrationAbort
        With code ``sde:method`` if no scheme has the name.
    """
    found = SCHEMES.get(name)
    if found is None:
        raise IntegrationAbort(
            "sde:method",
            f"no scheme {name!r}; the schemes are {', '.join(sorted(SCHEMES))}",
        )
    return found


def check_method(method: StochasticMethod, brownians: int) -> None:
    """Refuse a scheme where its requirements do not hold.

    Parameters
    ----------
    method : StochasticMethod
        The method.
    brownians : int
        The number of Brownian motions ``d``.

    Raises
    ------
    IntegrationAbort
        With code ``sde:noise`` when the scheme does not apply to the noise,
        and ``sde:options`` for a nonpositive number of substeps.
    """
    scheme = method.scheme
    shape = method.noise if method.noise == "diagonal" or brownians != 1 else "scalar"
    admitted = shape in scheme.noises or (
        shape == "scalar" and "general" in scheme.noises
    )
    if not admitted:
        raise IntegrationAbort(
            "sde:noise",
            f"{scheme.name} applies to {', '.join(sorted(scheme.noises))} noise; general "
            f"noise with {brownians} Brownian motions needs iterated integrals across "
            "motions (Levy areas) that it does not use",
        )
    if scheme.additive_only and not method.additive:
        raise IntegrationAbort(
            "sde:noise",
            f"{scheme.name} is for additive noise; declare the diffusion additive "
            "(independent of the state) or choose a scheme for multiplicative noise",
        )
    if method.substeps < 1:
        raise IntegrationAbort(
            "sde:options", f"substeps is positive, not {method.substeps}"
        )


def _noise(
    diffusion: torch.Tensor, increment: torch.Tensor, kind: NoiseKind
) -> torch.Tensor:
    """The diffusion applied to Brownian increments.

    Parameters
    ----------
    diffusion : torch.Tensor
        ``(..., n)`` for diagonal noise, ``(..., d, n)`` for general.
    increment : torch.Tensor
        ``(..., n)`` or ``(..., d)``.
    kind : NoiseKind
        The diffusion's shape.

    Returns
    -------
    torch.Tensor
        ``b \\cdot \\Delta W``, of the state's shape.
    """
    if kind == "diagonal":
        return diffusion * increment
    return (diffusion * increment.unsqueeze(-1)).sum(-2)


def _directional(
    coefficient: Coefficient,
    time: torch.Tensor,
    state: torch.Tensor,
    direction: torch.Tensor,
    parameters: Parameters,
) -> torch.Tensor:
    """The derivative of a coefficient along a direction of the state.

    Forward-mode differentiation by the double reverse-pass identity, so
    each independent problem keeps its own derivative and the result keeps
    its graph when gradients are recorded.

    Parameters
    ----------
    coefficient : Coefficient
        The coefficient.
    time : torch.Tensor
        The time.
    state : torch.Tensor
        The state.
    direction : torch.Tensor
        The direction, of the state's shape.
    parameters : Parameters
        The coefficient's parameters.

    Returns
    -------
    torch.Tensor
        ``(\\partial c / \\partial y) \\cdot`` direction, of the coefficient's
        shape.
    """
    record = torch.is_grad_enabled() and (
        state.requires_grad
        or direction.requires_grad
        or any(parameter.requires_grad for parameter in parameters)
    )
    with torch.enable_grad():
        point = (
            state
            if (record and state.requires_grad)
            else state.detach().requires_grad_(True)
        )
        value = coefficient(time, point, parameters)
        cotangent = torch.zeros_like(value, requires_grad=True)
        (inner,) = torch.autograd.grad(
            value,
            point,
            grad_outputs=cotangent,
            create_graph=True,
            materialize_grads=True,
        )
        (derivative,) = torch.autograd.grad(
            inner,
            cotangent,
            grad_outputs=direction,
            create_graph=record,
            materialize_grads=True,
        )
    return derivative


def _correction(
    diffusion: Coefficient,
    time: torch.Tensor,
    state: torch.Tensor,
    parameters: Parameters,
    kind: NoiseKind,
) -> torch.Tensor:
    """``\\tfrac12 \\sum_j (\\partial b_j / \\partial y) b_j``, the drift difference of the two calculi.

    Parameters
    ----------
    diffusion : Coefficient
        The diffusion.
    time : torch.Tensor
        The time.
    state : torch.Tensor
        The state.
    parameters : Parameters
        The diffusion's parameters.
    kind : NoiseKind
        The diffusion's shape.

    Returns
    -------
    torch.Tensor
        The correction, of the state's shape.
    """
    value = diffusion(time, state, parameters)
    if kind == "diagonal":
        # The noise of coordinate i depends on coordinate i only, so the
        # directional derivative along b is b_i db_i/dy_i coordinatewise.
        return 0.5 * _directional(diffusion, time, state, value, parameters)
    total = torch.zeros_like(state)
    for column in range(value.shape[-2]):
        derivative = _directional(
            diffusion, time, state, value[..., column, :], parameters
        )
        total = total + derivative[..., column, :]
    return 0.5 * total


class _Drift(ValueModel):
    """The drift of the scheme's native calculus.

    Parameters
    ----------
    drift
        The given drift.
    diffusion
        The diffusion.
    sign
        ``0`` when the given calculus is the scheme's, ``1`` to add the
        correction (Stratonovich to Itô), ``-1`` to subtract it.
    noise
        The diffusion's shape.
    """

    drift: Coefficient = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    diffusion: Coefficient = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    sign: int
    noise: NoiseKind

    def __call__(
        self, time: torch.Tensor, state: torch.Tensor, parameters: Parameters
    ) -> torch.Tensor:
        """The corrected drift.

        Parameters
        ----------
        time : torch.Tensor
            The time.
        state : torch.Tensor
            The state.
        parameters : Parameters
            The parameters.

        Returns
        -------
        torch.Tensor
            The drift in the scheme's calculus.
        """
        value = self.drift(time, state, parameters)
        if self.sign == 0:
            return value
        return value + self.sign * _correction(
            self.diffusion, time, state, parameters, self.noise
        )


def _tableau_step(
    tableau: StochasticTableau,
    drift: Coefficient,
    diffusion: Coefficient,
    time: torch.Tensor,
    state: torch.Tensor,
    step: torch.Tensor,
    normals: torch.Tensor,
    parameters: Parameters,
    kind: NoiseKind,
) -> torch.Tensor:
    """One step of an SRI or SRA tableau.

    Parameters
    ----------
    tableau : StochasticTableau
        The tableau.
    drift, diffusion : Coefficient
        The coefficients, the drift in Itô form.
    time : torch.Tensor
        The step's start.
    state : torch.Tensor
        The state there.
    step : torch.Tensor
        The step ``h``.
    normals : torch.Tensor
        ``(..., q, d)`` standard normals of the step.
    parameters : Parameters
        The coefficients' parameters.
    kind : NoiseKind
        The diffusion's shape.

    Returns
    -------
    torch.Tensor
        The state after the step.
    """
    root = step.sqrt()
    first = normals[..., 0, :]
    increment = root * first
    iterated = (
        0.5 * root * (first + normals[..., 1, :] / math.sqrt(3.0))
        if normals.shape[-2] > 1
        else torch.zeros_like(first)
    )
    chi1 = (increment.square() - step) / (2 * root)
    chi3 = (increment.pow(3) - 3 * step * increment) / (6 * step)
    drifts: list[torch.Tensor] = []
    diffusions: list[torch.Tensor] = []
    total = state
    for index in range(tableau.stages):
        drift_stage = state
        diffusion_stage = state
        for inner in range(index):
            if tableau.A0[index][inner] != 0.0:
                drift_stage = (
                    drift_stage + (tableau.A0[index][inner] * step) * drifts[inner]
                )
            if tableau.B0[index][inner] != 0.0:
                drift_stage = drift_stage + tableau.B0[index][inner] * _noise(
                    diffusions[inner], iterated, kind
                )
            if tableau.family == "sri":
                if tableau.A1[index][inner] != 0.0:
                    diffusion_stage = (
                        diffusion_stage
                        + (tableau.A1[index][inner] * step) * drifts[inner]
                    )
                if tableau.B1[index][inner] != 0.0:
                    diffusion_stage = diffusion_stage + (
                        tableau.B1[index][inner] * root
                    ) * _scaled(diffusions[inner], kind)
        drifts.append(drift(time + tableau.c0[index] * step, drift_stage, parameters))
        diffusions.append(
            diffusion(time + tableau.c1[index] * step, diffusion_stage, parameters)
        )
    for index in range(tableau.stages):
        if tableau.alpha[index] != 0.0:
            total = total + (tableau.alpha[index] * step) * drifts[index]
        weight = (
            tableau.beta1[index] * increment
            + tableau.beta2[index] * chi1
            + tableau.beta3[index] * iterated
            + tableau.beta4[index] * chi3
        )
        total = total + _noise(diffusions[index], weight, kind)
    return total


def _scaled(diffusion: torch.Tensor, kind: NoiseKind) -> torch.Tensor:
    """The diffusion as a state-shaped displacement per unit of ``\\sqrt h``.

    Diagonal noise displaces every coordinate by its own diffusion; scalar
    noise by its one column.

    Parameters
    ----------
    diffusion : torch.Tensor
        The diffusion.
    kind : NoiseKind
        Its shape.

    Returns
    -------
    torch.Tensor
        The displacement, of the state's shape.
    """
    if kind == "diagonal":
        return diffusion
    return diffusion.sum(-2)


def _step(
    method: StochasticMethod,
    drift: Coefficient,
    diffusion: Coefficient,
    time: torch.Tensor,
    state: torch.Tensor,
    step: torch.Tensor,
    normals: torch.Tensor,
    parameters: Parameters,
) -> torch.Tensor:
    """One step of a scheme.

    Parameters
    ----------
    method : StochasticMethod
        The method.
    drift : Coefficient
        The drift, in the scheme's native calculus.
    diffusion : Coefficient
        The diffusion.
    time : torch.Tensor
        The step's start.
    state : torch.Tensor
        The state.
    step : torch.Tensor
        The step ``h``.
    normals : torch.Tensor
        ``(..., q, d)`` standard normals.
    parameters : Parameters
        The coefficients' parameters.

    Returns
    -------
    torch.Tensor
        The state after the step.
    """
    scheme = method.scheme
    kind = method.noise
    if scheme.kind == "tableau":
        assert scheme.tableau is not None
        return _tableau_step(
            scheme.tableau,
            drift,
            diffusion,
            time,
            state,
            step,
            normals,
            parameters,
            kind,
        )
    increment = step.sqrt() * normals[..., 0, :]
    slope = drift(time, state, parameters)
    spread = diffusion(time, state, parameters)
    euler = state + step * slope + _noise(spread, increment, kind)
    if scheme.kind == "euler_maruyama":
        return euler
    if scheme.kind == "heun":
        later = time + step
        return (
            state
            + 0.5 * step * (slope + drift(later, euler, parameters))
            + _noise(
                0.5 * (spread + diffusion(later, euler, parameters)), increment, kind
            )
        )
    # Milstein: y + h a + b dW + 1/2 sum_jk (L^j b_k)(dW_j dW_k - delta_jk h),
    # L^j b_k the derivative of b_k along b_j; commutative noise makes the
    # iterated integrals symmetric, so they are products of increments.
    if kind == "diagonal":
        derivative = _directional(diffusion, time, state, spread, parameters)
        return euler + 0.5 * derivative * (increment.square() - step)
    correction = torch.zeros_like(state)
    for column in range(spread.shape[-2]):
        along = _directional(diffusion, time, state, spread[..., column, :], parameters)
        products = increment[..., column : column + 1] * increment
        products = products - step * torch.nn.functional.one_hot(
            torch.tensor(column), spread.shape[-2]
        ).to(increment)
        correction = correction + _noise(along, products, "general")
    return euler + 0.5 * correction


def sdeint(
    drift: Coefficient,
    diffusion: Coefficient,
    initial: torch.Tensor,
    times: torch.Tensor,
    innovations: torch.Tensor,
    parameters: Parameters,
    method: StochasticMethod,
    *,
    _batch_increments: bool = False,
) -> torch.Tensor:
    """Integrate a stochastic differential equation driven by given innovations.

    Parameters
    ----------
    drift : Coefficient
        The drift ``a(t, y)``, in the calculus ``method.calculus`` names.
    diffusion : Coefficient
        The diffusion ``b(t, y)``.
    initial : torch.Tensor
        The state at ``times[0]``, of shape ``(..., n)``.
    times : torch.Tensor
        The requested times, one strictly monotone increasing axis.
    innovations : torch.Tensor
        Standard normals: ``(..., k, d)`` for a scheme reading one per
        Brownian motion per step, ``(..., k, 2, d)`` for two, with ``k =
        (m - 1) * substeps`` steps (``d = n`` for diagonal noise).
    parameters : Parameters
        Every tensor the coefficients depend on.
    method : StochasticMethod
        The scheme, the noise and the calculus.
    _batch_increments : bool
        Whether the checked runtime can batch the input-only Euler increments.

    Returns
    -------
    torch.Tensor
        The path at every requested time, of shape ``(..., m, n)``.

    Raises
    ------
    IntegrationAbort
        With ``ode:times`` for times that are not increasing, ``sde:noise``
        where the scheme does not apply, ``sde:innovations`` for
        innovations of the wrong shape, and ``ode:non-finite`` for a path
        that leaves the reals.
    """
    if check_times(times) < 0 and times.shape[0] > 1:
        raise IntegrationAbort("ode:times", "a stochastic path runs forward in time")
    scheme = method.scheme
    normals = innovations if scheme.normals > 1 else innovations.unsqueeze(-2)
    if scheme.normals > 1 and (
        innovations.dim() < 3 or innovations.shape[-2] != scheme.normals
    ):
        raise IntegrationAbort(
            "sde:innovations",
            f"{scheme.name} reads {scheme.normals} normals per Brownian motion per "
            f"step, on the second-to-last axis; the innovations have shape "
            f"{tuple(innovations.shape)}",
        )
    brownians = normals.shape[-1]
    size = initial.shape[-1]
    if method.noise == "diagonal" and brownians != size:
        raise IntegrationAbort(
            "sde:innovations",
            f"diagonal noise has one Brownian motion per coordinate ({size}), not {brownians}",
        )
    check_method(method, brownians)
    steps = (times.shape[0] - 1) * method.substeps
    if normals.shape[-3] != steps:
        raise IntegrationAbort(
            "sde:innovations",
            f"{times.shape[0]} times at {method.substeps} substeps take {steps} steps, "
            f"and the innovations give {normals.shape[-3]}",
        )
    sign = 0
    if method.calculus != scheme.native:
        sign = 1 if method.calculus == "stratonovich" else -1
    native: Coefficient = (
        _Drift(drift=drift, diffusion=diffusion, sign=sign, noise=method.noise)
        if sign
        else drift
    )
    states = [initial]
    state = initial
    position = 0
    boundaries = times.unbind()
    widths = times.diff()
    if method.substeps != 1:
        widths = widths / method.substeps
    single_euler = scheme.kind == "euler_maruyama" and method.substeps == 1
    increments: tuple[torch.Tensor, ...] | None = None
    root_widths: tuple[torch.Tensor, ...] = ()
    step_normals: tuple[torch.Tensor, ...] = ()
    if single_euler:
        roots = widths.sqrt()
        noise_rows = normals[..., 0, :]
        # A scalar width and a vector width can promote differently.
        if (
            _batch_increments
            and roots.dtype == noise_rows.dtype
            and roots.device == noise_rows.device
            and noise_rows.numel() <= 2**20
        ):
            increments = (roots.unsqueeze(-1) * noise_rows).unbind(-2)
        else:
            root_widths = roots.unbind()
            step_normals = noise_rows.unbind(-2)
    intervals = zip(boundaries[:-1], boundaries[1:], widths.unbind(), strict=True)
    for index, (start, stop, step) in enumerate(intervals):
        if single_euler:
            increment = (
                increments[index]
                if increments is not None
                else root_widths[index] * step_normals[index]
            )
            slope = native(start, state, parameters)
            spread = diffusion(start, state, parameters)
            state = state + step * slope + _noise(spread, increment, method.noise)
        else:
            for sub in range(method.substeps):
                time = start + sub * step if sub else start
                state = _step(
                    method,
                    native,
                    diffusion,
                    time,
                    state,
                    step,
                    normals[..., position, :, :],
                    parameters,
                )
                position += 1
        if not _all_finite(state):
            raise IntegrationAbort(
                "ode:non-finite",
                f"the path is not finite at t = {float(stop.detach()):g}",
            )
        states.append(state)
    return torch.stack(states, dim=-2)


__all__ = [
    "Calculus",
    "Coefficient",
    "NoiseKind",
    "PLATEN",
    "SCHEMES",
    "SRA1",
    "SRIW1",
    "Scheme",
    "StochasticMethod",
    "StochasticTableau",
    "check_method",
    "scheme_named",
    "sdeint",
]
