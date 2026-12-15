"""Posterior modes and Laplace approximations of a program's posterior.

A program's latents are mapped to a flat unconstrained vector :math:`z` by
the bijectors of its [`LatentRegistry`][quivers.inference.LatentRegistry],
:math:`\\theta = T(z)`. Two log densities on :math:`z` are of interest:

.. math::

    f(z) = \\log p(T(z), y), \\qquad
    \\tilde f(z) = \\log p(T(z), y) + \\log |\\det J_T(z)|.

The *posterior mode* (the maximum a posteriori estimate) of the parameters
as declared maximizes :math:`f`, so it does not depend on the
parameterization the sampler works in. The *Laplace approximation*
[Tierney and Kadane (1986)](https://doi.org/10.1080/01621459.1986.10478240)
expands :math:`\\tilde f`, the density of :math:`z`, to second order
about its maximum :math:`\\hat z`:

.. math::

    p(z \\mid y) \\approx \\mathcal{N}(z; \\hat z, \\Lambda^{-1}),
    \\qquad \\Lambda = -\\nabla^2 \\tilde f(\\hat z),

and integrates the expansion for the evidence:

.. math::

    \\log p(y) \\approx \\tilde f(\\hat z) + \\tfrac{D}{2} \\log 2\\pi
        - \\tfrac{1}{2} \\log \\det \\Lambda.

Both maxima are found by L-BFGS [`lbfgs_path`][quivers.inference.pathfinder.lbfgs_path]
in float64 and accepted only when the gradient's largest entry is below a
stated tolerance, so an optimizer that stops early is refused rather than
reported. The Hessian is exact (reverse over reverse mode), and a
:math:`\\Lambda` that is not positive definite is refused: the expansion has
no Gaussian, and no jitter is added to make one.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
import math

import didactic.api as dx
import torch

from quivers._aten_graph import AtenGraphs
from quivers._values import OPAQUE_BY_IDENTITY, ValueModel
from quivers.continuous.programs import MonadicProgram
from quivers.effects.base import fixed_site_values
from quivers.inference._latent_recording import latent_structure_recording
from quivers.inference.mcmc.kernel import PotentialFn, _check_observed_support
from quivers.inference.pathfinder import LBFGSSettings, lbfgs_path, stream
from quivers.inference.prior import PriorDraws
from quivers.inference.registry import LatentRegistry, _require_one_run
from quivers.inference.trace import trace


_UNREACHABLE = 1e-300
"""A stopping threshold no float64 change between iterates falls below except zero."""


@contextmanager
def double_precision() -> Iterator[None]:
    """Evaluate with float64 as the default dtype, restoring it after.

    A program's constants and intermediate values are created at the
    default dtype, so a float64 position alone does not make its log
    joint a float64 computation; a mode and its curvature need one.

    Yields
    ------
    None
        Control, with float64 the default dtype.
    """
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


class ModeNotFound(ValueError):
    """The optimizer stopped before the gradient vanished.

    Parameters
    ----------
    message : str
        Why the search failed, with the largest gradient entry reached.
    """


class LaplaceCurvatureError(ValueError):
    """The negative Hessian at the mode is not positive definite.

    Parameters
    ----------
    message : str
        The smallest eigenvalue found.
    """


class ModeSettings(ValueModel):
    """How a posterior mode is searched for.

    Parameters
    ----------
    iterations : int
        The largest number of L-BFGS iterations.
    tolerance : float
        The mode is accepted when every entry of the gradient of the
        objective is at most this in absolute value.
    jacobian : bool
        Maximize the density of the unconstrained coordinates (with the
        log-Jacobian of the bijectors) rather than the joint of the
        parameters as declared.
    init_radius : float
        The initial point is uniform on ``[-init_radius, init_radius]`` in
        every unconstrained coordinate; zero starts at the origin.
    seed : int
        The seed of the initial point.
    """

    iterations: int = 1000
    tolerance: float = 1e-6
    jacobian: bool = False
    init_radius: float = 2.0
    seed: int = 0

    @dx.model_validator()
    def _validate(self) -> None:
        """Refuse settings that cannot define a search.

        Raises
        ------
        ValueError
            If ``iterations`` is not positive, or ``tolerance`` or
            ``init_radius`` is negative or not finite.
        """
        if isinstance(self.iterations, bool) or self.iterations < 1:
            raise ValueError("iterations must be a positive integer")
        if not math.isfinite(self.tolerance) or self.tolerance <= 0:
            raise ValueError("tolerance must be positive and finite")
        if not math.isfinite(self.init_radius) or self.init_radius < 0:
            raise ValueError("init_radius must be nonnegative and finite")


class PosteriorMode(ValueModel):
    """A maximum of a program's log joint over its unconstrained coordinates.

    Parameters
    ----------
    position : torch.Tensor
        The maximizer :math:`\\hat z`, float64, shape ``(D,)``.
    log_density : float
        The objective at the maximizer: :math:`f` or, with the Jacobian,
        :math:`\\tilde f`.
    gradient_max : float
        The largest absolute entry of the objective's gradient there.
    iterations : int
        L-BFGS iterations taken.
    evaluations : int
        Log-density and gradient evaluations.
    termination : str
        Why L-BFGS stopped.
    jacobian : bool
        Whether the objective included the log-Jacobian.
    """

    position: torch.Tensor = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    log_density: float
    gradient_max: float
    iterations: int
    evaluations: int
    termination: str
    jacobian: bool


class _Objective:
    """A program's unconstrained log joint, in float64, with or without the Jacobian.

    Parameters
    ----------
    potential : PotentialFn
        The Jacobian-corrected log joint.
    jacobian : bool
        Keep the log-Jacobian of the bijectors.
    """

    def __init__(self, potential: PotentialFn, jacobian: bool) -> None:
        self._potential = potential
        self._jacobian = jacobian
        # The value and gradient recorded as an aten graph per layout.
        self._graphs = AtenGraphs()

    @property
    def dtype(self) -> torch.dtype:
        """Float64: modes and curvatures are computed in double precision."""
        return torch.float64

    def __call__(self, z: torch.Tensor) -> torch.Tensor:
        """The objective at a position, differentiable in it.

        Parameters
        ----------
        z : torch.Tensor
            Flat unconstrained position, shape ``(D,)``.

        Returns
        -------
        torch.Tensor
            Scalar objective, ``-inf`` outside the support.
        """
        with double_precision():
            value = self._potential.log_density(z)
            if self._jacobian:
                return value
            registry = self._potential.registry
            _, log_dets = registry.to_constrained(registry.unflatten_unconstrained(z))
            correction = sum(
                (item.sum() for item in log_dets.values()),
                start=torch.zeros((), dtype=z.dtype),
            )
            return value - correction

    def log_density(self, z: torch.Tensor) -> torch.Tensor:
        """The objective without a gradient.

        Parameters
        ----------
        z : torch.Tensor
            Position, shape ``(D,)``.

        Returns
        -------
        torch.Tensor
            Scalar objective.
        """
        with torch.no_grad():
            return self(z).detach()

    def value_and_grad(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The objective and its gradient.

        Parameters
        ----------
        z : torch.Tensor
            Position, shape ``(D,)``.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            The scalar objective and its gradient, zero where the objective
            is not finite.
        """
        key = self._potential.graph_key(z)
        if key is not None and fixed_site_values() == {}:
            # Later positions of the key replay the recorded aten calls of
            # this method; a guard that fails, as at a position outside the
            # support, sends the position to the method itself.
            produced = self._graphs.run(
                (key, self._jacobian), self._interpreted_value_and_grad, (z,)
            )
            if produced is not None:
                value, gradient = produced
                return value, gradient
        return self._interpreted_value_and_grad(z)

    def _interpreted_value_and_grad(
        self, z: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The objective and its gradient, by the potential's own path.

        Parameters
        ----------
        z : torch.Tensor
            Position, shape ``(D,)``.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            The scalar objective and its gradient, zero where the objective
            is not finite.
        """
        leaf = z.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            value = self(leaf)
            if not torch.isfinite(value):
                return value.detach(), torch.zeros_like(z)
            (gradient,) = torch.autograd.grad(value, leaf)
        return value.detach(), gradient.detach()


def observed_tensors(values: Mapping[str, object]) -> dict[str, torch.Tensor]:
    """A bound model's data as the tensors a potential reads.

    Parameters
    ----------
    values : Mapping[str, object]
        The data in the tensor executor's layout.

    Returns
    -------
    dict[str, torch.Tensor]
        The same values, typed as tensors.

    Raises
    ------
    TypeError
        If a value is not a tensor.
    """
    observed: dict[str, torch.Tensor] = {}
    for name, value in values.items():
        if not isinstance(value, torch.Tensor):
            raise TypeError(
                f"datum {name!r} is a {type(value).__name__}, and a posterior "
                "potential reads tensors"
            )
        observed[name] = value
    return observed


def program_potential(
    model: MonadicProgram,
    x: torch.Tensor,
    observations: dict[str, torch.Tensor],
    seed: int,
) -> PotentialFn:
    """The Jacobian-corrected log joint of a program's latents.

    The latents are those one recorded run of the program reaches, as for
    `MCMC` and `Pathfinder`.

    Parameters
    ----------
    model : MonadicProgram
        The program.
    x : torch.Tensor
        One-row program input.
    observations : dict[str, torch.Tensor]
        Observed values and data.
    seed : int
        The seed of the recorded run.

    Returns
    -------
    PotentialFn
        The potential over the registry of that run.

    Raises
    ------
    ValueError
        If the input has several rows or the data lie outside their support.
    """
    _require_one_run(x, "program_potential")
    _check_observed_support(model, observations, "program_potential")
    with torch.random.fork_rng(devices=[]), latent_structure_recording():
        torch.random.set_rng_state(stream(seed, -2).get_state())
        recorded = trace(model, x, observations=dict[str, object](observations))
    registry = LatentRegistry.from_trace(model, recorded)
    return PotentialFn(model, registry, x, observations)


def posterior_mode(potential: PotentialFn, settings: ModeSettings) -> PosteriorMode:
    """Maximize a program's log joint over its unconstrained coordinates.

    Parameters
    ----------
    potential : PotentialFn
        The program's Jacobian-corrected log joint.
    settings : ModeSettings
        The search.

    Returns
    -------
    PosteriorMode
        The maximizer and how it was reached.

    Raises
    ------
    ValueError
        If the program has no continuous latent, or the objective or its
        gradient is not finite at the initial point.
    ModeNotFound
        If L-BFGS stops with a gradient entry above the tolerance.
    """
    dimension = potential.registry.total_unconstrained_dim
    if dimension == 0:
        raise ValueError("a posterior mode needs at least one continuous latent")
    objective = _Objective(potential, settings.jacobian)
    if settings.init_radius == 0:
        initial = torch.zeros(dimension, dtype=torch.float64)
    else:
        uniform = torch.rand(
            dimension, generator=stream(settings.seed, 0), dtype=torch.float64
        )
        initial = settings.init_radius * (2.0 * uniform - 1.0)
    # the stopping rules other than the gradient's are set below anything a
    # float64 search resolves, so the search stops at a small gradient, an
    # exhausted budget, or a step that no longer moves the iterate; the
    # gradient is checked against the tolerance whichever it was
    lbfgs = LBFGSSettings(
        history_size=10,
        max_iterations=settings.iterations,
        init_alpha=1e-3,
        tol_obj=_UNREACHABLE,
        tol_rel_obj=_UNREACHABLE,
        tol_grad=settings.tolerance,
        tol_rel_grad=_UNREACHABLE,
        tol_param=_UNREACHABLE,
    )
    path = lbfgs_path(objective, initial, lbfgs)
    best = int(torch.argmax(path.log_densities))
    position = path.positions[best]
    gradient_max = float(path.gradients[best].abs().max())
    if not gradient_max <= settings.tolerance:
        raise ModeNotFound(
            f"the mode search stopped ({path.termination}) after "
            f"{path.num_iterations} iterations with a gradient entry of "
            f"{gradient_max:.3g}, above the tolerance {settings.tolerance:g}; "
            "raise the iteration budget, or check that the posterior has a "
            "finite mode"
        )
    return PosteriorMode(
        position=position,
        log_density=float(path.log_densities[best]),
        gradient_max=gradient_max,
        iterations=path.num_iterations,
        evaluations=path.num_evaluations,
        termination=path.termination,
        jacobian=settings.jacobian,
    )


class LaplaceApproximation(ValueModel):
    """A Gaussian approximation of the posterior of the unconstrained coordinates.

    Parameters
    ----------
    mode : PosteriorMode
        The maximum of the Jacobian-corrected log joint.
    precision_cholesky : torch.Tensor
        The lower Cholesky factor :math:`L` of
        :math:`\\Lambda = -\\nabla^2 \\tilde f(\\hat z) = L L^\\top`, float64.
    log_evidence : float
        :math:`\\tilde f(\\hat z) + \\frac{D}{2}\\log 2\\pi - \\frac12\\log\\det\\Lambda`.
    """

    mode: PosteriorMode = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    precision_cholesky: torch.Tensor = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    log_evidence: float

    @property
    def dimension(self) -> int:
        """The number of unconstrained coordinates ``D``."""
        return int(self.precision_cholesky.shape[0])

    @property
    def covariance(self) -> torch.Tensor:
        """The approximate posterior covariance :math:`\\Lambda^{-1}`, float64."""
        return torch.cholesky_inverse(self.precision_cholesky)

    def sample(self, count: int, generator: torch.Generator) -> torch.Tensor:
        """Draw unconstrained coordinates from the approximation.

        Parameters
        ----------
        count : int
            Number of draws.
        generator : torch.Generator
            The stream they are drawn from.

        Returns
        -------
        torch.Tensor
            Draws :math:`\\hat z + L^{-\\top} \\varepsilon`, float64, shape
            ``(count, D)``.
        """
        noise = torch.randn(
            count, self.dimension, generator=generator, dtype=torch.float64
        )
        offsets = torch.linalg.solve_triangular(
            self.precision_cholesky.mT, noise.mT, upper=True
        ).mT
        return self.mode.position + offsets


def laplace_approximation(
    potential: PotentialFn, mode: PosteriorMode
) -> LaplaceApproximation:
    """Expand a program's unconstrained log joint about its maximum.

    Parameters
    ----------
    potential : PotentialFn
        The program's Jacobian-corrected log joint.
    mode : PosteriorMode
        Its maximum, found with ``jacobian=True``.

    Returns
    -------
    LaplaceApproximation
        The Gaussian and the evidence it implies.

    Raises
    ------
    ValueError
        If the mode was found without the Jacobian, whose maximum is not
        the center of the expansion of the density of the coordinates.
    LaplaceCurvatureError
        If the negative Hessian at the mode is not positive definite or is
        not finite.
    """
    if not mode.jacobian:
        raise ValueError(
            "a Laplace approximation expands the density of the unconstrained "
            "coordinates, whose maximum is found with jacobian=True"
        )
    objective = _Objective(potential, jacobian=True)
    hessian = torch.autograd.functional.hessian(
        objective, mode.position.detach().clone()
    )
    precision = -0.5 * (hessian + hessian.mT)
    if not bool(torch.isfinite(precision).all()):
        raise LaplaceCurvatureError(
            "the Hessian of the log joint at the mode is not finite"
        )
    factor, info = torch.linalg.cholesky_ex(precision)
    if int(info) != 0:
        smallest = float(torch.linalg.eigvalsh(precision)[0])
        raise LaplaceCurvatureError(
            "the negative Hessian of the log joint at the mode is not positive "
            f"definite (smallest eigenvalue {smallest:.3g}), so the posterior "
            "has no Gaussian approximation there"
        )
    dimension = int(precision.shape[0])
    log_det = 2.0 * float(torch.log(torch.diagonal(factor)).sum())
    return LaplaceApproximation(
        mode=mode,
        precision_cholesky=factor,
        log_evidence=mode.log_density
        + 0.5 * dimension * math.log(2.0 * math.pi)
        - 0.5 * log_det,
    )


def constrained_draws_of(
    registry: LatentRegistry, unconstrained: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Map unconstrained draws to constrained site values on one draw axis.

    Parameters
    ----------
    registry : LatentRegistry
        The program's latent registry.
    unconstrained : torch.Tensor
        Draws, shape ``(S, D)``.

    Returns
    -------
    dict[str, torch.Tensor]
        Each site at ``(1, S, *constrained_shape)`` in the default dtype.
    """
    dtype = torch.get_default_dtype()
    constrained, _ = registry.to_constrained(
        registry.unflatten_unconstrained(unconstrained.to(dtype))
    )
    return {name: value.unsqueeze(0) for name, value in constrained.items()}


class ModeDraws(PriorDraws):
    """A posterior mode, held as a single draw of every site.

    The draw is the point estimate, not a sample: summaries of it report
    the mode with zero spread.

    Parameters
    ----------
    samples : Mapping[str, torch.Tensor]
        Each site at the mode, ``(1, 1, *event_shape)``.
    num_samples : int
        One.
    mode : PosteriorMode
        The maximizer and how it was reached.
    """

    mode: PosteriorMode = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)


class LaplaceDraws(PriorDraws):
    """Draws of a Laplace approximation, with its evidence.

    Parameters
    ----------
    samples : Mapping[str, torch.Tensor]
        Constrained draws ``(1, draw, *event_shape)``, independent.
    num_samples : int
        Number of draws.
    approximation : LaplaceApproximation
        The Gaussian the draws come from.
    """

    approximation: LaplaceApproximation = dx.field(
        opaque=True, extras=OPAQUE_BY_IDENTITY
    )


def fit_mode(
    model: MonadicProgram,
    x: torch.Tensor,
    observations: dict[str, torch.Tensor],
    settings: ModeSettings,
) -> ModeDraws:
    """Find a program's posterior mode.

    Parameters
    ----------
    model : MonadicProgram
        The program.
    x : torch.Tensor
        One-row program input.
    observations : dict[str, torch.Tensor]
        Observed values and data.
    settings : ModeSettings
        The search.

    Returns
    -------
    ModeDraws
        The mode as one draw of every site.

    Raises
    ------
    ValueError
        As `program_potential` and `posterior_mode` raise.
    ModeNotFound
        If the search does not converge.
    """
    potential = program_potential(model, x, observations, settings.seed)
    mode = posterior_mode(potential, settings)
    return ModeDraws(
        samples=constrained_draws_of(potential.registry, mode.position.unsqueeze(0)),
        num_samples=1,
        mode=mode,
    )


def fit_laplace(
    model: MonadicProgram,
    x: torch.Tensor,
    observations: dict[str, torch.Tensor],
    settings: ModeSettings,
    draws: int,
) -> LaplaceDraws:
    """Fit a Laplace approximation of a program's posterior and draw from it.

    Parameters
    ----------
    model : MonadicProgram
        The program.
    x : torch.Tensor
        One-row program input.
    observations : dict[str, torch.Tensor]
        Observed values and data.
    settings : ModeSettings
        The search for the mode; its ``jacobian`` must be True.
    draws : int
        Number of independent draws.

    Returns
    -------
    LaplaceDraws
        Draws and the approximation, with its evidence.

    Raises
    ------
    ValueError
        If ``draws`` is not positive or ``settings.jacobian`` is False, or as
        `posterior_mode` raises.
    ModeNotFound
        If the search does not converge.
    LaplaceCurvatureError
        If the curvature at the mode is not positive definite.
    """
    if isinstance(draws, bool) or draws < 1:
        raise ValueError("draws must be a positive integer")
    potential = program_potential(model, x, observations, settings.seed)
    approximation = laplace_approximation(
        potential, posterior_mode(potential, settings)
    )
    unconstrained = approximation.sample(draws, stream(settings.seed, 1))
    return LaplaceDraws(
        samples=constrained_draws_of(potential.registry, unconstrained),
        num_samples=draws,
        approximation=approximation,
    )


__all__ = [
    "double_precision",
    "LaplaceApproximation",
    "LaplaceCurvatureError",
    "LaplaceDraws",
    "ModeDraws",
    "ModeNotFound",
    "ModeSettings",
    "PosteriorMode",
    "constrained_draws_of",
    "fit_laplace",
    "fit_mode",
    "laplace_approximation",
    "observed_tensors",
    "posterior_mode",
    "program_potential",
]
