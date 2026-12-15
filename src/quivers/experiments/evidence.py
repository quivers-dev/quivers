"""The evidence estimators an experiment's ``evidence`` clause can name.

The *evidence* (marginal likelihood) of a program given its data is

.. math::

    p(y) = \\int p(y \\mid \\theta)\\, p(\\theta)\\, d\\theta,

the normalizing constant of its posterior. It is what Bayes factors and
posterior model probabilities compare
([Kass and Raftery (1995)](https://doi.org/10.1080/01621459.1995.10476572)).
Each estimator is declared once, as an `EvidenceEstimator`: its name, its
typed options with their defaults, and how it estimates :math:`\\log p(y)`
from a fit. `register_evidence` adds one.

Three are registered:

* ``laplace``: the Laplace approximation at the mode of the density of the
  unconstrained coordinates ([`laplace_approximation`][quivers.inference.modes.laplace_approximation]).
  A fit by ``infer laplace`` is reused; any other fit computes it.
* ``smc``: the product of the mean incremental weights of likelihood-tempered
  sequential Monte Carlo ([`SMC`][quivers.inference.SMC]), an unbiased
  estimator of :math:`p(y)`. A fit by ``infer smc`` is reused; any other fit
  runs the sampler.
* ``bridge``: bridge sampling from the fit's posterior MCMC draws
  ([`bridge_sampler`][quivers.diagnostics.bridge.bridge_sampler]), refused
  for draws that are not MCMC chains.

Every estimator refuses a program whose joint is not a normalized density
of its sites: one with an explicit score potential, whose mass is unknown,
or with an overridden log joint.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import math

import didactic.api as dx
import numpy as np
import torch

from quivers._values import OPAQUE_BY_IDENTITY, ValueModel
from quivers.diagnostics.bridge import (
    BridgeMethod,
    BridgeRelativeError,
    bridge_sampler,
)
from quivers.effects.batching import batching_obstacles
from quivers.effects.joint_plan import _has_custom_joint
from quivers.experiments.methods import MethodOption, OptionValue
from quivers.inference import MCMCResult
from quivers.inference._prior_projection import _has_potential, project_prior_sites
from quivers.inference.mcmc import NUTSKernel
from quivers.inference.modes import (
    LaplaceDraws,
    ModeSettings,
    laplace_approximation,
    observed_tensors,
    posterior_mode,
    program_potential,
)
from quivers.inference.smc import SMC, SMCDraws
from quivers.modeling.model import ModelFit

type EvidenceValue = float | int | str | bool | None
"""One reported diagnostic of an evidence estimate."""


class EvidenceEstimate(dx.Model):
    """An estimate of a fit's log evidence.

    Parameters
    ----------
    estimator : str
        The estimator's name.
    log_evidence : float
        The estimate of :math:`\\log p(y)`.
    error : float | None
        The estimator's approximate standard error on the log scale, or
        None when it states none (the Laplace approximation is
        deterministic and its error is a bias, not a spread).
    diagnostics : dict[str, EvidenceValue]
        What the estimator reports about its run, by name.
    """

    estimator: str
    log_evidence: float
    error: float | None = None
    diagnostics: dict[str, EvidenceValue] = dx.field(default_factory=dict)


type EvidenceBuilder = Callable[
    [ModelFit, Mapping[str, OptionValue], int], EvidenceEstimate
]
"""Estimates a fit's evidence from the estimator's options and the experiment's seed."""


class EvidenceEstimator(ValueModel):
    """An evidence estimator an experiment can name.

    Parameters
    ----------
    name : str
        Its name in an ``evidence`` clause.
    options : tuple[MethodOption, ...]
        Its options.
    description : str
        What it computes.
    estimate : EvidenceBuilder
        The estimator, compared by identity.
    """

    name: str
    options: tuple[MethodOption, ...] = ()
    description: str = ""
    estimate: EvidenceBuilder = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)


class EvidenceError(ValueError):
    """A fit whose evidence an estimator cannot estimate.

    Parameters
    ----------
    message : str
        The property of the fit or program that the estimator requires.
    """


_ESTIMATORS: dict[str, EvidenceEstimator] = {}


def register_evidence(estimator: EvidenceEstimator) -> None:
    """Make an evidence estimator nameable in ``evidence`` clauses.

    Parameters
    ----------
    estimator : EvidenceEstimator
        The estimator.

    Raises
    ------
    ValueError
        If an estimator of that name exists.
    """
    if estimator.name in _ESTIMATORS:
        raise ValueError(
            f"an evidence estimator {estimator.name!r} is already registered"
        )
    _ESTIMATORS[estimator.name] = estimator


def evidence_estimator(name: str) -> EvidenceEstimator | None:
    """A registered estimator by name.

    Parameters
    ----------
    name : str
        The estimator's name.

    Returns
    -------
    EvidenceEstimator | None
        The estimator, or None.
    """
    return _ESTIMATORS.get(name)


def evidence_estimators() -> tuple[EvidenceEstimator, ...]:
    """Every registered estimator.

    Returns
    -------
    tuple[EvidenceEstimator, ...]
        The estimators, sorted by name.
    """
    return tuple(_ESTIMATORS[name] for name in sorted(_ESTIMATORS))


def require_normalized(fit: ModelFit, estimator: str) -> None:
    """Refuse a program whose joint is not a normalized density of its sites.

    Parameters
    ----------
    fit : ModelFit
        The fit.
    estimator : str
        The estimator, named in the refusal.

    Raises
    ------
    EvidenceError
        If the program overrides its log joint or carries an explicit score
        potential, whose total mass is unknown.
    """
    program = fit.model.require_tensor_program()
    if _has_custom_joint(program):
        raise EvidenceError(
            f"{estimator} evidence requires the program's own log joint; an "
            "overridden log joint has no verifiable normalizing constant"
        )
    if _has_potential(project_prior_sites(program)):
        raise EvidenceError(
            f"{estimator} evidence requires a normalized prior, but the program "
            "scores an explicit potential whose mass is unknown"
        )


def _integer(options: Mapping[str, OptionValue], name: str) -> int:
    value = options[name]
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"option {name} is {value!r}, not an integer")
    return value


def _real(options: Mapping[str, OptionValue], name: str) -> float:
    value = options[name]
    if not isinstance(value, int | float) or isinstance(value, bool):
        raise TypeError(f"option {name} is {value!r}, not a number")
    return float(value)


def _laplace(
    fit: ModelFit, options: Mapping[str, OptionValue], seed: int
) -> EvidenceEstimate:
    """The Laplace evidence: reused from a Laplace fit, computed otherwise.

    Parameters
    ----------
    fit : ModelFit
        The fit.
    options : Mapping[str, OptionValue]
        The mode search's options.
    seed : int
        The seed of the search's initial point.

    Returns
    -------
    EvidenceEstimate
        The estimate, with the mode's log density, the log determinant of
        the curvature, and the dimension.

    Raises
    ------
    EvidenceError
        If the program is not normalized.
    ModeNotFound
        If the mode search does not converge.
    LaplaceCurvatureError
        If the curvature at the mode is not positive definite.
    """
    require_normalized(fit, "laplace")
    posterior = fit.posterior
    if isinstance(posterior, LaplaceDraws):
        approximation = posterior.approximation
        reused = True
    else:
        model = fit.model
        potential = program_potential(
            model.require_tensor_program(),
            model.input,
            observed_tensors(model.tensor_data()),
            seed,
        )
        settings = ModeSettings(
            iterations=_integer(options, "iterations"),
            tolerance=_real(options, "tolerance"),
            init_radius=_real(options, "init_radius"),
            jacobian=True,
            seed=seed,
        )
        approximation = laplace_approximation(
            potential, posterior_mode(potential, settings)
        )
        reused = False
    log_det = 2.0 * float(
        torch.log(torch.diagonal(approximation.precision_cholesky)).sum()
    )
    return EvidenceEstimate(
        estimator="laplace",
        log_evidence=approximation.log_evidence,
        diagnostics={
            "log_density_at_mode": approximation.mode.log_density,
            "log_det_precision": log_det,
            "dimension": approximation.dimension,
            "gradient_max": approximation.mode.gradient_max,
            "reused_fit": reused,
        },
    )


def _smc(
    fit: ModelFit, options: Mapping[str, OptionValue], seed: int
) -> EvidenceEstimate:
    """The tempered SMC evidence: reused from an SMC fit, run otherwise.

    Parameters
    ----------
    fit : ModelFit
        The fit.
    options : Mapping[str, OptionValue]
        The sampler's options and the number of independent runs.
    seed : int
        The seed of the first run; run ``r`` uses ``seed + r``.

    Returns
    -------
    EvidenceEstimate
        With one run, its estimate. With several, the log of the mean of
        their evidence estimates (each unbiased for :math:`p(y)`), and the
        delta-method standard error of that log.

    Raises
    ------
    EvidenceError
        If the program is not normalized.
    ValueError
        If the sampler refuses the program.
    """
    require_normalized(fit, "smc")
    runs = _integer(options, "runs")
    posterior = fit.posterior
    estimates: list[float] = []
    temperatures: list[int] = []
    if isinstance(posterior, SMCDraws) and runs == 1:
        estimates.append(posterior.result.log_evidence)
        temperatures.append(posterior.result.num_temperatures)
        reused = True
    else:
        model = fit.model
        for run in range(runs):
            result = SMC(
                NUTSKernel(),
                num_particles=_integer(options, "particles"),
                num_mcmc_steps=_integer(options, "steps"),
                target_ess=_real(options, "target_ess"),
                num_pilot_steps=_integer(options, "pilot"),
                seed=seed + run,
            ).run(
                model.require_tensor_program(),
                model.input,
                observed_tensors(model.tensor_data()),
            )
            estimates.append(result.log_evidence)
            temperatures.append(result.num_temperatures)
        reused = False
    values = torch.tensor(estimates, dtype=torch.float64)
    log_mean = float(torch.logsumexp(values, 0)) - math.log(len(estimates))
    error: float | None = None
    if len(estimates) > 1:
        # relative spread of the evidence estimates, carried to the log
        ratios = torch.exp(values - log_mean)
        error = float(ratios.std(unbiased=True)) / math.sqrt(len(estimates))
    return EvidenceEstimate(
        estimator="smc",
        log_evidence=log_mean,
        error=error,
        diagnostics={
            "runs": len(estimates),
            "temperatures": max(temperatures),
            "reused_fit": reused,
        },
    )


def _string(options: Mapping[str, OptionValue], name: str) -> str:
    value = options[name]
    if not isinstance(value, str):
        raise TypeError(f"option {name} is {value!r}, not a string")
    return value


def _bridge(
    fit: ModelFit, options: Mapping[str, OptionValue], seed: int
) -> EvidenceEstimate:
    """Bridge sampling from the fit's posterior MCMC draws.

    Parameters
    ----------
    fit : ModelFit
        A fit with posterior MCMC chains.
    options : Mapping[str, OptionValue]
        The proposal, repetitions, and iteration bound.
    seed : int
        The seed of the proposal draws.

    Returns
    -------
    EvidenceEstimate
        The median log evidence over repetitions. Its error is the standard
        deviation of the repetitions' estimates, or, for one ``normal``
        repetition, the approximate coefficient of variation of the
        evidence (the first-order standard error of its log); one ``warp3``
        repetition states none.

    Raises
    ------
    EvidenceError
        If the program is not normalized, the draws are not MCMC chains, or
        a retained draw is not a continuous latent of the potential.
    RuntimeError
        If the fixed-point scheme does not converge.
    """
    require_normalized(fit, "bridge")
    posterior = fit.posterior
    if not isinstance(posterior, MCMCResult):
        raise EvidenceError(
            "bridge evidence requires posterior MCMC draws (infer nuts); "
            "other fits do not record chains of the posterior"
        )
    model = fit.model
    program = model.require_tensor_program()
    data = observed_tensors(model.tensor_data())
    potential = program_potential(program, model.input, data, seed)
    registry = potential.registry
    draws = {name: value for name, value in posterior.samples.items()}
    if set(draws) != set(registry.names):
        raise EvidenceError(
            "bridge evidence requires every latent in the unconstrained "
            f"coordinates; sites {sorted(set(draws) ^ set(registry.names))} are "
            "discrete or outside them"
        )
    unconstrained, _ = registry.to_unconstrained(draws)
    chains = registry.flatten_unconstrained(unconstrained).to(torch.float64)
    batched = not batching_obstacles(program, registry.names, data)

    def log_posterior(points: np.ndarray) -> np.ndarray:
        """The Jacobian-corrected log joint at each row.

        Parameters
        ----------
        points : numpy.ndarray
            Unconstrained points, shape ``(N, D)``.

        Returns
        -------
        numpy.ndarray
            Log densities, shape ``(N,)``.
        """
        rows = torch.from_numpy(np.ascontiguousarray(points)).to(
            torch.get_default_dtype()
        )
        with torch.no_grad():
            if batched:
                return potential.log_density_batch(rows).double().numpy()
            # a step that declares it cannot be evaluated at many positions
            # is evaluated at each in turn
            return np.array(
                [float(potential.log_density(row)) for row in rows], dtype=np.float64
            )

    method: BridgeMethod = (
        "warp3" if _string(options, "method") == "warp3" else "normal"
    )
    result = bridge_sampler(
        log_posterior,
        chains.numpy(),
        method=method,
        repetitions=_integer(options, "repetitions"),
        maxiter=_integer(options, "maxiter"),
        seed=seed,
    )
    error: float | None = None
    if result.repetitions > 1:
        error = float(np.std(result.logml_repetitions, ddof=1))
    elif method == "normal":
        measure = result.error_measures()
        assert isinstance(measure, BridgeRelativeError)
        # the coefficient of variation of the evidence estimate is, to first
        # order, the standard error of its logarithm
        error = measure.cv
    return EvidenceEstimate(
        estimator="bridge",
        log_evidence=result.logml,
        error=error,
        diagnostics={
            "method": method,
            "repetitions": result.repetitions,
            "neff": result.neff,
            "iterations": max(result.niter),
            "nonfinite_posterior": result.nonfinite_posterior,
            "nonfinite_proposal": result.nonfinite_proposal,
        },
    )


_MODE_OPTIONS = (
    MethodOption(
        name="iterations",
        type="int",
        default=1000,
        minimum=1,
        description="the largest number of L-BFGS iterations of the mode search",
    ),
    MethodOption(
        name="tolerance",
        type="float",
        default=1e-6,
        minimum=0.0,
        strict=True,
        description="the mode is accepted when no gradient entry exceeds it",
    ),
    MethodOption(
        name="init_radius",
        type="float",
        default=2.0,
        minimum=0.0,
        description="the initial point is uniform on [-r, r] in every "
        "unconstrained coordinate",
    ),
)

register_evidence(
    EvidenceEstimator(
        name="laplace",
        options=_MODE_OPTIONS,
        description="the Laplace approximation at the mode of the unconstrained "
        "coordinates, with the exact Hessian",
        estimate=_laplace,
    )
)
register_evidence(
    EvidenceEstimator(
        name="smc",
        options=(
            MethodOption(
                name="particles",
                type="int",
                default=1024,
                minimum=2,
                description="the population size",
            ),
            MethodOption(
                name="steps",
                type="int",
                default=5,
                minimum=1,
                description="NUTS rejuvenation transitions per particle per temperature",
            ),
            MethodOption(
                name="target_ess",
                type="float",
                default=0.5,
                minimum=0.0,
                maximum=1.0,
                strict=True,
                description="the effective sample size fraction each temperature "
                "step keeps",
            ),
            MethodOption(
                name="pilot",
                type="int",
                default=50,
                minimum=0,
                description="adaptation transitions of the pilot run at each temperature",
            ),
            MethodOption(
                name="runs",
                type="int",
                default=1,
                minimum=1,
                description="independent runs whose evidence estimates are averaged",
            ),
        ),
        description="the product of the mean incremental weights of "
        "likelihood-tempered sequential Monte Carlo",
        estimate=_smc,
    )
)
register_evidence(
    EvidenceEstimator(
        name="bridge",
        options=(
            MethodOption(
                name="method",
                type="string",
                default="normal",
                choices=("normal", "warp3"),
                description="the proposal: a fitted normal, or the warp-3 "
                "transformation",
            ),
            MethodOption(
                name="repetitions",
                type="int",
                default=1,
                minimum=1,
                description="independent proposal draws, each giving one estimate",
            ),
            MethodOption(
                name="maxiter",
                type="int",
                default=1000,
                minimum=1,
                description="the iteration bound of the fixed-point scheme",
            ),
        ),
        description="bridge sampling from posterior MCMC draws",
        estimate=_bridge,
    )
)


__all__ = [
    "EvidenceBuilder",
    "EvidenceError",
    "EvidenceEstimate",
    "EvidenceEstimator",
    "EvidenceValue",
    "evidence_estimator",
    "evidence_estimators",
    "register_evidence",
    "require_normalized",
]
