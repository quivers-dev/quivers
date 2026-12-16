"""Adaptive likelihood-tempered sequential Monte Carlo.

`SMC` moves a population of particles from the prior to the posterior
through the tempered targets

.. math::

    \\pi_\\beta(z) \\propto p(z)\\, L(z)^\\beta, \\qquad
    0 = \\beta_0 < \\beta_1 < \\dots < \\beta_T = 1,

where :math:`p(z)` is the density of the model's latent draws and
explicit prior potentials, and :math:`L(z)` contains its observations and
score steps classified as likelihoods (Del Moral, Doucet, and Jasra 2006,
`doi:10.1111/j.1467-9868.2006.00553.x
<https://doi.org/10.1111/j.1467-9868.2006.00553.x>`_). Each step

1. chooses the next temperature by bisection, as the largest
   :math:`\\beta' \\le 1` at which the conditional effective sample size
   of the incremental weights :math:`L(z_i)^{\\beta' - \\beta}` is at
   least ``target_ess`` times the number of particles (Jasra et al. 2011,
   `doi:10.1111/j.1467-9469.2010.00723.x
   <https://doi.org/10.1111/j.1467-9469.2010.00723.x>`_; Zhou,
   Johansen, and Aston 2016,
   `doi:10.1080/10618600.2015.1060885
   <https://doi.org/10.1080/10618600.2015.1060885>`_);
2. reweights by those increments, adding the log of their weighted mean
   to the log-evidence estimate;
3. resamples by the chosen `ResamplingScheme`;
4. rejuvenates every particle by ``num_mcmc_steps`` transitions of the
   kernel at the new temperature, with the kernel's parameters fixed for
   the whole step: a pilot run on a particle, discarded, tunes them
   after the kernel has seen the population (`MCMCKernel.tune`), and
   every particle then moves under the frozen kernel, so each move
   leaves :math:`\\pi_{\\beta'}` invariant.

The product of the mean incremental weights estimates the normalizing
constant :math:`Z = \\int p(z) L(z)\\, dz`; its logarithm is
`SMCResult.log_evidence`. It is data evidence when the factors define a
normalized prior and sampling model. Arbitrary prior score potentials are
refused by `SMC.run`, because ancestral initialization does not normalize them.
Non-unit likelihood weights instead define a power-target normalizing constant.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Hashable, Mapping
from typing import Literal

import didactic.api as dx
import torch

from quivers._aten_graph import inherits_behaviour
from quivers._positions import rejects_position
from quivers._values import OPAQUE_BY_IDENTITY, ValueModel
from quivers.continuous.morphisms import ContinuousMorphism
from quivers.continuous.programs import MonadicProgram
from quivers.effects.joint_plan import JointPlan, _has_custom_joint
from quivers.effects.subsample import refuse_subsampling
from quivers.inference.mcmc.driver import (
    MCMC,
    _check_gibbs_sites,
    _gibbs_draw,
)
from quivers.inference.mcmc.kernel import (
    KernelState,
    MCMCKernel,
    PotentialFn,
    _check_observed_support,
    _with_generator,
)
from quivers.inference.prior import PriorDraws, _ancestral_program
from quivers.inference.registry import LatentRegistry, _require_one_run
from quivers.inference.trace import trace
from quivers.effects.observation_scoring import observation_scoring


ResamplingScheme = Literal["multinomial", "systematic", "stratified", "residual"]
"""How `SMC` resamples its particles; each draws every particle's
number of copies with expectation ``N`` times its normalized weight
(Douc and Cappé 2005, `doi:10.1109/ISPA.2005.195385
<https://doi.org/10.1109/ISPA.2005.195385>`_):

* ``"multinomial"``: ``N`` independent draws from the weights;
* ``"stratified"``: one uniform draw in each of ``N`` equal strata of
  the cumulative weights;
* ``"systematic"``: one uniform offset shared by the ``N`` strata;
* ``"residual"``: ``floor(N w_i)`` copies of each particle, and the
  remaining copies by multinomial draws from the residual weights."""


def resample(
    weights: torch.Tensor,
    scheme: ResamplingScheme,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Draw ancestor indices for a weighted population.

    Parameters
    ----------
    weights : torch.Tensor
        Non-negative weights, shape ``(N,)``, not all zero; they need not
        be normalized.
    scheme : ResamplingScheme
        The resampling scheme.
    generator : torch.Generator, optional
        The generator every uniform draw comes from.

    Returns
    -------
    torch.Tensor
        ``N`` ancestor indices, ``int64``, in increasing order for the
        stratified, systematic, and residual schemes.

    Raises
    ------
    ValueError
        If the weights are not a non-negative vector with a positive
        finite sum, or the scheme is unknown.
    """
    if weights.dim() != 1 or weights.numel() == 0:
        raise ValueError(
            f"resample: weights must be a non-empty vector, got {tuple(weights.shape)}"
        )
    w = weights.to(torch.float64)
    total = float(w.sum())
    if bool((w < 0).any()) or not math.isfinite(total) or total <= 0.0:
        raise ValueError("resample: weights must be non-negative with a positive sum")
    w = w / total
    n = w.numel()
    if scheme == "multinomial":
        return torch.multinomial(w, n, replacement=True, generator=generator)
    if scheme == "residual":
        copies = torch.floor(n * w).to(torch.int64)
        remaining = n - int(copies.sum())
        base = torch.repeat_interleave(torch.arange(n), copies)
        if remaining == 0:
            return base
        residual = n * w - copies.to(torch.float64)
        extra = torch.multinomial(
            residual / residual.sum(), remaining, replacement=True, generator=generator
        )
        return torch.sort(torch.cat([base, extra])).values
    if scheme == "stratified":
        offsets = torch.rand(n, generator=generator, dtype=torch.float64)
    elif scheme == "systematic":
        offsets = torch.rand((), generator=generator, dtype=torch.float64).expand(n)
    else:
        raise ValueError(f"resample: unknown scheme {scheme!r}")
    points = (torch.arange(n, dtype=torch.float64) + offsets) / n
    cumulative = torch.cumsum(w, 0)
    return torch.searchsorted(cumulative, points, right=True).clamp_max(n - 1)


def _conditional_ess(log_weights: torch.Tensor, increments: torch.Tensor) -> float:
    """The conditional effective sample size of incremental weights,
    as a fraction of the population.

    Parameters
    ----------
    log_weights : torch.Tensor
        Normalized log-weights of the current population, ``(N,)``.
    increments : torch.Tensor
        Log incremental weights, ``(N,)``.

    Returns
    -------
    float
        ``(sum_i W_i w_i)^2 / sum_i W_i w_i^2``, between ``0`` and ``1``;
        ``0`` when every increment is ``-inf``.
    """
    combined = log_weights + increments
    if not bool(torch.isfinite(combined).any()):
        return 0.0
    numerator = 2.0 * torch.logsumexp(combined, 0)
    denominator = torch.logsumexp(log_weights + 2.0 * increments, 0)
    return float(torch.exp(numerator - denominator))


def _require_partitionable_joint(model: MonadicProgram) -> None:
    """Require observable typed factors before decomposing the log joint.

    Parameters
    ----------
    model : MonadicProgram
        Program whose draw and score steps define the complete joint.

    Raises
    ------
    ValueError
        If an opaque joint override has no declared prior/likelihood roles.
    """
    # A program whose sites are read from its runs states each density's
    # role in its traces; an override of another program's joint hides them.
    if _has_custom_joint(model) and model.steps_list_sites:
        raise ValueError(
            "SMC tempering requires the canonical MonadicProgram.log_joint; "
            "an overridden log_joint does not expose prior/likelihood factor roles. "
            "Express additional factors as typed Score steps."
        )


class TemperedPotential(PotentialFn):
    """The potential of a tempered posterior :math:`p(z)\\, L(z)^\\beta`.

    :math:`\\log p(z)` contains the model's latent draw densities,
    explicit score potentials, and the bijectors' log-Jacobian.
    :math:`\\log L(z)` contains observations and scores whose typed role
    is ``"likelihood"``. Registry and conditioned-site identities determine
    which draws remain latent; a clamped observed draw belongs to the likelihood.
    At temperature one the potential is the posterior's, at zero the
    prior's.

    Parameters
    ----------
    model : MonadicProgram
        The model.
    registry : LatentRegistry
        The latent registry.
    x : torch.Tensor
        The one-row input.
    observations : dict[str, torch.Tensor]
        The data.
    temperature : float
        The inverse temperature :math:`\\beta \\in [0, 1]`. Default
        ``1.0``.

    Raises
    ------
    ValueError
        If ``temperature`` is outside ``[0, 1]``, or the input or data
        are refused as by `PotentialFn`, or an opaque joint override
        prevents role decomposition.
    """

    def __init__(
        self,
        model: MonadicProgram,
        registry: LatentRegistry,
        x: torch.Tensor,
        observations: dict[str, torch.Tensor],
        temperature: float = 1.0,
    ) -> None:
        _require_partitionable_joint(model)
        super().__init__(model, registry, x, observations)
        self._temperature = _check_temperature(temperature)
        self._potential_scores = model.potential_sites

    @property
    def temperature(self) -> float:
        """The inverse temperature :math:`\\beta`."""
        return self._temperature

    def at_temperature(self, temperature: float) -> "TemperedPotential":
        """The same potential at another temperature.

        Parameters
        ----------
        temperature : float
            The inverse temperature, in ``[0, 1]``.

        Returns
        -------
        TemperedPotential
            A copy sharing the model, data, conditioning, and evaluation
            counts.

        Raises
        ------
        ValueError
            If ``temperature`` is outside ``[0, 1]``.
        """
        tempered = copy.copy(self)
        tempered._temperature = _check_temperature(temperature)
        return tempered

    def log_prior_and_likelihood(
        self, z: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The two parts of the log joint at a position.

        Parameters
        ----------
        z : torch.Tensor
            Flat unconstrained position, shape ``(D,)``.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            :math:`\\log p(z)` (with the log-Jacobian) and
            :math:`\\log L(z)`, scalars; both ``-inf`` for a position
            outside the model's support, and the likelihood ``-inf``
            where the data are impossible.

        Raises
        ------
        Exception
            Any error the program raises other than one marking the
            position as outside its support.
        """
        _require_partitionable_joint(self._model)
        refuse_subsampling("TemperedPotential")
        self._counts[0] += 1
        minus_inf = torch.tensor(float("-inf"), device=z.device, dtype=z.dtype)
        replayed = (
            self._graph_run(z, False, "parts", self._split_scores)
            if not torch.is_grad_enabled() and z.numel()
            else None
        )
        if replayed is not None:
            log_prior, log_likelihood = replayed
        else:
            try:
                log_prior, log_likelihood = self._parts(z)
            except (ValueError, RuntimeError) as error:
                if not rejects_position(error):
                    raise
                return minus_inf, minus_inf
        if not torch.isfinite(log_prior):
            return minus_inf, minus_inf
        if torch.isnan(log_likelihood):
            return log_prior, minus_inf
        return log_prior, log_likelihood

    def _parts(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The two parts of the log joint at a position, unchecked.

        Parameters
        ----------
        z : torch.Tensor
            Flat unconstrained position, shape ``(D,)``.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            :math:`\\log p(z)` with the log-Jacobian and
            :math:`\\log L(z)`, scalars.

        Raises
        ------
        Exception
            Any error the program raises at the position.
        """
        trace_side, log_det_total = self._trace_side(z)
        densities, _ = self._densities({**trace_side, **self._observations})
        return self._split(z, densities, log_det_total)

    def _split_scores(
        self,
        z: torch.Tensor,
        densities: Mapping[str, torch.Tensor],
        log_p: torch.Tensor,
        log_det_total: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """`_split` as the scores a graph of the two parts returns.

        Parameters
        ----------
        z : torch.Tensor
            The position.
        densities : Mapping[str, torch.Tensor]
            The density of each site and binding by label.
        log_p : torch.Tensor
            The joint of the run, unused: the parts are summed by role.
        log_det_total : torch.Tensor
            The bijectors' log-Jacobian at the position.

        Returns
        -------
        tuple[torch.Tensor, ...]
            :math:`\\log p(z)` and :math:`\\log L(z)`.
        """
        del log_p
        return self._split(z, densities, log_det_total)

    def _split(
        self,
        z: torch.Tensor,
        densities: Mapping[str, torch.Tensor],
        log_det_total: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The prior and likelihood parts of the scores at a position.

        Parameters
        ----------
        z : torch.Tensor
            The position, whose device and dtype the parts take.
        densities : Mapping[str, torch.Tensor]
            The density of each site and binding by label.
        log_det_total : torch.Tensor
            The bijectors' log-Jacobian at the position.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            :math:`\\log p(z)` with the log-Jacobian and
            :math:`\\log L(z)`, scalars.
        """
        latent = set(self._registry.names) | set(self._conditioned)
        log_prior = log_det_total
        log_likelihood = torch.zeros((), device=z.device, dtype=z.dtype)
        for label, density in densities.items():
            base, separator, occurrence = label.rpartition("@")
            score_name = (
                base
                if separator
                and occurrence.isdigit()
                and label not in self._potential_scores
                else label
            )
            if score_name in self._potential_scores or any(
                name in latent for name in label.split(",")
            ):
                log_prior = log_prior + density.sum()
            else:
                log_likelihood = log_likelihood + density.sum()
        return log_prior, log_likelihood

    def _densities(
        self, values: dict[str, torch.Tensor]
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Each binding's density and the joint, as a trace records them.

        Values of a layout the potential has a prepared joint for are
        scored by it; any other values by tracing the program.

        Parameters
        ----------
        values : dict[str, torch.Tensor]
            The latent values and the data.

        Returns
        -------
        tuple[dict[str, torch.Tensor], torch.Tensor]
            The density of each site and binding by label, and the joint.
        """
        plan = self._plans.plan(values)
        if isinstance(plan, JointPlan):
            return plan.evaluate(self._x, values)
        recorded = trace(self._model, self._x, observations=values)
        assert recorded.log_joint is not None
        densities = {label: site.log_prob for label, site in recorded.sites.items()}
        return densities, recorded.log_joint

    def _joint_density(self, z: torch.Tensor) -> torch.Tensor:
        """The tempered log-density :math:`\\log p(z) + \\beta \\log L(z)`.

        Parameters
        ----------
        z : torch.Tensor
            Flat unconstrained position, shape ``(D,)``.

        Returns
        -------
        torch.Tensor
            The scalar, which is not finite at a position of no density.

        Raises
        ------
        ValueError
            If an opaque joint override prevents role decomposition.
        Exception
            Any error the program raises at the position.
        """
        _require_partitionable_joint(self._model)
        log_prior, log_likelihood = self._parts(z)
        return self._tempered(log_prior, log_likelihood)

    def _tempered(
        self, log_prior: torch.Tensor, log_likelihood: torch.Tensor
    ) -> torch.Tensor:
        """The tempered log-density from its two parts.

        Parameters
        ----------
        log_prior : torch.Tensor
            :math:`\\log p(z)` with the log-Jacobian.
        log_likelihood : torch.Tensor
            :math:`\\log L(z)`.

        Returns
        -------
        torch.Tensor
            :math:`\\log p(z) + \\beta \\log L(z)`, the prior alone at
            temperature zero.
        """
        if self._temperature == 0.0:
            return log_prior
        return log_prior + self._temperature * log_likelihood

    def graph_state(self) -> Hashable | None:
        """The temperature, and the sites the likelihood leaves out.

        Returns
        -------
        Hashable | None
            The values the tempered density branches on besides the
            prepared joint's scores; ``None`` for a subclass that replaces
            a method of this class.
        """
        if not inherits_behaviour(type(self), TemperedPotential):
            return None
        return (
            self._temperature,
            frozenset(self._conditioned),
            frozenset(self._potential_scores),
        )

    def _scored(
        self,
        z: torch.Tensor,
        densities: Mapping[str, torch.Tensor],
        log_p: torch.Tensor,
        log_det_total: torch.Tensor,
    ) -> torch.Tensor:
        """The tempered log-density from the prepared joint's scores.

        Parameters
        ----------
        z : torch.Tensor
            The position.
        densities : Mapping[str, torch.Tensor]
            The density of each site and binding by label.
        log_p : torch.Tensor
            The joint of the run, unused: the parts are summed by role.
        log_det_total : torch.Tensor
            The bijectors' log-Jacobian at the position.

        Returns
        -------
        torch.Tensor
            The scalar `_joint_density` computes from the same scores.
        """
        del log_p
        _require_partitionable_joint(self._model)
        return self._tempered(*self._split(z, densities, log_det_total))


def _check_temperature(temperature: float) -> float:
    """Refuse an inverse temperature outside ``[0, 1]``.

    Parameters
    ----------
    temperature : float
        The inverse temperature.

    Returns
    -------
    float
        The temperature.

    Raises
    ------
    ValueError
        If it is outside ``[0, 1]``.
    """
    if not 0.0 <= temperature <= 1.0:
        raise ValueError(
            f"TemperedPotential: temperature must be in [0, 1], got {temperature}"
        )
    return float(temperature)


class SMCResult(ValueModel):
    """The output of an `SMC` run.

    Attributes
    ----------
    samples : dict[str, torch.Tensor]
        The final, equally weighted particles on the constrained support,
        Gibbs sites included: each site at ``(num_particles,
        *constrained_shape)``.
    log_evidence : float
        The log of the evidence estimate
        :math:`\\prod_t \\sum_i W_i^{(t)} L(z_i)^{\\beta_t - \\beta_{t-1}}`,
        for the declared target's normalizing constant. It estimates data
        evidence when the prior and sampling law have that interpretation.
    temperatures : torch.Tensor
        The ladder :math:`\\beta_0 = 0 < \\dots < \\beta_T = 1`, shape
        ``(T + 1,)``.
    ess : torch.Tensor
        The effective sample size, as a fraction of the population, of
        the weights at each temperature before resampling, shape ``(T,)``.
    acceptance : torch.Tensor
        The mean acceptance of the rejuvenation moves at each
        temperature, shape ``(T,)``.
    log_evidence_increments : torch.Tensor
        The log mean incremental weight at each temperature, shape
        ``(T,)``; their sum is ``log_evidence``.
    log_likelihoods : torch.Tensor
        :math:`\\log L` at each final particle, shape ``(num_particles,)``.
    num_evaluations : int
        Potential evaluations over the run.
    """

    samples: dict[str, torch.Tensor] = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    log_evidence: float
    temperatures: torch.Tensor = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    ess: torch.Tensor = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    acceptance: torch.Tensor = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    log_evidence_increments: torch.Tensor = dx.field(
        opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    log_likelihoods: torch.Tensor = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    num_evaluations: int

    @property
    def num_particles(self) -> int:
        """The population size."""
        return int(self.log_likelihoods.shape[0])

    @property
    def num_temperatures(self) -> int:
        """The number of tempering steps ``T``."""
        return int(self.ess.shape[0])


class SMCDraws(PriorDraws):
    """The final particles of an `SMC` run, read as posterior draws.

    The particles are equally weighted after the last resampling, so they
    are held on one draw axis, ``(1, particle, *event_shape)``, like other
    independent draws. They are not a Markov chain and carry no chain
    diagnostics.

    Parameters
    ----------
    samples : Mapping[str, torch.Tensor]
        Each site at ``(1, num_particles, *constrained_shape)``.
    num_samples : int
        The number of particles.
    result : SMCResult
        The run, with its evidence and tempering diagnostics.
    """

    result: SMCResult = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)

    @classmethod
    def of(cls, result: SMCResult) -> SMCDraws:
        """The particles of a run as draws.

        Parameters
        ----------
        result : SMCResult
            The run.

        Returns
        -------
        SMCDraws
            Its particles on one draw axis, and the run.
        """
        return cls(
            samples={
                name: value.unsqueeze(0) for name, value in result.samples.items()
            },
            num_samples=result.num_particles,
            result=result,
        )


class SMC:
    """Adaptive likelihood-tempered sequential Monte Carlo sampler.

    Parameters
    ----------
    kernel : MCMCKernel
        The rejuvenation kernel: any kernel, composites and Gibbs blocks
        included. Its configuration is shared by every particle; it is
        re-tuned at every temperature.
    num_particles : int
        Population size. Default ``1024``.
    num_mcmc_steps : int
        Rejuvenation transitions per particle per temperature. Default
        ``5``.
    target_ess : float
        The conditional effective sample size, as a fraction of the
        population, each temperature step is chosen to keep. Default
        ``0.5``.
    resampling : ResamplingScheme
        The resampling scheme. Default ``"systematic"``.
    num_pilot_steps : int
        Adaptation transitions of the discarded pilot run that tunes the
        kernel at each temperature; ``0`` uses the kernel as tuned to the
        population alone. Default ``50``.
    seed : int, optional
        Seed of the run's generator. A run with the same seed is
        reproducible and leaves Torch's global RNG alone.
    generator : torch.Generator, optional
        Caller-owned CPU generator from which each run draws its seed;
        mutually exclusive with ``seed``.

    Raises
    ------
    ValueError
        If a count is out of range, ``target_ess`` is outside ``(0, 1)``,
        ``resampling`` is unknown, or both ``seed`` and ``generator`` are
        given.
    """

    def __init__(
        self,
        kernel: MCMCKernel,
        num_particles: int = 1024,
        num_mcmc_steps: int = 5,
        target_ess: float = 0.5,
        resampling: ResamplingScheme = "systematic",
        num_pilot_steps: int = 50,
        *,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> None:
        if num_particles < 2:
            raise ValueError(f"SMC: num_particles must be >= 2, got {num_particles}")
        if num_mcmc_steps < 1:
            raise ValueError(f"SMC: num_mcmc_steps must be >= 1, got {num_mcmc_steps}")
        if num_pilot_steps < 0:
            raise ValueError(
                f"SMC: num_pilot_steps must be >= 0, got {num_pilot_steps}"
            )
        if not 0.0 < target_ess < 1.0:
            raise ValueError(f"SMC: target_ess must be in (0, 1), got {target_ess}")
        if resampling not in ("multinomial", "systematic", "stratified", "residual"):
            raise ValueError(f"SMC: unknown resampling scheme {resampling!r}")
        if seed is not None and generator is not None:
            raise ValueError("SMC: seed and generator are mutually exclusive")
        self.kernel = kernel
        self.num_particles = num_particles
        self.num_mcmc_steps = num_mcmc_steps
        self.target_ess = target_ess
        self.resampling: ResamplingScheme = resampling
        self.num_pilot_steps = num_pilot_steps
        self.seed = seed
        self.generator = generator

    def _run_seed(self) -> int:
        """The base seed of one run.

        Returns
        -------
        int
            ``seed``, a draw of ``generator``, or Torch's initial seed,
            read without touching the global RNG.
        """
        if self.generator is not None:
            base = int(
                torch.randint(
                    0, 2**63 - 1, (), dtype=torch.int64, generator=self.generator
                ).item()
            )
        elif self.seed is not None:
            base = self.seed
        else:
            base = torch.initial_seed()
        return base

    @staticmethod
    def _log_evidence_increment(
        log_weights: torch.Tensor, increments: torch.Tensor
    ) -> torch.Tensor:
        """The log of the weighted mean incremental weight.

        Parameters
        ----------
        log_weights : torch.Tensor
            Normalized log-weights, ``(N,)``.
        increments : torch.Tensor
            Log incremental weights, ``(N,)``.

        Returns
        -------
        torch.Tensor
            :math:`\\log \\sum_i W_i w_i`.
        """
        return torch.logsumexp(log_weights + increments, 0)

    def _next_temperature(
        self,
        temperature: float,
        log_weights: torch.Tensor,
        log_likelihoods: torch.Tensor,
    ) -> float:
        """Choose the next temperature by bisection on the conditional ESS.

        Parameters
        ----------
        temperature : float
            The current inverse temperature.
        log_weights : torch.Tensor
            Normalized log-weights, ``(N,)``.
        log_likelihoods : torch.Tensor
            Each particle's :math:`\\log L`, ``(N,)``.

        Returns
        -------
        float
            One if the step to one keeps the target; otherwise the
            largest temperature, to bisection precision, whose
            conditional ESS is at least ``target_ess``.

        Raises
        ------
        RuntimeError
            If no step, however small, keeps the target, because too
            few particles have a finite likelihood.
        """

        def cess(delta: float) -> float:
            return _conditional_ess(log_weights, _increments(log_likelihoods, delta))

        if cess(1.0 - temperature) >= self.target_ess:
            return 1.0
        low, high = 0.0, 1.0 - temperature
        for _ in range(64):
            middle = 0.5 * (low + high)
            if cess(middle) >= self.target_ess:
                low = middle
            else:
                high = middle
        if low <= 0.0 or temperature + low <= temperature:
            raise RuntimeError(
                "SMC: no temperature step keeps the target ESS; fewer than "
                f"{self.target_ess:.0%} of the particles have a finite likelihood"
            )
        return temperature + low

    def run(
        self,
        model: MonadicProgram,
        x: torch.Tensor,
        observations: dict[str, torch.Tensor],
    ) -> SMCResult:
        """Run the sampler from the prior to the posterior.

        Parameters
        ----------
        model : MonadicProgram
            The model.
        x : torch.Tensor
            A one-row input; as for `MCMC.run`, an input of several rows
            is several independent runs, and the sampler targets one.
        observations : dict[str, torch.Tensor]
            Observed-site values and host data.

        Returns
        -------
        SMCResult
            The final particles, the evidence estimate, and the ladder.

        Raises
        ------
        ValueError
            If ``x`` has more than one row, the data are outside their
            support, the kernel's Gibbs sites do not fit the model or are
            host data, which have no prior to draw particles from, a plate
            is subsampled, an explicit prior potential has unknown mass,
            or an opaque joint override prevents role decomposition.
        RuntimeError
            If no temperature step keeps the target ESS.
        """
        host_sites = sorted(self.kernel.host_sites)
        if host_sites:
            raise ValueError(
                f"SMC.run: the kernel's Gibbs sites {host_sites} are host data; "
                "SMC draws every particle from the prior, and the program "
                "declares no prior for them"
            )
        _require_partitionable_joint(model)
        _require_one_run(x, "SMC.run")
        refuse_subsampling("SMC.run")
        prior_program = _ancestral_program(model)
        _check_observed_support(model, observations, "SMC.run")
        base = self._run_seed()
        # The run that fixes the latents draws from a stream of its own
        # derived from the run's seed, so a seeded run records the same
        # latents whatever Torch's global RNG holds, and leaves it as it was.
        recording = MCMC._chain_generator(base, -1)
        with torch.random.fork_rng(devices=[]):
            torch.random.set_rng_state(recording.get_state())
            recorded = trace(model, x, observations=observations)
        gibbs_sites = self.kernel.gibbs_sites
        gibbs_morphisms = _check_gibbs_sites(recorded, gibbs_sites)
        registry = LatentRegistry.from_trace(model, recorded, exclude=gibbs_sites)
        potential = TemperedPotential(model, registry, x, observations, 0.0)
        generator = MCMC._chain_generator(base, 0)
        self.kernel._set_generator(generator)

        positions, gibbs = self._prior_particles(
            prior_program, x, observations, registry, gibbs_sites, generator
        )
        log_likelihoods = self._log_likelihoods(potential, positions, gibbs)
        n = self.num_particles
        log_weights = torch.full((n,), -math.log(n), dtype=torch.float64)
        temperature = 0.0
        temperatures = [0.0]
        ess: list[float] = []
        acceptance: list[float] = []
        increments_log: list[float] = []
        while temperature < 1.0:
            following = self._next_temperature(
                temperature, log_weights, log_likelihoods
            )
            increments = _increments(log_likelihoods, following - temperature)
            increment = self._log_evidence_increment(log_weights, increments)
            increments_log.append(float(increment))
            log_weights = log_weights + increments
            log_weights = log_weights - torch.logsumexp(log_weights, 0)
            ess.append(float(torch.exp(-torch.logsumexp(2.0 * log_weights, 0))) / n)
            ancestors = resample(torch.exp(log_weights), self.resampling, generator)
            positions = positions[ancestors]
            gibbs = [gibbs[int(i)] for i in ancestors]
            log_weights = torch.full((n,), -math.log(n), dtype=torch.float64)
            temperature = following
            temperatures.append(temperature)
            tempered = potential.at_temperature(temperature)
            positions, gibbs, accepted = self._rejuvenate(
                model, x, observations, registry, tempered, positions, gibbs, generator
            )
            acceptance.append(accepted)
            log_likelihoods = self._log_likelihoods(potential, positions, gibbs)

        samples = self._samples(registry, positions, gibbs, gibbs_morphisms)
        return SMCResult(
            samples=samples,
            log_evidence=float(sum(increments_log)),
            temperatures=torch.tensor(temperatures, dtype=torch.float64),
            ess=torch.tensor(ess, dtype=torch.float64),
            acceptance=torch.tensor(acceptance, dtype=torch.float64),
            log_evidence_increments=torch.tensor(increments_log, dtype=torch.float64),
            log_likelihoods=log_likelihoods,
            num_evaluations=potential.num_evaluations,
        )

    def _prior_particles(
        self,
        model: MonadicProgram,
        x: torch.Tensor,
        observations: dict[str, torch.Tensor],
        registry: LatentRegistry,
        gibbs_sites: frozenset[str],
        generator: torch.Generator,
    ) -> tuple[torch.Tensor, list[dict[str, torch.Tensor]]]:
        """Draw the initial population exactly from the prior.

        Each particle is one ancestral run of the model at the data, with
        its latent draws mapped into the registry's flat vector.

        Parameters
        ----------
        model : MonadicProgram
            The model.
        x : torch.Tensor
            The input.
        observations : dict[str, torch.Tensor]
            The data.
        registry : LatentRegistry
            The registry.
        gibbs_sites : frozenset[str]
            Sites held outside the flat vector.
        generator : torch.Generator
            The run's generator.

        Returns
        -------
        tuple[torch.Tensor, list[dict[str, torch.Tensor]]]
            The positions, ``(N, D)``, and each particle's Gibbs values.
        """
        positions: list[torch.Tensor] = []
        gibbs: list[dict[str, torch.Tensor]] = []

        for _ in range(self.num_particles):
            with observation_scoring(False):
                run = _with_generator(
                    generator, lambda: trace(model, x, observations=observations)
                )
            draw = registry.trace_draw(run)
            unconstrained, _ = registry.to_unconstrained(draw)
            positions.append(registry.flatten_unconstrained(unconstrained))
            gibbs.append({name: run.sites[name].value.detach() for name in gibbs_sites})
        return torch.stack(positions), gibbs

    @staticmethod
    def _log_likelihoods(
        potential: TemperedPotential,
        positions: torch.Tensor,
        gibbs: list[dict[str, torch.Tensor]],
    ) -> torch.Tensor:
        """Each particle's :math:`\\log L`.

        Parameters
        ----------
        potential : TemperedPotential
            The potential.
        positions : torch.Tensor
            The positions, ``(N, D)``.
        gibbs : list[dict[str, torch.Tensor]]
            Each particle's Gibbs values.

        Returns
        -------
        torch.Tensor
            The log-likelihoods, ``(N,)``, ``float64``.
        """
        out = torch.empty(positions.shape[0], dtype=torch.float64)
        with torch.no_grad():
            for i in range(positions.shape[0]):
                conditioned = potential.condition(gibbs[i]) if gibbs[i] else potential
                assert isinstance(conditioned, TemperedPotential)
                _, log_likelihood = conditioned.log_prior_and_likelihood(positions[i])
                out[i] = float(log_likelihood)
        return out

    def _rejuvenate(
        self,
        model: MonadicProgram,
        x: torch.Tensor,
        observations: dict[str, torch.Tensor],
        registry: LatentRegistry,
        potential: TemperedPotential,
        positions: torch.Tensor,
        gibbs: list[dict[str, torch.Tensor]],
        generator: torch.Generator,
    ) -> tuple[torch.Tensor, list[dict[str, torch.Tensor]], float]:
        """Tune the kernel at a temperature and move every particle.

        A pilot chain from a randomly chosen particle runs
        ``num_pilot_steps`` adapting transitions after the kernel has
        been tuned to the population (`MCMCKernel.tune`); its moves are
        discarded and its frozen state is installed for every particle,
        which then makes ``num_mcmc_steps`` transitions.

        Parameters
        ----------
        model : MonadicProgram
            The model.
        x : torch.Tensor
            The input.
        observations : dict[str, torch.Tensor]
            The data.
        registry : LatentRegistry
            The registry.
        potential : TemperedPotential
            The potential at the new temperature.
        positions : torch.Tensor
            The resampled positions, ``(N, D)``.
        gibbs : list[dict[str, torch.Tensor]]
            Each particle's Gibbs values.
        generator : torch.Generator
            The run's generator.

        Returns
        -------
        tuple[torch.Tensor, list[dict[str, torch.Tensor]], float]
            The moved positions, the moved Gibbs values, and the mean
            acceptance of the moves.
        """
        kernel = self.kernel
        pilot = int(torch.randint(0, positions.shape[0], (), generator=generator))
        state = kernel.init(registry, model, x, observations, positions[pilot])
        state = state.with_(gibbs_values=dict(gibbs[pilot]))
        kernel.tune(positions)
        if self.num_pilot_steps > 0:
            kernel.start_adaptation(self.num_pilot_steps)
            for _ in range(self.num_pilot_steps):
                state = kernel.step(state, _conditioned(potential, state))
            kernel.stop_adaptation()
        tuned = kernel.state_dict()

        moved = torch.empty_like(positions)
        moved_gibbs: list[dict[str, torch.Tensor]] = []
        accepted = 0.0
        for i in range(positions.shape[0]):
            state = kernel.init(registry, model, x, observations, positions[i])
            kernel.load_state_dict(tuned)
            state = state.with_(gibbs_values=dict(gibbs[i]))
            for _ in range(self.num_mcmc_steps):
                state = kernel.step(state, _conditioned(potential, state))
                accepted += state.stats.get("accepted", 0.0)
            moved[i] = state.position
            moved_gibbs.append(state.gibbs_values)
        return moved, moved_gibbs, accepted / (positions.shape[0] * self.num_mcmc_steps)

    @staticmethod
    def _samples(
        registry: LatentRegistry,
        positions: torch.Tensor,
        gibbs: list[dict[str, torch.Tensor]],
        gibbs_morphisms: dict[str, ContinuousMorphism],
    ) -> dict[str, torch.Tensor]:
        """The final particles on the constrained support.

        Parameters
        ----------
        registry : LatentRegistry
            The registry.
        positions : torch.Tensor
            The positions, ``(N, D)``.
        gibbs : list[dict[str, torch.Tensor]]
            Each particle's Gibbs values.
        gibbs_morphisms : dict[str, ContinuousMorphism]
            Each Gibbs site's distribution.

        Returns
        -------
        dict[str, torch.Tensor]
            Each site at ``(N, *constrained_shape)``.
        """
        constrained, _ = registry.to_constrained(
            registry.unflatten_unconstrained(positions)
        )
        samples = dict(constrained)
        for name, morphism in gibbs_morphisms.items():
            samples[name] = torch.stack(
                [_gibbs_draw(values[name], morphism) for values in gibbs]
            )
        return samples


def _increments(log_likelihoods: torch.Tensor, delta: float) -> torch.Tensor:
    """Log incremental weights ``delta * log L``, with ``-inf`` kept.

    Parameters
    ----------
    log_likelihoods : torch.Tensor
        Each particle's :math:`\\log L`, ``(N,)``.
    delta : float
        The temperature step.

    Returns
    -------
    torch.Tensor
        The log increments; a particle with an impossible likelihood
        gets ``-inf`` for any positive step.
    """
    out = delta * log_likelihoods
    return torch.where(torch.isneginf(log_likelihoods), float("-inf"), out)


def _conditioned(potential: TemperedPotential, state: KernelState) -> PotentialFn:
    """The potential conditioned on a state's Gibbs values.

    Parameters
    ----------
    potential : TemperedPotential
        The potential.
    state : KernelState
        The state.

    Returns
    -------
    PotentialFn
        The conditioned potential, or ``potential`` without Gibbs sites.
    """
    return potential.condition(state.gibbs_values) if state.gibbs_values else potential


__all__ = [
    "SMC",
    "SMCDraws",
    "SMCResult",
    "TemperedPotential",
    "ResamplingScheme",
    "resample",
]
