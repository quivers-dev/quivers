r"""Simulation-based inference: approximate Bayesian computation and synthetic likelihood.

These estimators never evaluate the density of the data. They read the
program as a simulator: a draw of the latents :math:`\theta` from the prior,
then a draw of every observed site given them, and compare the simulated
data with the data through *summaries*, report bindings of the program
:math:`s(y)` named by the caller. Each step simulates a whole population at
once: the program runs with one input row per particle and the latents
clamped per row, and the summaries are then read from a second run in which
each simulated observation is clamped at the layout of the data.

Three estimators are provided.

* `ABCRejection` draws :math:`N` parameters from the prior, simulates once
  per draw, and keeps the :math:`K` draws whose summaries are nearest the
  observed ones (Pritchard, Seielstad, Perez-Lezaun and Feldman 1999,
  [doi:10.1093/oxfordjournals.molbev.a026091](https://doi.org/10.1093/oxfordjournals.molbev.a026091)),
  so that the tolerance :math:`\epsilon` is the :math:`K`-th smallest
  distance.
* `ABCSMC` runs the adaptive sequential Monte Carlo sampler of Del Moral,
  Doucet and Jasra (2012,
  [doi:10.1007/s11222-011-9271-y](https://doi.org/10.1007/s11222-011-9271-y))
  with one simulation per particle: each round lowers :math:`\epsilon` to the
  ``alpha`` quantile of the live particles' distances, reweights, resamples
  when the effective sample size falls below half the population, and moves
  every live particle by a Metropolis step whose Gaussian random walk in the
  unconstrained coordinates has twice the particles' weighted covariance
  (Beaumont, Cornuet, Marin and Robert 2009,
  [doi:10.1093/biomet/asp052](https://doi.org/10.1093/biomet/asp052)). It
  stops when the move's acceptance rate falls below ``min_acceptance`` or the
  tolerance reaches its target.
* `SyntheticLikelihood` replaces the likelihood by the Gaussian density of
  the observed summaries under the mean and covariance of :math:`M`
  simulated summaries at :math:`\theta` (Wood 2010,
  [doi:10.1038/nature09319](https://doi.org/10.1038/nature09319)) and samples
  the resulting posterior by pseudo-marginal random-walk Metropolis
  (Price, Drovandi, Lee and Nott 2018,
  [doi:10.1080/10618600.2017.1302882](https://doi.org/10.1080/10618600.2017.1302882)),
  the chains' simulations run together.

The distance between summaries is one of ``euclidean``, ``l1``, ``scaled``
(the Euclidean distance of summaries divided by their median absolute
deviation over the simulated population, re-estimated each round as in
Prangle 2017, [doi:10.1214/16-BA1002](https://doi.org/10.1214/16-BA1002)),
or ``mahalanobis`` (under the population's covariance).
"""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Literal, cast

import didactic.api as dx
import torch

from quivers._values import OPAQUE_BY_IDENTITY, ValueModel
from quivers.continuous.programs import MonadicProgram
from quivers.effects.trace_types import Trace
from quivers.inference.mcmc.driver import MCMCResult
from quivers.inference.mcmc.kernel import _check_observed_support
from quivers.inference.pathfinder import stream
from quivers.inference.prior import PriorDraws
from quivers.inference.registry import LatentRegistry, _require_one_run
from quivers.inference.smc import resample
from quivers.inference.trace import trace
from quivers.qiec._json import JsonValue


type Distance = Literal["euclidean", "l1", "scaled", "mahalanobis"]
"""How simulated summaries are compared with the observed ones."""

DISTANCES: tuple[Distance, ...] = ("euclidean", "l1", "scaled", "mahalanobis")
"""Every distance, in the order the experiment options list them."""


class SimulationRefusal(ValueError):
    """A program or setting the simulation-based estimators cannot use, with a code.

    Parameters
    ----------
    code : str
        The refusal's code.
    message : str
        What is wrong.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code


def parse_summaries(text: str) -> tuple[str, ...]:
    """The report names a comma-separated summary option lists.

    Parameters
    ----------
    text : str
        Names separated by commas, such as ``"mean_y, spread"``.

    Returns
    -------
    tuple[str, ...]
        The names, in order.

    Raises
    ------
    SimulationRefusal
        With code ``sbi-no-summary`` when no name is given, or
        ``sbi-duplicate-summary`` when one is given twice.
    """
    names = tuple(part.strip() for part in text.split(",") if part.strip())
    if not names:
        raise SimulationRefusal(
            "sbi-no-summary",
            "simulation-based inference compares data through summaries: name "
            "the program's report bindings that compute them",
        )
    if len(set(names)) != len(names):
        raise SimulationRefusal(
            "sbi-duplicate-summary", f"the summaries {list(names)} repeat a name"
        )
    return names


class Simulator:
    """A program read as a simulator of its observed sites and their summaries.

    Parameters
    ----------
    model : MonadicProgram
        The program.
    x : torch.Tensor
        One-row program input.
    observations : Mapping[str, torch.Tensor]
        The data: observed values and the program's other inputs.
    summaries : tuple[str, ...]
        The report bindings that summarize the data, in order.

    Raises
    ------
    SimulationRefusal
        ``sbi-no-observation`` when no data value is an observed site, and
        ``sbi-unknown-summary`` when a summary names no report binding.
    ValueError
        If the input has several rows or the data lie outside their support.
    """

    def __init__(
        self,
        model: MonadicProgram,
        x: torch.Tensor,
        observations: Mapping[str, torch.Tensor],
        summaries: tuple[str, ...],
    ) -> None:
        _require_one_run(x, "Simulator")
        _check_observed_support(model, observations, "Simulator")
        self.model = model
        self.x = x
        self.observations = dict(observations)
        self.summaries = summaries
        data: dict[str, object] = dict(observations)
        recorded = trace(model, x, data)
        self.registry = LatentRegistry.from_trace(model, recorded)
        self.observed = tuple(
            label
            for label, site in recorded.sites.items()
            if site.is_observed and label in observations and label not in self.registry
        )
        if not self.observed:
            raise SimulationRefusal(
                "sbi-no-observation",
                "no datum is an observed site of the program, so there is nothing "
                "to simulate",
            )
        self.covariates = {
            name: value
            for name, value in observations.items()
            if name not in self.observed
        }
        for name in summaries:
            site = recorded.sites.get(name)
            if site is None or not site.is_deterministic:
                raise SimulationRefusal(
                    "sbi-unknown-summary",
                    f"summary {name!r} is not a report binding of the program",
                )
        self.observed_summary = self._read(recorded, 1)[0]
        self.simulations = 0

    @property
    def dimension(self) -> int:
        """The number of unconstrained latent coordinates.

        Returns
        -------
        int
            :math:`D`.
        """
        return self.registry.total_unconstrained_dim

    def _read(self, recorded: Trace, runs: int) -> torch.Tensor:
        """The summaries of each run, flattened and concatenated.

        Parameters
        ----------
        recorded : Trace
            A run of the program with ``runs`` input rows.
        runs : int
            The rows.

        Returns
        -------
        torch.Tensor
            Shape ``(runs, d)``.
        """
        parts = []
        for name in self.summaries:
            value = recorded.sites[name].value
            assert isinstance(value, torch.Tensor)
            parts.append(value.reshape(runs, -1))
        return torch.cat(parts, dim=1)

    def _inputs(self, runs: int) -> torch.Tensor:
        return self.x.expand(runs, *self.x.shape[1:])

    def prior(self, runs: int) -> torch.Tensor:
        """Draw latents from the prior.

        Parameters
        ----------
        runs : int
            The number of draws.

        Returns
        -------
        torch.Tensor
            Flat unconstrained draws, shape ``(runs, D)``.
        """
        covariates: dict[str, object] = dict(self.covariates)
        recorded = trace(self.model, self._inputs(runs), covariates)
        values = {}
        for name in self.registry.names:
            value = recorded.sites[name].value
            assert isinstance(value, torch.Tensor)
            shape = self.registry[name].constrained_shape
            values[name] = value.detach().reshape(runs, *shape)
        coordinates = self.registry.unconstrain_runs(values, runs)
        return self.registry.flatten_unconstrained(coordinates.unconstrained)

    def constrained(self, positions: torch.Tensor) -> dict[str, torch.Tensor]:
        """Each latent's value at flat unconstrained positions.

        Parameters
        ----------
        positions : torch.Tensor
            Shape ``(runs, D)``.

        Returns
        -------
        dict[str, torch.Tensor]
            Each site's values, shape ``(runs, *constrained_shape)``.
        """
        values, _ = self.registry.to_constrained(
            self.registry.unflatten_unconstrained(positions)
        )
        return {
            name: value.reshape(
                positions.shape[0], *self.registry[name].constrained_shape
            )
            for name, value in values.items()
        }

    def simulate(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Simulate data once at each position, summarize it, and score the prior.

        The run that simulates the observed sites holds every latent at its
        position, so it also records each latent's log density there; with
        the log Jacobian of the bijectors that is the prior density of the
        unconstrained position, computed by the same run as the simulation.

        Parameters
        ----------
        positions : torch.Tensor
            Flat unconstrained latents, shape ``(runs, D)``.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            The summaries of each simulation, shape ``(runs, d)``, and the
            prior log density of each position with the log Jacobian, shape
            ``(runs,)``.

        Raises
        ------
        SimulationRefusal
            ``sbi-simulation-layout`` when a simulated observation does not
            hold as many values as its datum.
        """
        runs = positions.shape[0]
        inputs = self._inputs(runs)
        constrained, log_jacobians = self.registry.to_constrained(
            self.registry.unflatten_unconstrained(positions)
        )
        latents = {
            name: value.reshape(runs, *self.registry[name].constrained_shape)
            for name, value in constrained.items()
        }
        clamped: dict[str, object] = {**self.covariates, **latents}
        with torch.no_grad():
            simulated = trace(self.model, inputs, clamped)
            log_prior = torch.zeros(runs, dtype=positions.dtype)
            for name in self.registry.names:
                site = simulated.sites[name].log_prob
                assert isinstance(site, torch.Tensor)
                log_prior = log_prior + site.reshape(runs, -1).sum(dim=1).to(
                    positions.dtype
                )
                log_prior = log_prior + log_jacobians[name].reshape(runs, -1).sum(
                    dim=1
                ).to(positions.dtype)
            for name in self.observed:
                value = simulated.sites[name].value
                assert isinstance(value, torch.Tensor)
                layout = tuple(self.observations[name].shape)
                if value.numel() != runs * math.prod(layout):
                    raise SimulationRefusal(
                        "sbi-simulation-layout",
                        f"a simulation of {name!r} holds {value.numel() // runs} "
                        f"values per run against the {math.prod(layout)} of its "
                        "datum",
                    )
                clamped[name] = value.reshape(runs, *layout).to(
                    self.observations[name].dtype
                )
            summarized = trace(self.model, inputs, clamped)
        self.simulations += runs
        return self._read(summarized, runs).to(positions.dtype), log_prior


def distances(
    kind: Distance,
    simulated: torch.Tensor,
    observed: torch.Tensor,
    reference: torch.Tensor,
) -> torch.Tensor:
    """The distance of each simulated summary from the observed one.

    Parameters
    ----------
    kind : Distance
        The distance.
    simulated : torch.Tensor
        Shape ``(runs, d)``.
    observed : torch.Tensor
        Shape ``(d,)``.
    reference : torch.Tensor
        The population whose spread scales the ``scaled`` and
        ``mahalanobis`` distances, shape ``(n, d)``.

    Returns
    -------
    torch.Tensor
        Shape ``(runs,)``.

    Raises
    ------
    SimulationRefusal
        ``sbi-degenerate-summary`` when a summary does not vary over the
        reference population, so it cannot be scaled.
    """
    difference = simulated - observed
    if kind == "euclidean":
        return torch.linalg.vector_norm(difference, dim=1)
    if kind == "l1":
        return difference.abs().sum(dim=1)
    if kind == "scaled":
        # The median of an even count is the mean of the middle two, which
        # torch.quantile computes and torch.median does not.
        median = torch.quantile(reference, 0.5, dim=0)
        spread = torch.quantile((reference - median).abs(), 0.5, dim=0)
        if bool((spread <= 0).any()):
            raise SimulationRefusal(
                "sbi-degenerate-summary",
                "a summary has no spread over the simulated population, so the "
                "scaled distance cannot weigh it",
            )
        return torch.linalg.vector_norm(difference / spread, dim=1)
    covariance = torch.cov(reference.T).reshape(observed.numel(), observed.numel())
    factor, info = torch.linalg.cholesky_ex(covariance)
    if int(info) != 0:
        raise SimulationRefusal(
            "sbi-degenerate-summary",
            "the summaries' covariance over the simulated population is singular, "
            "so the Mahalanobis distance is not defined",
        )
    whitened = torch.linalg.solve_triangular(factor, difference.T, upper=False)
    return torch.linalg.vector_norm(whitened, dim=0)


def synthetic_log_likelihood(
    simulated: torch.Tensor, observed: torch.Tensor
) -> torch.Tensor:
    """The Gaussian synthetic log likelihood of the observed summaries.

    Parameters
    ----------
    simulated : torch.Tensor
        Shape ``(..., M, d)``: ``M`` simulated summaries at each point.
    observed : torch.Tensor
        Shape ``(d,)``.

    Returns
    -------
    torch.Tensor
        :math:`\\log \\mathcal N(s_{\\mathrm{obs}}; \\hat\\mu, \\hat\\Sigma)`
        with the sample mean and the unbiased sample covariance, shape
        ``(...)``; ``-inf`` where the sample covariance is singular, which
        has no density.

    Raises
    ------
    SimulationRefusal
        ``sbi-too-few-simulations`` when ``M`` does not exceed ``d``, so the
        sample covariance is singular at every point.
    """
    count, width = simulated.shape[-2], simulated.shape[-1]
    if count <= width:
        raise SimulationRefusal(
            "sbi-too-few-simulations",
            f"{count} simulations cannot estimate the covariance of {width} "
            "summaries; use more simulations than summaries",
        )
    mean = simulated.mean(dim=-2)
    centered = simulated - mean.unsqueeze(-2)
    covariance = centered.transpose(-1, -2) @ centered / (count - 1)
    factor, info = torch.linalg.cholesky_ex(covariance)
    residual = (observed - mean).unsqueeze(-1)
    whitened = torch.linalg.solve_triangular(factor, residual, upper=False).squeeze(-1)
    log_det = torch.diagonal(factor, dim1=-2, dim2=-1).log().sum(dim=-1)
    value = (
        -0.5 * whitened.square().sum(dim=-1)
        - log_det
        - 0.5 * width * math.log(2.0 * math.pi)
    )
    return torch.where(info == 0, value, torch.full_like(value, -math.inf))


class ABCDraws(PriorDraws):
    """Approximate posterior draws from an ABC sampler, with its diagnostics.

    Parameters
    ----------
    samples : Mapping[str, torch.Tensor]
        Equally weighted draws, shape ``(1, draw, *event_shape)``.
    num_samples : int
        The draws.
    scheme : str
        ``"rejection"`` or ``"smc"``.
    distance : str
        The distance used.
    summaries : tuple[str, ...]
        The summaries compared.
    epsilon : float
        The final tolerance.
    simulations : int
        Simulations run.
    epsilons : torch.Tensor
        The tolerance of each round.
    acceptance : torch.Tensor
        Each round's acceptance rate: the fraction kept by rejection, the
        move's acceptance rate in SMC.
    ess : torch.Tensor
        Each round's effective sample size after reweighting.
    stopped_by : str
        ``"simulations"``, ``"acceptance"``, ``"epsilon"`` or ``"rounds"``.
    """

    scheme: str
    distance: str
    summaries: tuple[str, ...]
    epsilon: float
    simulations: int
    epsilons: torch.Tensor = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    acceptance: torch.Tensor = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    ess: torch.Tensor = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    stopped_by: str

    def diagnostics(self) -> dict[str, JsonValue]:
        """The sampler's diagnostics as JSON values.

        Returns
        -------
        dict[str, JsonValue]
            Scheme, distance, summaries, final tolerance, simulation count,
            stopping reason, and the per-round tolerances, acceptance rates
            and effective sample sizes.
        """
        return {
            "scheme": self.scheme,
            "distance": self.distance,
            "summaries": list(self.summaries),
            "epsilon": self.epsilon,
            "simulations": self.simulations,
            "stopped_by": self.stopped_by,
            "epsilons": [float(v) for v in self.epsilons.tolist()],
            "acceptance": [float(v) for v in self.acceptance.tolist()],
            "ess": [float(v) for v in self.ess.tolist()],
        }


def _samples(simulator: Simulator, positions: torch.Tensor) -> dict[str, torch.Tensor]:
    """Draws at flat positions in the layout of `PriorDraws`.

    Parameters
    ----------
    simulator : Simulator
        The simulator.
    positions : torch.Tensor
        Shape ``(draws, D)``.

    Returns
    -------
    dict[str, torch.Tensor]
        Each site's draws, shape ``(1, draws, *constrained_shape)``.
    """
    return {
        name: value.unsqueeze(0)
        for name, value in simulator.constrained(positions).items()
    }


def _check_distance(distance: str) -> Distance:
    if distance not in DISTANCES:
        raise ValueError(f"distance must be one of {list(DISTANCES)}, not {distance!r}")
    return cast(Distance, distance)


class ABCRejection(ValueModel):
    """Rejection ABC: keep the prior draws whose simulations fall nearest the data.

    Parameters
    ----------
    summaries : tuple[str, ...]
        The report bindings compared.
    distance : str
        One of `DISTANCES`.
    simulations : int
        Prior draws simulated.
    draws : int
        Draws kept, at most ``simulations``.
    batch : int
        Simulations run together.
    seed : int
        The seed.
    """

    summaries: tuple[str, ...]
    distance: str = "scaled"
    simulations: int = 100_000
    draws: int = 1000
    batch: int = 10_000
    seed: int = 0

    @dx.model_validator()
    def _validate(self) -> None:
        """Check the budgets and the distance.

        Raises
        ------
        ValueError
            If a budget is not positive, more draws are kept than simulated,
            or the distance is unknown.
        """
        _check_distance(self.distance)
        for name in ("simulations", "draws", "batch"):
            value = getattr(self, name)
            if isinstance(value, bool) or value < 1:
                raise ValueError(f"ABCRejection: {name} must be a positive integer")
        if self.draws > self.simulations:
            raise ValueError("ABCRejection: draws cannot exceed simulations")

    def run(
        self,
        model: MonadicProgram,
        x: torch.Tensor,
        observations: Mapping[str, torch.Tensor],
    ) -> ABCDraws:
        """Simulate from the prior and keep the nearest draws.

        Parameters
        ----------
        model : MonadicProgram
            The program.
        x : torch.Tensor
            One-row input.
        observations : Mapping[str, torch.Tensor]
            The data.

        Returns
        -------
        ABCDraws
            The kept draws.

        Raises
        ------
        SimulationRefusal
            As `Simulator` and `distances` refuse.
        """
        simulator = Simulator(model, x, observations, self.summaries)
        with torch.random.fork_rng(devices=[]):
            torch.random.set_rng_state(stream(self.seed, 0).get_state())
            positions, summaries = [], []
            remaining = self.simulations
            while remaining:
                size = min(self.batch, remaining)
                drawn = simulator.prior(size)
                positions.append(drawn)
                summaries.append(simulator.simulate(drawn)[0])
                remaining -= size
        position = torch.cat(positions)
        summary = torch.cat(summaries)
        kind = _check_distance(self.distance)
        distance = distances(kind, summary, simulator.observed_summary, summary)
        kept = torch.topk(distance, self.draws, largest=False).indices
        epsilon = float(distance[kept].max())
        return ABCDraws(
            samples=_samples(simulator, position[kept]),
            num_samples=self.draws,
            scheme="rejection",
            distance=self.distance,
            summaries=self.summaries,
            epsilon=epsilon,
            simulations=simulator.simulations,
            epsilons=torch.tensor([epsilon], dtype=torch.float64),
            acceptance=torch.tensor(
                [self.draws / self.simulations], dtype=torch.float64
            ),
            ess=torch.tensor([float(self.draws)], dtype=torch.float64),
            stopped_by="simulations",
        )


class ABCSMC(ValueModel):
    """Adaptive sequential Monte Carlo ABC.

    Parameters
    ----------
    summaries : tuple[str, ...]
        The report bindings compared.
    distance : str
        One of `DISTANCES`; the ``scaled`` and ``mahalanobis`` distances are
        re-estimated from the live population each round.
    particles : int
        The population size, which is the number of draws.
    alpha : float
        The fraction of live particles each round's tolerance keeps, in
        ``(0, 1)``.
    min_acceptance : float
        The move acceptance rate below which the sampler stops.
    epsilon : float
        A target tolerance at which the sampler stops; zero for none.
    rounds : int
        The most rounds.
    seed : int
        The seed.
    """

    summaries: tuple[str, ...]
    distance: str = "scaled"
    particles: int = 1000
    alpha: float = 0.5
    min_acceptance: float = 0.015
    epsilon: float = 0.0
    rounds: int = 100
    seed: int = 0

    @dx.model_validator()
    def _validate(self) -> None:
        """Check the settings.

        Raises
        ------
        ValueError
            If a setting is out of range or the distance unknown.
        """
        _check_distance(self.distance)
        if isinstance(self.particles, bool) or self.particles < 2:
            raise ValueError("ABCSMC: particles must be at least two")
        if not 0 < self.alpha < 1:
            raise ValueError("ABCSMC: alpha must lie in (0, 1)")
        if not 0 <= self.min_acceptance < 1:
            raise ValueError("ABCSMC: min_acceptance must lie in [0, 1)")
        if not (math.isfinite(self.epsilon) and self.epsilon >= 0):
            raise ValueError("ABCSMC: epsilon must be finite and non-negative")
        if isinstance(self.rounds, bool) or self.rounds < 1:
            raise ValueError("ABCSMC: rounds must be a positive integer")

    def run(
        self,
        model: MonadicProgram,
        x: torch.Tensor,
        observations: Mapping[str, torch.Tensor],
    ) -> ABCDraws:
        """Move a population from the prior towards the ABC posterior.

        Parameters
        ----------
        model : MonadicProgram
            The program.
        x : torch.Tensor
            One-row input.
        observations : Mapping[str, torch.Tensor]
            The data.

        Returns
        -------
        ABCDraws
            The final population, resampled to equal weights.

        Raises
        ------
        SimulationRefusal
            As `Simulator` and `distances` refuse.
        """
        simulator = Simulator(model, x, observations, self.summaries)
        kind = _check_distance(self.distance)
        count = self.particles
        observed = simulator.observed_summary
        epsilons: list[float] = []
        acceptance: list[float] = []
        ess_history: list[float] = []
        stopped = "rounds"
        with torch.random.fork_rng(devices=[]):
            torch.random.set_rng_state(stream(self.seed, 0).get_state())
            generator = stream(self.seed, 1)
            position = simulator.prior(count)
            summary, log_prior = simulator.simulate(position)
            weights = torch.full((count,), 1.0 / count, dtype=position.dtype)
            for _ in range(self.rounds):
                live = weights > 0
                reference = summary[live]
                distance = distances(kind, summary, observed, reference)
                epsilon = float(torch.quantile(distance[live], self.alpha))
                final = epsilon <= self.epsilon
                if final:
                    epsilon = self.epsilon
                weights = torch.where(distance <= epsilon, weights, 0.0)
                if float(weights.sum()) <= 0:
                    raise SimulationRefusal(
                        "sbi-empty-population",
                        f"no particle lies within the tolerance {epsilon:g}",
                    )
                weights = weights / weights.sum()
                ess = float(1.0 / weights.square().sum())
                epsilons.append(epsilon)
                ess_history.append(ess)
                if ess < 0.5 * count:
                    ancestors = resample(weights, "systematic", generator)
                    position = position[ancestors]
                    summary = summary[ancestors]
                    log_prior = log_prior[ancestors]
                    weights = torch.full_like(weights, 1.0 / count)
                live = weights > 0
                mean = (weights.unsqueeze(1) * position).sum(dim=0)
                centered = position - mean
                covariance = 2.0 * (weights.unsqueeze(1) * centered).T @ centered
                covariance = covariance / (1.0 - float(weights.square().sum()))
                factor, info = torch.linalg.cholesky_ex(covariance)
                if int(info) != 0:
                    raise SimulationRefusal(
                        "sbi-collapsed-population",
                        "the live particles' covariance is singular, so the "
                        "random walk has no spread; use more particles",
                    )
                noise = torch.randn(
                    count,
                    simulator.dimension,
                    generator=generator,
                    dtype=position.dtype,
                )
                proposed = position + noise @ factor.T
                proposed_summary, proposed_prior = simulator.simulate(proposed)
                proposed_distance = distances(
                    kind, proposed_summary, observed, reference
                )
                uniform = torch.rand(count, generator=generator, dtype=position.dtype)
                accept = (
                    live
                    & (proposed_distance <= epsilon)
                    & (uniform.log() < proposed_prior - log_prior)
                )
                position = torch.where(accept.unsqueeze(1), proposed, position)
                summary = torch.where(accept.unsqueeze(1), proposed_summary, summary)
                log_prior = torch.where(accept, proposed_prior, log_prior)
                rate = float(accept.sum()) / float(live.sum())
                acceptance.append(rate)
                if final:
                    stopped = "epsilon"
                    break
                if rate < self.min_acceptance:
                    stopped = "acceptance"
                    break
            ancestors = resample(weights, "systematic", generator)
        return ABCDraws(
            samples=_samples(simulator, position[ancestors]),
            num_samples=count,
            scheme="smc",
            distance=self.distance,
            summaries=self.summaries,
            epsilon=epsilons[-1],
            simulations=simulator.simulations,
            epsilons=torch.tensor(epsilons, dtype=torch.float64),
            acceptance=torch.tensor(acceptance, dtype=torch.float64),
            ess=torch.tensor(ess_history, dtype=torch.float64),
            stopped_by=stopped,
        )


class SyntheticLikelihood(ValueModel):
    """Pseudo-marginal Metropolis on the Gaussian synthetic likelihood.

    Parameters
    ----------
    summaries : tuple[str, ...]
        The report bindings whose Gaussian approximation is the likelihood.
    simulations : int
        Simulations per likelihood estimate, more than the summaries' width.
    chains : int
        Independent chains, run together.
    warmup : int
        Warmup iterations per chain, during which the random walk's scale
        is adapted towards an acceptance rate of ``target_acceptance`` and
        its covariance is learned from the chains' history.
    draws : int
        Retained iterations per chain.
    target_acceptance : float
        The acceptance rate warmup aims at, in ``(0, 1)``.
    seed : int
        The seed.
    """

    summaries: tuple[str, ...]
    simulations: int = 200
    chains: int = 4
    warmup: int = 1000
    draws: int = 1000
    target_acceptance: float = 0.234
    seed: int = 0

    @dx.model_validator()
    def _validate(self) -> None:
        """Check the budgets.

        Raises
        ------
        ValueError
            If a budget is out of range.
        """
        for name, least in (("simulations", 2), ("chains", 1), ("draws", 1)):
            value = getattr(self, name)
            if isinstance(value, bool) or value < least:
                raise ValueError(
                    f"SyntheticLikelihood: {name} must be at least {least}"
                )
        if isinstance(self.warmup, bool) or self.warmup < 0:
            raise ValueError("SyntheticLikelihood: warmup must be non-negative")
        if not 0 < self.target_acceptance < 1:
            raise ValueError(
                "SyntheticLikelihood: target_acceptance must lie in (0, 1)"
            )

    def _estimate(
        self, simulator: Simulator, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The synthetic log likelihood and the prior at each chain's position.

        Parameters
        ----------
        simulator : Simulator
            The simulator.
        positions : torch.Tensor
            Shape ``(chains, D)``.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            The synthetic log likelihood and the prior log density with the
            log Jacobian, each of shape ``(chains,)``.
        """
        chains = positions.shape[0]
        repeated = positions.repeat_interleave(self.simulations, dim=0)
        summaries, log_prior = simulator.simulate(repeated)
        simulated = summaries.reshape(chains, self.simulations, -1)
        prior = log_prior.reshape(chains, self.simulations)[:, 0]
        return synthetic_log_likelihood(simulated, simulator.observed_summary), prior

    def run(
        self,
        model: MonadicProgram,
        x: torch.Tensor,
        observations: Mapping[str, torch.Tensor],
    ) -> MCMCResult:
        """Sample the synthetic-likelihood posterior.

        Parameters
        ----------
        model : MonadicProgram
            The program.
        x : torch.Tensor
            One-row input.
        observations : Mapping[str, torch.Tensor]
            The data.

        Returns
        -------
        MCMCResult
            Draws with axes ``(chain, draw, *event_shape)``, the log target
            at each, the acceptance rate of each chain, and the synthetic
            log likelihood of each draw as a sample statistic.

        Raises
        ------
        SimulationRefusal
            As `Simulator` and `synthetic_log_likelihood` refuse, or with
            code ``sbi-no-start`` when no chain's start has a finite
            synthetic likelihood.
        """
        simulator = Simulator(model, x, observations, self.summaries)
        chains, dimension = self.chains, simulator.dimension
        with torch.random.fork_rng(devices=[]):
            torch.random.set_rng_state(stream(self.seed, 0).get_state())
            generator = stream(self.seed, 1)
            position = simulator.prior(chains)
            likelihood, prior = self._estimate(simulator, position)
            if not bool(torch.isfinite(likelihood).all()):
                raise SimulationRefusal(
                    "sbi-no-start",
                    "the synthetic likelihood is not finite at a chain's prior "
                    "draw: the simulated summaries do not vary there",
                )
            log_scale = math.log(2.38**2 / max(dimension, 1))
            factor = torch.eye(dimension, dtype=position.dtype)
            history: list[torch.Tensor] = []
            kept_positions: list[torch.Tensor] = []
            kept_targets: list[torch.Tensor] = []
            kept_likelihoods: list[torch.Tensor] = []
            accepted = torch.zeros(chains, dtype=position.dtype)
            for step in range(self.warmup + self.draws):
                noise = torch.randn(
                    chains, dimension, generator=generator, dtype=position.dtype
                )
                proposed = position + math.exp(0.5 * log_scale) * noise @ factor.T
                proposed_likelihood, proposed_prior = self._estimate(
                    simulator, proposed
                )
                log_ratio = proposed_prior + proposed_likelihood - prior - likelihood
                uniform = torch.rand(chains, generator=generator, dtype=position.dtype)
                accept = uniform.log() < log_ratio
                position = torch.where(accept.unsqueeze(1), proposed, position)
                prior = torch.where(accept, proposed_prior, prior)
                likelihood = torch.where(accept, proposed_likelihood, likelihood)
                if step < self.warmup:
                    rate = float(torch.exp(log_ratio.clamp(max=0.0)).mean())
                    log_scale += (rate - self.target_acceptance) / math.sqrt(step + 1)
                    history.append(position)
                    if step + 1 == self.warmup // 2 and step > dimension:
                        pooled = torch.cat(history[len(history) // 2 :])
                        covariance = torch.cov(pooled.T).reshape(dimension, dimension)
                        learned, info = torch.linalg.cholesky_ex(covariance)
                        if int(info) == 0:
                            factor = learned
                else:
                    accepted += accept.to(position.dtype)
                    kept_positions.append(position)
                    kept_targets.append(prior + likelihood)
                    kept_likelihoods.append(likelihood)
        draws = torch.stack(kept_positions, dim=1)
        constrained = simulator.constrained(draws.reshape(-1, dimension))
        samples = {
            name: value.reshape(chains, self.draws, *value.shape[1:])
            for name, value in constrained.items()
        }
        return MCMCResult(
            samples=samples,
            log_densities=torch.stack(kept_targets, dim=1),
            acceptance_rates=accepted / self.draws,
            divergence_counts=torch.zeros(chains, dtype=torch.int64),
            num_warmup=self.warmup,
            num_samples=self.draws,
            sample_stats={
                "synthetic_log_likelihood": torch.stack(kept_likelihoods, dim=1)
            },
        )


__all__ = [
    "ABCDraws",
    "ABCRejection",
    "ABCSMC",
    "DISTANCES",
    "Distance",
    "SimulationRefusal",
    "Simulator",
    "SyntheticLikelihood",
    "distances",
    "parse_summaries",
    "synthetic_log_likelihood",
]
