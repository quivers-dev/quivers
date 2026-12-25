"""Posterior predictive sampling.

Given a trained posterior representation (either a variational
guide or an MCMC chain), `Predictive` samples latents from the
posterior and runs the model forward once per draw, every draw's runs
made at once (`quivers.inference.forward_runs`), to produce posterior
predictive draws of every site.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import TYPE_CHECKING

import torch

from quivers._lazy import lazy_module
from quivers.continuous.programs import GivenValue, MonadicProgram
from quivers.inference._posterior import sample_count
from quivers.effects.interpreter import run_layout
from quivers.inference.forward import forward_runs
from quivers.inference.guides import Guide
from quivers.inference.mcmc.driver import MCMCResult
from quivers.inference.prior import PriorDraws
from quivers.inference.trace import Trace, _replay_trace
from quivers.qiec.host_values import host_observations
from quivers.effects.observation_scoring import observation_scoring

if TYPE_CHECKING:
    from quivers.inference import _likelihood
else:
    _likelihood = lazy_module("quivers.inference._likelihood")


def _require_replayed_sites(
    recorded: Trace, latents: Mapping[str, torch.Tensor]
) -> None:
    """Require retained posterior labels to be reached by the current execution.

    Parameters
    ----------
    recorded : Trace
        Replayed program execution.
    latents : Mapping[str, torch.Tensor]
        One retained joint posterior draw.

    Raises
    ------
    ValueError
        If a retained label is absent from the program's sample sites.
    """
    if stray := sorted(
        set(latents) - recorded.sites.keys() - recorded.occurrences.keys()
    ):
        raise ValueError(
            f"Predictive: the posterior holds draws of {stray}, which "
            "are not sample sites of the model"
        )


def posterior_expectations(
    model: MonadicProgram,
    posterior: Guide | MCMCResult | PriorDraws,
    x: torch.Tensor,
    observations: Mapping[str, torch.Tensor] | None = None,
    *,
    sites: Sequence[str],
    num_samples: int | None = None,
    mc_samples: int | None = None,
    seed: int = 0,
) -> dict[str, torch.Tensor]:
    """Collect native conditional response expectations on retained draw axes.

    Parameters
    ----------
    model : MonadicProgram
        Existing compiled program; no source preparation is performed.
    posterior : Guide or MCMCResult or PriorDraws
        Fitted guide or retained constrained joint draws.
    x : torch.Tensor
        One-run execution input. Multiple independent runs require separate
        requests so their posterior interpretation remains explicit.
    observations : Mapping[str, torch.Tensor] or None
        Covariates and optional response values conditioning the replay.
        Observed densities are not scored. Upstream observed or lexical
        values retain their ordinary conditioning semantics.
    sites : Sequence[str]
        Distinct response names, including optional exact Scan occurrences.
    num_samples : int or None
        Maximum leading draws per recorded chain, or fresh guide draws.
        None retains recorded draws or takes 100 variational draws.
    mc_samples : int or None
        Explicit finite-moment approximation budget when a native analytic
        expectation is unavailable, following the shared response-law policy.
    seed : int
        Isolated posterior and response streams; the caller RNG is restored.

    Returns
    -------
    dict[str, torch.Tensor]
        Conditional native means with chain/draw/native batch/event axes.
        Categorical and ordinal laws return category probabilities. Scan
        occurrences stack in visitation order, as for raw log likelihoods.

    Raises
    ------
    ValueError, TypeError
        If execution/draw axes, selected sites, posterior layout, or response
        moments are invalid. No response-replication average is substituted
        for a native analytic expectation.
    """
    from quivers.inference._posterior import (
        constrained_draws,
        draw_count,
        collect_site_draws,
    )
    from quivers.inference._response import (
        category_vector,
        response_mean,
        response_distribution,
        response_rng,
    )
    from quivers.inference.registry import _require_one_run
    from quivers.qiec import IndexLiteral, tensor_shape

    _require_one_run(x, "posterior_expectations")
    names = tuple(sites)
    if (
        not names
        or len(set(names)) != len(names)
        or any(not isinstance(name, str) or not name for name in names)
    ):
        raise ValueError("expectations require distinct nonempty response-site names")
    if mc_samples is not None:
        sample_count(mc_samples)
    shape = draw_count(posterior, num_samples)
    values = host_observations(observations)
    draws = constrained_draws(posterior, x, num_samples=num_samples, seed=seed)
    declared_shapes = {}
    if model.input_contract is not None:
        for parameter in model.input_contract.parameters:
            if parameter.name not in names:
                continue
            split = tensor_shape(parameter.type)
            dimensions = () if split is None else split[1]
            if all(
                isinstance(dimension, IndexLiteral) and isinstance(dimension.value, int)
                for dimension in dimensions
            ):
                declared_shapes[parameter.name] = tuple(
                    dimension.value for dimension in dimensions
                )
    category_axes: dict[str, int] = {}

    def expectations() -> Iterator[dict[str, torch.Tensor]]:
        """Read each selected conditional law once per joint posterior draw.

        Yields
        ------
        dict[str, torch.Tensor]
            Response expectations on their unchanged native batch/event axes.

        Raises
        ------
        TypeError
            If a selected response is unavailable or exposes no native law.
        """
        with (
            torch.no_grad(),
            observation_scoring(False),
            response_rng(seed + 1, (x, *values.values(), *draws.values())),
        ):
            for chain in range(shape[0]):
                for draw in range(shape[1]):
                    latents = {
                        name: value[chain, draw] for name, value in draws.items()
                    }
                    recorded = _replay_trace(model, x, values, latents)
                    _require_replayed_sites(recorded, latents)
                    grouped = _likelihood.observation_sites(recorded, set(names))
                    if missing := set(names) - set(grouped):
                        raise TypeError(
                            f"response sites {sorted(missing)} expose no native conditional distribution"
                        )
                    result = {}
                    for name, occurrences in grouped.items():
                        moments = []
                        for site in occurrences:
                            distribution = response_distribution(recorded, site.name)
                            probabilities = category_vector(distribution)
                            if probabilities is None:
                                mean = response_mean(distribution, mc_samples)
                                categories = 0
                            else:
                                mean = probabilities
                                categories = int(mean.shape[-1])
                            if category_axes.setdefault(name, categories) != categories:
                                raise TypeError(
                                    f"response {name!r} changes its native category axis between draws"
                                )
                            moments.append(mean)
                        result[name] = _likelihood._stack_response_occurrences(
                            recorded, name, moments
                        )
                    yield result

    output = collect_site_draws(expectations(), shape)
    for name, dimensions in declared_shapes.items():
        if name in output:
            categories = (category_axes[name],) if category_axes[name] else ()
            # Presentation follows the checked input contract; an extra
            # probability axis comes only from the native categorical law.
            output[name] = output[name].reshape(*shape, *dimensions, *categories)
    return output


class Predictive:
    """Posterior predictive sampler.

    Accepts either a trained `Guide` (variational
    posterior), an `MCMCResult` (Monte Carlo posterior), or independent
    `PriorDraws` from the retained prior law.
    Variational case: draws ``num_samples`` fresh guide samples.
    MCMC case: uses the recorded posterior draws (up to
    ``num_samples`` if specified).

    Every draw is made in one forward run mapped over draws and rows
    (`quivers.inference.forward_runs`). Each site thus takes all of its
    draws from the stream at once, in site order: the same seed and
    the same ``num_samples`` reproduce the draws exactly, and a run of
    more draws does not extend a run of fewer.

    An input of ``B`` rows is ``B`` independent runs of the model.
    A guide's `Guide.rsample` gives each run its own draw of a site
    that is not plated, ``(batch, *constrained_shape)``, and one draw
    of a plated site that every run shares. An MCMC draw, at
    `LatentSite.constrained_shape`, is one value every run shares.

    Parameters
    ----------
    model : MonadicProgram
        Generative model.
    posterior : Guide or MCMCResult or PriorDraws
        Trained posterior representation.
    num_samples : int, optional
        Number of predictive draws. Defaults to ``100`` for guides
        and ``num_chains * num_samples`` for MCMC results (use all
        recorded posterior draws). If supplied as an explicit
        integer for an MCMC result it is capped at the available
        draw count.

    Raises
    ------
    TypeError
        If ``posterior`` is not a supported guide or recorded draw container.
    ValueError
        If ``num_samples`` is not a positive integer, or the posterior
        has no retained draws.
    """

    def __init__(
        self,
        model: MonadicProgram,
        posterior: Guide | MCMCResult | PriorDraws,
        num_samples: int | None = None,
    ) -> None:
        if not isinstance(posterior, (Guide, MCMCResult, PriorDraws)):
            raise TypeError(
                f"Predictive: draws must be Guide or MCMCResult or PriorDraws; "
                f"got {type(posterior).__name__}"
            )
        self.model = model
        self.posterior = posterior
        self.num_samples = sample_count(
            num_samples,
            available=(
                posterior.num_chains * posterior.num_samples
                if isinstance(posterior, (MCMCResult, PriorDraws))
                else None
            ),
        )

    @torch.no_grad()
    def __call__(
        self,
        x: torch.Tensor,
        observations: Mapping[str, GivenValue] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Draw posterior predictive samples.

        Parameters
        ----------
        x : torch.Tensor
            Program input. Shape ``(batch, ...)``.
        observations : Mapping[str, GivenValue] or None
            Additional observed data to condition on.

        Returns
        -------
        dict[str, torch.Tensor]
            One key per site, holding the stacked trace values:
            ``(num_samples, batch, *shape)`` for a site that is not
            plated, and for a plated site ``(num_samples, *shape)`` for
            one run and ``(num_samples, batch, *shape)`` for ``batch >
            1`` runs. Guide and MCMC posteriors produce the same shapes.

        Raises
        ------
        ValueError
            If an `MCMCResult` holds draws of a name that is not a
            sample site of the model, or the input has no row axis.
        """
        observations = observations if observations is not None else {}
        if x.dim() == 0:
            raise ValueError("Predictive reads one run per row of the input")
        rows = int(x.shape[0])
        count = self.num_samples
        latents = self._latents_by_run(x, rows)
        # Every predictive draw is ``rows`` runs, the draws one after
        # another along the run axis; a value given one per row is read by
        # each draw's runs, a shared value by every run.
        values, per_row = run_layout(self.model, observations, rows)
        given = {
            name: value.repeat(count, *([1] * (value.dim() - 1)))
            if per_row[name] and isinstance(value, torch.Tensor)
            else value
            for name, value in values.items()
        }
        inputs = x.repeat(count, *([1] * (x.dim() - 1)))
        ran = forward_runs(self.model, inputs, {**latents, **given})
        if stray := sorted(set(latents) - set(ran.sites)):
            raise ValueError(
                f"Predictive: the posterior holds draws of {stray}, which "
                "are not sample sites of the model"
            )
        return {
            name: self._by_draw(value, rows, ran.run_axes[name])
            for name, value in ran.sites.items()
        }

    def _latents_by_run(self, x: torch.Tensor, rows: int) -> dict[str, torch.Tensor]:
        """Each predictive draw's latents, laid out one per run.

        Parameters
        ----------
        x : torch.Tensor
            The input of one draw, ``rows`` runs.
        rows : int
            The runs of one draw.

        Returns
        -------
        dict[str, torch.Tensor]
            Each latent's value in every run of every draw, the draws one
            after another along a leading axis of length
            ``num_samples * rows``.
        """
        count = self.num_samples
        if isinstance(self.posterior, Guide):
            draws = [self.posterior.rsample(x) for _ in range(count)]
            registry = self.posterior.registry
            latents: dict[str, torch.Tensor] = {}
            for name in draws[0]:
                stacked = torch.stack([draw[name] for draw in draws])
                if registry[name].is_plate:
                    # A plated draw is one value every run of a draw shares.
                    latents[name] = stacked.repeat_interleave(rows, dim=0)
                else:
                    latents[name] = stacked.reshape(count * rows, *stacked.shape[2:])
            return latents
        samples = self.posterior.samples
        chains = self.posterior.num_chains
        recorded = self.posterior.num_samples
        # Random selection without replacement (when num_samples equals
        # the total, this is a permutation).
        chosen = torch.randperm(chains * recorded)[:count]
        return {
            name: draws.reshape(chains * recorded, *draws.shape[2:])[
                chosen
            ].repeat_interleave(rows, dim=0)
            for name, draws in samples.items()
        }

    def _by_draw(self, value: torch.Tensor, rows: int, carried: bool) -> torch.Tensor:
        """A site's values laid out by predictive draw.

        Parameters
        ----------
        value : torch.Tensor
            The site's value in every run, ``(num_samples * rows, ...)``.
        rows : int
            The runs of one draw.
        carried : bool
            Whether one run's value leads with the run axis of length one.

        Returns
        -------
        torch.Tensor
            ``(num_samples, rows, ...)``, as a trace of ``rows`` runs holds
            a draw; for one run, ``(num_samples, 1, ...)`` for a value that
            leads with the run axis and ``(num_samples, ...)`` otherwise.
        """
        if rows == 1 and not carried:
            return value
        return value.reshape(self.num_samples, rows, *value.shape[1:])


__all__ = ["Predictive", "posterior_expectations"]
