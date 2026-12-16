"""Mean-field Normal variational guide.

`AutoNormalGuide` assigns each latent site an independent Normal distribution in
unconstrained space and maps each draw through the site's support bijector.
Plate-latent parameters have shape ``(|A|, d_i)`` and do not acquire the
observed plate's leading batch axis.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from typing import cast
import torch
import torch.distributions as D
import torch.nn as nn
from torch._C._functorch import is_functorch_wrapped_tensor

from quivers._aten_graph import inherits_behaviour
from quivers._positions import rsample_distribution
from quivers.continuous.programs import MonadicProgram
from quivers.inference.guides.base import Guide, GuideDraw, _site_attribute
from quivers.inference.registry import LatentRegistry, LatentSite


_NORMAL_VALUE_VALIDATOR = D.Normal._validate_sample


def _packed_log_probs(
    coordinates: Mapping[str, torch.Tensor], distributions: Mapping[str, D.Normal]
) -> dict[str, torch.Tensor]:
    """Score one CPU run's same-precision Normal coordinates together.

    Compatible stock Normal values share a support check. Incompatible
    validations and failures go through the original site validators.
    Splitting the density preserves the axes for the site reductions.

    Parameters
    ----------
    coordinates : Mapping[str, torch.Tensor]
        Unconstrained values with one leading run axis, by site.
    distributions : Mapping[str, torch.distributions.Normal]
        Normals already checked by their constructors, by site.

    Returns
    -------
    dict[str, torch.Tensor]
        The pointwise log densities at their site's original shapes, or an
        empty mapping when the existing per-site path handles the inputs.
    """
    if len(coordinates) < 2:
        return {}
    values = tuple(coordinates.values())
    normals = tuple(distributions[name] for name in coordinates)
    device, dtype = values[0].device, values[0].dtype
    if device.type != "cpu":
        return {}
    for value, normal in zip(values, normals, strict=True):
        if (
            type(normal) is not D.Normal
            or normal.batch_shape.numel() != value.numel()
            or any(
                t.device != device or t.dtype != dtype
                for t in (value, normal.loc, normal.scale)
            )
        ):
            return {}
    checked = tuple(
        (value, normal)
        for value, normal in zip(values, normals, strict=True)
        if normal._validate_args
    )
    combined_check = len(checked) == len(values) and all(
        type(value) is torch.Tensor
        and value.layout == torch.strided
        and not is_functorch_wrapped_tensor(value)
        and value.ndim >= 2
        and value.shape[0] == 1
        and normal.batch_shape in (value.shape, value.shape[1:])
        and not normal.event_shape
        and normal.support is D.constraints.real
        and getattr(normal._validate_sample, "__func__", None)
        is _NORMAL_VALUE_VALIDATOR
        for value, normal in checked
    )
    if not combined_check:
        for value, normal in checked:
            normal._validate_sample(value)
    points = torch.cat([value.flatten(1) for value in values], dim=1)
    locations = torch.cat([normal.loc.reshape(1, -1) for normal in normals], dim=1)
    scales = torch.cat([normal.scale.reshape(1, -1) for normal in normals], dim=1)
    packed = D.Normal(locations, scales, validate_args=False)
    if combined_check:
        try:
            packed._validate_sample(points)
        except ValueError:
            combined_check = False
        if not combined_check:
            # Raise the original site's error without the packed error as context.
            for value, normal in checked:
                normal._validate_sample(value)
    scores = packed.log_prob(points)
    split = scores.split(tuple(value.numel() for value in values), dim=1)
    return {
        name: score.reshape(value.shape)
        for name, value, score in zip(coordinates, values, split, strict=True)
    }


class AutoNormalGuide(Guide):
    """Mean-field Normal guide with per-site constrained-support
    bijector.

    Parameters
    ----------
    model : MonadicProgram
        Generative model to build a guide for.
    observed_names : set[str]
        Variable names treated as observations (skipped in the
        guide; their values flow through the conditioning data
        dict at trace time).
    x : torch.Tensor | None
        Keyword-only. A program input at which to build the latent
        registry from a run, required for a program that scans or calls
        a program that draws, whose latent sites depend on its input.
    observations : dict[str, torch.Tensor] | None
        Keyword-only. The observed values and host data of that run.
    init_scale : float
        Initial scale (in unconstrained space) of every latent.
        Default ``0.1``; small enough to keep the guide near its
        prior at the start of optimisation.
    initial_values : Mapping[str, torch.Tensor or float] or None
        Optional natural-scale initial centers keyed by latent site. Scalars
        broadcast to a site's shape; arrays must match it. Values must be
        strictly inside the site's support. Other centers remain zero in
        unconstrained space.

    Notes
    -----
    The guide factors over a plate's rows, so under a
    [`subsample`][quivers.effects.subsample] block `log_prob` scores a
    latent in a subsampled plate at the subset's rows, times the same
    factor the model's sites take; every row is still drawn, and the
    rows outside the subset receive no gradient from the step.
    """

    scores_subsampled_rows = True

    def __init__(
        self,
        model: MonadicProgram,
        observed_names: set[str],
        init_scale: float = 0.1,
        *,
        x: torch.Tensor | None = None,
        observations: dict[str, torch.Tensor] | None = None,
        initial_values: Mapping[str, torch.Tensor | float] | None = None,
    ) -> None:
        super().__init__()
        registry = self.build_registry(
            model, observed_names, x=x, observations=observations
        )
        self._initialize_registry(registry, init_scale, initial_values)

    @classmethod
    def from_registry(
        cls,
        registry: LatentRegistry,
        *,
        init_scale: float = 0.1,
        initial_values: Mapping[str, torch.Tensor | float] | None = None,
    ) -> AutoNormalGuide:
        """Initialize parameters against an already checked latent registry.

        Parameters
        ----------
        registry : LatentRegistry
            Existing model, site supports, and declared event geometry.
        init_scale : float
            Initial unconstrained Normal scale, as in the ordinary constructor.
        initial_values : Mapping[str, torch.Tensor or float] or None
            Optional natural-scale parameter centers.

        Returns
        -------
        AutoNormalGuide
            A fresh guide without tracing or sampling the model.
        """
        guide = cls.__new__(cls)
        nn.Module.__init__(guide)
        guide._initialize_registry(registry, init_scale, initial_values)
        return guide

    def _initialize_registry(
        self,
        registry: LatentRegistry,
        init_scale: float,
        initial_values: Mapping[str, torch.Tensor | float] | None,
    ) -> None:
        """Share parameter initialization between checked-registry constructors.

        Parameters
        ----------
        registry : LatentRegistry
            Registry used by every guide operation.
        init_scale : float
            Initial unconstrained Normal scale.
        initial_values : Mapping[str, torch.Tensor or float] or None
            Optional constrained centers, checked by the shared initializer.
        """
        self._registry = registry
        init_log_scale = float(torch.tensor(init_scale).log().item())

        for site in self._registry.sites.values():
            self.register_parameter(
                _site_attribute("loc_", site.name),
                cast(nn.Parameter, nn.Parameter(torch.zeros(site.unconstrained_shape))),
            )
            self.register_parameter(
                _site_attribute("log_scale_", site.name),
                cast(
                    nn.Parameter,
                    nn.Parameter(torch.full(site.unconstrained_shape, init_log_scale)),
                ),
            )
        if initial_values:
            from quivers.inference._initialization import unconstrained_initial_values

            with torch.no_grad():
                for name, value in unconstrained_initial_values(
                    self._registry, initial_values
                ).items():
                    self._loc(name).copy_(value)

    def graph_state(self) -> Hashable | None:
        """The guide's class, registry and training flag.

        Sampling and scoring branch only on the registry's sites and the
        module's mode; the parameters are read at every replay.

        Returns
        -------
        Hashable | None
            The values the guide's methods branch on; ``None`` when a
            subclass replaces one of them, whose state this class cannot
            vouch for.
        """
        if not inherits_behaviour(type(self), AutoNormalGuide):
            return None
        return (type(self), id(self._registry), self.training)

    # ------------------------------------------------------------------
    # Variational parameter access
    # ------------------------------------------------------------------

    def _loc(self, name: str) -> torch.Tensor:
        """Return one site's unconstrained Normal center.

        Parameters
        ----------
        name : str
            Checked latent site name.

        Returns
        -------
        torch.Tensor
            Site parameters retaining the guide's autograd connection.
        """
        return getattr(self, _site_attribute("loc_", name))

    def _log_scale(self, name: str) -> torch.Tensor:
        """Return one site's unconstrained log scale.

        Parameters
        ----------
        name : str
            Checked latent site name.

        Returns
        -------
        torch.Tensor
            Site parameters retaining the guide's autograd connection.
        """
        return getattr(self, _site_attribute("log_scale_", name))

    def _scale(self, name: str) -> torch.Tensor:
        """Return one site's numerically bounded positive Normal scale.

        Parameters
        ----------
        name : str
            Checked latent site name.

        Returns
        -------
        torch.Tensor
            Site parameters retaining the guide's autograd connection.
        """
        return self._log_scale(name).exp().clamp(min=1e-6)

    # ------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------

    def _sampling_normal(self, site: LatentSite, batch: int) -> D.Normal:
        """The checked Normal over a site's unconstrained draw.

        Parameters
        ----------
        site : LatentSite
            Checked support and site geometry.
        batch : int
            Number of execution runs.

        Returns
        -------
        torch.distributions.Normal
            The sampling distribution with its execution run axis, if any.
        """
        loc = self._loc(site.name)
        scale = self._scale(site.name)
        if not site.is_plate:
            loc = loc.unsqueeze(0).expand(batch, *site.unconstrained_shape)
            scale = scale.unsqueeze(0).expand(batch, *site.unconstrained_shape)
        return D.Normal(loc, scale)

    def _sample_site(
        self,
        site: LatentSite,
        batch: int,
        *,
        distribution: D.Normal | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Draw one site's unconstrained and constrained values.

        Parameters
        ----------
        site : LatentSite
            Checked support and declared site geometry.
        batch : int
            Number of execution runs.
        distribution : torch.distributions.Normal | None
            The checked sampling distribution when the same call scores
            the draw.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Unconstrained Normal sample and its constrained image.
        """
        normal = (
            self._sampling_normal(site, batch) if distribution is None else distribution
        )
        z = rsample_distribution(normal)
        v, _ = site.constrain(z)
        return z, v

    def rsample(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Draw a reparameterized mean-field Normal-then-bijector sample.

        Parameters
        ----------
        x : torch.Tensor
            Execution input whose leading axis gives the number of runs.

        Returns
        -------
        dict[str, torch.Tensor]
            Values indexed by checked latent names.
        """
        batch = x.shape[0]
        result: dict[str, torch.Tensor] = {}
        for site in self._registry.sites.values():
            _, v = self._sample_site(site, batch)
            result[site.name] = v
        return result

    def rsample_strata(self, x: torch.Tensor) -> tuple[GuideDraw, ...]:
        """Score a single draw with the Normals that produced it.

        The score follows the support inverse and validates its resulting
        unconstrained value, as an independent scoring call does. Each
        Normal's parameters were checked when sampling, so the score can
        read the same parameters without checking them again.

        Parameters
        ----------
        x : torch.Tensor
            Execution input carrying the leading run axis.

        Returns
        -------
        tuple[GuideDraw, ...]
            One draw and its constrained-space density.
        """
        runs = int(x.shape[0])
        if (
            runs == 0
            or not inherits_behaviour(type(self), AutoNormalGuide)
            or any(
                name in vars(self) for name in ("rsample", "log_prob", "_sample_site")
            )
        ):
            return super().rsample_strata(x)
        sites: dict[str, torch.Tensor] = {}
        distributions: dict[str, D.Normal] = {}
        for site in self._registry.sites.values():
            distribution = self._sampling_normal(site, runs)
            _, sites[site.name] = self._sample_site(
                site, runs, distribution=distribution
            )
            distributions[site.name] = distribution
        log_density = self._score_sites(x, sites, distributions)
        return (
            GuideDraw(
                sites=sites,
                log_density=log_density,
                log_weight=torch.zeros((), device=x.device, dtype=log_density.dtype),
            ),
        )

    # ------------------------------------------------------------------
    # Log-density
    # ------------------------------------------------------------------

    def log_prob(
        self,
        x: torch.Tensor,
        sites: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Pushforward log-density of each run's constrained values.

        Uses the change-of-variables identity, run by run:

            log q(v_b) = log Normal(z_b; loc, scale) + log|det J_{T^{-1}}(v_b)|

        where ``z_b = bijector.inv(v_b)`` is read from
        `LatentRegistry.unconstrain_runs`. A latent in a plate that a
        [`subsample`][quivers.effects.subsample] block is active for is
        scored at the subset's rows, times the plate's size over the
        subset's.

        Parameters
        ----------
        x : torch.Tensor
            Execution input carrying the leading run axis.
        sites : dict[str, torch.Tensor]
            Constrained latent values to score, each one per run or one
            the runs share (`Guide.log_prob`).

        Returns
        -------
        torch.Tensor
            One variational log density per execution run.

        Raises
        ------
        KeyError
            If a latent site is missing from ``sites``.
        ValueError
            If a value is neither one per run nor one the runs share.
        """
        return self._score_sites(x, sites)

    def _score_sites(
        self,
        x: torch.Tensor,
        sites: dict[str, torch.Tensor],
        distributions: Mapping[str, D.Normal] | None = None,
    ) -> torch.Tensor:
        """Score the guide's sites after mapping them to unconstrained space.

        Parameters
        ----------
        x : torch.Tensor
            Execution input carrying the leading run axis.
        sites : dict[str, torch.Tensor]
            The constrained site values.
        distributions : Mapping[str, torch.distributions.Normal] | None
            Normals checked during the draw, when it and the score share
            a call.

        Returns
        -------
        torch.Tensor
            The constrained-space density for each run.

        Raises
        ------
        KeyError
            If a site is missing.
        ValueError
            If a site does not match the run layout or support.
        """
        runs = int(x.shape[0])
        coordinates = self._registry.unconstrain_runs(sites, runs)
        packed = (
            _packed_log_probs(coordinates.unconstrained, distributions)
            if distributions is not None and runs == 1
            else {}
        )
        total = torch.zeros(runs, device=x.device)
        for site in self._registry.sites.values():
            log_q_z = packed.get(site.name)
            if log_q_z is None:
                z = coordinates.unconstrained[site.name]
                normal = (
                    D.Normal(self._loc(site.name), self._scale(site.name))
                    if distributions is None
                    else distributions[site.name]
                )
                log_q_z = normal.log_prob(z)
            terms = log_q_z.sum(-1) + coordinates.log_abs_det[site.name]
            if site.is_plate:
                terms = self._plate_run_totals(site, terms)
            total = total + terms
        return total

    @property
    def latent_names(self) -> list[str]:
        """Return checked latent names in their registry order.

        Returns
        -------
        list[str]
            Site labels, including individual scan occurrences.
        """
        return list(self._registry.names)


__all__ = ["AutoNormalGuide"]
