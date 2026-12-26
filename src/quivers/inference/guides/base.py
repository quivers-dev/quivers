"""Variational guide abstract base.

A `Guide` is a parameterized distribution
:math:`q_\\phi(z \\mid x)` over a model's latent variables. The
ABC fixes a uniform contract:

* `Guide.rsample` returns a dict ``{site_name: tensor}``
  whose per-site shapes match the model's trace-side convention
  (plate latents at ``(|A|, *B.shape)``, scalar latents at
  ``(batch, *B.shape)`` or ``(batch,)`` for scalar event shape).
* `Guide.log_prob` evaluates the variational density of a
  per-site dict run by run and returns a ``(batch,)``-shaped tensor
  whose entry ``b`` is the density of run ``b`` alone (the run-wise
  contract on `Guide.log_prob`).
* `Guide.rsample_strata` returns weighted draws, each a `GuideDraw`
  carrying its own guide log-density, whose weighted average
  estimates expectations under the guide. The variational objectives
  consume this method. A guide whose draws are not reparameterizable
  as a whole (a finite mixture, whose component choice is discrete)
  enumerates its discrete part exactly, and a guide whose density is
  defined only along the path that produced a draw (`AutoDAIS`)
  returns that path's density with the draw.

Every concrete subclass under [`quivers.inference.guides`][quivers.inference.guides] is
constructed against a `quivers.inference.registry.LatentRegistry`,
with no per-guide model walk, and reads site values per run through
`LatentRegistry.unconstrain_runs`. New guides supply the *variational
family's structure* (Normal vs MVN vs flow), not its
introspection.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Hashable, Mapping
from importlib import import_module
from typing import TYPE_CHECKING, ClassVar

import didactic.api as dx
import torch
import torch.nn as nn

from quivers._values import OPAQUE_BY_IDENTITY, ValueModel
from quivers.continuous.programs import MonadicProgram
from quivers.effects.subsample import active_subsets, subsampled_rows
from quivers.inference.registry import LatentRegistry, LatentSite

# A structure-only recording lets laws without draws answer with a placeholder.
from quivers.qiec.host_values import host_observations
from quivers.inference._latent_recording import latent_structure_recording

# Module lookup bypasses the package's same-named function export and
# retains the module while the effects and inference packages initialize.
if TYPE_CHECKING:
    import quivers.inference.trace as _trace
else:
    _trace = import_module("quivers.inference.trace")


class GuideDraw(ValueModel):
    """One weighted draw from a guide, scored by the guide.

    The site tensors, density, and weight compare by identity: two
    draws are equal exactly when they hold the same tensor objects.

    Parameters
    ----------
    sites
        Per-site constrained values, shaped as `Guide.rsample`'s output.
    log_density
        The guide log-density of this draw, shape ``(batch,)``, with
        gradients to the variational parameters through the draw and
        directly. For most guides it is `Guide.log_prob` at ``sites``;
        for `AutoDAIS` it is the extended-space density of the
        trajectory that produced the draw.
    log_weight
        Scalar log-weight :math:`\\log \\omega` of the stratum the draw
        represents; zero for a guide that is not stratified.
    """

    sites: dict[str, torch.Tensor] = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    log_density: torch.Tensor = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    log_weight: torch.Tensor = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)


class Guide(nn.Module, ABC):
    """Abstract variational guide.

    Subclasses MUST implement `rsample` and `log_prob`
    and expose `latent_names`. They MAY override
    `registry` if they construct their registry lazily, but
    the default implementation expects ``self._registry`` to be
    set in ``__init__``.
    """

    _registry: LatentRegistry

    scores_subsampled_rows: ClassVar[bool] = False
    """Whether `log_prob` scores a latent in a subsampled plate at the
    subset's rows, scaled as the model's sites are. A guide whose density
    does not split over a plate's rows leaves it ``False`` and refuses
    such a latent through `check_subsampling`."""

    def check_subsampling(self) -> None:
        """Refuse a latent in a subsampled plate this guide cannot score by rows.

        Under a [`subsample`][quivers.effects.subsample] block the model
        scores a plate's latents at the subset's rows, scaled; the
        guide's density must match, or the objective is not an unbiased
        estimate of the full one. A guide that scores rows declares
        `scores_subsampled_rows`.

        Raises
        ------
        ValueError
            If a subsampled plate holds one of the guide's latents and
            the guide does not score a plate's rows separately.
        """
        subsets = active_subsets()
        if not subsets or self.scores_subsampled_rows:
            return
        plates = self.registry.model.site_plates
        for name in self.registry.names:
            axes = plates.get(name.split("@")[0], ())
            held = sorted(plate for plate, _ in axes if plate in subsets)
            if held:
                raise ValueError(
                    f"{type(self).__name__} cannot score latent {name!r} in the "
                    f"subsampled plate {held[0]!r} at the subset's rows, since "
                    "its density does not split over the plate; use "
                    "AutoNormalGuide, AmortizedGuide or AutoDeltaGuide for the "
                    "plate's latents, or leave the plate unsubsampled"
                )

    @classmethod
    def build_registry(
        cls,
        model: MonadicProgram,
        observed_names: set[str] | frozenset[str],
        *,
        x: torch.Tensor | None = None,
        observations: dict[str, torch.Tensor] | None = None,
    ) -> LatentRegistry:
        """Build the latent registry a guide is constructed against.

        Parameters
        ----------
        model : MonadicProgram
            The model.
        observed_names : set[str] | frozenset[str]
            The names observed, for a registry read off the model's
            steps.
        x : torch.Tensor | None
            A program input. When given, the registry is built from a
            run of the model at ``x`` and ``observations`` with
            `LatentRegistry.from_trace`, so every site the run reaches
            is a latent, every position of a scan included; the run
            draws from a forked stream, leaving Torch's global RNG as it
            was. Required for a program that scans or calls a program
            that draws.
        observations : dict[str, torch.Tensor] | None
            The observed values and host data of that run.

        Returns
        -------
        LatentRegistry
            The registry.
        """
        if x is None:
            return LatentRegistry.from_model(model, observed_names)
        with torch.random.fork_rng(devices=[]), latent_structure_recording():
            recorded = _trace.trace(
                model, x, observations=host_observations(observations)
            )
        return LatentRegistry.from_trace(model, recorded)

    @property
    def registry(self) -> LatentRegistry:
        """The `LatentRegistry` this guide was built
        against."""
        return self._registry

    def observe(self, observations: Mapping[str, torch.Tensor]) -> None:
        """Receive the data of the step about to sample the guide.

        Every objective calls this with its step's observations and host
        data before it draws from the guide, so a guide that reads the
        data (an `AmortizedGuide`) samples the posterior of the data the
        step scores. A guide whose parameters do not depend on the data
        ignores them, as this base implementation does.

        Parameters
        ----------
        observations : Mapping[str, torch.Tensor]
            Observed values and host data.
        """
        del observations

    def graph_state(self) -> Hashable | None:
        """The Python state an SVI step's recorded graph depends on.

        `SVI.step` may record the tensor operations of one step and
        replay them at later steps of the same layouts. The replay holds
        only while every Python value the guide's sampling and scoring
        branch on is unchanged, so a guide that admits replay returns
        those values here; its parameters are read at every replay and
        need no declaration.

        Returns
        -------
        Hashable | None
            ``None``, which keeps every step interpreted, unless a
            subclass declares its state.
        """
        return None

    @abstractmethod
    def rsample(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Reparameterized sample from :math:`q_\\phi(z \\mid x)`.

        Parameters
        ----------
        x : torch.Tensor
            Program input. Shape ``(batch, ...)``. Used only for
            its batch dim and device; the variational parameters
            are stored on the guide itself.

        Returns
        -------
        dict[str, torch.Tensor]
            Per-site constrained samples shaped to match the
            model's trace-side convention.
        """
        ...

    def rsample_strata(self, x: torch.Tensor) -> tuple[GuideDraw, ...]:
        """Weighted reparameterized draws from :math:`q_\\phi(z \\mid x)`.

        Returns one `GuideDraw` per stratum :math:`s`, with log-weight
        :math:`\\log \\omega_s` and a draw :math:`z_s \\sim q_s`, such
        that the strata partition the guide's density,
        :math:`q_\\phi = \\sum_s \\omega_s\\, q_s` with
        :math:`\\sum_s \\omega_s = 1`. Thus
        :math:`\\sum_s \\omega_s f(z_s)` is an unbiased estimate of
        :math:`\\mathbb{E}_{q_\\phi}[f(z)]` for every ``f``, and
        :math:`\\sum_s \\omega_s\\, p(z_s) / q_\\phi(z_s)` is an
        unbiased estimate of :math:`\\int p`. Each draw carries the guide
        log-density the objectives pair it with. Gradients reach the
        variational parameters through the reparameterized draws, the
        densities, and the log-weights.

        The default returns a single draw from `rsample` with log-weight
        zero, scored by `log_prob`. A guide with a discrete choice inside
        its sampler (such as `AutoMixtureGuide`) overrides it to
        enumerate that choice; a guide without a density at arbitrary
        points (such as `AutoDAIS`) overrides it to return the density
        of the path that produced the draw.

        Parameters
        ----------
        x : torch.Tensor
            Program input, as for `rsample`.

        Returns
        -------
        tuple[GuideDraw, ...]
            The ``S`` weighted draws; their log-weights have
            ``logsumexp == 0``.
        """
        sites = self.rsample(x)
        log_density = self.log_prob(x, sites)
        return (
            GuideDraw(
                sites=sites,
                log_density=log_density,
                log_weight=torch.zeros((), device=x.device, dtype=log_density.dtype),
            ),
        )

    @abstractmethod
    def log_prob(
        self,
        x: torch.Tensor,
        sites: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Log density of ``sites`` under :math:`q_\\phi(z \\mid x)`, run by run.

        An input ``x`` of ``B`` rows is ``B`` independent runs of the
        program, and the guide's law :math:`q_\\phi` is a law over the
        latents of one run. The value of each site in ``sites`` either
        has a leading run axis, shape ``(B, *constrained_shape)``, with
        run ``b``'s value at index ``b``, or has shape
        `LatentSite.constrained_shape` and is one value every run
        shares; `LatentSite.align_runs` states the rule, and any other
        shape is refused. Entry ``b`` of the result is
        :math:`\\log q_\\phi(v_b)`, the log density of run ``b``'s
        values :math:`v_b` alone, with the change-of-variables term of
        each site's bijector at :math:`v_b`: it equals the density
        ``log_prob`` gives with a one-row input and run ``b``'s values,
        whatever the other runs hold. A shared value thus enters every
        run's density in full.

        The draws `rsample` returns for the ``B`` runs each follow
        :math:`q_\\phi`, but need not be independent of one another: a
        guide with one joint draw (`AutoMultivariateNormalGuide`, a
        flow, `AutoStructured`, `AutoLaplaceApproximation`) gives every
        run the same draw. `log_prob` scores any values, its own draws
        or not.

        Parameters
        ----------
        x : torch.Tensor
            Program input; its leading axis has one row per run.
        sites : dict[str, torch.Tensor]
            Constrained values of the sites the guide covers, each one
            per run or one the runs share.

        Returns
        -------
        torch.Tensor
            Shape ``(B,)``.
        """
        ...

    def _plate_run_totals(self, site: LatentSite, terms: torch.Tensor) -> torch.Tensor:
        """Add a plate site's per-element density terms within each run.

        Under a [`subsample`][quivers.effects.subsample] block active for
        the site's plate, only the subset's rows add up, times the
        plate's size over the subset's, as the model scores the site;
        otherwise every element does.

        Parameters
        ----------
        site : LatentSite
            A plate site of the guide's registry.
        terms : torch.Tensor
            One term per run and plate element, shape
            ``(runs, plate_index_size)``, the elements in row-major
            order over the plate's axes.

        Returns
        -------
        torch.Tensor
            Shape ``(runs,)``.
        """
        runs = terms.shape[0]
        plate_shape = site.plate_shape or (site.plate_index_size,)
        per_run = terms.reshape(runs, *plate_shape)
        subsets = active_subsets()
        kept = (
            subsampled_rows(
                site.name, self.registry.model.site_plates.get(site.name, ()), subsets
            )
            if subsets
            else None
        )
        if kept is not None:
            rows, factor = kept
            for axis, index in enumerate(rows):
                per_run = per_run.index_select(axis + 1, index.to(per_run.device))
            per_run = factor * per_run
        return per_run.reshape(runs, -1).sum(-1)

    @property
    @abstractmethod
    def latent_names(self) -> list[str]:
        """Names of latent variables this guide covers."""
        ...


_ESCAPE = "\u2024"


def _site_attribute(prefix: str, name: str) -> str:
    """Name the guide attribute of a latent site.

    A module attribute cannot contain a period, and a site of a generated
    or imported computation can. The name is written with a prefix-free
    escape: a period becomes the one-dot leader followed by ``a``, a
    one-dot leader becomes the leader followed by ``b``, and every other
    character is kept, so a name with neither character is unchanged and
    distinct names give distinct attributes.

    Parameters
    ----------
    prefix : str
        The role of the attribute, such as ``loc_``.
    name : str
        The latent site's name.

    Returns
    -------
    str
        The attribute name.
    """
    escaped = name.replace(_ESCAPE, _ESCAPE + "b").replace(".", _ESCAPE + "a")
    return f"{prefix}{escaped}"


__all__ = ["Guide", "GuideDraw"]
