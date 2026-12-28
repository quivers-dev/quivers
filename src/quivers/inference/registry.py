"""Latent-site registry: the canonical introspection surface that
every variational guide and MCMC kernel consumes.

A `LatentRegistry` is built once from a
[`quivers.continuous.programs.MonadicProgram`][quivers.continuous.programs.MonadicProgram] and a set of
observed site names. It walks the model's ``steps`` linear IR
exactly once, classifies each latent into "plate" vs "scalar",
records the prior support and per-site dimensionality, builds the
matching `torch.distributions.transforms.Transform` via
`torch.distributions.constraint_registry.biject_to`, and
caches a *fused* flatten / unflatten pipeline so a single
unconstrained vector can be turned into a fully constrained site
dict (and back) in one pass.

The registry is the only place in the inference layer that knows
about [`PlateDraw`][quivers.continuous.PlateDraw], the layout
of ``MonadicProgram.steps``, or the per-site
constraint-to-bijector mapping. Every downstream component
([`Guide`][quivers.inference.guides.Guide],
[`MCMCKernel`][quivers.inference.mcmc.MCMCKernel], the
flow-based / structured / mixture guides) receives a fully
populated registry and operates against its flat-vector and
per-site dict APIs.

Categorical interpretation
==========================

Each latent site corresponds to a draw in the model's Kleisli
arrow ``Γ → 𝒢(τ)``. The site's prior is a parameterized family
``F : Θ → 𝒢(B)`` with a support constraint
``C ⊆ B``. The bijector ``T : ℝ^d → C`` is the
`biject_to` lift of ``C``; its log-determinant gives the
change-of-variables term in any pushforward density.

For a plate ``v : A → B`` the latent lives in ``C^|A|``; the
registry handles the leading plate axis (size ``|A|``) separately
from the trailing event axis (the support dimension), and the
unconstrained flat vector concatenates plate × event across every
site in declaration order.
"""

from __future__ import annotations

import math
from typing import Protocol, cast, runtime_checkable

import didactic.api as dx
import torch
from torch.distributions import constraints as _constraints
from torch.distributions.constraint_registry import biject_to
from torch.distributions.transforms import Transform

from quivers._values import OPAQUE_BY_IDENTITY, ValueModel
from quivers.continuous._matrix import PositiveDefiniteTransform
from quivers.effects.subsample import refuse_subsampling
from quivers.continuous.plate import PlateDraw
from quivers.continuous.morphisms import (
    AnySpace,
    ContinuousMorphism,
    MarginalizedFactor,
)
from quivers.continuous.program_steps import Call, Draw, Let, Observe, Scan, Score
from quivers.continuous.programs import MonadicProgram
from quivers.continuous.spaces import ContinuousSpace, OpenSimplex
from quivers.effects.trace_types import Trace


@runtime_checkable
class ReducedSupport(Protocol):
    """A support that counts its own free coordinates.

    A linear subspace has fewer free coordinates than its constrained
    vector; a complex vector has two per entry, its real and imaginary
    parts; a Hermitian matrix of order ``p`` has ``p * p``.
    """

    def unconstrained_dim(self, constrained_dim: int) -> int:
        """Count the free coordinates of a constrained vector.

        Parameters
        ----------
        constrained_dim : int
            Length of the constrained vector.

        Returns
        -------
        int
            Number of free coordinates.
        """
        ...


def _unconstrained_event_dim(
    support: _constraints.Constraint, constrained_dim: int
) -> int:
    """Return the unconstrained-space event dimension matching a
    ``constrained_dim``-sized support.

    The two cases that change dim:

    * `torch.distributions.constraints.simplex`: the
      stick-breaking bijector maps :math:`(d-1)`-dimensional
      unconstrained space onto the :math:`(d-1)`-simplex embedded
      in :math:`\\mathbb{R}^d`.
    * `torch.distributions.constraints.corr_cholesky`: the
      correlation-Cholesky bijector maps :math:`d(d-1)/2` real
      coordinates onto the lower-triangular Cholesky factor of a
      :math:`d \\times d` correlation matrix.

    Every other supported constraint is dim-preserving (the
    bijector is `torch.distributions.transforms.AffineTransform`,
    `SigmoidTransform`, `ExpTransform`, or a composition
    thereof).
    """
    # A support that maps fewer free coordinates onto a linear subspace (the
    # component-centered intrinsic CAR support) reports its own dimension.
    if isinstance(support, ReducedSupport):
        return support.unconstrained_dim(constrained_dim)
    if support is _constraints.simplex:
        return constrained_dim - 1
    if support is _constraints.corr_cholesky:
        return constrained_dim * (constrained_dim - 1) // 2
    if support is _constraints.positive_definite:
        return constrained_dim * (constrained_dim + 1) // 2
    return constrained_dim


def _site_bijector(support: _constraints.Constraint, constrained_dim: int) -> Transform:
    """The bijector from a site's unconstrained space onto its support.

    Parameters
    ----------
    support : torch.distributions.constraints.Constraint
        The site's support.
    constrained_dim : int
        The site's event dimension on the constrained side: the matrix
        size of a positive-definite site.

    Returns
    -------
    torch.distributions.transforms.Transform
        `PositiveDefiniteTransform` for a positive-definite site, which
        `torch.distributions.biject_to` has no bijector for, and
        ``biject_to(support)`` otherwise.
    """
    if support is _constraints.positive_definite:
        return PositiveDefiniteTransform(constrained_dim)
    return biject_to(support)


def _apply_transform(transform: Transform, value: torch.Tensor) -> torch.Tensor:
    """Apply a `torch.distributions` transform and return its tensor.

    Parameters
    ----------
    transform : Transform
        The bijector (or its inverse) to apply.
    value : torch.Tensor
        The input point.

    Returns
    -------
    torch.Tensor
        ``transform(value)``.

    Raises
    ------
    TypeError
        If the transform returns something other than a tensor.
    """
    out = transform(value)
    if not isinstance(out, torch.Tensor):
        raise TypeError(
            f"LatentRegistry: transform {transform!r} returned "
            f"{type(out).__name__}, not a tensor"
        )
    return out


def _require_one_run(x: torch.Tensor, consumer: str) -> None:
    """Refuse an input of more than one row for a one-run posterior.

    An input of ``B`` rows is ``B`` independent runs of the whole
    program, each with its own latents. MCMC, the Laplace approximation,
    and annealed importance sampling target the posterior of one run's
    latents, so they take a one-row input; the rows a program observes
    come from its data and its plates, not from the input's rows. They
    target the exact posterior, so they also refuse to run inside a
    [`subsample`][quivers.effects.subsample] block, whose log joint is
    only an unbiased estimate.

    Parameters
    ----------
    x : torch.Tensor
        The program input.
    consumer : str
        The name the error reports.

    Raises
    ------
    ValueError
        If ``x`` has more than one row, or a plate is subsampled.
    """
    refuse_subsampling(consumer)
    rows = int(x.shape[0]) if x.dim() else 1
    if rows != 1:
        raise ValueError(
            f"{consumer}: the input has {rows} rows, and an input of {rows} rows "
            f"is {rows} independent runs of the program, each with its own "
            f"latents; {consumer} targets the posterior of one run. Pass one "
            f"input row (for instance torch.zeros(1, ...)): the rows a program "
            f"observes come from its data and its plates, not from the input"
        )


class LatentSite(ValueModel):
    """Frozen record describing a single latent site.

    Attributes
    ----------
    name : str
        Variable name (the bound name in the program body).
    morphism : ContinuousMorphism
        The site's runtime morphism (the prior). Held by reference
        so guides / kernels can call ``morphism.log_prob`` directly
        when they need the per-site prior contribution.
    support : torch.distributions.constraints.Constraint
        Support of the prior. Drives the choice of bijector.
    bijector : torch.distributions.transforms.Transform
        ``biject_to(support)``, cached at registry construction.
    constrained_dim : int
        Event dimension on the constrained side (for a scalar
        site, ``1``; for a Dirichlet on a 5-simplex, ``5``).
    unconstrained_dim : int
        Event dimension on the unconstrained side (for a Dirichlet
        on a 5-simplex, ``4``; otherwise equals ``constrained_dim``).
    is_plate : bool
        Whether this site is a plate draw
        ([`PlateDraw`][quivers.continuous.PlateDraw]).
    plate_index_size : int
        ``|A|`` for a plate site, ``0`` otherwise.
    spec_index : int
        Position in ``model.steps``; ``-1`` for a site no step of the model
        states, as every site of a program that runs its checked
        computation is.
    flat_offset : int
        Index of this site's first element in the registry's
        flat unconstrained vector.
    flat_length : int
        Number of elements this site occupies in the flat vector
        (= ``plate_index_size * unconstrained_dim`` for plate
        sites, ``unconstrained_dim`` for scalar sites).
    plate_shape : tuple[int, ...]
        The extents of a plate site's axes, outermost first, whose
        product is ``plate_index_size``: ``(|A|,)`` for a plate over one
        axis, ``(|A|, |B|, |C|)`` for an independent array over
        several; ``()`` otherwise.
    event_shape : tuple[int, ...]
        Declared intrinsic event axes, including rectangular matrix events.
        Empty retains the legacy scalar/support-derived geometry.
    occurrence_shape : tuple[int, ...]
        Extents of the enclosing loops or traversals, in outermost-first order.
    """

    name: str
    morphism: ContinuousMorphism = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    support: _constraints.Constraint = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    bijector: Transform = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    constrained_dim: int
    unconstrained_dim: int
    is_plate: bool
    plate_index_size: int
    spec_index: int
    flat_offset: int
    flat_length: int
    plate_shape: tuple[int, ...] = ()
    event_shape: tuple[int, ...] = ()
    occurrence_shape: tuple[int, ...] = ()

    @dx.model_validator()
    def _check_runtime_fields(self) -> None:
        """Validate the live prior, support constraint, and bijector.

        Raises
        ------
        TypeError
            If a runtime field has an incompatible type.
        """
        if not isinstance(self.morphism, ContinuousMorphism):
            raise TypeError("latent morphism must be a ContinuousMorphism")
        if not isinstance(self.support, _constraints.Constraint):
            raise TypeError("latent support must be a torch distribution constraint")
        if not isinstance(self.bijector, Transform):
            raise TypeError("latent bijector must be a torch distribution transform")

    @property
    def is_scalar(self) -> bool:
        """Whether one constrained event is a scalar, rather than a singleton tensor.

        Returns
        -------
        bool
            True only for a one-coordinate support without intrinsic event
            axes. Singleton simplices and matrices retain their event axes.
        """
        return self.constrained_dim == 1 and self.support.event_dim == 0

    @property
    def constrained_shape(self) -> tuple[int, ...]:
        """The shape of one draw of this site on its constrained
        support after the bijector. Scalar supports omit an event
        axis; singleton simplex and matrix supports retain theirs.

        Plate sites have shape ``(*plate_shape,)`` or
        ``(*plate_shape, d)``, ``(|A|,)`` or ``(|A|, d)`` for a plate
        over one axis; non-plate
        sites have shape ``()`` for a scalar event and ``(d,)``
        otherwise. Posterior containers index draws by this shape:
        `MCMCResult.samples` holds ``(num_chains, num_samples,
        *constrained_shape)`` and `MCMCResult.r_hat` and
        `MCMCResult.ess` hold ``constrained_shape``.

        The values a program's `MonadicProgram.log_joint`, a trace,
        and a guide exchange carry the run axis of the program's input,
        whose ``B`` rows are ``B`` independent runs: a non-plate site
        is ``(B, *constrained_shape)`` (``(1, *constrained_shape)`` in
        one run), and a plate site is ``constrained_shape`` in one run,
        or one value every run shares, and ``(B, *constrained_shape)``
        given or recorded per run. `LatentRegistry.trace_values` lifts
        one draw to the values runs share.

        A correlation-Cholesky site's draw is a lower-triangular
        ``(d, d)`` factor and a positive-definite site's a ``(d, d)``
        matrix, so its event shape is ``(d, d)`` rather
        than ``(d,)``.
        """
        if self.occurrence_shape:
            return (*self.occurrence_shape, *self.plate_shape, *self.event_shape)
        return _constrained_shape(
            self.support,
            self.constrained_dim,
            self.plate_shape or ((self.plate_index_size,) if self.is_plate else ()),
            self.event_shape,
        )

    @property
    def unconstrained_shape(self) -> tuple[int, ...]:
        """The variational-side shape of this site's value in
        unconstrained space (before the bijector)."""
        plate = (self.plate_index_size,) if self.is_plate else ()
        return (*self.occurrence_shape, *plate, self.unconstrained_dim)

    def constrain(self, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Map flat site coordinates to the declared structured event.

        Parameters
        ----------
        value : torch.Tensor
            Site unconstrained coordinates, optionally preceded by sample/run axes.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Structured constrained values and the transform-native log Jacobian.
            Only support event axes are reduced by an event-aware transform.

        Raises
        ------
        ValueError
            If the trailing coordinates disagree with the declared site layout.
        """
        width = len(self.unconstrained_shape)
        if tuple(value.shape[-width:]) != self.unconstrained_shape:
            raise ValueError(
                f"unconstrained site {self.name!r} requires trailing shape {self.unconstrained_shape}"
            )
        leading = value.shape[:-width]
        transform_shape = (
            self.unconstrained_shape
            if self.is_scalar
            else self.bijector.inverse_shape(torch.Size(self.constrained_shape))
        )
        structured = value.reshape((*leading, *transform_shape))
        result = _apply_transform(self.bijector, structured)
        log_det = self.bijector.log_abs_det_jacobian(structured, result)
        return result.reshape((*leading, *self.constrained_shape)), log_det

    def unconstrain(self, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Invert a declared structured event into flat site coordinates.

        Parameters
        ----------
        value : torch.Tensor
            Constrained event, optionally preceded by sample/run axes.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Flat site coordinates and the transform-native inverse log Jacobian.

        Raises
        ------
        ValueError
            If the event's trailing axes disagree with its declared shape.
        """
        width = len(self.constrained_shape)
        if width and tuple(value.shape[-width:]) != self.constrained_shape:
            raise ValueError(
                f"constrained site {self.name!r} requires trailing shape {self.constrained_shape}"
            )
        leading = value.shape[:-width] if width else value.shape
        structured = (
            value.reshape((*leading, *self.unconstrained_shape))
            if self.is_scalar
            else value
        )
        result = _apply_transform(self.bijector.inv, structured)
        log_det = self.bijector.inv.log_abs_det_jacobian(structured, result)
        return result.reshape((*leading, *self.unconstrained_shape)), log_det

    def align_runs(self, value: torch.Tensor, runs: int) -> torch.Tensor:
        """Give a trace-side value of this site one entry per run.

        The values a program's log joint, a trace, and a guide exchange
        for an input of ``runs`` rows take one of two shapes. A value of
        shape ``(runs, *constrained_shape)`` holds one value per run,
        run ``b`` at index ``b``. A value of shape `constrained_shape`
        has no run axis and is one value every run shares, as a plate
        latent drawn once is. No other shape is a value of the site:
        in particular a run axis of size one does not stand for
        ``runs`` runs.

        Parameters
        ----------
        value : torch.Tensor
            The site's value, shared by every run or given per run.
        runs : int
            The number of runs, the rows of the program input.

        Returns
        -------
        torch.Tensor
            Shape ``(runs, *constrained_shape)``; a shared value is
            expanded along the new run axis without a copy.

        Raises
        ------
        ValueError
            If ``runs`` is less than one, or ``value`` has neither
            shape.
        """
        if runs < 1:
            raise ValueError(
                f"LatentSite.align_runs: runs must be >= 1, got {runs} for site "
                f"{self.name!r}"
            )
        shape = self.constrained_shape
        if tuple(value.shape) == shape:
            return value.unsqueeze(0).expand(runs, *shape)
        if value.dim() == len(shape) + 1 and tuple(value.shape[1:]) == shape:
            if value.shape[0] == runs:
                return value
            raise ValueError(
                f"site {self.name!r} has a run axis of {value.shape[0]} values for "
                f"an input of {runs} runs; give one value per run, "
                f"({runs}, *{shape}), or one value the runs share, {shape}"
            )
        raise ValueError(
            f"site {self.name!r} has shape {tuple(value.shape)}; a value of it is "
            f"one per run, ({runs}, *{shape}), or one the runs share, {shape}"
        )

    def unconstrain_runs(
        self, value: torch.Tensor, runs: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Map a trace-side value to unconstrained coordinates, run by run.

        The value is aligned to the run axis (`align_runs`) and passed
        through the inverse bijector. The inverse Jacobian term is
        summed over each element's event axes and kept apart for every
        run and, for a plate site, every plate element, so a guide can
        score each run alone and each plate row alone.

        Parameters
        ----------
        value : torch.Tensor
            The site's value, shared by every run or given per run.
        runs : int
            The number of runs.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            The coordinates, shape ``(runs, *unconstrained_shape)``, and
            :math:`\\log |\\det J_{T^{-1}}|` of each run's value, shape
            ``(runs,)``, or ``(runs, plate_index_size)`` for a plate site
            with the plate's elements in row-major order.

        Raises
        ------
        ValueError
            If the value is not a value of the site, or the bijector's
            Jacobian term does not keep the run axis and the plate's
            elements apart.
        """
        z, log_det = self.unconstrain(self.align_runs(value, runs))
        elements = self.plate_index_size if self.is_plate else 1
        if (
            log_det.dim() == 0
            or log_det.shape[0] != runs
            or log_det.numel() % (runs * elements)
        ):
            raise ValueError(
                f"site {self.name!r}: the bijector's Jacobian term has shape "
                f"{tuple(log_det.shape)}, which does not hold one term per run "
                f"and per plate element for {runs} runs of {elements} elements"
            )
        per_element = log_det.reshape(runs, elements, -1).sum(-1)
        if not self.is_plate:
            per_element = per_element.reshape(runs)
        return z, per_element


class RunCoordinates(ValueModel):
    """The latent values of several runs in unconstrained coordinates.

    Built by `LatentRegistry.unconstrain_runs`, which applies
    `LatentSite.unconstrain_runs` to every site.

    Parameters
    ----------
    runs : int
        The number of runs.
    unconstrained : dict[str, torch.Tensor]
        Each site's coordinates, shape ``(runs, *unconstrained_shape)``,
        in registry order.
    log_abs_det : dict[str, torch.Tensor]
        Each site's inverse-bijector term
        :math:`\\log |\\det J_{T^{-1}}|` per run, shape ``(runs,)``, or
        ``(runs, plate_index_size)`` for a plate site.
    """

    runs: int
    unconstrained: dict[str, torch.Tensor] = dx.field(
        opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    log_abs_det: dict[str, torch.Tensor] = dx.field(
        opaque=True, extras=OPAQUE_BY_IDENTITY
    )

    def total_log_abs_det(self) -> torch.Tensor:
        """The inverse-bijector term of each run, summed over its sites.

        Returns
        -------
        torch.Tensor
            Shape ``(runs,)``: entry ``b`` is
            :math:`\\sum_i \\log |\\det J_{T_i^{-1}}(v_{b,i})|`.
        """
        total = torch.zeros(self.runs)
        for terms in self.log_abs_det.values():
            total = total.to(terms) + terms.reshape(self.runs, -1).sum(-1)
        return total


def _constrained_shape(
    support: _constraints.Constraint,
    dimension: int,
    plate_shape: tuple[int, ...],
    event_shape: tuple[int, ...] = (),
) -> tuple[int, ...]:
    """Retain declared scalar, intrinsic-event, and plate axes without a bijector.

    Parameters
    ----------
    support : torch.distributions.constraints.Constraint
        Declared scalar or intrinsic-event support.
    dimension : int
        Event width, or matrix order for matrix-valued support.
    plate_shape : tuple[int, ...]
        Declared independent plate extents.
    event_shape : tuple[int, ...]
        Declared intrinsic event axes, or empty for support-derived geometry.

    Returns
    -------
    tuple[int, ...]
        One constrained draw's plate and event axes.
    """
    if support in (_constraints.corr_cholesky, _constraints.positive_definite) or (
        support.event_dim == 2 and len(event_shape) < 2
    ):
        # A square-matrix support of order ``dimension``, whose space
        # declares no rectangle of its own.
        event = (dimension, dimension)
    elif dimension == 1 and support.event_dim == 0:
        event = ()
    else:
        event = event_shape or (dimension,)
    return (*plate_shape, *event)


def _drawing_space(morphism: ContinuousMorphism) -> AnySpace:
    """The space of one row of a site's law.

    Parameters
    ----------
    morphism : ContinuousMorphism
        The law, optionally plated.

    Returns
    -------
    AnySpace
        The codomain of the law a plate repeats, or of the law itself.
    """
    return (morphism.family if isinstance(morphism, PlateDraw) else morphism).codomain


def _site_geometry(
    morphism: ContinuousMorphism, names: int, drawn: torch.Tensor | None
) -> tuple[_constraints.Constraint, int, int, tuple[int, ...], tuple[int, ...]]:
    """Read declared event geometry independently of continuous support transforms.

    Parameters
    ----------
    morphism : ContinuousMorphism
        Native drawing law, optionally plated.
    names : int
        Number of evenly destructured variable bindings.
    drawn : torch.Tensor or None
        A value the site took, which sizes an event axis only the data fix;
        ``None`` for a law read without a run.

    Returns
    -------
    tuple
        Support, event width, flattened plate size, plate axes, and event axes.
    """
    plated = isinstance(morphism, PlateDraw)
    law = morphism.family if plated else morphism
    codomain = _drawing_space(morphism)
    event = codomain.event_shape if isinstance(codomain, ContinuousSpace) else ()
    if isinstance(codomain, OpenSimplex):
        assert drawn is not None
        event = (drawn.shape[-1],)
    # Destructuring partitions the final output axis, as trace extraction does.
    if names > 1 and event:
        if event[-1] % names:
            raise ValueError("latent destructuring must divide the final event axis")
        event = (*event[:-1], event[-1] // names)
    support = law.support
    dimension = max(1, math.prod(event))
    if (
        support in (_constraints.corr_cholesky, _constraints.positive_definite)
        and len(event) > 1
    ):
        if event[-2] != event[-1]:
            raise ValueError("matrix support requires a square intrinsic event")
        dimension = event[-1]
    return (
        support,
        dimension,
        morphism.index_size if plated else 0,
        morphism.index_shape if plated else (),
        event,
    )


def _trace_latent_values(
    recorded: Trace,
    *,
    include_observed: bool = False,
    selected: frozenset[str] | None = None,
    runs: int | None = None,
) -> dict[str, torch.Tensor]:
    """Extract one constrained draw, including discrete and dynamically scanned sites.

    The same declared geometry used by continuous inference determines event
    axes; discrete priors require no artificial continuous bijector.

    Parameters
    ----------
    recorded : Trace
        One program execution, including dynamic scan addresses.
    include_observed : bool
        Include conditioned or intervened values for explicitly selected
        registry sites; independent ancestral extraction omits these sites.
    selected : frozenset[str] or None
        Restrict extraction to named sites, or retain every latent site.
    runs : int or None
        The number of independent runs the trace holds, one draw each
        along a leading axis; ``None`` for a trace of one draw.

    Returns
    -------
    dict[str, torch.Tensor]
        Detached values at their declared constrained shape, behind an
        axis of length ``runs`` when it is given.

    Raises
    ------
    ValueError
        If the requested values include a structured site with no tensor layout.
    """
    values: dict[str, torch.Tensor] = {}
    for label, record in recorded.sites.items():
        if (
            record.is_deterministic
            and not (include_observed and selected is not None)
            or record.is_observed
            and not include_observed
        ):
            continue
        if record.is_structured:
            if selected is None or label in selected:
                raise ValueError(
                    f"tensor draws cannot retain structured site {label!r}"
                )
            continue
        if record.morphism is None:
            continue
        names = label.split(",")
        if selected is not None and not selected.intersection(names):
            continue
        support, dimension, size, plate, event = _site_geometry(
            record.morphism,
            len(names),
            record.value if isinstance(record.value, torch.Tensor) else None,
        )
        shape = _constrained_shape(
            support, dimension, plate or ((size,) if size else ()), event
        )
        if record.occurrence_shape:
            shape = (*record.occurrence_shape, *plate, *event)
        value = record.value
        assert isinstance(value, torch.Tensor)
        parts = value.chunk(len(names), dim=-1) if len(names) > 1 else (value,)
        lead = () if runs is None else (runs,)
        for name, value in zip(names, parts, strict=True):
            values[name] = value.detach().reshape((*lead, *shape))
    return values


def _latent_site(
    name: str,
    morphism: ContinuousMorphism,
    names: int,
    spec_index: int,
    flat_offset: int,
    occurrence_shape: tuple[int, ...] = (),
    drawn: torch.Tensor | None = None,
) -> LatentSite:
    """Describe one latent site from the morphism it draws from.

    Parameters
    ----------
    name : str
        The site's name.
    morphism : ContinuousMorphism
        The site's prior.
    names : int
        How many variables the draw binds; a destructuring draw splits
        its codomain evenly among them.
    spec_index : int
        The position, in ``model.steps``, of the step that reaches the
        site.
    flat_offset : int
        The site's first index in the flat unconstrained vector.
    occurrence_shape : tuple[int, ...]
        Extents of the site's enclosing loops or traversals, outermost first.
    drawn : torch.Tensor or None
        A value the site took in a run, or ``None`` without one.

    Returns
    -------
    LatentSite
        The site.

    Raises
    ------
    ValueError
        If the site is the response of a marginalized block, which has no
        coordinates of its own: the block's score holds its density; or if
        the site is discrete, which no bijector maps a vector onto.
    """
    if isinstance(morphism, MarginalizedFactor):
        raise ValueError(
            f"{name!r} is observed by a block that sums its latent out, so it is "
            "data of the model rather than a latent; give it a value"
        )
    is_plate = isinstance(morphism, PlateDraw)
    support, constrained_dim, plate_index_size, plate_shape, event_shape = (
        _site_geometry(morphism, names, drawn)
    )
    if support.is_discrete:
        raise ValueError(
            f"the latent site {name!r} is discrete, and a posterior over a "
            "continuous vector of latents has no coordinate for it; marginalize "
            "it in the model, or sample it by MCMC with a GibbsKernel in a "
            "CycleKernel or MixtureKernel"
        )
    unconstrained_dim = _unconstrained_event_dim(support, constrained_dim)
    flat_length = (
        plate_index_size * unconstrained_dim if is_plate else unconstrained_dim
    )
    return LatentSite(
        name=name,
        morphism=morphism,
        support=support,
        bijector=_site_bijector(support, constrained_dim),
        constrained_dim=constrained_dim,
        unconstrained_dim=unconstrained_dim,
        is_plate=is_plate,
        plate_index_size=plate_index_size,
        spec_index=spec_index,
        flat_offset=flat_offset,
        flat_length=flat_length * math.prod(occurrence_shape),
        plate_shape=plate_shape,
        event_shape=event_shape,
        occurrence_shape=occurrence_shape,
    )


def _drawing_programs(program: MonadicProgram) -> bool:
    """Whether a program draws, directly or in a program it calls or scans.

    Parameters
    ----------
    program : MonadicProgram
        The program.

    Returns
    -------
    bool
        ``True`` when any of its steps, or its callees' or scanned
        cells' steps, is a draw or an observation.
    """
    for spec in program.steps:
        if isinstance(spec, Draw | Observe):
            return True
        if isinstance(spec, Call | Scan):
            inner = spec.program if isinstance(spec, Call) else spec.step
            if isinstance(inner, MonadicProgram) and _drawing_programs(inner):
                return True
    return False


def _input_dependent_sites(program: MonadicProgram) -> bool:
    """Whether a program's steps leave its sites, or a site's width, to a run.

    Parameters
    ----------
    program : MonadicProgram
        The program.

    Returns
    -------
    bool
        ``True`` when its steps do not list its sites, it calls or scans a
        program that draws, or only the data fix how many entries a draw has.
    """
    if not program.steps_list_sites:
        return True
    for spec in program.steps:
        if isinstance(spec, Call | Scan):
            inner = spec.program if isinstance(spec, Call) else spec.step
            if isinstance(inner, MonadicProgram) and _drawing_programs(inner):
                return True
        if (
            isinstance(spec, Draw)
            and isinstance(law := program.step_module(spec), ContinuousMorphism)
            and isinstance(_drawing_space(law), OpenSimplex)
        ):
            return True
    return False


def _reaching_steps(program: MonadicProgram) -> dict[str, int]:
    """The step of a program through which each site label is reached.

    Parameters
    ----------
    program : MonadicProgram
        The program.

    Returns
    -------
    dict[str, int]
        Each variable a draw binds, directly or in a program a step
        calls or scans, mapped to that step's position in
        ``program.steps``.
    """

    def drawn(inner: MonadicProgram) -> list[str]:
        """Every variable a program's draws bind, its callees' included.

        Parameters
        ----------
        inner : MonadicProgram
            The program.

        Returns
        -------
        list[str]
            The names, in step order.
        """
        names: list[str] = []
        for spec in inner.steps:
            if isinstance(spec, Draw | Observe):
                names.extend(spec.names)
            elif isinstance(spec, Call | Scan):
                callee = spec.program if isinstance(spec, Call) else spec.step
                if isinstance(callee, MonadicProgram):
                    names.extend(drawn(callee))
        return names

    positions: dict[str, int] = {}
    for index, spec in enumerate(program.steps):
        if isinstance(spec, Draw | Observe):
            for name in spec.names:
                positions.setdefault(name, index)
        elif isinstance(spec, Call | Scan):
            callee = spec.program if isinstance(spec, Call) else spec.step
            if isinstance(callee, MonadicProgram):
                for name in drawn(callee):
                    positions.setdefault(name, index)
    return positions


class LatentRegistry:
    """The complete introspection result for one (model,
    observed-set) pair.

    Constructed once via `from_model`; immutable thereafter.
    Provides:

    * Iteration over latent sites in declaration order
      (`sites`, `plate_sites`, `scalar_sites`).
    * Total unconstrained dimensionality
      (`total_unconstrained_dim`), the dim of the flat
      vector HMC and full-rank Gaussian guides operate on.
    * Round-tripping between a flat unconstrained vector and a
      dict of constrained per-site tensors
      (`unflatten_unconstrained`, `flatten_constrained`).
    * Bijector forward / inverse with Jacobian accumulation
      (`to_constrained`, `to_unconstrained`).
    * Conversion between one draw per site, at
      `LatentSite.constrained_shape`, and the trace-side values a
      program's ``log_joint`` and the guides exchange, which add the
      ``(batch, ...)`` axis to non-plate sites (`trace_values`,
      `trace_row`).

    All operations are vectorized, with no per-site Python loops on
    the hot path beyond the construction-time setup.
    """

    def __init__(
        self,
        sites: dict[str, LatentSite],
        observed_names: frozenset[str],
        model: MonadicProgram,
    ) -> None:
        self._sites: dict[str, LatentSite] = sites
        self._observed_names: frozenset[str] = observed_names
        self._model: MonadicProgram = model
        self._total_unconstrained_dim: int = sum(s.flat_length for s in sites.values())

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    def from_model(
        cls,
        model: MonadicProgram,
        observed_names: set[str] | frozenset[str],
    ) -> "LatentRegistry":
        """Walk ``model.steps`` and assemble the registry.

        Parameters
        ----------
        model : MonadicProgram
            Compiled probabilistic program.
        observed_names : set[str] | frozenset[str]
            Variable names treated as observations. Sample sites
            with names in this set are skipped (their values come
            from the conditioning data dict at trace time, not
            from a guide). An observation of an earlier lexical binding
            is also skipped: its value is computed by the model, rather
            than supplied by a guide.

        Returns
        -------
        LatentRegistry
            Fully populated registry with each latent's morphism,
            support, bijector, dims, and flat-vector offsets.
        """
        observed: frozenset[str] = frozenset(observed_names)
        if _input_dependent_sites(model):
            raise ValueError(
                "LatentRegistry.from_model: the program's steps do not list its "
                "sites or their widths (it runs a checked computation, scans or "
                "calls a program that draws, or draws as many entries as its "
                "data give), so its latent coordinates depend "
                "on its input; build the registry from a run with "
                "LatentRegistry.from_trace(model, trace(model, x, observations))"
            )
        sites: dict[str, LatentSite] = {}
        flat_cursor = 0
        bound = set(model._params or ())
        computed_observed: set[str] = set()

        for spec_idx, spec in enumerate(model.steps):
            if isinstance(spec, Let | Score | Call | Scan):
                bound.add(spec.name)
                continue
            if not isinstance(spec, Draw | Observe):
                continue
            for var in spec.names:
                if var in observed or isinstance(spec, Observe) and var in bound:
                    if var not in sites:
                        computed_observed.add(var)
                    continue
                morph = model.step_module(spec)
                if morph is None:
                    raise RuntimeError(
                        f"LatentRegistry: morphism module for site "
                        f"{var!r} is unregistered on the model"
                    )
                site = _latent_site(
                    var,
                    cast(ContinuousMorphism, morph),
                    len(spec.names),
                    spec_idx,
                    flat_cursor,
                )
                sites[var] = site
                flat_cursor += site.flat_length
            bound.update(spec.names)

        return cls(sites, observed | computed_observed, model)

    @classmethod
    def from_trace(
        cls,
        model: MonadicProgram,
        recorded: Trace,
        *,
        exclude: frozenset[str] | set[str] = frozenset(),
    ) -> "LatentRegistry":
        """Assemble the registry from a run of the model.

        Every sample site the run reached that is neither observed nor
        intervened on is a latent, in the order the run reached it.
        A stacked site is one latent whose leading occurrence axes
        hold the value at each loop or traversal position. Build ``recorded`` with
        ``trace(model, x, observations)`` at the input and data the
        latents are inferred at.

        Sites named in ``exclude`` are left out: they are latent, but
        held outside the flat vector, as the sites a `GibbsKernel`
        updates are, and they need not have a support the registry can
        biject onto (a discrete site, for instance).

        Parameters
        ----------
        model : MonadicProgram
            Compiled probabilistic program.
        recorded : Trace
            A trace of one run of ``model``.
        exclude : frozenset[str] | set[str]
            Latent sites to leave out of the registry.

        Returns
        -------
        LatentRegistry
            Fully populated registry with each admitted latent's morphism,
            support, bijector, dims, and flat-vector offsets.

        Raises
        ------
        ValueError
            If a structured latent is neither observed nor explicitly
            excluded. A finite term has no Euclidean coordinates for this
            registry's continuous estimators.
        """
        reached = {} if model.no_steps is not None else _reaching_steps(model)
        sites: dict[str, LatentSite] = {}
        observed: set[str] = set()
        flat_cursor = 0
        for label, record in recorded.sites.items():
            if record.is_deterministic:
                continue
            if record.is_structured:
                if record.is_observed:
                    observed.add(label)
                elif label not in exclude:
                    raise ValueError(
                        f"structured latent {label!r} cannot enter a continuous latent registry; "
                        "condition or exactly enumerate the site, or exclude it explicitly"
                    )
                continue
            if record.morphism is None:
                continue
            if record.is_observed:
                observed.update(label.split(","))
                continue
            names = label.split(",")
            if label in exclude or any(name in exclude for name in names):
                continue
            base = label.rpartition("@")[0] or label
            spec_index = reached.get(base.split(",")[0], -1)
            for var in names:
                site = _latent_site(
                    var if len(names) > 1 else label,
                    record.morphism,
                    len(names),
                    spec_index,
                    flat_cursor,
                    record.occurrence_shape,
                    record.value if isinstance(record.value, torch.Tensor) else None,
                )
                sites[site.name] = site
                flat_cursor += site.flat_length
        return cls(sites, frozenset(observed), model)

    # ------------------------------------------------------------------
    # Iteration / lookup
    # ------------------------------------------------------------------

    @property
    def sites(self) -> dict[str, LatentSite]:
        """Every latent site, keyed by name, in declaration order."""
        return self._sites

    @property
    def plate_sites(self) -> dict[str, LatentSite]:
        """The subset of sites that are `PlateDraw`-shaped."""
        return {n: s for n, s in self._sites.items() if s.is_plate}

    @property
    def scalar_sites(self) -> dict[str, LatentSite]:
        """The subset of sites that are not plates."""
        return {n: s for n, s in self._sites.items() if not s.is_plate}

    @property
    def names(self) -> tuple[str, ...]:
        """Latent site names in declaration order."""
        return tuple(self._sites.keys())

    @property
    def observed_names(self) -> frozenset[str]:
        """The observed-name set used to build this registry."""
        return self._observed_names

    @property
    def model(self) -> MonadicProgram:
        """The underlying model."""
        return self._model

    @property
    def total_unconstrained_dim(self) -> int:
        """Sum of every site's flat-vector length.

        This is the dim of the unconstrained vector that full-rank
        Gaussian guides and HMC operate on.
        """
        return self._total_unconstrained_dim

    def __len__(self) -> int:
        return len(self._sites)

    def __iter__(self):
        return iter(self._sites.values())

    def __contains__(self, name: str) -> bool:
        return name in self._sites

    def __getitem__(self, name: str) -> LatentSite:
        return self._sites[name]

    # ------------------------------------------------------------------
    # Flatten / unflatten between dicts and a single vector
    # ------------------------------------------------------------------

    def unflatten_unconstrained(self, vec: torch.Tensor) -> dict[str, torch.Tensor]:
        """Reshape a flat unconstrained vector into per-site
        unconstrained tensors.

        Parameters
        ----------
        vec : torch.Tensor
            Shape ``(..., total_unconstrained_dim)``. Leading
            axes (batch, particles, chains) are preserved on every
            site's output.

        Returns
        -------
        dict[str, torch.Tensor]
            ``{name: site_tensor}`` where each ``site_tensor`` has
            shape ``vec.shape[:-1] + site.unconstrained_shape``.
        """
        if vec.shape[-1] != self._total_unconstrained_dim:
            raise ValueError(
                f"LatentRegistry.unflatten_unconstrained: expected "
                f"trailing dim {self._total_unconstrained_dim}, got "
                f"{vec.shape[-1]}"
            )
        out: dict[str, torch.Tensor] = {}
        for site in self._sites.values():
            chunk = vec[..., site.flat_offset : site.flat_offset + site.flat_length]
            out[site.name] = chunk.reshape(*vec.shape[:-1], *site.unconstrained_shape)
        return out

    def flatten_unconstrained(self, sites: dict[str, torch.Tensor]) -> torch.Tensor:
        """Concatenate per-site unconstrained tensors into a single
        flat vector.

        Inverse of `unflatten_unconstrained` (up to leading
        batch axes). The trailing batch axes of every site tensor
        must agree.
        """
        parts: list[torch.Tensor] = []
        leading_shape: tuple[int, ...] | None = None
        for site in self._sites.values():
            if site.name not in sites:
                raise KeyError(
                    f"LatentRegistry.flatten_unconstrained: missing site {site.name!r}"
                )
            t = sites[site.name]
            trail = len(site.unconstrained_shape)
            site_leading = t.shape[: t.dim() - trail] if trail else t.shape
            if leading_shape is None:
                leading_shape = tuple(site_leading)
            elif tuple(site_leading) != leading_shape:
                raise ValueError(
                    f"LatentRegistry.flatten_unconstrained: site "
                    f"{site.name!r} has leading shape {tuple(site_leading)} "
                    f"which disagrees with previously-seen "
                    f"{leading_shape}"
                )
            parts.append(t.reshape(*site_leading, site.flat_length))
        if not parts:
            device = next(iter(sites.values())).device if sites else torch.device("cpu")
            return torch.zeros((0,), device=device)
        return torch.cat(parts, dim=-1)

    def unconstrain_runs(
        self, sites: dict[str, torch.Tensor], runs: int
    ) -> RunCoordinates:
        """Map the trace-side values of ``runs`` runs to unconstrained coordinates.

        This is the one place a guide reads site values per run. Each
        site's value is aligned to the run axis and inverted through
        its bijector (`LatentSite.unconstrain_runs`), so run ``b`` of
        the result depends only on run ``b`` of every value, or on a
        value the runs share. Every guide whose density is over the
        registry's coordinates scores ``sites`` from this result, and
        `LatentRegistry.flatten_unconstrained` of its coordinates is
        the ``(runs, total_unconstrained_dim)`` matrix whose row ``b``
        is run ``b``'s flat point.

        Parameters
        ----------
        sites : dict[str, torch.Tensor]
            Trace-side values of every latent site; keys that name no
            latent site are ignored.
        runs : int
            The number of runs, the rows of the program input.

        Returns
        -------
        RunCoordinates
            Each site's coordinates and inverse-bijector terms, per run.

        Raises
        ------
        KeyError
            If a latent site is missing from ``sites``.
        ValueError
            If a value is neither one per run nor one the runs share.
        """
        unconstrained: dict[str, torch.Tensor] = {}
        log_abs_det: dict[str, torch.Tensor] = {}
        for site in self._sites.values():
            if site.name not in sites:
                raise KeyError(
                    f"LatentRegistry.unconstrain_runs: missing site {site.name!r}"
                )
            unconstrained[site.name], log_abs_det[site.name] = site.unconstrain_runs(
                sites[site.name], runs
            )
        return RunCoordinates(
            runs=runs, unconstrained=unconstrained, log_abs_det=log_abs_det
        )

    # ------------------------------------------------------------------
    # Bijector application with Jacobian accumulation
    # ------------------------------------------------------------------

    def to_constrained(
        self, unconstrained: dict[str, torch.Tensor]
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Push every site's unconstrained value through its
        bijector.

        Returns
        -------
        constrained : dict[str, torch.Tensor]
            Per-site constrained values shaped according to
            `LatentSite.constrained_shape`. The trailing
            length-1 event axis of a scalar site is squeezed off
            to match the trace-side shape convention.
        log_abs_dets : dict[str, torch.Tensor]
            Per-site ``log |det dT/dz|`` returned by the bijector,
            at the bijector's natural shape (event axes preserved).
            Callers aggregate as the objective requires: for ELBO
            we sum over event axes; for IWAE we keep particles as
            a leading axis; etc.
        """
        constrained: dict[str, torch.Tensor] = {}
        log_abs_dets: dict[str, torch.Tensor] = {}
        for site in self._sites.values():
            if site.name not in unconstrained:
                raise KeyError(
                    f"LatentRegistry.to_constrained: missing site {site.name!r}"
                )
            constrained[site.name], log_abs_dets[site.name] = site.constrain(
                unconstrained[site.name]
            )
        return constrained, log_abs_dets

    def to_unconstrained(
        self, constrained: dict[str, torch.Tensor]
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Inverse of `to_constrained`."""
        unconstrained: dict[str, torch.Tensor] = {}
        log_abs_dets: dict[str, torch.Tensor] = {}
        for site in self._sites.values():
            if site.name not in constrained:
                raise KeyError(
                    f"LatentRegistry.to_unconstrained: missing site {site.name!r}"
                )
            unconstrained[site.name], log_abs_dets[site.name] = site.unconstrain(
                constrained[site.name]
            )
        return unconstrained, log_abs_dets

    def trace_values(
        self, constrained: dict[str, torch.Tensor], batch_size: int
    ) -> dict[str, torch.Tensor]:
        """Lift single constrained draws to trace-side values.

        A trace-side value is what `MonadicProgram.log_joint`, a
        trace, and `Guide.rsample` exchange: each non-plate site
        carries the program's leading batch axis, shape
        ``(batch_size, *constrained_shape)``, and each plate site
        keeps ``constrained_shape``. The lift expands the one draw
        across the batch axis, so every input row sees the same
        latent value.

        Parameters
        ----------
        constrained : dict[str, torch.Tensor]
            One draw per latent site, each of shape
            `LatentSite.constrained_shape` (as in one entry of
            `MCMCResult.samples` or the output of `to_constrained`
            on an unbatched unconstrained vector). Keys that name no
            latent site are passed through unchanged.
        batch_size : int
            Size of the program input's leading batch axis.

        Returns
        -------
        dict[str, torch.Tensor]
            The trace-side values, keyed as ``constrained``.

        Raises
        ------
        ValueError
            If ``batch_size`` is less than one, or a latent site's
            value does not have shape `LatentSite.constrained_shape`.
        """
        if batch_size < 1:
            raise ValueError(
                f"LatentRegistry.trace_values: batch_size must be >= 1, "
                f"got {batch_size}"
            )
        out: dict[str, torch.Tensor] = {}
        for name, value in constrained.items():
            site = self._sites.get(name)
            if site is None:
                out[name] = value
                continue
            if tuple(value.shape) != site.constrained_shape:
                raise ValueError(
                    f"LatentRegistry.trace_values: site {name!r} has shape "
                    f"{tuple(value.shape)}; expected its constrained shape "
                    f"{site.constrained_shape}"
                )
            if site.is_plate:
                out[name] = value
            else:
                out[name] = value.unsqueeze(0).expand(batch_size, *value.shape)
        return out

    def trace_draw(self, run: Trace) -> dict[str, torch.Tensor]:
        """One draw per latent site, at its constrained shape, from a run.

        A site a destructuring draw binds takes its share of the draw's
        value, split evenly along the last axis.

        Parameters
        ----------
        run : Trace
            A trace of one run of the model.

        Returns
        -------
        dict[str, torch.Tensor]
            Each latent site's value at `LatentSite.constrained_shape`,
            detached from the run's graph.

        Raises
        ------
        ValueError
            If the run did not reach a latent site.
        """
        reached = _trace_latent_values(
            run, include_observed=True, selected=frozenset(self._sites)
        )
        out: dict[str, torch.Tensor] = {}
        for name, site in self._sites.items():
            value = reached.get(name)
            if value is None:
                raise ValueError(
                    f"LatentRegistry.trace_draw: the run did not reach the latent "
                    f"site {name!r}"
                )
            out[name] = value.reshape(site.constrained_shape)
        return out

    def trace_row(
        self, trace_side: dict[str, torch.Tensor], row: int = 0
    ) -> dict[str, torch.Tensor]:
        """Read one draw per latent site out of trace-side values.

        The inverse of `trace_values` for one batch row: each
        non-plate site, of shape ``(batch, *constrained_shape)``,
        contributes its row ``row``, and each plate site, of shape
        ``constrained_shape``, is returned as is. A guide's
        `Guide.rsample` output is a valid input.

        Parameters
        ----------
        trace_side : dict[str, torch.Tensor]
            Trace-side values for every latent site. Keys that name
            no latent site are ignored.
        row : int
            Index into the batch axis of the non-plate sites.

        Returns
        -------
        dict[str, torch.Tensor]
            One draw per latent site, each of shape
            `LatentSite.constrained_shape`, in declaration order.

        Raises
        ------
        KeyError
            If a latent site is missing from ``trace_side``.
        ValueError
            If a site's value is not trace-side shaped, or ``row`` is
            outside a non-plate site's batch axis.
        """
        out: dict[str, torch.Tensor] = {}
        for site in self._sites.values():
            if site.name not in trace_side:
                raise KeyError(f"LatentRegistry.trace_row: missing site {site.name!r}")
            value = trace_side[site.name]
            if site.is_plate:
                if tuple(value.shape) != site.constrained_shape:
                    raise ValueError(
                        f"LatentRegistry.trace_row: plate site {site.name!r} "
                        f"has shape {tuple(value.shape)}; expected "
                        f"{site.constrained_shape}"
                    )
                out[site.name] = value
                continue
            if value.dim() != len(site.constrained_shape) + 1 or (
                tuple(value.shape[1:]) != site.constrained_shape
            ):
                raise ValueError(
                    f"LatentRegistry.trace_row: site {site.name!r} has shape "
                    f"{tuple(value.shape)}; expected the trace-side shape "
                    f"(batch, *{site.constrained_shape})"
                )
            if not 0 <= row < value.shape[0]:
                raise ValueError(
                    f"LatentRegistry.trace_row: row {row} is outside the "
                    f"batch axis of size {value.shape[0]} on site {site.name!r}"
                )
            out[site.name] = value[row]
        return out

    @staticmethod
    def aggregate_log_abs_det(
        log_abs_dets: dict[str, torch.Tensor],
        leading_shape: tuple[int, ...] = (),
    ) -> torch.Tensor:
        """Sum every per-site ``log_abs_det`` over its event axes
        and produce a single tensor broadcast to ``leading_shape``.

        This is the canonical aggregation an ELBO needs. Objectives
        that want particle-aware or per-site granularity can skip
        this helper and aggregate themselves.
        """
        if not log_abs_dets:
            return torch.zeros(leading_shape) if leading_shape else torch.zeros(())
        total: torch.Tensor | None = None
        n_leading = len(leading_shape)
        for site_lad in log_abs_dets.values():
            # Sum away every axis beyond the leading shape; what
            # remains is broadcast against the leading shape.
            while site_lad.dim() > n_leading:
                site_lad = site_lad.sum(dim=-1)
            total = site_lad if total is None else total + site_lad
        assert total is not None
        return total

    # ------------------------------------------------------------------
    # Misc utilities
    # ------------------------------------------------------------------

    def zero_unconstrained(
        self,
        *,
        leading_shape: tuple[int, ...] = (),
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> dict[str, torch.Tensor]:
        """Return a dict of zero-initialized unconstrained site
        tensors with the supplied leading batch shape.

        Useful for HMC chain initialisation and AutoLaplace's MAP
        starting point.
        """
        out: dict[str, torch.Tensor] = {}
        for site in self._sites.values():
            shape = leading_shape + site.unconstrained_shape
            out[site.name] = torch.zeros(shape, device=device, dtype=dtype)
        return out

    def randn_unconstrained(
        self,
        *,
        leading_shape: tuple[int, ...] = (),
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        scale: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        """Standard-normal-initialized unconstrained site tensors."""
        out: dict[str, torch.Tensor] = {}
        for site in self._sites.values():
            shape = leading_shape + site.unconstrained_shape
            out[site.name] = scale * torch.randn(shape, device=device, dtype=dtype)
        return out


__all__ = ["LatentRegistry", "LatentSite", "RunCoordinates"]
