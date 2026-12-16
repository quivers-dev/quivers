"""MCMC kernel abstract base + shared state container.

Every MCMC kernel under [`quivers.inference.mcmc`][quivers.inference.mcmc] follows the
same contract: an `init` method that produces a starting
`KernelState` from a `LatentRegistry` and an
optional initial flat unconstrained position, and a `step`
method that consumes the current state plus the model + data and
returns the next state.

All kernels operate on the *flat unconstrained* latent vector
provided by the registry. The model's log-joint is evaluated by
unflattening, pushing through per-site bijectors (with the
Jacobian correction), and calling `MonadicProgram.log_joint`
on the constrained sites. The Jacobian-corrected scalar is the
*unconstrained-space* log-density that the kernel walks; this is
the standard NumPyro / Pyro pattern, and it is what makes
constrained-support sites (HalfNormal, Dirichlet, Beta, …)
samplable by gradient-based MCMC without any special-casing in
the kernel itself.
"""

from __future__ import annotations

import copy
import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Hashable, Iterator, Mapping
from contextlib import contextmanager
from typing import TYPE_CHECKING

import didactic.api as dx
import torch
from torch.distributions import Distribution
from torch.distributions import constraints as _constraints

from quivers._aten_graph import (
    AtenGraphs,
    GraphRefused,
    ModuleStamp,
    given_layout,
    inherits_behaviour,
    tensor_layout,
)
from quivers._lazy import lazy_module
from quivers._positions import evaluating, map_positions, rejects_position
from quivers._values import OPAQUE_BY_IDENTITY, ValueModel
from quivers.continuous.program_steps import Draw, Observe
from quivers.continuous.programs import MonadicProgram
from quivers.effects.base import fixed_site_values
from quivers.effects.joint_plan import (
    JointPlan,
    JointPlans,
    _machine_obstacle,
    require_batchable,
    require_own_joint,
)
from quivers.effects.subsample import refuse_subsampling
from quivers.inference.registry import LatentRegistry, _require_one_run
from quivers.inference.trace import trace

if TYPE_CHECKING:
    from quivers.qiec import tensor_kernels
else:
    tensor_kernels = lazy_module("quivers.qiec.tensor_kernels")


def _check_observed_support(
    model: MonadicProgram,
    observations: Mapping[str, torch.Tensor],
    consumer: str,
) -> None:
    """Refuse observed data outside its site's support.

    The data a potential conditions on do not change between
    evaluations, so they are checked once, against the support of the
    distribution each observed site is drawn from: a value outside it
    makes every position score ``-inf``, which is an error in the data,
    not a region of the posterior.

    Parameters
    ----------
    model : MonadicProgram
        The model.
    observations : Mapping[str, torch.Tensor]
        Observed-site values and host data; host data are not checked.
    consumer : str
        The caller named in the error, such as ``"PotentialFn"``.

    Raises
    ------
    ValueError
        If an observed value is not finite, or lies outside the support
        of its site's distribution, naming the site and the values.
    """
    for spec in model.steps:
        if not isinstance(spec, Draw | Observe) or len(spec.names) != 1:
            continue
        (name,) = spec.names
        if name not in observations:
            continue
        value = torch.as_tensor(observations[name])
        if value.dtype.is_floating_point and not bool(torch.isfinite(value).all()):
            bad = value[~torch.isfinite(value)]
            raise ValueError(
                f"{consumer}: observed site {name!r} holds non-finite values "
                f"{bad.flatten()[:5].tolist()}"
            )
        morphism = model.step_module(spec)
        support = getattr(morphism, "support", None)
        if not isinstance(support, _constraints.Constraint) or (
            _constraints.is_dependent(support)
        ):
            continue
        inside = support.check(value)
        if not bool(inside.all()):
            outside = (
                value[~inside] if inside.shape == value.shape else value.reshape(-1)
            )
            raise ValueError(
                f"{consumer}: observed site {name!r} holds values outside the "
                f"support {support} of its distribution: "
                f"{outside[:5].tolist()}"
            )


@contextmanager
def _distribution_validation() -> Iterator[None]:
    """Enable `torch.distributions` argument validation for a block.

    The initial-position check relies on the validators to report
    observed data outside a likelihood's support, so it runs with
    validation on whatever the process-wide default is, and restores
    that default afterwards.

    Yields
    ------
    None
        Control, with validation enabled.
    """
    previous = bool(Distribution._validate_args)
    Distribution.set_default_validate_args(True)
    try:
        yield
    finally:
        Distribution.set_default_validate_args(previous)


type StateValue = (
    torch.Tensor
    | float
    | int
    | bool
    | str
    | None
    | list[StateValue]
    | dict[str, StateValue]
)
"""A value in a kernel's or a chain state's state dictionary: a tensor, a
Python scalar or string, ``None``, or a list or string-keyed dictionary
of such values. These are exactly the values a checkpoint stores and
`torch.load` reads back with ``weights_only=True``, so loading a
checkpoint executes no code."""


class KernelState(ValueModel):
    """One chain's MCMC state with immutable field updates.

    Tensors and mappings are held by identity. A transition returns a
    state with its own counters and density fields, retaining the runtime
    references that remain part of the chain.

    The log-density and its gradient are evaluated when they are first
    read. A transition that knows them at the state it returns (the
    endpoint of a trajectory, an accepted candidate) stores them, and a
    transition that changes values outside the flat vector, as a
    `GibbsKernel` does, leaves them unevaluated, since the transition
    that follows may change those values again without reading the
    density. `has_density` says which, `evaluated` returns the state with
    them evaluated, at the cost of one `PotentialFn.value_and_grad` when
    they are not, and `density` reads them.

    Attributes
    ----------
    position : torch.Tensor
        Current flat unconstrained latent vector. Shape ``(D,)``
        for one chain, ``(num_chains, D)`` for parallel chains.
    log_density : torch.Tensor | None
        Unconstrained-space log-density (Jacobian-corrected
        log-joint) at ``position``. Shape ``()`` or
        ``(num_chains,)``. ``None`` when not evaluated.
    grad_log_density : torch.Tensor | None
        Gradient of ``log_density`` with respect to ``position``,
        same shape as ``position``. Cached so leapfrog re-uses the
        last-evaluated gradient at the proposal endpoint. ``None``
        exactly when ``log_density`` is.
    step_count : int
        Number of `step` calls so far (counts both warmup
        and post-warmup steps).
    accept_count : int
        Number of proposals accepted across the chain. Useful for
        reporting acceptance rate.
    diverged : bool
        Whether the most recent step's energy error exceeded the
        kernel's divergence threshold. Reset by each kernel
        as appropriate.
    extras : dict
        Per-kernel additional state (e.g. NUTS tree depth, HMC
        step-size adaptation cumulants).
    stats : dict[str, float]
        Statistics of the most recent transition, replaced by every
        `MCMCKernel.step`: ``"accepted"`` (``1.0`` or ``0.0``) and
        ``"accept_prob"`` for every kernel, with kernel-specific entries
        such as ``"tree_depth"``. A composite kernel prefixes each
        component's entries with the component's name and a dot
        (``"nuts.accepted"``).
    gibbs_values : dict[str, torch.Tensor]
        Current values of the sites a `GibbsKernel` updates, which sit
        outside the flat vector. Each is held as a trace-side value, the
        layout `MonadicProgram.log_joint` consumes: a non-plate site
        carries a leading run axis of one, a plate site has its
        constrained shape. ``log_density`` and ``grad_log_density`` are
        those of the potential conditioned on these values.
    """

    position: torch.Tensor = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    log_density: torch.Tensor | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    grad_log_density: torch.Tensor | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    step_count: int = 0
    accept_count: int = 0
    diverged: bool = False
    extras: dict[str, StateValue] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    stats: dict[str, float] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    gibbs_values: dict[str, torch.Tensor] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_IDENTITY
    )

    @dx.model_validator()
    def _check_runtime_fields(self) -> None:
        """Validate the state tensors and runtime mapping types.

        Raises
        ------
        TypeError
            If a tensor or mapping has an incompatible runtime type, or
            only one of the log-density and its gradient is present.
        """
        if not isinstance(self.position, torch.Tensor):
            raise TypeError("KernelState.position must be a torch.Tensor")
        for name in ("log_density", "grad_log_density"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, torch.Tensor):
                raise TypeError(f"KernelState.{name} must be a torch.Tensor or None")
        if (self.log_density is None) != (self.grad_log_density is None):
            raise TypeError(
                "KernelState.log_density and KernelState.grad_log_density are "
                "evaluated together: both are tensors or both are None"
            )
        for name in ("extras", "stats", "gibbs_values"):
            value = getattr(self, name)
            if not isinstance(value, dict) or not all(
                isinstance(k, str) for k in value
            ):
                raise TypeError(f"KernelState.{name} must be a string-keyed dictionary")
        if not all(isinstance(value, (int, float)) for value in self.stats.values()):
            raise TypeError("KernelState.stats must contain numeric statistics")
        if not all(
            isinstance(value, torch.Tensor) for value in self.gibbs_values.values()
        ):
            raise TypeError("KernelState.gibbs_values must contain tensors")

    @property
    def has_density(self) -> bool:
        """Whether the log-density and gradient at this state are evaluated.

        They are not before the chain's first transition, when the
        fields hold whatever the kernel's `MCMCKernel.init` put there,
        nor after a transition that left them ``None``.
        """
        return self.step_count > 0 and self.log_density is not None

    def density(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The stored log-density and gradient.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            ``log_density`` and ``grad_log_density``.

        Raises
        ------
        RuntimeError
            If they are ``None``; `evaluated` gives a state that has them.
        """
        if self.log_density is None or self.grad_log_density is None:
            raise RuntimeError(
                "KernelState.density: the state's log-density is not evaluated; "
                "read it from KernelState.evaluated(potential)"
            )
        return self.log_density, self.grad_log_density

    def evaluated(self, potential: PotentialFn) -> KernelState:
        """The state with its log-density and gradient evaluated.

        Parameters
        ----------
        potential : PotentialFn
            The target conditioned on this state's ``gibbs_values``.

        Returns
        -------
        KernelState
            This state when `has_density`; otherwise a state with the
            same fields and the potential's value and gradient at
            ``position``, from one `PotentialFn.value_and_grad`.

        Raises
        ------
        RuntimeError
            If a transition left the density unevaluated and it is not
            finite: the values the transition wrote outside the flat
            vector have no density under the model.
        """
        if self.has_density:
            return self
        log_density, grad = potential.value_and_grad(self.position)
        if self.step_count > 0 and not math.isfinite(float(log_density)):
            raise RuntimeError(
                "KernelState.evaluated: the chain's log-density is not finite at "
                f"the values a transition left for {sorted(self.gibbs_values)}"
            )
        return self.with_(log_density=log_density, grad_log_density=grad)

    def state_dict(self) -> dict[str, StateValue]:
        """The state as a dictionary a checkpoint can store.

        Returns
        -------
        dict[str, StateValue]
            Every field, with tensors detached and an unevaluated
            density as ``None``; `from_state_dict` rebuilds the state
            exactly.

        Raises
        ------
        TypeError
            If ``extras`` holds a value other than a tensor, a Python
            scalar, or a string.
        """
        extras: dict[str, StateValue] = {}
        for key, value in self.extras.items():
            if not isinstance(value, torch.Tensor | float | int | bool | str):
                raise TypeError(
                    f"KernelState.state_dict: extras[{key!r}] is a "
                    f"{type(value).__name__}, which a checkpoint cannot store"
                )
            extras[str(key)] = (
                value.detach() if isinstance(value, torch.Tensor) else value
            )
        return {
            "position": self.position.detach(),
            "log_density": (
                None if self.log_density is None else self.log_density.detach()
            ),
            "grad_log_density": (
                None
                if self.grad_log_density is None
                else self.grad_log_density.detach()
            ),
            "step_count": self.step_count,
            "accept_count": self.accept_count,
            "diverged": self.diverged,
            "extras": extras,
            "stats": {key: float(value) for key, value in self.stats.items()},
            "gibbs_values": {k: v.detach() for k, v in self.gibbs_values.items()},
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, StateValue]) -> "KernelState":
        """Rebuild a state from `state_dict`'s output.

        Parameters
        ----------
        state : dict[str, StateValue]
            A dictionary `state_dict` produced.

        Returns
        -------
        KernelState
            The state.

        Raises
        ------
        ValueError
            If a field is missing or has the wrong type.
        """
        try:
            position = state["position"]
            log_density = state["log_density"]
            grad = state["grad_log_density"]
            step_count = state["step_count"]
            accept_count = state["accept_count"]
            diverged = state["diverged"]
            extras = state["extras"]
            stats = state["stats"]
            gibbs_values = state["gibbs_values"]
        except KeyError as error:
            raise ValueError(f"KernelState.from_state_dict: missing {error}") from None
        if not (
            isinstance(position, torch.Tensor)
            and (log_density is None or isinstance(log_density, torch.Tensor))
            and (grad is None or isinstance(grad, torch.Tensor))
            and isinstance(step_count, int)
            and isinstance(accept_count, int)
            and isinstance(diverged, bool)
            and isinstance(extras, dict)
            and isinstance(stats, dict)
            and isinstance(gibbs_values, dict)
        ):
            raise ValueError("KernelState.from_state_dict: a field has the wrong type")
        values: dict[str, torch.Tensor] = {}
        for name, value in gibbs_values.items():
            if not isinstance(value, torch.Tensor):
                raise ValueError(
                    f"KernelState.from_state_dict: Gibbs value {name!r} is not a tensor"
                )
            values[name] = value
        floats: dict[str, float] = {}
        for key, value in stats.items():
            if not isinstance(value, float):
                raise ValueError(
                    f"KernelState.from_state_dict: statistic {key!r} is not a float"
                )
            floats[key] = value
        try:
            return cls(
                position=position,
                log_density=log_density,
                grad_log_density=grad,
                step_count=step_count,
                accept_count=accept_count,
                diverged=diverged,
                extras=dict(extras),
                stats=floats,
                gibbs_values=values,
            )
        except dx.ValidationError as error:
            raise ValueError(f"KernelState.from_state_dict: {error}") from error


class _NonFiniteInitialDensity(ValueError):
    """A finite initial position whose log-density is not finite.

    `PotentialFn.check_initial` raises it when the program scores without
    error but the Jacobian-corrected log-density is infinite or NaN, which
    distinguishes a start outside the numerically representable region from
    an error in the program or its data.
    """


type Scoring = Callable[
    [torch.Tensor, Mapping[str, torch.Tensor], torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, ...],
]
"""Scores of a position from its prepared joint's site densities, joint and
log-Jacobian."""


class PotentialFn:
    """Callable that maps a flat unconstrained position to the
    unconstrained-space negative log-density and its gradient.

    HMC and NUTS need both the potential
    :math:`U(z) = -\\log \\tilde{p}(z)` (where
    :math:`\\tilde{p}(z) = p(T(z), y) \\cdot |\\det J_T(z)|` is the
    Jacobian-corrected unconstrained-space joint) and its gradient
    :math:`\\nabla U(z)`. The two are computed in a single
    autograd pass and cached on the kernel state.

    The position ``z`` is the registry's flat unconstrained vector.
    Inside `log_density` each latent site is mapped to one
    constrained draw of shape `LatentSite.constrained_shape` and
    then handed to `MonadicProgram.log_joint` as a trace-side value:
    non-plate sites at ``(1, *constrained_shape)``, with the leading
    axis being the program's batch axis, and plate sites at
    ``constrained_shape``.

    The joint is the one `MonadicProgram.log_joint` computes, but the
    program is not run on the reference machine at every position. The
    first evaluation at a layout of the values (the shape, dtype, and
    device of each latent, datum, and conditioned value) prepares the
    program's scoring run once: its bind chain is compiled to a
    straight-line sequence of the program's host steps and its sites'
    densities, which every later evaluation at that layout replays,
    with the same tensor operations in the same order, so values and
    gradients are the machine's bit for bit. The preparation is shared
    with every potential `condition` derives, since conditioning
    changes values and not their layout. A layout the preparation does
    not describe is evaluated by ``log_joint`` itself, every call: a
    program with a scan (whose recursion runs over its sequence), a
    datum that is not a tensor, and any evaluation made while effect
    handlers are on the stack, under another installed evaluator, or of
    a program whose ``log_joint`` is overridden.

    Observed data are checked once, at construction, against the
    support of each observed site's distribution, so data that are
    not finite or lie outside a likelihood's support raise here rather
    than scoring every position ``-inf``; only latent positions
    outside the support score ``-inf``. `check_initial` scores a
    starting position strictly and must run once before sampling
    (`MCMC.run` does), catching the remaining program and data errors.

    Parameters
    ----------
    model : MonadicProgram
        Generative model.
    registry : LatentRegistry
        Latent-site registry for ``model``.
    x : torch.Tensor
        Model input. Shape ``(batch, ...)``.
    observations : dict[str, torch.Tensor]
        Observed-site values and host data.

    Raises
    ------
    ValueError
        If ``x`` has more than one row, or an observed value is not
        finite or lies outside its site's support.
    """

    def __init__(
        self,
        model: MonadicProgram,
        registry: LatentRegistry,
        x: torch.Tensor,
        observations: dict[str, torch.Tensor],
    ) -> None:
        _require_one_run(x, "PotentialFn")
        _check_observed_support(model, observations, "PotentialFn")
        self._model = model
        self._registry = registry
        self._x = x
        self._base_observations = observations
        self._conditioned: dict[str, torch.Tensor] = {}
        self._observations = observations
        # [forward passes, gradient evaluations], shared with every
        # conditioned copy so that a chain's evaluations are counted in
        # one place.
        self._counts = [0, 0]
        # The program's log joint prepared per layout of the values,
        # shared with every conditioned copy: conditioning changes the
        # values, not their layout.
        self._plans = JointPlans(model, x)
        # The sets of given names under which every step has been found
        # to declare that it can be evaluated at many positions.
        self._batchable: set[frozenset[str]] = set()
        # The value and gradient compiled to an aten graph per layout, and
        # the identities of the program's modules and tensors, both shared
        # with every conditioned copy.
        self._graphs = AtenGraphs()
        self._stamp = ModuleStamp(model)
        self._given = given_layout(observations)

    @property
    def num_evaluations(self) -> int:
        """Forward passes of the log-density so far, gradient ones included.

        Counted across this potential and every potential `condition`
        derived from it; `check_initial` is not counted.
        """
        return self._counts[0]

    @property
    def num_gradient_evaluations(self) -> int:
        """Calls of `value_and_grad` so far, across this potential and
        every potential `condition` derived from it."""
        return self._counts[1]

    @property
    def registry(self) -> LatentRegistry:
        """The registry whose flat vector the potential is a function of."""
        return self._registry

    @property
    def conditioned_values(self) -> dict[str, torch.Tensor]:
        """The site values `condition` fixed, keyed by site name."""
        return dict(self._conditioned)

    def condition(self, values: Mapping[str, torch.Tensor]) -> "PotentialFn":
        """The potential with further sites held at given values.

        The returned potential scores the flat vector exactly as this
        one does, with ``values`` added to the observations
        `MonadicProgram.log_joint` receives. It replaces, rather than
        adds to, any values this potential was itself conditioned on,
        so conditioning on a chain's current `KernelState.gibbs_values`
        is always relative to the data the potential was built with.
        Conditioning is what lets a `GibbsKernel` hold sites outside the
        flat vector: the other kernels move the flat vector under the
        potential conditioned on the Gibbs sites' current values.

        Parameters
        ----------
        values : Mapping[str, torch.Tensor]
            Trace-side values of sites outside the registry (a non-plate
            site with a leading run axis of one, a plate site at its
            constrained shape).

        Returns
        -------
        PotentialFn
            A potential of the same class sharing the model, registry,
            input, and data.

        Raises
        ------
        ValueError
            If a name in ``values`` is a site of the registry or one of
            the observations.
        """
        clash = sorted(
            name
            for name in values
            if name in self._registry or name in self._base_observations
        )
        if clash:
            raise ValueError(
                f"PotentialFn.condition: {clash} are latent sites of the registry "
                "or observations, so they cannot also be conditioned on"
            )
        conditioned = copy.copy(self)
        conditioned._conditioned = dict(values)
        conditioned._observations = {**self._base_observations, **values}
        conditioned._given = given_layout(conditioned._observations)
        return conditioned

    def log_density(self, z: torch.Tensor) -> torch.Tensor:
        """Unconstrained-space log-density (Jacobian-corrected).

        ``z`` is unflattened into per-site unconstrained tensors,
        pushed through each site's bijector to one draw of shape
        `LatentSite.constrained_shape`, and lifted to trace-side
        values by `LatentRegistry.trace_values` with a batch of one.
        `MonadicProgram.log_joint` thus receives every non-plate site
        at ``(1, *constrained_shape)`` (the program's ``(batch, ...)``
        input convention, which broadcasts against the input ``x``)
        and every plate site at ``constrained_shape``. A custom
        density reached through ``log_joint`` should index that
        leading axis accordingly; the shapes reported by
        `MCMCResult` carry no such axis.

        A position outside the model's support scores ``-inf``, and
        the kernel rejects it. Errors from ``log_joint`` that mark
        this are a ``ValueError`` from Torch distribution validation
        or the inline positive-parameter validator (a scale that
        underflows to zero, a latent pushed onto its boundary), and
        a factorization error from a matrix the position makes
        non-positive-definite. Checked kernels report this error with
        their own diagnostic. Validations are recognized by their type
        or raising frame. Every other
        error (a shape or dtype mismatch, an error in a custom score
        function, a missing name) propagates, and so do the
        validation errors that hold at every position, which
        `check_initial` raises before sampling starts.

        Parameters
        ----------
        z : torch.Tensor
            Flat unconstrained position, shape ``(D,)``.

        Returns
        -------
        torch.Tensor
            Scalar Jacobian-corrected log-density, or ``-inf`` where
            the position is outside the model's support.

        Raises
        ------
        ValueError
            If ``z`` does not have the registry's flat length, or a plate
            is subsampled, since the potential is the exact log density.
        Exception
            Any error ``log_joint`` raises that does not mark the
            position as outside the support.
        """
        refuse_subsampling(type(self).__name__)
        if not torch.is_grad_enabled() and z.numel():
            # Without a gradient to carry, the layout's graph stands in for
            # the interpreted density.
            replayed = self._graph_log_density(z)
            if replayed is not None:
                return replayed
        self._counts[0] += 1
        try:
            result = self._joint_density(z)
        except (ValueError, RuntimeError) as error:
            if not rejects_position(error):
                raise
            return torch.tensor(float("-inf"), device=z.device, dtype=z.dtype)
        if not torch.isfinite(result):
            return torch.tensor(float("-inf"), device=z.device, dtype=z.dtype)
        return result

    def log_density_batch(self, positions: torch.Tensor) -> torch.Tensor:
        """The log-density of `log_density` at many positions in one pass.

        The program is scored once, with the positions mapped along a
        position axis of their own (`torch.func.vmap`): the bijectors and
        their log-Jacobians, every step, and every site's density are
        computed for all rows together, and a value that depends on no
        latent (a datum, or a step that reads data alone) is computed
        once and shared by the rows. Each row's value is the
        `log_density` of that row up to rounding, and a row outside the
        model's support scores ``-inf`` without affecting the others.
        When a checked factorization aborts the mapped call, score each
        row separately to retain the valid rows and their gradients.

        Every step has to declare that it can be evaluated this way. A
        step whose value is a Python callable the program cannot inspect
        declares it with ``batched=True``
        ([`Let`][quivers.continuous.program_steps.Let],
        [`Score`][quivers.continuous.program_steps.Score]): the callable
        is then called with the position axis leading every value that
        depends on the position, and returns its result the same way. The
        steps the DSL compiles and the distributions of the library carry
        their own declaration.

        Parameters
        ----------
        positions : torch.Tensor
            Flat unconstrained positions, shape ``(B, D)``.

        Returns
        -------
        torch.Tensor
            The Jacobian-corrected log-density of each row, shape
            ``(B,)``, and ``-inf`` at rows outside the model's support.

        Raises
        ------
        ValueError
            If ``positions`` does not have shape ``(B, D)``, or a plate is
            subsampled.
        UnbatchableProgramError
            If a step of the program does not declare that it can be
            evaluated at many positions, or the program is not scored by
            its own steps (its ``log_joint`` is overridden, handlers are
            on the stack, or another evaluator is installed). The error
            names each step and the reason.
        PositionLayoutError
            If a callable declared ``batched`` returns a value that does
            not lead with the position axis.
        Exception
            Any error `log_density` raises at a row, other than one
            marking the row as outside the support.
        """
        dimension = self._registry.total_unconstrained_dim
        if positions.dim() != 2 or int(positions.shape[1]) != dimension:
            raise ValueError(
                f"{type(self).__name__}.log_density_batch: expected positions of "
                f"shape (B, {dimension}), got {tuple(positions.shape)}"
            )
        refuse_subsampling(type(self).__name__)
        given = frozenset((*self._observations, *(fixed_site_values() or {})))
        if given in self._batchable:
            require_own_joint(self._model)
        else:
            require_batchable(self._model, self._registry.names, given)
            self._batchable.add(given)
        self._counts[0] += 1
        outside = positions.new_full((int(positions.shape[0]),), float("-inf"))
        if positions.shape[0] == 0:
            return outside
        try:
            mapped = map_positions(self._joint_density, positions)
        except (ValueError, RuntimeError) as error:
            if isinstance(error, tensor_kernels.SingularSystem):
                return torch.stack(
                    [self.log_density(position) for position in positions]
                )
            if not rejects_position(error):
                raise
            return outside
        inside = mapped.accepted & torch.isfinite(mapped.values)
        return torch.where(inside, mapped.values, outside)

    def _joint_density(self, z: torch.Tensor) -> torch.Tensor:
        """The Jacobian-corrected log joint at a position, unchecked.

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
        Exception
            Any error the program raises at the position.
        """
        trace_side, log_det_total = self._trace_side(z)
        log_p = self._plans.log_joint({**trace_side, **self._observations})
        return log_p.sum() + log_det_total

    def graph_state(self) -> Hashable | None:
        """The Python state a recorded graph of the density depends on.

        Returns
        -------
        Hashable | None
            ``()``: the density is the plan's joint and the log-Jacobian,
            with no other Python state; ``None`` for a subclass that
            replaces a method of this class, whose state it cannot vouch
            for, so the subclass's own methods evaluate every position.
        """
        return () if inherits_behaviour(type(self), PotentialFn) else None

    def _scored(
        self,
        z: torch.Tensor,
        densities: Mapping[str, torch.Tensor],
        log_p: torch.Tensor,
        log_det_total: torch.Tensor,
    ) -> torch.Tensor:
        """The density at a position from the prepared joint's scores there.

        Parameters
        ----------
        z : torch.Tensor
            The position.
        densities : Mapping[str, torch.Tensor]
            The density of each site and binding by label, as
            `JointPlan.score` returns them.
        log_p : torch.Tensor
            The joint of the run, shape ``(1,)``.
        log_det_total : torch.Tensor
            The bijectors' log-Jacobian at the position.

        Returns
        -------
        torch.Tensor
            The scalar `_joint_density` computes from the same scores.
        """
        del z, densities
        return log_p.sum() + log_det_total

    def _density_scores(
        self,
        z: torch.Tensor,
        densities: Mapping[str, torch.Tensor],
        log_p: torch.Tensor,
        log_det_total: torch.Tensor,
    ) -> tuple[torch.Tensor]:
        """`_scored` as the one score a density graph returns.

        Parameters
        ----------
        z : torch.Tensor
            The position.
        densities : Mapping[str, torch.Tensor]
            The density of each site and binding by label.
        log_p : torch.Tensor
            The joint of the run, shape ``(1,)``.
        log_det_total : torch.Tensor
            The bijectors' log-Jacobian at the position.

        Returns
        -------
        tuple[torch.Tensor]
            The density.
        """
        return (self._scored(z, densities, log_p, log_det_total),)

    def _trace_side(
        self, z: torch.Tensor
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Map a flat position to trace-side latent values and the
        total log-Jacobian of the bijectors.

        Parameters
        ----------
        z : torch.Tensor
            Flat unconstrained position, shape ``(D,)``.

        Returns
        -------
        tuple[dict[str, torch.Tensor], torch.Tensor]
            The latent values `LatentRegistry.trace_values` produces
            with a batch of one, and the scalar ``log |det dT/dz|``.
        """
        per_site_unc = self._registry.unflatten_unconstrained(z)
        constrained, log_abs_dets = self._registry.to_constrained(per_site_unc)
        log_det_total = torch.zeros((), device=z.device, dtype=z.dtype)
        for site in self._registry.sites.values():
            log_det_total = log_det_total + log_abs_dets[site.name].sum()
        return self._registry.trace_values(constrained, batch_size=1), log_det_total

    def check_initial(self, z: torch.Tensor) -> torch.Tensor:
        """Score a chain's initial position, raising on any failure.

        Run once before sampling. The program is scored with
        `torch.distributions` validation enabled and no error
        converted, so mismatched row counts, data a score function
        reads that its distribution rejects, and errors in custom
        score functions raise here with their own type. A
        position that scores a non-finite log-density raises, naming
        the sites whose log-density is not finite.

        Parameters
        ----------
        z : torch.Tensor
            Flat unconstrained initial position, shape ``(D,)``.

        Returns
        -------
        torch.Tensor
            The finite scalar Jacobian-corrected log-density at ``z``.

        Raises
        ------
        ValueError
            If the log-density at ``z`` is not finite.
        Exception
            Any error ``log_joint`` raises at ``z``.
        """
        with torch.no_grad(), _distribution_validation():
            trace_side, log_det_total = self._trace_side(z)
            values = {**trace_side, **self._observations}
            result = self._model.log_joint(self._x, values).sum() + log_det_total
            if torch.isfinite(result):
                return result
            recorded = trace(self._model, self._x, observations=values)
        offending = sorted(
            name
            for name, site in recorded.sites.items()
            if not torch.isfinite(site.log_prob).all()
        )
        if not torch.isfinite(log_det_total):
            offending.append("the bijector log-Jacobian")
        raise _NonFiniteInitialDensity(
            f"PotentialFn: the log-density at the initial position is "
            f"{float(result)}; non-finite terms: {', '.join(offending) or 'none recorded'}"
        )

    def value_and_grad(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(log_density, grad_log_density)`` for ``z``.

        One call runs one forward pass of `log_density` and one
        backward pass, and the HMC and NUTS integrators make exactly
        one call per leapfrog step. The gradient is taken against a
        fresh leaf copy of ``z`` with autograd enabled, so the call
        differentiates even inside a ``torch.no_grad()`` block and
        gradient propagation does not leak into the kernel's state.

        For divergent positions (where the log-density is
        ``-inf``), returns a zero gradient: the kernel rejects
        the trajectory in the Metropolis step anyway, and a zero
        gradient keeps the leapfrog integrator from producing NaN
        downstream.

        Parameters
        ----------
        z : torch.Tensor
            Flat unconstrained position, shape ``(D,)``.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            The detached scalar log-density and its detached
            gradient with respect to ``z`` (shape ``(D,)``).

        Raises
        ------
        Exception
            Any error `log_density` propagates: an error from the
            program or its data rather than a position outside the
            support.
        """
        self._counts[1] += 1
        if z.numel() == 0:
            # Every latent is held outside the flat vector (a model a
            # GibbsKernel samples alone): there is nothing to
            # differentiate with respect to.
            with torch.no_grad():
                return self.log_density(z).detach(), torch.zeros_like(z)
        compiled = self._graph_value_and_grad(z)
        if compiled is not None:
            return compiled
        z_leaf = z.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            ld = self.log_density(z_leaf)
            if not torch.isfinite(ld):
                return ld.detach(), torch.zeros_like(z)
            grad = torch.autograd.grad(
                ld, z_leaf, create_graph=False, allow_unused=False
            )[0]
        if grad is None or not torch.isfinite(grad).all():
            return ld.detach(), torch.zeros_like(z)
        return ld.detach(), grad.detach()

    def graph_key(self, z: torch.Tensor) -> Hashable | None:
        """What fixes the density's path at a position, apart from tensor data.

        A function of the density recorded as an aten graph
        (`quivers._aten_graph`) replays for a later position whose key is
        the same: the layouts of the position, the data and the values the
        handlers on the stack fix, the identities of the program's tensors,
        the default dtype, whether distributions validate their arguments,
        and the potential's `graph_state`.

        Parameters
        ----------
        z : torch.Tensor
            Flat unconstrained position.

        Returns
        -------
        Hashable | None
            The key, or ``None`` where no recorded graph may stand in for
            the density: the potential declares no graph state
            (`graph_state`), a datum is not a tensor, a position is being evaluated by a caller that
            needs the interpreted path, the program has no prepared
            joint, or a handler on the stack does more than fix sites.

        Raises
        ------
        ValueError
            If a plate is subsampled, as `log_density` raises it.
        """
        state = self.graph_state()
        if state is None or self._given is None or evaluating():
            return None
        if _machine_obstacle(self._model) is not None:
            return None
        refuse_subsampling(type(self).__name__)
        fixed = fixed_site_values()
        if fixed is None:
            return None
        fixed_layout = given_layout(fixed)
        if fixed_layout is None:
            return None
        return (
            tensor_layout(z),
            self._given,
            fixed_layout,
            self._stamp(),
            torch.get_default_dtype(),
            bool(Distribution._validate_args),
            state,
        )

    def _graph_value_and_grad(
        self, z: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """`value_and_grad` by the position layout's aten graph.

        Parameters
        ----------
        z : torch.Tensor
            Flat unconstrained position, shape ``(D,)``, not empty.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor] | None
            What `value_and_grad` returns, or ``None`` when the exact path
            must evaluate the position.

        Raises
        ------
        ValueError
            If a plate is subsampled, as `log_density` raises it.
        """
        produced = self._graph_run(z, differentiate=True)
        if produced is None:
            return None
        self._counts[0] += 1
        density, gradient = produced
        if not torch.isfinite(density):
            return (
                torch.tensor(float("-inf"), device=z.device, dtype=z.dtype),
                torch.zeros_like(z),
            )
        if not torch.isfinite(gradient).all():
            return density, torch.zeros_like(z)
        return density, gradient

    def _graph_log_density(self, z: torch.Tensor) -> torch.Tensor | None:
        """`log_density` by the position layout's aten graph, without a gradient.

        Parameters
        ----------
        z : torch.Tensor
            Flat unconstrained position, shape ``(D,)``, not empty.

        Returns
        -------
        torch.Tensor | None
            What `log_density` returns, or ``None`` when the exact path
            must evaluate the position.

        Raises
        ------
        ValueError
            If a plate is subsampled, as `log_density` raises it.
        """
        produced = self._graph_run(z, differentiate=False)
        if produced is None:
            return None
        self._counts[0] += 1
        (density,) = produced
        if not torch.isfinite(density):
            return torch.tensor(float("-inf"), device=z.device, dtype=z.dtype)
        return density

    def _graph_run(
        self,
        z: torch.Tensor,
        differentiate: bool,
        label: str = "density",
        scoring: Scoring | None = None,
    ) -> tuple[torch.Tensor, ...] | None:
        """Scores of the position, and a gradient if asked, by an aten graph.

        The scores of the prepared joint at a position (and the gradient of
        the first) are recorded once per `graph_key` and scoring
        (`quivers._aten_graph`), and later
        positions replay the recorded aten calls with no Python in between.
        Where a guard of the graph does not hold (a position the run would
        reject, or that takes another branch), no plan describes the
        layout, or the potential declares no graph state, the caller's
        exact path evaluates the position.

        Parameters
        ----------
        z : torch.Tensor
            Flat unconstrained position, shape ``(D,)``, not empty.
        differentiate : bool
            Also return the gradient of the first score with respect to the
            position.
        label : str
            Names the scoring in the key: graphs of different scorings of
            one layout are kept apart.
        scoring : Scoring | None
            What the graph returns from the position, the prepared joint's
            scores there and the log-Jacobian; ``None`` for the density
            `_scored` computes.

        Returns
        -------
        tuple[torch.Tensor, ...] | None
            The scores, then the gradient when ``differentiate``; ``None``
            when the exact path must evaluate the position.

        Raises
        ------
        ValueError
            If a plate is subsampled, as `log_density` raises it.
        """
        state = self.graph_key(z)
        if state is None:
            return None
        key = (state, label, differentiate)
        scores = scoring if scoring is not None else self._density_scores
        fixed = fixed_site_values() or {}
        names = tuple(self._observations)
        fixed_names = tuple(fixed)
        inputs = (z, *self._observations.values(), *fixed.values())
        if self._graphs.entry(key) is None:
            trace_side, _ = self._trace_side(z.detach())
            plan = self._plans.plan({**trace_side, **self._observations})
            if not isinstance(plan, JointPlan):
                self._graphs.refuse(key, plan)
                return None
        plans = self._plans
        x = self._x

        def density_and_gradient(
            position: torch.Tensor, *given: torch.Tensor
        ) -> tuple[torch.Tensor, ...]:
            """The exact path's density and gradient, without its error handling.

            Parameters
            ----------
            position : torch.Tensor
                The position.
            *given : torch.Tensor
                The observations, then the fixed values, in key order.

            Returns
            -------
            tuple[torch.Tensor, ...]
                The scores, then the gradient when differentiating.

            Raises
            ------
            GraphRefused
                If no plan describes the layout.
            """
            observed = dict(zip(names, given[: len(names)], strict=True))
            held = dict(zip(fixed_names, given[len(names) :], strict=True))
            with torch.set_grad_enabled(differentiate):
                leaf = (
                    position.detach().clone().requires_grad_(True)
                    if differentiate
                    else position
                )
                trace_side, log_det_total = self._trace_side(leaf)
                values = {**trace_side, **observed}
                plan = plans.plan(values)
                if not isinstance(plan, JointPlan):
                    raise GraphRefused(plan)
                scored = scores(leaf, *plan.score(x, values, held), log_det_total)
                if not differentiate:
                    return scored
                gradient = torch.autograd.grad(scored[0], leaf)[0]
            return (*(score.detach() for score in scored), gradient.detach())

        return self._graphs.run(key, density_and_gradient, inputs)

    def value_and_grad_batch(
        self, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The value and gradient of `value_and_grad` at many positions.

        One call runs one `log_density_batch` and one backward pass. Each
        row's gradient is that of its own log-density with respect to its
        own position, and, as in `value_and_grad`, is zero at a row whose
        log-density or gradient is not finite.

        Parameters
        ----------
        positions : torch.Tensor
            Flat unconstrained positions, shape ``(B, D)``.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            The detached log-densities, shape ``(B,)``, and the detached
            gradients, shape ``(B, D)``.

        Raises
        ------
        ValueError
            If ``positions`` does not have shape ``(B, D)``, or a plate is
            subsampled.
        UnbatchableProgramError
            As `log_density_batch` raises it.
        Exception
            Any error `log_density_batch` raises.
        """
        self._counts[1] += 1
        if positions.numel() == 0:
            with torch.no_grad():
                values = self.log_density_batch(positions)
            return values.detach(), torch.zeros_like(positions)
        leaf = positions.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            values = self.log_density_batch(leaf)
            inside = torch.isfinite(values)
            if not bool(inside.any()):
                return values.detach(), torch.zeros_like(positions)
            grad = torch.autograd.grad(values[inside].sum(), leaf)[0]
        usable = inside & torch.isfinite(grad).all(dim=-1)
        return values.detach(), torch.where(
            usable.unsqueeze(-1), grad, torch.zeros_like(grad)
        ).detach()


class MCMCKernel(ABC):
    """Abstract Markov kernel on the flat unconstrained latent
    vector.

    Concrete subclasses implement `init` and `step`.
    Adaptation phases (warmup) typically mutate kernel-internal
    state (step size, mass matrix) and freeze it for the sampling
    phase; the kernel's `is_adapting` flag tracks that.
    """

    is_adapting: bool = False
    _generator: torch.Generator | None = None

    def _set_generator(self, generator: torch.Generator) -> None:
        """Install the chain-local random-number generator.

        `MCMC` calls this before initializing each chain. Keeping the
        generator on the kernel lets concrete kernels route momentum,
        proposal-selection, and acceptance draws through one stream
        without changing the public `step` signature.
        """
        self._generator = generator

    @property
    def gibbs_sites(self) -> frozenset[str]:
        """The latent sites this kernel updates outside the flat vector.

        `MCMC.run` leaves these sites out of the registry, holds their
        values in `KernelState.gibbs_values`, and conditions the
        potential on them. A kernel that moves only the flat vector has
        none; a `GibbsKernel` has its blocks, and a composite kernel the
        union of its components'.
        """
        return frozenset()

    @property
    def host_sites(self) -> frozenset[str]:
        """The Gibbs sites that are host data, not sample sites of the program.

        A subset of `gibbs_sites`. The program declares no distribution
        for such a name: its steps read it as data, the kernel's update
        moves it, and `MCMC` takes each chain's starting value of it
        from the caller. A kernel that updates only sample sites of the
        program has none, and a composite kernel has the union of its
        components'.
        """
        return frozenset()

    def tune(self, population: torch.Tensor) -> None:
        """Tune the kernel to a population of positions.

        A population sampler (`SMC`) calls this after `init`, at every
        temperature, with the current particles; the kernel may set the
        parameters it would otherwise adapt (a metric, a proposal scale)
        from the population's spread. The base implementation leaves the
        kernel as it is.

        Parameters
        ----------
        population : torch.Tensor
            The particles' flat positions, shape ``(N, D)``.
        """
        del population

    def configuration(self) -> dict[str, StateValue]:
        """The kernel's configuration, for telling kernels apart.

        A checkpoint records it and `MCMC.resume` refuses a checkpoint
        written by a kernel whose configuration differs. The base
        implementation records the class; concrete kernels add their
        hyperparameters, and composites their components'.

        Returns
        -------
        dict[str, StateValue]
            The configuration.
        """
        return {"kernel": f"{type(self).__module__}.{type(self).__qualname__}"}

    def state_dict(self) -> dict[str, StateValue]:
        """The kernel's mutable state for one chain.

        Everything a chain's continuation depends on beyond its
        `KernelState` and its generator: whether the kernel is adapting,
        and its adaptation state (step size, metric, schedule
        position). `MCMC` writes it to a checkpoint and restores it with
        `load_state_dict` after `init`, so a resumed chain continues bit
        for bit.

        Returns
        -------
        dict[str, StateValue]
            The state.
        """
        return {"is_adapting": self.is_adapting}

    def load_state_dict(self, state: dict[str, StateValue]) -> None:
        """Restore what `state_dict` returned.

        Called after `init` for the same chain, which has rebuilt the
        kernel's structures for the registry.

        Parameters
        ----------
        state : dict[str, StateValue]
            A dictionary `state_dict` produced.

        Raises
        ------
        ValueError
            If the dictionary lacks an entry or holds one of the wrong
            type.
        """
        flag = state.get("is_adapting")
        if not isinstance(flag, bool):
            raise ValueError(
                f"{type(self).__name__}.load_state_dict: is_adapting must be a bool"
            )
        self.is_adapting = flag

    @staticmethod
    def _evaluate_first(state: KernelState, potential: PotentialFn) -> KernelState:
        """Return the state a transition starts from with its log-density
        and gradient evaluated.

        A transition that reads the density calls this first. The state
        lacks it before the chain's first transition
        (``step_count == 0``: a kernel's `init` does not know the
        potential, so what it puts in the fields is a placeholder) and
        after a transition that left it unevaluated, as a `GibbsKernel`
        does; `KernelState.evaluated` evaluates it then, once.

        Parameters
        ----------
        state : KernelState
            The state a transition starts from.
        potential : PotentialFn
            The target, conditioned on the state's Gibbs values.

        Returns
        -------
        KernelState
            ``state`` when it has its density, otherwise the state with
            it evaluated.

        Raises
        ------
        RuntimeError
            If the density a transition left unevaluated is not finite.
        """
        return state.evaluated(potential)

    @abstractmethod
    def init(
        self,
        registry: LatentRegistry,
        model: MonadicProgram,
        x: torch.Tensor,
        observations: dict[str, torch.Tensor],
        initial_position: torch.Tensor,
    ) -> KernelState:
        """Build the starting `KernelState` from the supplied
        initial flat unconstrained vector. The first transition evaluates
        the initial density and gradient before using them."""

    @abstractmethod
    def step(
        self,
        state: KernelState,
        potential: PotentialFn,
    ) -> KernelState:
        """Advance the chain one Metropolis step. The potential
        function is constructed once per `MCMC.run` and
        re-used across every step / chain."""

    def start_adaptation(self, num_warmup: int) -> None:
        """Enter the adaptation (warmup) phase.

        Parameters
        ----------
        num_warmup : int
            Number of warmup transitions that follow before
            `stop_adaptation`, so that a kernel can lay out a warmup
            schedule.
        """
        del num_warmup
        self.is_adapting = True

    def stop_adaptation(self) -> None:
        """Freeze the kernel's adapted parameters."""
        self.is_adapting = False


def _with_generator[T](generator: torch.Generator | None, draw: Callable[[], T]) -> T:
    """Run a draw that uses Torch's global RNG on a given generator.

    `torch.distributions` samplers and the program's own draws read the
    global generator. The draw runs in a forked global state seeded from
    ``generator``, which then advances by what the draw consumed, so the
    caller's stream is used and the global state is left as it was.

    Parameters
    ----------
    generator : torch.Generator | None
        The CPU generator to draw from; ``None`` draws from a forked
        copy of the global state, leaving it untouched.
    draw : Callable[[], T]
        The draw.

    Returns
    -------
    T
        What ``draw`` returns.
    """
    with torch.random.fork_rng(devices=[]):
        if generator is not None:
            torch.random.set_rng_state(generator.get_state())
        try:
            return draw()
        finally:
            if generator is not None:
                generator.set_state(torch.random.get_rng_state())


__all__ = ["KernelState", "PotentialFn", "MCMCKernel", "StateValue"]
