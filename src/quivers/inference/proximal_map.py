r"""Maximum a posteriori estimation for programs with non-smooth terms.

The estimator minimizes the negative log joint of a program,

.. math::

    \Phi(\theta) = -\log p(\theta, y) = F(\theta) + \sum_k g_k(\theta_{s_k}),

where each :math:`g_k` is the non-smooth part that a term's family declares
([`quivers.inference.proximal`][quivers.inference.proximal]) of a latent site
:math:`s_k`, and :math:`F` is everything else. A term is a latent's own draw
(a Laplace prior), and an observation scored under a family that is not
smooth is part of :math:`F` only when its non-smooth parameters are fixed. Sites with a declared term are optimized in their
own coordinates, so that the proximal operator returns exact zeros and
points on the boundary of a constraint; every other latent is optimized in
the unconstrained coordinates of its support's bijector without the
Jacobian, which leaves the mode in the constrained coordinates unchanged.

When the parameters of every non-smooth term are fixed (data and constants),
the whole vector is updated jointly by the accelerated proximal gradient
method of Auslender and Teboulle in the form of Becker, Candès and Grant
(*Templates for convex cone problems*, 2011,
[doi:10.1007/s12532-011-0029-5](https://doi.org/10.1007/s12532-011-0029-5)),
whose iterates are convex combinations of proximal points and so remain in
the domain of every :math:`g_k`, with Beck and Teboulle's backtracking on
the Lipschitz estimate (2009,
[doi:10.1137/080716542](https://doi.org/10.1137/080716542)) from the
curvature along a first step, and the gradient restart of O'Donoghue and
Candès (2015,
[doi:10.1007/s10208-013-9150-3](https://doi.org/10.1007/s10208-013-9150-3)).
When a term's parameters depend on other latents, the latents are split into
two blocks, the sites with terms and the rest, and updated alternately by
the proximal alternating linearized minimization (PALM) of Bolte, Sabach and
Teboulle (2014, [doi:10.1007/s10107-013-0701-9](https://doi.org/10.1007/s10107-013-0701-9)),
each block by one backtracked proximal gradient step. That needs the
coupling to be smooth in the other block, so a term's parameters may depend
on latents only through the parameters its declaration names smooth
(`ProximalDeclaration.smooth_parameters`).

The estimate is a final proximal gradient step from the last iterate, which
does not increase :math:`\Phi` and sets the exact zeros of the active terms.
Iteration stops when the relative change of the iterate falls below the
tolerance; the norm of the gradient mapping
:math:`L\,\lVert \theta - \operatorname{prox}_{g/L}(\theta - \nabla F(\theta)/L)\rVert`,
which is zero exactly at a stationary point, is reported with the estimate.
"""

from __future__ import annotations

from collections.abc import Mapping
import math

import didactic.api as dx
import torch
from torch import distributions as D

from quivers._values import OPAQUE_BY_IDENTITY, ValueModel
from quivers.continuous.plate import PlateDraw
from quivers.continuous.programs import MonadicProgram
from quivers.effects.joint_plan import JointPlans
from quivers.effects.sites import TorchSampleable
from quivers.effects.trace_types import SampleSite, Trace
from quivers.inference._latent_recording import latent_structure_recording
from quivers.inference.mcmc.kernel import _check_observed_support
from quivers.inference.pathfinder import stream
from quivers.inference.prior import PriorDraws
from quivers.inference.proximal import ProximalTerm, proximal_declaration
from quivers.inference.registry import LatentRegistry, _require_one_run
from quivers.qiec._json import JsonValue
from quivers.inference.trace import trace


class ProximalRefusal(ValueError):
    """A program the proximal estimator cannot minimize, with a code.

    Parameters
    ----------
    code : str
        The refusal's code.
    message : str
        What the program does that the estimator cannot handle.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code


class _Term(ValueModel):
    """A non-smooth term located at a latent site."""

    site: str
    label: str
    family: str
    coupled: bool


class ProximalMAPDraws(PriorDraws):
    """The proximal MAP estimate, read by the fit machinery as one draw.

    Parameters
    ----------
    samples : Mapping[str, torch.Tensor]
        The estimate of each latent site, shape ``(1, 1, *event_shape)``.
    num_samples : int
        One.
    objective : float
        :math:`\\Phi` at the estimate: the negative log joint.
    iterations : int
        Iterations run.
    stopped_by : str
        ``"tolerance"`` or ``"iterations"``.
    gradient_mapping : float
        The norm of the gradient mapping at the estimate.
    lipschitz : float
        The final Lipschitz estimate of the smooth part.
    restarts : int
        Momentum restarts.
    backtracks : int
        Backtracking steps.
    evaluations : int
        Evaluations of the program's log joint.
    scheme : str
        ``"accelerated"`` or ``"alternating"``.
    history : torch.Tensor
        :math:`\\Phi` after each iteration.
    zeros : dict[str, int]
        The number of exact zeros of each site with a term.
    """

    objective: float
    iterations: int
    stopped_by: str
    gradient_mapping: float
    lipschitz: float
    restarts: int
    backtracks: int
    evaluations: int
    scheme: str
    history: torch.Tensor = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    zeros: dict[str, int] = dx.field(default_factory=dict)

    def diagnostics(self) -> dict[str, JsonValue]:
        """The estimate's diagnostics as JSON values.

        Returns
        -------
        dict[str, JsonValue]
            The objective, iteration count, stopping reason, gradient
            mapping, Lipschitz estimate, restart, backtrack and evaluation
            counts, scheme, objective history and zero counts.
        """
        return {
            "objective": self.objective,
            "iterations": self.iterations,
            "stopped_by": self.stopped_by,
            "gradient_mapping": self.gradient_mapping,
            "lipschitz": self.lipschitz,
            "restarts": self.restarts,
            "backtracks": self.backtracks,
            "evaluations": self.evaluations,
            "scheme": self.scheme,
            "history": [float(value) for value in self.history.tolist()],
            "zeros": dict(self.zeros),
        }


def _site_distribution(
    label: str, record: SampleSite
) -> tuple[D.Distribution, tuple[int, ...] | None]:
    """The native law a recorded site was drawn or scored under.

    Parameters
    ----------
    label : str
        The site's label.
    record : SampleSite
        The recorded site.

    Returns
    -------
    tuple[torch.distributions.Distribution, tuple[int, ...] or None]
        The law at the run's parameters, and for a plate the shape its
        value is scored at (None otherwise).

    Raises
    ------
    ProximalRefusal
        With code ``proximal-unknown-family`` when the site's law exposes no
        native distribution, so whether its density is smooth cannot be
        read from its declaration.
    """
    sampleable = record.sampleable
    if not isinstance(sampleable, TorchSampleable):
        raise ProximalRefusal(
            "proximal-unknown-family",
            f"site {label!r} is not drawn from a tensor law, so whether its "
            "density is smooth cannot be read",
        )
    morphism = sampleable.morphism
    try:
        if isinstance(morphism, PlateDraw):
            return morphism.row_distribution(sampleable.input)
        return morphism.sampling_distribution(sampleable.input), None
    except NotImplementedError as error:
        raise ProximalRefusal(
            "proximal-unknown-family",
            f"site {label!r} draws from {type(morphism).__name__}, which "
            "exposes no native distribution, so whether its density is smooth "
            "cannot be read",
        ) from error


def _scored(
    term: ProximalTerm, distribution: D.Distribution, shape: tuple[int, ...] | None
) -> ProximalTerm:
    """A term that reads a site's value at the layout its law scores.

    Parameters
    ----------
    term : ProximalTerm
        The term at the law's own layout.
    distribution : torch.distributions.Distribution
        The law.
    shape : tuple[int, ...] or None
        A plate's scored shape, used when the law's own batch and event
        shape does not hold as many elements as the value.

    Returns
    -------
    ProximalTerm
        The term over values at the solver's layout.
    """
    native = tuple(distribution.batch_shape + distribution.event_shape)

    def arrange(value: torch.Tensor) -> torch.Tensor:
        for layout in (native, shape):
            if layout is not None and value.numel() == math.prod(layout):
                return value.reshape(layout)
        return value

    def proximal(value: torch.Tensor, step: float) -> torch.Tensor:
        result = term.proximal(arrange(value), step)
        if result.numel() != value.numel():
            raise ProximalRefusal(
                "proximal-layout",
                f"the {term.operator} operator maps {tuple(value.shape)} to "
                f"{tuple(result.shape)}; the law's parameters do not match the "
                "site's value",
            )
        return result.reshape(value.shape)

    return ProximalTerm(
        operator=term.operator,
        penalty=lambda value: term.penalty(arrange(value)),
        proximal=proximal,
    )


class _Problem:
    """The objective of one program at one input and data, split for the solver."""

    def __init__(
        self,
        model: MonadicProgram,
        x: torch.Tensor,
        observations: Mapping[str, torch.Tensor],
        registry: LatentRegistry,
        terms: dict[str, list[_Term]],
    ) -> None:
        self.model = model
        self.x = x
        self.observations: dict[str, torch.Tensor] = dict(observations)
        self.registry = registry
        self.terms = terms
        self.plans = JointPlans(model, x)
        self.evaluations = 0
        self.resolution = 0.0
        self.prox_sites = tuple(name for name in registry.names if name in terms)
        self.free_sites = tuple(name for name in registry.names if name not in terms)

    def trace_side(self, values: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Trace-side latent values from the solver's coordinates.

        Parameters
        ----------
        values : Mapping[str, torch.Tensor]
            Sites with terms at their constrained shape; other sites in
            unconstrained coordinates.

        Returns
        -------
        dict[str, torch.Tensor]
            Every latent's value as the program's log joint reads it.
        """
        constrained: dict[str, torch.Tensor] = {}
        for name in self.registry.names:
            site = self.registry[name]
            if name in self.terms:
                constrained[name] = values[name]
            else:
                constrained[name] = site.constrain(values[name])[0]
        return self.registry.trace_values(constrained, batch_size=1)

    def log_joint(self, values: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """The program's log joint at the solver's coordinates.

        Parameters
        ----------
        values : Mapping[str, torch.Tensor]
            The coordinates.

        Returns
        -------
        torch.Tensor
            The scalar log joint.
        """
        self.evaluations += 1
        value = self.plans.log_joint(
            {**self.trace_side(values), **self.observations}
        ).sum()
        self.resolution = max(self.resolution, torch.finfo(value.dtype).eps)
        return value

    def accepts(self, value: float, bound: float, reference: float) -> bool:
        """Whether a trial value satisfies its quadratic upper bound.

        The bound is met up to the rounding of the objective: within eight
        machine epsilons of the precision the log joint is computed in, of
        the larger magnitude of the two objectives. Near a minimizer the
        decrease the bound measures falls below that rounding, and a test
        without the slack rejects every step there and inflates the
        Lipschitz estimate without bound.

        Parameters
        ----------
        value : float
            The smooth part at the trial point.
        bound : float
            Its quadratic upper bound from the base point.
        reference : float
            The smooth part at the base point.

        Returns
        -------
        bool
            Whether the trial point is accepted.
        """
        slack = 8.0 * self.resolution * max(abs(value), abs(reference))
        return math.isfinite(value) and value <= bound + slack

    def proximal_terms(
        self, values: Mapping[str, torch.Tensor]
    ) -> dict[str, list[ProximalTerm]]:
        """The non-smooth terms at the parameters the given values imply.

        Parameters
        ----------
        values : Mapping[str, torch.Tensor]
            The coordinates.

        Returns
        -------
        dict[str, list[ProximalTerm]]
            Each site's terms, at detached parameters.
        """
        with torch.no_grad():
            clamped: dict[str, object] = {
                **self.observations,
                **self.trace_side(values),
            }
            recorded = trace(self.model, self.x, clamped)
        built: dict[str, list[ProximalTerm]] = {}
        for site, located in self.terms.items():
            for term in located:
                law, shape = _site_distribution(term.label, recorded.sites[term.label])
                declared = proximal_declaration(law)
                assert declared is not None and declared[0].term is not None
                built.setdefault(site, []).append(
                    _scored(declared[0].term(declared[1]), declared[1], shape)
                )
        return built


def _locate_terms(recorded: Trace, registry: LatentRegistry) -> dict[str, list[_Term]]:
    """Find every non-smooth term of a run and the latent it acts on.

    Parameters
    ----------
    recorded : Trace
        A run with every latent clamped to a leaf tensor that requires grad.
    registry : LatentRegistry
        The program's latents.

    Returns
    -------
    dict[str, list[_Term]]
        The terms of each latent site that has any.

    Raises
    ------
    ProximalRefusal
        ``proximal-unsupported`` for a term whose family declares no
        operator; ``proximal-nonsmooth-likelihood`` for a non-smooth term
        of data whose parameters depend on latents;
        ``proximal-composite`` for a latent with two non-smooth terms;
        ``proximal-dependent-parameter`` for a term whose non-smooth
        parameter depends on a latent.
    """
    terms: dict[str, list[_Term]] = {}
    for label, record in recorded.sites.items():
        if record.is_deterministic or record.is_structured:
            continue
        distribution, _ = _site_distribution(label, record)
        found = proximal_declaration(distribution)
        if found is None:
            continue
        declaration, base = found
        rough = sorted(
            name
            for name, value in declaration.rough(base).items()
            if value.requires_grad
        )
        if label not in registry:
            if rough:
                raise ProximalRefusal(
                    "proximal-nonsmooth-likelihood",
                    f"observation {label!r} is scored under {declaration.family}, "
                    f"which is not smooth ({declaration.reason}), and its "
                    f"parameters {rough} depend on latents, so the log joint "
                    "is not smooth in them and no proximal operator applies",
                )
            continue
        site = label
        if declaration.term is None:
            raise ProximalRefusal(
                "proximal-unsupported",
                f"site {label!r} is scored under {declaration.family}, whose density "
                f"is not smooth: {declaration.reason}",
            )
        if rough:
            raise ProximalRefusal(
                "proximal-dependent-parameter",
                f"the {declaration.family} term of {site!r} is not smooth in its "
                f"parameters {rough}, which depend on latents; the alternating "
                "scheme needs the coupling between blocks to be smooth",
            )
        try:
            term = declaration.term(base)
        except ValueError as error:
            raise ProximalRefusal(
                "proximal-unsupported",
                f"site {label!r} is scored under {declaration.family}: {error}",
            ) from error
        value = record.value
        assert isinstance(value, torch.Tensor)
        coupled = term.penalty(value.detach()).requires_grad
        if site in terms:
            raise ProximalRefusal(
                "proximal-composite",
                f"latent {site!r} has two non-smooth terms ({terms[site][0].family} "
                f"and {declaration.family}); the proximal operator of their sum is "
                "not declared",
            )
        terms[site] = [
            _Term(site=site, label=label, family=declaration.family, coupled=coupled)
        ]
    return terms


type Point = dict[str, torch.Tensor]


def _combine(a: Point, b: Point, wa: float, wb: float) -> Point:
    return {name: wa * a[name] + wb * b[name] for name in a}


def _squared_distance(a: Point, b: Point) -> float:
    return float(sum((a[name] - b[name]).square().sum() for name in a))


def _squared_norm(a: Point) -> float:
    return float(sum(value.square().sum() for value in a.values()))


def _inner(a: Point, b: Point) -> float:
    return float(sum((a[name] * b[name]).sum() for name in a))


class ProximalMAP(ValueModel):
    """Proximal MAP estimation of a program's latents.

    Parameters
    ----------
    max_iterations : int
        The most iterations.
    tolerance : float
        Iteration stops once the relative change of the iterate, or four
        machine epsilons of its dtype if that is larger,
        :math:`\\lVert\\theta_{k+1}-\\theta_k\\rVert / \\max(1, \\lVert\\theta_{k+1}\\rVert)`,
        is at most this.
    lipschitz : float | None
        The initial Lipschitz estimate of the smooth part's gradient; when
        absent, the curvature along a first unit proximal gradient step.
    backtrack : float
        The factor a rejected step multiplies the estimate by.
    relax : float
        The factor in ``(0, 1]`` each accepted step of the alternating
        scheme multiplies its block's estimate by, so that the step can grow
        again. The accelerated scheme's estimate only grows, since shrinking
        it between momentum steps keeps the iterate from settling.
    restart : bool
        Whether to restart the momentum when the step turns against the
        generalized gradient, :math:`(y_k - \\theta_{k+1})^\\top
        (\\theta_{k+1} - \\theta_k) > 0` (O'Donoghue and Candès's gradient
        scheme).
    seed : int
        The seed of the run that discovers the program's sites.
    """

    max_iterations: int = 5000
    tolerance: float = 1e-10
    lipschitz: float | None = None
    backtrack: float = 2.0
    relax: float = 0.9
    restart: bool = True
    seed: int = 0

    @dx.model_validator()
    def _validate(self) -> None:
        """Check the budgets and factors.

        Raises
        ------
        ValueError
            If a budget is not positive or a factor is out of range.
        """
        if isinstance(self.max_iterations, bool) or self.max_iterations < 1:
            raise ValueError("ProximalMAP: max_iterations must be a positive integer")
        if not (math.isfinite(self.tolerance) and self.tolerance > 0):
            raise ValueError("ProximalMAP: tolerance must be positive and finite")
        if self.lipschitz is not None and not (
            math.isfinite(self.lipschitz) and self.lipschitz > 0
        ):
            raise ValueError("ProximalMAP: lipschitz must be positive and finite")
        if not self.backtrack > 1:
            raise ValueError("ProximalMAP: backtrack must exceed one")
        if not 0 < self.relax <= 1:
            raise ValueError("ProximalMAP: relax must lie in (0, 1]")

    def run(
        self,
        model: MonadicProgram,
        x: torch.Tensor,
        observations: Mapping[str, torch.Tensor],
    ) -> ProximalMAPDraws:
        """Minimize the program's negative log joint.

        Parameters
        ----------
        model : MonadicProgram
            The program.
        x : torch.Tensor
            One-row program input.
        observations : Mapping[str, torch.Tensor]
            Observed values and data.

        Returns
        -------
        ProximalMAPDraws
            The estimate and its diagnostics.

        Raises
        ------
        ProximalRefusal
            If a term is not smooth and declares no operator, or its
            parameters depend on latents in a way the schemes cannot take.
        ValueError
            If the input has several rows, the data lie outside their
            support, or the objective is not finite at the start.
        """
        _require_one_run(x, "ProximalMAP.run")
        _check_observed_support(model, observations, "ProximalMAP.run")
        with torch.random.fork_rng(devices=[]), latent_structure_recording():
            torch.random.set_rng_state(stream(self.seed, -2).get_state())
            data: dict[str, object] = dict(observations)
            recorded = trace(model, x, observations=data)
        registry = LatentRegistry.from_trace(model, recorded)
        start = registry.trace_draw(recorded)
        leaves = {
            name: value.clone().requires_grad_(True) for name, value in start.items()
        }
        clamped: dict[str, object] = {
            **observations,
            **registry.trace_values(leaves, 1),
        }
        with torch.random.fork_rng(devices=[]):
            probed = trace(model, x, clamped)
        terms = _locate_terms(probed, registry)
        problem = _Problem(model, x, observations, registry, terms)
        initial = self._initial(problem, start)
        if any(term.coupled for located in terms.values() for term in located):
            return self._alternating(problem, initial)
        return self._accelerated(problem, initial)

    def _initial(self, problem: _Problem, start: Mapping[str, torch.Tensor]) -> Point:
        """The starting point: zero in every coordinate, then into each domain.

        Parameters
        ----------
        problem : _Problem
            The objective.
        start : Mapping[str, torch.Tensor]
            One draw, fixing each site's shape and dtype.

        Returns
        -------
        Point
            Unconstrained zeros for free sites, and for each site with
            terms the proximal point of zero, which lies in the domain of
            its terms.
        """
        point: Point = {}
        for name in problem.free_sites:
            site = problem.registry[name]
            point[name] = torch.zeros(
                site.unconstrained_shape,
                dtype=start[name].dtype,
                device=start[name].device,
            )
        for name in problem.prox_sites:
            point[name] = torch.zeros_like(start[name])
        proximal = problem.proximal_terms(point)
        for name in problem.prox_sites:
            for term in proximal[name]:
                point[name] = term.proximal(point[name], 1.0)
        return point

    @staticmethod
    def _smooth(
        problem: _Problem,
        point: Point,
        proximal: Mapping[str, list[ProximalTerm]],
        *,
        gradient: bool,
    ) -> tuple[float, Point]:
        """The smooth part :math:`F` and, on request, its gradient.

        Parameters
        ----------
        problem : _Problem
            The objective.
        point : Point
            The coordinates.
        proximal : Mapping[str, list[ProximalTerm]]
            The non-smooth terms.
        gradient : bool
            Whether to compute the gradient.

        Returns
        -------
        tuple[float, Point]
            :math:`F` and its gradient (empty without ``gradient``).

        Raises
        ------
        ValueError
            If :math:`F` is not finite at the point.
        """
        if not gradient:
            with torch.no_grad():
                value = -problem.log_joint(point) - _penalty(point, proximal)
            return float(value), {}
        leaves = {
            name: value.detach().requires_grad_(True) for name, value in point.items()
        }
        value = -problem.log_joint(leaves) - _penalty(leaves, proximal)
        grads = torch.autograd.grad(value, list(leaves.values()), allow_unused=True)
        result = {
            name: torch.zeros_like(leaves[name]) if grad is None else grad
            for name, grad in zip(leaves, grads, strict=True)
        }
        return float(value.detach()), result

    @staticmethod
    def _prox(
        point: Point,
        proximal: Mapping[str, list[ProximalTerm]],
        step: float,
    ) -> Point:
        return {
            name: (
                proximal[name][0].proximal(value, step) if name in proximal else value
            )
            for name, value in point.items()
        }

    def _accelerated(self, problem: _Problem, initial: Point) -> ProximalMAPDraws:
        """Run the accelerated scheme on the whole vector.

        Parameters
        ----------
        problem : _Problem
            The objective.
        initial : Point
            The starting point.

        Returns
        -------
        ProximalMAPDraws
            The estimate.

        Raises
        ------
        ValueError
            If the objective is not finite at the start.
        """
        proximal = problem.proximal_terms(initial)
        x = {name: value.detach() for name, value in initial.items()}
        z = dict(x)
        theta = 1.0
        lip = (
            self._secant(problem, x, proximal, tuple(x))
            if self.lipschitz is None
            else self.lipschitz
        )
        f_x, _ = self._smooth(problem, x, proximal, gradient=False)
        phi_x = f_x + float(_penalty(x, proximal))
        if not math.isfinite(phi_x):
            raise ValueError(
                "ProximalMAP: the negative log joint is not finite at the starting point"
            )
        history: list[float] = []
        restarts = backtracks = iterations = 0
        stopped = "iterations"
        for iterations in range(1, self.max_iterations + 1):
            previous_lip = lip
            while True:
                # The estimate only grows, as in Beck and Teboulle's
                # backtracking; the weight for a step that changed from
                # 1 / previous_lip to 1 / lip keeps the O(1/k^2) rate.
                theta_new = (
                    1.0
                    if iterations == 1
                    else 2.0
                    / (1.0 + math.sqrt(1.0 + 4.0 * (lip / previous_lip) / theta**2))
                )
                y = _combine(x, z, 1.0 - theta_new, theta_new)
                f_y, g_y = self._smooth(problem, y, proximal, gradient=True)
                step = 1.0 / (theta_new * lip)
                z_new = self._prox(_combine(z, g_y, 1.0, -step), proximal, step)
                x_new = _combine(x, z_new, 1.0 - theta_new, theta_new)
                f_new, _ = self._smooth(problem, x_new, proximal, gradient=False)
                difference = {name: x_new[name] - y[name] for name in y}
                bound = (
                    f_y
                    + _inner(g_y, difference)
                    + 0.5 * lip * _squared_norm(difference)
                )
                if problem.accepts(f_new, bound, f_y):
                    break
                lip *= self.backtrack
                backtracks += 1
            phi_new = f_new + float(_penalty(x_new, proximal))
            change = math.sqrt(_squared_distance(x_new, x)) / max(
                1.0, math.sqrt(_squared_norm(x_new))
            )
            # O'Donoghue and Candes's gradient restart: the generalized
            # gradient at y, a positive multiple of y - x_new, makes an acute
            # angle with the step, so the momentum carries the iterate uphill.
            momentum = _inner(
                {name: y[name] - x_new[name] for name in y},
                {name: x_new[name] - x[name] for name in y},
            )
            if self.restart and momentum > 0:
                z = dict(x_new)
                theta = 1.0
                restarts += 1
            else:
                z = z_new
                theta = theta_new
            x, phi_x = x_new, phi_new
            history.append(phi_x)
            if change <= _floor(self.tolerance, x):
                stopped = "tolerance"
                break
        estimate, phi, mapping, lip, extra = self._final_step(problem, x, proximal, lip)
        history.append(phi)
        return self._result(
            problem,
            estimate,
            proximal,
            objective=phi,
            iterations=iterations,
            stopped_by=stopped,
            gradient_mapping=mapping,
            lipschitz=lip,
            restarts=restarts,
            backtracks=backtracks + extra,
            scheme="accelerated",
            history=history,
        )

    def _gradient_step(
        self,
        problem: _Problem,
        point: Point,
        proximal: Mapping[str, list[ProximalTerm]],
        lip: float,
        block: tuple[str, ...],
    ) -> tuple[Point, float, float, int]:
        """One backtracked proximal gradient step on a block of coordinates.

        Parameters
        ----------
        problem : _Problem
            The objective.
        point : Point
            The current point.
        proximal : Mapping[str, list[ProximalTerm]]
            The non-smooth terms at the point's parameters.
        lip : float
            The block's Lipschitz estimate.
        block : tuple[str, ...]
            The coordinates the step moves.

        Returns
        -------
        tuple[Point, float, float, int]
            The new point, the smooth part there, the accepted Lipschitz
            estimate, and the number of backtracks.
        """
        f_x, g_x = self._smooth(problem, point, proximal, gradient=True)
        backtracks = 0
        while True:
            step = 1.0 / lip
            moved = {name: point[name] - step * g_x[name] for name in block}
            moved = self._prox(
                moved, {k: v for k, v in proximal.items() if k in block}, step
            )
            candidate = {**point, **moved}
            f_new, _ = self._smooth(problem, candidate, proximal, gradient=False)
            difference = {name: candidate[name] - point[name] for name in block}
            bound = (
                f_x
                + _inner({n: g_x[n] for n in block}, difference)
                + 0.5 * lip * _squared_norm(difference)
            )
            if problem.accepts(f_new, bound, f_x):
                return candidate, f_new, lip, backtracks
            lip *= self.backtrack
            backtracks += 1

    def _secant(
        self,
        problem: _Problem,
        point: Point,
        proximal: Mapping[str, list[ProximalTerm]],
        block: tuple[str, ...],
    ) -> float:
        """A starting Lipschitz estimate: the curvature along a first unit step.

        The gradient's change over the proximal gradient step of unit length
        from the point, divided by that step's length, is the curvature of
        the smooth part along the step, a lower bound of its Lipschitz
        constant that backtracking then raises as the iterates need.

        Parameters
        ----------
        problem : _Problem
            The objective.
        point : Point
            The starting point.
        proximal : Mapping[str, list[ProximalTerm]]
            The non-smooth terms.
        block : tuple[str, ...]
            The coordinates the estimate is for.

        Returns
        -------
        float
            The estimate; ``1`` when the unit step does not move the block,
            which is then stationary, or the smooth part has no curvature
            along it.
        """
        if not block:
            return 1.0
        _, gradient = self._smooth(problem, point, proximal, gradient=True)
        moved = self._prox(
            {name: point[name] - gradient[name] for name in block},
            {name: terms for name, terms in proximal.items() if name in block},
            1.0,
        )
        stepped = {**point, **moved}
        length = math.sqrt(_squared_distance(moved, {n: point[n] for n in block}))
        if length == 0.0:
            return 1.0
        _, after = self._smooth(problem, stepped, proximal, gradient=True)
        change = math.sqrt(
            _squared_distance(
                {n: after[n] for n in block}, {n: gradient[n] for n in block}
            )
        )
        curvature = change / length
        return curvature if curvature > 0.0 and math.isfinite(curvature) else 1.0

    def _final_step(
        self,
        problem: _Problem,
        point: Point,
        proximal: Mapping[str, list[ProximalTerm]],
        lip: float,
    ) -> tuple[Point, float, float, float, int]:
        """The proximal gradient step that gives the estimate.

        Parameters
        ----------
        problem : _Problem
            The objective.
        point : Point
            The last iterate.
        proximal : Mapping[str, list[ProximalTerm]]
            The non-smooth terms.
        lip : float
            The Lipschitz estimate.

        Returns
        -------
        tuple[Point, float, float, float, int]
            The estimate, :math:`\\Phi` there, the gradient mapping norm,
            the Lipschitz estimate, and the number of backtracks.
        """
        everything = tuple(point)
        estimate, f_new, lip, backtracks = self._gradient_step(
            problem, point, proximal, lip, everything
        )
        mapping = lip * math.sqrt(_squared_distance(estimate, point))
        phi = f_new + float(_penalty(estimate, proximal))
        return estimate, phi, mapping, lip, backtracks

    def _alternating(self, problem: _Problem, initial: Point) -> ProximalMAPDraws:
        """Run PALM over the block of sites with terms and the rest.

        Parameters
        ----------
        problem : _Problem
            The objective.
        initial : Point
            The starting point.

        Returns
        -------
        ProximalMAPDraws
            The estimate.
        """
        blocks = (problem.prox_sites, problem.free_sites)
        x = {name: value.detach() for name, value in initial.items()}
        lips = [
            (
                self._secant(problem, x, problem.proximal_terms(x), block)
                if self.lipschitz is None
                else self.lipschitz
            )
            for block in blocks
        ]
        history: list[float] = []
        backtracks = iterations = 0
        stopped = "iterations"
        proximal = problem.proximal_terms(x)
        for iterations in range(1, self.max_iterations + 1):
            previous = x
            for index, block in enumerate(blocks):
                if not block:
                    continue
                proximal = problem.proximal_terms(x)
                lips[index] *= self.relax
                x, _, lips[index], extra = self._gradient_step(
                    problem, x, proximal, lips[index], block
                )
                backtracks += extra
            proximal = problem.proximal_terms(x)
            f_x, _ = self._smooth(problem, x, proximal, gradient=False)
            history.append(f_x + float(_penalty(x, proximal)))
            change = math.sqrt(_squared_distance(x, previous)) / max(
                1.0, math.sqrt(_squared_norm(x))
            )
            if change <= _floor(self.tolerance, x):
                stopped = "tolerance"
                break
        estimate, phi, mapping, lip, extra = self._final_step(
            problem, x, proximal, max(lips)
        )
        history.append(phi)
        return self._result(
            problem,
            estimate,
            proximal,
            objective=phi,
            iterations=iterations,
            stopped_by=stopped,
            gradient_mapping=mapping,
            lipschitz=lip,
            restarts=0,
            backtracks=backtracks + extra,
            scheme="alternating",
            history=history,
        )

    @staticmethod
    def _result(
        problem: _Problem,
        estimate: Point,
        proximal: Mapping[str, list[ProximalTerm]],
        *,
        objective: float,
        iterations: int,
        stopped_by: str,
        gradient_mapping: float,
        lipschitz: float,
        restarts: int,
        backtracks: int,
        scheme: str,
        history: list[float],
    ) -> ProximalMAPDraws:
        samples: dict[str, torch.Tensor] = {}
        for name in problem.registry.names:
            site = problem.registry[name]
            value = (
                estimate[name]
                if name in proximal
                else site.constrain(estimate[name])[0]
            )
            samples[name] = value.detach().reshape(1, 1, *site.constrained_shape)
        return ProximalMAPDraws(
            samples=samples,
            num_samples=1,
            objective=objective,
            iterations=iterations,
            stopped_by=stopped_by,
            gradient_mapping=gradient_mapping,
            lipschitz=lipschitz,
            restarts=restarts,
            backtracks=backtracks,
            evaluations=problem.evaluations,
            scheme=scheme,
            history=torch.tensor(history, dtype=torch.float64),
            zeros={
                name: int((estimate[name] == 0).sum()) for name in problem.prox_sites
            },
        )


def _floor(tolerance: float, point: Point) -> float:
    """The tolerance, no finer than the iterate's precision resolves.

    Parameters
    ----------
    tolerance : float
        The requested relative change.
    point : Point
        The iterate.

    Returns
    -------
    float
        The larger of the tolerance and four machine epsilons of the
        iterate's coarsest floating dtype.

    Raises
    ------
    ValueError
        If the iterate holds no floating tensor.
    """
    epsilons = [
        torch.finfo(value.dtype).eps
        for value in point.values()
        if value.dtype.is_floating_point
    ]
    if not epsilons:
        raise ValueError("ProximalMAP: the iterate holds no floating coordinate")
    return max(tolerance, 4.0 * max(epsilons))


def _penalty(
    point: Mapping[str, torch.Tensor], proximal: Mapping[str, list[ProximalTerm]]
) -> torch.Tensor:
    """The sum of the non-smooth parts at a point.

    Parameters
    ----------
    point : Mapping[str, torch.Tensor]
        The coordinates.
    proximal : Mapping[str, list[ProximalTerm]]
        The terms of each site.

    Returns
    -------
    torch.Tensor
        :math:`\\sum_k g_k(\\theta_{s_k})`.
    """
    total = torch.zeros((), dtype=torch.float64)
    for name, located in proximal.items():
        for term in located:
            total = total + term.penalty(point[name])
    return total


__all__ = [
    "ProximalMAP",
    "ProximalMAPDraws",
    "ProximalRefusal",
]
