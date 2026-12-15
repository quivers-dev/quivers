"""The inference methods an experiment's ``infer`` clause can name.

Each method is declared once, as an `ExperimentMethod`: its name, what it
produces (a *run* of the entry on the reference machine, or a *fit* of a
program's posterior), its options with their types and defaults, and how
it is built from them. An experiment names a method and sets some of its
options; the rest take their declared defaults, and the experiment's hash
reads every option after defaults are applied, so writing a default out
does not change the hash. `register_method` adds a method.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Literal

import didactic.api as dx

from quivers._values import OPAQUE_BY_IDENTITY, ValueModel
from quivers.inference import MCMC, NUTSKernel
from quivers.inference.pathfinder import Pathfinder
from quivers.inference.proximal_map import ProximalMAP
from quivers.inference.modes import ModeSettings
from quivers.inference.simulation import (
    ABCRejection,
    ABCSMC,
    DISTANCES,
    SimulationRefusal,
    SyntheticLikelihood,
    parse_summaries,
)
from quivers.inference.smc import SMC
from quivers.modeling.methods import (
    LaplaceMethod,
    MCMCMethod,
    ModeMethod,
    PathfinderMethod,
    ProximalMAPMethod,
    SimulationMethod,
    SMCMethod,
    VariationalMethod,
)
from quivers.modeling.model import InferenceMethod, ModelFit
from quivers.qiec.numbers import NumberDomain

type OptionValue = int | float | bool | str | None
"""The value of one method option; None for an absent optional bound."""

type MethodKind = Literal["run", "fit", "learn"]
"""What a method produces: a run of the entry or a fit of a program."""


class MethodOption(dx.Model):
    """One option of an inference method.

    Parameters
    ----------
    name : str
        The option's name in an ``infer`` clause.
    type : Literal["int", "float", "bool", "string"]
        Its value type.
    default : OptionValue
        The value an experiment that omits it gets; None when the option is
        an optional bound.
    minimum : float | None
        The least value it accepts, or None.
    maximum : float | None
        The greatest value it accepts, or None.
    strict : bool
        Whether the bounds themselves are refused, so the option lies in
        the open interval between them.
    choices : tuple[str, ...]
        For a string option, the values it accepts; any string when empty.
    description : str
        What it sets.
    """

    name: str
    type: Literal["int", "float", "bool", "string"]
    default: OptionValue = None
    minimum: float | None = None
    maximum: float | None = None
    strict: bool = False
    choices: tuple[str, ...] = ()
    description: str = ""

    def admits(self, value: float) -> bool:
        """Whether a number lies within the option's bounds.

        Parameters
        ----------
        value : float
            The number.

        Returns
        -------
        bool
            True when it is above the minimum and below the maximum (or
            equal to them, unless the bounds are strict).
        """
        if self.minimum is not None and (
            value <= self.minimum if self.strict else value < self.minimum
        ):
            return False
        return self.maximum is None or (
            value < self.maximum if self.strict else value <= self.maximum
        )

    def bounds(self) -> str:
        """The option's bounds as they are stated in a refusal.

        Returns
        -------
        str
            ``at least m``, ``at most M``, ``in [m, M]``, or the open forms.
        """
        low, high = self.minimum, self.maximum
        if low is not None and high is not None:
            left, right = ("(", ")") if self.strict else ("[", "]")
            return f"in {left}{low:g}, {high:g}{right}"
        if low is not None:
            return f"{'above' if self.strict else 'at least'} {low:g}"
        assert high is not None
        return f"{'below' if self.strict else 'at most'} {high:g}"


class RunSettings(dx.Model):
    """How a run method invokes the entry on the reference machine.

    Parameters
    ----------
    fuel : int | None
        The step budget, or None for none.
    numbers : NumberDomain
        The number domain the run computes in.
    """

    fuel: int | None = None
    numbers: NumberDomain = dx.field(default_factory=NumberDomain)


type FitBuilder = Callable[[Mapping[str, OptionValue], int], InferenceMethod[ModelFit]]
"""Builds a fit method from its options and the experiment's seed."""

type RunBuilder = Callable[[Mapping[str, OptionValue]], RunSettings]
"""Builds a run's settings from its options."""


class ExperimentMethod(ValueModel):
    """An inference method an experiment can name.

    Parameters
    ----------
    name : str
        Its name in an ``infer`` clause.
    kind : MethodKind
        Whether it runs the entry or fits a program.
    options : tuple[MethodOption, ...]
        Its options.
    description : str
        What it does.
    build_run : RunBuilder | None
        For a run method, the settings builder, compared by identity.
    build_fit : FitBuilder | None
        For a fit method, the inference method builder, compared by identity.
    """

    name: str
    kind: MethodKind
    options: tuple[MethodOption, ...] = ()
    description: str = ""
    build_run: RunBuilder | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    build_fit: FitBuilder | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_IDENTITY
    )

    def option(self, name: str) -> MethodOption | None:
        """One option by name.

        Parameters
        ----------
        name : str
            The option's name.

        Returns
        -------
        MethodOption | None
            The option, or None when the method has none of that name.
        """
        return next((item for item in self.options if item.name == name), None)


_METHODS: dict[str, ExperimentMethod] = {}


def register_method(method: ExperimentMethod) -> None:
    """Make an inference method nameable in ``infer`` clauses.

    Parameters
    ----------
    method : ExperimentMethod
        The method.

    Raises
    ------
    ValueError
        If a method of that name exists, or the method's builder does not
        match its kind.
    """
    if method.name in _METHODS:
        raise ValueError(f"an inference method {method.name!r} is already registered")
    if (method.kind == "run") != (method.build_run is not None) or (
        method.kind == "fit"
    ) != (method.build_fit is not None):
        raise ValueError(
            f"method {method.name!r} of kind {method.kind} needs exactly the "
            f"build_{method.kind} builder"
        )
    _METHODS[method.name] = method


def experiment_method(name: str) -> ExperimentMethod | None:
    """A registered method by name.

    Parameters
    ----------
    name : str
        The method's name.

    Returns
    -------
    ExperimentMethod | None
        The method, or None.
    """
    return _METHODS.get(name)


def experiment_methods() -> tuple[ExperimentMethod, ...]:
    """Every registered method.

    Returns
    -------
    tuple[ExperimentMethod, ...]
        The methods, sorted by name.
    """
    return tuple(_METHODS[name] for name in sorted(_METHODS))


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


def _flag(options: Mapping[str, OptionValue], name: str) -> bool:
    value = options[name]
    if not isinstance(value, bool):
        raise TypeError(f"option {name} is {value!r}, not a Boolean")
    return value


def _text(options: Mapping[str, OptionValue], name: str) -> str:
    value = options[name]
    if not isinstance(value, str):
        raise TypeError(f"option {name} is {value!r}, not a string")
    return value


def _summaries(options: Mapping[str, OptionValue]) -> tuple[str, ...]:
    value = options["summary"]
    if value is None:
        raise SimulationRefusal(
            "sbi-no-summary",
            "simulation-based inference compares data through summaries: set "
            'summary = "<report>, ..." to the program\'s report bindings',
        )
    return parse_summaries(_text(options, "summary"))


def _fuel(options: Mapping[str, OptionValue]) -> int | None:
    value = options["fuel"]
    return None if value is None else _integer(options, "fuel")


_FUEL = MethodOption(
    name="fuel",
    type="int",
    minimum=1,
    description="the reference machine's step budget; unbounded when absent",
)

register_method(
    ExperimentMethod(
        name="sample",
        kind="run",
        options=(_FUEL,),
        description="run the entry once on the reference machine, drawing "
        "every site not given a value from the experiment's seed",
        build_run=lambda options: RunSettings(fuel=_fuel(options)),
    )
)
register_method(
    ExperimentMethod(
        name="exact",
        kind="run",
        options=(_FUEL,),
        description="evaluate a computation entry on the reference machine "
        "with its reals computed exactly as rationals",
        build_run=lambda options: RunSettings(
            fuel=_fuel(options), numbers=NumberDomain.exact()
        ),
    )
)
register_method(
    ExperimentMethod(
        name="nuts",
        kind="fit",
        options=(
            MethodOption(
                name="warmup",
                type="int",
                default=500,
                minimum=0,
                description="warmup transitions per chain",
            ),
            MethodOption(
                name="draws",
                type="int",
                default=1000,
                minimum=1,
                description="retained draws per chain",
            ),
            MethodOption(
                name="chains",
                type="int",
                default=4,
                minimum=1,
                description="independent chains",
            ),
        ),
        description="sample the posterior with the No-U-Turn sampler",
        build_fit=lambda options, seed: MCMCMethod(
            sampler=MCMC(
                NUTSKernel(),
                num_warmup=_integer(options, "warmup"),
                num_samples=_integer(options, "draws"),
                num_chains=_integer(options, "chains"),
                seed=seed,
            )
        ),
    )
)
register_method(
    ExperimentMethod(
        name="svi",
        kind="fit",
        options=(
            MethodOption(
                name="steps",
                type="int",
                default=1000,
                minimum=0,
                description="optimization steps",
            ),
            MethodOption(
                name="learning_rate",
                type="float",
                default=0.01,
                minimum=0.0,
                description="the Adam learning rate",
            ),
            MethodOption(
                name="draws",
                type="int",
                default=1000,
                minimum=1,
                description="posterior draws taken from the fitted guide",
            ),
        ),
        description="fit a mean-field normal guide by stochastic variational inference",
        build_fit=lambda options, seed: VariationalMethod(
            num_steps=_integer(options, "steps"),
            learning_rate=_real(options, "learning_rate"),
            seed=seed,
        ),
    )
)
register_method(
    ExperimentMethod(
        name="pathfinder",
        kind="fit",
        options=(
            MethodOption(
                name="paths",
                type="int",
                default=4,
                minimum=1,
                description="independent L-BFGS paths",
            ),
            MethodOption(
                name="draws",
                type="int",
                default=1000,
                minimum=1,
                description="approximate posterior draws",
            ),
        ),
        description="fit by multi-path Pathfinder variational inference",
        build_fit=lambda options, seed: PathfinderMethod(
            pathfinder=Pathfinder(
                num_paths=_integer(options, "paths"),
                num_draws=_integer(options, "draws"),
                num_psis_draws=_integer(options, "draws"),
                seed=seed,
            )
        ),
    )
)


_ITERATIONS = MethodOption(
    name="iterations",
    type="int",
    default=1000,
    minimum=1,
    description="the largest number of L-BFGS iterations of the mode search",
)
_TOLERANCE = MethodOption(
    name="tolerance",
    type="float",
    default=1e-6,
    minimum=0.0,
    strict=True,
    description="the mode is accepted when no gradient entry exceeds it",
)
_INIT_RADIUS = MethodOption(
    name="init_radius",
    type="float",
    default=2.0,
    minimum=0.0,
    description="the initial point is uniform on [-r, r] in every "
    "unconstrained coordinate",
)


def _mode_settings(
    options: Mapping[str, OptionValue], seed: int, *, jacobian: bool
) -> ModeSettings:
    return ModeSettings(
        iterations=_integer(options, "iterations"),
        tolerance=_real(options, "tolerance"),
        init_radius=_real(options, "init_radius"),
        jacobian=jacobian,
        seed=seed,
    )


register_method(
    ExperimentMethod(
        name="map",
        kind="fit",
        options=(
            _ITERATIONS,
            _TOLERANCE,
            _INIT_RADIUS,
            MethodOption(
                name="jacobian",
                type="bool",
                default=False,
                description="maximize the density of the unconstrained "
                "coordinates rather than the joint of the parameters as declared",
            ),
        ),
        description="find the posterior mode (maximum a posteriori estimate) by L-BFGS",
        build_fit=lambda options, seed: ModeMethod(
            settings=_mode_settings(options, seed, jacobian=_flag(options, "jacobian"))
        ),
    )
)
register_method(
    ExperimentMethod(
        name="laplace",
        kind="fit",
        options=(
            _ITERATIONS,
            _TOLERANCE,
            _INIT_RADIUS,
            MethodOption(
                name="draws",
                type="int",
                default=1000,
                minimum=1,
                description="independent draws from the Gaussian approximation",
            ),
        ),
        description="approximate the posterior by a Gaussian at the mode of the "
        "unconstrained coordinates, with the exact Hessian",
        build_fit=lambda options, seed: LaplaceMethod(
            settings=_mode_settings(options, seed, jacobian=True),
            draws=_integer(options, "draws"),
        ),
    )
)
register_method(
    ExperimentMethod(
        name="smc",
        kind="fit",
        options=(
            MethodOption(
                name="particles",
                type="int",
                default=1024,
                minimum=2,
                description="the population size, which is the number of draws",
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
                description="adaptation transitions of the pilot run that tunes "
                "the kernel at each temperature",
            ),
        ),
        description="sample the posterior by likelihood-tempered sequential Monte "
        "Carlo, estimating the evidence",
        build_fit=lambda options, seed: SMCMethod(
            sampler=SMC(
                NUTSKernel(),
                num_particles=_integer(options, "particles"),
                num_mcmc_steps=_integer(options, "steps"),
                target_ess=_real(options, "target_ess"),
                num_pilot_steps=_integer(options, "pilot"),
                seed=seed,
            )
        ),
    )
)

register_method(
    ExperimentMethod(
        name="proximal_map",
        kind="fit",
        options=(
            MethodOption(
                name="iterations",
                type="int",
                default=5000,
                minimum=1,
                description="the largest number of proximal gradient iterations",
            ),
            MethodOption(
                name="tolerance",
                type="float",
                default=1e-10,
                minimum=0.0,
                strict=True,
                description="iteration stops once the relative change of the "
                "estimate is at most this",
            ),
            MethodOption(
                name="lipschitz",
                type="float",
                minimum=0.0,
                strict=True,
                description="the initial estimate of the Lipschitz constant of "
                "the smooth part's gradient, which backtracking raises; when "
                "absent, the curvature along a first step",
            ),
            MethodOption(
                name="restart",
                type="bool",
                default=True,
                description="restart the momentum when the objective rises or the "
                "step turns against it",
            ),
        ),
        description="find the posterior mode of a program whose non-smooth terms "
        "declare proximal operators, by accelerated proximal gradient with exact "
        "zeros",
        build_fit=lambda options, seed: ProximalMAPMethod(
            estimator=ProximalMAP(
                max_iterations=_integer(options, "iterations"),
                tolerance=_real(options, "tolerance"),
                lipschitz=(
                    None
                    if options["lipschitz"] is None
                    else _real(options, "lipschitz")
                ),
                restart=_flag(options, "restart"),
                seed=seed,
            )
        ),
    )
)

_SUMMARY = MethodOption(
    name="summary",
    type="string",
    description="the program's report bindings that summarize the data, "
    "separated by commas",
)
_DISTANCE = MethodOption(
    name="distance",
    type="string",
    default="scaled",
    choices=DISTANCES,
    description="how simulated summaries are compared with the observed ones: "
    "euclidean, l1, scaled by their median absolute deviation, or mahalanobis",
)

register_method(
    ExperimentMethod(
        name="abc",
        kind="fit",
        options=(
            _SUMMARY,
            _DISTANCE,
            MethodOption(
                name="simulations",
                type="int",
                default=100_000,
                minimum=1,
                description="prior draws simulated",
            ),
            MethodOption(
                name="draws",
                type="int",
                default=1000,
                minimum=1,
                description="the draws nearest the data that are kept",
            ),
            MethodOption(
                name="batch",
                type="int",
                default=10_000,
                minimum=1,
                description="simulations run together",
            ),
        ),
        description="approximate the posterior by rejection ABC, keeping the prior "
        "draws whose simulated summaries lie nearest the observed ones",
        build_fit=lambda options, seed: SimulationMethod(
            estimator=ABCRejection(
                summaries=_summaries(options),
                distance=_text(options, "distance"),
                simulations=_integer(options, "simulations"),
                draws=_integer(options, "draws"),
                batch=_integer(options, "batch"),
                seed=seed,
            )
        ),
    )
)
register_method(
    ExperimentMethod(
        name="abc_smc",
        kind="fit",
        options=(
            _SUMMARY,
            _DISTANCE,
            MethodOption(
                name="particles",
                type="int",
                default=1000,
                minimum=2,
                description="the population size, which is the number of draws",
            ),
            MethodOption(
                name="alpha",
                type="float",
                default=0.5,
                minimum=0.0,
                maximum=1.0,
                strict=True,
                description="the fraction of live particles each round's "
                "tolerance keeps",
            ),
            MethodOption(
                name="min_acceptance",
                type="float",
                default=0.015,
                minimum=0.0,
                maximum=1.0,
                description="the move acceptance rate below which the sampler stops",
            ),
            MethodOption(
                name="epsilon",
                type="float",
                default=0.0,
                minimum=0.0,
                description="a target tolerance at which the sampler stops; zero "
                "for none",
            ),
            MethodOption(
                name="rounds",
                type="int",
                default=100,
                minimum=1,
                description="the most rounds",
            ),
        ),
        description="approximate the posterior by adaptive sequential Monte Carlo "
        "ABC with a shrinking tolerance",
        build_fit=lambda options, seed: SimulationMethod(
            estimator=ABCSMC(
                summaries=_summaries(options),
                distance=_text(options, "distance"),
                particles=_integer(options, "particles"),
                alpha=_real(options, "alpha"),
                min_acceptance=_real(options, "min_acceptance"),
                epsilon=_real(options, "epsilon"),
                rounds=_integer(options, "rounds"),
                seed=seed,
            )
        ),
    )
)
register_method(
    ExperimentMethod(
        name="synthetic_likelihood",
        kind="fit",
        options=(
            _SUMMARY,
            MethodOption(
                name="simulations",
                type="int",
                default=200,
                minimum=2,
                description="simulations per likelihood estimate, more than the "
                "number of summary values",
            ),
            MethodOption(
                name="chains",
                type="int",
                default=4,
                minimum=1,
                description="independent chains",
            ),
            MethodOption(
                name="warmup",
                type="int",
                default=1000,
                minimum=0,
                description="adaptation iterations per chain",
            ),
            MethodOption(
                name="draws",
                type="int",
                default=1000,
                minimum=1,
                description="retained draws per chain",
            ),
        ),
        description="sample the posterior under the Gaussian synthetic likelihood "
        "of the summaries by pseudo-marginal random-walk Metropolis",
        build_fit=lambda options, seed: SimulationMethod(
            estimator=SyntheticLikelihood(
                summaries=_summaries(options),
                simulations=_integer(options, "simulations"),
                chains=_integer(options, "chains"),
                warmup=_integer(options, "warmup"),
                draws=_integer(options, "draws"),
                seed=seed,
            )
        ),
    )
)

register_method(
    ExperimentMethod(
        name="learn",
        kind="learn",
        description="execute a checked finite edit/proof learning plan",
    )
)


__all__ = [
    "ExperimentMethod",
    "FitBuilder",
    "MethodKind",
    "MethodOption",
    "OptionValue",
    "RunBuilder",
    "RunSettings",
    "experiment_method",
    "experiment_methods",
    "register_method",
]
