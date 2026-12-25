"""A program answers a question about itself alike on either runtime.

Inference reads more of a program than its density: whether it has plates,
the support of each site, whether its values can be scored many at a time.
Each test here compiles one program to native steps and to its checked
computation, asks both, and holds the answers equal.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import pytest
import torch
from tests.dsl._checked_runtime import checked_program
from tests.dsl.test_scan_program_cells import KNOWN_STATE_SPACE

from quivers.continuous.inline import family_support
from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads
from quivers.effects import subsample
from quivers.effects.batching import batching_obstacles
from quivers.effects.program_module import once_sites
from quivers.experiments.evidence import (
    EvidenceEstimate,
    _bridge,
    _laplace,
    _smc,
)
from quivers.experiments.methods import OptionValue
from quivers.inference import MCMC, SMC, HMCKernel
from quivers.inference.lifts import bayesian_lift_parameters
from quivers.inference.mcmc import MetropolisKernel, PotentialFn, RandomWalkProposal
from quivers.inference.modes import program_potential
from quivers.inference.pathfinder import Pathfinder
from quivers.inference.proximal_map import ProximalMAP
from quivers.inference.registry import LatentRegistry
from quivers.inference.simulation import Simulator
from quivers.inference.trace import trace
from quivers.modeling import MCMCMethod, Model, ModelFit
from quivers.qiec.families import FAMILIES
from quivers.transpile.family_meta import FAMILY_META

INPUT = torch.zeros(1, 1)
"""One run of a program over a one-dimensional domain."""


def _source(law: str, plate: str = " : Row") -> str:
    """A program with one latent and one observation.

    Parameters
    ----------
    law : str
        The observation's law, which may read ``a``, the latent.
    plate : str
        The observation's plate.

    Returns
    -------
    str
        The module.
    """
    return (
        "object R : Real 1\nobject Row : FinSet 4\n\n"
        "program p : R -> R\n"
        "    let a <- sample Normal(loc=0.0, scale=1.0)\n"
        "    let positive = exp(a)\n"
        f"    observe y{plate} <- {law}\n"
        "    return a\n\nexport p\n"
    )


def _both(source: str) -> tuple[MonadicProgram, MonadicProgram]:
    """A program as native steps and as its checked computation.

    Parameters
    ----------
    source : str
        The module.

    Returns
    -------
    tuple[MonadicProgram, MonadicProgram]
        The native program and the checked one.
    """
    native = loads(source).morphism
    assert type(native) is MonadicProgram
    return native, checked_program(source)


def _consumers() -> dict[
    str, Callable[[MonadicProgram, dict[str, torch.Tensor]], object]
]:
    """Everything that conditions a program on data, by the name it reports.

    Returns
    -------
    dict[str, Callable[[MonadicProgram, dict[str, torch.Tensor]], object]]
        The consumers, each run far enough to read its data.
    """

    def potential(program: MonadicProgram, data: dict[str, torch.Tensor]) -> object:
        """Build a potential from a registry recorded at sound data."""
        sound = {"y": torch.ones_like(data["y"])}
        registry = LatentRegistry.from_trace(program, trace(program, INPUT, sound))
        return PotentialFn(program, registry, INPUT, data)

    return {
        "MCMC.run": lambda program, data: MCMC(
            HMCKernel(step_size=0.1, num_steps=1), num_warmup=1, num_samples=1, seed=0
        ).run(program, INPUT, data),
        "PotentialFn": potential,
        "program_potential": lambda program, data: program_potential(
            program, INPUT, data, 0
        ),
        "Pathfinder.run": lambda program, data: Pathfinder(
            num_paths=1, num_draws=5
        ).run(program, INPUT, data),
        "ProximalMAP.run": lambda program, data: ProximalMAP().run(
            program, INPUT, data
        ),
        "Simulator": lambda program, data: Simulator(program, INPUT, data, ()),
        "SMC.run": lambda program, data: SMC(
            MetropolisKernel(RandomWalkProposal(0.5)), num_particles=4, seed=0
        ).run(program, INPUT, data),
    }


@pytest.mark.parametrize("consumer", sorted(_consumers()))
@pytest.mark.parametrize(
    ("bad", "said"),
    [
        (0.0, "outside the support"),
        (-1.0, "outside the support"),
        (float("nan"), "non-finite"),
    ],
)
def test_every_consumer_refuses_data_outside_a_support(
    consumer: str, bad: float, said: str
) -> None:
    # a Frechet density answers -inf or nan here, where torch's own families
    # raise, so nothing but the support check refuses the datum
    source = _source("Frechet(scale=positive, concentration=2.0)")
    data = {"y": torch.tensor([1.0, 2.0, bad, 1.5])}
    messages = []
    for program in _both(source):
        with pytest.raises(ValueError, match=said) as refused:
            _consumers()[consumer](program, data)
        assert str(refused.value).startswith(f"{consumer}: observed site 'y'")
        messages.append(str(refused.value))
    assert messages[0] == messages[1]


POINTS = (-1.0, 0.0, 0.5, 1.0, 2.0, 2.5, 7.0)
"""Values on both sides of every bound the laws below have."""


@pytest.mark.parametrize(
    "law",
    [
        "Normal(loc=a, scale=1.0)",
        "HalfNormal(scale=1.5)",
        "HalfNormal(scale=positive)",
        "HalfCauchy(scale=1.5)",
        "HalfCauchy(scale=positive)",
        "HalfStudentT(df=3.0, scale=1.0)",
        "HalfStudentT(df=3.0, scale=positive)",
        "Gamma(concentration=2.0, rate=positive)",
        "Beta(concentration1=2.0, concentration0=positive)",
        "Bernoulli(logits=a)",
        "Poisson(rate=positive)",
        "BetaBinomial(total_count=5, concentration1=1.0, concentration0=positive)",
        "Uniform(low=0.0, high=2.0)",
        "Uniform(low=a, high=9.0)",
        "TruncatedNormal(mu=a, sigma=1.0, low=0.0, high=2.0)",
        "TruncatedNormal(mu=0.0, sigma=1.0, low=0.0, high=positive)",
        "Restrict(base=Normal(loc=a, scale=1.0), low=0.0, high=2.0)",
        "Restrict(base=Gamma(concentration=2.0, rate=positive), high=2.0)",
        "Truncate(base=Gamma(concentration=2.0, rate=1.0), low=0.5, high=positive)",
        "Mixture(weights=[0.5, 0.5], components=[Normal(loc=a, scale=1.0), "
        "Normal(loc=0.0, scale=2.0)])",
    ],
)
def test_a_law_has_one_support_on_both_runtimes(law: str) -> None:
    verdicts = []
    for program in _both(_source(law)):
        assert {"a", "y"} <= program.site_names()
        support = program.site_support("y")
        assert support is not None
        verdicts.append(
            [bool(support.check(torch.full((4,), point)).all()) for point in POINTS]
        )
    assert verdicts[0] == verdicts[1]


def test_a_declared_family_states_its_support_on_both_runtimes() -> None:
    law = "Decay(rate=positive)"
    declared = (
        "distribution Decay(rate : Real) [rate=positive, support=positive] : Real\n"
        "    define log_density(y : Real) : Real !{} =\n"
        "        return log(rate) - rate * y\n\n"
    )
    for program in _both(declared + _source(law)):
        support = program.site_support("y")
        assert support is not None
        assert support.check(torch.tensor([-1.0, 1.0])).tolist() == [False, True]


def test_a_scanned_observation_is_checked_and_scored_alike() -> None:
    drivers = torch.tensor([[[0.5], [1.0], [-0.3]]])
    observed = torch.tensor([[0.2], [0.4], [0.1]])
    states = torch.tensor([[0.3], [0.6], [0.2]])
    native, checked = _both(KNOWN_STATE_SPACE)
    assert {"s", "o"} <= native.site_names()
    assert {"s", "o"} <= checked.site_names()
    stacked = {"o": observed[None], "s": states[None]}
    expected = native.log_joint(drivers, stacked)
    torch.testing.assert_close(checked.log_joint(drivers, stacked), expected)
    torch.testing.assert_close(
        checked.log_joint(drivers, {"o": observed, "s": states}), expected
    )
    for program in (native, checked):
        with pytest.raises(ValueError, match="observed site 'o' holds non-finite"):
            program_potential(program, drivers, {"o": observed[None] * torch.nan}, 0)


@pytest.mark.parametrize("plate", [" : Row", ""])
def test_a_lift_takes_the_same_number_of_rows(plate: str) -> None:
    data = {"y": torch.tensor([0.5, 1.0, 2.0, 3.0]) if plate else torch.tensor([0.5])}
    programs = _both(_source("Normal(loc=a, scale=1.0)", plate))
    assert [program.has_plates() for program in programs] == [bool(plate)] * 2

    def lift(program: MonadicProgram, rows: int) -> MonadicProgram:
        """Lift a program over an input of some rows."""
        lifted, _, _ = bayesian_lift_parameters(
            program, torch.zeros(rows, 1), data, additional_latents={"a": ()}
        )
        return lifted

    scores = []
    for program in programs:
        if plate:
            with pytest.raises(ValueError, match="the input has 2 rows"):
                lift(program, 2)
        rows = 1 if plate else 2
        lifted = lift(program, rows)
        (latent,) = once_sites(lifted)
        scores.append(lifted.log_joint(INPUT, {latent: torch.tensor([[0.3]])}))
    torch.testing.assert_close(scores[0], scores[1])


def test_values_under_return_labels_score_alike() -> None:
    data = {"y": torch.tensor([0.5, 1.0, 2.0, 3.0])}
    source = _source("Normal(loc=a, scale=1.0)")
    native, checked = _both(
        source.replace("p : R -> R", "p : R -> R * R").replace(
            "return a", "return (location: a, spread: positive)"
        )
    )
    expected = native.log_joint(INPUT, {**data, "a": torch.tensor([0.3])})
    for program in (native, checked):
        torch.testing.assert_close(
            program.log_joint(INPUT, {**data, "location": torch.tensor([0.3])}),
            expected,
        )


def test_a_checked_program_says_why_it_scores_no_part_of_a_plate() -> None:
    _, checked = _both(_source("Normal(loc=a, scale=1.0)"))
    data = {"y": torch.zeros(4), "a": torch.tensor([0.3])}
    with subsample("Row", torch.tensor([0, 1])):
        with pytest.raises(ValueError, match="'p' runs its checked computation"):
            checked.log_joint(INPUT, data)


def test_a_question_only_steps_answer_is_refused() -> None:
    native, checked = _both(_source("Normal(loc=a, scale=1.0)"))
    assert native.no_steps is None
    assert batching_obstacles(native, ("a",), ("y",)) == ()
    (obstacle,) = batching_obstacles(checked, ("a",), ("y",))
    assert "'p' runs its checked computation" in obstacle.reason
    with pytest.raises(TypeError, match="has no steps to read"):
        _ = checked.steps
    with pytest.raises(TypeError, match="has no steps to read"):
        once_sites(checked)


@pytest.mark.parametrize("family", ["HalfNormal", "HalfCauchy", "HalfStudentT"])
def test_a_family_on_the_half_line_states_one_closed_support(family: str) -> None:
    degrees = "df=3.0, " if family == "HalfStudentT" else ""
    supports = [
        loads(_source(f"{family}({degrees}scale={scale})")).morphism.site_support("y")
        for scale in ("1.5", "positive")
    ]
    record = FAMILY_META[family].distribution_class
    assert FAMILIES[family].support == "nonnegative"
    for support in (*supports, family_support(family, {}), record.support):
        inside = support.check(torch.tensor([-0.5, 0.0, 0.5]))
        assert inside.tolist() == [False, True, True]


@pytest.mark.parametrize("checked", [False, True], ids=["native", "checked"])
@pytest.mark.parametrize("rate", ["1.5", "positive"], ids=["literal", "computed"])
@pytest.mark.parametrize(
    ("family", "admits_zero"),
    [("Exponential(rate={})", True), ("Gamma(concentration=2.0, rate={})", False)],
)
def test_only_a_law_of_finite_density_at_zero_admits_it(
    family: str, admits_zero: bool, rate: str, checked: bool
) -> None:
    source = _source(family.format(rate))
    program = checked_program(source) if checked else loads(source).morphism
    support = program.site_support("y")
    inside = support.check(torch.tensor([-0.5, 0.0, 0.5]))
    assert inside.tolist() == [False, admits_zero, True]


VALUES = torch.tensor([0.5, 1.0, 2.0, 3.0])
"""Observations of ``y ~ N(a, 1)`` with ``a ~ N(0, 1)``."""

EXACT = float(
    torch.distributions.MultivariateNormal(
        torch.zeros(4), torch.eye(4) + torch.ones(4, 4)
    ).log_prob(VALUES)
)
"""Their log evidence, the density of ``y ~ N(0, I + 11')``."""


@pytest.fixture(scope="module")
def fits() -> list[ModelFit]:
    """One sampler's fit of one model on each runtime.

    Returns
    -------
    list[ModelFit]
        The native program's fit and the checked one's.
    """
    source = _source("Normal(loc=a, scale=1.0)")
    found = []
    for checked in (False, True):
        with pytest.MonkeyPatch.context() as patched:
            if checked:
                patched.setattr(
                    "quivers.dsl.compiler.programs._uses_checked_tensors",
                    lambda *_, **__: True,
                )
            fitted = Model(source).fit(
                {"y": VALUES},
                input=INPUT,
                method=MCMCMethod(
                    sampler=MCMC(
                        HMCKernel(step_size=0.3, num_steps=4),
                        num_warmup=100,
                        num_samples=600,
                        num_chains=1,
                        seed=3,
                    )
                ),
            )
        program = fitted.model.require_tensor_program()
        assert (program.no_steps is not None) is checked
        found.append(fitted)
    return found


# each tolerance bounds the estimator's own error: none for Laplace, whose
# posterior is Gaussian; the bridge's 600 draws; the spread of 100 particles
@pytest.mark.parametrize(
    ("estimate", "options", "tolerance"),
    [
        (
            _laplace,
            {"iterations": 100, "tolerance": 1e-5, "init_radius": 1.0},
            1e-3,
        ),
        (_bridge, {"method": "normal", "repetitions": 1, "maxiter": 200}, 0.1),
        (
            _smc,
            {"particles": 100, "steps": 1, "target_ess": 0.5, "pilot": 3, "runs": 1},
            0.4,
        ),
    ],
    ids=["laplace", "bridge", "smc"],
)
def test_evidence_agrees_on_both_runtimes(
    fits: list[ModelFit],
    estimate: Callable[[ModelFit, Mapping[str, OptionValue], int], EvidenceEstimate],
    options: Mapping[str, OptionValue],
    tolerance: float,
) -> None:
    native, checked = (estimate(fitted, options, 0).log_evidence for fitted in fits)
    assert native == pytest.approx(checked, abs=1e-3)
    assert native == pytest.approx(EXACT, abs=tolerance)
