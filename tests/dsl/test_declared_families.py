"""Distribution families declared in QVR, on the reference machine.

A ``distribution`` declaration gives a family by its members. These tests
score a declared family against its closed form, sample it and compare the
draws' moments, and show each way a declaration is refused.
"""

from __future__ import annotations

import math
import statistics
from pathlib import Path

import pytest
import torch

from quivers._aten_graph import AtenGraph
from quivers._traced import TracedGraph
from quivers.continuous.declared_checks import check_declared_family
from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads as load_qvr
from quivers.dsl import lower_flat_to_qiec
from quivers.dsl.modules import interpret, interpret_source, load_file_graph
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.effects.joint_plan import _JOINT_GRAPHS, JointPlan, compiled_joint
from quivers.inference.prior import PriorDraws
from quivers.modeling import Model
from quivers.qiec import KernelError, QiecModule
from quivers.qiec.execution import ExecutionFailure, run_named
from quivers.qiec.program_runtime import (
    computation_runtime,
    run_program,
    sample_program,
)
from quivers.qiec.serialization import dumps, loads

HALF_LOG_TWO_PI = 0.5 * math.log(2.0 * math.pi)

FAMILY = """instance random : Random

distribution Shifted(loc : Real, scale : Real) [scale=positive] : Real
    define log_density(y : Real) : Real !{} =
        let z = (y - loc) / scale
        return -0.5 * z * z - log(scale) - 0.9189385332046727
    define sample() : Real !{random} =
        let e <- perform random.sample[Real](site("e"), Normal(loc=0.0, scale=1.0))
        return loc + scale * e
"""

PROGRAMS = """
object Row : FinSet 3
object One : FinSet 1
program score(y : Real[Fin Row]) : Row -> Real 1
    let mu <- sample Normal(loc=0.0, scale=1.0)
    observe y : Row <- Shifted(loc=mu, scale=2.0)
    return mu
program draw() : One -> Real 1
    let w <- sample Shifted(loc=3.0, scale=0.5)
    return w
export score
export draw
"""


def _lower(source: str) -> QiecModule:
    """Lower and check a module."""
    return lower_flat_to_qiec(
        interpret_source(source), module_name="declared", file_path="declared.qvr"
    )


def _normal(x: float, loc: float, scale: float) -> float:
    """The normal log density, written out."""
    return -0.5 * ((x - loc) / scale) ** 2 - math.log(scale) - HALF_LOG_TWO_PI


def test_a_declared_family_scores_by_its_log_density() -> None:
    """Each plate row is scored by the declared density at its parameters."""
    module = _lower(FAMILY + PROGRAMS)
    assert [family.name for family in module.declared_families] == ["Shifted"]
    y = [1.5, -0.25, 4.0]
    run = run_program(module, "score", data={"y": y}, sites={"mu": 0.3})
    expected = _normal(0.3, 0.0, 1.0) + sum(_normal(v, 0.3, 2.0) for v in y)
    assert float(run.log_joint) == pytest.approx(expected, rel=1e-12)


def test_a_declared_family_samples_by_its_sampler_as_one_site() -> None:
    """Draws follow the sampler, and its inner draw records no site."""
    module = _lower(FAMILY + PROGRAMS)
    draws = [
        float(torch.as_tensor(sample_program(module, "draw", data={}).value))
        for _ in range(2000)
    ]
    # The mean of 2000 draws of N(3, 0.5) lies within 4 standard errors.
    assert statistics.mean(draws) == pytest.approx(3.0, abs=4 * 0.5 / math.sqrt(2000))
    assert statistics.stdev(draws) == pytest.approx(0.5, rel=0.08)
    run = sample_program(module, "draw", data={})
    # The joint is the declared density of the one site; a recorded inner
    # draw would add its own normal density.
    assert float(run.log_joint) == pytest.approx(
        _normal(float(torch.as_tensor(run.value)), 3.0, 0.5), rel=1e-12
    )


def test_a_declared_family_crosses_the_wire() -> None:
    """The module item and its members survive serialization."""
    module = _lower(FAMILY + PROGRAMS)
    restored = loads(dumps(module))
    assert isinstance(restored, QiecModule)
    assert restored.declared_families == module.declared_families


@pytest.mark.parametrize(
    ("source", "fragment"),
    [
        (
            FAMILY.replace("define log_density(y : Real)", "define log_mass(y : Real)"),
            "must give log_density",
        ),
        (
            FAMILY.replace(
                "define log_density(y : Real) : Real",
                "define log_density(y : Int) : Real",
            ),
            "must take the declaration's binders",
        ),
        (
            FAMILY.replace("[scale=positive]", "[width=positive]"),
            "takes the options",
        ),
        (
            FAMILY.replace(
                "define log_density(y : Real) : Real !{} =\n        let z = (y - loc) / scale",
                "define log_density(y : Real) : Real !{random} =\n"
                '        let u <- perform random.sample[Real](site("u"), '
                "Normal(loc=0.0, scale=1.0))\n        let z = (y - loc) / scale + 0.0 * u",
            ),
            "may perform no effects",
        ),
        (
            FAMILY.replace(
                "distribution Shifted(loc : Real, scale : Real)",
                "distribution Shifted[n : Nat](loc : Real, scale : Real)",
            ),
            "no shape fixes 'n'; write the static arguments [n]",
        ),
    ],
    ids=[
        "no-density",
        "wrong-point-type",
        "unknown-option",
        "effectful-density",
        "unfixed-binder",
    ],
)
def test_malformed_declarations_are_refused(source: str, fragment: str) -> None:
    """Each malformed declaration is refused with a message naming the fault."""
    with pytest.raises((QiecDiagnosticError, KernelError)) as raised:
        _lower(source + PROGRAMS)
    assert fragment in str(raised.value)


def test_the_compiled_runtime_scores_a_declared_family_with_its_gradient() -> None:
    """The compiled log joint and its gradient in ``mu`` are the closed form."""
    y = [1.5, -0.25, 4.0]
    mu = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
    trace = Model(FAMILY + PROGRAMS, entry="score").bind({"y": y}).trace({"mu": mu})
    assert trace.log_joint is not None
    joint = trace.log_joint.sum()
    expected = _normal(0.3, 0.0, 1.0) + sum(_normal(v, 0.3, 2.0) for v in y)
    assert float(joint) == pytest.approx(expected, rel=1e-12)
    (gradient,) = torch.autograd.grad(joint, mu)
    # d/dmu of N(mu; 0, 1) + sum N(y; mu, 2) is -mu + sum(y - mu) / 4.
    assert float(gradient) == pytest.approx(
        -0.3 + sum(v - 0.3 for v in y) / 4.0, rel=1e-12
    )


@pytest.mark.parametrize("mapped", [False, True], ids=["pointwise", "mapped"])
def test_the_compiled_runtime_replays_a_declared_family_on_its_plate(
    mapped: bool,
) -> None:
    """Both execution paths replay a declared density at fresh inputs."""
    family = FAMILY.replace("/ scale", "/ abs(scale)") if mapped else FAMILY
    program = load_qvr(family + PROGRAMS.removesuffix("export draw\n")).morphism
    assert isinstance(program, MonadicProgram)
    y = torch.tensor([1.5, -0.25, 4.0], dtype=torch.float64)
    x = torch.zeros(1, 1, dtype=torch.float64)
    values = {"y": y, "mu": torch.zeros(1, dtype=torch.float64)}
    with torch.no_grad():
        plan = compiled_joint(program, x, values)
        assert isinstance(plan, JointPlan)
        for mu in (0.3, -0.2, 1.1):
            values["mu"] = torch.tensor([mu], dtype=torch.float64)
            actual = float(program.log_joint(x, values).sum())
            expected = _normal(mu, 0.0, 1.0) + sum(
                _normal(float(point), mu, 2.0) for point in y
            )
            assert actual == pytest.approx(expected, rel=1e-12)

    (entry,) = _JOINT_GRAPHS.entries(plan).values()
    if not mapped:
        assert isinstance(entry, TracedGraph)
        return
    assert isinstance(entry, str) and "maps a function over positions" in entry
    replays = _JOINT_GRAPHS._refused.graphs(plan)
    assert replays is not None
    (graph,) = replays._graphs.values()
    assert isinstance(graph, AtenGraph)


def test_replayed_pointwise_density_keeps_its_plate_domain_error() -> None:
    """A diagnostic in a replacement point uses the mapped member's check."""
    family = FAMILY.replace("- log(scale)", "+ log(y) - log(scale)")
    program = load_qvr(family + PROGRAMS.removesuffix("export draw\n")).morphism
    assert isinstance(program, MonadicProgram)
    x = torch.zeros(1, 1, dtype=torch.float64)
    values = {"y": torch.tensor([1.5, 0.25, 4.0]), "mu": torch.tensor([0.1])}
    assert torch.isfinite(program.log_joint(x, values)).all()
    values["y"] = torch.tensor([1.5, -0.25, 4.0])
    with pytest.raises(
        (ValueError, RuntimeError), match="log is applied outside its domain"
    ):
        program.log_joint(x, values)


def test_the_compiled_runtime_samples_a_declared_family_by_its_sampler() -> None:
    """Compiled draws have the sampler's mean and spread."""
    draws = (
        Model(FAMILY + PROGRAMS, entry="draw")
        .bind({})
        .prior_draws(num_samples=2000, seed=0)
    )
    assert isinstance(draws, PriorDraws)
    values = draws.samples["w"].double().reshape(-1)
    assert float(values.mean()) == pytest.approx(3.0, abs=4 * 0.5 / math.sqrt(2000))
    assert float(values.std()) == pytest.approx(0.5, rel=0.08)


UNSAMPLED = FAMILY.replace("    define sample() : Real !{random} =\n", "").replace(
    '        let e <- perform random.sample[Real](site("e"), Normal(loc=0.0, scale=1.0))\n'
    "        return loc + scale * e\n",
    "",
)


def test_a_family_without_a_sampler_is_observed_on_both_runtimes() -> None:
    """A declaration may give only a density: observing it scores by it."""
    assert "define sample" not in UNSAMPLED
    y = [1.5, -0.25, 4.0]
    expected = _normal(0.3, 0.0, 1.0) + sum(_normal(v, 0.3, 2.0) for v in y)
    source = UNSAMPLED + PROGRAMS
    reference = run_program(_lower(source), "score", data={"y": y}, sites={"mu": 0.3})
    assert float(reference.log_joint) == pytest.approx(expected, rel=1e-12)
    trace = (
        Model(source, entry="score")
        .bind({"y": y})
        .trace({"mu": torch.tensor(0.3, dtype=torch.float64)})
    )
    assert trace.log_joint is not None
    assert float(trace.log_joint.sum()) == pytest.approx(expected, rel=1e-12)


def test_drawing_from_a_family_without_a_sampler_is_refused() -> None:
    """A draw needs the sampler the declaration does not give."""
    with pytest.raises(ExecutionFailure, match="declares no sample member"):
        sample_program(_lower(UNSAMPLED + PROGRAMS), "draw", data={})


POINT = """instance random : Random

distribution Point(value : Real) : Real
    define log_density(y : Real) : Real !{} =
        return log(select(y == value, 1.0, 0.0))
    define sample() : Real !{random} =
        return value

object One : FinSet 1
object Row : FinSet 3
program one(at : Real) : One -> Real 1
    let w <- sample Point(value=at)
    return w
program many(at : Real[Fin Row]) : Row -> Real 1
    let w : Row <- sample Point(value=at)
    return w
export one
export many
"""


@pytest.mark.parametrize("row", ["!{random}", "!{}"])
def test_a_sampler_that_draws_nothing_gives_a_point_mass(row: str) -> None:
    """Every draw is the returned value, on both runtimes and over a plate."""
    source = POINT.replace("!{random}", row)
    module = _lower(source)
    run = sample_program(module, "one", data={"at": 2.5})
    assert float(torch.as_tensor(run.value)) == 2.5
    assert float(run.log_joint) == 0.0
    plate = sample_program(module, "many", data={"at": [0.5, -1.0, 4.0]})
    assert torch.as_tensor(plate.value).tolist() == [0.5, -1.0, 4.0]
    draws = (
        Model(source, entry="one").bind({"at": 2.5}).prior_draws(num_samples=5, seed=0)
    )
    assert isinstance(draws, PriorDraws)
    assert draws.samples["w"].reshape(-1).tolist() == [2.5] * 5


def test_a_pure_sampler_keeps_its_row_across_the_wire() -> None:
    """The module records what the sampler may perform and what it does."""
    module = _lower(POINT)
    sampler = next(item for item in module.computations if item.name == "Point.sample")
    assert [entry.effect.name for entry in sampler.type.effects.entries] == ["Random"]
    assert loads(dumps(module)) == module


@pytest.mark.parametrize(
    ("source", "message"),
    [
        (
            FAMILY.replace("!{random}", "!{}"),
            r"body has effect row !\{random : Random\}, not declared row !\{\}",
        ),
        (
            "instance random : Random\ndefine f(x : Real) : Real !{random} =\n"
            "    return x\n",
            r"body has effect row !\{\}, not declared row !\{random : Random\}",
        ),
    ],
    ids=["a sampler exceeding its row", "a computation outside a declaration"],
)
def test_only_a_sampler_row_is_a_bound(source: str, message: str) -> None:
    """A sampler may perform less than its row, and nothing may perform more."""
    with pytest.raises(QiecDiagnosticError, match=message):
        _lower(source)


MARGINALIZED = """import std.weights as Weights

instance random : Random

object Trial : FinSet 1
object ResponseCode : Int
object Trials : FinSet 4
object Side : FinSet 2

program coin(bias : Real, y : Fin Side) : Trial -> Side
    let prior = [0.5, 0.5]
    marginalize z : Side <- Categorical(probs=prior)
        let first = select(z == 0, 1.0 - bias, 0.5)
        let second = select(z == 0, bias, 0.5)
        let law = [first, second]
        observe y <- Categorical(probs=law)
    return y

define weighed(bias : Real, y : Fin Side) : (Fin 2) * LogWeight !{} =
    handle score with Weights.weigh[Fin 2] in
        coin(bias, y)

define mass(bias : Real, y : Int) : Real !{} =
    let run <- weighed(bias, from_int[Fin 2](y))
    return exp(weight_value(run[1]))

distribution Flip(bias : Real) [bias=unit_interval, support=boolean] : Int
    define log_density(y : Int) : Real !{} =
        let m <- mass(bias, y)
        return log(m)

program flipped(y : Int) : Trial -> ResponseCode
    observe y <- Flip(bias=0.25)
    return y

program many(y : Int[Fin Trials], bias : Real[Fin Trials]) : Trials -> ResponseCode
    observe y : Trials <- Flip(bias=bias)
    return y

define observed(y : Int) : Int * LogWeight !{} =
    handle score with Weights.weigh[Int] in
        flipped(y)

define read(y : Int) : Real !{} =
    let run <- observed(y)
    return exp(weight_value(run[1]))

export flipped
export many
export read
"""


def test_a_density_may_marginalize_a_latent() -> None:
    """The handlers a density's own run installs are served wherever it runs."""
    module = _lower(MARGINALIZED)
    # Half the mass is the biased coin's and half the fair one's.
    expected = {0: 0.5 * 0.75 + 0.25, 1: 0.5 * 0.25 + 0.25}
    for y, mass in expected.items():
        for name, arguments in (("mass", (0.25, y)), ("read", (y,))):
            result = run_named(
                module, name, arguments, runtime=computation_runtime(module, name)
            )
            value = float(torch.as_tensor(result.value))
            assert value == pytest.approx(mass, abs=1e-15)
        run = run_program(module, "flipped", data={"y": y}, sites={})
        assert float(run.log_joint) == pytest.approx(math.log(mass), rel=1e-12)
        trace = Model(MARGINALIZED, entry="flipped").bind({"y": y}).trace({})
        assert trace.log_joint is not None
        assert float(trace.log_joint.sum()) == pytest.approx(math.log(mass), rel=1e-6)


def test_a_marginalizing_density_scores_a_plate() -> None:
    """Each position is marginalized at its own parameter, on both runtimes."""
    y, bias = [0, 1, 1, 0], [0.1, 0.2, 0.9, 0.6]
    expected = sum(
        math.log(0.5 * (b if v else 1.0 - b) + 0.25)
        for v, b in zip(y, bias, strict=True)
    )
    data = {"y": y, "bias": bias}
    run = run_program(_lower(MARGINALIZED), "many", data=data, sites={})
    assert float(run.log_joint) == pytest.approx(expected, rel=1e-12)
    trace = Model(MARGINALIZED, entry="many").bind(data).trace({})
    assert trace.log_joint is not None
    assert float(trace.log_joint.sum()) == pytest.approx(expected, rel=1e-6)


def test_a_marginalizing_density_is_checked() -> None:
    """The consistency checks run the density's handlers as a program does."""
    check_declared_family(
        _lower(MARGINALIZED), "Flip", {"bias": 0.25}
    ).raise_for_failures()


def test_a_declared_family_is_a_law_value_in_a_signature() -> None:
    """A ``define`` returning ``Sampleable[Real]`` builds one, and a step observes it."""
    source = (
        FAMILY
        + """
define law(m : Real) : Sampleable[Real] !{} =
    return Shifted(loc=m, scale=2.0)

object Row : FinSet 3
program score(y : Real[Fin Row]) : Row -> Real 1
    let mu <- sample Normal(loc=0.0, scale=1.0)
    observe y : Row <- law(mu)
    return mu
export score
"""
    )
    y = [1.5, -0.25, 4.0]
    expected = _normal(0.3, 0.0, 1.0) + sum(_normal(v, 0.3, 2.0) for v in y)
    reference = run_program(_lower(source), "score", data={"y": y}, sites={"mu": 0.3})
    assert float(reference.log_joint) == pytest.approx(expected, rel=1e-12)
    trace = (
        Model(source, entry="score")
        .bind({"y": y})
        .trace({"mu": torch.tensor(0.3, dtype=torch.float64)})
    )
    assert trace.log_joint is not None
    assert float(trace.log_joint.sum()) == pytest.approx(expected, rel=1e-12)


TWO_SIDED = """instance random : Random

distribution TwoSided(loc : Real, scale : Real) [scale=positive] : Real
    define log_density(y : Real) : Real !{} =
        if y < loc then
            return (y - loc) / scale - log(2.0 * scale)
        else
            return (loc - y) / scale - log(2.0 * scale)
    define sample() : Real !{random} =
        let u <- perform random.sample[Real](site("u"), Uniform(low=0.0, high=1.0))
        let e <- perform random.sample[Real](site("e"), Exponential(rate=1.0 / scale))
        if u < 0.5 then
            return loc - e
        else
            return loc + e

object Row : FinSet 3
object Many : FinSet 2000
object Values : Real 1

program score(y : Real[Fin Row]) : Row -> Values
    let mu <- sample Normal(loc=0.0, scale=1.0)
    observe y : Row <- TwoSided(loc=mu, scale=2.0)
    return mu
program draws() : Many -> Values
    let t : Many <- sample TwoSided(loc=1.0, scale=2.0)
    return t
export score
export draws
"""


def _two_sided(x: float, loc: float, scale: float) -> float:
    """The TwoSided log density, written out."""
    return -abs(x - loc) / scale - math.log(2.0 * scale)


def test_a_plate_scores_by_a_density_that_branches_on_each_point() -> None:
    """Each row of the plate takes the branch its own point takes."""
    y = [1.5, -0.25, 4.0]
    run = run_program(_lower(TWO_SIDED), "score", data={"y": y}, sites={"mu": 0.3})
    expected = _normal(0.3, 0.0, 1.0) + sum(_two_sided(v, 0.3, 2.0) for v in y)
    assert float(run.log_joint) == pytest.approx(expected, rel=1e-12)


def test_a_plate_of_draws_runs_a_branching_sampler_at_each_position() -> None:
    """The sampler branches on its own draw and passes its scale on, per draw."""
    draws = torch.as_tensor(sample_program(_lower(TWO_SIDED), "draws", data={}).value)
    assert draws.shape == (2000,)
    # TwoSided(1, 2) has standard deviation 2 * sqrt(2); 4 standard errors.
    spread = 2.0 * math.sqrt(2.0)
    assert float(draws.mean()) == pytest.approx(1.0, abs=4 * spread / math.sqrt(2000))
    assert float(draws.std()) == pytest.approx(spread, rel=0.1)
    # Each sign of the branch is taken: about half the draws lie below loc.
    below = float((draws < 1.0).double().mean())
    assert below == pytest.approx(0.5, abs=4 * 0.5 / math.sqrt(2000))
    assert len(set(draws.tolist())) == 2000


CLIENT = """import shifted as S

object One : FinSet 1
object Row : FinSet 2000
program one() : One -> Real 1
    let w <- sample S.Shifted(loc=3.0, scale=0.5)
    return w
program many() : Row -> Real 1
    let w : Row <- sample S.Shifted(loc=3.0, scale=0.5)
    return w
export one
export many
"""


def test_a_client_draws_from_a_family_an_imported_module_declares(
    tmp_path: Path,
) -> None:
    """The sampler draws on its own module's ``random``, which the run serves."""
    (tmp_path / "shifted.qvr").write_text(FAMILY + "\nexport Shifted\n")
    client = tmp_path / "client.qvr"
    client.write_text(CLIENT)
    module = lower_flat_to_qiec(
        interpret(load_file_graph(client, roots=(tmp_path,))),
        module_name="client",
        file_path=str(client),
    )
    run = sample_program(module, "one", data={})
    assert float(run.log_joint) == pytest.approx(
        _normal(float(torch.as_tensor(run.value)), 3.0, 0.5), rel=1e-12
    )
    draws = torch.as_tensor(sample_program(module, "many", data={}).value)
    assert draws.shape == (2000,)
    assert float(draws.mean()) == pytest.approx(3.0, abs=4 * 0.5 / math.sqrt(2000))
    assert float(draws.std()) == pytest.approx(0.5, rel=0.08)
