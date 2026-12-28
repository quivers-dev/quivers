"""Draws from law values: computed laws in sample and observe steps.

A step's distribution may be a law a pure computation returns, a law a
program binds, a law a functor's parameter supplies, or a law a
computation chooses. Every check compares the reference machine and the
compiled runtime with an independent SciPy density.
"""

from __future__ import annotations

import math

import pytest
import torch
from scipy import stats

from quivers.dsl import lower_flat_to_qiec, parse
from quivers.dsl.modules import interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.qiec_tooling import target_diagnostics
from quivers.inference.prior import PriorDraws
from quivers.modeling import Model
from quivers.qiec import QiecModule, validate_module
from quivers.qiec.distributions import seed_reference_rng
from quivers.qiec.program_runtime import run_program, sample_program
from quivers.transpile import UnsupportedConstruct, available_targets, transpile
from quivers.transpile.plan import Lower, checked_module

SOURCE = """object Row : FinSet 4

object Values : Real 1

signature LatencyLaw
    define law(location : Real, scale : Real) : Sampleable[Real] !{}

module LogNormalLaw : LatencyLaw
    export define law(location : Real, scale : Real) : Sampleable[Real] !{} =
        return LogNormal(loc=location, scale=scale)

module Fit(L : LatencyLaw)
    export define latency(m : Real) : Sampleable[Real] !{} =
        let d <- L.law(m, 0.5)
        return d

module LNFit = Fit(LogNormalLaw)

define law(m : Real, s : Real) : Sampleable[Real] !{} =
    return LogNormal(loc=m, scale=s)

define chosen(m : Real, heavy : Bool) : Sampleable[Real] !{} =
    if heavy then
        return LogNormal(loc=m, scale=1.0)
    else
        return LogNormal(loc=m, scale=0.5)

define mixed(m : Real, heavy : Bool) : Sampleable[Real] !{} =
    if heavy then
        return LogNormal(loc=m, scale=1.0)
    else
        return Gamma(concentration=2.0, rate=1.0)

define hierarchical(m : Real) : Sampleable[Real] !{random} =
    let s <- perform random.sample[Real](site("s"), HalfNormal(scale=1.0))
    return LogNormal(loc=m, scale=s)

program computed_law(y : Real[Fin Row]) : Row -> Values
    let mu <- sample Normal(loc=0.0, scale=1.0)
    observe y : Row <- law(mu, 0.5)
    return mu

program local_law(y : Real[Fin Row]) : Row -> Values
    let mu <- sample Normal(loc=0.0, scale=1.0)
    let d = LogNormal(loc=mu, scale=0.5)
    observe y : Row <- d
    return mu

program called_law(y : Real[Fin Row]) : Row -> Values
    let mu <- sample Normal(loc=0.0, scale=1.0)
    let d <- law(mu, 0.5)
    observe y : Row <- d
    return mu

program drawn_law(y : Real[Fin Row]) : Row -> Values
    let mu <- sample law(0.0, 1.0)
    observe y : Row <- law(mu, 0.5)
    return mu

program lifted_law(y : Real[Fin Row], x : Real[Fin Row], status : Int[Fin Row]) : Row -> Values
    let mu <- sample Normal(loc=0.0, scale=1.0)
    observe y : Row <- law(x, 0.5) [cens=status]
    return mu

program functor_law(y : Real[Fin Row]) : Row -> Values
    let mu <- sample Normal(loc=0.0, scale=1.0)
    observe y : Row <- LNFit.latency(mu)
    return mu

program chosen_law(y : Real[Fin Row], h : Bool[Fin Row]) : Row -> Values
    let mu <- sample Normal(loc=0.0, scale=1.0)
    observe y : Row <- chosen(mu, h)
    return mu

program mixed_law(y : Real[Fin Row], h : Bool[Fin Row]) : Row -> Values
    let mu <- sample Normal(loc=0.0, scale=1.0)
    observe y : Row <- mixed(mu, h)
    return mu

program drawing_law(y : Real[Fin Row]) : Row -> Values
    let mu <- sample Normal(loc=0.0, scale=1.0)
    observe y : Row <- hierarchical(mu)
    return mu
"""

Y = (0.5, 1.2, 2.0, 0.9)
X = (0.1, -0.2, 0.3, 0.0)
STATUS = (0, 1, -1, 0)
HEAVY = (True, False, True, False)
MU = 0.3


@pytest.fixture(scope="module")
def module() -> QiecModule:
    checked = lower_flat_to_qiec(
        interpret_source(SOURCE), module_name="laws", file_path="laws.qvr"
    )
    validate_module(checked)
    return checked


def _lognormal(value: float, loc: float, scale: float) -> float:
    return float(stats.lognorm.logpdf(value, scale, scale=math.exp(loc)))


def _expected(program: str) -> float:
    """The log joint at ``mu = MU`` by SciPy, the site ``s`` at 0.7."""
    prior = float(stats.norm.logpdf(MU))
    if program in {"computed_law", "local_law", "called_law", "functor_law"}:
        return prior + sum(_lognormal(v, MU, 0.5) for v in Y)
    if program == "drawn_law":
        return _lognormal(MU, 0.0, 1.0) + sum(_lognormal(v, MU, 0.5) for v in Y)
    if program == "lifted_law":
        total = prior
        for v, m, c in zip(Y, X, STATUS, strict=True):
            scale = math.exp(m)
            total += float(
                {
                    0: stats.lognorm.logpdf,
                    1: stats.lognorm.logsf,
                    -1: stats.lognorm.logcdf,
                }[c](v, 0.5, scale=scale)
            )
        return total
    if program == "chosen_law":
        return prior + sum(
            _lognormal(v, MU, 1.0 if h else 0.5) for v, h in zip(Y, HEAVY, strict=True)
        )
    if program == "mixed_law":
        return prior + sum(
            _lognormal(v, MU, 1.0) if h else float(stats.gamma.logpdf(v, 2.0))
            for v, h in zip(Y, HEAVY, strict=True)
        )
    assert program == "drawing_law"
    return (
        prior
        + float(stats.halfnorm.logpdf(0.7))
        + sum(_lognormal(v, MU, 0.7) for v in Y)
    )


def _data(program: str) -> dict[str, tuple[float, ...] | tuple[int, ...]]:
    data: dict[str, tuple[float, ...] | tuple[int, ...]] = {"y": Y}
    if program == "lifted_law":
        data.update(x=X, status=STATUS)
    if program in {"chosen_law", "mixed_law"}:
        data["h"] = HEAVY
    return data


def _tensor(values: tuple[float, ...] | tuple[int, ...]) -> torch.Tensor:
    if all(isinstance(value, bool) for value in values):
        return torch.tensor(values)
    if all(isinstance(value, int) for value in values):
        return torch.tensor(values)
    return torch.tensor(values, dtype=torch.float64)


PROGRAMS = (
    "computed_law",
    "local_law",
    "called_law",
    "drawn_law",
    "lifted_law",
    "functor_law",
    "chosen_law",
    "mixed_law",
    "drawing_law",
)


@pytest.mark.parametrize("program", PROGRAMS)
def test_reference_machine_scores_a_law_value(module: QiecModule, program: str) -> None:
    sites: dict[str, float] = {"mu": MU}
    if program == "drawing_law":
        sites["s"] = 0.7
    run = run_program(module, program, data=dict(_data(program)), sites=sites)
    assert float(run.log_joint) == pytest.approx(_expected(program), rel=1e-12)


@pytest.mark.parametrize("program", PROGRAMS)
def test_compiled_runtime_scores_a_law_value_as_its_family(program: str) -> None:
    model = Model(SOURCE, entry=program).bind(
        {name: _tensor(values) for name, values in _data(program).items()}
    )
    sites = {"mu": torch.tensor([MU], dtype=torch.float64)}
    if program == "drawing_law":
        sites["y$law$s"] = torch.tensor([0.7], dtype=torch.float64)
    trace = model.trace(sites)
    assert trace.log_joint is not None
    assert float(trace.log_joint.sum()) == pytest.approx(_expected(program), rel=1e-9)


def test_a_nullary_law_call_scores_on_both_machines() -> None:
    """A draw can call a computation that takes no value arguments."""
    source = """object Row : FinSet 4

define prior() : Sampleable[Real] !{} =
    return Normal(loc=0.0, scale=1.0)

object Values : Real 1

program model(y : Real[Fin Row]) : Row -> Values
    let mu <- sample prior()
    observe y : Row <- LogNormal(loc=mu, scale=0.5)
    return mu
"""
    module = lower_flat_to_qiec(
        interpret_source(source), module_name="nullary_law", file_path="nullary_law.qvr"
    )
    expected = _expected("computed_law")
    reference = run_program(module, "model", data={"y": Y}, sites={"mu": MU})
    assert float(reference.log_joint) == pytest.approx(expected, rel=1e-12)
    compiled = Model(source, entry="model").bind({"y": _tensor(Y)})
    trace = compiled.trace({"mu": torch.tensor([MU], dtype=torch.float64)})
    assert trace.log_joint is not None
    assert float(trace.log_joint.sum()) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize(("target", "arity"), (("law", 0), ("law(x, 0.5, 1.0)", 3)))
def test_a_law_call_checks_arity_before_lifting(target: str, arity: int) -> None:
    """Report arity at the draw when it has too few or too many arguments.

    Parameters
    ----------
    target
        The malformed law target written at the draw.
    arity
        The number of value arguments at the call.
    """
    source = f"""object Row : FinSet 4

define law(m : Real, s : Real) : Sampleable[Real] !{{}} =
    return LogNormal(loc=m, scale=s)

family Measurement : Type = Real

program model(y : Real[Fin Row], x : Real[Fin Row]) : Row -> Measurement
    let mu <- sample Normal(loc=0.0, scale=1.0)
    observe y : Row <- {target}
    return mu
"""
    with pytest.raises(QiecDiagnosticError) as caught:
        lower_flat_to_qiec(
            interpret_source(source), module_name="bad_arity", file_path="bad_arity.qvr"
        )
    assert caught.value.code == "qiec-call-arity"
    expected = f"passes {arity} argument(s); the declaration takes 2"
    assert expected in caught.value.message


@pytest.mark.parametrize("program", ("computed_law", "drawn_law", "lifted_law"))
def test_prior_predictive_draws_through_a_computed_law(
    module: QiecModule, program: str
) -> None:
    data = dict(_data(program))
    seed_reference_rng(7)
    first = sample_program(module, program, data=data)
    seed_reference_rng(7)
    second = sample_program(module, program, data=data)
    assert math.isfinite(float(first.log_joint))
    assert float(first.log_joint) == float(second.log_joint)


@pytest.mark.parametrize("program", ("computed_law", "lifted_law", "chosen_law"))
def test_compiled_prior_draws_through_a_computed_law(program: str) -> None:
    model = Model(SOURCE, entry=program).bind(
        {name: _tensor(values) for name, values in _data(program).items()}
    )
    draws = model.prior_draws(num_samples=256, seed=3)
    assert isinstance(draws, PriorDraws)
    mu = draws.samples["mu"]
    assert torch.isfinite(mu).all()
    # the prior on mu is the standard normal the program states
    assert abs(float(mu.mean())) < 0.25


@pytest.mark.parametrize(
    ("step", "message"),
    (
        (
            "observe y : Row <- law(mu, 0.5) [over=Row]",
            "a law has none to name",
        ),
        ("observe y : Row <- d(1.0)", "is a law value, which takes no arguments"),
        ("observe y : Row <- m", "which is not a law"),
        ("observe y : Row <- law(s=0.5, m=mu)", "takes its arguments by position"),
    ),
)
def test_draws_from_law_values_refuse_malformed_steps(step: str, message: str) -> None:
    source = f"""object Row : FinSet 4

define law(m : Real, s : Real) : Sampleable[Real] !{{}} =
    return LogNormal(loc=m, scale=s)

family Measurement : Type = Real

program p(y : Real[Fin Row]) : Row -> Measurement
    let mu <- sample Normal(loc=0.0, scale=1.0)
    let d = LogNormal(loc=mu, scale=0.5)
    let m = mu + 1.0
    {step}
    return mu
"""
    with pytest.raises(QiecDiagnosticError) as raised:
        lower_flat_to_qiec(
            interpret_source(source), module_name="bad", file_path="bad.qvr"
        )
    assert raised.value.code == "qiec-program"
    assert message in raised.value.message


LAW_SOURCE = """object Row : FinSet 4

define law(m : Real, s : Real) : Sampleable[Real] !{} =
    return LogNormal(loc=m, scale=s)

object Values : Real 1

program p(y : Real[Fin Row], x : Real[Fin Row]) : Row -> Values
    let mu <- sample Normal(loc=0.0, scale=1.0)
    observe y : Row <- law(DRAWN, 0.5)
    return mu
"""

FAMILY_SOURCE = """object Row : FinSet 4

define law(m : Real, s : Real) : Sampleable[Real] !{} =
    return LogNormal(loc=m, scale=s)

object Values : Real 1

program p(y : Real[Fin Row], x : Real[Fin Row]) : Row -> Values
    let mu <- sample Normal(loc=0.0, scale=1.0)
    observe y : Row <- LogNormal(loc=DRAWN, scale=0.5)
    return mu
"""


@pytest.mark.parametrize("target", sorted(available_targets()))
@pytest.mark.parametrize("drawn", ("mu", "x"))
def test_targets_render_a_pure_law_as_its_family(target: str, drawn: str) -> None:
    """A pure law, replicated or varying along the batch axis, transpiles
    to exactly the program that draws from its family directly (the
    module declaring the same computation, which a target may render)."""
    law = LAW_SOURCE.replace("DRAWN", drawn)
    family = FAMILY_SOURCE.replace("DRAWN", drawn)
    try:
        expected = transpile(parse(family), target=target)
    except UnsupportedConstruct as refused:
        with pytest.raises(UnsupportedConstruct) as raised:
            transpile(parse(law), target=target)
        assert raised.value.kinds == refused.kinds
        return
    assert transpile(parse(law), target=target) == expected


@pytest.mark.parametrize("target", sorted(available_targets()))
def test_batched_law_preflight_preserves_the_original_graph(target: str) -> None:
    """A varying law resolves for the target while its checked traversal survives."""
    source = parse(LAW_SOURCE.replace("DRAWN", "x"))
    original = checked_module(source, target=target, require_target_runtime=False)
    assert original is not None
    direct = parse(FAMILY_SOURCE.replace("DRAWN", "x"))
    family = checked_module(direct, target=target)
    assert family is not None
    diagnostics = target_diagnostics(original, source, target)
    assert diagnostics == target_diagnostics(family, direct, target)
    assert all("symbolic-traverse" not in item.code for item in diagnostics)
    assert checked_module(source, target=target) == original
    assert (
        Lower().forward(source, target=target, optimize=True).checked_module()
        == original
    )
