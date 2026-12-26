"""Generative instantiation allocates fresh sites; ``share`` ties them.

Two applications of a functor whose body draws are two modules, each with
its own sample sites and learned parameters. A ``share`` declaration makes
two of those sites one site: one draw on the reference machine, one site in
the rendered target, one identity in a run record. A share is checked for
matching type and support, and refused naming both sides when they differ.
"""

from __future__ import annotations

import math

import didactic.api as dx
import pytest
import torch

from quivers.dsl import loads
from quivers.dsl.compiler import Compiler
from quivers.dsl.modules import ModuleError, interpret_source, site_table
from quivers.dsl.modules.sites import ShareError, SiteTable, site_ties
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import ParameterName, QiecModule
from quivers.qiec.entries import invoke_entry
from quivers.transpile import transpile

MODEL = """object Obs : FinSet 4
object Values : Real 1

signature Prior
    define center() : Real !{}

module Zero : Prior
    export define center() : Real !{} =
        return 0.0

module Model(P : Prior)
    export program fit(scale : Real) : Obs -> Values
        let prior <- sample Normal(loc=0.0, scale=1.0)
        let theta <- sample Normal(loc=prior, scale=scale)
        return theta

module A = Model(Zero)
module B = Model(Zero)
{share}
program joint : Obs -> Values
    let a <- program A.fit(0.5)
    let b <- program B.fit(0.5)
    observe y : Obs <- Normal(loc=a, scale=0.5)
    return b
export joint
"""

TIE = "share B.fit.prior with A.fit.prior\n"
OBSERVED = (0.2, 0.1, -0.3, 0.4)
FIT_A = "main.Model(main.Zero)#main.A:fit"
FIT_B = "main.Model(main.Zero)#main.B:fit"


def _source(share: str = "") -> str:
    return MODEL.replace("{share}", share)


def _checked(source: str) -> tuple[QiecModule, SiteTable, SiteTable, SiteTable]:
    flat = interpret_source(source, module_path="main")
    module = Compiler(flat.module, module_name="main").qiec_module
    assert module is not None
    ties = site_ties(flat.module)
    return (
        module,
        site_table(module, "joint", ties=ties),
        site_table(module, FIT_A, ties=ties),
        site_table(module, FIT_B, ties=ties),
    )


def _normal(x: float, loc: float, scale: float) -> float:
    return (
        -0.5 * ((x - loc) / scale) ** 2 - math.log(scale) - 0.5 * math.log(2 * math.pi)
    )


def test_two_generative_instances_allocate_distinct_sites() -> None:
    module, joint, fit_a, fit_b = _checked(_source())
    assert [entry.name for entry in module.entries] == [FIT_A, FIT_B, "joint"]
    assert fit_a.sites[0].address.render() == "main.Model(main.Zero)#main.A.fit.prior"
    assert fit_b.sites[0].address.render() == "main.Model(main.Zero)#main.B.fit.prior"
    assert fit_a.sites[0].identity != fit_b.sites[0].identity
    assert [site.key for site in joint.sites] == ["a$prior", "a", "b$prior", "b", "y"]
    assert len({site.identity for site in joint.sites}) == 5


def test_a_share_makes_the_two_sites_one_site() -> None:
    _, joint, fit_a, fit_b = _checked(_source(TIE))
    assert [site.key for site in joint.sites] == ["a$prior", "a", "b", "y"]
    assert fit_b.sites[0].identity == fit_a.sites[0].identity
    assert fit_b.sites[0].address == fit_a.sites[0].address
    assert fit_b.sites[1].identity != fit_a.sites[1].identity


def test_the_reference_machine_draws_a_shared_site_once() -> None:
    sites = {"a$prior": 0.3, "a": 0.1, "b": -0.2}
    data = {"y": OBSERVED}
    likelihood = sum(_normal(y, 0.1, 0.5) for y in OBSERVED)
    shared, *_ = _checked(_source(TIE))
    run = invoke_entry(shared, "joint", (), data=data, sites=sites)
    expected = (
        _normal(0.3, 0.0, 1.0)
        + _normal(0.1, 0.3, 0.5)
        + _normal(-0.2, 0.3, 0.5)
        + likelihood
    )
    assert run.log_joint is not None
    assert float(run.log_joint) == pytest.approx(expected, abs=1e-12)
    separate, *_ = _checked(_source())
    apart = invoke_entry(
        separate, "joint", (), data=data, sites={**sites, "b$prior": -0.4}
    )
    expected_apart = (
        _normal(0.3, 0.0, 1.0)
        + _normal(0.1, 0.3, 0.5)
        + _normal(-0.4, 0.0, 1.0)
        + _normal(-0.2, -0.4, 0.5)
        + likelihood
    )
    assert apart.log_joint is not None
    assert float(apart.log_joint) == pytest.approx(expected_apart, abs=1e-12)


def _sample_lines(source: str) -> list[str]:
    flat = interpret_source(source, module_path="main")
    text = transpile(flat.module, target="pyro").decode("utf-8")
    return [line.strip() for line in text.splitlines() if "= pyro.sample(" in line]


def test_a_target_renders_shared_sites_as_one_site() -> None:
    assert _sample_lines(_source()) == [
        'a____prior = pyro.sample("a____prior" ,pyro.distributions.Normal(0,1))',
        'a = pyro.sample("a" ,pyro.distributions.Normal(a____prior,0.5))',
        'b____prior = pyro.sample("b____prior" ,pyro.distributions.Normal(0,1))',
        'b = pyro.sample("b" ,pyro.distributions.Normal(b____prior,0.5))',
    ]
    assert _sample_lines(_source(TIE)) == [
        'a____prior = pyro.sample("a____prior" ,pyro.distributions.Normal(0,1))',
        'a = pyro.sample("a" ,pyro.distributions.Normal(a____prior,0.5))',
        'b = pyro.sample("b" ,pyro.distributions.Normal(a____prior,0.5))',
    ]


def test_drawing_one_program_twice_still_draws_twice() -> None:
    source = _source(TIE).replace("program B.fit(0.5)", "program A.fit(0.5)")
    _, joint, _, _ = _checked(source)
    assert [site.key for site in joint.sites] == ["a$prior", "a", "b$prior", "b", "y"]


@pytest.mark.parametrize(
    ("share", "message"),
    [
        ("share B.fit.prior with A.fit.prior2\n", "is not a sample site"),
        ("share B.fit.nothing with A.fit.prior\n", "is not a sample site"),
        (
            "share Zero.center with A.fit.prior\n",
            "names no program, program site, or deduction",
        ),
        (
            "share B.fit with A.fit.prior\n",
            "one side is a site and the other a whole program",
        ),
        ("share A.fit.prior with A.fit.prior\n", "a site is itself"),
    ],
)
def test_shares_that_do_not_correspond_are_refused(share: str, message: str) -> None:
    flat = interpret_source(_source(share), module_path="main")
    with pytest.raises(ShareError, match=message) as caught:
        site_ties(flat.module)
    assert "line " in str(caught.value)


def test_a_share_across_supports_is_refused_naming_both_sites() -> None:
    source = _source(TIE).replace(
        "module A = Model(Zero)",
        "module Other(P : Prior)\n"
        "    export program fit(scale : Real) : Obs -> Values\n"
        "        let prior <- sample Exponential(rate=1.0)\n"
        "        let theta <- sample Normal(loc=prior, scale=scale)\n"
        "        return theta\n\n"
        "module A = Other(Zero)",
    )
    flat = interpret_source(source, module_path="main")
    message = (
        r"cannot share .*B\.fit\.prior with .*A\.fit\.prior: .*B\.fit\.prior is drawn "
        r"from Normal and .*A\.fit\.prior from Exponential"
    )
    with pytest.raises(ShareError, match=message):
        site_ties(flat.module)
    with pytest.raises(QiecDiagnosticError, match="qiec-share|cannot share"):
        Compiler(flat.module, module_name="main").qiec_module


DEDUCTIONS = """object Term : FinSet 4

signature Lexicon
    define unit() : Real !{}

module Base : Lexicon
    export define unit() : Real !{} =
        return 1.0

module Grammar(L : Lexicon)
    export deduction G : Term -> Term [start=NP, depth=4]
        atoms NP, A, span, a
        rule np_a : span(I, K, A), span(K, J, A) |- span(I, J, NP) #[learnable]
        lexicon
            "a" : A = a

module One = Grammar(Base)
module Two = Grammar(Base)
{share}"""


def _owners(source: str) -> set[str]:
    flat = interpret_source(source, module_path="main")
    module = Compiler(flat.module, module_name="main").qiec_module
    assert module is not None
    owners: set[str] = set()
    stack: list[object] = [computation.body for computation in module.computations]
    while stack:
        current = stack.pop()
        if isinstance(current, ParameterName):
            owners.add(current.owner)
        elif isinstance(current, tuple):
            stack.extend(current)
        elif isinstance(current, dx.Model):
            stack.extend(
                getattr(current, name) for name in type(current).__field_specs__
            )
    return owners


def test_generative_deductions_learn_separately_unless_shared() -> None:
    apart = _owners(DEDUCTIONS.replace("{share}", ""))
    assert apart == {
        "main.Grammar(main.Base)#main.One:G",
        "main.Grammar(main.Base)#main.Two:G",
    }
    tied = _owners(DEDUCTIONS.replace("{share}", "share Two.G with One.G\n"))
    assert tied == {"main.Grammar(main.Base)#main.One:G"}


def test_a_share_of_an_unknown_name_is_a_resolution_error() -> None:
    with pytest.raises(ModuleError, match="exports no 'missing'"):
        interpret_source(_source("share B.missing with A.fit\n"), module_path="main")


def test_a_deduction_shares_its_parameters_only_as_a_whole() -> None:
    flat = interpret_source(
        DEDUCTIONS.replace("{share}", "share Two.G.Item with One.G.Item\n"),
        module_path="main",
    )
    with pytest.raises(ShareError, match="shared as a whole"):
        site_ties(flat.module)


def test_the_compiled_runtime_draws_a_shared_site_once() -> None:
    def steps(source: str) -> list[str]:
        morphism = loads(source).morphism
        assert isinstance(morphism, torch.nn.Module)
        return [name for name, _ in morphism.named_children()]

    assert steps(_source()) == [
        "_step_a$prior",
        "_step_a",
        "_step_b$prior",
        "_step_b",
        "_step_y",
    ]
    assert steps(_source(TIE)) == ["_step_a$prior", "_step_a", "_step_b", "_step_y"]
