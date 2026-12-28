"""Distributions as signature items.

A signature states a distribution by its header and the headers of the
members it needs besides the density. The functor tests draw from and
score the item at run time, against the density written out by hand; the
others prove what a match refuses, and where it says so.
"""

from __future__ import annotations

import math

import pytest

from quivers.dsl import QiecDiagnosticError, check_module_language, loads, parse
from quivers.dsl.emit import module_to_source
from quivers.dsl.modules import ModuleError, interpret_source
from quivers.dsl.parser import ParseError
from quivers.modeling import Model
from quivers.qiec.entries import HostValue

HEADER = "distribution Flip(p : Real) [support=boolean, p=unit_interval] : Int"

SIGNATURE = f"""\
object Trial : FinSet 1
object ResponseCode : Int

instance random : Random

signature Law
    {HEADER}
        define sample() : Int !{{random}}
"""

DENSITY = """\
        define log_density(y : Int) : Real !{} =
            if y == 1 then
                return log(p)
            else
                return log(1.0 - p)
"""

SAMPLER = """\
        define sample() : Int !{random} =
            let u <- perform random.sample[Real](site("u"), Uniform(low=0.0, high=1.0))
            if u < p then
                return 1
            else
                return 0
"""

MODULE = f"""
module Coin : Law
    export {HEADER}
{DENSITY}{SAMPLER}"""

USE_ALONE = """
module Use(L : Law)
    export program observed(y : Int) : Trial -> ResponseCode
        observe y <- L.Flip(p=0.25)
        return y

    export program drawn : Trial -> ResponseCode
        let z <- sample L.Flip(p=0.25)
        return z
"""

USE = f"""{USE_ALONE}
module Applied = Use(Coin)

program scored(y : Int) : Trial -> ResponseCode
    let r <- Applied.observed(y)
    return r

program sampled : Trial -> ResponseCode
    let r <- Applied.drawn()
    return r

export scored
export sampled
"""


def _refused(source: str) -> str:
    """The message a program is refused with."""
    with pytest.raises((ModuleError, QiecDiagnosticError)) as caught:
        loads(source)
    return str(caught.value)


@pytest.mark.parametrize(("y", "mass"), [(0, 0.75), (1, 0.25)])
def test_a_functor_scores_its_distribution_item(y: int, mass: float) -> None:
    """An observation of the item is scored by the module's density."""
    run = loads(SIGNATURE + MODULE + USE).run("scored", data={"y": y})
    assert run.log_joint is not None
    assert float(run.log_joint) == pytest.approx(math.log(mass), rel=1e-12)


def test_a_functor_draws_from_its_distribution_item() -> None:
    """A sample of the item runs the module's sampler."""
    program = loads(SIGNATURE + MODULE + USE)
    draws = [program.run("sampled", seed=seed).value for seed in range(60)]
    ones = sum(draw == 1 for draw in draws)
    assert ones + sum(draw == 0 for draw in draws) == 60
    assert 0 < ones < 30


def test_the_members_of_a_distribution_item_are_stated_and_not_defined() -> None:
    """The functor is checked with the item's density and sampler abstract.

    A guard of the functor's that calls one is then decided at each
    application, and not by the placeholder that stands for it.
    """
    checking = check_module_language(interpret_source(SIGNATURE + USE_ALONE))
    assert checking is not None and checking.checking
    names = {item.name for item in checking.abstract_computations.values()}
    assert len(names) == 2
    assert {name.rpartition("Flip")[2].strip(".") for name in names} == {
        "log_density",
        "sample",
    }


def test_a_sealed_distribution_item_is_drawn_from_by_name() -> None:
    """A client of a sealed module knows the distribution by its header."""
    source = (
        SIGNATURE
        + MODULE.replace("Coin : Law", "Coin :> Law")
        + """
program scored(y : Int) : Trial -> ResponseCode
    observe y <- Coin.Flip(p=0.25)
    return y

export scored
"""
    )
    run = loads(source).run("scored", data={"y": 1})
    assert run.log_joint is not None
    assert float(run.log_joint) == pytest.approx(math.log(0.25), rel=1e-12)


def test_a_header_without_a_block_needs_the_density_alone() -> None:
    """A module with no sampler matches a header that lists no member."""
    signature = SIGNATURE.replace("        define sample() : Int !{random}\n", "")
    loads(signature + MODULE.replace(SAMPLER, ""))
    message = _refused(signature + MODULE.replace(DENSITY, ""))
    assert "has no member 'log_density'" in message
    assert "requires 'log_density' alone" in message


def test_a_missing_member_is_named() -> None:
    """A listed member the module lacks is refused at the match."""
    message = _refused(SIGNATURE + MODULE.replace(SAMPLER, ""))
    assert "signature-mismatch" in message
    assert "distribution 'Flip' has no member 'sample'" in message
    assert "requires 'log_density', 'sample'" in message
    assert message.startswith("<source>:9:")


@pytest.mark.parametrize(
    ("old", "new", "fragment"),
    [
        ("support=boolean, ", "", "its support is integer, and the signature"),
        (
            ", p=unit_interval",
            "",
            "its constraint on 'p' is real, and the signature specifies unit_interval",
        ),
        ("(p : Real)", "(q : Real)", "takes the parameters (q), and"),
        ("(p : Real)", "(p : Real, r : Real)", "takes the parameters (p, r), and"),
        ("Flip(", "Flip[n : Nat](", "has 1 static binder(s)"),
    ],
    ids=["support", "constraint", "name", "count", "binders"],
)
def test_another_header_is_refused(old: str, new: str, fragment: str) -> None:
    """The support, constraints, parameters, and binders must agree."""
    module = MODULE.replace(old, new, 1)
    if "(q" in new:
        module = module.replace("p=unit_interval", "q=unit_interval")
        for use in ("log({})", "- {})", "< {} "):
            module = module.replace(use.format("p"), use.format("q"))
    assert fragment in _refused(SIGNATURE + module)


def test_an_omitted_support_is_the_whole_carrier() -> None:
    """A header naming the carrier agrees with one that omits it."""
    signature = SIGNATURE.replace("support=boolean", "support=integer")
    loads(signature + MODULE.replace("support=boolean, ", ""))


@pytest.mark.parametrize(
    ("old", "new", "member"),
    [
        (HEADER, HEADER.replace("(p : Real)", "(p : Real[Fin 2])"), "log_density"),
        ("sample() : Int", "sample() : Real", "sample"),
        ("sample() : Int !{random}", "sample() : Int !{}", "sample"),
    ],
    ids=["parameter-type", "result-type", "row"],
)
def test_a_member_of_another_type_is_named(old: str, new: str, member: str) -> None:
    """A member whose type or row is not the specified one is refused by name."""
    message = _refused(SIGNATURE.replace(old, new) + MODULE)
    assert f"member {member!r} of distribution 'Flip'" in message


def test_the_header_round_trips() -> None:
    """The emitter writes the header and its members as they are parsed."""
    source = module_to_source(parse(SIGNATURE))
    assert "define sample() : Int !{random}" in source
    assert module_to_source(parse(source)) == source
    assert parse(source).statements[2].kind == "signature_decl"


def test_a_header_stands_in_a_signature_alone() -> None:
    """Outside a signature a distribution needs its density."""
    assert "a distribution without a density" in _refused(HEADER + "\n")


def test_a_member_with_a_body_is_not_a_header() -> None:
    """A block states headers or bodies, and does not mix them."""
    with pytest.raises(ParseError):
        parse(SIGNATURE + DENSITY.replace("        define", "        define", 1))


RECORD_LAW = """object Trial : FinSet 1
object ResponseCode : Int

signature Law
    family Params : Type
    distribution Flip(p : Params) [support=nonnegative_integer] : Int

module Coin : Law
    export family Params : Type = {bias : Real}
    export distribution Flip(p : Params) [support=nonnegative_integer] : Int
        define log_density(y : Int) : Real !{} =
            return log(select(y == 1, p.bias, select(y == 0, 1.0 - p.bias, 0.0)))

module Use(L : Law)
    export program observed(y : Int, p : L.Params) : Trial -> ResponseCode
        observe y <- L.Flip(p=p)
        return y

module Applied = Use(Coin)

program scored(y : Int) : Trial -> ResponseCode
    let r <- Applied.observed(y, {bias = 0.25})
    return r

export scored
"""


def test_a_distribution_item_accepts_a_record_family() -> None:
    """Observe through a signature, including erasure of the one-field record."""
    observed = loads(RECORD_LAW).run("scored", data={"y": 1})
    assert observed.log_joint is not None
    assert float(observed.log_joint) == pytest.approx(math.log(0.25))


def test_a_declared_law_checks_record_fields_and_static_arguments() -> None:
    """A first-class application has the same telescope as an observation."""
    source = """record Coin {bias : Real}

distribution Flip[n : Nat](p : Coin) [support=nonnegative_integer] : Int
    define log_density(y : Int) : Real !{} =
        return log(select(y == 1, p.bias, select(y == 0, 1.0 - p.bias, 0.0)))

export define heads() : Real !{} =
    return exp(weight_value(log_prob(Flip[2](p={bias = 0.25}), 1)))
"""
    assert loads(source).run("heads").value == pytest.approx(0.25)
    assert "bias" in _refused(source.replace("bias = 0.25", "flag = true"))
    assert "static argument" in _refused(source.replace("Flip[2]", "Flip[2, 3]"))
    assert "constraint" in _refused(
        source.replace("[support=", "[p=positive, support=")
    )


def test_distribution_declared_in_a_functor_over_a_record() -> None:
    """The functor refers to its parameter's type in the distribution header."""
    source = """object Trial : FinSet 1
object ResponseCode : Int
signature Rating
    family Params : Type
    define bias(p : Params) : Real !{}

module RatingImpl : Rating
    export family Params : Type = {prob : Real}
    export define bias(p : Params) : Real !{} =
        return p.prob

module Rated(R : Rating)
    export distribution Flip(p : R.Params) [support=nonnegative_integer] : Int
        define log_density(y : Int) : Real !{} =
            let b <- R.bias(p)
            return log(select(y == 1, b, select(y == 0, 1.0 - b, 0.0)))

module Instance = Rated(RatingImpl)

program scored(y : Int) : Trial -> ResponseCode
    observe y <- Instance.Flip(p={prob = 0.25})
    return y
export scored
"""
    observed = loads(source).run("scored", data={"y": 1})
    assert observed.log_joint is not None
    assert float(observed.log_joint) == pytest.approx(math.log(0.25))


DIRECT_RECORD = """record Coin {bias : Real}
object Trial : FinSet 3
object Response : Int
distribution Flip(p : Coin) [support=nonnegative_integer] : Int
    define log_density(y : Int) : Real !{} =
        return log(select(y == 1, p.bias, select(y == 0, 1.0 - p.bias, 0.0)))
program scored(y : Int[Fin Trial]) : Trial -> Response
    observe y : Trial <- Flip(p={bias = 0.25})
    return y
export scored
"""


@pytest.mark.parametrize(
    ("source", "data", "mass"),
    [(DIRECT_RECORD, [1, 0, 1], 0.25 * 0.75 * 0.25), (RECORD_LAW, 1, 0.25)],
    ids=["direct", "functor"],
)
def test_both_runtimes_score_a_record_distribution(
    source: str, data: HostValue, mass: float
) -> None:
    """The reference machine and the compiled program give the Bernoulli mass.

    The compiled program computes in single precision.
    """
    observed = loads(source).run("scored", data={"y": data})
    assert observed.log_joint is not None
    assert float(observed.log_joint) == pytest.approx(math.log(mass), rel=1e-12)
    trace = Model(source, entry="scored").bind({"y": data}).trace({})
    assert trace.log_joint is not None
    assert float(trace.log_joint.sum()) == pytest.approx(math.log(mass), rel=1e-6)


def test_record_distribution_cannot_be_omitted() -> None:
    """The module must implement the distribution its signature names."""
    missing = RECORD_LAW.split("    export distribution Flip")[0]
    assert "Flip" in _refused(missing)
