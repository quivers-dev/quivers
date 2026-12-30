"""The consistency checks generated from a declared distribution family.

A correct declaration passes every check its members allow, and each
mutation of one member fails exactly the check that compares it, at a
fixed seed and draw count, with the thresholds pinned in the module.
"""

from __future__ import annotations

import math

import pytest
import torch

from quivers.continuous import declared_checks
from quivers.continuous.declared_checks import (
    DeclarationCheckError,
    check_declared_family,
)
from quivers.dsl import lower_flat_to_qiec
from quivers.dsl.modules import interpret_source
from quivers.modeling import Model
from quivers.qiec import QiecModule
from quivers.qiec.declared_runtime import DeclaredFamilyBackend
from quivers.qiec.program_runtime import run_program

SHIFTED = """instance random : Random

distribution Shifted(loc : Real, scale : Real) [scale=positive] : Real
    define log_density(y : Real) : Real !{} =
        let z = (y - loc) / scale
        return -0.5 * z * z - log(scale) - 0.9189385332046727
    define log_cdf(y : Real) : Real !{} =
        return log_ndtr((y - loc) / scale)
    define log_ccdf(y : Real) : Real !{} =
        return log_ndtr((loc - y) / scale)
    define quantile(u : Real) : Real !{} =
        return loc + scale * ndtri(u)
    define mean() : Real !{} =
        return loc
    define variance() : Real !{} =
        return scale * scale
    define sample() : Real !{random} =
        let e <- perform random.sample[Real](site("e"), Normal(loc=0.0, scale=1.0))
        return loc + scale * e
"""

FAILURES = """instance random : Random

distribution Failures(p : Real) [p=unit_interval, support=nonnegative_integer] : Int
    define log_density(k : Int) : Real !{} =
        return k * log1p(0.0 - p) + log(p)
    define log_cdf(k : Int) : Real !{} =
        return log1mexp((k + 1.0) * log1p(0.0 - p))
    define log_ccdf(k : Int) : Real !{} =
        return (k + 1.0) * log1p(0.0 - p)
    define mean() : Real !{} =
        return (1.0 - p) / p
    define variance() : Real !{} =
        return (1.0 - p) / (p * p)
    define sample() : Int !{random} =
        let k <- perform random.sample[Int](site("k"), Geometric(probs=p))
        return k
"""

ISO = """instance random : Random

define entry(m : Real, s : Real) : Real !{random} =
    let e <- perform random.sample[Real](site("e"), Normal(loc=m, scale=s))
    return e

distribution Iso[n : Nat](loc : Real[Fin n], scale : Real) [scale=positive] : Real[Fin n]
    define log_density(y : Real[Fin n]) : Real !{} =
        let z = (y - loc) / scale
        return 0.0 - sum(0.5 * z * z + log(scale) + 0.9189385332046727)
    define mean() : Real[Fin n] !{} =
        return loc
    define sample() : Real[Fin n] !{random} =
        let e <- traverse(loc, m -> entry(m, scale))
        return e
"""

POINT = """instance random : Random

distribution Point(value : Int) [support=nonnegative_integer] : Int
    define log_density(y : Int) : Real !{} =
        return log(select(y == value, 1.0, 0.0))
    define sample() : Int !{random} =
        return value
"""
POINT_SAMPLER = "    define sample() : Int !{random} =\n        return value\n"

SHIFTED_AT = {"loc": 1.0, "scale": 2.0}
FAILURES_AT = {"p": 0.3}
ISO_AT = {"loc": torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64), "scale": 1.5}


def _module(source: str) -> QiecModule:
    """Lower and check a module."""
    return lower_flat_to_qiec(
        interpret_source(source), module_name="checks", file_path="checks.qvr"
    )


def _failed(report: declared_checks.DeclarationCheckReport) -> set[str]:
    """The names of the checks a report fails."""
    return {check.name for check in report.checks if not check.passed}


def test_the_thresholds_are_pinned() -> None:
    """Loosening a threshold breaks this test."""
    assert declared_checks.QUADRATURE_TOLERANCE == 1e-6
    assert declared_checks.KS_ALPHA == 1e-3
    assert declared_checks.MONTE_CARLO_Z == 5.0
    assert declared_checks.TAIL_NODES == 512


def test_a_consistent_scalar_family_passes_every_check() -> None:
    """Every member of a correct continuous declaration agrees."""
    report = check_declared_family(
        _module(SHIFTED), "Shifted", SHIFTED_AT, draws=4000, seed=0
    )
    assert {check.name for check in report.checks} == {
        "normalization",
        "sampler",
        "log_cdf",
        "log_ccdf",
        "quantile",
        "mean",
        "variance",
    }
    assert report.passed
    report.raise_for_failures()


@pytest.mark.parametrize(
    ("original", "mutated", "check"),
    [
        ("return loc + scale * e", "return loc + 1.2 * scale * e", "sampler"),
        (
            "return -0.5 * z * z - log(scale) - 0.9189385332046727",
            "return -0.5 * z * z - log(scale)",
            "normalization",
        ),
        (
            "return log_ndtr((y - loc) / scale)",
            "return log_ndtr((y - loc - 0.1) / scale)",
            "log_cdf",
        ),
        (
            "return log_ndtr((loc - y) / scale)",
            "return log_ndtr((loc - y + 0.1) / scale)",
            "log_ccdf",
        ),
        (
            "return loc + scale * ndtri(u)",
            "return loc + 1.01 * scale * ndtri(u)",
            "quantile",
        ),
        ("return loc\n", "return loc + 0.01\n", "mean"),
        ("return scale * scale", "return 1.01 * scale * scale", "variance"),
    ],
    ids=["sampler", "density", "log_cdf", "log_ccdf", "quantile", "mean", "variance"],
)
def test_a_wrong_member_fails_exactly_its_check(
    original: str, mutated: str, check: str
) -> None:
    """Mutating one member fails the check comparing it, and only that one.

    A density missing its normalizing constant also moves the sampler's
    reference distribution function only by a constant factor, which the
    quadrature's cumulative mass absorbs; it is the normalization that fails.
    """
    assert SHIFTED.count(original) == 1
    report = check_declared_family(
        _module(SHIFTED.replace(original, mutated)),
        "Shifted",
        SHIFTED_AT,
        draws=4000,
        seed=0,
    )
    failed = _failed(report)
    assert check in failed
    if check == "normalization":
        # An unnormalized density misstates every tail and moment it is
        # compared with as well.
        assert failed >= {"normalization"}
    else:
        assert failed == {check}
    with pytest.raises(DeclarationCheckError, match=check):
        report.raise_for_failures()


def test_a_consistent_discrete_family_passes_every_check() -> None:
    """A correct integer-valued declaration agrees by summation."""
    report = check_declared_family(
        _module(FAILURES), "Failures", FAILURES_AT, draws=4000, seed=0
    )
    assert {check.name for check in report.checks} == {
        "normalization",
        "sampler",
        "log_cdf",
        "log_ccdf",
        "mean",
        "variance",
    }
    assert report.passed


def test_a_wrong_discrete_sampler_fails_the_sampler_check() -> None:
    """A sampler drawing at another success probability is caught."""
    source = FAILURES.replace("Geometric(probs=p)", "Geometric(probs=0.8 * p)")
    report = check_declared_family(
        _module(source), "Failures", FAILURES_AT, draws=4000, seed=0
    )
    assert _failed(report) == {"sampler"}


def test_a_consistent_vector_family_passes_by_importance_sampling() -> None:
    """A correct real-vector declaration agrees within Monte Carlo error."""
    report = check_declared_family(
        _module(ISO), "Iso", ISO_AT, event_shape=(3,), draws=4000, seed=0
    )
    assert {check.name for check in report.checks} == {
        "normalization",
        "sampler",
        "mean",
    }
    assert report.passed


@pytest.mark.parametrize(
    ("original", "mutated", "check"),
    [
        (
            "entry(m, scale))\n        return e\n",
            "entry(m, scale))\n        return e + 0.4\n",
            "sampler",
        ),
        (
            "return 0.0 - sum(0.5 * z * z + log(scale) + 0.9189385332046727)",
            "return 0.0 - sum(0.5 * z * z + log(scale))",
            "normalization",
        ),
    ],
    ids=["sampler", "density"],
)
def test_a_wrong_vector_member_fails_its_check(
    original: str, mutated: str, check: str
) -> None:
    """A shifted sampler or an unnormalized density is caught."""
    assert ISO.count(original) == 1
    report = check_declared_family(
        _module(ISO.replace(original, mutated)),
        "Iso",
        ISO_AT,
        event_shape=(3,),
        draws=4000,
        seed=0,
    )
    assert check in _failed(report)


def test_a_vector_family_off_the_reals_is_refused() -> None:
    """A Gaussian proposal cannot cover a constrained vector support."""
    source = ISO.replace(
        "[scale=positive] : Real[Fin n]",
        "[scale=positive, support=positive] : Real[Fin n]",
    )
    with pytest.raises(ValueError, match="covers only real vectors"):
        check_declared_family(
            _module(source), "Iso", ISO_AT, event_shape=(3,), draws=400, seed=0
        )


def test_an_undeclared_family_is_refused() -> None:
    """Checking a family the module does not declare names it."""
    with pytest.raises(KeyError, match="Missing"):
        check_declared_family(_module(SHIFTED), "Missing", SHIFTED_AT)


def _unsampled(source: str, sampler: str) -> str:
    """A declaration with its sampler removed."""
    assert source.count(sampler) == 1
    return source.replace(sampler, "")


SHIFTED_SAMPLER = (
    "    define sample() : Real !{random} =\n"
    '        let e <- perform random.sample[Real](site("e"), Normal(loc=0.0, scale=1.0))\n'
    "        return loc + scale * e\n"
)
FAILURES_SAMPLER = (
    "    define sample() : Int !{random} =\n"
    '        let k <- perform random.sample[Int](site("k"), Geometric(probs=p))\n'
    "        return k\n"
)


@pytest.mark.parametrize(
    ("source", "sampler", "name", "arguments"),
    [
        (SHIFTED, SHIFTED_SAMPLER, "Shifted", SHIFTED_AT),
        (FAILURES, FAILURES_SAMPLER, "Failures", FAILURES_AT),
    ],
    ids=["continuous", "discrete"],
)
def test_a_family_without_a_sampler_is_checked_without_draws(
    source: str, sampler: str, name: str, arguments: dict[str, float]
) -> None:
    """Every check but the sampler's runs, probing the density's own quantiles."""
    unsampled = _unsampled(source, sampler)
    report = check_declared_family(_module(unsampled), name, arguments)
    names = {check.name for check in report.checks}
    assert "sampler" not in names
    assert {"normalization", "log_cdf", "log_ccdf", "mean", "variance"} <= names
    report.raise_for_failures()
    broken = check_declared_family(
        _module(
            unsampled.replace("log(p)\n", "log(p) + 0.01\n", 1)
            if name == "Failures"
            else unsampled.replace("- 0.9189385332046727", "- 0.9", 1)
        ),
        name,
        arguments,
    )
    assert "normalization" in _failed(broken)


@pytest.mark.parametrize("row", ["!{random}", "!{}"])
def test_a_point_mass_with_a_sampler_passes_every_check(row: str) -> None:
    """A sampler that draws nothing gives the point the mass is at."""
    module = _module(POINT.replace("!{random}", row))
    report = check_declared_family(module, "Point", {"value": 2}, draws=50)
    assert {check.name for check in report.checks} == {"normalization", "sampler"}
    report.raise_for_failures()


def test_a_point_mass_whose_sampler_returns_another_point_fails() -> None:
    """The draws of a deterministic sampler are compared with the mass."""
    module = _module(POINT.replace("return value", "return value + 1"))
    report = check_declared_family(module, "Point", {"value": 2}, draws=50)
    assert _failed(report) == {"sampler"}


@pytest.mark.parametrize("value", [2, 200, 3000])
def test_a_mass_away_from_zero_is_found_without_draws(value: int) -> None:
    """The summation looks for the mass outward from zero."""
    module = _module(_unsampled(POINT, POINT_SAMPLER))
    check_declared_family(module, "Point", {"value": value}).raise_for_failures()


def test_a_mass_beyond_the_search_is_refused_without_draws() -> None:
    """With no draws, a mass too far from zero to find asks for a mean."""
    module = _module(_unsampled(POINT, POINT_SAMPLER))
    with pytest.raises(ValueError, match="declare a sampler or a mean"):
        check_declared_family(module, "Point", {"value": 10**6})


def test_a_support_with_a_gap_is_summed_across_it() -> None:
    """The summation does not stop at the first integer without mass."""
    source = _unsampled(POINT, POINT_SAMPLER).replace(
        "select(y == value, 1.0, 0.0)",
        "select(y == value, 0.75, select(y == value + 40, 0.25, 0.0))",
    )
    check_declared_family(_module(source), "Point", {"value": 2}).raise_for_failures()
    short = check_declared_family(
        _module(source.replace("0.25", "0.125")), "Point", {"value": 2}
    )
    assert _failed(short) == {"normalization"}


FLAGGED = """distribution Flagged[n : Nat](flag : Bool, counts : Int[Fin n], rate : Real) [rate=unit_interval, support=nonnegative_integer] : Int
    define log_density(y : Int) : Real !{} =
        let shift = select(flag, sum(counts), 0)
        return log(select(y == shift, rate, select(y == shift + 1, 1.0 - rate, 0.0)))
"""


@pytest.mark.parametrize("flag", [True, False])
def test_each_argument_has_its_declared_element(flag: bool) -> None:
    """Booleans, integer vectors and reals reach the members at their types."""
    module = _module(FLAGGED)
    arguments = {"flag": flag, "counts": torch.tensor([1, 2, 4]), "rate": 0.25}
    check_declared_family(module, "Flagged", arguments).raise_for_failures()
    with pytest.raises(ValueError, match="'counts' of 'Flagged'.*does not inhabit"):
        check_declared_family(
            module, "Flagged", {**arguments, "counts": torch.tensor([1.5, 2.0])}
        )


def test_the_arguments_are_exactly_the_parameters() -> None:
    """A missing or unknown argument names the parameters."""
    with pytest.raises(ValueError, match="takes the parameters value, not"):
        check_declared_family(_module(POINT), "Point", {"at": 2})


def test_a_vector_family_without_a_sampler_is_refused() -> None:
    """With no draws there is no Gaussian proposal to integrate by."""
    unsampled = ISO[: ISO.index("    define sample()")]
    with pytest.raises(ValueError, match="declares no sampler"):
        check_declared_family(_module(unsampled), "Iso", ISO_AT, event_shape=(3,))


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
"""


def test_a_family_whose_members_branch_by_position_passes_every_check() -> None:
    """Members that branch on the point or on a draw run at each position.

    The density branches on the point, and the sampler on its uniform draw,
    passing the scale to a reference family, so neither runs once over the
    whole plate of points or draws.
    """
    report = check_declared_family(
        _module(TWO_SIDED), "TwoSided", {"loc": 1.0, "scale": 2.0}, draws=4000, seed=0
    )
    assert {check.name for check in report.checks} == {"normalization", "sampler"}
    assert report.passed


def test_a_branching_family_with_a_wrong_branch_fails_its_check() -> None:
    """The branch at each position is the one its point takes."""
    original = "return (y - loc) / scale - log(2.0 * scale)"
    assert TWO_SIDED.count(original) == 1
    report = check_declared_family(
        _module(
            TWO_SIDED.replace(original, "return (y - loc) / scale - log(2.5 * scale)")
        ),
        "TwoSided",
        {"loc": 1.0, "scale": 2.0},
        draws=4000,
        seed=0,
    )
    # The lower branch holds 0.4 of the mass rather than 0.5, so the total
    # is 0.9 and the distribution function at the kink is 0.4, a distance of
    # 0.1 from the draws, half of which lie below it.
    assert _failed(report) == {"normalization", "sampler"}


def test_check_a_law_at_a_record_parameter() -> None:
    """Decode the point at the same record type the member consumes."""
    source = """record Coin {bias : Real}

distribution Flip(p : Coin) [support=nonnegative_integer] : Int
    define log_density(y : Int) : Real !{} =
        return log(select(y == 1, p.bias, select(y == 0, 1.0 - p.bias, 0.0)))

"""
    module = _module(source)
    report = check_declared_family(module, "Flip", {"p": {"bias": 0.25}})
    assert not _failed(report)
    with pytest.raises(ValueError, match="bias"):
        check_declared_family(module, "Flip", {"p": {"wrong": 0.25}})


ESCAPING = """export instance random : Random

distribution Escaping(rate : Real, escape : Real) [rate=positive, support=extended_positive] : Real
    define log_density(y : Real) : Real !{} =
        return log(1.0 - escape) + log(rate) - rate * y
    define log_cdf(y : Real) : Real !{} =
        return log(1.0 - escape) + log(1.0 - exp(-rate * y))
    define log_ccdf(y : Real) : Real !{} =
        return log(escape + (1.0 - escape) * exp(-rate * y))
    define sample() : Real !{random} =
        let u <- perform random.sample[Real](site("u"), Uniform(low=0.0, high=1.0))
        let wait <- perform random.sample[Real](site("wait"), Exponential(rate=rate))
        let never = -log(0.0)
        return select(u < escape, never, wait)
"""


@pytest.mark.parametrize("escape", [0.0, 0.25, 1.0])
def test_extended_clock(escape: float) -> None:
    """The finite law and the jump at infinity jointly account for every draw."""
    report = check_declared_family(
        _module(ESCAPING),
        "Escaping",
        {"escape": escape, "rate": 1.0},
        draws=1000,
        seed=0,
    )
    report.raise_for_failures()


@pytest.mark.parametrize(
    ("before", "after", "failed"),
    [
        ("log(1.0 - escape) + log(rate)", "log(rate)", "normalization"),
        ("log(escape + (1.0 - escape) * exp(-rate * y))", "-rate * y", "log_ccdf"),
        ("u < escape", "u < 0.0", "sampler"),
        (
            "log(1.0 - escape) + log(1.0 - exp(-rate * y))",
            "log(1.0 - exp(-rate * y))",
            "log_cdf",
        ),
    ],
)
def test_extended_mutations(before: str, after: str, failed: str) -> None:
    """A family must account for the atom in its sampler and both tails."""
    report = check_declared_family(
        _module(ESCAPING.replace(before, after)),
        "Escaping",
        {"escape": 0.25, "rate": 1.0},
        draws=300,
        seed=0,
    )
    assert failed in _failed(report)


def test_extended_log_joint(monkeypatch: pytest.MonkeyPatch) -> None:
    """The same plate can contain both finite observations and nonarrivals."""
    source = (
        ESCAPING
        + """
object Row : FinSet 2
program score(y : Real[Fin Row]) : Row -> Real 1
    observe y : Row <- Escaping(rate=1.0, escape=0.25)
    return y
export score
"""
    )
    y = [1.0, math.inf]
    expected = math.log(0.75) - 1.0 + math.log(0.25)

    def scalar_fallback(*args: object) -> None:
        raise AssertionError("a mixed plate should score each arm in one batch")

    with monkeypatch.context() as patch:
        patch.setattr(DeclaredFamilyBackend, "_each_position", scalar_fallback)
        run = run_program(_module(source), "score", data={"y": y}, sites={})
    assert float(run.log_joint) == pytest.approx(expected)
    trace = Model(source, entry="score").bind({"y": y}).trace({})
    assert trace.log_joint is not None
    assert float(trace.log_joint.sum()) == pytest.approx(expected)


def test_extended_clock_requires_a_tail() -> None:
    """The density does not determine the atom at evaluation time."""
    with pytest.raises(ValueError, match="requires log_ccdf"):
        _module(ESCAPING.split("    define log_ccdf")[0])
