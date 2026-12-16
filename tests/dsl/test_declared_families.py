"""Distribution families declared in QVR, on the reference machine.

A ``distribution`` declaration gives a family by its members. These tests
score a declared family against its closed form, sample it and compare the
draws' moments, and show each way a declaration is refused.
"""

from __future__ import annotations

import math
import statistics

import pytest

from quivers.dsl import lower_flat_to_qiec
from quivers.dsl.modules import interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import KernelError, QiecModule
from quivers.qiec.program_runtime import run_program, sample_program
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
program score(y : Real[Fin Row]) : Row -> Row
    let mu <- sample Normal(loc=0.0, scale=1.0)
    observe y : Row <- Shifted(loc=mu, scale=2.0)
    return mu
program draw() : One -> One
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
    draws = [float(sample_program(module, "draw", data={}).value) for _ in range(2000)]
    # The mean of 2000 draws of N(3, 0.5) lies within 4 standard errors.
    assert statistics.mean(draws) == pytest.approx(3.0, abs=4 * 0.5 / math.sqrt(2000))
    assert statistics.stdev(draws) == pytest.approx(0.5, rel=0.08)
    run = sample_program(module, "draw", data={})
    # The joint is the declared density of the one site; a recorded inner
    # draw would add its own normal density.
    assert float(run.log_joint) == pytest.approx(
        _normal(float(run.value), 3.0, 0.5), rel=1e-12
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
            FAMILY.replace("    define sample() : Real !{random} =\n", "").replace(
                '        let e <- perform random.sample[Real](site("e"), Normal(loc=0.0, scale=1.0))\n        return loc + scale * e\n',
                "",
            ),
            "must give log_density and sample",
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
            "which no parameter's or value's shape fixes",
        ),
    ],
    ids=[
        "no-sampler",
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
