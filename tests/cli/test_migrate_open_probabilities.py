"""A relaxed law written at the boundary of its probabilities is refused.

Each source is one that v0.98.0 accepts. The migration refuses it at the
boundary value, and keeps every law whose written probabilities lie inside.
"""

from __future__ import annotations

import pytest

from quivers.cli.migrations import v0_98_0_to_v0_99_0 as hop
from quivers.cli.migrations._common import MigrationError
from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError


def _draw(law: str, space: str = "Real 1") -> str:
    """A program that draws one value of a law."""
    return (
        f"object One : FinSet 1\nobject Values : {space}\n\n"
        "program soft : One -> Values\n"
        f"    let x <- sample {law}\n    return x\nexport soft\n"
    )


def _define(law: str, point: str) -> str:
    """A computation that scores one value of a law."""
    return (
        "define f() : Real !{} =\n"
        f"    return weight_value(log_prob({law}, {point}))\n"
    )


_REFUSED = [
    (_draw("RelaxedBernoulli(temperature=0.5, probs=0.0)"), "0.0)"),
    (_draw("ContinuousBernoulli(probs=1.0)"), "1.0)"),
    (_draw("ContinuousBernoulli(probs=1)"), "1)"),
    (
        _draw(
            "RelaxedOneHotCategorical(temperature=0.5, probs=[0.4, 0.0, 0.6])", "Real 3"
        ),
        "0.0, 0.6]",
    ),
    (
        _draw("RelaxedOneHotCategorical(temperature=0.5, probs=[1.0, 0.0])", "Real 2"),
        "0.0]",
    ),
    (_define("ContinuousBernoulli(probs=1.0 - 1.0)", "0.3"), "1.0 - 1.0)"),
]

_KEPT = [
    _draw("RelaxedBernoulli(temperature=1.0, probs=0.5)"),
    _draw("ContinuousBernoulli(probs=1e-300)"),
    _draw("ContinuousBernoulli(logits=0.0)"),
    _draw("RelaxedOneHotCategorical(temperature=1.0, probs=[0.5, 0.5])", "Real 2"),
    _draw("Bernoulli(probs=0.0)", "FinSet 2"),
    _define("OneHotCategorical(probs=[1.0, 0.0])", "[1, 0]"),
]


@pytest.mark.parametrize(("source", "at"), _REFUSED)
def test_a_boundary_probability_is_refused_at_its_place(source: str, at: str) -> None:
    """The refusal names the line and column of the value itself."""
    with pytest.raises(MigrationError) as refused:
        hop.migrate(source.encode())
    before = source[: source.index(at)]
    line, column = before.count("\n") + 1, len(before) - before.rfind("\n")
    assert f"line {line}, column {column}: " in str(refused.value)
    assert "strictly between zero and one" in str(refused.value)


@pytest.mark.parametrize("source", _KEPT)
def test_a_law_inside_its_domain_is_kept(source: str) -> None:
    migrated = hop.migrate(source.encode()).decode()
    assert "probs" not in source or source.split("probs=")[1] in migrated
    loads(migrated)


@pytest.mark.parametrize("source", [case[0] for case in _REFUSED[:5]])
def test_the_target_refuses_what_the_migration_refuses(source: str) -> None:
    with pytest.raises(QiecDiagnosticError, match="probs"):
        loads(source)


def test_a_probability_the_source_does_not_fix_is_kept() -> None:
    source = _draw("ContinuousBernoulli(probs=q)").replace(
        "program soft :", "program soft(q : Real) :"
    )
    assert "ContinuousBernoulli(probs=q)" in hop.migrate(source.encode()).decode()
