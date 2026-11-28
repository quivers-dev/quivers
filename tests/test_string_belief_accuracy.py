"""Exact finite marginal enumeration and posterior-certification controls."""

from fractions import Fraction
from itertools import product
from math import prod

import pytest
import torch

from quivers.core.relations import (
    FiniteStringBeliefPlan,
    ProductiveEpsilonCycleError,
    RelationAccuracyError,
    RelationLimitError,
    certify_pruned_string_beliefs,
)
from quivers.dsl import Compiler, parse
from quivers.qiec import ParameterId

_MODULE = "finite_belief_accuracy"
_WORDS = ((0,), (1,))
_SOURCE = """object Segments : FinSet 2

relation edge [algebra=markov, states=2]
    output Segments
    output Segments
    initial 0 [weight=one]
    arc 0 -> 1 [labels=(0, 0), weight=half]
    arc 0 -> 1 [labels=(0, 0), weight=half]
    arc 0 -> 1 [labels=(1, 1), weight=half]
    arc 0 -> 1 [labels=(1, 1), weight=half]
    arc 0 -> 1 [labels=(0, 1), weight=cross]
    arc 0 -> 1 [labels=(1, 0), weight=cross]
    final 1 [weight=one]

relation field [algebra=markov, states=2]
    output Segments
    initial 0 [weight=one]
    arc 0 -> 1 [labels=(0), weight=quarter]
    arc 0 -> 1 [labels=(1), weight=one]
    final 1 [weight=one]

string_graph triangle
    variable x : Segments
    variable y : Segments
    variable z : Segments
    factor edge(x, y)
    factor edge(y, z)
    factor edge(z, x)
    factor field(x)
"""
_SETTINGS = dict(
    beam=2,
    max_sweeps=64,
    tolerance=1e-14,
    damping=0.25,
    max_conditional_cells=24,
    max_exact_work=50_000,
    max_exact_bits=4_096,
    decimal_precision=24,
    max_decimal_exponent=64,
    max_decimal_work=100,
)


def _fixture(*, cross=15 / 16, source=_SOURCE, dtype=torch.float64):
    compiler = Compiler(parse(source), module_name=_MODULE)
    owner = torch.nn.Parameter(torch.tensor(0.5, dtype=dtype))
    parameters = {
        ParameterId.derive(_MODULE, "relation_weights", name): value
        for name, value in (
            ("half", owner),
            ("cross", owner.new_tensor(cross)),
            ("one", owner.new_ones(())),
            ("quarter", owner.new_tensor(0.25)),
        )
    }
    graph = compiler.string_graph_specs["triangle"].bind(
        parameters, max_states=100, max_work=300
    )
    plan = FiniteStringBeliefPlan(
        graph,
        {name: _WORDS for name in ("x", "y", "z")},
        max_entries=20,
        max_states=100,
        max_work=300,
        max_closure_size=2,
    )
    return plan, owner


def _enumerate(half, cross, *, zero_arcs=2):
    # Independent joint assignment enumeration. Two parallel paths with
    # the same live slot contribute separately to each diagonal cell.
    mass = {
        bits: (Fraction(1, 4) if bits[0] == 0 else 1)
        * prod(
            (zero_arcs if bits[a] == 0 else 2) * half if bits[a] == bits[b] else cross
            for a, b in ((0, 1), (1, 2), (2, 0))
        )
        for bits in product((0, 1), repeat=3)
    }
    total = sum(mass.values())
    marginals = tuple(
        sum(value for bits, value in mass.items() if bits[i] == 0) / total
        for i in range(3)
    )
    maximum = Fraction(0)
    for i in range(3):
        row = Fraction(0)
        for j in range(3):
            if i == j:
                continue
            other = 3 - i - j

            def conditional(value, fixed):
                z = sum(
                    w
                    for bits, w in mass.items()
                    if bits[j] == value and bits[other] == fixed
                )
                return (
                    sum(
                        w
                        for bits, w in mass.items()
                        if bits[i] == 0 and bits[j] == value and bits[other] == fixed
                    )
                    / z
                )

            row += max(
                abs(conditional(0, fixed) - conditional(1, fixed)) for fixed in (0, 1)
            )
        maximum = max(maximum, row)
    return marginals, maximum


def _exp_interval(log_score):
    # Independent rational Taylor bound for the analytic oracle. For
    # a=|score|<=3, the terms after degree 40 have decreasing ratios
    # bounded by a/42. Positive terms enclose exp(a); reciprocals give
    # exp(-a). The certificate implementation uses directed Decimal.
    if log_score == -float("inf"):
        return Fraction(0), Fraction(0)
    value = abs(Fraction(log_score))
    assert value <= 3
    term = series = Fraction(1)
    for n in range(1, 41):
        term *= value / n
        series += term
    upper = series + term * value / 41 / (1 - value / 42)
    return (1 / upper, 1 / series) if log_score < 0 else (series, upper)


def _first_probability(scores):
    a, b = (_exp_interval(value) for value in scores.tolist())
    return a[0] / (a[0] + b[1]), a[1] / (a[1] + b[0])


def test_certified_bound_compares_actual_live_beam_result_to_true_marginals(
    monkeypatch,
):
    plan, owner = _fixture()
    relation = plan._tables[0].relation
    source = relation._weight_source
    forward = source.forward
    called = []

    def count():
        called.append(1)
        return forward()

    monkeypatch.setattr(source, "forward", count)
    for half in (Fraction(1, 2), Fraction(7, 16)):
        with torch.no_grad():
            owner.fill_(float(half))
        usual = plan.run_pruned(
            **{
                name: _SETTINGS[name]
                for name in ("beam", "max_sweeps", "tolerance", "damping")
            }
        )
        called.clear()
        certified = certify_pruned_string_beliefs(plan, **_SETTINGS)
        assert called == [1], "certified evaluation read a shared source twice"
        nominal, influence = _enumerate(half, Fraction(15, 16))
        assert certified.maximum_influence == influence
        assert certified.conditional_cells == 24 and certified.boundary_pairs == 12
        result = certified.result
        assert result.status == "converged" and not result.truncated
        assert result.sweeps == usual.sweeps
        assert result.message_residual < 1e-13
        assert result.log_marginals is not None and usual.log_marginals is not None
        for name, exact in zip(("x", "y", "z"), nominal, strict=True):
            scores = result.log_marginals[name]
            assert torch.equal(scores, usual.log_marginals[name])
            low, high = _first_probability(scores)
            worst = max(abs(low - exact), abs(high - exact))
            assert worst <= certified.total_variation[name] < Fraction(1, 10)
        low, high = _first_probability(result.log_marginals["x"])
        # An iterate-residual-only certificate or a declaration of exactness
        # would accept this disproved bound at the actual returned row.
        abs_error_lower = max(low - nominal[0], nominal[0] - high)
        assert abs_error_lower > Fraction(1, 1_000_000) > result.message_residual
        # The contraction comparison improves on the maximum conditional
        # discrepancy. These two conditional probabilities are exact
        # corners obtained by holding the other two vertices equal.
        match, cross = (2 * half) ** 2, Fraction(15, 16) ** 2
        corners = (match / (match + 4 * cross), cross / (cross + 4 * match))
        corner_delta = max(max(low - value, value - high) for value in corners)
        assert certified.total_variation["x"] < corner_delta
        expected_grad = torch.autograd.grad(usual.log_marginals["y"][0], owner)[0]
        actual_grad = torch.autograd.grad(result.log_marginals["y"][0], owner)[0]
        # The certificate clones factor snapshots. The identity backward
        # can change the accumulation order at the shared binary64 leaf.
        torch.testing.assert_close(actual_grad, expected_grad, rtol=2e-14, atol=2e-15)
        assert abs(actual_grad) > 0.1

        # Hold the executed sweep count fixed when perturbing the input.
        # The derivative belongs to the returned schedule at this point.
        step = 2.0**-18
        samples = []
        with torch.no_grad():
            for shift in (-2, -1, 1, 2):
                owner.fill_(float(half) + shift * step)
                probe = plan.run_pruned(
                    beam=_SETTINGS["beam"],
                    max_sweeps=result.sweeps,
                    tolerance=None,
                    damping=_SETTINGS["damping"],
                )
                assert not probe.truncated and probe.log_marginals is not None
                samples.append(probe.log_marginals["y"][0])
        m2, m1, p1, p2 = samples
        independent = (m2 - 8 * m1 + 8 * p1 - p2) / (12 * step)
        torch.testing.assert_close(actual_grad, independent, rtol=2e-9, atol=2e-10)


def test_certificate_preserves_truncation_and_fixed_schedule_status():
    plan, _ = _fixture(
        source=_SOURCE.replace("    arc 0 -> 1 [labels=(0, 0), weight=half]\n", "", 1)
    )
    request = _SETTINGS | {
        "beam": 1,
        "max_sweeps": 1,
        "tolerance": None,
        "damping": 0.0,
    }
    certified = certify_pruned_string_beliefs(plan, **request)
    assert certified.result.status == "limit" and certified.result.truncated
    assert certified.result.log_marginals is not None
    row = certified.result.log_marginals["x"]
    low, high = _first_probability(row)
    assert low == high == 0
    exact, _ = _enumerate(Fraction(1, 2), Fraction(15, 16), zero_arcs=1)
    assert 0 < exact[0] <= certified.total_variation["x"]

    conflicting, _ = _fixture()
    with pytest.raises(RelationAccuracyError, match="no returned probability rows"):
        certify_pruned_string_beliefs(conflicting, **request)


def test_certified_belief_keeps_support_contraction_closure_and_limits_distinct():
    plan, _ = _fixture(cross=0)
    with pytest.raises(RelationAccuracyError, match="full positive factor support"):
        certify_pruned_string_beliefs(plan, **_SETTINGS)

    plan, _ = _fixture(cross=1 / 16)
    assert _enumerate(Fraction(1, 2), Fraction(1, 16))[1] > 1
    with pytest.raises(RelationAccuracyError, match="Dobrushin contraction"):
        certify_pruned_string_beliefs(plan, **_SETTINGS)

    plan, _ = _fixture(dtype=torch.float32)
    with pytest.raises(TypeError, match="float64"):
        certify_pruned_string_beliefs(plan, **_SETTINGS)

    cyclic_source = _SOURCE.replace(
        "    arc 0 -> 1 [labels=(0, 0), weight=half]",
        "    arc 0 -> 0 [labels=(eps, eps), weight=half]\n"
        "    arc 0 -> 1 [labels=(0, 0), weight=half]",
        1,
    )
    plan, _ = _fixture(source=cyclic_source)
    with pytest.raises(ProductiveEpsilonCycleError, match="acyclic queries"):
        certify_pruned_string_beliefs(plan, **_SETTINGS)

    plan, _ = _fixture()
    for name, value in (
        ("max_conditional_cells", 23),
        ("max_exact_bits", 1),
        ("max_exact_work", 0),
        ("max_decimal_work", 0),
    ):
        with pytest.raises(RelationLimitError, match=name):
            certify_pruned_string_beliefs(plan, **(_SETTINGS | {name: value}))


def test_certification_counts_only_effective_observed_axes():
    observed = _SOURCE.replace(
        "variable z : Segments", "variable z : Segments [observed=(1,)]"
    )
    plan, _ = _fixture(source=observed)
    certified = certify_pruned_string_beliefs(
        plan, **(_SETTINGS | {"max_conditional_cells": 12})
    )
    assert certified.conditional_cells == 12 and certified.boundary_pairs == 6
    assert certified.total_variation["z"] == 0
    assert certified.result.log_marginals is not None
    assert certified.result.log_marginals["z"].tolist() == [0.0]
