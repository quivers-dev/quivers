"""Cross-check exact causal response queries against real emitted Pyro histories."""

from fractions import Fraction
from itertools import product
from math import log

import pytest
import torch

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    EffectDerivativeRequest,
    ExactJvp,
    Rational,
    compare_bernoulli_do_and_condition,
    dumps,
    loads,
)
from quivers.transpile import transpile
from tests.qiec.test_finite_intervention import (
    _BOOL,
    _DIRECTION,
    _POINT,
    _SOURCE,
    _derivative,
    _entry,
    _model,
    _policies,
    _product,
)


_SCORE = "    score evidence = log(likelihood)\n"
_TARGET_SOURCE = _SOURCE + (
    """
object UnitInput : FinSet 1
object Output : Real 1

program gauged(alpha : Real, p : Real, q : Real, b : Real, e : Real) : UnitInput -> Output
    let likelihood <- model(alpha, p, q, b, e)
"""
    + _SCORE
    + """    return likelihood

export gauged
"""
)
_HISTORIES = tuple(product(_BOOL, repeat=2))
_Q_DIRECTION = (0, 0, 1, 0, 0)


def _compile(source):
    parsed = parse(source)
    compiler = Compiler(parsed)
    plan = compiler.effect_plan("gauged")
    artifact = transpile(parsed, target="pyro")
    request = EffectDerivativeRequest(
        target="pyro",
        arguments=tuple(Rational.of(value) for value in _POINT),
        direction=tuple(Rational.of(value) for value in _DIRECTION),
    )
    receipt = loads(dumps(plan.target_derivative_evidence(request)))
    assert receipt.emission == plan.target_evidence("pyro")
    assert (
        plan.verify_target_derivative_evidence(
            receipt, request=request, artifact=artifact
        )
        == receipt
    )
    assert (receipt.emission.projection, receipt.emission.helper_projection) == (
        "program-plan",
        "source",
    )
    assert receipt.native_obstacle == "qiec:target-stage:program-jvp-unverified"
    assert receipt.external_derivative.missing == ("external derivative unverified",)
    namespace = {}
    exec(artifact, namespace)
    return plan, namespace["model"]


@pytest.fixture(scope="module")
def causal_target():
    pytest.importorskip("pyro")
    plan, model = _compile(_TARGET_SOURCE)
    refusal = plan.target_evidence("stan")
    assert refusal.artifact_digest is None
    assert "qiec:capability:perform:model" in refusal.refusals
    return plan.bundle.module, model


def _exact_query(module, t, y, direction=_DIRECTION):
    owner, policies, selected, outcome = _model(module, t, y)
    return compare_bernoulli_do_and_condition(
        module, owner, _POINT, direction, policies, treatment=selected, outcome=outcome
    )


def _coordinates():
    return torch.tensor(
        tuple(map(float, _POINT)), dtype=torch.float64, requires_grad=True
    )


def _trace(pyro, model, point, c, t, y, *, do=None, hide_treatment=False):
    fixed = {"confounder": c, "treatment": t, "outcome": y}
    model = pyro.poutine.condition(
        model,
        data={label: point.new_tensor(float(value)) for label, value in fixed.items()},
    )
    if do is not None:
        model = pyro.poutine.do(model, data={"treatment": point.new_tensor(float(do))})
    if hide_treatment:
        model = pyro.poutine.block(model, hide=["treatment"])
    trace = pyro.poutine.trace(model).get_trace(*point)
    trace.compute_log_prob()
    return trace


def _measure(log_weights, y):
    total = torch.logsumexp(torch.stack(log_weights), dim=0)
    matching = [
        term
        for (_, observed), term in zip(_HISTORIES, log_weights, strict=True)
        if observed == y
    ]
    return total.exp(), (torch.logsumexp(torch.stack(matching), dim=0) - total).exp()


def _independent_measure(t, y, *, intervention, evidence=True, direction=_DIRECTION):
    def total(at):
        return sum(
            _product(at, c, t, z, intervention=intervention, keep_evidence=evidence)
            for c, z in _HISTORIES
        )

    def numerator(at):
        return sum(
            _product(at, c, t, y, intervention=intervention, keep_evidence=evidence)
            for c in _BOOL
        )

    normalizer, selected = total(_POINT), numerator(_POINT)
    d_normalizer = _derivative(total, _POINT, direction)
    d_selected = _derivative(numerator, _POINT, direction)
    probability = selected / normalizer
    return (
        ExactJvp(normalizer, d_normalizer),
        ExactJvp(probability, (d_selected - probability * d_normalizer) / normalizer),
    )


def _gradient(value, coordinates):
    return torch.autograd.grad(value, coordinates, retain_graph=True)[0]


def _check_pair(actual, point, expected, direction=_DIRECTION):
    gradient = _gradient(actual, point)
    tangent = sum(
        term * float(seed)
        for term, seed in zip(gradient.tolist(), direction, strict=True)
    )
    assert actual.item() == pytest.approx(float(expected.value), abs=2e-14)
    assert tangent == pytest.approx(float(expected.tangent), abs=2e-14)


@pytest.mark.parametrize("treatment", _BOOL)
def test_receipt_bound_intervention_and_condition_keep_the_other_scores(
    causal_target, treatment
):
    import pyro

    module, model = causal_target
    policies = _policies(_entry(module, "model").body)
    source_addresses = {
        label: (str(policy.site), (), ()) for label, policy in policies.items()
    }
    rng = torch.random.get_rng_state()
    for intervention in _BOOL:
        point = _coordinates()
        log_weights = []
        for c, outcome in _HISTORIES:
            # DoMessenger creates a separate natural-site message. Clamp that
            # message to the opposite value and hide it from the scored trace.
            # The effective treatment used by descendants must still be t.
            trace = _trace(
                pyro,
                model,
                point,
                c,
                not treatment if intervention else treatment,
                outcome,
                do=treatment if intervention else None,
                hide_treatment=intervention,
            )
            visible = (
                ("confounder", "outcome")
                if intervention
                else ("confounder", "treatment", "outcome")
            )
            assert tuple(
                name for name, node in trace.nodes.items() if node["type"] == "sample"
            ) == (*visible, "evidence")
            assert [trace.nodes[name]["infer"]["qiec_address"] for name in visible] == [
                source_addresses[name] for name in visible
            ]
            assert all(trace.nodes[name]["is_observed"] for name in visible)
            assert trace.nodes["confounder"]["value"].item() == c
            if not intervention:
                assert trace.nodes["treatment"]["value"].item() == treatment
            assert trace.nodes["outcome"]["value"].item() == outcome
            assert trace.nodes["evidence"]["infer"]["is_auxiliary"]

            def mass(at):
                return _product(at, c, treatment, outcome, intervention=intervention)

            weight = mass(_POINT)
            evidence = weight / _product(
                _POINT,
                c,
                treatment,
                outcome,
                intervention=intervention,
                keep_evidence=False,
            )
            assert trace.nodes["_RETURN"]["value"].item() == pytest.approx(
                float(evidence)
            )
            assert trace.nodes["evidence"]["log_prob"].item() == pytest.approx(
                log(evidence), abs=2e-14
            )
            log_weight = trace.log_prob_sum()
            _check_pair(
                log_weight.exp(),
                point,
                ExactJvp(weight, _derivative(mass, _POINT, _DIRECTION)),
            )
            log_weights.append(log_weight)

        for outcome in _BOOL:
            normalizer, posterior = _measure(log_weights, outcome)
            expected = _independent_measure(
                treatment, outcome, intervention=intervention
            )
            exact = _exact_query(module, treatment, outcome)
            oracle = (
                (exact.interventional_evidence, exact.intervened)
                if intervention
                else (exact.observational_evidence, exact.conditioned)
            )
            assert expected == oracle
            _check_pair(normalizer, point, expected[0])
            _check_pair(posterior, point, expected[1])
            q_normalizer, q_posterior = _independent_measure(
                treatment, outcome, intervention=intervention, direction=_Q_DIRECTION
            )
            exact_q = _exact_query(module, treatment, outcome, direction=_Q_DIRECTION)
            if intervention:
                assert (q_normalizer, q_posterior) == (
                    exact_q.interventional_evidence,
                    exact_q.intervened,
                )
            else:
                assert (q_normalizer, q_posterior) == (
                    exact_q.observational_evidence,
                    exact_q.conditioned,
                )
            _check_pair(normalizer, point, q_normalizer, direction=_Q_DIRECTION)
            _check_pair(posterior, point, q_posterior, direction=_Q_DIRECTION)
            if intervention:
                assert _gradient(normalizer, point)[2].item() == 0.0
                assert _gradient(posterior, point)[2].item() == 0.0
            else:
                assert q_posterior.tangent != 0
    assert torch.equal(rng, torch.random.get_rng_state())


def test_retaining_a_kernel_or_dropping_evidence_changes_the_target_query(
    causal_target,
):
    import pyro

    module, model = causal_target
    point = _coordinates()
    t, y = True, True
    expected = _exact_query(module, t, y)
    assert expected.intervened != expected.conditioned

    retained = [
        _trace(pyro, model, point, c, t, observed, do=t).log_prob_sum()
        for c, observed in _HISTORIES
    ]
    normalizer, posterior = _measure(retained, y)
    _check_pair(normalizer, point, expected.observational_evidence)
    _check_pair(posterior, point, expected.conditioned)
    assert posterior.item() != pytest.approx(float(expected.intervened.value))
    assert _gradient(posterior, point)[2].item() != 0.0

    hidden_only = [
        _trace(
            pyro, model, point, c, not t, observed, hide_treatment=True
        ).log_prob_sum()
        for c, observed in _HISTORIES
    ]
    _, posterior = _measure(hidden_only, y)
    opposite = _exact_query(module, not t, y)
    _check_pair(posterior, point, opposite.intervened)
    assert posterior.item() != pytest.approx(float(expected.intervened.value))

    assert _TARGET_SOURCE.count(_SCORE) == 1
    _, omitted = _compile(_TARGET_SOURCE.replace(_SCORE, ""))
    weights = []
    for c, observed in _HISTORIES:
        options = dict(do=t, hide_treatment=True)
        original = _trace(pyro, model, point, c, not t, observed, **options)
        missing = _trace(pyro, omitted, point, c, not t, observed, **options)
        assert "evidence" not in missing.nodes
        torch.testing.assert_close(
            original.nodes["_RETURN"]["value"], missing.nodes["_RETURN"]["value"]
        )
        weights.append(missing.log_prob_sum())
    normalizer, posterior = _measure(weights, y)
    wanted = _independent_measure(t, y, intervention=True, evidence=False)
    assert wanted[0] == ExactJvp(Fraction(1), Fraction())
    _check_pair(normalizer, point, wanted[0])
    _check_pair(posterior, point, wanted[1])
    assert wanted[1] != expected.intervened
