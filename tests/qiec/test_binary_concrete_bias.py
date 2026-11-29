"""Check exact local bias against compiled source and its emitted sampler."""

import importlib
from fractions import Fraction

import pytest
import torch

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    BiasBound,
    Bind,
    ExactJvp,
    JvpLimit,
    JvpUnsupported,
    Perform,
    Rational,
    SiteEstimator,
    Unbiased,
    audit_binary_concrete_bias,
    dumps,
    loads,
)
from quivers.transpile import transpile

_SOURCE = """\
object UnitInput : FinSet 1
object Answer : Real 1

instance random : Random

define payoff(x : Real) : Real !{} =
    return x * x * x

define soft(p : Real) : Real !{random} =
    let x <- perform random.sample[Real](site("soft"), RelaxedBernoulli(temperature=1.0, probs=p))
    payoff(x)

define hard(p : Real) : Real !{random} =
    let x <- perform random.sample[Bool](site("hard"), Bernoulli(probs=p))
    if x then
        payoff(1.0)
    else
        payoff(0.0)

program measured(p : Real) : UnitInput -> Answer
    let result <- soft(p)
    return result

export measured
"""

_HALF = Fraction(1, 2)


def _compile(source=_SOURCE):
    module = Compiler(parse(source)).qiec_module
    owners = {owner.name: owner for owner in module.computations}
    soft, hard = owners["soft"], owners["hard"]
    assert isinstance(soft.body, Bind) and isinstance(soft.body.first, Perform)
    assert isinstance(hard.body, Bind) and isinstance(hard.body.first, Perform)
    soft_site = soft.body.first.request.origin.static_site
    hard_site = hard.body.first.request.origin.static_site
    return module, soft.id, hard.id, owners["payoff"].id, soft_site, hard_site


@pytest.mark.parametrize("direction", [1, -2, 0])
def test_exact_binary_concrete_bias_has_a_local_signed_scope(direction):
    module, soft, hard, loss, soft_site, hard_site = _compile()
    policy = SiteEstimator(site=soft_site, estimator="relaxation")
    audit = audit_binary_concrete_bias(module, soft, hard, _HALF, direction, policy)
    assert audit.module is module
    assert (audit.relaxed_computation, audit.hard_computation, audit.loss) == (
        soft,
        hard,
        loss,
    )
    assert (audit.policy, audit.hard_site) == (policy, hard_site)
    assert (audit.probability, audit.direction) == (_HALF, direction)
    assert audit.relaxed == ExactJvp(Fraction(1, 4), Fraction(3, 5) * direction)
    assert audit.hard == ExactJvp(_HALF, Fraction(direction))
    assert audit.signed_bias == Fraction(-2, 5) * direction
    expected = (
        BiasBound(bound=Rational.of(abs(audit.signed_bias)))
        if direction
        else Unbiased()
    )
    assert audit.semantics.bias == expected


def test_source_transport_retains_the_exact_nominal_audit():
    module, soft, hard, _, soft_site, _ = _compile()
    policy = SiteEstimator(site=soft_site, estimator="relaxation")
    payload = dumps(module)
    transported = loads(payload)
    assert dumps(transported) == payload
    assert audit_binary_concrete_bias(
        transported, soft, hard, _HALF, 1, policy
    ) == audit_binary_concrete_bias(module, soft, hard, _HALF, 1, policy)


def test_refuses_another_nominal_random_instance():
    source = (
        _SOURCE.replace(
            "instance random : Random",
            "instance random : Random\ninstance other : Random",
        )
        .replace(
            "define hard(p : Real) : Real !{random}",
            "define hard(p : Real) : Real !{other}",
        )
        .replace("perform random.sample[Bool]", "perform other.sample[Bool]")
    )
    module, soft, hard, _, soft_site, _ = _compile(source)
    policy = SiteEstimator(site=soft_site, estimator="relaxation")
    with pytest.raises(JvpUnsupported, match="same Random instance"):
        audit_binary_concrete_bias(module, soft, hard, _HALF, 1, policy)


def test_checked_loss_can_mix_constant_linear_and_cubic_terms():
    module, soft, hard, _, soft_site, _ = _compile(
        _SOURCE.replace("return x * x * x", "return x + x * x * x - 2.0")
    )
    audit = audit_binary_concrete_bias(
        module,
        soft,
        hard,
        _HALF,
        1,
        SiteEstimator(site=soft_site, estimator="relaxation"),
    )
    assert audit.relaxed == ExactJvp(Fraction(-5, 4), Fraction(19, 15))
    assert audit.hard == ExactJvp(Fraction(-1), Fraction(2))
    assert audit.signed_bias == Fraction(-11, 15)


@pytest.mark.parametrize(
    ("old", "new", "reason"),
    [
        (
            "RelaxedBernoulli(temperature=1.0, probs=p)",
            "RelaxedBernoulli(temperature=2.0, probs=p)",
            "temperature",
        ),
        (
            "RelaxedBernoulli(temperature=1.0, probs=p)",
            "RelaxedBernoulli(temperature=1.0, probs=1.0 - p)",
            "directly as probs",
        ),
        ("Bernoulli(probs=p)", "Bernoulli(probs=1.0 - p)", "directly as probs"),
        ("payoff(1.0)", "payoff(0.0)", "same nominal loss at one and zero"),
        ("return x * x * x", "return exp(x)", "closed unary Real polynomial"),
        (
            "define hard(p : Real)",
            "define other(x : Real) : Real !{} =\n"
            "    return x * x * x\n\n"
            "define hard(p : Real)",
            "same nominal loss at one and zero",
        ),
    ],
)
def test_refuses_checked_changes_to_the_loss_or_draw(old, new, reason):
    source = _SOURCE.replace(old, new)
    if "define other" in new:
        source = source.replace("payoff(1.0)", "other(1.0)")
    module, soft, hard, _, soft_site, _ = _compile(source)
    policy = SiteEstimator(site=soft_site, estimator="relaxation")
    with pytest.raises(JvpUnsupported, match=reason):
        audit_binary_concrete_bias(module, soft, hard, _HALF, 1, policy)


def test_refuses_other_points_sites_and_unproved_work():
    module, soft, hard, _, soft_site, hard_site = _compile()
    policy = SiteEstimator(site=soft_site, estimator="relaxation")
    with pytest.raises(JvpUnsupported, match="probability 1/2"):
        audit_binary_concrete_bias(module, soft, hard, Fraction(1, 4), 1, policy)
    with pytest.raises(JvpUnsupported, match="paired original sites"):
        audit_binary_concrete_bias(
            module,
            soft,
            hard,
            _HALF,
            1,
            SiteEstimator(site=hard_site, estimator="relaxation"),
        )
    with pytest.raises(ValueError, match="explicit relaxation site policy"):
        audit_binary_concrete_bias(
            module,
            soft,
            hard,
            _HALF,
            1,
            SiteEstimator(site=soft_site, estimator="score"),
        )
    with pytest.raises(JvpLimit, match="loss proof"):
        audit_binary_concrete_bias(module, soft, hard, _HALF, 1, policy, max_work=1)


def test_emitted_pyro_pathwise_derivative_at_fixed_interior_noises(monkeypatch):
    pyro = pytest.importorskip("pyro")
    module, soft, hard, _, soft_site, _ = _compile()
    policy = SiteEstimator(site=soft_site, estimator="relaxation")
    exact = audit_binary_concrete_bias(module, soft, hard, _HALF, 1, policy)
    namespace = {}
    exec(transpile(parse(_SOURCE), target="pyro"), namespace)
    sampler = importlib.import_module("torch.distributions.relaxed_bernoulli")

    class FixedUniform:
        def __init__(self, noise):
            self.noise = noise

        def __getattr__(self, attr):
            return getattr(torch, attr)

        def rand(self, shape, *, dtype, device):
            return torch.full(shape, float(self.noise), dtype=dtype, device=device)

    def at_noise(noise):
        monkeypatch.setattr(sampler, "torch", FixedUniform(noise))
        probability = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
        trace = pyro.poutine.trace(namespace["model"]).get_trace(probability)
        result = trace.nodes["_RETURN"]["value"]
        (derivative,) = torch.autograd.grad(result, (probability,))
        sites = [node for node in trace.nodes.values() if node.get("type") == "sample"]
        assert len(sites) == 1
        assert sites[0]["infer"]["qiec_address"][0] == str(soft_site)
        return float(result.detach()), float(derivative)

    weights = (11, -14, 26, -14, 11)
    rule = tuple(
        (Fraction(index, 6), Fraction(weight, 20))
        for index, weight in enumerate(weights, 1)
    )
    for degree in range(6):
        assert sum(weight * noise**degree for noise, weight in rule) == Fraction(
            1, degree + 1
        )

    def integrate(derivative_scale):
        mean = tangent = 0.0
        for noise, weight in rule:
            value, derivative = at_noise(noise)
            assert value == pytest.approx(float(noise**3), rel=1e-13)
            assert derivative == pytest.approx(
                float(derivative_scale * 12 * noise**3 * (1 - noise)), rel=1e-13
            )
            mean += float(weight) * value
            tangent += float(weight) * derivative
        return mean, tangent

    mean, tangent = integrate(1)
    assert mean == pytest.approx(float(exact.relaxed.value), rel=1e-13)
    assert tangent == pytest.approx(float(exact.relaxed.tangent), rel=1e-13)
    assert tangent - float(exact.hard.tangent) == pytest.approx(
        float(exact.signed_bias), rel=1e-13
    )

    original = sampler.LogitRelaxedBernoulli.rsample

    def wrong_derivative(self, *args, **kwargs):
        draw = original(self, *args, **kwargs)
        return draw.detach() + (draw - draw.detach()) * 0.5

    monkeypatch.setattr(sampler.LogitRelaxedBernoulli, "rsample", wrong_derivative)
    wrong_mean, wrong_tangent = integrate(_HALF)
    assert wrong_mean == pytest.approx(mean, rel=1e-13)
    assert wrong_tangent == pytest.approx(0.3, rel=1e-13)
    assert wrong_tangent != pytest.approx(float(exact.relaxed.tangent), rel=1e-13)
