"""Check the configured variational default against authored source and execution."""

from fractions import Fraction

import pytest
import torch
import torch.distributions as D

from quivers.continuous import Draw, Euclidean, MonadicProgram
from quivers.continuous.inline import FixedDistribution
from quivers.core import Unit
from quivers.dsl import Compiler, parse
from quivers.inference import ELBO, IWAEBound, AutoNormalGuide, StickingTheLanding
from quivers.qiec import (
    EMPTY_ROW,
    RANDOM_SAMPLE,
    ExactJvp,
    Handle,
    JvpLimit,
    JvpUnsupported,
    RuntimeConfiguration,
    RuntimeSelection,
    host_value,
    plan_shared_scale_normal_elbo,
    run_named,
)

_PAYOFF = "((x - m) * (x - m) - (x - q) * (x - q)) / (2.0 * s * s)"
_SOURCE = f"""\
instance random : Random

handler replayed for Random : Real -> Real [coverage=total, implementation=foreign]
    sample resumes 1

define payoff(m : Real, q : Real, s : Real, x : Real) : Real !{{}} =
    return {_PAYOFF}

define loss(m : Real, q : Real, s : Real) : Real !{{random}} =
    let x <- perform random.sample[Real](site("guide_draw"), Normal(loc=q, scale=s))
    payoff(m, q, s, x)
"""
_POINT = (Fraction(3, 2), Fraction(-1, 2), Fraction(5, 4))
_DIRECTION = (Fraction(1, 4), Fraction(-3, 4), Fraction(1, 2))


def _compile(source=_SOURCE):
    module = Compiler(parse(source), module_name="normal-elbo").qiec_module
    assert module is not None
    return module, {entry.name: entry for entry in module.computations}


def _plan(source=_SOURCE, *, objective=None, point=_POINT, **limits):
    module, named = _compile(source)
    return plan_shared_scale_normal_elbo(
        module,
        named["loss"].id,
        point,
        _DIRECTION,
        objective=ELBO() if objective is None else objective,
        **limits,
    )


def _normal_kl(noise):
    m, q, s = _POINT
    dm, dq, ds = _DIRECTION
    delta, d_delta = q - m, dq - dm
    standardized = delta / s
    slope = d_delta / s - delta * ds / s**2
    return ExactJvp(
        standardized**2 / 2 + standardized * noise,
        (standardized + noise) * slope,
    )


def test_checked_default_matches_closed_kl_and_native_fixed_draw_replay():
    module, named = _compile()
    owner = named["loss"]
    plan = plan_shared_scale_normal_elbo(
        module, owner.id, _POINT, _DIRECTION, objective=ELBO()
    )
    (visit,) = plan.pathwise.visits
    assert plan.payoff == named["payoff"].id
    assert plan.pathwise.computation == owner.id
    assert plan.policy.site == visit.site and plan.policy.estimator == "reparam"
    assert plan.derivative_semantics.estimators == (plan.policy,)
    assert plan.derivative_semantics.bias.tag == "unbiased"
    assert plan.pathwise.exact == _normal_kl(0)

    handler = next(item for item in module.handlers if item.name == "replayed")
    closed = owner.with_(
        type=owner.type.with_(effects=EMPTY_ROW),
        body=Handle(
            instance=owner.type.effects.entries[0].instance,
            handler=handler.id,
            computation=owner.body,
        ),
    )
    replayable = module.with_(
        computations=tuple(
            closed if item.id == owner.id else item for item in module.computations
        )
    )
    for noise in (-2, 0, Fraction(3, 2)):
        action = plan.pathwise.at_noise((noise,))
        assert action == _normal_kl(noise)
        x = _POINT[1] + _POINT[2] * noise
        runtime = RuntimeConfiguration(
            selections=(
                RuntimeSelection(
                    provider="core",
                    options={
                        "handlers": {
                            "replayed": {
                                "kind": "replay",
                                "policy": "clamp-no-score",
                                "values": {"guide_draw": float(x)},
                            }
                        }
                    },
                ),
            )
        )
        result = run_named(
            replayable, "loss", tuple(map(float, _POINT)), runtime=runtime
        )
        (request,) = (
            event
            for event in result.trace
            if event.event == "operation.requested"
            and event.detail["operation"] == str(RANDOM_SAMPLE)
        )
        assert request.detail["address"] == visit.address
        assert host_value(result.value) == pytest.approx(float(action.value))


def test_actual_elbo_default_matches_checked_actions_at_same_noise(monkeypatch):
    objective = ELBO()
    plan = _plan(objective=objective)
    m, q, s = map(float, _POINT)
    dtype = torch.float64
    model_location = torch.nn.Parameter(torch.tensor(m, dtype=dtype))
    model_scale = torch.nn.Parameter(torch.tensor(s, dtype=dtype))
    line = Euclidean(name="normal-elbo-test-line", dim=1)

    def distribution(batch, _device):
        return D.Normal(model_location.expand(batch, 1), model_scale.expand(batch, 1))

    model = MonadicProgram(
        Unit,
        line,
        steps=[Draw(names=("z",), morphism=FixedDistribution(line, distribution))],
        return_vars=(),
    )
    guide = AutoNormalGuide(model, observed_names=set()).to(dtype=dtype)
    with torch.no_grad():
        guide.loc_z.fill_(q)
        guide.log_scale_z.fill_(torch.tensor(s, dtype=dtype).log().item())

    for noise in (-2, 0, Fraction(3, 2)):

        def rsample(self, sample_shape=torch.Size()):
            shape = self._extended_shape(sample_shape)
            return self.loc.expand(shape) + self.scale.expand(shape) * float(noise)

        monkeypatch.setattr(D.Normal, "rsample", rsample)
        loss = objective(model, guide, torch.zeros((1, 1), dtype=dtype), {})
        d_model, d_guide, d_scale_model, d_log_scale_guide = torch.autograd.grad(
            loss, (model_location, guide.loc_z, model_scale, guide.log_scale_z)
        )
        dm, dq, ds = map(float, _DIRECTION)
        tangent = (
            dm * d_model.item()
            + dq * d_guide.item()
            + ds * (d_scale_model.item() + d_log_scale_guide.item() / s)
        )
        action = plan.pathwise.at_noise((noise,))
        assert loss.item() == pytest.approx(float(action.value))
        assert tangent == pytest.approx(float(action.tangent))


def test_algebraically_equal_named_payoff_is_accepted():
    equivalent = "(q - m) * (2.0 * x - m - q) / (2.0 * s * s)"
    original = _plan()
    rewritten = _plan(_SOURCE.replace(_PAYOFF, equivalent))
    assert rewritten.pathwise.primal == original.pathwise.primal
    assert rewritten.pathwise.tangent == original.pathwise.tangent


def test_equal_locations_keep_the_default_sampled_tangent():
    plan = _plan(point=(_POINT[0], _POINT[0], _POINT[2]))
    assert plan.pathwise.exact == ExactJvp(Fraction(0), Fraction(0))
    assert plan.pathwise.at_noise((2,)) == ExactJvp(Fraction(0), Fraction(-8, 5))


@pytest.mark.parametrize("estimator", ("reparam", "score"))
def test_explicit_authored_choices_are_checked_before_applying_the_default(estimator):
    source = _SOURCE + (
        'effect_law selected [computation=loss, site="guide_draw", '
        f"estimator={estimator}]\n"
    )
    compiler = Compiler(parse(source), module_name="normal-elbo")
    policies = compiler.authored_site_estimators("loss")
    if estimator == "score":
        with pytest.raises(JvpUnsupported, match="explicit policy must reparameterize"):
            _plan(source, policies=policies)
    else:
        plan = _plan(source, policies=policies)
        assert (plan.policy,) == policies


@pytest.mark.parametrize(
    "objective",
    (
        IWAEBound(num_particles=1),
        ELBO(num_particles=2),
        ELBO(estimator=StickingTheLanding()),
    ),
)
def test_other_variational_implementations_do_not_get_the_default_licence(objective):
    with pytest.raises(JvpUnsupported, match="one-particle reparameterized ELBO"):
        _plan(objective=objective)


@pytest.mark.parametrize("scale", (0, -1))
def test_shared_scale_needs_strictly_positive_variance(scale):
    with pytest.raises(JvpUnsupported, match="shared scale must be strictly positive"):
        _plan(point=(*_POINT[:2], scale))


@pytest.mark.parametrize(
    ("source", "diagnostic"),
    (
        (
            _SOURCE.replace("Normal(loc=q, scale=s)", "Uniform(low=q, high=s)"),
            "unplated Normal",
        ),
        (
            _SOURCE.replace("Normal(loc=q, scale=s)", "Normal(loc=m, scale=s)"),
            "guide location and shared scale",
        ),
        (
            _SOURCE.replace("Normal(loc=q, scale=s)", "Normal(loc=q, scale=s + 1.0)"),
            "guide location and shared scale",
        ),
        (
            _SOURCE.replace("payoff(m, q, s, x)", "payoff(q, m, s, x)"),
            "original inputs and draw",
        ),
        (
            _SOURCE.replace(_PAYOFF, f"({_PAYOFF}) + m - 1.5"),
            "differs from the negative ELBO",
        ),
        (
            _SOURCE.replace(_PAYOFF, f"({_PAYOFF}) + (x - x) / x"),
            "defined at every draw",
        ),
        (_SOURCE.replace(_PAYOFF, f"-({_PAYOFF})"), "differs from the negative ELBO"),
    ),
)
def test_other_sources_and_partially_defined_payoffs_refuse(source, diagnostic):
    with pytest.raises(JvpUnsupported, match=diagnostic):
        _plan(source)


def test_symbolic_native_and_fuel_limits_remain_distinct():
    plan = _plan()
    assert _plan(max_payoff_work=plan.payoff_work).pathwise == plan.pathwise
    with pytest.raises(JvpLimit, match="payoff check exceeded its budget"):
        _plan(max_payoff_work=plan.payoff_work - 1)
    with pytest.raises(JvpLimit, match="Normal pathwise expansion"):
        _plan(max_work=1)
    with pytest.raises(JvpLimit, match="payoff check exceeded its budget"):
        _plan(fuel=1)
