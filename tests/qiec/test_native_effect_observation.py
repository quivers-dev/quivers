"""Compare exact raw and selected native observations at their actual scopes."""

from dataclasses import replace
from fractions import Fraction
from itertools import product

import pytest

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    Bind,
    EffectBernoulliAxisObservation,
    EffectBernoulliAxisRequest,
    EffectOutputJvpCheck,
    EffectScalarObservationRequest,
    ExactJvp,
    Handle,
    JvpBoundaryError,
    JvpLimit,
    JvpUnsupported,
    Perform,
    SiteEstimator,
    dumps,
    validate_module,
)
from quivers.qiec import effect_plan
from quivers.qiec.bernoulli_estimators import _BernoulliEvaluator
from tests.qiec.test_effect_bernoulli_batch import _SOURCE, _plan
from tests.qiec.test_effect_output_jvp import (
    _DIRECTION,
    _POINT,
    _effect,
    _growth_source,
    _oracle,
)


_INLINE = (
    _SOURCE.split("define inner", 1)[0]
    + """
define row(p : Real, w : Real) : Real !{random} =
    handle gate with adjust in
        let chance <- perform gate.tune(p)
        let coin <- perform random.sample[Bool](site("coin"), Bernoulli(probs=chance))
        if coin then
            return p + w
        else
            return p
"""
)
_P = Fraction(1, 4)
_DP = Fraction(2, 3)


def _selected(source=_INLINE):
    plan = Compiler(parse(source), module_name="native-axis-ledger").effect_plan("row")
    owner = next(
        item for item in plan.bundle.module.computations if item.id == plan.computation
    )
    assert isinstance(owner.body, Handle) and isinstance(owner.body.computation, Bind)
    bind = owner.body.computation.then
    assert isinstance(bind, Bind) and isinstance(bind.first, Perform)
    policy = SiteEstimator(
        site=bind.first.request.origin.static_site, estimator="enumerate"
    )
    request = EffectBernoulliAxisRequest(
        axis="Rows",
        shared=(_P,),
        rows=((2,), (5,)),
        policies=(policy,),
        shared_direction=(_DP,),
        row_directions=((1,), (-1,)),
        max_rows=2,
        max_paths=2,
    )
    return plan, request


def test_actual_source_and_selected_axis_agree_on_full_addressed_first_action():
    plan, request = _selected()
    assert plan.discharge.module != plan.bundle.module
    assert plan.discharge.rewrites[0].computation == plan.computation
    checked = plan.check_native_observation(request)
    assert isinstance(checked, EffectBernoulliAxisObservation)
    assert checked.status == "checked"
    assert checked.axis.stage == "finite-bernoulli-batch"
    assert checked.source == checked.staged
    assert (
        checked.source_exact
        == checked.staged_exact
        == checked.axis.exact
        == (
            ExactJvp(Fraction(3, 4), Fraction(9, 4)),
            ExactJvp(Fraction(3, 2), Fraction(15, 4)),
        )
    )

    site = str(request.policies[0].site)
    address = (site, (), ())
    for ordinal, ((w,), (dw,)) in enumerate(
        zip(request.rows, request.row_directions, strict=True)
    ):
        for bit, atom in zip((False, True), checked.source[ordinal], strict=True):
            assert atom.tape.choices == ((address, bit),)
            assert atom.tape.addresses == (("Rows", ordinal, address),)
            assert atom.mass == (ExactJvp(_P, _DP) if bit else ExactJvp(1 - _P, -_DP))
            assert atom.payoff == ExactJvp(_P + bit * w, _DP + bit * dw)

    expected_mass = expected_tangent = Fraction()
    for i, j in product((0, 1), repeat=2):
        left, right = checked.source[0][i], checked.source[1][j]
        replay = checked.axis.batch.replay((left.tape, right.tape))
        mass = _P ** (i + j) * (1 - _P) ** (2 - i - j)
        tangent = mass * _DP * (Fraction(i + j) / _P - Fraction(2 - i - j) / (1 - _P))
        assert replay.probability == left.mass.value * right.mass.value == mass
        assert (
            left.mass.tangent * right.mass.value + left.mass.value * right.mass.tangent
            == tangent
        )
        expected_mass += mass
        expected_tangent += tangent
    assert (expected_mass, expected_tangent) == (1, 0)
    assert (
        checked.source_steps,
        checked.staged_steps,
        checked.axis.batch.source_steps,
    ) == (70, 28, 56)


def _use_staged(monkeypatch, plan, staged):
    validate_module(staged.module)
    selected = replace(plan, discharge=staged)
    monkeypatch.setattr(effect_plan, "discharge_module", lambda source: staged)
    return selected


def test_equal_expectation_and_fixed_tape_jvps_cannot_hide_a_wrong_mass_tangent(
    monkeypatch,
):
    source = _INLINE.replace("return p + w", "return p")
    plan, request = _selected(source)
    original = plan.check_native_observation(request)
    mutant, other_request = _selected(
        source.replace("Bernoulli(probs=chance)", "Bernoulli(probs=0.25)")
    )
    assert request == other_request and plan.computation == mutant.computation
    assert isinstance(original, EffectBernoulliAxisObservation)
    actual_wrong_axis = _use_staged(monkeypatch, plan, mutant.discharge)
    compared = actual_wrong_axis.check_native_observation(request)
    assert isinstance(compared, EffectBernoulliAxisObservation)
    assert compared.axis.batch.paths == original.axis.batch.paths
    assert (
        compared.source_exact
        == compared.staged_exact
        == compared.axis.exact
        == original.axis.exact
    )
    assert [atom.payoff for atom in compared.source[0]] == [
        atom.payoff for atom in compared.staged[0]
    ]
    assert [atom.mass.tangent for atom in compared.source[0]] == [-_DP, _DP]
    assert [atom.mass.tangent for atom in compared.staged[0]] == [0, 0]
    assert compared.status == "refuted"
    assert compared.difference == "qiec:native-axis:mass-jvp:0"


def test_equal_expectation_and_atom_masses_cannot_hide_a_wrong_payoff_tangent(
    monkeypatch,
):
    source = _INLINE.replace("return p\n", "return p - w\n")
    swapped = source.replace(
        "return p + w\n        else\n            return p - w",
        "return p - w\n        else\n            return p + w",
    )
    assert swapped != source
    plan, request = _selected(source)
    mutant, other_request = _selected(swapped)
    assert request == other_request
    request = replace(request, shared=(Fraction(1, 2),), rows=((0,), (0,)))
    selected = _use_staged(monkeypatch, plan, mutant.discharge)
    compared = selected.check_native_observation(request)
    assert isinstance(compared, EffectBernoulliAxisObservation)
    assert (
        compared.source_exact
        == compared.staged_exact
        == compared.axis.exact
        == (ExactJvp(Fraction(1, 2), _DP),) * 2
    )
    assert [atom.mass for atom in compared.source[0]] == [
        atom.mass for atom in compared.staged[0]
    ]
    assert [atom.payoff.value for atom in compared.source[0]] == [Fraction(1, 2)] * 2
    assert [atom.payoff.value for atom in compared.staged[0]] == [Fraction(1, 2)] * 2
    assert [atom.payoff.tangent for atom in compared.source[0]] == [_DP - 1, _DP + 1]
    assert [atom.payoff.tangent for atom in compared.staged[0]] == [_DP + 1, _DP - 1]
    assert compared.difference == "qiec:native-axis:payoff-jvp:0"


def _add_shot(term):
    if isinstance(term, Bind):
        return term.with_(first=_add_shot(term.first), then=_add_shot(term.then))
    if isinstance(term, Perform):
        request = term.request
        origin = request.origin
        return term.with_(
            request=request.with_(origin=origin.with_(resumption_path=(0,)))
        )
    return term


def test_same_scalar_observations_cannot_hide_a_wrong_original_shot(monkeypatch):
    plan, request = _selected()
    staged = plan.discharge.module
    wrong = staged.with_(
        computations=tuple(
            item.with_(body=_add_shot(item.body))
            if item.id == plan.computation
            else item
            for item in staged.computations
        )
    )
    selected = _use_staged(monkeypatch, plan, plan.discharge.with_(module=wrong))
    compared = selected.check_native_observation(request)
    assert isinstance(compared, EffectBernoulliAxisObservation)
    assert compared.difference == "qiec:native-axis:address:0"
    assert compared.source_exact == compared.staged_exact == compared.axis.exact
    left, right = (items[0][0] for items in (compared.source, compared.staged))
    assert left.mass == right.mass and left.payoff == right.payoff
    assert left.tape.choices[0][0][:2] == right.tape.choices[0][0][:2]
    assert left.tape.choices[0][0][2] == () and right.tape.choices[0][0][2] == (0,)


def test_invalid_source_shape_support_and_independent_work_limits_are_explicit():
    plan, request = _selected()
    fresh = plan.check_native_observation(
        replace(request, max_work=56, max_comparison_work=98)
    )
    assert isinstance(fresh, EffectBernoulliAxisObservation)
    assert fresh.status == "checked"
    with pytest.raises(JvpLimit, match="axis comparison exceeds 97 reference steps"):
        plan.check_native_observation(replace(request, max_comparison_work=97))
    with pytest.raises(JvpLimit, match="batch exceeds 55 reference steps"):
        plan.check_native_observation(replace(request, max_work=55))
    with pytest.raises(JvpUnsupported, match="strictly between zero and one"):
        plan.check_native_observation(replace(request, shared=(0,)))
    tied, tied_request = _selected(_INLINE.replace("if coin then", "if p > 0.25 then"))
    with pytest.raises(JvpBoundaryError):
        tied.check_native_observation(tied_request)

    older, original_policy = _plan(_SOURCE)
    original_request = replace(request, policies=(original_policy,))
    assert (
        older.check_bernoulli_batch(
            request.axis,
            request.shared,
            request.rows,
            original_request.policies,
            shared_direction=request.shared_direction,
            row_directions=request.row_directions,
        ).exact
        == fresh.axis.exact
    )
    with pytest.raises(JvpUnsupported, match="cannot enter call `inner`"):
        older.check_native_observation(original_request)


def test_scalar_request_keeps_the_returned_value_and_shared_fork_scope_explicit():
    ordinary = Compiler(
        parse("""
define square(x : Real) : Real !{} =
    return x * x
""")
    ).effect_plan("square")
    before = dumps(ordinary.target_evidence("pyro"))
    exact = ordinary.check_native_observation(
        EffectScalarObservationRequest((2,), (3,))
    )
    assert isinstance(exact, EffectOutputJvpCheck)
    assert exact.stage == "ordinary" and exact.shared_fork is None
    assert (
        exact.comparison.source
        == exact.comparison.staged
        == ExactJvp(Fraction(4), Fraction(12))
    )
    assert dumps(ordinary.target_evidence("pyro")) == before

    plan = _effect(_growth_source())
    request = EffectScalarObservationRequest(
        _POINT, _DIRECTION, allow_shared_fork=True, max_terms=71, max_shots=2_046
    )
    shared = plan.check_native_observation(request)
    assert isinstance(shared, EffectOutputJvpCheck)
    assert shared.stage == "shared-fork" and shared.shared_fork is not None
    expected = ExactJvp(*_oracle(10, *_POINT, *_DIRECTION))
    assert shared.comparison.source == shared.comparison.staged == expected
    assert shared.shared_fork.retained_terms == 71
    assert plan.stages[0].stage == "reference"
    stale = replace(ordinary, discharge=plan.discharge)
    with pytest.raises(ValueError, match="plan's checked discharge"):
        stale.check_native_observation(EffectScalarObservationRequest((2,), (3,)))


@pytest.mark.parametrize(
    ("basis_cap", "comparison_cap", "expected_ticks", "message"),
    (
        (1, 98, 1, "batch exceeds 1 reference steps"),
        (55, 98, 55, "batch exceeds 55 reference steps"),
        (56, 1, 57, "axis comparison exceeds 1 reference steps"),
        (56, 97, 153, "axis comparison exceeds 97 reference steps"),
    ),
)
def test_aggregate_caps_stop_inside_actual_prefixes(
    monkeypatch, basis_cap, comparison_cap, expected_ticks, message
):
    plan, request = _selected()
    tick = _BernoulliEvaluator._tick
    consumed = []

    def observe(evaluator):
        tick(evaluator)
        consumed.append(evaluator._steps)

    monkeypatch.setattr(_BernoulliEvaluator, "_tick", observe)
    with pytest.raises(JvpLimit, match=message):
        plan.check_native_observation(
            replace(request, max_work=basis_cap, max_comparison_work=comparison_cap)
        )
    assert len(consumed) == expected_ticks


def test_per_prefix_fuel_still_refuses_independently(monkeypatch):
    plan, request = _selected()
    tick = _BernoulliEvaluator._tick
    consumed = []

    def observe(evaluator):
        tick(evaluator)
        consumed.append(evaluator._steps)

    monkeypatch.setattr(_BernoulliEvaluator, "_tick", observe)
    with pytest.raises(JvpLimit, match="replay exceeded its step budget of 1 at"):
        plan.check_native_observation(replace(request, fuel=1))
    assert consumed == [1]
