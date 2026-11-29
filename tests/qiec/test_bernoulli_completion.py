"""Check an admitted completion against exact and native addressed oracles."""

from fractions import Fraction
from itertools import product

import pytest
import torch

from quivers.continuous.tensor_backend import TensorBackend
from quivers.dsl import Compiler, parse
from quivers.qiec import (
    Bind,
    ExactJvp,
    If,
    JvpLimit,
    JvpUnsupported,
    Perform,
    dumps,
    loads,
    plan_bernoulli_completion,
)
from quivers.qiec.builtins import RANDOM_SAMPLE
from quivers.qiec.program_runtime import sample_program


_SOURCE = """\
object UnitInput : FinSet 1
object Output : Real 1

instance random : Random

define trial(p : Real, a : Real, b : Real) : Real !{random} =
    let choice <- perform random.sample[Bool](site("choice"), Bernoulli(probs=p))
    if choice then
        let x <- perform random.sample[Bool](site("left"), Bernoulli(probs=a))
        return 2.0 * real(x) + a
    else
        let y <- perform random.sample[Bool](site("right"), Bernoulli(probs=b))
        return 3.0 * real(y) - b

program tested(p : Real, a : Real, b : Real) : UnitInput -> Output
    let result <- trial(p, a, b)
    return result
"""
_POINT = (Fraction(3, 8), Fraction(5, 8), Fraction(3, 4))
_DIRECTION = (Fraction(2, 3), Fraction(-3, 5), Fraction(5, 7))
_PROBABILITIES = (Fraction(1, 4), Fraction(3, 8))


def _compile(source):
    module = Compiler(parse(source), module_name="branch-completion").qiec_module
    assert module is not None
    owner = next(item for item in module.computations if item.name == "trial")
    return module, owner


@pytest.fixture(scope="module")
def unit():
    module, owner = _compile(_SOURCE)
    root = owner.body
    assert isinstance(root, Bind) and isinstance(root.then, If)
    assert isinstance(root.then.then, Bind) and isinstance(root.then.otherwise, Bind)
    draws = (root.first, root.then.then.first, root.then.otherwise.first)
    assert all(isinstance(term, Perform) for term in draws)
    origins = tuple(term.request.origin for term in draws)
    declarations = tuple(
        (origin.static_site, probability)
        for origin, probability in zip(origins[1:], _PROBABILITIES, strict=True)
    )
    return (
        module,
        owner,
        tuple(origin.dynamic_key() for origin in origins),
        declarations,
    )


def _replay(module, bits):
    parameters = torch.tensor(
        tuple(map(float, _POINT)), dtype=torch.float64, requires_grad=True
    )
    data = dict(zip(("p", "a", "b"), parameters, strict=True))
    run = sample_program(
        module, "tested", data=data, sites=bits, distributions=TensorBackend()
    )
    trace = tuple(
        event.detail["address"]
        for event in run.result.trace
        if event.event == "operation.requested"
        and event.detail["operation"] == str(RANDOM_SAMPLE)
    )
    (score_gradient,) = torch.autograd.grad(
        run.log_joint, parameters, retain_graph=True
    )
    (result_gradient,) = torch.autograd.grad(run.value, parameters)
    direction = torch.tensor(tuple(map(float, _DIRECTION)), dtype=torch.float64)
    return (
        trace,
        float(run.log_joint.exp().detach()),
        float(score_gradient @ direction),
        float(run.value.detach()),
        float(result_gradient @ direction),
    )


def _mass(probability, direction, bit):
    return (probability, direction) if bit else (1 - probability, -direction)


def test_completion_matches_every_exact_and_native_projected_history(unit):
    module, owner, addresses, auxiliary = unit
    report = plan_bernoulli_completion(module, owner.id, _POINT, _DIRECTION, auxiliary)
    completed = loads(dumps(report.completed_module))
    assert completed == report.completed_module
    assert "BernoulliCompletion" not in dumps(completed)
    verified = plan_bernoulli_completion(
        module, owner.id, _POINT, _DIRECTION, auxiliary, completed_module=completed
    )
    assert verified == report
    assert report.point == _POINT and report.direction == _DIRECTION
    assert report.selector == addresses[0]
    assert report.auxiliaries == tuple(zip(addresses[1:], _PROBABILITIES, strict=True))
    assert report.projected == report.source
    assert len(report.source) == 4 and len(report.extended) == 8
    assert report.source_steps == 50 and report.completed_steps == 184

    original_atoms = {atom.history: atom for atom in report.source}
    extended_atoms = {atom.history: atom for atom in report.extended}
    for selected, bit in product((False, True), repeat=2):
        active_index = 1 if selected else 2
        inactive_index = 2 if selected else 1
        selector, d_selector = _mass(_POINT[0], _DIRECTION[0], selected)
        active, d_active = _mass(_POINT[active_index], _DIRECTION[active_index], bit)
        mass = ExactJvp(selector * active, d_selector * active + selector * d_active)
        if selected:
            result = ExactJvp(2 * bit + _POINT[1], _DIRECTION[1])
        else:
            result = ExactJvp(3 * bit - _POINT[2], -_DIRECTION[2])
        key = ((addresses[0], selected), (addresses[active_index], bit))
        atom = original_atoms[key]
        assert (atom.mass, atom.result) == (mass, result)
        active_label, inactive_label = (
            ("left", "right") if selected else ("right", "left")
        )
        replay = {"choice": selected, active_label: bit}
        native, weight, score_tangent, value, tangent = _replay(module, replay)
        assert (weight, score_tangent, value, tangent) == pytest.approx(
            (mass.value, mass.tangent / mass.value, result.value, result.tangent)
        )

        subtotal = subtangent = Fraction(0)
        for extra in (False, True):
            factor, _ = _mass(_PROBABILITIES[inactive_index - 1], 0, extra)
            extended = extended_atoms[(*key, (addresses[inactive_index], extra))]
            assert (extended.mass, extended.result) == (
                ExactJvp(mass.value * factor, mass.tangent * factor),
                result,
            )
            subtotal += extended.mass.value
            subtangent += extended.mass.tangent
            trace, expanded_weight, expanded_score, result_value, result_tangent = (
                _replay(completed, {**replay, inactive_label: extra})
            )
            assert trace[:2] == native
            inactive_native, *_ = _replay(
                module, {"choice": not selected, inactive_label: extra}
            )
            assert trace[2] == inactive_native[1]
            assert {address[0] for address in trace} == {
                address[0] for address in addresses
            }
            assert (
                expanded_weight,
                expanded_score,
                result_value,
                result_tangent,
            ) == pytest.approx((mass.value * factor, score_tangent, value, tangent))
        assert ExactJvp(subtotal, subtangent) == mass


def test_detached_auxiliary_changes_full_law_and_cannot_verify(unit):
    module, owner, _, auxiliary = unit
    original = plan_bernoulli_completion(
        module, owner.id, _POINT, _DIRECTION, auxiliary
    )
    changed = ((auxiliary[0][0], Fraction(7, 8)), auxiliary[1])
    other = plan_bernoulli_completion(module, owner.id, _POINT, _DIRECTION, changed)
    assert other.projected == original.projected
    assert other.extended != original.extended
    with pytest.raises(
        JvpUnsupported, match="selected source or declared auxiliary laws"
    ):
        plan_bernoulli_completion(
            module,
            owner.id,
            _POINT,
            _DIRECTION,
            changed,
            completed_module=original.completed_module,
        )


def test_changed_active_origin_preserves_value_but_refuses_reverification(unit):
    module, owner, _, auxiliary = unit
    report = plan_bernoulli_completion(module, owner.id, _POINT, _DIRECTION, auxiliary)
    lowered = next(
        item for item in report.completed_module.computations if item.id == owner.id
    )
    root = lowered.body
    assert isinstance(root, Bind) and isinstance(root.then, If)
    selected = root.then.then
    assert isinstance(selected, Bind) and isinstance(selected.first, Bind)
    operation = selected.first.first
    assert isinstance(operation, Perform)
    request = operation.request
    replacement = request.origin.with_(
        origin=request.origin.origin.with_(role="wrong-active-address")
    )
    active = selected.first.with_(
        first=operation.with_(request=request.with_(origin=replacement))
    )
    mutated = lowered.with_(
        body=root.with_(then=root.then.with_(then=selected.with_(first=active)))
    )
    candidate = report.completed_module.with_(
        computations=tuple(
            mutated if item.id == owner.id else item
            for item in report.completed_module.computations
        )
    )
    assignment = {"choice": True, "left": True, "right": False}
    correct, *values = _replay(report.completed_module, assignment)
    actual, *mutated_values = _replay(candidate, assignment)
    assert (
        actual[0] == correct[0] and actual[1] != correct[1] and actual[2] == correct[2]
    )
    assert mutated_values == pytest.approx(values)
    with pytest.raises(
        JvpUnsupported, match="selected source or declared auxiliary laws"
    ):
        plan_bernoulli_completion(
            module,
            owner.id,
            _POINT,
            _DIRECTION,
            auxiliary,
            completed_module=candidate,
        )


def test_guarded_second_site_uses_the_native_path_but_refuses_completion(unit):
    _, _, _, auxiliary = unit
    source = _SOURCE.replace(
        "        return 2.0 * real(x) + a",
        "        if x then\n"
        '            let another <- perform random.sample[Bool](site("second"), Bernoulli(probs=a))\n'
        "            return 2.0 * real(another) + a\n"
        "        else\n"
        "            return a",
    )
    module, owner = _compile(source)
    trace, _, _, value, _ = _replay(
        module, {"choice": True, "left": True, "second": True}
    )
    assert len(trace) == 3 and value == pytest.approx(2 + _POINT[1])
    with pytest.raises(JvpUnsupported, match="exactly one draw in each arm"):
        plan_bernoulli_completion(module, owner.id, _POINT, _DIRECTION, auxiliary)


@pytest.mark.parametrize("probability", (Fraction(0), Fraction(1), Fraction(1, 3)))
def test_noninterior_or_inexact_auxiliary_is_refused(unit, probability):
    module, owner, _, auxiliary = unit
    invalid = ((auxiliary[0][0], probability), auxiliary[1])
    with pytest.raises(ValueError, match="exact interior"):
        plan_bernoulli_completion(module, owner.id, _POINT, _DIRECTION, invalid)


def test_missing_unknown_auxiliary_and_work_refuse(unit):
    module, owner, _, auxiliary = unit
    with pytest.raises(ValueError, match="each actual arm site"):
        plan_bernoulli_completion(module, owner.id, _POINT, _DIRECTION, (auxiliary[0],))
    with pytest.raises(ValueError, match="each actual arm site"):
        plan_bernoulli_completion(
            module, owner.id, _POINT, _DIRECTION, (auxiliary[0], auxiliary[0])
        )
    with pytest.raises(JvpLimit, match="step budget"):
        plan_bernoulli_completion(
            module, owner.id, _POINT, _DIRECTION, auxiliary, fuel=1
        )
    with pytest.raises(JvpUnsupported, match="strictly between zero and one"):
        plan_bernoulli_completion(
            module, owner.id, (0, *_POINT[1:]), _DIRECTION, auxiliary
        )
    root = owner.body
    assert isinstance(root, Bind) and isinstance(root.first, Perform)
    invalid = ((root.first.request.origin.static_site, _PROBABILITIES[0]), auxiliary[1])
    with pytest.raises(ValueError, match="each actual arm site"):
        plan_bernoulli_completion(module, owner.id, _POINT, _DIRECTION, invalid)
