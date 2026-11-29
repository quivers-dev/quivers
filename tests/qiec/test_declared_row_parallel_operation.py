"""Exercise complete nominal operation replay and its lane-local scope."""

from dataclasses import replace
from fractions import Fraction
from itertools import product
from textwrap import indent

import pytest
import torch

from quivers.qiec import (
    RANDOM_SAMPLE,
    SCORE_ADD,
    BernoulliRowReplay,
    Bind,
    JvpLimit,
    JvpUnsupported,
    Perform,
    RowParallelOperation,
    check_row_parallel_tensor_replay,
    validate_module,
)
from quivers.qiec import row_parallel_tensor_replay as implementation
from quivers.qiec.discharge import _subterms
from tests.qiec import test_effect_bernoulli_tensor_replay as physical
from tests.qiec import test_scored_bernoulli_tensor_replay as scored

_DECLARATIONS = """
effect Adjust
    chance : Real -> Real
    other : Real -> Real
    discard : Real -> Unit

instance lane : Adjust
instance local : Adjust

define lane_chance(v : Real) : Real !{} =
    let half = 0.5 * v
    return 0.125 + half

define wrong_result(v : Real) : Bool !{} =
    return false

define wrong_arity(v : Real, offset : Real) : Real !{} =
    return v + offset

define effectful(v : Real) : Real !{lane} =
    perform lane.chance(v)

define distant(v : Real) : Real !{} =
    lane_chance(v)

handler hidden for Adjust : Real -> Real [coverage=total, forwards=none, implementation=authored]
    chance(v : Real) resumes 1 =>
        resume(0.25 + 0.5 * v)
    other(v : Real) resumes 1 =>
        resume(v)
    discard(v : Real) resumes 1 =>
        resume()
"""
_SOURCE = _DECLARATIONS + scored._SOURCE.replace(
    "Real !{random, score}", "Real !{random, score, lane}"
).replace(
    "        perform score.add(weight(v))\n        let b <- flip(v)",
    "        let q <- perform lane.chance(v)\n"
    "        perform score.add(weight(q))\n"
    "        let b <- flip(q)",
)


def _fixture(source=_SOURCE):
    plan, site = physical._plan("subject", source)
    module = plan.bundle.module
    owners = {item.name: item for item in module.computations}
    instances = {item.name: item.entry.instance for item in module.instances}
    adjust = next(item for item in module.effects if item.ref.name == "Adjust")
    operations = {item.name: item.id for item in adjust.operations}
    declaration = RowParallelOperation(
        instances["lane"], operations["chance"], owners["lane_chance"].id
    )
    return plan, declaration, site, (owners, instances, operations)


def _run(plan, declarations, parameters, **bounds):
    shared, rows, tapes, ds, drows = parameters
    return check_row_parallel_tensor_replay(
        plan.bundle.module,
        plan.computation,
        declarations,
        "Rows",
        shared,
        rows,
        tapes,
        shared_direction=ds,
        row_directions=drows,
        **bounds,
    )


def test_declared_operation_preserves_distinct_shots_and_live_answers_on_every_tape():
    plan, declaration, site, (owners, instances, _) = _fixture()
    assert plan.discharge.obstacle("subject") is None
    original = {
        (node.request.operation, str(node.request.origin.static_site))
        for node in _subterms(owners["subject"].body)
        if isinstance(node, Perform)
    }
    (operation_site,) = (site for op, site in original if op == declaration.operation)
    total = 0
    for bits in product((False, True), repeat=4):
        tape_bits = (bits[:2], bits[2:])
        shared, rows, _, ds, drows = physical._request(site, torch.float64)
        tapes = tuple(
            physical._tape(site, i, choices) for i, choices in enumerate(tape_bits)
        )
        report = _run(plan, (declaration,), (shared, rows, tapes, ds, drows))
        assert report.stage == "row-parallel-tensor-replay"
        assert report.replay.tapes == tapes and report.replay.source_passes == 1
        assert report.source_digest != report.staged_digest
        assert (
            tuple(item[1] for item in report.request_order)
            == (
                declaration.operation,
                SCORE_ADD,
                RANDOM_SAMPLE,
                SCORE_ADD,
            )
            * 2
        )
        assert (
            tuple(item[0] for item in report.request_order)
            == (
                instances["lane"],
                instances["score"],
                instances["random"],
                instances["score"],
            )
            * 2
        )
        assert tuple(address[2] for _, _, address in report.request_order) == (
            (0,),
            (0,),
            (0,),
            (0,),
            (1,),
            (1,),
            (1,),
            (1,),
        )
        assert len(set(report.request_order)) == 8
        assert report.operation_addresses == tuple(
            tuple(
                (
                    "Rows",
                    ordinal,
                    (
                        declaration.instance,
                        declaration.operation,
                        (operation_site, (), (shot,)),
                    ),
                )
                for shot in (0, 1)
            )
            for ordinal in (0, 1)
        )
        lane_masses = []
        for row, choices in enumerate(tape_bits):
            p, x = physical._ROWS[row]
            dp, dx = physical._DROWS[row]
            q0, q1 = Fraction(1, 8) + p / 2, Fraction(1, 8) + (1 - p) / 2
            dq0, dq1 = dp / 2, -dp / 2
            probabilities = (
                q0 if choices[0] else 1 - q0,
                q1 if choices[1] else 1 - q1,
            )
            derivative = (
                dq0 if choices[0] else -dq0,
                dq1 if choices[1] else -dq1,
            )
            count = choices[0] + 2 * choices[1]
            assert report.replay.values[row].item() == 3 * x + 2 * count
            assert report.value_jvp[row].item() == 3 * dx + Fraction(count, 4)
            assert report.operation_values[row].tolist() == [q0, q1]
            assert report.operation_jvp[row].tolist() == [dq0, dq1]
            assert report.factor_scores[row].tolist() == [q0, x, q1, x]
            assert report.factor_jvp[row].tolist() == [dq0, dx, dq1, dx]
            for found, given in zip(
                report.replay.log_scores[row], probabilities, strict=True
            ):
                physical._assert_log(found, given)
            torch.testing.assert_close(
                report.draw_jvp[row],
                physical._tensor(
                    tuple(
                        d / a for d, a in zip(derivative, probabilities, strict=True)
                    ),
                    torch.float64,
                ),
            )
            lane_masses.append(probabilities[0] * probabilities[1])
        total += lane_masses[0] * lane_masses[1]
    assert total == 1


@pytest.mark.parametrize(
    ("binding", "reason"),
    (
        ("wrong_result", "exact scalar Real signature"),
        ("wrong_arity", "exact scalar Real signature"),
        ("effectful", "closed and address-inert"),
        ("distant", "closed and address-inert"),
        ("discard", "exact scalar Real signature"),
        ("other", "reached nominal operation has no row-parallel declaration"),
        ("local", "declared nominal instance"),
    ),
)
def test_declarations_check_identity_signature_and_nonlocal_behavior(binding, reason):
    plan, declaration, site, (owners, instances, operations) = _fixture()
    if binding in owners:
        declaration = replace(declaration, implementation=owners[binding].id)
    elif binding in instances:
        declaration = replace(declaration, instance=instances[binding])
    else:
        declaration = replace(declaration, operation=operations[binding])
    with pytest.raises(JvpUnsupported, match=reason):
        _run(plan, (declaration,), physical._request(site, torch.float64))


def test_local_handler_on_distinct_instance_is_not_replaced_by_a_declaration():
    start = _SOURCE.index("    handle split with combine in\n")
    stop = _SOURCE.index("\ndefine subnormal(", start)
    body = _SOURCE[start:stop].replace(
        "        let q <- perform lane.chance(v)",
        "        let adjusted <- perform local.chance(v)\n"
        "        let q <- perform lane.chance(adjusted)",
    )
    source = (
        _SOURCE[:start]
        + "    handle local with hidden in\n"
        + indent(body, "    ")
        + _SOURCE[stop:]
    )
    plan, declaration, site, (_, instances, _) = _fixture(source)
    assert plan.discharge.obstacle("subject") is None
    report = _run(plan, (declaration,), physical._request(site, torch.float64))
    for row, (p, _) in enumerate(physical._ROWS):
        expected = [
            Fraction(1, 4) + p / 4,
            Fraction(1, 4) + (1 - p) / 4,
        ]
        assert report.operation_values[row].tolist() == expected
    assert all(
        instance != instances["local"] for instance, _, _ in report.request_order
    )


def test_a_handler_on_the_declared_outward_instance_is_refused():
    source = (
        _SOURCE.replace(
            "        let q <- perform lane.chance(v)",
            "        let adjusted <- intercept(v)\n"
            "        let q <- perform lane.chance(adjusted)",
        )
        + """
define intercept(v : Real) : Real !{} =
    handle lane with hidden in
        perform lane.chance(v)
"""
    )
    plan, declaration, site, _ = _fixture(source)
    with pytest.raises(
        JvpUnsupported, match="installed handler on its declared outward instance"
    ):
        _run(plan, (declaration,), physical._request(site, torch.float64))


def test_lane_broadcast_mutant_is_detected_at_the_operation_even_if_answer_is_unused(
    monkeypatch,
):
    source = _SOURCE.replace("weight(q)", "weight(v)").replace("flip(q)", "flip(v)")
    plan, declaration, site, _ = _fixture(source)
    normal = implementation._answer_lane

    def share(machine, body, request, shape):
        value = normal(machine, body, request, shape)
        return value[0].expand_as(value) if shape else value

    monkeypatch.setattr(implementation, "_answer_lane", share)
    with pytest.raises(ValueError, match="scalar operation answer at row 1"):
        _run(plan, (declaration,), physical._request(site, torch.float64))


@pytest.mark.parametrize("change", ("shot", "operation"))
def test_a_type_valid_changed_address_or_operation_is_refused(change, monkeypatch):
    plan, declaration, site, (_, _, operations) = _fixture()
    module = plan.discharge.module
    selected = next(item for item in module.computations if item.id == plan.computation)
    assert isinstance(selected.body, Bind)
    first = selected.body.first
    assert (
        isinstance(first, Perform) and first.request.operation == declaration.operation
    )
    if change == "shot":
        mutated_request = first.request.with_(
            origin=first.request.origin.with_(resumption_path=(7,))
        )
    else:
        mutated_request = first.request.with_(operation=operations["other"])
        assert mutated_request.origin == first.request.origin
    body = selected.body.with_(first=first.with_(request=mutated_request))
    staged = module.with_(
        computations=tuple(
            item.with_(body=body) if item.id == selected.id else item
            for item in module.computations
        )
    )
    validate_module(staged)
    monkeypatch.setattr(
        implementation,
        "discharge_module",
        lambda _: plan.discharge.with_(module=staged),
    )
    reason = (
        "scalar nominal request schedule"
        if change == "shot"
        else "reached nominal operation has no row-parallel declaration"
    )
    with pytest.raises((ValueError, JvpUnsupported), match=reason):
        _run(plan, (declaration,), physical._request(site, torch.float64))


@pytest.mark.parametrize("answer", ("unit", "matrix"))
def test_physical_lane_answers_must_have_the_checked_real_shape(answer, monkeypatch):
    plan, declaration, site, _ = _fixture()
    drive = implementation._RowTensorMachine._drive_computation

    def wrong_shape(machine, computation, environment, stack, path):
        value = drive(machine, computation, environment, stack, path)
        if any(
            computation is item.body
            for item in machine.checked.implementations.values()
        ):
            return None if answer == "unit" else value.unsqueeze(-1)
        return value

    monkeypatch.setattr(
        implementation._RowTensorMachine, "_drive_computation", wrong_shape
    )
    with pytest.raises(JvpUnsupported, match="finite scalar Real answer per lane"):
        _run(plan, (declaration,), physical._request(site, torch.float64))


def test_operations_count_against_both_bounds_before_the_continuation(monkeypatch):
    plan, declaration, site, _ = _fixture()
    parameters = physical._request(site, torch.float64)
    normal = implementation._answer_lane
    metered = []

    def observe(machine, body, request, shape):
        before = machine._steps
        answer = normal(machine, body, request, shape)
        metered.append((shape, before, machine._steps))
        return answer

    monkeypatch.setattr(implementation, "_answer_lane", observe)
    actual = _run(plan, (declaration,), parameters)
    first, *rest = metered
    assert len(rest) == 5
    assert all(after > before for _, before, after in metered)
    metered.clear()
    with pytest.raises(JvpLimit, match="evaluator fuel"):
        _run(plan, (declaration,), parameters, fuel=first[2] - 1)
    assert metered == []

    limit, scalar = actual.replay.source_steps, actual.reference_steps
    _run(plan, (declaration,), parameters, fuel=limit, max_reference_steps=scalar)
    for fuel, reference in ((limit - 1, scalar), (limit, scalar - 1)):
        with pytest.raises(JvpLimit, match="evaluator fuel"):
            _run(
                plan,
                (declaration,),
                parameters,
                fuel=fuel,
                max_reference_steps=reference,
            )


_MIXED = (
    _SOURCE.replace(
        "Real !{random, score, lane}", "Real !{random, score, lane, local}"
    ).replace(
        "        let q <- perform lane.chance(v)",
        "        let first <- perform lane.chance(v)\n"
        "        let second <- perform lane.other(first)\n"
        "        let q <- perform local.chance(second)",
    )
    + """
define lane_other(x : Real) : Real !{} =
    return x + 0.125

define peer_chance(x : Real) : Real !{} =
    return x * 0.5
"""
)


def _mixed():
    plan, first, site, (owners, instances, operations) = _fixture(_MIXED)
    return (
        plan,
        (
            first,
            RowParallelOperation(
                instances["lane"], operations["other"], owners["lane_other"].id
            ),
            RowParallelOperation(
                instances["local"], operations["chance"], owners["peer_chance"].id
            ),
        ),
        site,
        instances,
    )


def test_multiple_pairs_preserve_roles_identities_and_order_in_a_mixed_trace():
    plan, declarations, site, instances = _mixed()
    parameters = physical._request(site, torch.float64)
    report = _run(plan, tuple(reversed(declarations)), parameters)
    assert report.declarations == tuple(reversed(declarations))
    pairs = tuple((rule.instance, rule.operation) for rule in declarations)
    expected_roles = (
        *pairs,
        (instances["score"], SCORE_ADD),
        (instances["random"], RANDOM_SAMPLE),
        (instances["score"], SCORE_ADD),
    )
    assert tuple(item[:2] for item in report.request_order) == expected_roles * 2
    assert (
        tuple(item[2][2] for item in report.request_order) == ((0,),) * 6 + ((1,),) * 6
    )
    assert len(set(report.request_order)) == 12
    for row, ((p, x), (dp, dx)) in enumerate(
        zip(physical._ROWS, physical._DROWS, strict=True)
    ):
        expected = []
        actions = []
        factors = []
        factor_actions = []
        for v, dv in ((p, dp), (1 - p, -dp)):
            start = Fraction(1, 8) + v / 2
            next_ = start + Fraction(1, 8)
            expected.extend((start, next_, next_ / 2))
            actions.extend((dv / 2, dv / 2, dv / 4))
            factors.extend((next_ / 2, x))
            factor_actions.extend((dv / 4, dx))
        assert report.operation_values[row].tolist() == expected
        assert report.operation_jvp[row].tolist() == actions
        assert report.factor_scores[row].tolist() == factors
        assert report.factor_jvp[row].tolist() == factor_actions


def test_duplicate_and_missing_declarations_have_distinct_refusals():
    plan, declarations, site, _ = _mixed()
    parameters = physical._request(site, torch.float64)
    first, second, peer = declarations
    with pytest.raises(TypeError, match="nonempty tuple"):
        _run(plan, (), parameters)
    with pytest.raises(ValueError, match="duplicate row-parallel declaration"):
        _run(plan, declarations + (first,), parameters)
    with pytest.raises(JvpUnsupported, match="outward nominal instance has no"):
        _run(plan, (first, second), parameters)
    with pytest.raises(JvpUnsupported, match="reached nominal operation has no"):
        _run(plan, (first, peer), parameters)


def test_a_same_value_same_site_substitution_of_a_declared_instance_is_refused(
    monkeypatch,
):
    plan, declarations, site, _ = _mixed()
    first, second, peer = declarations
    declarations = first, second, replace(peer, implementation=first.implementation)
    parameters = physical._request(site, torch.float64)
    _run(plan, declarations, parameters)
    selected = plan.discharge.module
    owner = next(item for item in selected.computations if item.id == plan.computation)
    body = owner.body
    assert isinstance(body, Bind) and isinstance(body.first, Perform)
    request = body.first.request
    assert (request.instance, request.operation) == (first.instance, first.operation)
    changed = request.with_(instance=peer.instance)
    assert changed.origin == request.origin and changed.operation == request.operation
    mutated = selected.with_(
        computations=tuple(
            item.with_(body=body.with_(first=body.first.with_(request=changed)))
            if item.id == owner.id
            else item
            for item in selected.computations
        )
    )
    validate_module(mutated)
    monkeypatch.setattr(
        implementation,
        "discharge_module",
        lambda _: plan.discharge.with_(module=mutated),
    )
    with pytest.raises(ValueError, match="scalar nominal request schedule"):
        _run(plan, declarations, parameters)


@pytest.mark.parametrize("score", (False, True))
def test_deterministic_rows_support_empty_draw_tapes_with_or_without_score(score):
    source = (
        _SOURCE.replace("Real !{random, score, lane}", "Real !{score, lane}")
        .replace("        let b <- flip(q)\n", "")
        .replace("return x + s * real(b)", "return x + s * q")
    )
    if not score:
        source = (
            source.replace("Real !{score, lane}", "Real !{lane}")
            .replace("        perform score.add(weight(q))\n", "")
            .replace("        perform score.add(weight(x))\n", "")
        )
    plan, declaration, site, _ = _fixture(source)
    shared, rows, draws, ds, drows = physical._request(site, torch.float64)
    tapes = tuple(BernoulliRowReplay("Rows", ordinal, ()) for ordinal in range(2))
    report = _run(plan, (declaration,), (shared, rows, tapes, ds, drows))
    assert report.replay.log_scores.shape == report.draw_jvp.shape == (2, 0)
    assert report.factor_scores.shape == (2, 4 if score else 0)
    assert report.replay.tapes == tapes
    if score:
        assert (
            tuple(op for _, op, _ in report.request_order)
            == (
                declaration.operation,
                SCORE_ADD,
                SCORE_ADD,
            )
            * 2
        )
    else:
        assert (
            tuple(op for _, op, _ in report.request_order)
            == (declaration.operation,) * 2
        )
    for row, ((p, x), (dp, dx)) in enumerate(
        zip(physical._ROWS, physical._DROWS, strict=True)
    ):
        left, right = Fraction(1, 8) + p / 2, Fraction(1, 8) + (1 - p) / 2
        weighted = left + 2 * right
        assert report.operation_values[row].tolist() == [left, right]
        assert report.replay.values[row].item() == 3 * x + 2 * weighted
        assert report.value_jvp[row].item() == 3 * dx + weighted / 4 - dp
    with pytest.raises(ValueError, match="requires empty draw tapes"):
        _run(plan, (declaration,), (shared, rows, draws, ds, drows))
