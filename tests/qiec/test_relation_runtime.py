"""Checked fixed-word request and live provider tests."""

from fractions import Fraction
from hashlib import sha256
from math import log
from typing import cast

import didactic.api as dx
import pytest
import torch
from torch import nn

from quivers.core.algebras import LOG_PROB, MARKOV, Semiring
from quivers.core.relations import (
    Arc,
    Boundary,
    EPSILON,
    ProductiveEpsilonCycleError,
    RelationTopology,
)
from quivers.dsl import Compiler, parse
from quivers.qiec import (
    LOG_WEIGHT,
    REAL,
    CoreRuntimeProvider,
    ExecutionFailure,
    FixedRelationCostRequest,
    FixedRelationRequest,
    FixedRelationRuntimeProvider,
    ParameterId,
    RationalRelationSpec,
    RuntimeConfiguration,
    discharge_module,
    dumps,
    loads,
    run_named,
)
from quivers.qiec.numbers import host_value
from quivers.transpile import project_for_target
from tests.test_relation_composition import _INPUT, _OUTPUT


def _module(result):
    text = f"""
handler channel for Compute[Unit, {result}] : {result} -> {result} [coverage=total, forwards=none, implementation=foreign]
    apply(argument : Unit) resumes 1

define evaluate(argument : Unit) : {result} !{{}} =
    with instance relation : Compute[Unit, {result}] in
        handle relation with channel in
            let value <- perform relation.apply(argument)
            return value

define signed() : Real !{{}} =
    return -2.0
"""
    compiler = Compiler(
        parse(text),
        module_name="relation_runtime_test",
        file_path="relation_runtime_test.qvr",
    )
    compiler.compile()
    assert compiler.qiec_module is not None
    return compiler.qiec_module


def _request(operation, algebra: Semiring = MARKOV):
    names = ("duplicate_a", "tied_a", "other_b", "unit")
    ids = tuple(
        ParameterId.derive("relation-runtime", name) for name in ("a", "b", "unit")
    )
    a_id, b_id, unit_id = ids
    topology = RelationTopology(
        tapes=(_INPUT, _OUTPUT),
        input_tapes=1,
        n_states=2,
        arcs=(
            Arc(source=0, target=1, labels=(0, 0), weight=0),
            Arc(source=0, target=1, labels=(0, 0), weight=1),
            Arc(source=0, target=1, labels=(0, 1), weight=2),
        ),
        initial=(Boundary(state=0, weight=3),),
        final=(Boundary(state=1, weight=3),),
        weight_names=names,
    )
    spec = RationalRelationSpec.of(
        topology, algebra=algebra, weight_parameters=(a_id, a_id, b_id, unit_id)
    )
    values = torch.tensor([0.125, 0.25, 1.0], dtype=torch.float64)
    if algebra is LOG_PROB:
        values = values.log()
    a, b, one = values.unbind()
    bound = {a_id: nn.Parameter(a), b_id: nn.Parameter(b), unit_id: one}
    return (
        FixedRelationRequest(
            relation=spec,
            operation=operation,
            words=((0,), (0,)),
            max_states=16,
            max_work=16,
        ),
        bound,
        ids,
    )


@pytest.mark.parametrize(
    "operation, algebra, type_name, scalar_type",
    (
        ("pair_weight", MARKOV, "Real", REAL),
        ("pair_weight", LOG_PROB, "LogWeight", LOG_WEIGHT),
        ("conditional_log_prob", MARKOV, "LogWeight", LOG_WEIGHT),
        ("conditional_log_prob", LOG_PROB, "LogWeight", LOG_WEIGHT),
    ),
)
def test_serialized_fixed_relation_request_executes_in_checked_runtime(
    operation, algebra, type_name, scalar_type
):
    request, parameters, (a_id, b_id, _) = _request(operation, algebra)
    decoded = loads(dumps(request))
    assert isinstance(decoded, FixedRelationRequest) and decoded == request
    assert decoded.result_type == scalar_type
    runtime = RuntimeConfiguration(
        selections=(),
        providers=(
            CoreRuntimeProvider(),
            FixedRelationRuntimeProvider(decoded, parameters, handler_name="channel"),
        ),
    )
    module = _module(type_name)
    result = run_named(module, "evaluate", (None,), runtime=runtime)
    assert result.result_type == scalar_type
    value = result.value
    assert isinstance(value, torch.Tensor)
    mass = value if scalar_type == REAL else value.exp()
    assert mass.item() == pytest.approx(
        Fraction(1, 4) if operation == "pair_weight" else Fraction(1, 2)
    )
    if operation == "pair_weight":
        expected = [2.0, 0.0] if algebra is MARKOV else [1.0, 0.0]
    else:
        expected = [4.0, -2.0] if algebra is MARKOV else [0.5, -0.5]
    derivative = torch.autograd.grad(value, (parameters[a_id], parameters[b_id]))
    assert [grad.item() for grad in derivative] == pytest.approx(expected)
    with torch.no_grad():
        new_value = torch.tensor(0.25, dtype=torch.float64)
        parameters[a_id].copy_(new_value if algebra is MARKOV else new_value.log())
    updated = cast(
        torch.Tensor, run_named(module, "evaluate", (None,), runtime=runtime).value
    )
    actual = updated.item() if scalar_type == REAL else updated.exp().item()
    assert actual == pytest.approx(0.5 if operation == "pair_weight" else 2 / 3)
    assert host_value(run_named(module, "signed", runtime=runtime).value) == -2.0


def _optional_output_fixture():
    half, unit = tuple(
        ParameterId.derive("optional-output", name) for name in ("half", "unit")
    )
    topology = RelationTopology(
        tapes=(_INPUT, _OUTPUT),
        input_tapes=1,
        n_states=4,
        arcs=tuple(
            Arc(source=state, target=state + 1, labels=(EPSILON, label), weight=0)
            for state in range(3)
            for label in (EPSILON, 0)
        ),
        initial=(Boundary(state=0, weight=1),),
        final=(Boundary(state=3, weight=1),),
        weight_names=("half", "unit"),
    )
    spec = RationalRelationSpec.of(
        topology, algebra=MARKOV, weight_parameters=(half, unit)
    )
    request = FixedRelationRequest(
        relation=spec,
        operation="conditional_log_prob",
        words=((), (0,)),
        max_states=4,
        max_work=32,
    )
    probability = nn.Parameter(torch.tensor(0.5, dtype=torch.float64))
    parameters = {half: probability, unit: probability.new_ones(())}
    return request, parameters, probability


def _conditional_runtime(request, parameters):
    return RuntimeConfiguration(
        selections=(),
        providers=(
            CoreRuntimeProvider(),
            FixedRelationRuntimeProvider(request, parameters, handler_name="channel"),
        ),
    )


def test_fixed_conditional_checks_output_budget_on_first_execution():
    request, parameters, probability = _optional_output_fixture()
    module = _module("LogWeight")
    over_budget = _conditional_runtime(request, parameters)
    for _ in range(2):
        with pytest.raises(
            ExecutionFailure, match="fixed-word path plan exceeds max_states"
        ):
            run_named(module, "evaluate", (None,), runtime=over_budget)

    retained = _conditional_runtime(request.with_(max_states=7), parameters)
    for value in (0.5, 0.25):
        with torch.no_grad():
            probability.fill_(value)
        result = run_named(module, "evaluate", (None,), runtime=retained)
        # Among the eight length-three paths, three emit exactly one symbol.
        assert result.value.exp().item() == pytest.approx(3 / 8)
        assert torch.autograd.grad(result.value, probability)[
            0
        ].item() == pytest.approx(0.0)


def test_fixed_relation_provider_rejects_mismatched_check_and_native_targets():
    request, parameters, _ = _request("pair_weight")
    provider = FixedRelationRuntimeProvider(request, parameters, handler_name="channel")
    runtime = RuntimeConfiguration(
        selections=(), providers=(CoreRuntimeProvider(), provider)
    )
    with pytest.raises(ExecutionFailure, match="incompatible fixed relation handler"):
        run_named(_module("LogWeight"), "evaluate", (None,), runtime=runtime)
    module = _module("Real")
    discharged = discharge_module(module)
    for target in ("stan", "bugs", "jags"):
        projected = project_for_target(module, discharged, target)
        assert [(space.computation, space.reason) for space in projected.obstacles] == [
            (
                "evaluate",
                "installs the foreign handler `channel`, whose clause `apply` a runtime provider implements",
            )
        ]


def test_fixed_relation_request_checks_word_types_and_limits_before_binding():
    request, parameters, _ = _request("pair_weight")
    with pytest.raises(dx.ValidationError, match="invalid symbol"):
        request.with_(words=((2,), (0,)))
    with pytest.raises(dx.ValidationError, match="max_states"):
        request.with_(max_states=-1)
    depleted = request.with_(max_states=0)
    with pytest.raises(ValueError, match="max_states"):
        FixedRelationRuntimeProvider(depleted, parameters, handler_name="channel")


def _ambiguous_request(algebra):
    request, parameters, ids = _request("pair_weight", algebra)
    old = request.relation
    relation = old.with_(arcs=(*old.arcs[:2], (0, 1, (0, 0), 2)))
    return request.with_(relation=relation), parameters, ids


@pytest.mark.parametrize(
    "operation, algebra, original_sha",
    (
        (
            "pair_weight",
            MARKOV,
            "7ab3a5fe283a2b7700e45fc071a2f6c0204972f54a0376aaf1d35d571f870c39",
        ),
        (
            "pair_weight",
            LOG_PROB,
            "c6ab976d68f8b755b9f675bd2c124de7452c4dbf814b2a0183beffcc1709ca3f",
        ),
        (
            "conditional_log_prob",
            MARKOV,
            "85093aa240f74d0506d4dd6aaa75023a40376edd392204927e91218f33cad48d",
        ),
        (
            "conditional_log_prob",
            LOG_PROB,
            "029a88d9420910761cff3a501576e7266c2d5201029f0be5ab5acfb719d63754",
        ),
        (
            "path_entropy",
            MARKOV,
            "4e36459f4e4aac6a8751d59d0c1ff0ec57f66c837292c95c77da324935a93c4a",
        ),
        (
            "path_entropy",
            LOG_PROB,
            "0f2a045238265ce569f1f0c57ccaa4a53e7a49adf0e1dce2ac965a2a4189907d",
        ),
    ),
)
def test_fixed_relation_requests_keep_their_original_wire_bytes(
    operation, algebra, original_sha
):
    request, _, _ = _request(operation, algebra)
    text = dumps(request)
    assert sha256(text.encode("utf-8")).hexdigest() == original_sha
    assert loads(text) == request


@pytest.mark.parametrize("algebra", [MARKOV, LOG_PROB])
def test_checked_path_entropy_is_real_and_preserves_tied_gradients(algebra):
    request, parameters, (a_id, b_id, _) = _ambiguous_request(algebra)
    request = request.with_(operation="path_entropy")
    decoded = loads(dumps(request))
    assert isinstance(decoded, FixedRelationRequest) and decoded == request
    assert decoded.result_type == REAL
    runtime = RuntimeConfiguration(
        selections=(),
        providers=(
            CoreRuntimeProvider(),
            FixedRelationRuntimeProvider(decoded, parameters, handler_name="channel"),
        ),
    )
    module = _module("Real")
    outcome = run_named(module, "evaluate", (None,), runtime=runtime)
    assert outcome.result_type == REAL
    assert isinstance(outcome.value, torch.Tensor)
    assert outcome.value.item() == pytest.approx(1.5 * log(2))
    actual = torch.autograd.grad(outcome.value, (parameters[a_id], parameters[b_id]))
    expected = (2 * log(2), -log(2)) if algebra is MARKOV else (log(2) / 4, -log(2) / 4)
    assert tuple(derivative.item() for derivative in actual) == pytest.approx(expected)
    with torch.no_grad():
        parameters[b_id].copy_(parameters[a_id])
    updated = run_named(module, "evaluate", (None,), runtime=runtime)
    assert isinstance(updated.value, torch.Tensor)
    assert updated.value.item() == pytest.approx(log(3))
    with pytest.raises(ExecutionFailure, match="incompatible fixed relation handler"):
        run_named(_module("LogWeight"), "evaluate", (None,), runtime=runtime)


@pytest.mark.parametrize("algebra", [MARKOV, LOG_PROB])
def test_signed_additive_path_cost_round_trip_and_original_gradients(algebra):
    base, parameters, (a_id, b_id, _) = _ambiguous_request(algebra)
    request = FixedRelationCostRequest(
        relation=base.relation,
        words=base.words,
        max_states=base.max_states,
        max_work=base.max_work,
        initial_costs=(-1.0,),
        arc_costs=(-7.0, 1.0, -2.0),
        final_costs=(0.5,),
    )
    decoded = loads(dumps(request))
    assert isinstance(decoded, FixedRelationCostRequest) and decoded == request
    assert decoded.operation == "expected_path_cost"
    assert decoded.result_type == REAL
    runtime = RuntimeConfiguration(
        selections=(),
        providers=(
            CoreRuntimeProvider(),
            FixedRelationRuntimeProvider(decoded, parameters, handler_name="channel"),
        ),
    )
    module = _module("Real")
    result = run_named(module, "evaluate", (None,), runtime=runtime)
    assert result.result_type == REAL
    assert isinstance(result.value, torch.Tensor)
    assert result.value.item() == pytest.approx(-3.0)
    gradients = torch.autograd.grad(result.value, (parameters[a_id], parameters[b_id]))
    expected = [-2.0, 1.0] if algebra is MARKOV else [-0.25, 0.25]
    assert [grad.item() for grad in gradients] == pytest.approx(expected)
    with torch.no_grad():
        parameters[b_id].copy_(parameters[a_id])
    updated = run_named(module, "evaluate", (None,), runtime=runtime)
    assert isinstance(updated.value, torch.Tensor)
    assert updated.value.item() == pytest.approx(-8 / 3 - 0.5)


@pytest.mark.parametrize(
    "arc_costs, final_costs, diagnostic",
    (
        (None, None, "at least one cost group"),
        ((0.0, 1.0), None, "one finite value"),
        (None, (float("inf"),), "one finite value"),
    ),
)
def test_expected_cost_validates_each_original_occurrence_group(
    arc_costs, final_costs, diagnostic
):
    base, _, _ = _request("pair_weight")
    with pytest.raises(dx.ValidationError, match=diagnostic):
        FixedRelationCostRequest(
            relation=base.relation,
            words=base.words,
            max_states=base.max_states,
            max_work=base.max_work,
            arc_costs=arc_costs,
            final_costs=final_costs,
        )


def test_serialized_shared_cyclic_cost_reuses_checked_closure():
    base, parameters, (loop_id, _, _) = _request("pair_weight")
    relation = base.relation.with_(
        n_states=1,
        arcs=((0, 0, (None, None), 0), (0, 0, (None, None), 1)),
        final=((0, 3),),
    )
    request = FixedRelationCostRequest(
        relation=relation,
        words=((), ()),
        max_states=16,
        max_work=16,
        max_closure_size=2,
        arc_costs=(-2.0, -4.0),
    )
    decoded = loads(dumps(request))
    assert isinstance(decoded, FixedRelationCostRequest)
    provider = FixedRelationRuntimeProvider(decoded, parameters, handler_name="channel")
    runtime = RuntimeConfiguration(
        selections=(), providers=(CoreRuntimeProvider(), provider)
    )
    result = run_named(_module("Real"), "evaluate", (None,), runtime=runtime)
    assert isinstance(result.value, torch.Tensor)
    assert result.value.item() == pytest.approx(-1.0)
    (gradient,) = torch.autograd.grad(result.value, parameters[loop_id])
    assert gradient.item() == pytest.approx(-32 / 3)
    with pytest.raises(ValueError, match="max_closure_size"):
        FixedRelationRuntimeProvider(
            decoded.with_(max_closure_size=1), parameters, handler_name="channel"
        )


@pytest.mark.parametrize(
    "algebra, original_sha",
    (
        (MARKOV, "259ff7a11d15346c53a69eaabb2e82c66a5409e1669f85597c492f1eab763858"),
        (LOG_PROB, "5c73372ce9766ccf6e67d312c1f7967d457bd08f281a07dc5ddc586de2057c50"),
    ),
)
def test_signed_cost_requests_keep_their_original_wire_bytes(algebra, original_sha):
    request, _, _ = _request("path_entropy", algebra)
    cost = FixedRelationCostRequest(
        relation=request.relation,
        words=request.words,
        max_states=16,
        max_work=16,
        arc_costs=(-1.0, 1.0, 0.0),
    )
    encoded = dumps(cost)
    assert sha256(encoded.encode("utf-8")).hexdigest() == original_sha
    assert loads(encoded) == cost


@pytest.mark.parametrize(
    "algebra, scalar_name, scalar_type",
    [(MARKOV, "Real", REAL), (LOG_PROB, "LogWeight", LOG_WEIGHT)],
)
def test_checked_best_path_weight_uses_exact_ranking_and_tied_occurrence_gradients(
    algebra, scalar_name, scalar_type
):
    base, parameters, (a_id, b_id, _) = _request("pair_weight", algebra)
    relation = base.relation.with_(
        n_states=3,
        arcs=(
            (0, 1, (0, None), 0),
            (0, 1, (0, None), 2),
            (1, 2, (None, 0), 1),
        ),
        final=((2, 3),),
    )
    request = base.with_(relation=relation, operation="best_path_weight")
    decoded = loads(dumps(request))
    assert isinstance(decoded, FixedRelationRequest)
    assert decoded == request and decoded.result_type == scalar_type
    a, b = parameters[a_id], parameters[b_id]
    tied = Fraction(1, 8) if algebra is MARKOV else Fraction(-1000)
    with torch.no_grad():
        a.fill_(float(tied))
        b.fill_(float(tied))
    evaluator = _module(scalar_name)

    def evaluate(observation: FixedRelationRequest) -> torch.Tensor:
        runtime = RuntimeConfiguration(
            selections=(),
            providers=(
                CoreRuntimeProvider(),
                FixedRelationRuntimeProvider(
                    observation, parameters, handler_name="channel"
                ),
            ),
        )
        result = run_named(evaluator, "evaluate", (None,), runtime=runtime)
        assert result.result_type == scalar_type
        assert isinstance(result.value, torch.Tensor)
        return result.value

    # both paths weigh tied * tied and read four slots: (0, 2) reads
    # slots 3, 0, 1, 3 and (1, 2) reads slots 3, 2, 1, 3, so (1, 2) reads
    # slot 0 fewer times and ranks first; it reads a once and b once
    tied_result = evaluate(decoded)
    assert tied_result.item() == (tied * tied if algebra is MARKOV else 2 * tied)
    tie_gradient = torch.autograd.grad(tied_result, (a, b))
    assert tuple(derivative.item() for derivative in tie_gradient) == (
        (float(tied), float(tied)) if algebra is MARKOV else (1.0, 1.0)
    )
    query = relation.bind(parameters).query(base.words)
    chosen = query.best_path()
    assert chosen is not None and chosen.arc_ids == (1, 2)
    sum_mass = evaluate(decoded.with_(operation="pair_weight"))
    assert sum_mass.item() == pytest.approx(
        float(2 * tied * tied) if algebra is MARKOV else float(2 * tied) + log(2)
    )
    # a smaller b leaves (0, 2), which reads a twice, the heavier path
    with torch.no_grad():
        b.fill_(float(tied / 2 if algebra is MARKOV else tied - 1))
    chosen = query.best_path()
    assert chosen is not None and chosen.arc_ids == (0, 2)
    updated = evaluate(decoded)
    assert updated.item() == (tied * tied if algebra is MARKOV else 2 * tied)
    updated_gradient = torch.autograd.grad(updated, (a, b))
    assert tuple(derivative.item() for derivative in updated_gradient) == (
        (float(2 * tied), 0.0) if algebra is MARKOV else (2.0, 0.0)
    )

    absent = evaluate(decoded.with_(words=((1,), (0,))))
    assert absent.item() == (0.0 if algebra is MARKOV else -torch.inf)
    assert not absent.requires_grad


def test_checked_best_path_weight_ranks_a_productive_cycle():
    base, parameters, (a_id, _, _) = _request("pair_weight")
    # one state with an epsilon loop on slot 0 (a = 1/8) and unit start and
    # stop: the n-th path passes the loop n times and weighs (1/8) ** n, so
    # the best path is the empty one, of weight 1, and no derivative reaches a
    relation = base.relation.with_(
        n_states=1,
        arcs=((0, 0, (None, None), 0),),
        final=((0, 3),),
    )
    best = base.with_(
        relation=relation,
        operation="best_path_weight",
        words=((), ()),
        max_closure_size=1,
    )
    assert loads(dumps(best)) == best
    # without closure permission a cycle is refused as for every operation
    with pytest.raises(ProductiveEpsilonCycleError, match="productive"):
        FixedRelationRuntimeProvider(
            best.with_(max_closure_size=None), parameters, handler_name="channel"
        )
    module = _module("Real")

    def evaluate() -> torch.Tensor:
        runtime = RuntimeConfiguration(
            selections=(),
            providers=(
                CoreRuntimeProvider(),
                FixedRelationRuntimeProvider(best, parameters, handler_name="channel"),
            ),
        )
        return cast(
            torch.Tensor, run_named(module, "evaluate", (None,), runtime=runtime).value
        )

    weight = evaluate()
    assert weight.item() == 1.0
    a = parameters[a_id]
    (derivative,) = torch.autograd.grad(weight, (a,), allow_unused=True)
    assert derivative is None or derivative.item() == 0.0
    # a loop above one makes every path outweighed by a longer one
    with torch.no_grad():
        a.fill_(2.0)
    with pytest.raises(ExecutionFailure, match="weight above one"):
        evaluate()
