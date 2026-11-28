"""An authored regular string EP query runs through the ordinary QIEC provider."""

from hashlib import sha256
from math import log

import didactic.api as dx
import pytest
import torch

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    CoreRuntimeProvider,
    ExecutionFailure,
    ParameterId,
    QiecModule,
    RegularStringEPConfig,
    RegularStringEPPolicy,
    RegularStringEPRequest,
    RegularStringEPRuntimeProvider,
    RuntimeConfiguration,
    StringFactorGraphSpec,
    TreeStringGraphRequest,
    TreeStringGraphRuntimeProvider,
    discharge_module,
    dumps,
    loads,
    run_named,
)
from quivers.transpile import project_for_target

_MODULE = "regular_ep_query"
_GRAPH = """object Segments : FinSet 2
object Wrong : FinSet 2

relation lexicon [algebra=logprob, states=2]
    output Segments
    initial 0 [weight=one]
    arc 0 -> 1 [labels=(0), weight=zero_word]
    arc 0 -> 1 [labels=(1), weight=one_word]
    final 1 [weight=one]

relation reference [algebra=logprob, states=2]
    output Segments
    initial 0 [weight=one]
    arc 0 -> 1 [labels=(0), weight=reference_mass]
    arc 0 -> 1 [labels=(1), weight=reference_mass]
    final 1 [weight=one]

relation wrong [algebra=logprob, states=2]
    output Wrong
    initial 0 [weight=one]
    arc 0 -> 1 [labels=(0), weight=one]
    arc 0 -> 1 [labels=(1), weight=one]
    final 1 [weight=one]

string_graph latent
    variable word : Segments
    factor lexicon(word)
"""


def _compile_belief_source(source, request):
    size = len(request.words)
    result_type = (
        "(String * String * Int * Bool * Real * Bool * "
        f"Tensor[LogWeight]([{size}]) * Int)"
    )
    name = request.handler_name
    authored = (
        source
        + f"""
instance projection : Compute[Unit, {result_type}]
handler {name} for Compute[Unit, {result_type}] : {result_type} -> {result_type} [coverage=total, forwards=none, implementation=foreign]
    apply resumes 1

define belief : {result_type} !{{}} =
    handle projection with {name} in
        let report <- perform projection.apply(unit)
        return report
"""
    )
    wire_module = loads(
        dumps(Compiler(parse(authored), module_name=_MODULE).qiec_module)
    )
    assert isinstance(wire_module, QiecModule)
    return wire_module


def _fixture():
    compiler = Compiler(parse(_GRAPH), module_name=_MODULE)
    config = RegularStringEPConfig(
        bases=(("word", compiler.relation_specs["reference"]),),
        features=(("word", ((0,), (1,))),),
        penalty=0.0,
        max_sweeps=2,
        max_states=128,
        max_work=256,
        tolerance=1e-9,
        projection_tolerance=1e-12,
    )
    request = RegularStringEPRequest(
        graph=compiler.string_graph_specs["latent"],
        config=config,
        variable="word",
        words=((1,), (), (0,)),
    )
    wire_module = _compile_belief_source(_GRAPH, request)
    owner = torch.nn.Parameter(torch.tensor(log(3), dtype=torch.float64))
    parameters = {
        ParameterId.derive(_MODULE, "relation_weights", name): value
        for name, value in (
            ("zero_word", owner),
            ("one_word", owner.new_zeros(())),
            ("one", owner.new_zeros(())),
            ("reference_mass", owner.new_zeros(())),
        )
    }
    return compiler, wire_module, request, parameters, owner


def _run(module, provider):
    return run_named(
        module, "belief", runtime=RuntimeConfiguration(providers=(provider,))
    )


_PAIR_GRAPH = """object Segments : FinSet 2
object Wrong : FinSet 2

relation coupling [algebra=logprob, states=2]
    {side} Segments
    output Segments
    initial 0 [weight=unit]
    arc 0 -> 1 [labels=(0, 0), weight=same]
    arc 0 -> 1 [labels=(0, 1), weight=unit]
    arc 0 -> 1 [labels=(1, 0), weight=unit]
    arc 0 -> 1 [labels=(1, 1), weight=same]
    final 1 [weight=unit]

relation left_prior [algebra=logprob, states=2]
    output Segments
    initial 0 [weight=unit]
    arc 0 -> 1 [labels=(0), weight=two]
    arc 0 -> 1 [labels=(1), weight=unit]
    final 1 [weight=unit]

relation right_prior [algebra=logprob, states=2]
    output Segments
    initial 0 [weight=unit]
    arc 0 -> 1 [labels=(0), weight=unit]
    arc 0 -> 1 [labels=(1), weight=three]
    final 1 [weight=unit]

relation reference [algebra=logprob, states=2]
    {side} Segments
    initial 0 [weight=unit]
    arc 0 -> 1 [labels=(0), weight=unit]
    arc 0 -> 1 [labels=(1), weight=unit]
    final 1 [weight=unit]

relation wrong [algebra=logprob, states=2]
    input Wrong
    initial 0 [weight=unit]
    arc 0 -> 1 [labels=(0), weight=unit]
    arc 0 -> 1 [labels=(1), weight=unit]
    final 1 [weight=unit]

string_graph latent
    variable x : Segments
    variable y : Segments{observation}
    factor coupling(x, y)
    factor left_prior(x)
    factor right_prior(y)

string_graph_score partition : LogWeight [operation=tree_partition, graph=latent]
"""


def _pair_oriented_fixture(observed, mixed):
    source = _PAIR_GRAPH.format(
        observation=" [observed=(1)]" if observed else "",
        side="input" if mixed else "output",
    )
    compiler = Compiler(parse(source), module_name=_MODULE)
    config = RegularStringEPConfig(
        bases=tuple(
            (name, compiler.relation_specs["reference"]) for name in ("x", "y")
        ),
        features=(("x", ((0,), (1,))), ("y", ((0,), (1,)))),
        penalty=0.0,
        max_sweeps=8,
        max_states=160,
        max_work=600,
        tolerance=1e-7,
        projection_tolerance=1e-9,
    )
    request = RegularStringEPRequest(
        graph=compiler.string_graph_specs["latent"],
        config=config,
        variable="x",
        words=((1,), (), (0,)),
    )
    assert request.graph.relations[0][1].input_tapes == int(mixed)
    assert compiler.relation_specs["reference"].input_tapes == int(mixed)
    return compiler, _compile_belief_source(source, request), request


@pytest.mark.parametrize("observed", [False, True])
def test_checked_regular_ep_uses_same_live_model_across_tape_orientations(observed):
    owner = torch.nn.Parameter(torch.zeros((), dtype=torch.float64))
    parameters = {
        ParameterId.derive(_MODULE, "relation_weights", name): value
        for name, value in (
            ("same", owner),
            ("unit", owner.new_zeros(())),
            ("two", owner.new_tensor(log(2))),
            ("three", owner.new_tensor(log(3))),
        )
    }
    routes = []
    for mixed in (False, True):
        compiler, module, request = _pair_oriented_fixture(observed, mixed)
        request = loads(dumps(request))
        assert isinstance(request, RegularStringEPRequest)
        if mixed:
            with pytest.raises(dx.ValidationError, match="nominal tapes"):
                request.with_(
                    config=request.config.with_(
                        bases=(
                            ("x", compiler.relation_specs["wrong"]),
                            request.config.bases[1],
                        ),
                    )
                )
        exact = TreeStringGraphRequest(
            graph=request.graph, variable="x", max_states=160, max_work=600
        )
        partition_provider = TreeStringGraphRuntimeProvider.for_score(
            "partition", exact, parameters
        )
        runtime = RuntimeConfiguration(
            providers=(CoreRuntimeProvider(), partition_provider)
        )
        ep_provider = RegularStringEPRuntimeProvider(request, parameters)
        routes.append((module, runtime, ep_provider))

    for mass in (3, 5):
        with torch.no_grad():
            owner.fill_(log(mass))
        # Enumerate the four unnormalized assignments in lexicographic order.
        terms = (0 if observed else 2 * mass, 6, 0 if observed else 1, 3 * mass)
        total = sum(terms)
        expected = (sum(terms[2:]) / total, 0, sum(terms[:2]) / total)
        probability_derivative = (terms[0] + terms[3]) / total
        reports = []
        for module, runtime, ep_provider in routes:
            partition = run_named(module, "partition", runtime=runtime).value
            assert partition.item() == pytest.approx(log(total), abs=1e-14)
            derivative = torch.autograd.grad(partition, owner)[0]
            assert derivative.item() == pytest.approx(probability_derivative, abs=1e-14)
            report = _run(module, ep_provider).value
            assert report[0] == "converged" and report[5].item()
            assert report[6].exp().tolist() == pytest.approx(expected, abs=5e-8)
            assert not report[6].requires_grad
            reports.append(report)
        assert reports[0][:2] == reports[1][:2]
        for canonical, mixed in zip(reports[0][2:], reports[1][2:], strict=True):
            torch.testing.assert_close(canonical, mixed, atol=0, rtol=0)


def test_checked_regular_belief_matches_current_normalized_weights_and_nominal_word_order():
    _, module, request, parameters, owner = _fixture()
    wire = dumps(request)
    restored = loads(wire)
    assert isinstance(restored, RegularStringEPRequest) and dumps(restored) == wire
    assert restored == request
    provider = RegularStringEPRuntimeProvider(restored, parameters)
    for mass in (3.0, 0.25):
        with torch.no_grad():
            owner.fill_(log(mass))
        run = _run(module, provider)
        assert run.result_type == request.result_type
        status, reason, sweeps, measured, residual, available, scores, attempted = (
            run.value
        )
        assert (
            status,
            reason,
            sweeps.item(),
            measured.item(),
            available.item(),
            attempted.item(),
        ) == (
            "converged",
            "",
            1,
            True,
            True,
            1,
        )
        assert residual.item() <= request.config.tolerance
        assert scores[1].item() == -torch.inf
        assert scores.exp().tolist() == pytest.approx(
            [1 / (1 + mass), 0.0, mass / (1 + mass)], abs=1e-10
        )
        assert not scores.requires_grad


def test_checked_regular_belief_reports_distinct_outer_inner_and_resource_limits():
    _, module, request, parameters, _ = _fixture()
    for options, status, available in (
        ({"max_sweeps": 1, "tolerance": None}, "limit", True),
        ({"projection_max_iterations": 1}, "projection_failed", True),
        ({"max_states": 1}, "resource_limit", False),
    ):
        changed = request.with_(config=request.config.with_(**options))
        assert changed.handler_name == request.handler_name
        provider = RegularStringEPRuntimeProvider(changed, parameters)
        actual, reason, sweeps, measured, _, usable, scores, attempted = _run(
            module, provider
        ).value
        assert actual == status and usable.item() is available
        assert measured.item() is (status == "limit")
        if status == "resource_limit":
            assert "max_states" in reason
            assert attempted.item() == sweeps.item() == 0
            assert scores.isneginf().all()
        elif status == "projection_failed":
            assert reason == "limit" and sweeps.item() == 0 and attempted.item() == 1
            assert scores.exp().tolist() == [0.5, 0.0, 0.5]


def test_named_runtime_caps_retained_moments_and_prefix_groups_on_each_call():
    _, module, request, parameters, owner = _fixture()
    config = request.config.with_(penalty=3.0, max_sweeps=1, tolerance=None)
    request = request.with_(config=config)
    original_wire = dumps(request)
    provider = RegularStringEPRuntimeProvider(
        request, parameters, max_moment_evaluations=4, max_prefix_group_cells=4
    )
    for weight in (3.0, 5.0):
        with torch.no_grad():
            owner.fill_(log(weight))
        status, _, sweeps, _, _, usable, scores, attempted = _run(
            module, provider
        ).value
        assert status == "limit" and usable.item() and sweeps.item() == 1
        assert attempted.item() == 1  # Stable report count covers only the final pass.
        assert scores.exp().tolist() == [0.5, 0.0, 0.5]
        assert not scores.requires_grad
    assert dumps(request) == original_wire

    for options, limit in (
        ({"max_moment_evaluations": 3}, "max_moment_evaluations"),
        ({"max_prefix_group_cells": 3}, "max_prefix_group_cells"),
    ):
        limited = RegularStringEPRuntimeProvider(request, parameters, **options)
        status, reason, _, _, _, usable, scores, _ = _run(module, limited).value
        assert status == "resource_limit" and limit in reason
        assert not usable.item() and scores.isneginf().all()
    with pytest.raises(ValueError, match="max_moment_evaluations"):
        RegularStringEPRuntimeProvider(request, parameters, max_moment_evaluations=True)


@pytest.mark.parametrize(
    ("slots", "distribution"),
    [
        (("zero_word", "one_word"), "tilted distribution"),
        (("reference_mass",), "regular belief or cavity"),
    ],
)
def test_log_zero_normalizer_reports_unavailable_and_recovers(slots, distribution):
    _, module, request, parameters, _ = _fixture()
    provider = RegularStringEPRuntimeProvider(request, parameters)
    with torch.no_grad():
        for name in slots:
            parameters[ParameterId.derive(_MODULE, "relation_weights", name)].fill_(
                -torch.inf
            )
    report = _run(module, provider)
    assert report.result_type == request.result_type
    status, reason, sweeps, measured, _, available, scores, attempted = report.value
    assert status == "zero_mass" and distribution in reason
    assert sweeps.item() == attempted.item() == 0
    assert not measured.item() and not available.item() and scores.isneginf().all()

    with torch.no_grad():
        for name in slots:
            parameters[ParameterId.derive(_MODULE, "relation_weights", name)].zero_()
    assert _run(module, provider).value[0] == "converged"


def test_invalid_weights_are_not_reported_as_zero_normalizers():
    _, module, request, parameters, owner = _fixture()
    with torch.no_grad():
        owner.fill_(torch.inf)
    with pytest.raises(ExecutionFailure, match="carrier"):
        _run(module, RegularStringEPRuntimeProvider(request, parameters))


def test_portable_policy_keeps_old_bytes_and_initializes_native_ep_from_warm_sites():
    _, module, request, parameters, owner = _fixture()
    assert sha256(dumps(request).encode()).hexdigest() == (
        "a4953d7519d41ddf15bd64027e1c39ac25c23a3963a9545372e00dbbc80c4812"
    )
    assert sha256(dumps(request.config).encode()).hexdigest() == (
        "433b83e73f43aadc2a4ccec7baac37eb83d290191f4bc72d8547275600173164"
    )
    limited = request.with_(config=request.config.with_(max_sweeps=0, tolerance=None))
    policy = RegularStringEPPolicy(
        config=limited.config,
        projection_optimizer="fixed_lipschitz",
        initial_sites=((0, "word", ((0,), (1,)), (log(4), 0.0), 7.0),),
    )
    wire = dumps(policy)
    actual = loads(wire)
    assert isinstance(actual, RegularStringEPPolicy) and dumps(actual) == wire
    assert actual.objective == "regular_string_ep"
    assert actual.gradient_policy == "detached" and actual.error_guarantee == "none"
    result = actual.infer(request.graph, parameters)
    assert result.status == "limit" and result.sweeps == 0
    assert result.sites[0].log_scale.item() == 7.0
    assert result.sites[0].features == ((0,),)
    assert result.updates[0].fit.optimizer == "fixed_lipschitz"
    assert result.moment_evaluations == 2 + result.updates[0].fit.iterations
    assert not result.marginals["word"].log_prob((0,)).requires_grad

    limited = loads(dumps(limited))
    assert isinstance(limited, RegularStringEPRequest)
    provider = RegularStringEPRuntimeProvider(limited, parameters, policy=actual)
    report = _run(module, provider).value
    assert report[0] == "limit" and report[2].item() == 0 and report[5].item()
    assert report[6].exp().tolist() == pytest.approx([0.2, 0.0, 0.8])
    with pytest.raises(ValueError, match="exact request config"):
        RegularStringEPRuntimeProvider(request, parameters, policy=actual)

    repeated = policy.with_(config=request.config)
    result = repeated.infer(request.graph, parameters)
    assert result.status == "converged" and result.sweeps == 1
    assert result.moment_evaluations > result.updates[0].fit.moment_evaluations
    assert result.marginals["word"].log_prob((0,)).exp().item() == pytest.approx(0.75)
    assert owner.requires_grad and owner.grad is None


def test_regular_ep_policy_refuses_unsupported_guarantees_and_bad_initials(monkeypatch):
    compiler, _, request, parameters, _ = _fixture()
    site = (0, "word", ((0,), (1,)), (0.0, 0.0), 0.0)
    policy = RegularStringEPPolicy(config=request.config, initial_sites=(site,))
    for gradient in ("finite_unrolled", "converged"):
        with pytest.raises(dx.ValidationError, match="detached gradient policy"):
            policy.with_(gradient_policy=gradient)
    with pytest.raises(dx.ValidationError, match="global posterior error"):
        policy.with_(error_guarantee="certified_global")
    for bad in (
        (*site[:3], (0.0, float("inf")), 0.0),
        (*site[:3], (False, 0.0), 0.0),
        (*site[:3], (0.0, 0.0), float("nan")),
    ):
        with pytest.raises(dx.ValidationError, match="finite floats"):
            policy.with_(initial_sites=(bad,))

    def unexpected_bind(*_args, **_kwargs):
        raise AssertionError("invalid initial sites must refuse before graph binding")

    monkeypatch.setattr(StringFactorGraphSpec, "bind", unexpected_bind)
    wrong = policy.with_(
        config=policy.config.with_(bases=(("word", compiler.relation_specs["wrong"]),))
    )
    with pytest.raises(ValueError, match="matching nominal tapes"):
        wrong.infer(request.graph, parameters)
    with pytest.raises(ValueError, match="match graph and feature order"):
        policy.with_(initial_sites=((0, "word", ((1,), (0,)), (0.0, 0.0), 0.0),)).infer(
            request.graph, parameters
        )
    duplicate = request.graph.with_(
        factors=(*request.graph.factors, *request.graph.factors)
    )
    with pytest.raises(ValueError, match="match graph and feature order"):
        policy.with_(initial_sites=((1, *site[1:]), site)).infer(duplicate, parameters)


def test_regular_ep_provider_caches_static_identity_only(monkeypatch):
    _, module, request, parameters, owner = _fixture()
    provider = RegularStringEPRuntimeProvider(request, parameters)

    def unexpected_lookup(_request):
        raise AssertionError("the attached provider must reuse its immutable identity")

    for attribute in ("handler_name", "result_type"):
        monkeypatch.setattr(
            RegularStringEPRequest, attribute, property(unexpected_lookup)
        )
    for weight, expected in ((log(3), 0.75), (log(0.25), 0.2)):
        with torch.no_grad():
            owner.fill_(weight)
        run = _run(module, provider)
        assert run.value[0] == "converged"
        assert run.value[6][-1].exp().item() == pytest.approx(expected)


def test_regular_belief_refuses_same_shape_substitution_and_reports_foreign_target_boundary():
    compiler, module, request, parameters, _ = _fixture()
    with pytest.raises(dx.ValidationError, match="nominal tapes"):
        request.with_(
            config=request.config.with_(
                bases=(("word", compiler.relation_specs["wrong"]),)
            )
        )
    with pytest.raises(dx.ValidationError, match="distinct words"):
        request.with_(words=((1,), (1,)))
    with pytest.raises(dx.ValidationError, match="query alphabet"):
        request.with_(words=((2,),))
    changed = request.with_(words=tuple(reversed(request.words)))
    assert (
        changed.result_type == request.result_type
        and changed.handler_name != request.handler_name
    )
    with pytest.raises(ExecutionFailure, match="unknown fixed relation handler"):
        _run(module, RegularStringEPRuntimeProvider(changed, parameters))
    report = project_for_target(module, discharge_module(module), "stan")
    assert any(
        item.computation == "belief" and request.handler_name in item.reason
        for item in report.obstacles
    )


def test_native_regular_ep_can_select_checked_finite_projection_frontiers():
    _, module, request, parameters, owner = _fixture()
    policy = RegularStringEPPolicy(
        config=request.config, projection_optimizer="fixed_lipschitz"
    )
    frontiers = (("word", ((0,),)),)
    provider = RegularStringEPRuntimeProvider(
        request, parameters, policy=policy, projection_frontiers=frontiers
    )
    for weight in (3.0, 5.0):
        with torch.no_grad():
            owner.fill_(log(weight))
        status, _, _, _, _, available, scores, _ = _run(module, provider).value
        assert status == "converged" and available.item()
        assert scores.exp().tolist() == pytest.approx(
            [1 / (weight + 1), 0.0, weight / (weight + 1)], abs=3e-12
        )
        assert not scores.requires_grad

    result = policy.infer(request.graph, parameters, projection_frontiers=frontiers)
    fit = result.updates[0].fit
    assert fit.frontier_sizes == (1,) and fit.frontier_checks == 1
    assert fit.restricted_moment_evaluations > 0

    with pytest.raises(ValueError, match="fixed_lipschitz"):
        RegularStringEPRuntimeProvider(
            request, parameters, projection_frontiers=frontiers
        )
    with pytest.raises(ValueError, match="full candidate order"):
        RegularStringEPRuntimeProvider(
            request,
            parameters,
            policy=policy,
            projection_frontiers=(("word", ((1,), (0,))),),
        )
