"""Observations of checked string graphs over two-word supports.

Each accepted word has one or two explicit alignments. The exact tree
and finite beam cases differentiate the live factor. The regular EP cases
exercise representable features and a detached checked result. The joint
alignment MAP tests require agreement of the complete words and check an
iteration-limited result separately. A checked MAP wrapper meters exact
witnesses. A finite EP schedule differentiates its executed Newton steps.
"""

from collections.abc import Callable
from fractions import Fraction
from functools import partial
from math import log

import torch

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    FiniteStringEPRequest,
    FiniteStringEPRuntimeProvider,
    JointAlignmentMapConfig,
    JointAlignmentMapFeatureBudgetConfig,
    JointAlignmentMapRequest,
    JointAlignmentMapRuntimeProvider,
    ParameterId,
    PrunedStringBPConfig,
    PrunedStringGraphRequest,
    PrunedStringGraphRuntimeProvider,
    QiecModule,
    RegularStringEPConfig,
    RegularStringEPPolicy,
    RegularStringEPRequest,
    RegularStringEPRuntimeProvider,
    RuntimeConfiguration,
    TreeStringGraphRequest,
    TreeStringGraphRuntimeProvider,
    dumps,
    loads,
    run_named,
)
from tests.evidence.checks._registry import Run
from tests.qiec import test_alignment_map_runtime as map_fixture
from tests.qiec import test_finite_ep_runtime as ep_fixture

_MODULE = "evidence_graph_inference"
_WORDS = ((0,), (1,))
_SOURCE = """object Letter : FinSet 2

string_graph choice
    variable x : Letter
    factor left(x)
    factor right(x)

string_graph_score partition : LogWeight [operation=tree_partition, graph=choice]

relation left [algebra=logprob, states=3]
    output Letter
    initial 0 [weight=unit]
    arc 0 -> 1 [labels=(eps), weight=unit]
    arc 1 -> 2 [labels=(0), weight=left_zero]
    arc 1 -> 2 [labels=(0), weight=left_duplicate]
    arc 0 -> 2 [labels=(1), weight=left_one]
    final 2 [weight=unit]

relation right [algebra=logprob, states=2]
    output Letter
    initial 0 [weight=unit]
    arc 0 -> 1 [labels=(0), weight=right_zero]
    arc 0 -> 1 [labels=(1), weight=unit]
    final 1 [weight=unit]

relation reference [algebra=logprob, states=2]
    output Letter
    initial 0 [weight=unit]
    arc 0 -> 1 [labels=(0), weight=unit]
    arc 0 -> 1 [labels=(1), weight=unit]
    final 1 [weight=unit]
"""


def _compile(native: str = "") -> Compiler:
    return Compiler(parse(_SOURCE + native), module_name=_MODULE)


def _wrapped(handler: str, result: str) -> QiecModule:
    source = f"""
instance query : Compute[Unit, {result}]
handler {handler} for Compute[Unit, {result}] : {result} -> {result} [coverage=total, forwards=none, implementation=foreign]
    apply resumes 1

define beliefs : {result} !{{}} =
    handle query with {handler} in
        let value <- perform query.apply(unit)
        return value
"""
    module = loads(dumps(_compile(source).qiec_module))
    assert isinstance(module, QiecModule)
    return module


def _weights(right_zero: torch.Tensor) -> dict[ParameterId, torch.Tensor]:
    return {
        ParameterId.derive(_MODULE, "relation_weights", name): value
        for name, value in (
            ("right_zero", right_zero),
            ("unit", right_zero.new_zeros(())),
            ("left_zero", right_zero.new_tensor(-1 / 8)),
            ("left_duplicate", right_zero.new_tensor(-1 / 4)),
            ("left_one", right_zero.new_tensor(-5 / 8)),
        )
    }


def _masses(right_zero: torch.Tensor) -> torch.Tensor:
    # The first two alignments have a silent arc and write zero. The third
    # writes one directly. Constrain both factors to the same word.
    paths = torch.stack((right_zero - 1 / 8, right_zero - 1 / 4))
    return torch.stack((paths.logsumexp(0), right_zero.new_tensor(-5 / 8)))


def _tree_partition() -> None:
    compiler = _compile()
    module = loads(dumps(compiler.qiec_module))
    assert isinstance(module, QiecModule)
    weight = torch.nn.Parameter(torch.tensor(-0.75, dtype=torch.float64))
    request = TreeStringGraphRequest(
        graph=compiler.string_graph_specs["choice"],
        variable="x",
        max_states=80,
        max_work=100,
    )
    provider = TreeStringGraphRuntimeProvider.for_score(
        "partition", request, _weights(weight)
    )
    runtime = RuntimeConfiguration(providers=(provider,))
    for point in (-0.75, 0.125):
        with torch.no_grad():
            weight.fill_(point)
        masses = _masses(weight)
        actual = run_named(module, "partition", runtime=runtime).value
        assert isinstance(actual, torch.Tensor)
        torch.testing.assert_close(actual, masses.logsumexp(0))
        (gradient,) = torch.autograd.grad(actual, weight)
        torch.testing.assert_close(gradient, masses.softmax(0)[0])


def _tree_over_budget() -> object:
    compiler = _compile()
    assert compiler.qiec_module is not None
    request = TreeStringGraphRequest(
        graph=compiler.string_graph_specs["choice"],
        variable="x",
        max_states=80,
        max_work=1,
    )
    values = _weights(torch.tensor(-0.75, dtype=torch.float64))
    provider = TreeStringGraphRuntimeProvider.for_score("partition", request, values)
    return run_named(
        compiler.qiec_module,
        "partition",
        runtime=RuntimeConfiguration(providers=(provider,)),
    )


def _beam(*, width: int = 2) -> PrunedStringGraphRequest:
    return PrunedStringGraphRequest(
        graph=_compile().string_graph_specs["choice"],
        variable="x",
        config=PrunedStringBPConfig(
            supports=(("x", _WORDS),),
            beam=width,
            max_sweeps=8,
            max_entries=4,
            max_states=80,
            max_work=100,
        ),
    )


def _pruned_beliefs() -> None:
    request = _beam()
    module = _wrapped(
        request.handler_name,
        "(String * String * Int * Real * Bool * Tensor[LogWeight]([2]) * Bool * Tensor[LogWeight]([2, 3]))",
    )
    weight = torch.nn.Parameter(torch.tensor(-0.75, dtype=torch.float64))
    provider = PrunedStringGraphRuntimeProvider(request, _weights(weight))
    runtime = RuntimeConfiguration(providers=(provider,))
    flags = run_named(module, "beliefs", runtime=runtime).value
    status, reason, _, _, truncated, belief, present, _ = flags
    assert status == "converged" and not reason and present and not truncated
    masses = _masses(weight)
    assert masses.argmax() == 0
    torch.testing.assert_close(belief, masses.log_softmax(0))
    (gradient,) = torch.autograd.grad(belief[0], weight)
    torch.testing.assert_close(gradient, masses.softmax(0)[1])

    narrow = PrunedStringGraphRuntimeProvider(_beam(width=1), _weights(weight))
    status, _, _, _, truncated, *_ = run_named(
        module, "beliefs", runtime=RuntimeConfiguration(providers=(narrow,))
    ).value
    assert status == "empty_support" and truncated


def _beam_outside_alphabet() -> object:
    request = _beam()
    return request.with_(config=request.config.with_(supports=(("x", ((2,),)),)))


def _dual_config(**changes: int) -> JointAlignmentMapConfig:
    settings = dict(
        max_iterations=32,
        max_ngram_order=2,
        max_features=8,
        max_states=70,
        max_work=100,
    )
    return JointAlignmentMapConfig(**(settings | changes), step_ratio=(1, 4))


def _joint_map() -> None:
    graph = _compile().string_graph_specs["choice"]
    p = torch.nn.Parameter(torch.tensor(-0.75, dtype=torch.float64))
    owners = _weights(p)
    config = _dual_config()
    for score, word in ((Fraction(-3, 4), (1,)), (Fraction(1, 8), (0,))):
        with torch.no_grad():
            p.fill_(float(score))
        exact = max(score - Fraction(1, 8), score - Fraction(1, 4), Fraction(-5, 8))
        optimum = config.solve(graph, owners)
        assert optimum.status == "optimal" and optimum.certificate is not None
        assert optimum.assignment == (("x", word),)
        assert optimum.score == optimum.upper_bound == exact
        assert all(item.words == (word,) for item in optimum.certificate.alignments)
        if word == (1,):
            limited = _dual_config(max_iterations=1, max_features=0).solve(
                graph, owners
            )
            assert limited.status == "limit" and limited.certificate is None
            assert limited.score < exact < limited.upper_bound


def _dual_without_updates() -> object:
    return _dual_config(max_iterations=0)


def _ep() -> RegularStringEPRequest:
    compiler = _compile()
    config = RegularStringEPConfig(
        bases=(("x", compiler.relation_specs["reference"]),),
        features=(("x", _WORDS),),
        penalty=0.0,
        max_sweeps=8,
        max_states=160,
        max_work=400,
        projection_tolerance=1e-10,
    )
    return RegularStringEPRequest(
        graph=compiler.string_graph_specs["choice"],
        config=config,
        variable="x",
        words=_WORDS,
    )


def _regular_ep(*, frontier: bool = False) -> None:
    request = _ep()
    module = _wrapped(
        request.handler_name,
        "(String * String * Int * Bool * Real * Bool * Tensor[LogWeight]([2]) * Int)",
    )
    weight = torch.nn.Parameter(torch.tensor(-0.75, dtype=torch.float64))
    if frontier:
        policy = RegularStringEPPolicy(
            config=request.config, projection_optimizer="fixed_lipschitz"
        )
        provider = RegularStringEPRuntimeProvider(
            request,
            _weights(weight),
            policy=policy,
            projection_frontiers=(("x", ((0,),)),),
        )
    else:
        provider = RegularStringEPRuntimeProvider(request, _weights(weight))
    runtime = RuntimeConfiguration(providers=(provider,))
    for point in (-0.75, 0.125):
        with torch.no_grad():
            weight.fill_(point)
        status, _, _, _, _, present, belief, _ = run_named(
            module, "beliefs", runtime=runtime
        ).value
        assert status == "converged" and present and not belief.requires_grad
        torch.testing.assert_close(
            belief.exp(), _masses(weight).softmax(0), rtol=0, atol=5e-8
        )


def _frontier_with_wrong_optimizer() -> object:
    return RegularStringEPRuntimeProvider(
        _ep(),
        _weights(torch.tensor(-0.75, dtype=torch.float64)),
        projection_frontiers=(("x", ((0,),)),),
    )


def _budgeted_joint_map() -> None:
    plain, owners = map_fixture._feature_fixture()
    policy = JointAlignmentMapFeatureBudgetConfig(
        solver=plain.solver, max_feature_work=22, max_feature_cells=133
    )
    serialized = dumps(plain.with_(solver=policy))
    request = loads(serialized)
    assert isinstance(request, JointAlignmentMapRequest)
    assert dumps(request) == serialized and request.handler_name != plain.handler_name
    report = map_fixture._run(
        map_fixture._module(request), JointAlignmentMapRuntimeProvider(request, owners)
    )
    status, reason, present, words, lengths, ratios, certificate, gap, _ = report.value
    assert report.result_type == request.result_type
    scores, optimum, _ = map_fixture._oracle(owners)
    assert scores[0] == optimum and scores[1] < optimum
    assert status == "optimal" and not reason and present.item()
    assert words.tolist() == [[-1, -1], [0, -1]] and lengths.tolist() == [0, 1]
    assert map_fixture._read_ratios(ratios) == (optimum, optimum, 0, 0)
    assert certificate.item() and not gap.item()

    for field, cap in (("max_feature_work", 21), ("max_feature_cells", 132)):
        limited = request.with_(solver=policy.with_(**{field: cap}))
        limited_report = map_fixture._run(
            map_fixture._module(limited),
            JointAlignmentMapRuntimeProvider(limited, owners),
        ).value
        assert limited_report[0] == "resource_limit" and field in limited_report[1], (
            f"the checked feature budget did not enforce {field}"
        )
        assert not limited_report[2].item()
        assert map_fixture._read_ratios(limited_report[5]) == (None,) * 4
        assert not limited_report[6].item() and not limited_report[7].item()


def _map_without_feature_limits() -> object:
    return JointAlignmentMapFeatureBudgetConfig(solver=_dual_config())


def _finite_unrolled_ep() -> None:
    original, parameters, owner = ep_fixture._fixture()
    wire = dumps(original)
    request = loads(wire)
    assert isinstance(request, FiniteStringEPRequest)
    assert dumps(request) == wire and request.gradient_policy == "finite_unrolled"
    module = ep_fixture._module(request)
    provider = FiniteStringEPRuntimeProvider(request, parameters)
    # The oracle uses the exact two-arc tilt and an admitted one-Newton-step
    # branch. The same plan must differentiate the updated original owner.
    for mass in (0.75, 2 / 3):
        with torch.no_grad():
            owner.fill_(log(mass))
        ep_fixture._check_report(ep_fixture._run(module, provider), request, owner)

    for field, cap in (("max_site_fits", 2), ("max_feature_cells", 3)):
        limited = request.with_(**{field: cap})
        assert limited.handler_name == request.handler_name
        report = ep_fixture._run(
            module, FiniteStringEPRuntimeProvider(limited, parameters)
        )
        status, reason, sweeps, have_residual, _, available, scores, work = report.value
        assert status == "resource_limit" and field in reason
        assert sweeps.item() == 0 and work.tolist() == [0, 0, 0]
        assert not have_residual.item() and not available.item()
        assert scores.isneginf().all()


def _finite_ep_wrong_warm_basis() -> object:
    request, parameters, _ = ep_fixture._fixture()
    invalid = request.with_(initial_sites=((0, "word", ((1,),), (0.2,)),))
    return ep_fixture._run(
        ep_fixture._module(invalid), FiniteStringEPRuntimeProvider(invalid, parameters)
    )


CASES: dict[tuple[str, str], Run] = {
    ("checked-string-tree", "Q20"): _tree_partition,
    ("checked-string-pruned", "Q20"): _pruned_beliefs,
    ("checked-string-joint-map", "Q21"): _joint_map,
    ("checked-string-budgeted-map", "Q21"): _budgeted_joint_map,
    ("checked-string-regular-ep", "Q22"): _regular_ep,
    ("checked-string-finite-ep", "Q22"): _finite_unrolled_ep,
    ("checked-string-regular-ep", "Q22-active"): partial(_regular_ep, frontier=True),
}

REFUSALS: dict[tuple[str, str], Callable[[], object]] = {
    ("checked-string-tree", "Q20-work"): _tree_over_budget,
    ("checked-string-pruned", "Q20-word"): _beam_outside_alphabet,
    ("checked-string-joint-map", "Q21-iterations"): _dual_without_updates,
    ("checked-string-budgeted-map", "Q21-settings"): _map_without_feature_limits,
    ("checked-string-finite-ep", "Q22-basis"): _finite_ep_wrong_warm_basis,
    ("checked-string-regular-ep", "Q22-frontier"): _frontier_with_wrong_optimizer,
}

QUESTIONS = {
    "Q20-work": "a string tree factor query exceeding its work budget",
    "Q20-word": "finite message support outside the nominal alphabet",
    "Q21-iterations": "a joint MAP request with no allowed iterations",
    "Q21-settings": "a feature-budget MAP policy with neither limit declared",
    "Q22-basis": "finite EP initialized with the wrong nominal affine basis",
    "Q22-active": "regular EP with a fixed-step optimizer and a declared frontier",
    "Q22-frontier": "a feature frontier with an incompatible projection optimizer",
}
