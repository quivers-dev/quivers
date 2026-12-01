"""Independent exact and limited posterior checks through authored native QVR."""

from fractions import Fraction
from hashlib import sha256

import didactic.api as dx
import pytest
import torch

from quivers.dsl import Compiler, module_to_source, parse
from quivers.qiec import (
    CertifiedPrunedStringGraphRequest,
    CertifiedPrunedStringGraphRuntimeProvider,
    ExecutionFailure,
    ParameterId,
    PrunedStringBPConfig,
    PrunedStringGraphRequest,
    PrunedStringGraphRuntimeProvider,
    QiecModule,
    RuntimeConfiguration,
    discharge_module,
    dumps,
    loads,
    run_named,
)
from quivers.transpile import project_for_target
from tests.test_string_belief_accuracy import (
    _MODULE,
    _SETTINGS,
    _SOURCE,
    _WORDS,
    _enumerate,
    _first_probability,
)

_LEGACY_RESULT = (
    "(String * String * Int * Real * Bool * Tensor[LogWeight]([2]) * "
    "Bool * Tensor[LogWeight]([7, 3]))"
)
_CERTIFICATE_RESULT = (
    f"(String * String * Bool * {_LEGACY_RESULT[1:-1]} * "
    "Tensor[String]([2, 2]) * Tensor[Int]([5]))"
)


def _fixture(*, source=_SOURCE, cross=15 / 16, variable="x", **schedule):
    compiler = Compiler(parse(source), module_name=_MODULE)
    config = PrunedStringBPConfig(
        supports=tuple((name, _WORDS) for name in ("x", "y", "z")),
        max_entries=20,
        max_states=100,
        max_work=300,
        max_closure_size=2,
        **(
            {"beam": 2, "max_sweeps": 64, "tolerance": 1e-14, "damping": 0.25}
            | schedule
        ),
    )
    query = PrunedStringGraphRequest(
        graph=compiler.string_graph_specs["triangle"], config=config, variable=variable
    )
    request = CertifiedPrunedStringGraphRequest(
        query=query,
        total_variation_tolerance=(1, 10),
        **{
            key: value
            for key, value in _SETTINGS.items()
            if key not in ("beam", "max_sweeps", "tolerance", "damping")
        },
    )
    owner = torch.nn.Parameter(torch.tensor(0.5, dtype=torch.float64))
    parameters = {
        ParameterId.derive(_MODULE, "relation_weights", name): value
        for name, value in (
            ("half", owner),
            ("cross", owner.new_tensor(cross)),
            ("one", owner.new_ones(())),
            ("quarter", owner.new_tensor(0.25)),
        )
    }
    return request, parameters, owner


def _module(request, source=_SOURCE):
    report = (
        _CERTIFICATE_RESULT
        if isinstance(request, CertifiedPrunedStringGraphRequest)
        else _LEGACY_RESULT
    )
    name = request.handler_name
    authored = (
        source
        + f"""
instance posterior : Compute[Unit, {report}]
handler {name} for Compute[Unit, {report}] : {report} -> {report} [coverage=total, forwards=none, implementation=foreign]
    apply resumes 1

define estimate : {report} !{{}} =
    handle posterior with {name} in
        let report <- perform posterior.apply(unit)
        return report
"""
    )
    compiler = Compiler(parse(module_to_source(parse(authored))), module_name=_MODULE)
    query = (
        request.query
        if isinstance(request, CertifiedPrunedStringGraphRequest)
        else request
    )
    assert compiler.string_graph_specs["triangle"] == query.graph
    module = loads(dumps(compiler.qiec_module))
    assert isinstance(module, QiecModule)
    return module


def _run(module, provider, request):
    checked = run_named(
        module, "estimate", runtime=RuntimeConfiguration(providers=(provider,))
    )
    assert checked.result_type == request.result_type
    return checked.value


def _bound(row):
    return Fraction(*(int(coordinate, 16) for coordinate in row))


def _report(raw):
    status, reason, available, *lanes = raw
    return status, reason, available, tuple(lanes[:-2]), lanes[-2], lanes[-1]


def test_actual_checked_pruned_rows_are_certified_and_refit_with_live_owners():
    request, parameters, owner = _fixture()
    legacy = request.query
    assert sha256(dumps(legacy).encode()).hexdigest() == (
        "5492edf84219e651cf476cbcbe7ddb6c69d95b722507c9b64cda53213cd08564"
    )
    assert legacy.handler_name == (
        "__string_graph_pruned_"
        "f0b9a9aa0a13ef2e2efb2c9fde46041b79e5c09da90073ee5305b25793dbfc2a"
    )
    wire = dumps(request)
    decoded = loads(wire)
    assert isinstance(decoded, CertifiedPrunedStringGraphRequest)
    assert dumps(decoded) == wire
    module = _module(decoded)
    original = _module(legacy)
    provider = CertifiedPrunedStringGraphRuntimeProvider(decoded, parameters)
    usual = PrunedStringGraphRuntimeProvider(legacy, parameters)
    for half in (Fraction(1, 2), Fraction(7, 16)):
        with torch.no_grad():
            owner.fill_(float(half))
        status, reason, present, schedule, evidence, work = _report(
            _run(module, provider, decoded)
        )
        assert status == "certified" and not reason and present.item()
        assert schedule[0] == "converged" and schedule[3].item() < 1e-13
        assert not schedule[4].item() and schedule[6].item()
        reference = _run(original, usual, legacy)
        for actual, previous in zip(schedule, reference, strict=True):
            if isinstance(actual, torch.Tensor):
                assert torch.equal(actual, previous)
            else:
                assert actual == previous
        nominal, alpha = _enumerate(half, Fraction(15, 16))
        low, high = _first_probability(schedule[5])
        assert max(low - nominal[0], nominal[0] - high) > Fraction(1, 1_000_000)
        assert max(abs(low - nominal[0]), abs(high - nominal[0])) <= _bound(evidence[0])
        assert _bound(evidence[0]) < Fraction(1, 10) and _bound(evidence[1]) == alpha
        assert work.tolist()[:2] == [24, 12]
        assert 0 < work[2].item() <= decoded.max_exact_work
        assert 0 < work[3].item() <= decoded.max_exact_bits
        assert 0 < work[4].item() <= decoded.max_decimal_work
        actual_grad = torch.autograd.grad(schedule[5][0], owner)[0]
        baseline_grad = torch.autograd.grad(reference[5][0], owner)[0]
        torch.testing.assert_close(actual_grad, baseline_grad, rtol=2e-14, atol=2e-15)
        assert actual_grad != 0


def test_checked_limited_schedule_has_a_distinct_accuracy_goal():
    request, parameters, _ = _fixture(
        variable="y", max_sweeps=1, tolerance=None, damping=0.0
    )
    weaker = request
    stronger = request.with_(total_variation_tolerance=(1, 1_000_000))
    outputs = []
    for query, expected in ((weaker, "certified"), (stronger, "tolerance_unmet")):
        status, reason, have, schedule, evidence, _ = _report(
            _run(
                _module(query),
                CertifiedPrunedStringGraphRuntimeProvider(query, parameters),
                query,
            )
        )
        assert status == expected and have.item()
        assert bool(reason) == (expected == "tolerance_unmet")
        assert schedule[0] == "limit" and schedule[2].item() == 1
        actual = _first_probability(schedule[5])
        exact = _enumerate(Fraction(1, 2), Fraction(15, 16))[0][1]
        assert max(abs(actual[0] - exact), abs(actual[1] - exact)) <= _bound(
            evidence[0]
        )
        outputs.append((schedule[5], evidence))
    assert torch.equal(outputs[0][0], outputs[1][0]) and outputs[0][1] == outputs[1][1]
    assert _bound(outputs[0][1][0]) > Fraction(*stronger.total_variation_tolerance)


def test_native_certificate_distinguishes_resource_model_schedule_and_target_refusals():
    request, parameters, _ = _fixture()
    module = _module(request)
    limited = request.with_(max_conditional_cells=23)
    assert limited.handler_name == request.handler_name
    refused = _report(
        _run(
            module,
            CertifiedPrunedStringGraphRuntimeProvider(limited, parameters),
            limited,
        )
    )
    assert refused[0] == "resource_limit" and "max_conditional_cells" in refused[1]
    assert not refused[2].item() and refused[3][0] == ""
    assert refused[4] == (("", ""), ("", "")) and refused[5].tolist() == [0] * 5

    for cross, reason in (
        (0, "full positive factor support"),
        (1 / 16, "Dobrushin contraction"),
    ):
        bad, owners, _ = _fixture(cross=cross)
        assert bad.handler_name == request.handler_name
        refused = _report(
            _run(module, CertifiedPrunedStringGraphRuntimeProvider(bad, owners), bad)
        )
        assert refused[0] == "accuracy_refused" and reason in refused[1]
        assert not refused[2].item() and refused[4] == (("", ""), ("", ""))

    substituted, _, _ = _fixture(
        source=_SOURCE.replace("factor edge(z, x)", "factor edge(x, z)")
    )
    revised_schedule = request.with_(
        query=request.query.with_(config=request.query.config.with_(max_sweeps=1))
    )
    for changed in (
        substituted,
        revised_schedule,
        request.with_(total_variation_tolerance=(1, 5)),
    ):
        assert changed.result_type == request.result_type
        assert changed.handler_name != request.handler_name
        with pytest.raises(ExecutionFailure, match="unknown fixed relation handler"):
            _run(
                module,
                CertifiedPrunedStringGraphRuntimeProvider(changed, parameters),
                changed,
            )
    with pytest.raises(dx.ValidationError, match="total variation tolerance"):
        request.with_(total_variation_tolerance=(2, 1))
    target = project_for_target(module, discharge_module(module), "stan")
    assert any(
        item.computation == "estimate" and request.handler_name in item.reason
        for item in target.obstacles
    )


@pytest.mark.parametrize(
    ("source", "status"),
    (
        (_SOURCE.replace("algebra=markov", "algebra=logprob"), "unsupported_algebra"),
        (
            _SOURCE.replace(
                "    arc 0 -> 1 [labels=(0, 0), weight=half]",
                "    arc 0 -> 0 [labels=(eps, eps), weight=half]\n"
                "    arc 0 -> 1 [labels=(0, 0), weight=half]",
                1,
            ),
            "unsupported_closure",
        ),
    ),
)
def test_native_certificate_refuses_outside_its_exact_factor_domain(source, status):
    request, parameters, _ = _fixture(source=source)
    result = _report(
        _run(
            _module(request, source),
            CertifiedPrunedStringGraphRuntimeProvider(request, parameters),
            request,
        )
    )
    assert result[0] == status and result[1]
    assert not result[2].item() and result[4] == (("", ""), ("", ""))
