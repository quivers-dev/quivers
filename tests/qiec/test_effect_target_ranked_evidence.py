"""Bind a selected finite observation to its actual emitted ranked artifact."""

from dataclasses import replace
from hashlib import sha256
from itertools import product
import json

import pytest

from tests.qiec._encoding_digest import encoding_digest
from quivers.qiec import (
    EffectRankedObservationRequest,
    EffectTargetRankedEvidence,
    FiniteAlgebra,
    FiniteLawLimit,
    SerializationError,
    dumps,
    loads,
    run_named,
)
from quivers.transpile import _entry
from tests.qiec.test_effect_ranked_elimination import _dual_source, _plan
from tests.qiec.test_ranked_weighted_addresses import _SOURCE, _fixture


def _roundtrip(receipt):
    wire = dumps(receipt)
    restored = loads(wire)
    assert isinstance(restored, EffectTargetRankedEvidence)
    assert dumps(restored) == wire
    return restored


def _call(artifact, name):
    namespace = {}
    exec(artifact, namespace)
    return namespace[f"qiec_{name}"]()


def test_same_value_distinguishes_actual_ranked_and_ordinary_artifacts(monkeypatch):
    plan, algebra = _fixture()
    independent, expected_algebra = _fixture()
    request = EffectRankedObservationRequest(target="pyro", observation="finite-answer")
    _, ranked = plan.emit_ranked_weighted_observation(
        request.target, algebra, observation=request.observation
    )
    ordinary_artifacts = []
    emit = _entry._emit_target

    def collect(*args, **kwargs):
        artifact = emit(*args, **kwargs)
        ordinary_artifacts.append(artifact)
        return artifact

    with monkeypatch.context() as intercepted:
        intercepted.setattr(_entry, "_emit_target", collect)
        report = plan.check_target("pyro")
    (ordinary,) = ordinary_artifacts
    assert report.projection == "source"
    assert ordinary != ranked
    # Enumerate the written three ordered shots, including the duplicate true.
    expected = bool(
        sum(any(word) for word in product((False, True, True), repeat=2)) % 2
    )
    assert bool(run_named(plan.bundle.module, "ranked").value) is expected
    assert _call(ranked, "ranked") is expected
    assert bool(_call(ordinary, "ranked")) is expected

    evidence = _roundtrip(plan.target_ranked_weighted_evidence(request, algebra))
    assert evidence.stage == "ranked-weighted-state-tabulation"
    assert evidence.artifact_digest == sha256(ranked).hexdigest()
    assert evidence.external_derivative.missing == ("external derivative unverified",)
    assert (
        independent.verify_target_ranked_weighted_evidence(
            evidence, request=request, algebra=expected_algebra, artifact=ranked
        )
        == evidence
    )
    with pytest.raises(ValueError, match="artifact bytes differ"):
        independent.verify_target_ranked_weighted_evidence(
            evidence, request=request, algebra=expected_algebra, artifact=ordinary
        )
    with pytest.raises(TypeError, match="immutable bytes"):
        independent.verify_target_ranked_weighted_evidence(
            evidence,
            request=request,
            algebra=expected_algebra,
            artifact=bytearray(ranked),
        )

    # Pin the checked source from before ranked emission.
    assert encoding_digest(plan.bundle.module) == (
        "5bca2d56f93606b5ab56e5bf68b178b2ddb876c8f90ef655c2e7cebd09960510"
    )
    receipt = plan.target_evidence("pyro")
    assert receipt.artifact_digest == sha256(ordinary).hexdigest()
    # The receipt covers the whole Pyro artifact, including mask routing
    # and the Python bridge's finite-position and complex primitive helpers.
    assert encoding_digest(receipt) == (
        "adf8b33e537b45129db8f3fc9ad8041cb7c3ed9d7033e0957d60759bb6606044"
    )


def test_identical_emission_does_not_erase_rank_owner_limits_or_tabulation():
    plan, algebra = _fixture()
    shorter, shorter_algebra = _fixture(
        _SOURCE.replace("loop(2, seen)", "loop(1, seen)")
    )
    assert plan.computation == shorter.computation
    assert algebra == shorter_algebra
    request = EffectRankedObservationRequest(
        target="pyro", observation="finite-answer", max_weighted_state_cells=5
    )
    full = plan.target_ranked_weighted_evidence(request, algebra)
    short = shorter.target_ranked_weighted_evidence(request, shorter_algebra)
    loose = plan.target_ranked_weighted_evidence(
        request.with_(max_weighted_state_cells=6), algebra
    )
    assert full.artifact_digest == short.artifact_digest == loose.artifact_digest
    assert full.tabulation_digest != short.tabulation_digest
    assert full.tabulation_digest == loose.tabulation_digest
    with pytest.raises(ValueError, match="different checked source"):
        shorter.verify_target_ranked_weighted_evidence(
            full, request=request, algebra=shorter_algebra
        )
    for changed, expected_algebra in (
        (loose.request, algebra),
        (request.with_(fuel=request.fuel + 1), algebra),
        (request.with_(max_checks=request.max_checks + 1), algebra),
        (request.with_(max_formal_checks=request.max_formal_checks + 1), algebra),
        (request.with_(target="stan"), algebra),
        (request.with_(observation="addressed-trace"), algebra),
        (request, replace(algebra, one=algebra.zero)),
        (request, replace(algebra, addition=algebra.multiplication)),
    ):
        with pytest.raises(ValueError, match="different request"):
            plan.verify_target_ranked_weighted_evidence(
                full, request=changed, algebra=expected_algebra
            )
    with pytest.raises(FiniteLawLimit, match="state cells"):
        plan.target_ranked_weighted_evidence(
            request.with_(max_weighted_state_cells=4), algebra
        )
    for changed in (
        full.with_(tabulation_digest=short.tabulation_digest),
        full.with_(artifact_digest="0" * 64),
    ):
        with pytest.raises(ValueError, match="disagrees with checked emission"):
            plan.verify_target_ranked_weighted_evidence(
                _roundtrip(changed), request=request, algebra=algebra
            )


def test_addressed_target_refusal_is_repeated_without_artifact(monkeypatch):
    plan, algebra = _fixture()
    request = EffectRankedObservationRequest(
        target="pyro", observation="addressed-trace"
    )
    _, native = plan.check_ranked_weighted_observation(
        algebra, observation=request.observation
    )
    requests = [
        event.detail["address"][2]
        for event in native.trace
        if event.event == "operation.requested"
    ]
    assert requests == [(), (0,), (1,), (2,)]

    def unexpected(*_args, **_kwargs):
        pytest.fail("an addressed observation reached the target emitter")

    monkeypatch.setattr(_entry, "_emit_target", unexpected)
    refused = _roundtrip(plan.target_ranked_weighted_evidence(request, algebra))
    assert refused.stage is refused.tabulation_digest is refused.artifact_digest is None
    assert refused.refusals == ("qiec:target-stage:ranked-addressed-trace:ranked",)
    assert refused.external_derivative.missing == ("target export refused",)
    assert (
        plan.verify_target_ranked_weighted_evidence(
            refused, request=request, algebra=algebra
        )
        == refused
    )
    with pytest.raises(ValueError, match="refused target has no emitted artifact"):
        plan.verify_target_ranked_weighted_evidence(
            refused, request=request, algebra=algebra, artifact=b""
        )
    with pytest.raises(ValueError, match="disagrees with checked emission"):
        plan.verify_target_ranked_weighted_evidence(
            refused.with_(refusals=("forged-refusal",)),
            request=request,
            algebra=algebra,
        )


def test_same_emission_binds_optional_formal_coefficient_check_and_closed_wire():
    plan, algebra, names = _plan(_dual_source(), (False, False), (True, False))
    base = FiniteAlgebra(names["xor_bit"], names["both"], False, True)
    request = EffectRankedObservationRequest(target="pyro", observation="finite-answer")
    proof, artifact = plan.emit_ranked_weighted_observation(
        request.target, algebra, observation=request.observation, formal_base=base
    )
    assert _call(artifact, "chain") == (False, True)
    assert proof.formal_dual is not None
    assert (proof.formal_dual.primal, proof.formal_dual.tangent) == (False, True)
    checked = _roundtrip(
        plan.target_ranked_weighted_evidence(request, algebra, formal_base=base)
    )
    plain = plan.target_ranked_weighted_evidence(request, algebra)
    assert checked.artifact_digest == plain.artifact_digest
    assert checked.tabulation_digest != plain.tabulation_digest
    assert (
        plan.verify_target_ranked_weighted_evidence(
            checked,
            request=request,
            algebra=algebra,
            formal_base=base,
            artifact=artifact,
        )
        == checked
    )
    with pytest.raises(ValueError, match="different request"):
        plan.verify_target_ranked_weighted_evidence(
            checked, request=request, algebra=algebra
        )
    with pytest.raises(ValueError, match="disagrees with checked emission"):
        plan.verify_target_ranked_weighted_evidence(
            checked.with_(tabulation_digest=plain.tabulation_digest),
            request=request,
            algebra=algebra,
            formal_base=base,
        )
    for name, mutation in (
        ("stage", "unknown-stage"),
        ("tabulation_digest", None),
        ("source_digest", "not-a-digest"),
    ):
        wire = json.loads(dumps(checked))
        field = next(field for field in wire["root"]["fields"] if field["name"] == name)
        field["value"] = mutation
        with pytest.raises(SerializationError):
            loads(json.dumps(wire))
