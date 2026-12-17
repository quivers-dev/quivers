"""Bind the actual executed bytes to ordinary EffectPlan target evidence."""

from hashlib import sha256

import pytest
import torch

from quivers.dsl import Compiler, parse
from quivers.qiec import EffectDerivativeRequest, Rational, dumps, loads
from quivers.transpile import transpile
from quivers.transpile._entry import _emit_target, _prepare_target
from quivers.transpile.qiec_ir import _lower_target_ir
from tests.qiec.test_effect_plan import _TARGET_SOURCE
from tests.qiec.test_recursive_state_abort import (
    _POINTS,
    _SOURCE,
    _adjoint,
    _entry,
    _inputs,
    _run,
    _score_addresses,
)


def _executed_factor(artifact, pyro):
    namespace = {}
    exec(artifact, namespace)
    coordinates = _inputs(_POINTS[0])
    trace = pyro.poutine.trace(namespace["model"]).get_trace(*coordinates)
    trace.compute_log_prob()
    sites = [
        (name, node) for name, node in trace.nodes.items() if node["type"] == "sample"
    ]
    ((name, node),) = sites
    assert name == "score"
    value = trace.nodes["_RETURN"]["value"]
    score = trace.log_prob_sum()
    return (
        value.item(),
        score.item(),
        _adjoint(value, coordinates),
        _adjoint(score, coordinates),
        node["infer"]["qiec_address"],
    )


def test_recursive_state_receipt_checks_the_bytes_that_are_executed():
    pyro = pytest.importorskip("pyro")
    parsed = parse(_SOURCE)
    canonical = Compiler(parsed).qiec_module
    assert canonical is not None
    module_name = "executed-recursive-state"
    original = Compiler(parsed, module_name=module_name).effect_plan("measured")
    verifier = Compiler(parse(_SOURCE), module_name=module_name).effect_plan("measured")
    code = transpile(parsed, target="pyro")
    receipt = loads(dumps(original.target_evidence("pyro")))
    assert (receipt.projection, receipt.helper_projection) == (
        "program-plan",
        "discharged",
    )
    assert receipt.artifact_digest == sha256(code).hexdigest()
    assert verifier.verify_target_evidence(receipt, artifact=code) == receipt
    assert receipt.external_derivative.missing == ("external derivative unverified",)

    # Three advances add 2 * sum(p + n - i) to the state, then halt returns
    # 3 * state + 5 * p. The score uses twice that answer. The abort skips
    # both the return map and division by the zero scale.
    value = 45
    gradient = (18, 0, 23, 0, 3)
    score_gradient = tuple(2 * item for item in gradient)
    site = str(_entry(canonical, "suffix").body.first.request.origin.static_site)
    address = (site, (), ())
    expected = (value, 2 * value, gradient, score_gradient, address)
    assert _executed_factor(code, pyro) == expected

    native_site = str(
        _entry(original.bundle.module, "suffix").body.first.request.origin.static_site
    )
    assert native_site != site
    for graph in (original.bundle.module, original.discharge.module):
        coordinates = _inputs(_POINTS[0])
        native = _run(graph, coordinates)
        assert (native.value.item(), native.log_joint.item()) == (value, 2 * value)
        assert _adjoint(native.value, coordinates) == gradient
        assert _adjoint(native.log_joint, coordinates) == score_gradient
        assert _score_addresses(native) == [
            (native_site, (("call", "measured#1"), ("call", "suffix#11")), ())
        ]

    ir = _prepare_target(parsed, "pyro")
    raw = _emit_target(ir.with_(module=_lower_target_ir(canonical)), "pyro")
    assert raw != code
    assert _executed_factor(raw, pyro) == expected
    with pytest.raises(ValueError, match="artifact bytes differ from checked emission"):
        verifier.verify_target_evidence(receipt, artifact=raw)

    old = b'pyro.factor(name("score"), _qvr_qiec_array(weight))'
    new = b'pyro.factor(name("score"), 2 * _qvr_qiec_array(weight))'
    assert code.count(old) == 1
    same_value_wrong_score = code.replace(old, new)
    assert _executed_factor(same_value_wrong_score, pyro) == (
        value,
        4 * value,
        gradient,
        tuple(4 * item for item in gradient),
        address,
    )
    with pytest.raises(ValueError, match="artifact bytes differ from checked emission"):
        verifier.verify_target_evidence(receipt, artifact=same_value_wrong_score)

    forged = loads(
        dumps(receipt.with_(artifact_digest=sha256(same_value_wrong_score).hexdigest()))
    )
    with pytest.raises(
        ValueError, match="target evidence disagrees with checked emission"
    ):
        verifier.verify_target_evidence(forged, artifact=same_value_wrong_score)
    assert verifier.verify_target_evidence(receipt) == receipt
    with pytest.raises(TypeError, match="immutable bytes"):
        verifier.verify_target_evidence(receipt, artifact=bytearray(code))


def _executed_scalar(artifact):
    namespace = {}
    exec(artifact, namespace)
    point = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    value = namespace["qiec_entry"](point)
    (slope,) = torch.autograd.grad(value, point)
    return value.item(), 3 * slope.item()


def test_derivative_receipt_binds_compile_time_request_and_executed_bytes():
    parsed = parse(_TARGET_SOURCE)
    owner = Compiler(parsed).effect_plan("entry")
    request = EffectDerivativeRequest(
        target="pyro", arguments=(Rational.of(2),), direction=(Rational.of(3),)
    )
    detached = loads(dumps(owner.target_derivative_evidence(request)))
    assert detached.native_status == "checked"
    expected = (Rational.of(4), Rational.of(12))
    assert detached.native_source == detached.native_staged == expected

    code = transpile(parsed, target="pyro")
    verifier = Compiler(parse(_TARGET_SOURCE)).effect_plan("entry")
    assert (
        verifier.verify_target_derivative_evidence(
            detached, request=request, artifact=code
        )
        == detached
    )
    assert detached.external_derivative.missing == ("external derivative unverified",)
    assert _executed_scalar(code) == (4, 12)
    changed = (
        code
        + b"""
original_entry = qiec_entry
def qiec_entry(x):
    return original_entry(x) + (x - 2.0)
"""
    )
    assert _executed_scalar(changed) == (4, 15)
    with pytest.raises(ValueError, match="artifact bytes differ from checked emission"):
        verifier.verify_target_derivative_evidence(
            detached, request=request, artifact=changed
        )
    forged = detached.with_(
        emission=detached.emission.with_(artifact_digest=sha256(changed).hexdigest())
    )
    with pytest.raises(ValueError, match="checked emission or derivatives"):
        verifier.verify_target_derivative_evidence(
            loads(dumps(forged)), request=request, artifact=changed
        )


def test_refused_stages_cannot_attest_to_provided_bytes():
    owner = Compiler(parse(_TARGET_SOURCE)).effect_plan("entry")
    refused = owner.target_evidence("unavailable")
    assert refused.refusals and refused.artifact_digest is None
    assert owner.verify_target_evidence(refused) == refused
    with pytest.raises(ValueError, match="no emitted artifact"):
        owner.verify_target_evidence(refused, artifact=b"")

    request = EffectDerivativeRequest(
        target="unavailable", arguments=(Rational.of(2),), direction=(Rational.of(3),)
    )
    refused_derivative = owner.target_derivative_evidence(request)
    assert refused_derivative.native_obstacle == "qiec:target-stage:export-refused"
    assert (
        owner.verify_target_derivative_evidence(refused_derivative, request=request)
        == refused_derivative
    )
    with pytest.raises(ValueError, match="no emitted artifact"):
        owner.verify_target_derivative_evidence(
            refused_derivative, request=request, artifact=b""
        )
