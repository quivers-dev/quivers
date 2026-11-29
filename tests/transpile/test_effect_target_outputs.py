"""Check actual positions and named derivative limits on program outputs."""

import json
from dataclasses import replace
from hashlib import sha256

import didactic.api as dx
import pytest
import torch

from quivers.dsl import Compiler, loads as load_qvr, parse
from quivers.qiec import (
    EffectDerivativeRequest,
    EffectTargetOutputEvidence,
    JvpBoundaryError,
    Rational,
    dumps,
    exact_jvp,
    loads,
)
from quivers.transpile import _entry, available_targets, transpile


_SOURCE = """\
object Single : FinSet 1
object Scalar : Real 1

effect EchoOutput
    echo : Real -> Real

instance echo_output : EchoOutput

handler echoed for EchoOutput : Real -> Real [coverage=total, forwards=none, implementation=authored]
    echo(v : Real) resumes 1 =>
        resume(v)

define smooth(p : Real) : Real !{} =
    handle echo_output with echoed in
        let v <- perform echo_output.echo(p)
        return v * v

define kink(p : Real) : Real !{} =
    if p > 0.0 then
        return p
    else
        return -p

define unused(p : Real) : Real !{} =
    return 7.0 + p

program predictions(p : Real) : Single -> Scalar * Scalar
    let a <- smooth(p)
    let b <- kink(p)
    return (curve: a, threshold: b)
export predictions
"""


def _owner(source):
    return Compiler(parse(source), module_name="target-output-receipt").effect_plan(
        "predictions"
    )


def _point(target, point=0):
    return EffectDerivativeRequest(
        target=target, arguments=(Rational.of(point),), direction=(Rational.of(1),)
    )


def _outputs(evidence):
    return tuple(
        (row.ordinal, row.local, row.label, row.coordinate) for row in evidence.outputs
    )


def _roundtrip(record):
    wire = dumps(record)
    decoded = loads(wire)
    assert isinstance(decoded, EffectTargetOutputEvidence)
    assert dumps(decoded) == wire
    return decoded


def test_classifier_uses_actual_layout_and_preserves_detached_output_receipts(
    monkeypatch,
):
    plan = _owner(_SOURCE)
    requests = (_point("pyro"), _point("stan", 2))
    emissions = []
    original = _entry._render_target

    def render(ir, target):
        artifact, layout = original(ir, target)
        emissions.append((target, sha256(artifact).hexdigest()))
        return artifact, layout

    with monkeypatch.context() as scoped:
        scoped.setattr(_entry, "_render_target", render)
        rows = {
            row.emission.target: row
            for row in plan.classify_targets(derivatives=requests)
        }

    assert list(rows) == available_targets()
    assert emissions == [
        (target, row.emission.artifact_digest)
        for target, row in rows.items()
        if row.emission.artifact_digest is not None
    ]
    for target, layout, request in (
        ("pyro", "tuple", requests[0]),
        ("webppl", "array", None),
        ("stan", None, requests[1]),
    ):
        row = rows[target]
        assert row.helpers is not None and row.helpers.helpers
        assert row.outputs is not None
        assert row.outputs.layout == layout
        assert row.outputs.emission == row.emission
        assert row.outputs.derivative == row.derivative
        assert row.outputs.coordinate_obstacle == (
            "qiec:target-output:coordinates-unavailable:stan"
            if layout is None
            else None
        )
        coordinates = (None, None) if layout is None else ((0,), (1,))
        assert _outputs(row.outputs) == (
            (0, "a", "curve", coordinates[0]),
            (1, "b", "threshold", coordinates[1]),
        )
        native_obstacle = (
            "qiec:target-stage:program-jvp-unverified" if request else None
        )
        assert tuple(item.native_obstacle for item in row.outputs.outputs) == (
            native_obstacle,
            native_obstacle,
        )
        assert {item.external_obstacle for item in row.outputs.outputs} == {
            "external derivative unverified",
        }
        assert dumps(row.outputs) == dumps(
            plan.target_output_evidence(target, request=request)
        )
        assert (
            plan.verify_target_output_evidence(
                _roundtrip(row.outputs),
                target=target,
                request=request,
                artifact=transpile(parse(_SOURCE), target=target),
            )
            == row.outputs
        )
    with pytest.raises(ValueError, match="disagree on emission"):
        replace(rows["pyro"], outputs=rows["webppl"].outputs)
    with pytest.raises(ValueError, match="disagree on emission"):
        replace(rows["pyro"], outputs=plan.target_output_evidence("pyro"))


def test_checked_labels_bind_actual_pyro_positions_and_limit_derivative_scope():
    plan = _owner(_SOURCE)
    request = _point("pyro")
    proof = _roundtrip(plan.target_output_evidence(request.target, request=request))
    code = transpile(parse(_SOURCE), target="pyro")
    assert proof.layout == "tuple" and proof.coordinate_obstacle is None
    assert _outputs(proof) == (
        (0, "a", "curve", (0,)),
        (1, "b", "threshold", (1,)),
    )
    assert proof.derivative == plan.target_derivative_evidence(request)
    assert proof.derivative.emission.artifact_digest == sha256(code).hexdigest()
    assert (
        _owner(_SOURCE).verify_target_output_evidence(
            proof, target=request.target, request=request, artifact=code
        )
        == proof
    )
    for row in proof.outputs:
        assert row.native_obstacle == "qiec:target-stage:program-jvp-unverified"
        assert row.external_obstacle == "external derivative unverified"

    model = load_qvr(_SOURCE).morphism
    native = model.rsample(
        torch.zeros(1, 1, dtype=torch.float64),
        observations={"p": torch.tensor([2.0], dtype=torch.float64)},
    )
    namespace = {}
    exec(code, namespace)
    for point in (2.0, 0.0, -2.0):
        x = torch.tensor(point, dtype=torch.float64, requires_grad=True)
        result = namespace["model"](x)
        assert tuple(result[row.coordinate[0]].item() for row in proof.outputs) == (
            point**2,
            abs(point),
        )
        if point == 2.0:
            assert {
                row.label: result[row.coordinate[0]].item() for row in proof.outputs
            } == {key: value.item() for key, value in native.items()}
        tangents = tuple(torch.autograd.grad(value, x)[0].item() for value in result)
        assert tangents == (2 * point, 1 if point > 0.0 else -1)
    assert exact_jvp(plan.bundle.module, "smooth", (0,), (1,)).tangent == 0
    with pytest.raises(JvpBoundaryError, match="equality"):
        exact_jvp(plan.bundle.module, "kink", (0,), (1,))


def test_output_receipt_rejects_same_emission_label_changes_and_reordered_slots():
    target = "pyro"
    original = _owner(_SOURCE)
    evidence = original.target_output_evidence(target)
    assert evidence.derivative is None
    assert all(row.native_obstacle is None for row in evidence.outputs)
    relabelled = _SOURCE.replace("curve: a, threshold: b", "threshold: a, curve: b")
    reordered = _SOURCE.replace("curve: a, threshold: b", "threshold: b, curve: a")
    code = transpile(parse(_SOURCE), target=target)
    label_code = transpile(parse(relabelled), target=target)
    order_code = transpile(parse(reordered), target=target)
    assert code == label_code and code != order_code

    label_owner = _owner(relabelled)
    label_proof = label_owner.target_output_evidence(target)
    assert label_proof.emission.source_digest != evidence.emission.source_digest
    assert _outputs(label_proof) == (
        (0, "a", "threshold", (0,)),
        (1, "b", "curve", (1,)),
    )
    order_owner = _owner(reordered)
    assert _outputs(order_owner.target_output_evidence(target)) == (
        (0, "b", "threshold", (0,)),
        (1, "a", "curve", (1,)),
    )
    for owner, artifact in ((label_owner, label_code), (order_owner, order_code)):
        with pytest.raises(ValueError, match="disagrees with checked emission"):
            owner.verify_target_output_evidence(
                evidence, target=target, artifact=artifact
            )
    with pytest.raises(ValueError, match="different request"):
        original.verify_target_output_evidence(
            evidence, target=target, request=_point("pyro")
        )

    a, b = evidence.outputs
    changed = _roundtrip(
        evidence.with_(outputs=(a.with_(label=b.label), b.with_(label=a.label)))
    )
    with pytest.raises(ValueError, match="disagrees with checked emission"):
        original.verify_target_output_evidence(changed, target=target, artifact=code)
    with pytest.raises(dx.ValidationError, match="source ordinal"):
        a.with_(coordinate=(1,))
    with pytest.raises(dx.ValidationError, match="consecutive source ordinals"):
        evidence.with_(outputs=(b, a))
    with pytest.raises(dx.ValidationError, match="derivative scope"):
        evidence.with_(outputs=(a.with_(native_obstacle="fictitious"), b))


def test_repeated_values_scalar_outputs_and_named_coordinate_refusals():
    target = "pyro"
    repeated = _SOURCE.replace("threshold: b", "threshold: a")
    proof = _owner(repeated).target_output_evidence(target)
    assert _outputs(proof) == ((0, "a", "curve", (0,)), (1, "a", "threshold", (1,)))
    namespace = {}
    exec(transpile(parse(repeated), target=target), namespace)
    assert tuple(namespace["model"](2.0)) == (4.0, 4.0)

    scalar = _SOURCE.replace("Scalar * Scalar", "Scalar").replace(
        "(curve: a, threshold: b)", "a"
    )
    proof = _owner(scalar).target_output_evidence(target)
    assert proof.layout == "single" and _outputs(proof) == ((0, "a", None, ()),)
    namespace = {}
    exec(transpile(parse(scalar), target=target), namespace)
    assert namespace["model"](2.0) == 4.0

    duplicate = _SOURCE.replace("threshold: b", "curve: b")
    assert transpile(parse(duplicate), target=target) == transpile(
        parse(_SOURCE), target=target
    )
    with pytest.raises(ValueError, match="qiec:target-output:duplicate-labels"):
        _owner(duplicate).target_output_evidence(target)
    with pytest.raises(ValueError, match="qiec:target-output:duplicate-labels"):
        _owner(duplicate).classify_targets()

    plan = _owner(_SOURCE)
    stan = _roundtrip(plan.target_output_evidence("stan", request=_point("stan")))
    assert stan.emission.artifact_digest
    assert stan.layout is None and all(row.coordinate is None for row in stan.outputs)
    assert stan.coordinate_obstacle == "qiec:target-output:coordinates-unavailable:stan"
    refused = _roundtrip(
        plan.target_output_evidence("missing", request=_point("missing"))
    )
    assert refused.emission.refusals
    assert refused.coordinate_obstacle == "qiec:target-output:export-refused"
    assert all(
        row.external_obstacle == "target export refused" for row in refused.outputs
    )


def test_receipt_requires_actual_unique_terminal_ir_return(monkeypatch):
    original = _entry._prepare_target_with_qiec

    def duplicate_return(module, target):
        ir, preparation = original(module, target)
        return ir.with_(body=(*ir.body, ir.body[-1])), preparation

    monkeypatch.setattr(_entry, "_prepare_target_with_qiec", duplicate_return)
    proof = _owner(_SOURCE).target_output_evidence("pyro", request=_point("pyro"))
    assert proof.derivative.emission.artifact_digest
    assert proof.layout is None
    assert proof.coordinate_obstacle == "qiec:target-output:terminal-return-unverified"


def test_actual_webppl_output_path_executes(tmp_path):
    from tests.transpile._webppl import run_webppl

    request = _point("webppl")
    plan = _owner(_SOURCE)
    proof = _roundtrip(plan.target_output_evidence(request.target, request=request))
    code = transpile(parse(_SOURCE), target=request.target)
    assert proof.layout == "array" and proof.coordinate_obstacle is None
    assert _outputs(proof) == ((0, "a", "curve", (0,)), (1, "b", "threshold", (1,)))
    script = tmp_path / "program_outputs.wppl"
    script.write_bytes(
        code + b"\ndisplay(model(2)); display(model(0)); display(model(-2));\n"
    )
    assert tuple(map(json.loads, run_webppl(script).stdout.splitlines())) == (
        [4, 2],
        [0, 0],
        [4, 2],
    )
    assert (
        plan.verify_target_output_evidence(
            proof, target=request.target, request=request, artifact=code
        )
        == proof
    )
