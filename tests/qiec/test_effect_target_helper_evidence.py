"""Check which QIEC definitions actually survive public target emission."""

import ast
from hashlib import sha256
import json
import re

import pytest
from didactic.api import ValidationError

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    ComputationId,
    EffectTargetHelperEvidence,
    SerializationError,
    dumps,
    loads,
)
from quivers.transpile import transpile
from quivers.transpile._entry import _prepare_target_with_qiec
from tests.qiec.test_effect_plan import _TARGET_SOURCE
from tests.qiec.test_recursive_state_abort import _SOURCE as _RECURSIVE_SOURCE


_PYRO = _TARGET_SOURCE + _RECURSIVE_SOURCE
_STAN = (
    _TARGET_SOURCE
    + """
effect Missing
    query : Real -> Real

instance missing : Missing

handler raw for Missing : Real -> Real [coverage=total, implementation=foreign]
    query(v : Real) resumes 1

define unavailable(v : Real) : Real !{} =
    handle missing with raw in
        perform missing.query(v)

object Obs : FinSet 4

program plain : Obs -> Obs
    sample x <- Normal(loc=0.0, scale=1.0)
    return x
"""
)


def _program_plan(source, entry):
    return Compiler(parse(source), module_name="manifest-client").effect_plan(entry)


def _roundtrip(receipt):
    encoded = dumps(receipt)
    restored = loads(encoded)
    assert isinstance(restored, EffectTargetHelperEvidence)
    assert dumps(restored) == encoded
    return restored


def test_pyro_manifest_preserves_the_mixed_canonical_artifact_inventory():
    parsed = parse(_PYRO)
    canonical = Compiler(parsed).effect_plan("measured")
    identity = {item.name: item.id for item in canonical.bundle.module.computations}
    rewrite = next(
        row
        for row in canonical.discharge.rewrites
        if row.computation == identity["execute"]
    )
    (companion,) = rewrite.companions
    rows = (
        ("feedback_square", identity["feedback_square"], "source-handler", None),
        ("entry", identity["entry"], "direct", None),
        ("prefix", identity["prefix"], "direct", None),
        ("terminal", identity["terminal"], "direct", None),
        ("finish", identity["finish"], "direct", None),
        ("post", identity["post"], "direct", None),
        ("descend", identity["descend"], "direct", None),
        ("execute", identity["execute"], "recursive-state", None),
        ("suffix", identity["suffix"], "direct", None),
        (
            "__state_" + companion.digest,
            companion,
            "recursive-companion",
            identity["execute"],
        ),
    )

    artifact = transpile(parsed, target="pyro")
    definitions = [
        node.name
        for node in ast.parse(artifact).body
        if isinstance(node, ast.FunctionDef)
        and node.name.startswith("qiec_")
        and isinstance(result := node.body[-1], ast.Return)
        and isinstance(result.value, ast.Call)
        and isinstance(result.value.func, ast.Name)
        and result.value.func.id == "_qvr_qiec_run"
    ]
    assert definitions == [f"qiec_{name}" for name, *_ in rows]
    plan = _program_plan(_PYRO, "measured")
    receipt = _roundtrip(plan.target_helper_evidence("pyro"))
    assert [
        (item.computation, item.stage, item.generated_for) for item in receipt.helpers
    ] == [(key, stage, generated_for) for _, key, stage, generated_for in rows]
    assert {row.computation for row in receipt.helpers}.isdisjoint(
        item.id for item in plan.bundle.module.computations
    )
    assert receipt.emission.artifact_digest == sha256(artifact).hexdigest()
    assert receipt.emission == plan.target_evidence("pyro")
    assert loads(dumps(receipt.emission)) == receipt.emission
    assert receipt.external_derivative.missing == ("external derivative unverified",)
    assert (
        _program_plan(_PYRO, "measured").verify_target_helper_evidence(receipt)
        == receipt
    )


def test_stan_manifest_uses_supported_definitions_and_omits_the_unused_foreign_helper():
    parsed = parse(_STAN)
    ir, prep = _prepare_target_with_qiec(parsed, "stan")
    assert {item.name for item in ir.module.computations} == {
        "feedback_square",
        "entry",
        "unavailable",
        "plain",
    }
    scope = {item.name: item.id for item in prep.module.computations}
    artifact = transpile(parsed, target="stan")
    assert re.findall(rb"(?m)^\s*real qiec_(\w+)\([^\n]*\)\s*\{", artifact) == [
        b"feedback_square",
        b"entry",
    ]
    plan = _program_plan(_STAN, "plain")
    receipt = _roundtrip(plan.target_helper_evidence("stan"))
    assert [(row.computation, row.stage) for row in receipt.helpers] == [
        (scope["feedback_square"], "handler-discharge"),
        (scope["entry"], "direct"),
    ]
    assert receipt.emission.artifact_digest == sha256(artifact).hexdigest()
    assert receipt.emission == plan.target_evidence("stan")
    assert (
        _program_plan(_STAN, "plain").verify_target_helper_evidence(receipt) == receipt
    )

    needed = _STAN.replace("    return x", "    let y <- unavailable(x)\n    return y")
    required = _program_plan(needed, "plain")
    refused = _roundtrip(required.target_helper_evidence("stan"))
    assert refused.helpers == () and refused.emission.artifact_digest is None
    assert any(
        "capability:handle:unavailable" in kind for kind in refused.emission.refusals
    )
    assert refused.external_derivative.missing == ("target export refused",)
    assert required.verify_target_helper_evidence(refused) == refused
    with pytest.raises(ValidationError, match="refused target cannot claim"):
        refused.with_(helpers=receipt.helpers)


def test_reverification_rejects_dropped_reordered_relabelled_or_wrong_owner_rows():
    plan = _program_plan(_PYRO, "measured")
    receipt = plan.target_helper_evidence("pyro")
    first, second, *rest, companion = receipt.helpers
    assert first.stage == "source-handler" and companion.stage == "recursive-companion"
    unknown_owner = ComputationId.derive("different companion owner")
    for rows in (
        (second, *rest, companion),
        (second, first, *rest, companion),
        (first.with_(stage="handler-discharge"), second, *rest, companion),
        (first, second, *rest, companion.with_(generated_for=unknown_owner)),
    ):
        changed = _roundtrip(receipt.with_(helpers=rows))
        with pytest.raises(ValueError, match="disagrees with checked emission"):
            plan.verify_target_helper_evidence(changed)


def _field(node, name):
    return next(field for field in node["fields"] if field["name"] == name)


def test_helper_wire_validates_labels_identities_and_generated_owners():
    plan = _program_plan(_PYRO, "measured")
    receipt = plan.target_helper_evidence("pyro")

    for fault, message in (
        ("stage", "stage"),
        ("duplicate", "helper identities must be distinct"),
        ("owner", "recursive companion has a generated owner"),
    ):
        data = json.loads(dumps(receipt))
        rows = _field(data["root"], "helpers")["value"]["$tuple"]
        if fault == "stage":
            _field(rows[0], "stage")["value"] = "axis-form"
        elif fault == "duplicate":
            rows.append(rows[0])
        else:
            _field(rows[-1], "generated_for")["value"] = None
        with pytest.raises(SerializationError, match=message):
            loads(json.dumps(data))

    with pytest.raises(ValueError, match="unavailable for target `numpyro`"):
        plan.target_helper_evidence("numpyro")


def test_standalone_and_helperless_program_preserve_plain_receipt():
    source = _TARGET_SOURCE
    plan = Compiler(parse(source)).effect_plan("entry")
    expected = {item.name: item.id for item in plan.bundle.module.computations}
    receipt = _roundtrip(plan.target_helper_evidence("stan"))
    assert [(row.computation, row.stage) for row in receipt.helpers] == [
        (expected["feedback_square"], "handler-discharge"),
        (expected["entry"], "direct"),
    ]
    assert receipt.emission == plan.target_evidence("stan")
    assert (
        receipt.emission.artifact_digest
        == sha256(transpile(parse(source), target="stan")).hexdigest()
    )
    assert plan.verify_target_helper_evidence(receipt) == receipt

    plain = _STAN[_STAN.index("object Obs") :]
    helperless = _program_plan(plain, "plain")
    for target in ("pyro", "stan"):
        receipt = _roundtrip(helperless.target_helper_evidence(target))
        assert receipt.helpers == () and receipt.emission.artifact_digest is not None
        assert receipt.emission == helperless.target_evidence(target)
