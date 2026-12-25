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

object Values : Real 1

program plain : Obs -> Values
    let x <- sample Normal(loc=0.0, scale=1.0)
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


def _python_qiec_wrappers(code):
    return [
        node.name
        for node in ast.parse(code).body
        if isinstance(node, ast.FunctionDef)
        and node.name.startswith("qiec_")
        and isinstance(result := node.body[-1], ast.Return)
        and isinstance(result.value, ast.Call)
        and isinstance(result.value.func, ast.Name)
        and result.value.func.id == "_qvr_qiec_run"
    ]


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
    definitions = _python_qiec_wrappers(artifact)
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
        (scope["feedback_square"], "evidence-passing"),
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

    with pytest.raises(ValueError, match="unavailable for target `unobserved`"):
        plan.target_helper_evidence("unobserved")


def test_standalone_and_helperless_program_preserve_plain_receipt():
    source = _TARGET_SOURCE
    plan = Compiler(parse(source)).effect_plan("entry")
    expected = {item.name: item.id for item in plan.bundle.module.computations}
    receipt = _roundtrip(plan.target_helper_evidence("stan"))
    assert [(row.computation, row.stage) for row in receipt.helpers] == [
        (expected["feedback_square"], "evidence-passing"),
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


@pytest.mark.parametrize(
    ("target", "syntax"),
    [
        ("numpyro", "python"),
        ("pymc", "python"),
        ("edward2", "python"),
        ("turing", "julia"),
        ("gen", "julia"),
        ("webppl", "javascript"),
        ("church", "scheme"),
    ],
)
def test_host_targets_share_the_definition_inventory_with_their_own_syntax(
    target, syntax
):
    source = _TARGET_SOURCE + _STAN[_STAN.index("object Obs") :]
    parsed = parse(source)
    code = transpile(parsed, target=target)
    if syntax == "python":
        defined = [name.removeprefix("qiec_") for name in _python_qiec_wrappers(code)]
    else:
        pattern = {
            "julia": rb"(?m)^\s*function\s+qiec_(\w+)\(",
            "javascript": rb"(?m)^\s*var\s+qiec_(\w+)\s*=\s*function\s*\(",
            "scheme": rb"(?m)\(define\s+\(qiec_(\w+)[\s)]",
        }[syntax]
        defined = [
            name.decode()
            for name in re.findall(pattern, code)
            if not name.startswith((b"body_", b"clause_", b"return_"))
        ]
    assert defined == ["feedback_square", "entry"]
    canonical = Compiler(parsed).effect_plan("plain")
    ids = {item.name: item.id for item in canonical.bundle.module.computations}
    plan = _program_plan(source, "plain")
    receipt = _roundtrip(plan.target_helper_evidence(target))
    assert [(row.computation, row.stage) for row in receipt.helpers] == [
        (ids["feedback_square"], "source-handler"),
        (ids["entry"], "direct"),
    ]
    assert receipt.emission.artifact_digest == sha256(code).hexdigest()
    assert receipt.emission == plan.target_evidence(target)
    assert (
        _program_plan(source, "plain").verify_target_helper_evidence(receipt) == receipt
    )


_GRAPH_ANSWER = """\
define answer() : Int !{} =
    return 42

"""
_GRAPH_PROGRAM = """\
effect Ask
    get : Int

instance ask : Ask

define read() : Int !{ask} =
    perform ask.get()

object Resp : FinSet 4

object Flags : Bool

program prog : Resp -> Flags
    let x <- sample Bernoulli(probs=0.5)
    return x

export prog
"""


@pytest.mark.parametrize("target", ("bugs", "jags"))
@pytest.mark.parametrize("with_answer", (True, False))
def test_graph_targets_record_only_named_definitions_including_an_empty_selection(
    target, with_answer
):
    source = _GRAPH_ANSWER + _GRAPH_PROGRAM if with_answer else _GRAPH_PROGRAM
    parsed = parse(source)
    ir, preparation = _prepare_target_with_qiec(parsed, target)
    assert "read" in {item.name for item in ir.module.computations}
    code = transpile(parsed, target=target)
    assignment = [(b"answer", b"42")] if with_answer else [(b"declarations", b"0")]
    assert re.findall(rb"(?m)^\s*qiec_(\w+)\s*<-\s*(\d+)", code) == assignment

    scopes = {item.name: item.id for item in preparation.module.computations}
    plan = _program_plan(source, "prog")
    receipt = _roundtrip(plan.target_helper_evidence(target))
    expected = [(scopes["answer"], "direct")] if with_answer else []
    assert [(row.computation, row.stage) for row in receipt.helpers] == expected
    assert receipt.emission.artifact_digest == sha256(code).hexdigest()
    assert receipt.emission == plan.target_evidence(target)
    assert (
        _program_plan(source, "prog").verify_target_helper_evidence(receipt) == receipt
    )
