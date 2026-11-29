"""Verify the independent claim scope bound to a portable emission receipt."""

from dataclasses import replace
from hashlib import sha256
import json

import pytest

from quivers.core.laws import Assumed
from quivers.dsl import Compiler, parse
from quivers.qiec import (
    EffectLawEvidence,
    EffectTargetClaimEvidence,
    SerializationError,
    dumps,
    loads,
)
from quivers.qiec import effect_plan as checking
from quivers.transpile import transpile
from tests.qiec.test_authored_effect_claim_export import _program_and_claims
from tests.qiec.test_handler_interchange import _statement


def _authored_module() -> str:
    program, claims = _program_and_claims()
    alternative = """
define write_false(new : Bool) : Bool !{left_cell} =
    perform left_cell.put(new)
    return false

"""
    before, export = program.split("export public_model", 1)
    return before + alternative + "export public_model" + export + claims


def _owner(source: str, *, max_assignments=65_536, max_work=65_536, fuel=65_536):
    compiler = Compiler(parse(source), module_name="named-claim-owner")
    plan = compiler.effect_plan("public_model")
    host = _statement(plan.bundle.module, "cells_rl", "cells_lr")
    evidence = EffectLawEvidence.for_module(
        plan.bundle.module,
        plan.bundle.obligations[0],
        Assumed(declared_by="owner", reason="separate returned-value assertion"),
    )
    return compiler.effect_plan(
        "public_model",
        interchanges=(host,),
        law_evidence=(evidence,),
        max_assignments=max_assignments,
        max_work=max_work,
        fuel=fuel,
    )


def test_complete_claim_roundtrip_rechecks_the_actual_target_and_checks(monkeypatch):
    source = _authored_module()
    plan = _owner(source)
    observed = plan.target_claim_evidence("pyro")
    wire = dumps(observed)
    assert observed.emission == plan.target_evidence("pyro")
    assert observed.emission.projection == "program-plan"
    assert (
        observed.emission.artifact_digest
        == sha256(transpile(parse(source), target="pyro")).hexdigest()
    )
    assert observed.external_derivative.missing == ("external derivative unverified",)
    assert tuple((claim.name, claim.status) for claim in observed.claims) == (
        ("read_after_write", "checked"),
        ("independent_cells", "checked"),
        ("state_choice", "refuted"),
        (None, "checked"),
    )
    assert observed.claims[0].declared_evidence == plan.laws[0].declared_evidence
    assert observed.claims[-1].subject == plan.interchanges[-1].statement
    owner = _owner(source)
    seen = []
    finite = checking.check_finite_effect_law
    interchange = checking.check_finite_handler_interchange

    def law(*args, **bounds):
        seen.append(("law", bounds))
        return finite(*args, **bounds)

    def exchange(*args, **bounds):
        seen.append(("interchange", bounds))
        return interchange(*args, **bounds)

    monkeypatch.setattr(checking, "check_finite_effect_law", law)
    monkeypatch.setattr(checking, "check_finite_handler_interchange", exchange)
    recovered = loads(wire)
    assert isinstance(recovered, EffectTargetClaimEvidence)
    assert not seen
    assert dumps(recovered) == wire
    assert owner.verify_target_claim_evidence(recovered) == observed
    assert seen == [
        ("law", {"max_assignments": 65_536, "fuel": 65_536}),
        *[
            ("interchange", {"max_assignments": 65_536, "fuel": 65_536}),
        ]
        * 3,
    ]
    # A caller replacing cached results cannot change the independent request.
    assert (
        replace(owner, laws=(), interchanges=()).target_claim_evidence("pyro")
        == observed
    )


def test_changed_authored_law_has_equal_code_and_different_checked_evidence():
    source = _authored_module()
    original = _owner(source)
    changed_source = source.replace("right=write_return", "right=write_false")
    changed = _owner(changed_source)
    assert transpile(parse(source), target="pyro") == transpile(
        parse(changed_source), target="pyro"
    )
    assert dumps(original.bundle.module) == dumps(changed.bundle.module)
    good = original.target_claim_evidence("pyro")
    bad = changed.target_claim_evidence("pyro")
    assert good.emission == bad.emission and good.emission.artifact_digest is not None
    assert good.claims[0].status == "checked" and bad.claims[0].status == "refuted"
    assert good.claims[0].declared_evidence is not None
    assert bad.claims[0].declared_evidence is not None
    with pytest.raises(ValueError, match="complete checked request"):
        changed.verify_target_claim_evidence(loads(dumps(good)))
    stale_bundle = replace(original, bundle=changed.bundle)
    with pytest.raises(ValueError, match="plan's checked claim request"):
        stale_bundle.target_claim_evidence("pyro")


def test_reverification_refuses_a_dropped_claim_status_or_name():
    owner = _owner(_authored_module())
    receipt = owner.target_claim_evidence("pyro")
    claims = receipt.claims
    contrary = claims[2]
    assert contrary.name == "state_choice" and contrary.status == "refuted"
    for changed in (
        (*claims[:2], *claims[3:]),
        (*claims[:2], contrary.with_(status="checked"), *claims[3:]),
        (*claims[:2], contrary.with_(name="independent_cells"), *claims[3:]),
        (claims[0].with_(declared_evidence=None), *claims[1:]),
    ):
        restored = loads(dumps(receipt.with_(claims=changed)))
        assert isinstance(restored, EffectTargetClaimEvidence)
        with pytest.raises(ValueError, match="complete checked request"):
            owner.verify_target_claim_evidence(restored)


def test_bound_controls_keep_unresolved_and_refuted_claims_distinct(monkeypatch):
    source = _authored_module()
    owner = _owner(source, max_assignments=7, max_work=112, fuel=4096)
    receipt = owner.target_claim_evidence("pyro")
    assert (receipt.max_assignments, receipt.max_work, receipt.fuel) == (7, 112, 4096)
    independent = _owner(source, max_assignments=7, max_work=112, fuel=4096)
    assert independent.verify_target_claim_evidence(loads(dumps(receipt))) == receipt
    assert receipt.claims[1].status == "unresolved"
    assert "8 assignments" in receipt.claims[1].reason
    assert receipt.claims[2].status == "refuted" and receipt.claims[2].reason is None

    different_work = _owner(source, max_assignments=7, max_work=113, fuel=4096)
    assert different_work.target_claim_evidence("pyro").claims == receipt.claims
    forged = receipt.with_(fuel=2**32)
    different_bounds = receipt.with_(max_assignments=8)

    def unexpected(*_args, **_kwargs):
        pytest.fail("a mismatched budget reached a checker")

    monkeypatch.setattr(checking, "_checked_claims", unexpected)
    for expected, submitted in (
        (different_work, receipt),
        (owner, forged),
        (owner, different_bounds),
    ):
        with pytest.raises(ValueError, match="different check bounds"):
            expected.verify_target_claim_evidence(submitted)


def _field(node, name):
    return next(field for field in node["fields"] if field["name"] == name)


def test_wire_validates_claim_shape_and_keeps_export_refusal():
    plan = _owner(_authored_module())
    receipt = plan.target_claim_evidence("unknown")
    restored = loads(dumps(receipt))
    assert isinstance(restored, EffectTargetClaimEvidence)
    assert restored.emission.refusals[0].startswith("target:unknown:unknown:")
    assert restored.external_derivative.missing == ("target export refused",)
    assert plan.verify_target_claim_evidence(restored) == receipt
    assert loads(dumps(receipt.emission)) == receipt.emission

    wire = json.loads(dumps(receipt))
    checked = _field(wire["root"], "claims")["value"]["$tuple"][0]
    _field(checked, "status")["value"] = "assumed"
    with pytest.raises(SerializationError, match="status"):
        loads(json.dumps(wire))

    wire = json.loads(dumps(receipt))
    _field(wire["root"], "max_work")["value"] = 0
    with pytest.raises(SerializationError, match="max_work must be a positive integer"):
        loads(json.dumps(wire))
