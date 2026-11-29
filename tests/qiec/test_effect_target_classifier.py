"""Classify actual public artifacts and independently requested source proofs."""

from dataclasses import replace
from hashlib import sha256

import pytest

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    EffectDerivativeRequest,
    EffectTargetClassification,
    Rational,
    dumps,
    loads,
)
from quivers.qiec import effect_plan as checking
from quivers.transpile import UnsupportedConstruct, available_targets, transpile
from quivers.transpile import _entry
from tests.qiec.test_effect_target_claim_evidence import _authored_module, _owner


_PURE = """\
object Obs : FinSet 1
object Result : Real 1

program pure(x : Real) : Obs -> Result
    let y = x * x
    return y

export pure
"""

_STRUCTURAL = """\
object Vowel : FinSet 1
object Result : Real 1

program inventory[n : Nat, r : Nat](features : Tensor[Real]([n, r]), membership : Tensor[Bool]([n])) : Vowel -> Result
    let mass = dpp_log_prob(features, membership)
    return mass

export inventory
"""

_SECONDARY = """
program secondary(x : Real) : Obs -> Result
    let y = x + 1.0
    return y

export secondary
"""

_SQUARE = """\
define square(x : Real) : Real !{} =
    return x * x
"""


def _request(target):
    return EffectDerivativeRequest(
        target=target, arguments=(Rational.of(2),), direction=(Rational.of(3),)
    )


def test_pure_export_uses_every_actual_renderer_once(monkeypatch):
    parsed = parse(_PURE)
    plan = Compiler(parsed, module_name="classifier-source").effect_plan("pure")
    requested = (_request("pyro"), _request("stan"))
    emitted = []
    checked_claims = []
    render = _entry._render_target
    claims = checking._checked_claims

    def observe_render(ir, target):
        code, layout = render(ir, target)
        emitted.append((target, sha256(code).hexdigest()))
        return code, layout

    def observe_claims(request):
        checked_claims.append(request)
        return claims(request)

    with monkeypatch.context() as scoped:
        scoped.setattr(_entry, "_render_target", observe_render)
        scoped.setattr(checking, "_checked_claims", observe_claims)
        rows = plan.classify_targets(derivatives=requested)

    assert len(checked_claims) == 1
    assert [row.emission.target for row in rows] == available_targets()
    assert emitted == [
        (row.emission.target, row.emission.artifact_digest) for row in rows
    ]
    for row in rows:
        assert isinstance(row, EffectTargetClassification)
        emission = row.emission
        assert emission.computation == plan.computation
        assert emission.projection == "program-plan"
        assert [(item.computation, item.stage) for item in emission.stages] == [
            (plan.computation, "program-plan")
        ]
        assert row.helpers is not None and row.helpers.helpers == ()
        assert row.claims.claims == () and row.diagnostic is None
        assert row.helper_obstacle is None
        assert row.external_derivative.missing == ("external derivative unverified",)
        assert (
            emission.artifact_digest
            == sha256(transpile(parsed, target=emission.target)).hexdigest()
        )
        if emission.target in ("pyro", "stan"):
            assert row.derivative is not None
            assert row.derivative.native_status == "unresolved"
            assert (
                row.derivative.native_obstacle
                == "qiec:target-stage:program-jvp-unverified"
            )
        else:
            assert row.derivative is None


def test_actual_structural_and_secondary_exports_refuse_by_name():
    structural = parse(_STRUCTURAL)
    plan = Compiler(structural).effect_plan("inventory")
    rows = plan.classify_targets(derivatives=tuple(map(_request, available_targets())))
    assert tuple(row.emission.target for row in rows) == tuple(available_targets())
    for row in rows:
        target = row.emission.target
        with pytest.raises(UnsupportedConstruct) as observed:
            transpile(structural, target=target)
        assert (
            row.emission.refusals
            == tuple(observed.value.kinds)
            == ("qiec:capability:dpp-log-prob:inventory",)
        )
        assert row.emission.stages == () and row.emission.artifact_digest is None
        assert row.helpers is not None and row.helpers.helpers == ()
        assert row.diagnostic == str(observed.value)
        assert row.derivative is not None
        assert row.derivative.native_obstacle == "qiec:target-stage:export-refused"
        assert row.external_derivative.missing == ("target export refused",)
        assert row.outputs is not None and row.outputs.derivative == row.derivative
        assert row.outputs.coordinate_obstacle == "qiec:target-output:export-refused"
        (output,) = row.outputs.outputs
        assert (output.local, output.coordinate) == ("mass", None)
        assert output.native_obstacle == row.derivative.native_obstacle
        assert output.external_obstacle == "target export refused"

    secondary = Compiler(parse(_PURE + _SECONDARY)).effect_plan("secondary")
    for row in secondary.classify_targets():
        assert row.emission.computation == secondary.computation
        assert row.emission.refusals == (
            "qiec:target-stage:program-not-exported:secondary:pure",
        )
        assert row.emission.artifact_digest is None and row.derivative is None
        assert row.outputs is not None and row.outputs.derivative is None
        assert row.outputs.coordinate_obstacle == "qiec:target-output:export-refused"


def test_standalone_native_action_and_helper_share_one_source_receipt():
    plan = Compiler(parse(_SQUARE)).effect_plan("square")
    requested = tuple(map(_request, ("pyro", "stan", "bugs")))
    rows = {
        row.emission.target: row for row in plan.classify_targets(derivatives=requested)
    }
    for request in requested:
        row = rows[request.target]
        assert row.derivative is not None and row.helpers is not None
        assert row.outputs is None
        assert row.derivative.emission == row.helpers.emission == row.emission
        detached = loads(dumps(row.derivative))
        assert (
            plan.verify_target_derivative_evidence(detached, request=request)
            == row.derivative
        )
        assert (
            plan.verify_target_helper_evidence(loads(dumps(row.helpers))) == row.helpers
        )
        if request.target == "bugs":
            assert row.derivative.native_obstacle == "qiec:target-stage:export-refused"
            assert "qiec:capability:named-parameter:square" in row.emission.refusals
        else:
            expected = (Rational.of(4), Rational.of(12))
            assert (
                row.derivative.native_source == row.derivative.native_staged == expected
            )
            assert row.derivative.native_status == "checked"
            (helper,) = row.helpers.helpers
            assert helper.computation == plan.computation and helper.stage == "direct"
            assert row.external_derivative.missing == (
                "external derivative unverified",
            )
    with pytest.raises(ValueError, match="disagree on emission"):
        replace(rows["pyro"], helpers=rows["stan"].helpers)
    with pytest.raises(ValueError, match="disagree on emission"):
        replace(rows["pyro"], helpers=None, helper_obstacle="invented")
    for bad in ((requested[0], requested[0]), (_request("unregistered"),)):
        with pytest.raises(ValueError, match="distinct registered derivative targets"):
            plan.classify_targets(derivatives=bad)


def test_classifier_rechecks_complete_named_claims_including_unresolved():
    source = _authored_module()
    owner = _owner(source, max_assignments=7, max_work=112, fuel=4096)
    modified_cache = replace(owner, laws=(), interchanges=())
    rows = {row.emission.target: row for row in modified_cache.classify_targets()}
    pyro = rows["pyro"]
    observed = tuple((item.name, item.status) for item in pyro.claims.claims)
    assert observed == (
        ("read_after_write", "checked"),
        ("independent_cells", "unresolved"),
        ("state_choice", "refuted"),
        (None, "unresolved"),
    )
    assert pyro.claims.claims[0].declared_evidence is not None
    assert (
        pyro.claims.claims[1].reason and "8 assignments" in pyro.claims.claims[1].reason
    )
    assert pyro.helpers is not None and pyro.helpers.helpers
    assert all(row.claims.claims == pyro.claims.claims for row in rows.values())
    assert owner.verify_target_claim_evidence(loads(dumps(pyro.claims))) == pyro.claims

    changed = _owner(
        source.replace("right=write_return", "right=write_false"),
        max_assignments=7,
        max_work=112,
        fuel=4096,
    )
    amended = next(
        row for row in changed.classify_targets() if row.emission.target == "pyro"
    )
    assert amended.emission.artifact_digest == pyro.emission.artifact_digest
    assert amended.claims.claims[0].status == "refuted"
    with pytest.raises(ValueError, match="complete checked request"):
        changed.verify_target_claim_evidence(loads(dumps(pyro.claims)))
