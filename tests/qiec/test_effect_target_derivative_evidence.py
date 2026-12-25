"""Separate portable derivative observations from the compiled target's semantics."""

from fractions import Fraction
from hashlib import sha256
import json

import pytest

from quivers.dsl import Compiler, parse
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import (
    EffectDerivativeRequest,
    EffectTargetDerivativeEvidence,
    Rational,
    RationalDerivativeDeclaration,
    SerializationError,
    dumps,
    loads,
    run_named,
)
from quivers.transpile import _entry, transpile
from tests.qiec.test_effect_plan import _TARGET_SOURCE


_SCALARS = """\
define reciprocal(x : Real) : Real !{} =
    return 1.0 / x

define good(x : Real, tangent : Real) : Real !{} =
    return -tangent / (x * x)

define accidental(x : Real, tangent : Real) : Real !{} =
    return -(tangent + (x - 2.0) * tangent) / (x * x)

define square(x : Real) : Real !{} =
    return x * x

define hinge(x : Real) : Real !{} =
    if x > 0.0 then
        return x
    else
        return 0.0
"""
_LAWS = (
    _TARGET_SOURCE
    + _SCALARS
    + """
define read_once(x : Real) : Real !{feedback} =
    perform feedback.echo(x)

define read_again(x : Real) : Real !{feedback} =
    let y <- perform feedback.echo(x)
    perform feedback.echo(y)

define plus_one(x : Real) : Real !{feedback} =
    let y <- perform feedback.echo(x)
    return y + 1.0

effect_law redundant_echo [instance=feedback, operations=[echo], left=read_once, right=read_again, handlers=[identity], method=polynomial]
"""
)


def _point(target="stan", x=2, tangent=3, **options):
    return EffectDerivativeRequest(
        target=target,
        arguments=(Rational.of(x),),
        direction=(Rational.of(tangent),),
        **options,
    )


def _rule(plan, jvp="good"):
    ids = {item.name: item.id for item in plan.bundle.module.computations}
    return RationalDerivativeDeclaration(primal=ids["reciprocal"], jvp=ids[jvp])


def _roundtrip(receipt):
    wire = dumps(receipt)
    restored = loads(wire)
    assert isinstance(restored, EffectTargetDerivativeEvidence)
    assert dumps(restored) == wire
    return restored


def test_a_listed_law_its_handler_refutes_is_refused():
    with pytest.raises(QiecDiagnosticError) as raised:
        _ = Compiler(
            parse(_LAWS.replace("right=read_again", "right=plus_one"))
        ).qiec_module
    assert raised.value.code == "qiec-effect-law"
    assert (
        "effect law `redundant_echo` of instance `feedback` is refuted by the "
        "listed handler `identity`" in raised.value.message
    )


def test_same_public_artifact_and_native_action_distinguish_law_and_rule_proofs():
    parsed = parse(_LAWS)
    # The refuted claim is requested of a plan rather than stated in the
    # source, which refuses a law its handler refutes.
    lawless = parse(_LAWS.split("effect_law redundant_echo", 1)[0])
    code = transpile(parsed, target="pyro")
    assert code == transpile(lawless, target="pyro")
    owner = Compiler(parsed).effect_plan("reciprocal")
    (stated,) = owner.laws
    roots = {item.name: item.id for item in owner.bundle.module.computations}
    refuted = stated.obligation.with_(
        equation=stated.obligation.equation.with_(right=roots["plus_one"])
    )
    altered = Compiler(lawless).effect_plan("reciprocal", obligations=(refuted,))
    request = _point("pyro", rule=_rule(owner))
    accidental = request.with_(rule=_rule(owner, "accidental"))
    exact = _roundtrip(owner.target_derivative_evidence(request))
    false = _roundtrip(owner.target_derivative_evidence(accidental))
    same_rule = _roundtrip(altered.target_derivative_evidence(request))
    assert exact == same_rule
    assert exact.emission == false.emission == owner.target_evidence("pyro")
    assert exact.emission.artifact_digest == sha256(code).hexdigest()
    assert exact.rule_status == "checked" and false.rule_status == "refuted"
    assert exact.rule_domain == false.rule_domain == (((1,), Rational.of(1)),)
    assert owner.target_claim_evidence("pyro").claims[0].status == "checked"
    assert altered.target_claim_evidence("pyro").claims[0].status == "refuted"
    predicted = (Rational.of(Fraction(1, 2)), Rational.of(Fraction(-3, 4)))
    assert exact.native_status == false.native_status == "checked"
    assert (
        exact.native_source
        == exact.native_staged
        == false.native_source
        == false.native_staged
        == predicted
    )
    assert exact.external_derivative.missing == ("external derivative unverified",)
    for name in ("good", "accidental"):
        observed = run_named(owner.bundle.module, name, (2.0, 3.0))
        assert float(observed.value) == -0.75
    # At x=1 and tangent=1 the correct rule returns -1 and the mutant returns 0.
    assert float(run_named(owner.bundle.module, "good", (1.0, 1.0)).value) == -1
    assert float(run_named(owner.bundle.module, "accidental", (1.0, 1.0)).value) == 0
    independent = Compiler(parse(_LAWS)).effect_plan("reciprocal")
    assert (
        independent.verify_target_derivative_evidence(exact, request=request) == exact
    )
    with pytest.raises(ValueError, match="different request"):
        independent.verify_target_derivative_evidence(false, request=request)


def test_equal_actions_at_different_points_cannot_change_the_expected_scope(
    monkeypatch,
):
    plan = Compiler(parse(_SCALARS)).effect_plan("square")
    request = _point()
    positive = _roundtrip(plan.target_derivative_evidence(request))
    symmetric = _roundtrip(plan.target_derivative_evidence(_point(x=-2, tangent=-3)))
    assert positive.emission == symmetric.emission
    assert (
        positive.native_source
        == positive.native_staged
        == symmetric.native_source
        == symmetric.native_staged
        == (Rational.of(4), Rational.of(12))
    )

    def unexpected(*_args, **_kwargs):
        pytest.fail("a different request reached the emitter")

    monkeypatch.setattr(_entry, "_emit_target", unexpected)
    for changed in (
        symmetric.request,
        request.with_(target="pyro"),
        request.with_(direction=(Rational.of(4),)),
        request.with_(fuel=2**32),
        request.with_(max_rule_work=131_072),
    ):
        with pytest.raises(ValueError, match="different request"):
            plan.verify_target_derivative_evidence(positive, request=changed)


def test_native_stage_refusals_and_unrequested_checks_are_distinct():
    compiler = Compiler(parse(_SCALARS))
    owner = compiler.effect_plan("reciprocal")
    rule = _rule(owner)
    rule_only = EffectDerivativeRequest(target="stan", rule=rule)
    pure_rule = _roundtrip(owner.target_derivative_evidence(rule_only))
    assert pure_rule.rule_status == "checked"
    assert pure_rule.native_status is None and pure_rule.native_obstacle is None
    assert pure_rule.native_source is None and pure_rule.native_staged is None

    bounded = _point(rule=rule, max_rule_work=1)
    limited = _roundtrip(owner.target_derivative_evidence(bounded))
    assert limited.rule_status == "unresolved" and limited.rule_obstacle
    assert limited.native_status == "checked"
    assert owner.verify_target_derivative_evidence(limited, request=bounded) == limited

    boundary = compiler.effect_plan("hinge").target_derivative_evidence(_point(x=0))
    assert boundary.native_status == "unresolved" and boundary.native_obstacle is None
    assert (
        isinstance(boundary.native_source, str) and "equality" in boundary.native_source
    )
    assert (
        isinstance(boundary.native_staged, str) and "equality" in boundary.native_staged
    )
    assert boundary.rule_status is None and boundary.rule_obstacle is None

    refused = _point("unknown", rule=rule)
    no_artifact = _roundtrip(owner.target_derivative_evidence(refused))
    assert no_artifact.emission.refusals
    assert no_artifact.native_status == "unresolved"
    assert no_artifact.native_obstacle == "qiec:target-stage:export-refused"
    assert no_artifact.rule_status == "checked"
    assert no_artifact.external_derivative.missing == ("target export refused",)
    assert (
        owner.verify_target_derivative_evidence(no_artifact, request=refused)
        == no_artifact
    )

    program = Compiler(
        parse("""
object Obs : FinSet 4

object Values : Real 1

program model : Obs -> Values
    let x <- sample Normal(loc=0.0, scale=1.0)
    return x
""")
    ).effect_plan("model")
    entry = EffectDerivativeRequest(target="pyro", arguments=(), direction=())
    blocked = _roundtrip(program.target_derivative_evidence(entry))
    assert blocked.emission.projection == "program-plan"
    assert blocked.native_status == "unresolved"
    assert blocked.native_obstacle == "qiec:target-stage:program-jvp-unverified"
    assert blocked.external_derivative.missing == ("external derivative unverified",)


def _field(node, name):
    return next(field for field in node["fields"] if field["name"] == name)


def test_forged_actions_domains_and_statuses_do_not_verify():
    plan = Compiler(parse(_SCALARS)).effect_plan("reciprocal")
    request = _point(rule=_rule(plan))
    receipt = plan.target_derivative_evidence(request)
    for changed in (
        receipt.with_(rule_status="refuted"),
        receipt.with_(rule_domain=(((0,), Rational.of(1)),)),
        receipt.with_(native_staged=(Rational.of(Fraction(1, 2)), Rational.of(0))),
    ):
        restored = _roundtrip(changed)
        with pytest.raises(
            ValueError, match="disagrees with checked emission or derivatives"
        ):
            plan.verify_target_derivative_evidence(restored, request=request)

    for name, update, message in (
        ("native_source", None, "requested native observations"),
        ("rule_status", "assumed", "rule_status"),
        ("rule_domain", None, "requested rule decision"),
    ):
        wire = json.loads(dumps(receipt))
        _field(wire["root"], name)["value"] = update
        with pytest.raises(SerializationError, match=message):
            loads(json.dumps(wire))
