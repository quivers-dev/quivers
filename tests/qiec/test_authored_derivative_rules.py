"""Check and execute derivative rules named by ordinary QVR source claims."""

from fractions import Fraction

import pytest

from quivers.dsl import Compiler, ParseError, parse
from quivers.dsl.ast_nodes import QiecRationalDerivativeDecl
from quivers.dsl.emit import module_to_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import (
    EffectDerivativeRequest,
    ExactGradient,
    ExactJvp,
    JvpUnsupported,
    Rational,
    check_rational_derivative_rule,
    dumps,
    exact_gradient,
    exact_jvp,
    loads,
)
from quivers.transpile import _entry, transpile

_SCALARS = """\
define ratio(x : Real, y : Real) : Real !{} =
    return x / y

define push(x : Real, y : Real, dx : Real, dy : Real) : Real !{} =
    return (dx * y - x * dy) / (y * y)

define accidental(x : Real, y : Real, dx : Real, dy : Real) : Real !{} =
    return (dx * y - x * dy) / (y * y) + (x - 2.0) * dx

define partial(x : Real, y : Real, dx : Real, dy : Real) : Real !{} =
    let unused = dx / dx
    return (dx * y - x * dy) / (y * y)

define pull_x(x : Real, y : Real, seed : Real) : Real !{} =
    return seed / y

define pull_y(x : Real, y : Real, seed : Real) : Real !{} =
    return -seed * x / (y * y)
"""
_CLAIM = "effect_law ratio_rule [primal=ratio, jvp=push, vjp=[pull_x, pull_y]]\n"


def _compile(claim: str) -> Compiler:
    return Compiler(
        parse(_SCALARS + claim),
        module_name="authored-ratio",
        file_path="ratio.qvr",
    )


def _request(compiler: Compiler, y: int = 3) -> EffectDerivativeRequest:
    return EffectDerivativeRequest(
        target="stan",
        arguments=(Rational.of(2), Rational.of(y)),
        direction=(Rational.of(5), Rational.of(-7)),
        rule=compiler.authored_derivative_rule("ratio_rule"),
    )


def test_authored_attachment_preserves_code_and_refutes_the_wrong_formula(monkeypatch):
    compiler = _compile(_CLAIM)
    wrong = _compile(_CLAIM.replace("jvp=push", "jvp=accidental"))
    module = compiler.qiec_module
    assert module is not None and wrong.qiec_module is not None
    assert dumps(module) == dumps(wrong.qiec_module)
    assert dumps(module) == dumps(_compile("").qiec_module)

    parsed = parse(_SCALARS + _CLAIM)
    statement = parsed.statements[-1]
    assert isinstance(statement, QiecRationalDerivativeDecl)
    assert statement.vjp == ("pull_x", "pull_y")
    emitted_source = module_to_source(parsed)
    assert _CLAIM.strip() in emitted_source
    recompiled = Compiler(parse(emitted_source), module_name="authored-ratio")
    assert _request(recompiled) == _request(compiler)

    outputs = []
    emit = _entry._emit_target

    def observe(ir, target):
        output = emit(ir, target)
        outputs.append(output)
        return output

    monkeypatch.setattr(_entry, "_emit_target", observe)
    plan = compiler.effect_plan("ratio")
    request = _request(compiler)
    receipt = plan.target_derivative_evidence(request)
    wrong_request = _request(wrong)
    refuted = wrong.effect_plan("ratio").target_derivative_evidence(wrong_request)
    assert len(outputs) == 2 and outputs[0] == outputs[1]
    assert receipt.emission == refuted.emission and not receipt.emission.refusals
    assert receipt.rule_status == "checked" and refuted.rule_status == "refuted"
    assert receipt.rule_domain == refuted.rule_domain == (((0, 1), Rational.of(1)),)
    prediction = (Rational.of(Fraction(2, 3)), Rational.of(Fraction(29, 9)))
    assert receipt.native_source == receipt.native_staged == prediction
    assert refuted.native_source == refuted.native_staged == prediction
    assert receipt.external_derivative.missing == ("external derivative unverified",)
    assert dumps(loads(dumps(receipt))) == dumps(receipt)
    fresh = _compile(_CLAIM)
    independent = fresh.effect_plan("ratio")
    assert (
        independent.verify_target_derivative_evidence(
            loads(dumps(receipt)), request=_request(fresh)
        )
        == receipt
    )
    with pytest.raises(ValueError, match="different request"):
        independent.verify_target_derivative_evidence(refuted, request=_request(fresh))

    assert request.rule is not None and wrong_request.rule is not None
    counter = check_rational_derivative_rule(module, wrong_request.rule).jvp
    assert counter is not None and counter.counterexample is not None
    witness = counter.counterexample
    x, y, dx, dy = witness.arguments
    assert y != 0
    assert witness.right == (dx * y - x * dy) / (y * y)
    assert witness.left - witness.right == (x - 2) * dx != 0
    assert exact_jvp(module, "ratio", (2, 3), (5, -7), rule=request.rule) == ExactJvp(
        Fraction(2, 3), Fraction(29, 9)
    )
    assert exact_gradient(module, "ratio", (2, 3), rule=request.rule) == ExactGradient(
        Fraction(2, 3), (Fraction(1, 3), Fraction(-2, 9))
    )
    reversed_rule = _compile(_CLAIM.replace("[pull_x, pull_y]", "[pull_y, pull_x]"))
    assert not check_rational_derivative_rule(
        module, reversed_rule.authored_derivative_rule("ratio_rule")
    ).certified


def test_authored_rule_distinguishes_a_pole_and_a_partial_candidate():
    compiler = _compile(_CLAIM)
    plan = compiler.effect_plan("ratio")
    pole = plan.target_derivative_evidence(_request(compiler, y=0))
    assert pole.rule_status == "checked"
    assert pole.rule_domain == (((0, 1), Rational.of(1)),)
    for outcome in (pole.native_source, pole.native_staged):
        assert isinstance(outcome, str) and "division by zero" in outcome
    module = plan.bundle.module
    with pytest.raises(JvpUnsupported, match="division by zero"):
        exact_gradient(module, "ratio", (2, 0), rule=_request(compiler).rule)

    partial = _compile(_CLAIM.replace("jvp=push", "jvp=partial"))
    partial_request = _request(partial)
    unresolved = partial.effect_plan("ratio").target_derivative_evidence(
        partial_request
    )
    assert unresolved.rule_status == "unresolved" and unresolved.rule_domain is None
    assert "on the primal domain" in (unresolved.rule_obstacle or "")
    with pytest.raises(JvpUnsupported, match="on the primal domain"):
        exact_jvp(module, "ratio", (2, 3), (0, -7), rule=partial_request.rule)


def test_source_reverse_positions_can_repeat_or_be_empty():
    source = """\
define total(x : Real, y : Real) : Real !{} =
    return x + y

define pull(x : Real, y : Real, seed : Real) : Real !{} =
    return seed

define constant() : Real !{} =
    return 7.0

effect_law total_rule [primal=total, vjp=[pull, pull]]
effect_law constant_rule [primal=constant, vjp=[]]
"""
    compiler = Compiler(parse(module_to_source(parse(source))))
    module = compiler.qiec_module
    assert module is not None
    repeated = compiler.authored_derivative_rule("total_rule")
    empty = compiler.authored_derivative_rule("constant_rule")
    assert repeated.vjp is not None and repeated.vjp[0] == repeated.vjp[1]
    assert empty.vjp == () and empty.jvp is None
    assert exact_gradient(module, "total", (1, 2), rule=repeated) == ExactGradient(
        Fraction(3), (Fraction(1), Fraction(1))
    )
    assert exact_gradient(module, "constant", (), rule=empty) == ExactGradient(
        Fraction(7), ()
    )


def test_closed_wrapper_derivative_names_its_computation():
    source = """\
effect Transform
    apply : Real -> Real

instance transform : Transform

handler squared for Transform : Real -> Real [coverage=total, forwards=none, implementation=authored]
    apply(x : Real) resumes 1 =>
        resume(x * x)

define wrapper(x : Real) : Real !{} =
    handle transform with squared in
        perform transform.apply(x)

define push(x : Real, dx : Real) : Real !{} =
    return 2.0 * x * dx

effect_law wrapper_rule [primal=wrapper, jvp=push]
"""
    compiler = Compiler(parse(source))
    module = compiler.qiec_module
    assert module is not None
    rule = compiler.authored_derivative_rule("wrapper_rule")
    assert check_rational_derivative_rule(module, rule).certified
    assert exact_jvp(module, "wrapper", (3,), (2,), rule=rule) == ExactJvp(
        Fraction(9), Fraction(12)
    )
    bare = Compiler(parse(source.replace("primal=wrapper", "primal=apply")))
    with pytest.raises(QiecDiagnosticError, match="unknown primal computation"):
        bare.authored_derivative_rule("wrapper_rule")


@pytest.mark.parametrize(
    ("claim", "diagnostic"),
    (
        ("[primal=ratio]", "at least one of jvp or vjp"),
        ("[jvp=push]", "needs primal"),
        ("[primal=ratio, jvp=push, method=rational]", "no other options"),
        ('[primal=ratio, vjp=[pull_x, "pull_y"]]', "ordered identifier list"),
        ("[primal=ratio, jvp=push, jvp=partial]", "duplicate effect law option"),
        ("[primal=ratio, jvp=push, reverse=pull_x]", "unexpected effect law option"),
    ),
)
def test_authored_rule_option_diagnostics(claim, diagnostic):
    with pytest.raises(ParseError, match=diagnostic):
        parse(_SCALARS + f"effect_law rule {claim}\n")


@pytest.mark.parametrize(
    ("claim", "diagnostic"),
    (
        (_CLAIM.replace("primal=ratio", "primal=absent"), "unknown primal computation"),
        (_CLAIM.replace("jvp=push", "jvp=absent"), "unknown JVP computation"),
        (_CLAIM.replace("pull_y]", "absent]"), "unknown VJP computation"),
        (_CLAIM * 2, "already declared"),
    ),
)
def test_authored_rule_lexical_references_are_checked_on_lowering(claim, diagnostic):
    compiler = _compile(claim)
    with pytest.raises(QiecDiagnosticError, match=diagnostic) as caught:
        _ = compiler.qiec_module
    assert caught.value.code == "qiec-effect-derivative"
    assert caught.value.file == "ratio.qvr" and caught.value.line > 0


def test_missing_source_rule_refuses_explicit_lookup():
    compiler = _compile("")
    with pytest.raises(ValueError, match="unknown authored derivative rule"):
        compiler.authored_derivative_rule("ratio_rule")


def test_public_target_emits_identical_bytes_with_an_authored_rule(monkeypatch):
    program = """\
object Obs : FinSet 4

object Values : Real 1

program public_model : Obs -> Values
    let x <- sample Normal(loc=0.0, scale=1.0)
    return x

export public_model
"""
    source = _SCALARS + program
    original = transpile(parse(source), target="pyro")
    assert b"def model" in original and b"def qiec_ratio" in original
    assert transpile(parse(source + _CLAIM), target="pyro") == original

    def unexpected(*_args, **_kwargs):
        pytest.fail("invalid derivative claim reached the emitter")

    monkeypatch.setattr(_entry, "_emit_target", unexpected)
    altered = _CLAIM.replace("jvp=push", "jvp=unowned")
    with pytest.raises(QiecDiagnosticError, match="unknown JVP computation") as caught:
        transpile(parse(source + altered), target="pyro")
    assert caught.value.code == "qiec-effect-derivative"
