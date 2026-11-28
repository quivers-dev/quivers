"""Nominal scalar effect equations against formal formulas and strict domains."""

from dataclasses import replace
from fractions import Fraction

import pytest

from quivers.dsl import Compiler, parse
from quivers.dsl.emit import module_to_source
from quivers.qiec import (
    Condition,
    EffectEquation,
    ExecutionFailure,
    PolynomialLawDecision,
    PolynomialLawLimit,
    PolynomialLawUnsupported,
    QiecModule,
    RationalLawDecision,
    RationalLawLimit,
    RationalLawUnsupported,
    ScalarEffectLawDecision,
    check_scalar_effect_law,
    dumps,
    loads,
    run_named,
)
from quivers.qiec.numbers import host_value

_SOURCE = """
effect Scale
    transform : Real -> Real

instance scaling : Scale

handler linear for Scale : Real -> Real with (s : Real) [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    transform(v : Real) resumes 1 =>
        resume(s * v)

handler polynomial_square for Scale : Real -> Real with (s : Real) [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    transform(v : Real) resumes 1 =>
        resume(s * v * v)

handler rational for Scale : Real -> Real with (s : Real) [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    transform(v : Real) resumes 1 =>
        resume(v / s)

handler rational_square for Scale : Real -> Real with (s : Real) [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    transform(v : Real) resumes 1 =>
        resume(v * v / s)

define combined(a : Real, b : Real) : Real !{scaling} =
    perform scaling.transform(a + b)

define separate(a : Real, b : Real) : Real !{scaling} =
    let first <- perform scaling.transform(a)
    let second <- perform scaling.transform(b)
    return first + second

define guarded(a : Real, b : Real) : Real !{scaling} =
    let unused = 1.0 / (a - b)
    perform scaling.transform(a + b)
"""


_AUTHORED_WRAPPERS = """
handler switch_scale for Scale : Real -> Real with (s : Real) [coverage=total, forwards=none, implementation=authored]
    transform(v : Real) resumes 1 =>
        if s > 0.0 then
            resume(v / s)
        else
            resume(v)

define multiply_one(a : Real, b : Real, s : Real) : Real !{} =
    handle scaling with linear(s) in
        combined(a, b)

define multiply_two(a : Real, b : Real, s : Real) : Real !{} =
    handle scaling with linear(s) in
        separate(a, b)

define divide_one(a : Real, b : Real, s : Real) : Real !{} =
    handle scaling with rational(s) in
        combined(a, b)

define divide_two(a : Real, b : Real, s : Real) : Real !{} =
    handle scaling with rational(s) in
        separate(a, b)

define divide_with_unused_pole(a : Real, b : Real, s : Real) : Real !{} =
    handle scaling with rational(s) in
        guarded(a, b)
"""

_AUTHORED_LAWS = """
effect_law linear_adds [instance=scaling, operations=[transform], left=combined, right=separate, handlers=[linear, polynomial_square], method=polynomial]
effect_law divide_adds [instance=scaling, operations=[transform], left=combined, right=separate, handlers=[rational, rational_square, switch_scale], method=rational]
effect_law pole [instance=scaling, operations=[transform], left=guarded, right=separate, handlers=[rational], method=rational]
effect_law out_of_fragment [instance=scaling, operations=[transform], left=combined, right=separate, handlers=[rational], method=polynomial]
effect_law legacy [instance=scaling, operations=[transform], left=combined, right=separate, handlers=[linear]]
"""


@pytest.fixture(scope="module")
def module() -> QiecModule:
    compiler = Compiler(
        parse(_SOURCE), module_name="scalar-effect-law", file_path="scale.qvr"
    )
    assert compiler.qiec_module is not None
    return compiler.qiec_module


def _equation(module: QiecModule) -> EffectEquation:
    instance = next(item.entry for item in module.instances if item.name == "scaling")
    interface = next(
        item for item in module.effects if item.ref.id == instance.effect.id
    )
    roots = {item.name: item.id for item in module.computations}
    return EffectEquation(
        interface.ref.id,
        "additivity",
        instance.instance,
        (interface.operations[0].id,),
        roots["combined"],
        roots["separate"],
    )


def test_polynomial_handler_additivity_uses_symbolic_initial_state(
    module: QiecModule,
) -> None:
    equation = _equation(module)
    linear, square, _, _ = module.handlers
    good = check_scalar_effect_law(module, equation, linear.id, method="polynomial")
    assert good.certified
    assert isinstance(good.result, PolynomialLawDecision)
    assert len(good.parameter_types) == 3
    expected = {(0, 1, 1): Fraction(1), (1, 0, 1): Fraction(1)}
    assert dict(good.result.left) == dict(good.result.right) == expected

    bad = check_scalar_effect_law(module, equation, square.id, method="polynomial")
    assert not bad.certified
    witness = bad.result.counterexample
    assert witness is not None
    a, b, scale = map(Fraction, witness.arguments)
    assert a * b * scale != 0
    assert (witness.left, witness.right) == (
        scale * (a + b) ** 2,
        scale * (a * a + b * b),
    )


def test_rational_handler_additivity_preserves_domain_and_exact_witness(
    module: QiecModule,
) -> None:
    equation = _equation(module)
    _, _, linear, square = module.handlers
    good = check_scalar_effect_law(module, equation, linear.id, method="rational")
    assert good.certified
    assert isinstance(good.result, RationalLawDecision)
    assert good.result.domain_polynomial == (((0, 0, 1), Fraction(1)),)

    bad = check_scalar_effect_law(module, equation, square.id, method="rational")
    assert not bad.certified
    assert isinstance(bad.result, RationalLawDecision)
    assert bad.result.domain_polynomial == good.result.domain_polynomial
    witness = bad.result.counterexample
    assert witness is not None
    a, b, scale = map(Fraction, witness.arguments)
    assert a * b * scale != 0
    assert (witness.left, witness.right) == (
        (a + b) ** 2 / scale,
        (a * a + b * b) / scale,
    )


def test_strict_rational_guards_and_polynomial_limit_have_distinct_contracts(
    module: QiecModule,
) -> None:
    equation = _equation(module)
    rational = module.handlers[2]
    guarded = next(item.id for item in module.computations if item.name == "guarded")
    narrowed = equation.with_(left=guarded)
    with pytest.raises(RationalLawUnsupported, match="equal rational law domains"):
        check_scalar_effect_law(module, narrowed, rational.id, method="rational")
    with pytest.raises(PolynomialLawUnsupported):
        check_scalar_effect_law(module, equation, rational.id, method="polynomial")
    with pytest.raises(PolynomialLawLimit, match="work limit"):
        check_scalar_effect_law(
            module, equation, module.handlers[0].id, method="polynomial", max_work=1
        )
    with pytest.raises(RationalLawLimit, match="steps"):
        check_scalar_effect_law(
            module, equation, rational.id, method="rational", fuel=1
        )


def test_prior_binding_keeps_method_handler_and_result_separate(
    module: QiecModule,
) -> None:
    equation = _equation(module)
    linear, _, rational, square = module.handlers
    polynomial = check_scalar_effect_law(
        module, equation, linear.id, method="polynomial"
    )
    with pytest.raises(RationalLawUnsupported, match="evidence does not match"):
        check_scalar_effect_law(
            module, equation, linear.id, method="rational", prior=polynomial
        )
    same_rational = check_scalar_effect_law(
        module, equation, linear.id, method="rational"
    )
    assert same_rational.fingerprint != polynomial.fingerprint
    mixed_receipt = replace(polynomial, fingerprint=same_rational.fingerprint)
    with pytest.raises(RationalLawUnsupported, match="evidence does not match"):
        check_scalar_effect_law(
            module, equation, linear.id, method="rational", prior=mixed_receipt
        )
    with pytest.raises(PolynomialLawUnsupported, match="evidence does not match"):
        check_scalar_effect_law(
            module, equation, rational.id, method="polynomial", prior=polynomial
        )

    bad = check_scalar_effect_law(module, equation, square.id, method="rational")
    assert isinstance(bad.result, RationalLawDecision)
    forged = replace(bad, result=replace(bad.result, counterexample=None))
    assert (
        check_scalar_effect_law(
            module, equation, square.id, method="rational", prior=forged
        )
        == bad
    )


@pytest.fixture(scope="module")
def authored_compiler() -> Compiler:
    return Compiler(
        parse(_SOURCE + _AUTHORED_WRAPPERS + _AUTHORED_LAWS),
        module_name="authored-scalar-law",
    )


def test_authored_methods_bind_exact_evidence_to_the_named_handlers(
    authored_compiler: Compiler,
) -> None:
    plan = authored_compiler.effect_plan("multiply_one")
    handlers = {handler.id: handler.name for handler in plan.bundle.module.handlers}
    reports = {
        (item.obligation.equation.name, handlers[item.obligation.handler]): item
        for item in plan.laws
    }
    assert {name: report.status for name, report in reports.items()} == {
        ("linear_adds", "linear"): "checked",
        ("linear_adds", "polynomial_square"): "refuted",
        ("divide_adds", "rational"): "checked",
        ("divide_adds", "rational_square"): "refuted",
        ("divide_adds", "switch_scale"): "unresolved",
        ("pole", "rational"): "unresolved",
        ("out_of_fragment", "rational"): "unresolved",
        ("legacy", "linear"): "unresolved",
    }

    linear = reports["linear_adds", "linear"].decision
    assert isinstance(linear, ScalarEffectLawDecision)
    assert isinstance(linear.result, PolynomialLawDecision)
    expected = {(0, 1, 1): Fraction(1), (1, 0, 1): Fraction(1)}
    assert dict(linear.result.left) == dict(linear.result.right) == expected

    rational = reports["divide_adds", "rational"].decision
    assert isinstance(rational, ScalarEffectLawDecision)
    assert isinstance(rational.result, RationalLawDecision)
    assert rational.result.domain_polynomial == (((0, 0, 1), Fraction(1)),)
    assert rational.result.difference_numerator == ()

    for name, handler, method in (
        ("linear_adds", "polynomial_square", "polynomial"),
        ("divide_adds", "rational_square", "rational"),
    ):
        refuted = reports[name, handler].decision
        assert isinstance(refuted, ScalarEffectLawDecision)
        assert refuted.method == method
        witness = refuted.result.counterexample
        assert witness is not None
        a, b, scale = map(Fraction, witness.arguments)
        coefficient = scale if method == "polynomial" else 1 / scale
        assert a * b * scale != 0
        assert (witness.left, witness.right) == (
            coefficient * (a + b) ** 2,
            coefficient * (a * a + b * b),
        )
        assert witness.left != witness.right

    for key, method, reason in (
        (
            ("divide_adds", "switch_scale"),
            "rational",
            "branch comparisons must be constant",
        ),
        (("pole", "rational"), "rational", "equal rational law domains"),
        (
            ("out_of_fragment", "rational"),
            "polynomial",
            "division requires a nonzero constant divisor",
        ),
        (("legacy", "linear"), "finite", "finite"),
    ):
        report = reports[key]
        assert report.obligation.method == method
        assert report.reason and reason in report.reason

    base = reports["divide_adds", "rational"].obligation
    guarded = base.with_(
        equation=base.equation.with_(name="guarded_additivity"),
        guards=(
            Condition(
                name="claimed_nonzero", statement="The caller promises s is nonzero."
            ),
        ),
    )
    with_guard = authored_compiler.effect_plan("multiply_one", obligations=(guarded,))
    report = next(item for item in with_guard.laws if item.obligation == guarded)
    assert report.status == "unresolved"
    assert report.reason == "declared guard conditions remain unproved: claimed_nonzero"


def test_authored_scalar_law_limits_and_round_trip_leave_execution_unchanged(
    authored_compiler: Compiler,
) -> None:
    source = _SOURCE + _AUTHORED_WRAPPERS + _AUTHORED_LAWS
    emitted = module_to_source(parse(source))
    assert "method=polynomial" in emitted and "method=rational" in emitted
    assert module_to_source(parse(emitted)) == emitted
    plan = authored_compiler.effect_plan("multiply_one")
    rebuilt = Compiler(parse(emitted), module_name="authored-scalar-law")
    for original, renewed in zip(
        plan.laws, rebuilt.effect_plan("multiply_one").laws, strict=True
    ):
        assert original.obligation == renewed.obligation
        assert (original.status, original.reason) == (renewed.status, renewed.reason)
        if isinstance(original.decision, ScalarEffectLawDecision):
            assert isinstance(renewed.decision, ScalarEffectLawDecision)
            assert original.decision.result == renewed.decision.result
            assert original.decision.fingerprint != renewed.decision.fingerprint
    assert loads(dumps(plan.bundle)) == plan.bundle

    bounded = authored_compiler.effect_plan("multiply_one", max_work=1)
    certificates = {item.obligation for item in plan.laws if item.status == "checked"}
    assert len(certificates) == 2
    for item in bounded.laws:
        if item.obligation in certificates:
            assert item.status == "unresolved"
            assert item.reason and "work limit" in item.reason

    plain = Compiler(
        parse(_SOURCE + _AUTHORED_WRAPPERS), module_name="authored-scalar-law"
    ).effect_plan("multiply_one")
    assert dumps(plan.bundle.module) == dumps(plain.bundle.module)
    assert plan.discharge == bounded.discharge == plain.discharge
    assert plan.stages == bounded.stages == plain.stages
    assert plan.target_evidence("pyro") == plain.target_evidence("pyro")


def test_formal_authored_equality_keeps_native_requests_rounding_and_poles(
    authored_compiler: Compiler,
) -> None:
    module = authored_compiler.qiec_module
    assert module is not None
    operation = next(
        str(operation.id)
        for effect in module.effects
        for operation in effect.operations
        if operation.name == "transform"
    )
    for stem, expected in (("multiply", 8), ("divide", 2)):
        for suffix, count in (("one", 1), ("two", 2)):
            result = run_named(module, f"{stem}_{suffix}", (1, 3, 2))
            assert host_value(result.value) == expected
            requests = [
                event.detail["operation"]
                for event in result.trace
                if event.event == "operation.requested"
            ]
            assert requests == [operation] * count

    a, b, scale = 0.1, 0.2, 0.3
    left = host_value(run_named(module, "multiply_one", (a, b, scale)).value)
    right = host_value(run_named(module, "multiply_two", (a, b, scale)).value)
    assert left == scale * (a + b) and right == scale * a + scale * b
    assert left != right

    for name in ("divide_one", "divide_two"):
        with pytest.raises(ExecutionFailure, match="divides by zero"):
            run_named(module, name, (1, 1, 0))
    with pytest.raises(ExecutionFailure, match="divides by zero"):
        run_named(module, "divide_with_unused_pole", (1, 1, 2))
    assert host_value(run_named(module, "divide_two", (1, 1, 2)).value) == 1
