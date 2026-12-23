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
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError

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
effect_law linear_adds [instance=scaling, operations=[transform], left=combined, right=separate, handlers=[linear], method=polynomial]
effect_law divide_adds [instance=scaling, operations=[transform], left=combined, right=separate, handlers=[rational], method=rational]
"""

_SIDES = "instance=scaling, operations=[transform]"

# A listed handler that refutes its law: the law, and the method that refutes it.
_REFUTED = {
    "polynomial_square": (
        f"effect_law linear_adds [{_SIDES}, left=combined, right=separate, "
        "handlers=[polynomial_square], method=polynomial]",
        "polynomial",
    ),
    "rational_square": (
        f"effect_law divide_adds [{_SIDES}, left=combined, right=separate, "
        "handlers=[rational_square], method=rational]",
        "rational",
    ),
}

# A listed law its method cannot decide: the law, the method the obligation
# carries, and the reason the method gives.
_UNDECIDED = {
    "switch_scale": (
        f"effect_law divide_adds [{_SIDES}, left=combined, right=separate, "
        "handlers=[switch_scale], method=rational]",
        "rational",
        "branch comparisons must be constant",
    ),
    "pole": (
        f"effect_law pole [{_SIDES}, left=guarded, right=separate, "
        "handlers=[rational], method=rational]",
        "rational",
        "equal rational law domains",
    ),
    "out_of_fragment": (
        f"effect_law out_of_fragment [{_SIDES}, left=combined, right=separate, "
        "handlers=[rational], method=polynomial]",
        "polynomial",
        "division requires a nonzero constant divisor",
    ),
    "legacy": (
        f"effect_law legacy [{_SIDES}, left=combined, right=separate, "
        "handlers=[linear]]",
        "finite",
        "finite",
    ),
}


def _assumed(law: str) -> str:
    """The law with ``assumed`` added to its options.

    Parameters
    ----------
    law : str
        An ``effect_law`` declaration ending in its option block.

    Returns
    -------
    str
        The declaration marked as an axiom.
    """
    assert law.endswith("]")
    return law[:-1] + ", assumed]"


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
        ("divide_adds", "rational"): "checked",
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


@pytest.mark.parametrize("handler", sorted(_REFUTED))
def test_a_listed_handler_that_refutes_its_law_is_refused(
    handler: str, authored_compiler: Compiler
) -> None:
    law, method = _REFUTED[handler]
    for source in (law, _assumed(law)):
        with pytest.raises(QiecDiagnosticError) as raised:
            _ = Compiler(
                parse(_SOURCE + _AUTHORED_WRAPPERS + source),
                module_name="authored-scalar-law",
            ).qiec_module
        assert raised.value.code == "qiec-effect-law"
        assert f"is refuted by the listed handler `{handler}`" in raised.value.message

    # The counterexample the refusal rests on is the method's own.
    plan = authored_compiler.effect_plan("multiply_one")
    handlers = {item.name: item.id for item in plan.bundle.module.handlers}
    checked = {item.obligation.method: item.obligation for item in plan.laws}
    requested = checked[method].with_(handler=handlers[handler])
    refuted = next(
        item.decision
        for item in authored_compiler.effect_plan(
            "multiply_one", obligations=(requested,)
        ).laws
        if item.obligation == requested
    )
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


@pytest.mark.parametrize("name", sorted(_UNDECIDED))
def test_a_listed_law_its_method_cannot_decide_is_refused_unless_assumed(
    name: str,
) -> None:
    law, method, reason = _UNDECIDED[name]
    with pytest.raises(QiecDiagnosticError) as raised:
        _ = Compiler(
            parse(_SOURCE + _AUTHORED_WRAPPERS + law),
            module_name="authored-scalar-law",
        ).qiec_module
    assert raised.value.code == "qiec-effect-law"
    message = raised.value.message
    assert "cannot be decided for the listed handler" in message
    assert reason in message
    assert "adding `assumed` to its options" in message

    marked = Compiler(
        parse(_SOURCE + _AUTHORED_WRAPPERS + _assumed(law)),
        module_name="authored-scalar-law",
    )
    (report,) = marked.effect_plan("multiply_one").laws
    assert report.status == "unresolved"
    assert report.obligation.method == method
    assert report.reason is not None
    assert report.reason.startswith("assumed by its declaration: ")
    assert reason in report.reason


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

    # A law the source states was decided when the module compiled; a work
    # limit bounds the obligations a plan is asked for besides.
    certificates = tuple(item.obligation for item in plan.laws)
    assert all(item.status == "checked" for item in plan.laws)
    assert len(certificates) == 2
    requested = tuple(
        item.with_(equation=item.equation.with_(name=f"bounded_{index}"))
        for index, item in enumerate(certificates)
    )
    bounded = authored_compiler.effect_plan(
        "multiply_one", obligations=requested, max_work=1
    )
    by_obligation = {item.obligation: item for item in bounded.laws}
    for item in plan.laws:
        assert by_obligation[item.obligation].status == "checked"
    for obligation in requested:
        report = by_obligation[obligation]
        assert report.status == "unresolved"
        assert report.reason and "work limit" in report.reason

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
