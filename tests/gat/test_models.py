"""Finite models: verification, reducts, free extensions, and refusals."""

from __future__ import annotations

import panproto
import pytest

from quivers.gat import (
    ConstructorValue,
    IntValue,
    ModelRefused,
    MorphismRecord,
    pi_model,
    reduct_model,
    sigma_model,
    verify_model,
)
from tests.gat._theories import finite_model, monoid, semiring


def test_addition_mod_three_is_a_monoid() -> None:
    model = finite_model(
        "Monoid", "M", range(3), {"mul": lambda a, b: (a + b) % 3}, {"e": 0}
    )
    result = verify_model(model, monoid())
    assert result.status == "passed"
    assert result.violations == ()


def test_subtraction_mod_three_fails_with_counterexamples() -> None:
    model = finite_model(
        "Monoid", "M", range(3), {"mul": lambda a, b: (a - b) % 3}, {"e": 0}
    )
    result = verify_model(model, monoid())
    assert result.status == "failed"
    violated = {v.equation for v in result.violations}
    assert violated == {"associativity", "left_identity"}
    for violation in result.violations:
        assert violation.lhs_value != violation.rhs_value


def test_the_boolean_semiring_satisfies_every_law() -> None:
    model = finite_model(
        "Semiring",
        "S",
        range(2),
        {"add": lambda a, b: a | b, "mul": lambda a, b: a & b},
        {"zero": 0, "one": 1},
    )
    assert verify_model(model, semiring()).status == "passed"


def test_a_structure_violating_distributivity_is_refuted_by_a_counterexample() -> None:
    """Max and addition mod three: distributivity fails, checked by hand."""

    def add(a: int, b: int) -> int:
        return max(a, b)

    def mul(a: int, b: int) -> int:
        return (a + b) % 3

    model = finite_model(
        "Semiring", "S", range(3), {"add": add, "mul": mul}, {"zero": 0, "one": 0}
    )
    result = verify_model(model, semiring())
    assert result.status == "failed"
    distributivity = [
        v for v in result.violations if v.equation == "left_distributivity"
    ]
    assert distributivity
    for violation in distributivity:
        env = {entry.key: entry.value for entry in violation.assignment}
        x, y, z = (env[name] for name in ("x", "y", "z"))
        assert (
            isinstance(x, IntValue)
            and isinstance(y, IntValue)
            and isinstance(z, IntValue)
        )
        lhs = mul(x.value, add(y.value, z.value))
        rhs = add(mul(x.value, y.value), mul(x.value, z.value))
        assert lhs != rhs
        assert violation.lhs_value == IntValue(value=lhs)
        assert violation.rhs_value == IntValue(value=rhs)


def test_the_reduct_along_the_additive_view_is_the_additive_monoid() -> None:
    semiring_model = finite_model(
        "Semiring",
        "S",
        range(2),
        {"add": lambda a, b: a | b, "mul": lambda a, b: a & b},
        {"zero": 0, "one": 1},
    )
    view = MorphismRecord(
        name="additive",
        domain="Monoid",
        codomain="Semiring",
        sort_map={"M": "S"},
        op_renames={"mul": "add", "e": "zero"},
    )
    reduct = reduct_model(view, monoid(), semiring_model)
    assert reduct.theory == "Monoid"
    assert reduct.carrier("M") == (IntValue(value=0), IntValue(value=1))
    assert reduct.lookup("mul", (IntValue(value=1), IntValue(value=0))) == IntValue(
        value=1
    )
    assert reduct.lookup("e", ()) == IntValue(value=0)
    assert verify_model(reduct, monoid()).status == "passed"


def test_the_reduct_evaluates_a_derived_term() -> None:
    domain = (
        panproto.TheoryBuilder("Doubling")
        .sort("M")
        .op("twice", ["M"], "M", input_names=["x"])
        .build()
    )
    model = finite_model(
        "Monoid", "M", range(3), {"mul": lambda a, b: (a + b) % 3}, {"e": 0}
    )
    view = MorphismRecord(
        name="doubling",
        domain="Doubling",
        codomain="Monoid",
        sort_map={"M": "M"},
        derived_terms={"twice": "mul(x, x)"},
    )
    reduct = reduct_model(view, domain, model)
    assert [reduct.lookup("twice", (IntValue(value=v),)) for v in range(3)] == [
        IntValue(value=0),
        IntValue(value=2),
        IntValue(value=1),
    ]


def _semilattice() -> panproto.Theory:
    return (
        panproto.TheoryBuilder("Semilattice")
        .sort("M")
        .op("mul", ["M", "M"], "M", input_names=["a", "b"])
        .op("e", [], "M")
        .eq("associativity", "mul(mul(x, y), z)", "mul(x, mul(y, z))")
        .eq("commutativity", "mul(x, y)", "mul(y, x)")
        .eq("idempotence", "mul(x, x)", "x")
        .eq("left_identity", "mul(e(), x)", "x")
        .build()
    )


def _carrier_only() -> tuple[panproto.Theory, MorphismRecord]:
    theory = panproto.TheoryBuilder("Carrier").sort("M").build()
    inclusion = MorphismRecord(
        name="incl", domain="Carrier", codomain="Semilattice", sort_map={"M": "M"}
    )
    return theory, inclusion


def test_the_free_semilattice_on_one_generator_has_two_elements() -> None:
    domain, inclusion = _carrier_only()
    generators = finite_model("Carrier", "M", [7], {}, {})
    extension = sigma_model(inclusion, domain, _semilattice(), generators)
    carrier = extension.model.carrier("M")
    assert len(carrier) == 2
    (unit,) = extension.unit
    assert unit.sort == "M"
    assert unit.element == IntValue(value=7)
    assert unit.image == ConstructorValue(tag="η[M]", args=(IntValue(value=7),))
    assert unit.image in carrier
    assert verify_model(extension.model, _semilattice()).status == "passed"


def test_the_free_monoid_on_one_generator_exhausts_the_budget() -> None:
    domain, _ = _carrier_only()
    inclusion = MorphismRecord(
        name="incl", domain="Carrier", codomain="Monoid", sort_map={"M": "M"}
    )
    generators = finite_model("Carrier", "M", [7], {}, {})
    with pytest.raises(ModelRefused) as caught:
        sigma_model(inclusion, domain, monoid(), generators, max_elements=50)
    assert caught.value.reason == "model_budget_exhausted"


def test_pi_refuses_a_binary_operation() -> None:
    domain, _ = _carrier_only()
    inclusion = MorphismRecord(
        name="incl", domain="Carrier", codomain="Monoid", sort_map={"M": "M"}
    )
    generators = finite_model("Carrier", "M", [7], {}, {})
    with pytest.raises(ModelRefused) as caught:
        pi_model(inclusion, domain, monoid(), generators)
    assert caught.value.reason == "model_construction_unsupported"
    assert "mul" in caught.value.message


def test_pi_along_an_involution_is_the_function_space_of_the_orbit() -> None:
    """With ``f(f(x)) = x``, the representable has two elements, so Π M has |M|²."""
    domain = panproto.TheoryBuilder("Bare").sort("A").build()
    codomain = (
        panproto.TheoryBuilder("Involution")
        .sort("A")
        .op("f", ["A"], "A", input_names=["x"])
        .eq("involutive", "f(f(x))", "x")
        .build()
    )
    inclusion = MorphismRecord(
        name="incl", domain="Bare", codomain="Involution", sort_map={"A": "A"}
    )
    model = finite_model("Bare", "A", range(2), {}, {})
    extension = pi_model(inclusion, domain, codomain, model)
    assert len(extension.carrier("A")) == 4
    assert verify_model(extension, codomain).status == "passed"
