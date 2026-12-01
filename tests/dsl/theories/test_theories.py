"""Theories, views, and models: what they compose to and what they refuse.

Each refusal test names the culprit the checker must report: the equation
and its image for a broken view, both sources for a name clash, and the
model with no expansion for a non-conservative extension declared
conservative.
"""

from __future__ import annotations

from pathlib import Path

import panproto
import pytest

from quivers.cli.check import check_file

from quivers.dsl import CompileError, loads, parse
from quivers.dsl.emit import module_to_source
from quivers.dsl.theories import MemberKind, TheoryLayer, TheoryValue
from quivers.gat import BoolValue
from quivers.qiec.content_hash import module_hashes

from tests.dsl.theories._sources import (
    BOOLEAN_COMPUTATIONS,
    BOOLEANS,
    CARRIER,
    LEFT_ZERO,
    MONOID,
    SEMIRING,
)


def _layer(source: str, modules: dict[str, str] | None = None) -> TheoryLayer:
    program = loads(source, modules=modules)
    layer = program.theory_layer
    assert isinstance(layer, TheoryLayer)
    return layer


def _refusal(source: str, modules: dict[str, str] | None = None) -> CompileError:
    with pytest.raises(CompileError) as caught:
        loads(source, modules=modules)
    return caught.value


def _origin(value: TheoryValue, kind: MemberKind, name: str) -> str:
    member = value.member(kind, name)
    assert member is not None
    return member.origin


def _local_names(layer: TheoryLayer, theory: str, *kinds: str) -> list[str]:
    return [m.local for m in layer.theories[theory].members if m.kind in kinds]


# ---------------------------------------------------------------------------
# presentations and colimits
# ---------------------------------------------------------------------------


def test_a_theory_declares_its_sorts_operations_and_laws() -> None:
    layer = _layer(MONOID)
    monoid = layer.theories["Monoid"]
    assert _local_names(layer, "Monoid", "sort") == ["S"]
    assert _local_names(layer, "Monoid", "op") == ["unit", "mul"]
    assert _local_names(layer, "Monoid", "eq") == ["left_unit", "right_unit", "assoc"]
    assert _origin(monoid, "sort", "S") == "Carrier"
    assert _origin(monoid, "op", "mul") == "Monoid"
    assert monoid.closure == ("Carrier",)
    assert [p.name for p in monoid.parameters] == ["C"]


def test_a_sum_over_a_shared_theory_identifies_exactly_its_symbols() -> None:
    layer = _layer(SEMIRING)
    semiring = layer.theories["Semiring"]
    sorts = [m.name for m in semiring.members if m.kind == "sort"]
    ops = sorted(m.name for m in semiring.members if m.kind == "op")
    assert sorts == ["S"]
    assert ops == ["one", "plus", "times", "zero"]
    origins = {m.name: m.origin for m in semiring.members if m.kind in ("sort", "op")}
    assert origins["S"] == "Carrier"
    assert origins["plus"] == "Monoid renaming (unit => zero, mul => plus)"
    assert origins["times"] == "Monoid renaming (unit => one, mul => times)"
    laws = sorted(m.local for m in semiring.members if m.kind == "eq")
    assert laws.count("assoc") == 2
    assert len(laws) == 11
    composition = semiring.composition
    assert composition is not None
    assert composition.report.status == "passed"


def test_the_colimit_agrees_with_the_hand_written_flat_presentation() -> None:
    layer = _layer(SEMIRING)
    builder = panproto.TheoryBuilder("FlatSemiring")
    builder.sort("S")
    for op, inputs in (
        ("zero", []),
        ("one", []),
        ("plus", ["S", "S"]),
        ("times", ["S", "S"]),
    ):
        builder.op(op, inputs, "S", input_names=[f"x{i}" for i in range(len(inputs))])
    laws = {
        "a": ("plus(zero(), x)", "x"),
        "b": ("plus(x, zero())", "x"),
        "c": ("plus(plus(x, y), z)", "plus(x, plus(y, z))"),
        "d": ("times(one(), x)", "x"),
        "e": ("times(x, one())", "x"),
        "f": ("times(times(x, y), z)", "times(x, times(y, z))"),
        "g": ("plus(x, y)", "plus(y, x)"),
        "h": ("times(x, plus(y, z))", "plus(times(x, y), times(x, z))"),
        "i": ("times(plus(x, y), z)", "plus(times(x, z), times(y, z))"),
        "j": ("times(zero(), x)", "zero()"),
        "k": ("times(x, zero())", "zero()"),
    }
    for name, (lhs, rhs) in laws.items():
        builder.eq(name, lhs, rhs)
    flat = builder.build()
    composed = layer.theories["Semiring"].theory
    assert panproto.hash_theory_content(composed) == panproto.hash_theory_content(flat)


def test_a_clash_of_independent_declarations_names_both_sources() -> None:
    error = _refusal(
        "theory Left\n  sorts S\n\ntheory Right\n  sorts S\n\ntheory Both = Left + Right\n"
    )
    assert "the sort 'S' is declared by both" in str(error)
    assert "Left (line 2)" in str(error)
    assert "Right (line 5)" in str(error)
    assert error.line == 7


def test_two_copies_of_one_theory_clash_on_what_they_do_not_rename() -> None:
    error = _refusal(
        MONOID
        + "\ntheory Twice = Monoid + (Monoid renaming (unit => zero)) over Carrier\n"
    )
    assert "the operation 'mul' is declared by both" in str(error)
    assert "Monoid (line" in str(error)
    assert "Monoid renaming (unit => zero)" in str(error)


def test_an_undeclared_shared_theory_is_refused() -> None:
    error = _refusal(SEMIRING + "\ntheory Unshared = Additive + Multiplicative\n")
    assert "both include 'Carrier'" in str(error)
    assert "write `over Carrier`" in str(error)


def test_a_declared_shared_theory_must_be_included_by_two_summands() -> None:
    error = _refusal(
        SEMIRING
        + "\ntheory Other\n  sorts T\n\ntheory Odd = Additive + Other over Carrier\n"
    )
    assert "'Carrier' is declared shared, but only 'Additive' includes it" in str(error)


def test_a_diamond_of_includes_shares_the_common_theory_by_origin() -> None:
    layer = _layer(
        CARRIER
        + "\ntheory Pointed\n  include Carrier\n  operations\n    point : -> S\n"
        + "\ntheory Doubled\n  include Carrier\n  operations\n    twice : S -> S\n"
        + "\ntheory Both\n  include Pointed\n  include Doubled\n"
    )
    both = layer.theories["Both"]
    assert [m.name for m in both.members if m.kind == "sort"] == ["S"]
    assert both.closure == ("Carrier", "Pointed", "Doubled")


def test_an_ill_sorted_law_is_refused_at_the_law() -> None:
    error = _refusal(
        CARRIER
        + "\ntheory Two\n  include Carrier\n  sorts T\n  operations\n    f : S -> T\n"
        + "  equations\n    bad : f(x) = x\n"
    )
    assert "theory 'Two', law 'bad'" in str(error)
    assert "x has sort 'S' where 'T' is required" in str(error)
    assert error.line == 10


def test_an_operation_over_an_unknown_sort_is_refused() -> None:
    error = _refusal("theory T\n  operations\n    f : U -> U\n")
    assert "'U' is not a sort of the theory" in str(error)
    assert (error.line, error.col) == (3, 4)


def test_a_reference_to_an_undeclared_theory_is_refused() -> None:
    error = _refusal("theory T\n  include Nowhere\n")
    assert "'Nowhere' is not a theory declared before this point" in str(error)


def test_rules_are_checked_for_confluence_and_termination() -> None:
    source = (
        CARRIER
        + "\ntheory Rewriting\n  include Carrier\n  operations\n    e : -> S\n"
        + "    f : S, S -> S\n  equations\n    drop_unit : f(e, x) ~> x\n"
    )
    layer = _layer(source)
    assert layer.theories["Rewriting"].rules.termination == "established"
    looping = (
        CARRIER
        + "\ntheory Looping\n  include Carrier\n  operations\n    g : S -> S\n"
        + "  equations\n    grow : g(x) ~> g(g(x))\n"
    )
    error = _refusal(looping)
    assert "termination of the rule 'grow'" in str(error)
    assert "assume terminating" in str(error)
    assumed = _layer(looping + "    assume terminating\n")
    assert assumed.theories["Looping"].rules.termination == "assumed"


# ---------------------------------------------------------------------------
# renaming, hiding, instantiation
# ---------------------------------------------------------------------------


def test_a_renaming_is_a_copy_whose_unrenamed_includes_keep_their_origin() -> None:
    layer = _layer(SEMIRING)
    additive = layer.theories["Monoid renaming (unit => zero, mul => plus)"]
    assert additive.includes == ("Carrier",)
    assert sorted(_local_names(layer, additive.name, "op")) == ["plus", "zero"]
    assert _origin(additive, "sort", "S") == "Carrier"


def test_a_renaming_of_an_unknown_symbol_is_refused() -> None:
    error = _refusal(MONOID + "\ntheory Bad = Monoid renaming (div => times)\n")
    assert "'div' is not a sort or operation of theory 'Monoid'" in str(error)


def test_a_renaming_onto_a_taken_name_is_refused() -> None:
    error = _refusal(MONOID + "\ntheory Bad = Monoid renaming (unit => mul)\n")
    assert "gives two symbols of theory 'Monoid' the name 'mul'" in str(error)


def test_hiding_drops_the_laws_of_hidden_symbols_and_is_classified() -> None:
    layer = _layer(SEMIRING + "\ntheory Additively = Semiring hiding (times)\n")
    visible = layer.theories["Semiring hiding (times)"]
    assert sorted(m.name for m in visible.members if m.kind == "op") == [
        "one",
        "plus",
        "zero",
    ]
    laws = sorted(m.local for m in visible.members if m.kind == "eq")
    assert laws == ["assoc", "left_unit", "plus_comm", "right_unit"]
    record = next(
        e for e in layer.extensions if e.included == "Semiring hiding (times)"
    )
    assert record.theory == "Semiring"
    assert record.classification == "undetermined"


def test_a_generic_theory_is_instantiated_by_pushout_along_a_fitting_view() -> None:
    layer = _layer(
        MONOID
        + "\ntheory Bit\n  sorts B\n\nview bit : Carrier -> Bit\n  S => B\n"
        + "\ntheory BitMonoid = Monoid[C := Bit via bit]\n"
    )
    instance = layer.theories["Monoid[C := Bit via bit]"]
    assert [m.name for m in instance.members if m.kind == "sort"] == ["B"]
    assert _origin(instance, "sort", "B") == "Bit"
    assert instance.includes == ("Bit",)
    ops = {m.name: m.origin for m in instance.members if m.kind == "op"}
    assert ops == {"unit": instance.name, "mul": instance.name}
    assert sorted(m.local for m in instance.members if m.kind == "eq") == [
        "assoc",
        "left_unit",
        "right_unit",
    ]
    assert instance.parameters == ()


def test_an_instantiation_without_a_view_needs_an_including_theory() -> None:
    error = _refusal(
        MONOID + "\ntheory Bit\n  sorts B\n\ntheory Bad = Monoid[C := Bit]\n"
    )
    assert "'Bit' does not include 'Carrier'" in str(error)
    layer = _layer(
        MONOID
        + "\ntheory Named\n  include Carrier\n  operations\n    origin : -> S\n"
        + "\ntheory Good = Monoid[C := Named]\n"
    )
    good = layer.theories["Monoid[C := Named]"]
    assert _origin(good, "sort", "S") == "Carrier"
    assert good.includes == ("Named",)


def test_an_instantiation_must_give_every_parameter() -> None:
    error = _refusal(MONOID + "\ntheory Bad = Monoid[D := Carrier]\n")
    assert "without its parameter(s) 'C'" in str(error)


# ---------------------------------------------------------------------------
# views
# ---------------------------------------------------------------------------


def test_a_view_discharges_its_obligations_and_checks_them_in_models() -> None:
    layer = _layer(
        BOOLEANS
        + "\nview additive : Monoid -> Semiring\n  unit => zero\n  mul => plus\n"
    )
    view = layer.views["additive"]
    statuses = {o.equation.local: (o.status, o.checked_in) for o in view.obligations}
    assert statuses == {
        "left_unit": ("established", ("Booleans",)),
        "right_unit": ("established", ("Booleans",)),
        "assoc": ("established", ("Booleans",)),
    }
    assert view.morphism.sort_map == {"S": "S"}
    assert all(o.witness is not None for o in view.obligations)


def test_a_view_that_breaks_an_equation_shows_the_equation_and_its_image() -> None:
    error = _refusal(
        BOOLEANS
        + "\nview broken : Monoid -> Semiring\n  unit => one\n  mul(x, y) => plus(x, y)\n"
    )
    assert "view 'broken' breaks the equation" in str(error)
    assert "(mul(unit(), x) = x)" in str(error) or "(mul(x, unit()) = x)" in str(error)
    assert "plus(one(), x) = x" in str(error) or "plus(x, one()) = x" in str(error)
    assert "fails in model 'Booleans' of 'Semiring' at x = false" in str(error)
    assert "the left side is true and the right side is false" in str(error)


def test_a_view_that_does_not_establish_an_equation_must_assume_it() -> None:
    broken = (
        SEMIRING
        + "\nview broken : Monoid -> Semiring\n  unit => one\n  mul(x, y) => plus(x, y)\n"
    )
    error = _refusal(broken)
    assert "view 'broken' does not establish the equation" in str(error)
    assert "its image plus(one(), x) = x" in str(error) or "plus(x, one())" in str(
        error
    )
    assert "write `assume" in str(error)
    layer = _layer(broken + "  assume left_unit, right_unit\n")
    statuses = {o.equation.local: o.status for o in layer.views["broken"].obligations}
    assert statuses == {
        "left_unit": "assumed",
        "right_unit": "assumed",
        "assoc": "established",
    }


def test_a_view_may_not_assume_what_the_checker_establishes() -> None:
    error = _refusal(
        SEMIRING
        + "\nview additive : Monoid -> Semiring\n  unit => zero\n  mul => plus\n"
        + "  assume assoc\n"
    )
    assert "assumes the equation 'assoc', which the checker establishes" in str(error)


def test_a_view_maps_every_symbol_without_an_identity_of_origin() -> None:
    error = _refusal(
        SEMIRING + "\ntheory Other\n  sorts T\n\nview stray : Carrier -> Other\n"
    )
    assert "does not map the sort 'S' of 'Carrier'" in str(error)
    assert "write `S => ...`" in str(error)


def test_a_derived_term_is_sort_checked_at_its_mapping() -> None:
    error = _refusal(
        CARRIER
        + "\ntheory Two\n  include Carrier\n  sorts T\n  operations\n    f : S -> T\n"
        + "    g : S -> S\n"
        + "\nview bad : Two -> Two\n  g(x) => f(x)\n"
    )
    assert "view 'bad', mapping of 'g'" in str(error)
    assert "f(x) has sort 'T' where 'S' is required" in str(error)
    assert error.line == 12


# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------


def test_a_model_is_built_from_computations_and_checked_against_every_law() -> None:
    layer = _layer(BOOLEANS)
    model = layer.models["Booleans"].model
    assert model.carrier("S") == (BoolValue(value=False), BoolValue(value=True))
    assert model.lookup("plus", (BoolValue(value=True), BoolValue(value=False))) == (
        BoolValue(value=True)
    )
    assert model.lookup("times", (BoolValue(value=True), BoolValue(value=False))) == (
        BoolValue(value=False)
    )


def test_a_model_that_violates_a_law_is_refused_with_the_assignment() -> None:
    source = BOOLEANS.replace("  plus = bool_or\n", "  plus = bool_and\n").replace(
        "  times = bool_and\n", "  times = bool_or\n"
    )
    error = _refusal(source)
    assert "model 'Booleans' of 'Semiring' violates the law" in str(error)
    assert "the left side is" in str(error)


def test_a_model_must_interpret_every_symbol_by_a_fitting_computation() -> None:
    missing = BOOLEANS.replace("  times = bool_and\n", "")
    assert "does not interpret the operation 'times'" in str(_refusal(missing))
    wrong = BOOLEANS.replace("  zero = bool_false\n", "  zero = bool_or\n")
    assert "does not have the signature of operation 'zero'" in str(_refusal(wrong))


def test_a_model_carrier_must_be_finite() -> None:
    error = _refusal(
        MONOID
        + "\ndefine zero_int() : Int !{} =\n    return 0\n"
        + "\ndefine add_int(a : Int, b : Int) : Int !{} =\n    return a + b\n"
        + "\nmodel Integers of Monoid\n  S = Int\n  unit = zero_int\n  mul = add_int\n"
    )
    assert "sort 'S' is interpreted by 'Int', which is not a finite carrier" in str(
        error
    )


def test_a_reduct_along_a_view_interprets_the_domain_by_the_images() -> None:
    layer = _layer(
        BOOLEANS
        + "\nview multiplicative : Monoid -> Semiring\n  unit => one\n  mul => times\n"
        + "\nmodel Conjunction = reduct Booleans along multiplicative\n"
    )
    model = layer.models["Conjunction"]
    assert model.theory == "Monoid"
    assert model.construction == "reduct"
    assert model.model.lookup("unit", ()) == BoolValue(value=True)
    assert model.model.lookup(
        "mul", (BoolValue(value=True), BoolValue(value=False))
    ) == (BoolValue(value=False))


def test_a_free_extension_along_an_inclusion_keeps_a_conservative_base() -> None:
    layer = _layer(
        MONOID
        + LEFT_ZERO
        + "\ntheory Tagged\n  include Monoid\n  sorts Tag\n  operations\n"
        + "    tag : S -> Tag\n"
        + "\nview into_tagged : Monoid -> Tagged\n"
        + "\nmodel FreeTagged = free LeftZero along into_tagged\n"
    )
    model = layer.models["FreeTagged"]
    assert model.theory == "Tagged"
    assert len(model.model.carrier("S")) == 3
    assert len(model.model.carrier("Tag")) == 3
    images = {(p.sort, p.image.model_dump_json()) for p in model.unit}
    assert len(images) == 3


# ---------------------------------------------------------------------------
# extension classification
# ---------------------------------------------------------------------------


def test_a_non_conservative_extension_declared_conservative_is_refused() -> None:
    error = _refusal(
        MONOID
        + LEFT_ZERO
        + "\ntheory Commutative\n  include Monoid [conservative]\n  equations\n"
        + "    comm : mul(x, y) = mul(y, x)\n"
    )
    assert (
        "theory 'Commutative' is declared a conservative extension of 'Monoid', "
        "but it is not" in str(error)
    )
    assert "model 'LeftZero' of 'Monoid' has no expansion" in str(error)
    assert "identify its elements A and B of sort 'S'" in str(error)
    assert error.line > 0


def test_an_extension_by_new_sorts_is_established_conservative() -> None:
    layer = _layer(
        MONOID
        + "\ntheory Tagged\n  include Monoid [conservative]\n  sorts Tag\n"
        + "  operations\n    tag : S -> Tag\n  equations\n"
        + "    tag_comm : tag(mul(x, y)) = tag(mul(y, x))\n"
    )
    record = next(e for e in layer.extensions if e.theory == "Tagged")
    assert record.classification == "conservative"
    assert record.declared == "conservative"
    assert record.status == "established"


def test_an_explicit_definition_is_established_definitional() -> None:
    layer = _layer(
        MONOID
        + "\ntheory Squares\n  include Monoid [definitional]\n  operations\n"
        + "    square : S -> S\n  equations\n    square_def : square(x) = mul(x, x)\n"
    )
    record = next(e for e in layer.extensions if e.theory == "Squares")
    assert record.classification == "definitional"
    assert record.status == "established"


def test_a_declared_classification_the_checker_cannot_establish_must_be_assumed() -> (
    None
):
    source = (
        MONOID
        + "\ntheory Commutative\n  include Monoid [conservative]\n  equations\n"
        + "    comm : mul(x, y) = mul(y, x)\n"
    )
    error = _refusal(source)
    assert "the checker does not establish it" in str(error)
    assert "`[conservative, assumed]`" in str(error)
    layer = _layer(source.replace("[conservative]", "[conservative, assumed]"))
    record = next(e for e in layer.extensions if e.theory == "Commutative")
    assert record.classification == "undetermined"
    assert record.status == "assumed"


def test_a_definitional_claim_on_a_new_sort_is_not_established() -> None:
    error = _refusal(
        MONOID
        + "\ntheory Tagged\n  include Monoid [definitional]\n  sorts Tag\n"
        + "  operations\n    tag : S -> Tag\n"
    )
    assert "declared a definitional extension" in str(error)
    assert "does not establish it" in str(error)


def test_inclusion_options_are_checked() -> None:
    error = _refusal(MONOID + "\ntheory T\n  include Monoid [persistent]\n")
    assert "'persistent' is not an inclusion option" in str(error)
    error = _refusal(MONOID + "\ntheory T\n  include Monoid [assumed]\n")
    assert "`assumed` qualifies a declared classification" in str(error)


# ---------------------------------------------------------------------------
# modules, emission, identifiers
# ---------------------------------------------------------------------------


def test_a_theory_imported_from_another_module_keeps_its_origin() -> None:
    library = (
        "export theory Carrier\n  sorts S\n\n"
        "export theory Monoid\n  include Carrier\n  operations\n    unit : -> S\n"
        "    mul : S, S -> S\n  equations\n    assoc : mul(mul(x, y), z) = mul(x, mul(y, z))\n"
    )
    layer = _layer(
        "import algebra.monoid as M\n\ntheory Commutative\n  include M.Monoid\n"
        "  equations\n    comm : mul(x, y) = mul(y, x)\n",
        modules={"algebra.monoid": library},
    )
    commutative = layer.theories["Commutative"]
    assert commutative.includes == ("algebra.monoid:Monoid",)
    assert _origin(commutative, "op", "mul") == "algebra.monoid:Monoid"


def test_theory_declarations_emit_back_to_source_that_parses_identically() -> None:
    source = SEMIRING + (
        "\ntheory Hidden = Semiring hiding (times)\n"
        "\nview additive : Monoid -> Semiring\n  unit => zero\n  mul(x, y) => plus(y, x)\n"
        "  assume assoc\n"
        "\nmodel M = reduct N along additive\n"
        "\nmodel N of Semiring\n  S = Bool\n"
    )
    emitted = module_to_source(parse(source))
    assert module_to_source(parse(emitted)) == emitted
    assert [type(s).__name__ for s in parse(emitted).statements] == [
        type(s).__name__ for s in parse(source).statements
    ]
    assert "mul(x, y) => plus(y, x)" in emitted
    assert "theory Semiring hiding (times)" not in emitted
    assert "theory Hidden = Semiring hiding (times)" in emitted


def test_model_view_and_theory_remain_names_outside_declarations() -> None:
    program = loads(
        BOOLEAN_COMPUTATIONS
        + "\ndefine model(a : Bool) : Bool !{} =\n    return a\n"
        + "\ndefine view(a : Bool) : Bool !{} =\n    let b <- model(a)\n    return b\n"
    )
    layer = program.theory_layer
    assert isinstance(layer, TheoryLayer)
    assert layer.declarations == ()


def test_theories_views_and_models_are_declarations_of_the_checked_core() -> None:
    source = (
        BOOLEANS
        + "\nview additive : Monoid -> Semiring\n  unit => zero\n  mul => plus\n"
    )
    program = loads(source)
    checked = program.qiec
    assert checked is not None
    kinds = {(s.kind, s.name) for s in checked.structures}
    assert {("theory", "Monoid"), ("view", "additive"), ("model", "Booleans")} <= kinds
    hashes = module_hashes(checked)
    reformatted = loads(
        source.replace(
            "left_unit : mul(unit, x) = x", "left_unit :   mul(unit,x)   = x"
        )
    )
    assert reformatted.qiec is not None
    assert module_hashes(reformatted.qiec).declaration(
        "theory", "Monoid"
    ) == hashes.declaration("theory", "Monoid")
    changed_law = loads(
        source.replace("left_unit : mul(unit, x) = x", "left_unit : mul(x, unit) = x")
    )
    assert changed_law.qiec is not None
    assert module_hashes(changed_law.qiec).declaration(
        "theory", "Monoid"
    ) != hashes.declaration("theory", "Monoid")


def test_two_laws_stating_one_equation_are_one_law_of_the_colimit() -> None:
    layer = _layer(
        MONOID
        + "\ntheory Restated\n  include Monoid\n  equations\n"
        + "    again : mul(mul(u, v), w) = mul(u, mul(v, w))\n"
    )
    restated = layer.theories["Restated"]
    laws = {m.local: m.name for m in restated.members if m.kind == "eq"}
    assert laws["again"] == laws["assoc"]
    assert len(restated.theory.eqs) == 3


def test_qvr_check_reports_a_broken_view_at_its_declaration(tmp_path: Path) -> None:
    source = (
        SEMIRING
        + "\nview broken : Monoid -> Semiring\n  unit => one\n  mul(x, y) => plus(x, y)\n"
    )
    path = tmp_path / "semiring.qvr"
    path.write_text(source, encoding="utf-8")
    diagnostics = check_file(path)
    errors = [d for d in diagnostics if d.severity == "error"]
    assert len(errors) == 1
    assert "view 'broken' does not establish the equation" in errors[0].message
    assert (
        errors[0].line
        == source.splitlines().index("view broken : Monoid -> Semiring") + 1
    )
    assert check_file(tmp_path / "semiring.qvr") == diagnostics
    path.write_text(SEMIRING, encoding="utf-8")
    assert [d for d in check_file(path) if d.severity == "error"] == []
