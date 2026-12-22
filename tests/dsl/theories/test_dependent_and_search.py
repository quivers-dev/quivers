"""Dependent sorts, the bounded model search, and the one-call instance checks.

Dependent sorts reach panproto's signatures, colimits, renamings, and views;
a model of a dependent theory is refused, naming the panproto capabilities
it needs. The search refutes a non-conservative extension with no declared
model, honors its bound exactly, and never records an unrefuted extension
as conservative.
"""

from __future__ import annotations

import pytest

from quivers.dsl import CompileError, loads, parse
from quivers.dsl.ast_nodes import TheoryDecl
from quivers.dsl.emit import module_to_source
from quivers.dsl.theories import (
    TheoryError,
    TheoryLayer,
    check_instance,
    check_instance_view,
    signature_theory,
    sort_parameters,
)
from quivers.dsl.theories.search import search_refutation
from quivers.qiec.types import BOOL

from tests.dsl.theories._sources import BOOLEAN_COMPUTATIONS, MONOID

CATEGORY = """\
theory Graph
  sorts Ob, Hom(a b : Ob)

theory Category
  include Graph
  operations
    id : (a : Ob) -> Hom(a, a)
    comp : {a b c : Ob}, (f : Hom(a, b)), (g : Hom(b, c)) -> Hom(a, c)
  equations
    assoc : comp(comp(f, g), h) = comp(f, comp(g, h))
"""


def _layer(source: str) -> TheoryLayer:
    layer = loads(source).theory_layer
    assert isinstance(layer, TheoryLayer)
    return layer


def _refusal(source: str) -> CompileError:
    with pytest.raises(CompileError) as caught:
        loads(source)
    return caught.value


# ---------------------------------------------------------------------------
# dependent sorts
# ---------------------------------------------------------------------------


def test_a_dependent_sort_and_typed_inputs_reach_the_composed_theory() -> None:
    layer = _layer(CATEGORY)
    category = layer.theories["Category"]
    parameters = sort_parameters(category.theory)
    assert [name for name, _ in parameters["Hom"]] == ["a", "b"]
    assert parameters["Ob"] == ()
    comp = next(o for o in category.theory.ops if o["name"] == "comp")
    assert [(i[0], i[2]) for i in comp["inputs"]] == [
        ("a", "Yes"),
        ("b", "Yes"),
        ("c", "Yes"),
        ("f", "No"),
        ("g", "No"),
    ]
    assert comp["output"] == {"name": "Hom", "args": [{"Var": "a"}, {"Var": "c"}]}
    assert category.member("sort", "Hom") is not None
    assert category.includes == ("Graph",)


def test_a_dependent_sort_applied_to_the_wrong_number_of_arguments_is_refused() -> None:
    error = _refusal(
        "theory Graph\n  sorts Ob, Hom(a b : Ob)\n  operations\n"
        "    loop : (a : Ob) -> Hom(a)\n"
    )
    assert "the sort 'Hom' takes 2 parameter(s), applied to 1" in str(error)
    assert error.line == 4


def test_a_sort_argument_names_only_inputs_in_scope_and_operations() -> None:
    error = _refusal(
        "theory Graph\n  sorts Ob, Hom(a b : Ob)\n  operations\n"
        "    loop : (a : Ob) -> Hom(a, z)\n"
    )
    assert "'z' is neither a name in scope nor a constant" in str(error)


def test_a_law_whose_variable_sort_is_undetermined_names_the_missing_context() -> None:
    error = _refusal(CATEGORY + "    left_id : comp(id(a), f) = f\n")
    assert "panproto/panproto#438" in str(error)
    assert "left_id" in str(error)


def test_a_renaming_reaches_the_arguments_of_dependent_sorts() -> None:
    layer = _layer(CATEGORY + "\ntheory Arrows = Category renaming (Hom => Arr)\n")
    copy = layer.theories["Category renaming (Hom => Arr)"]
    assert "Arr" in sort_parameters(copy.theory)
    comp = next(o for o in copy.theory.ops if o["name"] == "comp")
    assert comp["output"]["name"] == "Arr"
    assert copy.includes == ()


def test_a_view_between_dependent_theories_is_checked() -> None:
    layer = _layer(
        CATEGORY
        + "\ntheory Opposite\n  sorts Ob, Hom(a b : Ob)\n  operations\n"
        + "    id : (a : Ob) -> Hom(a, a)\n"
        + "    comp : {a b c : Ob}, (f : Hom(a, b)), (g : Hom(b, c)) -> Hom(a, c)\n"
        + "  equations\n    assoc : comp(comp(f, g), h) = comp(f, comp(g, h))\n"
        + "\nview same : Category -> Opposite\n  Ob => Ob\n  Hom => Hom\n"
        + "  id => id\n  comp => comp\n"
    )
    view = layer.views["same"]
    assert [(o.equation.local, o.status) for o in view.obligations] == [
        ("assoc", "established")
    ]


def test_a_model_of_a_dependent_theory_is_refused_naming_panproto() -> None:
    error = _refusal(
        CATEGORY
        + BOOLEAN_COMPUTATIONS
        + "\nmodel Points of Graph\n  Ob = Bool\n  Hom = Bool\n"
    )
    assert "model 'Points' of 'Graph'" in str(error)
    assert "dependent sorts (Hom)" in str(error)
    assert "panproto/panproto#438" in str(error)
    assert "panproto/panproto#439" in str(error)
    assert (
        error.line
        == len(CATEGORY.splitlines()) + len(BOOLEAN_COMPUTATIONS.splitlines()) + 2
    )


def test_dependent_theory_declarations_emit_and_reparse() -> None:
    emitted = module_to_source(parse(CATEGORY))
    assert "sorts Ob, Hom(a b : Ob)" in emitted
    assert (
        "comp : {a b c : Ob}, (f : Hom(a, b)), (g : Hom(b, c)) -> Hom(a, c)" in emitted
    )
    assert module_to_source(parse(emitted)) == emitted


# ---------------------------------------------------------------------------
# the bounded model search
# ---------------------------------------------------------------------------

COMMUTATIVE = (
    MONOID
    + "\ntheory Commutative\n  include Monoid [conservative, search={bound}]\n"
    + "  equations\n    comm : mul(x, y) = mul(y, x)\n"
)


def test_the_search_refutes_a_non_conservative_extension_without_a_model() -> None:
    error = _refusal(COMMUTATIVE.format(bound=3))
    message = str(error)
    assert "is declared a conservative extension of 'Monoid', but it is not" in message
    assert "the model found by search (S = {0, 1, 2};" in message
    assert "with at most 3 elements per sort, has no expansion" in message


def test_the_search_honors_its_bound_and_records_undetermined_within_it() -> None:
    error = _refusal(COMMUTATIVE.format(bound=2))
    message = str(error)
    assert "undetermined within bound 2" in message
    assert (
        "none of the 5 models of 'Monoid' with at most 2 elements per sort" in message
    )
    layer = _layer(
        COMMUTATIVE.format(bound=2).replace(
            "[conservative, search=2]", "[conservative, assumed, search=2]"
        )
    )
    record = next(e for e in layer.extensions if e.theory == "Commutative")
    assert record.classification == "undetermined"
    assert record.status == "assumed"
    assert record.search_bound == 2
    assert record.searched_models == 5


def test_the_search_examines_exactly_the_models_within_its_bound() -> None:
    layer = _layer(
        MONOID
        + "\ntheory Commutative\n  include Monoid\n  equations\n    comm : mul(x, y) = mul(y, x)\n"
    )
    base = layer.theories["Monoid"]
    extension = layer.theories["Commutative"]
    one = search_refutation(base, extension, 1)
    two = search_refutation(base, extension, 2)
    three = search_refutation(base, extension, 3)
    assert (one.models, one.witness) == (1, None)
    assert (two.models, two.witness) == (5, None)
    assert three.witness is not None
    assert "S = {0, 1, 2}" in three.witness.model
    with pytest.raises(ValueError, match="positive number"):
        search_refutation(base, extension, 0)


def test_an_unrefuted_conservative_extension_stays_undetermined_not_conservative() -> (
    None
):
    layer = _layer(
        MONOID
        + "\ntheory Inverted\n  include Monoid [search=2]\n  operations\n"
        + "    inv : S -> S\n"
    )
    record = next(e for e in layer.extensions if e.theory == "Inverted")
    assert record.classification == "undetermined"
    assert "undetermined within bound 2" in record.reason
    assert record.searched_models == 5


def test_an_established_classification_needs_no_search() -> None:
    layer = _layer(
        MONOID
        + "\ntheory Tagged\n  include Monoid [conservative, search=3]\n  sorts Tag\n"
        + "  operations\n    tag : S -> Tag\n"
    )
    record = next(e for e in layer.extensions if e.theory == "Tagged")
    assert record.classification == "conservative"
    assert record.searched_models == 0


def test_the_search_option_takes_a_positive_integer() -> None:
    error = _refusal(MONOID + "\ntheory T\n  include Monoid [search=0]\n")
    assert "`search` takes the most elements per sort" in str(error)


# ---------------------------------------------------------------------------
# instances of signatures that carry equations
# ---------------------------------------------------------------------------


def _equations(source: str) -> tuple:
    decl = next(s for s in parse(source).statements if isinstance(s, TheoryDecl))
    return decl.equations


def test_an_instance_is_checked_as_a_model_of_its_signature_theory() -> None:
    program = loads(BOOLEAN_COMPUTATIONS)
    assert program.qiec is not None
    layer = TheoryLayer()
    equations = _equations(
        "theory Shape\n  equations\n    comm : join(x, y) = join(y, x)\n"
        "    unit_left : join(bottom, x) = x\n"
    )
    theory = layer.add_theory(
        signature_theory(
            "Lattice",
            ["L"],
            [("bottom", (), "L"), ("join", ("L", "L"), "L")],
            equations,
            layer.theories,
        )
    )
    model = check_instance(
        theory,
        "Disjunction",
        {"L": BOOL},
        {"bottom": "bool_false", "join": "bool_or"},
        program.qiec,
    )
    assert model.theory == "Lattice"
    with pytest.raises(TheoryError, match="violates the law 'unit_left'"):
        check_instance(
            theory,
            "Wrong",
            {"L": BOOL},
            {"bottom": "bool_true", "join": "bool_or"},
            program.qiec,
        )


def test_an_instance_that_is_a_theory_is_checked_as_a_view() -> None:
    layer = TheoryLayer()
    equations = _equations("theory E\n  equations\n    comm : op(x, y) = op(y, x)\n")
    signature = layer.add_theory(
        signature_theory(
            "Commutative", ["T"], [("op", ("T", "T"), "T")], equations, layer.theories
        )
    )
    instance_equations = _equations(
        "theory E\n  equations\n    plus_comm : plus(x, y) = plus(y, x)\n"
    )
    instance = layer.add_theory(
        signature_theory(
            "Numbers",
            ["N"],
            [("plus", ("N", "N"), "N"), ("times", ("N", "N"), "N")],
            instance_equations,
            layer.theories,
        )
    )
    view = check_instance_view(
        signature, instance, {"T": "N", "op": "plus"}, layer, name="additive"
    )
    assert [o.status for o in view.obligations] == ["established"]
    with pytest.raises(TheoryError, match="does not establish the equation 'comm'"):
        check_instance_view(
            signature, instance, {"T": "N", "op": "times"}, layer, name="multiplicative"
        )
    assumed = check_instance_view(
        signature,
        instance,
        {"T": "N", "op": "times"},
        layer,
        name="assumed_times",
        assumed=("comm",),
    )
    assert [o.status for o in assumed.obligations] == ["assumed"]
