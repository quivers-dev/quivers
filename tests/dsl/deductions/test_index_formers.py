"""Index assignments and the terms they denote in rule schemata."""

from __future__ import annotations

import pytest

from quivers.dsl import parse
from quivers.dsl.ast_nodes import DeductionDecl
from quivers.dsl.deduction_composition import CompositionError, compose_deductions
from quivers.dsl.emit import _emit_object_expr, module_to_source
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from tests.dsl.deductions._schemata import SCHEMATA
from tests.dsl.deductions.test_deduction_bounds import _outcomes

_CHART = """index Dir = Fwd | Bwd

deduction signature Chart
    atoms S
    sorts
        Mode : object
    atoms Plain : Mode
    constructor Forward : Mode, Item, Item -> Item
    constructor Backward : Mode, Item, Item -> Item
    formers Dir
        Fwd(X, Y) => Forward(Plain, X, Y)
        Bwd(X, Y) => Backward(Plain, Y, X)
    rule apply[e : Dir] : e(X, Y), Y |- X
    rules apply[e in Dir]

object Token : FinSet 1
deduction D : Token -> Token
    extends Chart
"""


def _patterns(source: str, files: dict[str, str] | None = None) -> dict[str, str]:
    """The first premise of every rule after composition."""
    module = interpret_source(source, loader=MappingLoader(files or {})).module
    composed = compose_deductions(module)
    return {
        rule.name: _emit_object_expr(rule.premises[0])
        for declaration in composed.statements
        if isinstance(declaration, DeductionDecl)
        for rule in declaration.rules
    }


def test_a_parameter_selects_a_template_by_value_and_places_arguments_by_name():
    text = module_to_source(parse(_CHART))
    assert module_to_source(parse(text)) == text
    assert _patterns(text) == {
        "apply_Fwd": "Forward(D.Mode::D.Plain, X, Y)",
        "apply_Bwd": "Backward(D.Mode::D.Plain, Y, X)",
    }
    assert list(_patterns(_CHART.replace(" in Dir]", " in Dir] where e == Bwd"))) == [
        "apply_Bwd"
    ]


def test_the_zero_arity_case_names_a_sorted_constant():
    source = _CHART.replace("Plain : Mode", "Plain, Star : Mode")
    source = source.replace("Fwd(X, Y) => Forward(Plain, X, Y)", "Fwd => Star")
    source = source.replace("Bwd(X, Y) => Backward(Plain, Y, X)", "Bwd => Plain")
    source = source.replace("e(X, Y)", "Forward(e, X, Y)")
    assert _patterns(source) == {
        "apply_Fwd": "Forward(D.Mode::D.Star, X, Y)",
        "apply_Bwd": "Forward(D.Mode::D.Plain, X, Y)",
    }


def test_a_spine_reads_an_interpretation_at_every_depth():
    source = SCHEMATA.replace(
        "    rule forward[",
        "    formers Dir\n"
        "        Fwd(X, Y) => Fwd(X, Y)\n"
        "        Bwd(X, Y) => Bwd(X, Y)\n"
        "    rule forward[",
    )
    assert source != SCHEMATA
    assert _patterns(source) == _patterns(SCHEMATA)


def test_a_pattern_can_refer_to_an_imported_constructor():
    source = """import cats as C

index Dir = Left | Right
object Token : FinSet 1
deduction D : Token -> Token
    constructor has : C.Cat -> Item
    formers Dir
        Left(X) => C.Over(C.N, X)
        Right(X) => C.Over(X, C.N)
    rule lower[d : Dir] : has(d(X)) |- has(X)
    rules lower[d in Dir]
"""
    cats = """export family Cat : Type
    constructor N : Cat
    constructor Over : Cat, Cat -> Cat
"""
    patterns = _patterns(source, {"cats": cats})
    assert patterns == {
        "lower_Left": "has(cats:Cat::cats:Over(cats:Cat::cats:N, X))",
        "lower_Right": "has(cats:Cat::cats:Over(X, cats:Cat::cats:N))",
    }


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("formers Dir", "formers Bogus", "finite index sort"),
        ("        Fwd(X, Y) => Forward(Plain, X, Y)\n", "", "no clause for Fwd"),
        ("Bwd(X, Y)", "Fwd(X, Y)", "repeats"),
        ("Fwd(X, Y)", "Fwd(X, X)", "repeats a parameter"),
        ("Fwd(X, Y)", "Fwd(X, Y, Z)", "takes 3"),
        ("Forward(Plain, X, Y)", "Forward(Star, X, Y)", "neither a parameter"),
        ("Forward(Plain, X, Y)", "X |e Z ... n", "constructor term"),
    ],
)
def test_bad_clauses_are_refused(old: str, new: str, message: str):
    with pytest.raises(CompositionError, match=message):
        compose_deductions(parse(_CHART.replace(old, new)))


def test_an_inherited_former_can_only_be_repeated_consistently():
    block = _CHART[_CHART.index("    formers") : _CHART.index("    rule ")]
    assert _patterns(_CHART + block) == _patterns(_CHART)
    with pytest.raises(CompositionError, match="differs from its clause on line"):
        compose_deductions(parse(_CHART + block.replace("Y, X)", "X, Y)")))


def test_a_diamond_inherits_a_former_once():
    diamond = _CHART.replace(
        "object Token",
        "deduction signature Left\n    extends Chart\n"
        "deduction signature Right\n    extends Chart\nobject Token",
    )
    diamond = diamond.removesuffix("    extends Chart\n") + "    extends Left, Right\n"
    assert _patterns(diamond) == _patterns(_CHART)


_CATEGORIES = """export syntax Categories
    sorts
        Category : object
        Mode : object
        Name : data
    constructors
        Plain : Mode
        Atom : Name -> Category
        Forward : Mode, Category, Category -> Category
"""

_HARMONIC = """import std.semiring
import cats as Cat

index Dir = Forward

object Point : FinSet 1

deduction D[W = std.semiring.Boolean] : Point -> Point
    constructor span : Nat, Nat, Cat.Categories.Category -> Item
    formers Dir
        Forward(X, Y) => Cat.Forward(Cat.Plain, X, Y)
    rule harmonic[n : Nat, e : Dir] : span(I, K, Cat.Forward(M, X, Y)), span(K, J, Y |e Z ... n) |- span(I, J, X |e Z ... n)
    rules harmonic[n <= 2, e in Dir]

define over(result : Cat.Categories.Category, argument : Cat.Categories.Category) : Cat.Categories.Category !{} =
    return Cat.Forward(Cat.Plain, result, argument)

define derived() : D.WeightedItems !{} =
    let a = Cat.Atom("a")
    let b = Cat.Atom("b")
    let c = Cat.Atom("c")
    let d = Cat.Atom("d")
    let first <- over(a, b)
    let inner <- over(b, c)
    let second <- over(inner, d)
    D.closure(D.weighted_cons(D.span(0, 1, first), true, D.weighted_cons(D.span(1, 2, second), true, D.weighted_cons(D.span(2, 3, d), true, D.weighted_cons(D.span(3, 4, c), true, D.weighted_nil)))))

define count(rows : D.WeightedItems) : Int !{} =
    case rows
        D.weighted_nil =>
            return 0
        D.weighted_cons(_, _, rest) =>
            let n <- count(rest)
            return n + 1

define holds(rows : D.WeightedItems, wanted : D.Item) : Bool !{} =
    case rows
        D.weighted_nil =>
            return false
        D.weighted_cons(item, _, rest) =>
            let later <- holds(rest, wanted)
            return item == wanted || later

define composed() : Bool !{} =
    let rows <- derived()
    let inner <- over(Cat.Atom("a"), Cat.Atom("c"))
    let wanted <- over(inner, Cat.Atom("d"))
    holds(rows, D.span(0, 2, wanted))

define total() : Int !{} =
    let rows <- derived()
    count(rows)

test "a schema over a denoted slash runs" =
    expect composed()
    expect total() == 9
"""


def test_a_chart_applies_and_composes_through_the_denoted_terms():
    """Over ``a/b, (b/c)/d, d, c`` the rules add five items to the four given:
    ``(a/c)/d`` by composition of degree two, ``b/c`` and ``b`` by
    application, ``a/c`` by either order, and ``a``."""
    outcomes = _outcomes(_HARMONIC, {"cats": _CATEGORIES})
    assert outcomes == {"a schema over a denoted slash runs": "passed"}


def test_a_former_of_the_wrong_sort_names_its_clause_and_the_rule():
    source = _HARMONIC.replace(
        "=> Cat.Forward(Cat.Plain, X, Y)", "=> Cat.Plain"
    ).replace("harmonic[n <= 2,", "harmonic[n <= 1,")
    with pytest.raises(QiecDiagnosticError) as raised:
        _outcomes(source, {"cats": _CATEGORIES})
    lines = source.splitlines()
    clause = next(i for i, line in enumerate(lines, 1) if "=> Cat.Plain" in line)
    rule = next(i for i, line in enumerate(lines, 1) if "rule harmonic[" in line)
    message = str(raised.value)
    assert raised.value.line == clause
    assert "Plain' is a constructor of" in message and "Categories.Mode" in message
    assert f"(read in rule 'harmonic_1_Forward' on line {rule})" in message
