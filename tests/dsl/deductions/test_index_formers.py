"""Index assignments and the terms they denote in rule schemata."""

from __future__ import annotations

import pytest

from quivers.dsl import parse
from quivers.dsl.ast_nodes import DeductionDecl
from quivers.dsl.deduction_composition import CompositionError, compose_deductions
from quivers.dsl.emit import _emit_object_expr, module_to_source
from quivers.dsl.modules import MappingLoader, interpret_source
from tests.dsl.deductions._schemata import SCHEMATA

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
