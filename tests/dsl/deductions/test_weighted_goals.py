"""Checked chart goals from lexical and explicitly weighted axioms."""

from math import exp, log

import pytest
import torch

from quivers.dsl import QiecDiagnosticError, loads
from quivers.qiec import RuntimeConstructor, deduction_item, run_named
from quivers.qiec.content_hash import ModuleContent
from quivers.qiec.execution import RuntimeConfiguration, RuntimeSelection
from quivers.qiec.foreign import DeductionBooleanChart
from quivers.qiec.module import QiecModule, reached_handlers
from quivers.qiec.numbers import host_value
from quivers.qiec.program_runtime import foreign_handler_configuration
from quivers.qiec.serialization import dumps
from quivers.qiec.serialization import loads as load_core

SOURCE = """import std.semiring

object Token : FinSet 2

deduction G[Weight = std.semiring.SEMIRING] : Token -> Token [start=accepted]
    atoms span, fact, accepted, S, First, Second
    rule check : span(I,J,S), span(I,J,S), fact(I,J,X) |- accepted(I,J,X)
    lexicon
        "word" : S = First

define query(tokens : String[Fin 1], a : CARRIER, b : CARRIER, c : CARRIER) : G.WeightedItems !{} =
    let last = G.weighted_cons(G.fact(0, 1, G.Second), c, G.weighted_nil)
    let middle = G.weighted_cons(G.fact(0, 1, G.First), b, last)
    let facts = G.weighted_cons(G.fact(0, 1, G.First), a, middle)
    G.goals(tokens, facts)
"""


def _run(module: QiecModule, *arguments: object) -> object:
    root = next(item for item in module.computations if item.name == "query")
    handlers = foreign_handler_configuration(
        module, reached=reached_handlers(module, root.id)
    )
    runtime = RuntimeConfiguration(
        selections=(RuntimeSelection(provider="core", options={"handlers": handlers}),)
    )
    return run_named(module, root.name, arguments, runtime=runtime).value


def _rows(value: object) -> tuple[tuple[RuntimeConstructor, object], ...]:
    rows = []
    while isinstance(value, RuntimeConstructor) and value.fields:
        item, weight, value = value.fields
        assert isinstance(item, RuntimeConstructor)
        rows.append((item, host_value(weight)))
    assert isinstance(value, RuntimeConstructor)
    return tuple(rows)


@pytest.mark.parametrize(
    ("semiring", "carrier", "weights", "expected"),
    (
        ("Boolean", "Bool", (True, True, False), True),
        ("Counting", "Int", (2, 5, 0), 7),
        ("LogProb", "LogWeight", (log(0.25), log(0.5), -float("inf")), log(0.75)),
    ),
)
def test_combined_chart_goals_keep_the_nominal_item_and_semiring(
    semiring, carrier, weights, expected
) -> None:
    source = SOURCE.replace("SEMIRING", semiring).replace("CARRIER", carrier)
    program = loads(source)
    assert program.qiec is not None
    answer = deduction_item(
        program.qiec, "G", "accepted", 0, 1, deduction_item(program.qiec, "G", "First")
    )
    outcomes = _run(program.qiec, ("word",), *weights)
    rows = _rows(outcomes)
    assert len(rows) == 1
    assert rows[0][0] == answer
    assert rows[0][1] == pytest.approx(expected)
    assert _rows(_run(program.qiec, ("other",), *weights)) == ()


def test_goals_count_a_ground_rule_once_alongside_explicit_facts() -> None:
    """Two explicit weights and one ground rule support the same fact."""
    source = (
        SOURCE.replace("SEMIRING", "Counting")
        .replace("CARRIER", "Int")
        .replace(
            "    rule check", "    rule seed : |- fact(0, 1, First)\n    rule check"
        )
    )
    program = loads(source)
    assert program.qiec is not None
    rows = _rows(_run(program.qiec, ("word",), 2, 5, 0))
    assert len(rows) == 1
    assert rows[0][1] == 8


def test_log_weight_gradient_flows_from_explicit_facts() -> None:
    program = loads(
        SOURCE.replace("SEMIRING", "LogProb").replace("CARRIER", "LogWeight")
    )
    assert program.qiec is not None
    first = torch.tensor(log(0.25), dtype=torch.float64, requires_grad=True)
    second = torch.tensor(log(0.5), dtype=torch.float64, requires_grad=True)
    result = _run(program.qiec, ("word",), first, second, -float("inf"))
    assert isinstance(result, RuntimeConstructor)
    _, weight, _ = result.fields
    assert isinstance(weight, torch.Tensor)
    assert exp(float(weight.detach())) == pytest.approx(0.75)
    gradients = torch.autograd.grad(weight, (first, second))
    assert tuple(float(value) for value in gradients) == pytest.approx((1 / 3, 2 / 3))


@pytest.mark.parametrize(("depth", "accepted"), ((1, False), (2, True)))
def test_indexed_goal_keeps_an_explicit_integer_constructor_and_depth(
    depth: int, accepted: bool
) -> None:
    source = (
        SOURCE.replace("SEMIRING", "Boolean")
        .replace("CARRIER", "Bool")
        .replace("start=accepted]", f"start=accepted, depth={depth}]")
        .replace(
            "    rule check", "    constructor marker : Int -> Item\n    rule check"
        )
        .replace("G.First", "G.marker(7)")
    )
    program = loads(source)
    assert program.qiec is not None
    module = load_core(dumps(program.qiec))
    assert isinstance(module, QiecModule)
    assert module == program.qiec
    assert any(
        isinstance(handler.foreign, DeductionBooleanChart)
        for handler in module.handlers
    )
    rows = _rows(_run(module, ("word",), True, True, False))
    if not accepted:
        assert rows == ()
        return
    marker = deduction_item(program.qiec, "G", "marker", 7)
    answer = deduction_item(program.qiec, "G", "accepted", 0, 1, marker)
    assert rows == ((answer, True),)


NESTED = """import std.semiring

object Token : FinSet 4

deduction G[W = std.semiring.Boolean] : Token -> Token [start=accepted, depth=4]
    atoms span, state, accepted, leaf, nil
    constructor hold : Int * Int * Item -> Item
    rule push : span(I, J, leaf) |- state(hold(I, J, nil))
    rule grow : state(hold(I, K, X)), span(K, J, leaf) |- state(hold(K, J, hold(I, K, X)))
    rule pop : state(hold(B, J, hold(A, B, hold(I, A, nil)))) |- accepted(I, J, nil)
    lexicon
        "x" : leaf = leaf

define query(tokens : String[Fin 3]) : G.WeightedItems !{} =
    G.goals(tokens, G.weighted_nil)
"""


@pytest.mark.parametrize(
    ("original", "replacement", "accept"),
    (
        ("depth=4", "depth=4", True),
        ("depth=4", "depth=3", False),
        ("hold(A, B, hold(I", "hold(A, J, hold(I", False),
        ("hold(A, B, hold(I", "hold(A, 2, hold(I", True),
        ("nil\n    constructor hold : Int * Int * Item -> Item", "nil, hold", True),
    ),
)
def test_indexed_chart_matches_three_stored_intervals(original, replacement, accept):
    program = loads(NESTED.replace(original, replacement))
    assert program.qiec is not None
    module = load_core(dumps(program.qiec))
    assert isinstance(module, QiecModule) and module == program.qiec
    assert any(
        isinstance(handler.foreign, DeductionBooleanChart)
        for handler in module.handlers
    )
    tokens = ("x", "x", "x")
    chart = program.deductions["G"](tokens).chart
    assert (("accepted", 0, 3, ("atom", "nil")) in dict(chart.items())) is accept
    answer = deduction_item(
        module, "G", "accepted", 0, 3, deduction_item(module, "G", "nil")
    )
    assert _rows(_run(module, tokens)) == (((answer, True),) if accept else ())


@pytest.mark.parametrize(
    ("original", "replacement", "message"),
    (
        ("Int * Int", "Item * Int", "declared Item"),
        ("state(hold(I, J, nil))", "state(hold(U, J, nil))", "no premise binds"),
        ("state(hold(I, J, nil))", "state(hold(leaf, J, nil))", "declared atom"),
    ),
)
def test_nested_positions_remain_sorted_and_range_restricted(
    original, replacement, message
):
    with pytest.raises(QiecDiagnosticError, match=message):
        loads(NESTED.replace(original, replacement))


def test_term_guard_reads_the_coordinates_of_a_matched_item() -> None:
    source = """import std.semiring

object Token : FinSet 4

deduction G[W = std.semiring.Boolean] : Token -> Token [start=accepted]
    atoms span, state, accepted, leaf, nil
    constructor hold : Int * Int * Item -> Item
    rule push : span(I, J, leaf) |- state(hold(I, J, nil))
    rule check : state(X) |- accepted(0, 1, X) #[guard=first]
    lexicon
        "x" : leaf = leaf

define first(x : G.Item) : Bool !{} =
    case x motive => Bool
        G.hold(i, j, rest) =>
            return i == 0 && j == 1
        _ =>
            return false

define query(tokens : String[Fin 2]) : G.WeightedItems !{} =
    G.goals(tokens, G.weighted_nil)
"""
    program = loads(source)
    assert program.qiec is not None
    module = load_core(dumps(program.qiec))
    assert isinstance(module, QiecModule)
    tokens = ("x", "x")
    chart = program.deductions["G"](tokens).chart
    accepted = [key for key, _ in chart.items() if key[0] == "accepted"]
    assert accepted == [("accepted", 0, 1, ("hold", 0, 1, ("atom", "nil")))]
    held = deduction_item(module, "G", "hold", 0, 1, deduction_item(module, "G", "nil"))
    assert _rows(_run(module, tokens)) == (
        (deduction_item(module, "G", "accepted", 0, 1, held), True),
    )


def test_learned_lexical_weights_remain_an_effect() -> None:
    source = (
        SOURCE.replace("SEMIRING", "LogProb")
        .replace("CARRIER", "LogWeight")
        .replace('"word" : S = First', '"word" : S = First #[learnable]')
    )
    with pytest.raises(QiecDiagnosticError, match="Param"):
        loads(source)
    program = loads(source.replace("G.WeightedItems !{}", "G.WeightedItems !{params}"))
    assert program.qiec is not None
    entry = next(item for item in program.qiec.computations if item.name == "query")
    assert [effect.effect.name for effect in entry.type.effects.entries] == ["Param"]


def test_goals_refuse_an_equal_shape_facts_family_of_another_deduction() -> None:
    grammar = SOURCE.split("\ndefine query", 1)[0]
    another = grammar[grammar.index("deduction G") :].replace(
        "deduction G[", "deduction H["
    )
    source = (
        grammar
        + "\n"
        + another
        + """
define query(tokens : String[Fin 1]) : G.WeightedItems !{} =
    G.goals(tokens, H.weighted_nil)
"""
    )
    source = source.replace("SEMIRING", "Boolean")
    # the argument is checked against the parameter, so the refusal names
    # the constructor that builds the other deduction's family
    with pytest.raises(
        QiecDiagnosticError,
        match=r"constructor 'H\.weighted_nil' builds H\.WeightedItems, "
        r"but G\.WeightedItems is expected",
    ):
        loads(source)


def test_large_lexical_charts_can_be_content_hashed() -> None:
    entries = "\n".join(f'        "word-{i}" : S = First' for i in range(224))
    source = SOURCE.replace("SEMIRING", "Boolean").replace("CARRIER", "Bool")
    source = source.replace('        "word" : S = First', entries)
    program = loads(source)
    assert program.qiec is not None

    content = ModuleContent(program.qiec)
    assert content.hashes.declaration("computation", "G.goals").hash
