"""Chart items enter checked computations through their item family."""

from __future__ import annotations

import pytest

from quivers.dsl import loads
from quivers.qiec import deduction_item
from quivers.stochastic.agenda import DeductionSystem

SOURCE = """\
object Word : FinSet 4

deduction G : Word -> Word [start=S]
    atoms S, NP, VP, span, kim, bark, App
    binders Lam
    rule combine : span(I, K, NP, X), span(K, J, VP, F) |- span(I, J, S, App(F, X))
    lexicon
        "Kim" : NP = kim
        "barks" : VP = Lam(x, Lam(y, App(App(bark, x), y)))

define has_bound_argument(item : G.Item) : Int !{} =
    case item
        G.span(i, j, G.S, G.App(G.Lam(G.bound(0), G.Lam(G.bound(0), G.App(G.App(G.bark, G.bound(1)), G.bound(0)))), G.kim)) =>
            return j - i
        _ =>
            return 0
"""


def test_a_chart_goal_passes_to_a_computation_preserving_its_binder() -> None:
    program = loads(SOURCE)
    systems: object = getattr(program, "deductions")
    assert isinstance(systems, dict)
    system = systems["G"]
    assert isinstance(system, DeductionSystem)
    ((item, _),) = system(["Kim", "barks"]).goal_items

    module = program.qiec
    assert module is not None
    variable = deduction_item(module, "G", "bound", 0)
    outer_variable = deduction_item(module, "G", "bound", 1)
    bark = deduction_item(module, "G", "bark")
    first_argument = deduction_item(module, "G", "App", bark, outer_variable)
    application = deduction_item(module, "G", "App", first_argument, variable)
    inner_binder = deduction_item(module, "G", "Lam", variable, application)
    abstraction = deduction_item(module, "G", "Lam", variable, inner_binder)
    kim = deduction_item(module, "G", "kim")
    meaning = deduction_item(module, "G", "App", abstraction, kim)
    goal = deduction_item(module, "G", "S")
    expected = deduction_item(module, "G", "span", 0, 2, goal, meaning)

    held = program.chart_item("G", item)
    assert held == expected
    assert program.run("has_bound_argument", held).value == 2

    with pytest.raises(ValueError, match="no chart term"):
        program.chart_item("G", ())
    with pytest.raises(KeyError, match="missing"):
        program.chart_item("missing", item)
