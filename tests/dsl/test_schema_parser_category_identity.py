"""Check distinct generated chart coordinates and nominal categories."""

from math import log

import pytest
import torch

from quivers.dsl import Compiler, parse
from quivers.qiec import dumps, loads, run_deduction
from quivers.stochastic.categories import AtomicCategory, ModalCategory, UnitCategory
from quivers.stochastic.parsers import ChartParser
from quivers.stochastic.span import LexicalAxiom

_HEADER = """\
object Atoms : {{{atoms}}}
object Cat : FreeResiduated(Atoms)
object Token : {{verb}}
"""


def _compile(source):
    artifact = Compiler(parse(source), module_name="category-identity").compile()
    assert isinstance(artifact.morphism, ChartParser)
    assert artifact.qiec is not None
    return artifact.morphism, loads(dumps(artifact.qiec))


@pytest.mark.parametrize("atoms", ("S", "S, I, J, K, I_1, J_1, K_1"))
def test_generated_unit_and_span_binders_can_coexist(atoms):
    source = (
        _HEADER.format(atoms=atoms)
        + """\
schema pair[X : Cat] : S * S -> S
define chart = parser(rules=[pair], constructors=[unit], terminal=Token, start=S, depth=1)
export chart
"""
    )
    classic, checked = _compile(source)
    with torch.no_grad():
        for parameter in classic.parameters():
            parameter.zero_()
    n = len(classic.category_system)
    # One lexical S per token and one ground binary rule, with no Unit proof.
    assert float(classic(torch.tensor([0, 0])).detach()) == pytest.approx(-2 * log(n))
    result = run_deduction(checked, "chart", tokens=("verb", "verb"))
    assert float(result.weight) == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("goal", "unit_enabled"),
    (("I", False), ("I", True), ("QvrSchemaUnit", True)),
)
def test_unit_weight_is_absent_from_the_root_atom(goal, unit_enabled):
    constructors = "unit, diamond" if unit_enabled else "diamond"
    source = (
        _HEADER.format(atoms="S, I, QvrSchemaUnit")
        + f"""\
define chart = parser(rules=[modal_elimination], constructors=[{constructors}], terminal=Token, start={goal}, depth=2)
export chart
"""
    )
    classic, checked = _compile(source)
    inventory = classic.category_system
    atom = AtomicCategory(name=goal)
    unit = UnitCategory()
    other = AtomicCategory(name="QvrSchemaUnit" if goal == "I" else "I")
    raw_weights = {
        atom: torch.tensor(log(2), dtype=torch.float64, requires_grad=True),
        other: torch.tensor(log(5), dtype=torch.float64, requires_grad=True),
    }
    if unit_enabled:
        raw_weights[unit] = torch.tensor(
            log(7), dtype=torch.float64, requires_grad=True
        )
    weights_by_index = {
        inventory.index(cat): value for cat, value in raw_weights.items()
    }
    parameters = {
        f"chart.lex.{index}": value for index, value in weights_by_index.items()
    }

    checked_result = run_deduction(
        checked, "chart", tokens=("verb",), parameters=parameters
    )
    assert isinstance(checked_result.weight, torch.Tensor)
    # The lexical root and its two modal lifts are the only accepting paths.
    # Their masses are 2, 1 and 1 respectively.
    torch.testing.assert_close(
        checked_result.weight, torch.tensor(log(4), dtype=torch.float64)
    )
    gradient = torch.autograd.grad(
        checked_result.weight,
        tuple(raw_weights.values()),
        allow_unused=True,
        materialize_grads=True,
    )
    assert tuple(value.item() for value in gradient) == pytest.approx(
        (0.5, *(0.0 for _ in range(len(raw_weights) - 1)))
    )


def test_registered_modal_map_moves_the_atom_without_the_unit():
    source = (
        _HEADER.format(atoms="S, I")
        + """\
schema mapped[X : Cat] : diamond(I) -> diamond(S)
define chart = parser(rules=[modal_elimination, mapped], constructors=[unit, diamond], terminal=Token, start=S, depth=2)
export chart
"""
    )
    classic, checked = _compile(source)
    inventory = classic.category_system
    atom = inventory.index(ModalCategory(modality="◇", inner=AtomicCategory(name="I")))
    unit = inventory.index(ModalCategory(modality="◇", inner=UnitCategory()))
    assert atom != unit
    with torch.no_grad():
        for parameter in classic.parameters():
            parameter.zero_()
        # Distinct lexical mass for the actual modal premise and its Unit control.
        assert isinstance(classic.axiom, LexicalAxiom)
        classic.axiom.lexicon_logits[0, atom] = log(2)
        classic.axiom.lexicon_logits[0, unit] = log(7)
    # The S, ◇S, ◇◇S, ◇I and ◇◇I paths have respective masses 1,1,1,2,1.
    # Classic normalizes the lexical row and checked deduction returns raw mass.
    assert float(classic(torch.tensor([0])).detach()) == pytest.approx(log(6 / 15))
    result = run_deduction(
        checked,
        "chart",
        tokens=("verb",),
        parameters={f"chart.lex.{atom}": log(2), f"chart.lex.{unit}": log(7)},
    )
    assert float(result.weight) == pytest.approx(log(6))
