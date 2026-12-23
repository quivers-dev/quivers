"""A product or composition over two distinct alphabets names both.

Two alphabets are one only when they are one declaration, so a join of
relations whose shared tapes are over different alphabets is refused; the
refusal names the two alphabets and says how to share one.
"""

import pytest

from quivers.core.algebras import MARKOV
from quivers.core.objects import FinSet, StringSet
from quivers.qiec._relation_operations import _binary_layout, _RelationInterface

INPUT = StringSet(alphabet=FinSet(name="Kernel:Input", cardinality=2))
OTHER = StringSet(alphabet=FinSet(name="Task:Input", cardinality=2))
RESPONSE = StringSet(alphabet=FinSet(name="Kernel:Response", cardinality=3))


def test_a_join_over_distinct_alphabets_names_both():
    left = _RelationInterface((INPUT, RESPONSE), 1, MARKOV)
    right = _RelationInterface((RESPONSE, OTHER), 1, MARKOV)
    with pytest.raises(TypeError) as raised:
        _binary_layout(left, right, "join", (0, 1), True)
    message = str(raised.value)
    assert (
        "tape 0 of the left operand is over 'Kernel:Input' and tape 1 of the "
        "right operand over 'Task:Input'"
    ) in message
    assert "pass both relations in one parameter" in message


def test_a_composition_over_distinct_alphabets_names_both():
    left = _RelationInterface((RESPONSE, INPUT), 1, MARKOV)
    right = _RelationInterface((OTHER, RESPONSE), 1, MARKOV)
    with pytest.raises(ValueError) as raised:
        _binary_layout(left, right, "compose", None, False)
    assert (
        "the left operand's output is over 'Kernel:Input' and the right "
        "operand's input over 'Task:Input'"
    ) in str(raised.value)


def test_a_join_over_one_alphabet_is_accepted():
    left = _RelationInterface((INPUT, RESPONSE), 1, MARKOV)
    right = _RelationInterface((RESPONSE, INPUT), 1, MARKOV)
    _binary_layout(left, right, "join", (0, 1), True)
