"""One polymorphic coordination entry replaces six hand-written ones.

The polymorphic entry ``"and" : ∀ X in Conj. Fwd(Bwd(X, X), X) = coord[X]``
instantiates at the conjoinable categories the grammar attests, and its
meaning at each is synthesized by the meta computation ``coord`` from the
category's semantic type. The tests pin that the expansion is exactly the
hand-written lexicon: the same six entries and meanings, the same charts
(every item and its weight) on a suite of coordinated sentences, before
and after a gradient step, and the same goal weights on the reference
machine.
"""

from __future__ import annotations

import pytest
import torch

from quivers.dsl import loads, parse
from quivers.dsl.ast_nodes import DeductionDecl
from quivers.dsl.lexical import expand_lexical
from quivers.dsl.lexical.terms import from_meaning, from_object, render
from quivers.qiec.program_runtime import run_deduction

from tests.dsl.lexical._grammars import SENTENCES, coordination_grammar

STEP = 0.3
"""The SGD learning rate of the shared gradient step."""


def _expanded(source: str) -> DeductionDecl:
    """The expanded coordination deduction of a source.

    Parameters
    ----------
    source : str
        The module.

    Returns
    -------
    DeductionDecl
        Its deduction after lexicon expansion.
    """
    module = expand_lexical(parse(source), module_name="t", file_path="t.qvr").module
    (deduction,) = (s for s in module.statements if isinstance(s, DeductionDecl))
    return deduction


def _and_entries(deduction: DeductionDecl) -> set[tuple[str, str]]:
    """The categories and meanings of the deduction's "and" entries.

    Parameters
    ----------
    deduction : DeductionDecl
        The expanded deduction.

    Returns
    -------
    set[tuple[str, str]]
        Each entry's category and meaning, spelled.
    """
    atoms = frozenset(deduction.atoms)
    found: set[tuple[str, str]] = set()
    for entry in deduction.lexicon:
        if "and" not in entry.words:
            continue
        category = from_object(entry.category.category, atoms.__contains__, owner="t")
        found.add((render(category), render(from_meaning(entry.lf, owner="t"))))
    return found


def _chart(program, sentence: str) -> dict:
    """Every item of a sentence's chart with its weight.

    Parameters
    ----------
    program : Program
        The compiled module.
    sentence : str
        The sentence.

    Returns
    -------
    dict
        Item to weight.
    """
    chart = program.deductions["Coord"](sentence.split())
    return {item: float(weight.detach()) for item, weight in chart.chart.items()}


def _step(program) -> None:
    """Take one SGD step on the negative goal weight of the grammatical sentences.

    Parameters
    ----------
    program : Program
        The compiled module.
    """
    system = program.deductions["Coord"]
    optimizer = torch.optim.SGD(system.parameters(), lr=STEP)
    optimizer.zero_grad()
    loss = torch.zeros(())
    for sentence in SENTENCES[:4]:
        loss = loss - system(sentence.split()).goal_weight()
    loss.backward()
    optimizer.step()


@pytest.fixture(scope="module")
def programs():
    return (
        loads(coordination_grammar(polymorphic=False)),
        loads(coordination_grammar(polymorphic=True)),
    )


def test_the_polymorphic_entry_expands_to_exactly_the_six_entries() -> None:
    six = _and_entries(_expanded(coordination_grammar(polymorphic=False)))
    one = _and_entries(_expanded(coordination_grammar(polymorphic=True)))
    assert len(six) == 6
    assert one == six


def test_every_instance_reads_one_shared_weight() -> None:
    deduction = _expanded(coordination_grammar(polymorphic=True))
    families = {e.weights for e in deduction.lexicon if "and" in e.words}
    assert len(families) == 1
    (family,) = families
    assert len(family) == 1
    assert all(
        not any(o.key == "learnable" for o in e.options)
        for e in deduction.lexicon
        if "and" in e.words
    )


def test_charts_are_identical_on_coordinated_sentences(programs) -> None:
    six, one = programs
    for sentence in SENTENCES:
        expected = _chart(six, sentence)
        found = _chart(one, sentence)
        assert found.keys() == expected.keys(), sentence
        for item, weight in expected.items():
            assert found[item] == pytest.approx(weight, abs=1e-12), (sentence, item)


def test_charts_stay_identical_after_a_gradient_step() -> None:
    six = loads(coordination_grammar(polymorphic=False))
    one = loads(coordination_grammar(polymorphic=True))
    _step(six)
    _step(one)
    moved = False
    for sentence in SENTENCES:
        expected = _chart(six, sentence)
        found = _chart(one, sentence)
        assert found.keys() == expected.keys()
        for item, weight in expected.items():
            assert found[item] == pytest.approx(weight, abs=1e-9), (sentence, item)
            moved = moved or weight != 0.0
    assert moved


def test_the_shared_weight_receives_a_gradient_from_every_instance() -> None:
    one = loads(coordination_grammar(polymorphic=True))
    system = one.deductions["Coord"]
    (family,) = [p for name, p in system.named_parameters() if "lexical__entry" in name]
    gradients = []
    for sentence in ("john sleeps and mary snores", "big and old dog sleeps"):
        family.grad = None
        chart = system(sentence.split())
        total = torch.zeros(())
        for _, weight in chart.chart.items():
            total = total + weight
        total.backward()
        assert family.grad is not None
        gradients.append(float(family.grad))
    assert all(g != 0.0 for g in gradients)


REFERENCE_SENTENCES = ("john sleeps and snores", "john sees and likes mary")
"""The sentences run on the reference machine, whose search enumerates derivations."""


def test_the_reference_machine_agrees_on_goal_weights(programs) -> None:
    six, one = programs
    for sentence in REFERENCE_SENTENCES:
        tokens = sentence.split()
        expected = run_deduction(six.qiec, "Coord", tokens=tokens).weight
        found = run_deduction(one.qiec, "Coord", tokens=tokens).weight
        assert float(found) == pytest.approx(float(expected), abs=1e-12), sentence


def _derived(items: dict) -> dict:
    """The items of a chart that are neither an instance of "and" nor a placeholder.

    Parameters
    ----------
    items : dict
        Item to weight.

    Returns
    -------
    dict
        The items a rule derives or a monomorphic entry gives.
    """
    kept = {}
    for item, weight in items.items():
        category = item[3]
        instance = (
            item[2] == item[1] + 1
            and isinstance(category, tuple)
            and len(category) == 3
            and category[0] == "Fwd"
            and category[1] == ("Bwd", category[2], category[2])
        )
        if not instance and "__lazy_" not in repr(item):
            kept[item] = weight
    return kept


def test_lazy_synthesized_coordination_agrees_with_bounded(programs) -> None:
    _, bounded = programs
    lazy = loads(
        coordination_grammar(polymorphic=True).replace(
            "coord[X] #[learnable]", "coord[X] #[learnable, instantiate=lazy]"
        )
    )
    for sentence in SENTENCES[:6]:
        expected = _derived(_chart(bounded, sentence))
        found = _derived(_chart(lazy, sentence))
        assert found.keys() == expected.keys(), sentence
        for item, weight in expected.items():
            assert found[item] == pytest.approx(weight, abs=1e-12), (sentence, item)
