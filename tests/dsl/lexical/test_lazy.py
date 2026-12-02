"""Lazy instantiation agrees with bounded instantiation within the bound.

A lazily instantiated entry is the bounded entry in the deduction every
reader sees; the agenda runs it with one uninstantiated item per token and
rules specialized to take it, so an instance is built only where a rule
uses it, and reads the run back as the deduction. The tests pin that the
lazy run's chart, derivations, axiom occurrences, and goal items are the
bounded run's, before and after a gradient step (a specialized rule reads
its source rule's weight on the source's bindings), that the reference
machine agrees, and what lazy instantiation refuses.
"""

from __future__ import annotations

import pickle
from collections import Counter

import pytest
import torch

from quivers.dsl import loads, parse
from quivers.dsl.lexical import LexicalError, expand_lexical
from quivers.qiec.program_runtime import run_deduction
from quivers.stochastic.agenda import DeductionSystem
from tests.dsl._semiring_sources import with_semiring

GRAMMAR = """object Word : FinSet 12

deduction Coord : Word -> Word [start=S, depth=3]
    atoms S, NP, span, Fwd, Bwd, john, mary, sleeps, snores, sees, likes, and_c
    categories Arg = NP
    categories Conj = S, Bwd(Conj, Arg), Fwd(Conj, Arg)
    rule fwd : span(I, K, Fwd(X, Y)), span(K, J, Y) |- span(I, J, X) #[learnable]
    rule bwd : span(I, K, Y), span(K, J, Bwd(X, Y)) |- span(I, J, X) #[learnable]
    lexicon
        "john" : NP = john
        "mary" : NP = mary
        "sleeps" : Bwd(S, NP) = sleeps
        "snores" : Bwd(S, NP) = snores
        "sees" : Fwd(Bwd(S, NP), NP) = sees
        "likes" : Fwd(Bwd(S, NP), NP) = likes
        "and" : ∀ X in Conj. Fwd(Bwd(X, X), X) = and_c #[learnable, instantiate=MODE]
"""
"""A coordination grammar whose "and" is instantiated bounded or lazily."""

SENTENCES = (
    "john sleeps and mary snores",
    "john sleeps and snores",
    "john sees and likes mary",
    "john sleeps and mary snores and john sleeps",
    "and and",
    "john and mary sleeps",
)


def _grammar(mode: str) -> str:
    return GRAMMAR.replace("MODE", mode)


def _run(program, sentence: str) -> tuple:
    """A run's items with their weights, derivations, axioms, and goal items.

    Parameters
    ----------
    program : Program
        The program.
    sentence : str
        The sentence.

    Returns
    -------
    tuple
        The chart's weights, its applications, its axiom occurrences, and
        its goal items.
    """
    chart = program.deductions["Coord"](sentence.split())
    items = {item: float(weight.detach()) for item, weight in chart.chart.items()}
    applications = Counter(
        (rule, premises, item)
        for item in items
        for _, rule, premises in chart.derivations(item)
    )
    axioms = Counter(chart._result.axiom_occurrences)
    goals = sorted(map(repr, (item for item, _ in chart.goal_items)))
    return items, applications, axioms, goals


def _step(program) -> None:
    system = program.deductions["Coord"]
    optimizer = torch.optim.SGD(system.parameters(), lr=0.25)
    optimizer.zero_grad()
    loss = torch.zeros(())
    for sentence in SENTENCES[:4]:
        loss = loss - system(sentence.split()).goal_weight()
    loss.backward()
    optimizer.step()


def _agree(bounded, lazy, rel: float = 0.0) -> None:
    for sentence in SENTENCES:
        expected = _run(bounded, sentence)
        found = _run(lazy, sentence)
        assert found[0].keys() == expected[0].keys(), sentence
        for item, weight in expected[0].items():
            assert found[0][item] == pytest.approx(weight, rel=rel, abs=1e-9), (
                sentence,
                item,
            )
        assert found[1:] == expected[1:], sentence
        assert not any("__" in repr(item) for item in found[0]), sentence


def test_the_deduction_is_bounded_and_its_plan_specializes_rules() -> None:
    lazy = expand_lexical(parse(_grammar("lazy")), module_name="t", file_path="t.qvr")
    bounded = expand_lexical(
        parse(_grammar("bounded")), module_name="t", file_path="t.qvr"
    )
    (deduction,) = [s for s in lazy.module.statements if hasattr(s, "rules")]
    (written,) = [s for s in bounded.module.statements if hasattr(s, "rules")]
    assert deduction.atoms == written.atoms
    assert deduction.rules == written.rules
    assert [e.category for e in deduction.lexicon] == [
        e.category for e in written.lexicon
    ]
    plan = lazy.plans["Coord"]
    specialized = [r for r in plan.deduction.rules if r.weight_source is not None]
    assert specialized
    assert {r.weight_source.rule for r in specialized} == {"fwd", "bwd"}
    assert set(plan.sources.values()) == {"fwd", "bwd"}
    (placeholder,) = plan.placeholders
    assert placeholder.startswith("__lazy_")
    assert len(plan.placeholders[placeholder]) == 3


def test_lexical_expansion_equality_includes_the_agenda_plan() -> None:
    expansion = expand_lexical(
        parse(_grammar("lazy")), module_name="t", file_path="t.qvr"
    )
    plan = expansion.plans["Coord"]
    sources = dict(reversed(tuple(plan.sources.items())))
    reordered = plan.with_(sources=sources)
    recovered = pickle.loads(pickle.dumps(expansion))

    assert recovered == expansion
    assert hash(recovered) == hash(expansion)
    assert reordered == plan
    assert hash(reordered) == hash(plan)
    rule = next(iter(sources))
    sources[rule] = "other_rule"
    assert reordered == plan
    assert expansion.with_(plans={"Coord": plan.with_(sources=sources)}) != expansion


def test_lazy_and_bounded_charts_agree_within_the_bound() -> None:
    _agree(loads(_grammar("bounded")), loads(_grammar("lazy")))


def test_they_still_agree_after_a_gradient_step() -> None:
    bounded, lazy = loads(_grammar("bounded")), loads(_grammar("lazy"))
    _step(bounded)
    _step(lazy)
    _agree(bounded, lazy)
    names = {n for n, _ in lazy.deductions["Coord"].named_parameters()}
    assert not any("lazy" in n for n in names), names


def test_per_instance_weights_agree_after_a_gradient_step() -> None:
    # Each instance reads its own weight, the entry's family at its
    # instantiation; lazily, the placeholder weighs nothing and the rule
    # specialized to an instance reads that instance's weight.
    bounded, lazy = (
        loads(
            _grammar(mode).replace(
                "#[learnable, instantiate=", "#[learnable, per_instance, instantiate="
            )
        )
        for mode in ("bounded", "lazy")
    )
    _step(bounded)
    _step(lazy)
    _agree(bounded, lazy, rel=1e-6)
    systems = lazy.deductions
    assert isinstance(systems, dict)
    coordination = systems["Coord"]
    assert isinstance(coordination, DeductionSystem)
    stepped = {
        name: float(parameter.detach())
        for name, parameter in coordination.named_parameters()
        if "lexical__entry" in name
    }
    assert len(stepped) == 3
    assert len(set(stepped.values())) > 1, stepped


def test_the_reference_machine_agrees() -> None:
    bounded, lazy = loads(_grammar("bounded")), loads(_grammar("lazy"))
    for sentence in SENTENCES:
        tokens = sentence.split()
        expected = run_deduction(bounded.qiec, "Coord", tokens=tokens).weight
        found = run_deduction(lazy.qiec, "Coord", tokens=tokens).weight
        assert float(found) == pytest.approx(float(expected), abs=1e-12), sentence


def _binder_grammar(mode: str) -> str:
    """The coordination grammar with meanings in its items and a binder in "and"'s.

    Parameters
    ----------
    mode : str
        How "and" is instantiated.

    Returns
    -------
    str
        The grammar.
    """
    return (
        _grammar(mode)
        .replace("likes, and_c", "likes, and_c, Lam, App")
        .replace("    categories Arg", "    binders Lam\n    categories Arg")
        .replace(
            "span(I, K, Fwd(X, Y)), span(K, J, Y) |- span(I, J, X)",
            "span(I, K, Fwd(X, Y), F), span(K, J, Y, G) |- span(I, J, X, App(F, G))",
        )
        .replace(
            "span(I, K, Y), span(K, J, Bwd(X, Y)) |- span(I, J, X)",
            "span(I, K, Y, G), span(K, J, Bwd(X, Y), F) |- span(I, J, X, App(F, G))",
        )
        .replace("= and_c #[", "= Lam(z, App(and_c, z)) #[")
    )


def test_a_meaning_with_a_binder_travels_in_the_placeholder_item() -> None:
    bounded, lazy = loads(_binder_grammar("bounded")), loads(_binder_grammar("lazy"))
    _agree(bounded, lazy)


@pytest.mark.parametrize(
    ("rule", "semiring"),
    [
        ("rule pair : span(I, K, Y), span(K, J, Z) |- span(I, J, S)", None),
        # Every item is an X, Mark(S) among them, so the rule is a cycle,
        # which a closed semiring sums.
        ("rule mark : X |- Mark(S)", "Boolean"),
    ],
)
def test_an_unconstrained_premise_takes_each_instance_and_never_the_placeholder(
    rule: str, semiring: str | None
) -> None:
    # The premise is specialized to every instance, and the rule as written
    # never takes the placeholder item, so the lazy chart is the bounded one.
    header = "[start=S" if semiring is None else f"[semiring={semiring}, start=S"
    bounded, lazy = (
        loads(
            with_semiring(
                _grammar(mode)
                .replace("[start=S", header, 1)
                .replace("and_c\n", "and_c, Mark\n", 1)
                .replace("    lexicon\n", f"    {rule}\n    lexicon\n")
            )
        )
        for mode in ("bounded", "lazy")
    )
    # Specialized to each instance, the rule sums a goal's float32 weights
    # in the agenda's order rather than the bounded chart's, so a weight
    # agrees to float32 precision rather than to the bit.
    _agree(bounded, lazy, rel=1e-6)


def test_a_bare_variable_premise_fires_once_on_each_item() -> None:
    # A bare variable item is one presented rule per form; the term form's
    # instance takes terms only, so a span item is not taken twice.
    program = loads(
        with_semiring(
            _grammar("bounded")
            .replace("[start=S", "[semiring=Boolean, start=S", 1)
            .replace("and_c\n", "and_c, Mark\n", 1)
            .replace("    lexicon\n", "    rule mark : X |- Mark(S)\n    lexicon\n")
        )
    )
    _, applications, _, _ = _run(program, "john sleeps")
    marked = {
        premises: count
        for (rule, premises, _), count in applications.items()
        if rule == "mark"
    }
    assert (("span", 0, 1, ("atom", "NP")),) in marked
    assert (("Mark", ("atom", "S")),) in marked
    assert set(marked.values()) == {1}


def test_a_whole_item_held_inside_a_term_is_refused_where_it_meets_a_lazy_entry() -> (
    None
):
    source = (
        _grammar("lazy")
        .replace("and_c\n", "and_c, Mark\n", 1)
        .replace("    lexicon\n", "    rule mark : X |- Mark(X)\n    lexicon\n")
    )
    with pytest.raises(LexicalError, match="takes a whole item as X"):
        expand_lexical(parse(source), module_name="t", file_path="t.qvr")
    loads(source.replace("instantiate=lazy", "instantiate=bounded"))


def test_an_unknown_instantiation_is_refused() -> None:
    with pytest.raises(LexicalError, match="instantiate is bounded or lazy"):
        expand_lexical(parse(_grammar("eager")), module_name="t", file_path="t.qvr")


def test_an_infinite_set_without_a_bound_is_refused() -> None:
    source = _grammar("bounded").replace(" [start=S, depth=3]", " [start=S]")
    with pytest.raises(LexicalError, match="Conj, an infinite set"):
        expand_lexical(parse(source), module_name="t", file_path="t.qvr")


START = """object Word : FinSet 12

deduction D : Word -> Word [start=S, depth=3]
    atoms S, NP, span, Bwd, john, sleeps, it
    categories Cat = S, NP
    rule bwd : span(I, K, Y), span(K, J, Bwd(X, Y)) |- span(I, J, X) #[learnable]
    lexicon
        "john" : NP = john
        "sleeps" : Bwd(S, NP) = sleeps
        "it" : ∀ X in Cat. X = it #[learnable, instantiate=MODE]
"""
"""An entry one of whose instances is the start category."""


def test_an_instance_at_the_start_category_is_a_goal() -> None:
    bounded = loads(START.replace("MODE", "bounded"))
    lazy = loads(START.replace("MODE", "lazy"))
    for sentence in ("it", "it sleeps", "john sleeps"):
        expected = bounded.deductions["D"](sentence.split()).goal_weight()
        found = lazy.deductions["D"](sentence.split()).goal_weight()
        assert float(expected.detach()) > -1e300, sentence
        assert float(found.detach()) == pytest.approx(
            float(expected.detach()), abs=1e-12
        )


def test_the_words_of_one_entry_share_its_placeholder_item_once() -> None:
    several = GRAMMAR.replace('"and" :', '"and", "or" :')
    bounded = loads(several.replace("MODE", "bounded"))
    lazy = loads(several.replace("MODE", "lazy"))
    for sentence in ("john sleeps and snores", "john sleeps or mary snores"):
        expected = bounded.deductions["Coord"](sentence.split()).goal_weight()
        found = lazy.deductions["Coord"](sentence.split()).goal_weight()
        assert float(found.detach()) == pytest.approx(
            float(expected.detach()), abs=1e-12
        )


OPERATIONS = """
define no_vp_coordination(i : Int, k : Int, x : Coord.Item, y : Coord.Item, j : Int) : Bool !{} =
    case x motive => Bool
        Coord.Bwd(result, argument) =>
            case argument motive => Bool
                Coord.Bwd(inner, outer) =>
                    return false
                _ =>
                    return true
        _ =>
            return true

define mass(i : Int, k : Int, y : Coord.Item, j : Int, x : Coord.Item) : LogWeight !{} =
    case y motive => LogWeight
        Coord.NP =>
            return weight(log(0.5))
        _ =>
            return weight(log(0.25))
"""
"""A guard that refuses verb-phrase coordination and a weight read off a premise."""


def _operations_grammar(mode: str) -> str:
    return (
        _grammar(mode)
        .replace(
            "span(I, K, Fwd(X, Y)), span(K, J, Y) |- span(I, J, X) #[learnable]",
            "span(I, K, Fwd(X, Y)), span(K, J, Y) |- span(I, J, X) #[learnable, guard=no_vp_coordination]",
        )
        .replace(
            "span(I, K, Y), span(K, J, Bwd(X, Y)) |- span(I, J, X) #[learnable]",
            "span(I, K, Y), span(K, J, Bwd(X, Y)) |- span(I, J, X) #[weight=mass]",
        )
        + OPERATIONS
    )


def test_guards_and_computed_weights_read_the_fixed_variables() -> None:
    bounded = loads(_operations_grammar("bounded"))
    lazy = loads(_operations_grammar("lazy"))
    weights = {}
    for sentence in SENTENCES:
        tokens = sentence.split()
        expected = float(run_deduction(bounded.qiec, "Coord", tokens=tokens).weight)
        found = float(run_deduction(lazy.qiec, "Coord", tokens=tokens).weight)
        assert found == pytest.approx(expected, abs=1e-9), sentence
        weights[sentence] = expected
    assert weights["john sleeps and mary snores"] > -1e300
    assert weights["john sleeps and snores"] < -1e300
