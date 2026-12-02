"""Lazy instantiation agrees with bounded instantiation within the bound.

A lazily instantiated entry puts one uninstantiated item per token in the
chart, and the rules that can take it are specialized, so an instance is
built only where a rule uses it. The tests pin that every item the lazy
chart derives has the bounded chart's weight, that the bounded chart holds
nothing else but the instances themselves, before and after a gradient
step (a specialized rule reads its source rule's weight on the source's
bindings), that the reference machine agrees, and what lazy instantiation
refuses.
"""

from __future__ import annotations

import pytest
import torch

from quivers.dsl import loads, parse
from quivers.dsl.lexical import LexicalError, expand_lexical
from quivers.qiec.program_runtime import run_deduction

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


def _items(program, sentence: str) -> dict:
    chart = program.deductions["Coord"](sentence.split())
    return {item: float(weight.detach()) for item, weight in chart.chart.items()}


def _instance_axiom(item) -> bool:
    """Whether a chart item is an instance of "and" over one token."""
    category = item[3]
    return (
        item[2] == item[1] + 1
        and isinstance(category, tuple)
        and len(category) == 3
        and category[0] == "Fwd"
        and category[1] == ("Bwd", category[2], category[2])
    )


def _placeholder(item) -> bool:
    return "__lazy_" in repr(item)


def _step(program) -> None:
    system = program.deductions["Coord"]
    optimizer = torch.optim.SGD(system.parameters(), lr=0.25)
    optimizer.zero_grad()
    loss = torch.zeros(())
    for sentence in SENTENCES[:4]:
        loss = loss - system(sentence.split()).goal_weight()
    loss.backward()
    optimizer.step()


def _agree(bounded, lazy) -> None:
    for sentence in SENTENCES:
        expected = _items(bounded, sentence)
        found = _items(lazy, sentence)
        derived = {i: w for i, w in found.items() if not _placeholder(i)}
        kept = {i: w for i, w in expected.items() if not _instance_axiom(i)}
        assert derived.keys() == kept.keys(), sentence
        for item, weight in kept.items():
            assert derived[item] == pytest.approx(weight, abs=1e-9), (sentence, item)


def test_lazy_specializes_rules_and_adds_one_item_per_token() -> None:
    module = expand_lexical(parse(_grammar("lazy")), module_name="t", file_path="t.qvr")
    (deduction,) = [s for s in module.module.statements if hasattr(s, "rules")]
    ands = [e for e in deduction.lexicon if "and" in e.words]
    assert len(ands) == 1
    specialized = [r for r in deduction.rules if r.weight_source is not None]
    assert specialized
    assert {r.weight_source.rule for r in specialized} == {"fwd", "bwd"}


def test_lazy_and_bounded_charts_agree_within_the_bound() -> None:
    _agree(loads(_grammar("bounded")), loads(_grammar("lazy")))


def test_they_still_agree_after_a_gradient_step() -> None:
    bounded, lazy = loads(_grammar("bounded")), loads(_grammar("lazy"))
    _step(bounded)
    _step(lazy)
    _agree(bounded, lazy)
    names = {n for n, _ in lazy.deductions["Coord"].named_parameters()}
    assert not any("lazy" in n for n in names), names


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


def test_a_rule_that_would_take_the_uninstantiated_item_is_refused() -> None:
    source = _grammar("lazy").replace(
        "    lexicon\n",
        "    rule pair : span(I, K, Y), span(K, J, Z) |- span(I, J, S)\n    lexicon\n",
    )
    with pytest.raises(LexicalError, match="rule 'pair' takes an item whose category"):
        expand_lexical(parse(source), module_name="t", file_path="t.qvr")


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
