"""Lexical rules, compiled into the lexicon or applied in the chart.

Type raising ``NP => S / (S \\ NP)`` gives every noun phrase a second,
raised entry. Compiled, the raised entries are part of the lexicon, each
weighing its source entry times the rule's weight; in the chart, the rule
is a weighted unary rule over lexical items. The tests pin that the two
give the same goal weights on both engines, before and after a gradient
step, that the rule's one learned weight receives a gradient either way,
that a chart lexical rule never applies to a derived item, and what is
refused.
"""

from __future__ import annotations

import pytest
import torch

from quivers.dsl import loads, parse
from quivers.dsl.lexical import LexicalError, expand_lexical
from quivers.qiec.program_runtime import run_deduction

GRAMMAR = """object Word : FinSet 12

deduction Raise : Word -> Word [start=S, depth=4]
    atoms S, NP, N, span, Fwd, Bwd, App, Lift, john, mary, the, dog, sleeps, sees
    lexical rule raise : span(I, J, NP, x) |- span(I, J, Fwd(S, Bwd(S, NP)), Lift(x)) #[learnable, mode=MODE]
    rule fwd : span(I, K, Fwd(X, Y), F), span(K, J, Y, G) |- span(I, J, X, App(F, G)) #[learnable]
    rule bwd : span(I, K, Y, G), span(K, J, Bwd(X, Y), F) |- span(I, J, X, App(F, G)) #[learnable]
    lexicon
        "john" : NP = john #[learnable]
        "mary" : NP = mary #[learnable]
        "the" : Fwd(NP, N) = the
        "dog" : N = dog
        "sleeps" : Bwd(S, NP) = sleeps
        "sees" : Fwd(Bwd(S, NP), NP) = sees
"""
"""Type raising as a lexical rule, compiled or in the chart."""

SENTENCES = ("john sleeps", "john sees mary", "the dog sleeps", "mary sleeps")


def _grammar(mode: str) -> str:
    return GRAMMAR.replace("MODE", mode)


def _goals(program) -> list[float]:
    system = program.deductions["Raise"]
    return [float(system(s.split()).goal_weight().detach()) for s in SENTENCES]


def _family(program) -> torch.nn.Parameter:
    (parameter,) = [
        p
        for name, p in program.deductions["Raise"].named_parameters()
        if "lexical__rule__raise" in name
    ]
    return parameter


def _step(program) -> None:
    system = program.deductions["Raise"]
    optimizer = torch.optim.SGD(system.parameters(), lr=0.2)
    optimizer.zero_grad()
    loss = torch.zeros(())
    for sentence in SENTENCES:
        loss = loss - system(sentence.split()).goal_weight()
    loss.backward()
    optimizer.step()


def test_compiling_adds_one_raised_entry_per_noun_phrase() -> None:
    module = expand_lexical(
        parse(_grammar("compile")), module_name="t", file_path="t.qvr"
    ).module
    (deduction,) = [s for s in module.statements if hasattr(s, "lexicon")]
    raised = [e for e in deduction.lexicon if "__lexical_rule_raise" in e.weights]
    assert sorted(w for e in raised for w in e.words) == ["john", "mary"]
    assert all(e.lf.func == "Lift" for e in raised)


def test_compiled_and_chart_rules_give_the_same_goal_weights() -> None:
    compiled, charted = loads(_grammar("compile")), loads(_grammar("chart"))
    assert _goals(charted) == pytest.approx(_goals(compiled), abs=1e-9)
    _step(compiled)
    _step(charted)
    assert _goals(charted) == pytest.approx(_goals(compiled), abs=1e-9)
    assert float(_family(compiled)) == pytest.approx(float(_family(charted)))
    assert float(_family(compiled)) != 0.0


@pytest.mark.parametrize("mode", ["compile", "chart"])
def test_the_lexical_rule_weight_receives_a_gradient(mode: str) -> None:
    program = loads(_grammar(mode))
    family = _family(program)
    goal = program.deductions["Raise"]("john sleeps".split()).goal_weight()
    goal.backward()
    assert family.grad is not None and float(family.grad) != 0.0


@pytest.mark.parametrize("mode", ["compile", "chart"])
def test_the_reference_machine_agrees(mode: str) -> None:
    program = loads(_grammar(mode))
    for sentence, expected in zip(SENTENCES, _goals(program), strict=True):
        run = run_deduction(program.qiec, "Raise", tokens=sentence.split())
        assert float(run.weight) == pytest.approx(expected, abs=1e-6), sentence


def test_a_chart_lexical_rule_never_applies_to_a_derived_item() -> None:
    program = loads(_grammar("chart"))
    chart = program.deductions["Raise"]("the dog sleeps".split())
    raised = [
        item
        for item, _ in chart.chart.items()
        if item[0] == "span"
        and item[3] == ("Fwd", ("atom", "S"), ("Bwd", ("atom", "S"), ("atom", "NP")))
    ]
    assert raised == []


def test_a_lexical_rule_that_changes_its_span_is_refused() -> None:
    source = _grammar("compile").replace(
        "|- span(I, J, Fwd(S, Bwd(S, NP)), Lift(x))",
        "|- span(J, I, Fwd(S, Bwd(S, NP)), Lift(x))",
    )
    with pytest.raises(LexicalError, match="keeps its item's span"):
        expand_lexical(parse(source), module_name="t", file_path="t.qvr")


def test_a_chart_lexical_rule_beside_an_unconstrained_rule_is_refused() -> None:
    source = _grammar("chart").replace(
        "    lexicon\n",
        "    rule wrap : span(I, J, Y, F) |- span(I, J, Fwd(S, Y), F)\n    lexicon\n",
    )
    with pytest.raises(LexicalError, match="rule 'wrap' takes an item whose category"):
        expand_lexical(parse(source), module_name="t", file_path="t.qvr")


def test_an_unknown_lexical_rule_option_is_refused() -> None:
    source = _grammar("compile").replace("#[learnable, mode=compile]", "#[weight=2]")
    with pytest.raises(LexicalError, match="unknown option 'weight'"):
        expand_lexical(parse(source), module_name="t", file_path="t.qvr")


LAZY_CHART = """object Word : FinSet 12

deduction Coord : Word -> Word [start=S, depth=4]
    atoms S, NP, span, Fwd, Bwd, Lift, john, mary, sleeps, snores, and_c
    categories Arg = NP
    categories Conj = S, Bwd(Conj, Arg)
    lexical rule raise : span(I, J, NP, x) |- span(I, J, Fwd(S, Bwd(S, NP)), Lift(x)) #[learnable, mode=chart]
    rule fwd : span(I, K, Fwd(X, Y), F), span(K, J, Y, G) |- span(I, J, X, F) #[learnable]
    rule bwd : span(I, K, Y, G), span(K, J, Bwd(X, Y), F) |- span(I, J, X, F) #[learnable]
    lexicon
        "john" : NP = john
        "mary" : NP = mary
        "sleeps" : Bwd(S, NP) = sleeps
        "snores" : Bwd(S, NP) = snores
        "and" : ∀ X in Conj. Fwd(Bwd(X, X), X) = and_c #[learnable, instantiate=MODE]
"""
"""Lazy coordination beside a lexical rule applied in the chart."""


def test_lazy_instantiation_composes_with_chart_lexical_rules() -> None:
    bounded = loads(LAZY_CHART.replace("MODE", "bounded"))
    lazy = loads(LAZY_CHART.replace("MODE", "lazy"))
    for sentence in ("john sleeps and mary snores", "john sleeps and snores"):
        expected = bounded.deductions["Coord"](sentence.split()).goal_weight()
        found = lazy.deductions["Coord"](sentence.split()).goal_weight()
        assert float(expected) > -1e300, sentence
        assert float(found) == pytest.approx(float(expected), abs=1e-9), sentence
        run = run_deduction(lazy.qiec, "Coord", tokens=sentence.split()).weight
        assert float(run) == pytest.approx(float(expected), abs=1e-6), sentence
