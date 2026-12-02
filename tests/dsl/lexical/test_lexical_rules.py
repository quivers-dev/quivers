"""Lexical rules, compiled into the lexicon or applied in the chart.

Type raising ``NP => S / (S \\ NP)`` gives every noun phrase a second,
raised entry. Compiled, the raised entries are part of the lexicon, each
weighing its source entry times the rule's weight; in the chart, the rule
is a weighted unary rule over lexical items. The tests pin that the two
give the same goal weights on both engines, before and after a gradient
step, that the rule's one learned weight receives a gradient either way,
that a chart lexical rule never applies to a derived item, that a rule
whose premise category is a bare variable takes the lexical items the
compiled rule gives and no item of the chart's own, that a bounded chain of
chart rules is the compiled chain, and what is refused.
"""

from __future__ import annotations

from collections import Counter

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


def _chart(program, sentence: str) -> tuple:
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
    chart = program.deductions["Raise"](sentence.split())
    items = {item: float(weight.detach()) for item, weight in chart.chart.items()}
    applications = Counter(
        (rule, tuple(premises), item)
        for item in items
        for _, rule, premises in chart.derivations(item)
    )
    axioms = Counter(chart._result.axiom_occurrences)
    goals = sorted(map(repr, (item for item, _ in chart.goal_items)))
    return items, applications, axioms, goals


def test_an_unconstrained_rule_beside_a_chart_lexical_rule_takes_lifted_items_only() -> (
    None
):
    # The wrapped lexical item is the plan's, so ``wrap`` takes the lifted
    # copy and the raised entry alone, exactly as beside the compiled rule.
    rule = "    rule wrap : span(I, J, Y, F) |- span(I, J, Fwd(S, Y), F)\n    lexicon\n"
    compiled = loads(_grammar("compile").replace("    lexicon\n", rule))
    charted = loads(_grammar("chart").replace("    lexicon\n", rule))
    for sentence in SENTENCES:
        expected, found = _chart(compiled, sentence), _chart(charted, sentence)
        assert found[0].keys() == expected[0].keys(), sentence
        for item, weight in expected[0].items():
            assert found[0][item] == pytest.approx(weight, abs=1e-6), (sentence, item)
        assert found[1:] == expected[1:], sentence
        assert any(rule == "wrap" for rule, _, _ in found[1]), sentence
        assert not any("__" in repr(item) for item in found[0]), sentence


def _chained(mode: str) -> str:
    """The grammar with a second lexical rule raising takes the output of, bound two.

    Parameters
    ----------
    mode : str
        ``compile`` or ``chart``.

    Returns
    -------
    str
        The source: a bare noun is a noun phrase, which raising then raises.
    """
    return (
        _grammar(mode)
        .replace(f"#[learnable, mode={mode}]", f"#[learnable, mode={mode}, bound=2]")
        .replace(
            "    rule fwd",
            "    lexical rule bare : span(I, J, N, x) |- span(I, J, NP, x) "
            f"#[mode={mode}]\n    rule fwd",
        )
    )


def test_a_bounded_chain_of_chart_lexical_rules_is_the_compiled_chain() -> None:
    compiled, charted = loads(_chained("compile")), loads(_chained("chart"))
    sentences = ("dog sleeps", "john sees dog", "the dog sleeps")
    # The reference machine reads the declared initial weights, so the goals
    # are compared with it before a step moves the learned ones. Running
    # both programs first also gives each the same rule weights to step.
    for sentence in sentences:
        run = run_deduction(charted.qiec, "Raise", tokens=sentence.split())
        for program in (compiled, charted):
            goal = program.deductions["Raise"](sentence.split()).goal_weight()
            assert float(goal.detach()) == pytest.approx(float(run.weight), abs=1e-6)
    _step(compiled)
    _step(charted)
    for sentence in sentences:
        expected, found = _chart(compiled, sentence), _chart(charted, sentence)
        assert found[0].keys() == expected[0].keys(), sentence
        for item, weight in expected[0].items():
            assert found[0][item] == pytest.approx(weight, abs=1e-6), (sentence, item)
        assert found[1:] == expected[1:], sentence
    # The raised bare noun is two chart applications deep: "dog" is an N,
    # bare makes it an NP, and raise raises that.
    raised = ("Fwd", ("atom", "S"), ("Bwd", ("atom", "S"), ("atom", "NP")))
    items = _chart(charted, "dog sleeps")[0]
    assert any(item[3] == raised for item in items)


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
