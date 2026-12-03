"""The agenda's generated atoms never reach user code.

A lazily instantiated entry and a lexical rule applied in the chart run on
the agenda through atoms and rules of their own: placeholders, a wrapper
for lexical items, a lift, and rules specialized to placeholders. The
deduction every reader sees has none of them; its item family's
constructors are the written atoms, so a user's ``case`` over ``D.Item``
and a ``Quote`` morphism need no clause for a generated atom, and the
engine reads every run back as the deduction before its chart leaves it.
The tests pin that an exhaustive ``case`` with no wildcard and a ``Quote``
morphism with no wildcard compile, that both run on every item of a lazy
run with a chart lexical rule, that the quoted chart, its derivations, its
axiom occurrences, and its goal items equal those of the bounded run with
the rule compiled, and that skipping the reveal breaks both.
"""

from __future__ import annotations

from collections import Counter

import pytest
import torch

from quivers.dsl import loads
from quivers.program import Program
from quivers.qiec.evaluator import RuntimeConstructor
from quivers.qiec.module import QiecModule
from quivers.qiec.types import INT, TypeApplication
from quivers.stochastic.agenda import ChartReveal, ChartView, DeductionSystem

from tests.dsl.meta._support import as_int, plain, run

GRAMMAR = """object Word : FinSet 12

family Category : Type deriving (Eq)
    constructor Atom : String -> Category
    constructor Over : Category * Category -> Category
    constructor Under : Category * Category -> Category
    constructor Raised : Category -> Category
    constructor Spanned : Int * Int * Category * Category -> Category

meta define atom(constructor : String, label : String) : MorphClause !{} =
    return MorphClause(constructor, ValueCall("Atom", SeqCons(ValueString(label), SeqNil)))

meta define slash(constructor : String, image : String) : MorphClause !{} =
    return MorphClause(constructor, ValueCall(image, SeqCons(ValueVar("arg0"), SeqCons(ValueVar("arg1"), SeqNil))))

meta define coord_quote : Morph !{} =
    let s <- atom("Coord.S", "S")
    let np <- atom("Coord.NP", "NP")
    let fwd <- slash("Coord.Fwd", "Over")
    let bwd <- slash("Coord.Bwd", "Under")
    let lift = MorphClause("Coord.Lift", ValueCall("Raised", SeqCons(ValueVar("arg0"), SeqNil)))
    let span = MorphClause("Coord.span", ValueCall("Spanned", SeqCons(ValueVar("arg0"), SeqCons(ValueVar("arg1"), SeqCons(ValueVar("arg2"), SeqCons(ValueVar("arg3"), SeqNil))))))
    let john <- atom("Coord.john", "john")
    let mary <- atom("Coord.mary", "mary")
    let sleeps <- atom("Coord.sleeps", "sleeps")
    let snores <- atom("Coord.snores", "snores")
    let and_c <- atom("Coord.and_c", "and")
    return Morph(SeqCons(s, SeqCons(np, SeqCons(fwd, SeqCons(bwd, SeqCons(lift, SeqCons(span, SeqCons(john, SeqCons(mary, SeqCons(sleeps, SeqCons(snores, SeqCons(and_c, SeqNil))))))))))))

deduction Coord : Word -> Word [start=S, depth=4] deriving (Eq, Show, Quote[Category via coord_quote])
    atoms S, NP, span, Fwd, Bwd, Lift, john, mary, sleeps, snores, and_c
    categories Arg = NP
    categories Conj = S, Bwd(Conj, Arg)
    lexical rule raise : span(I, J, NP, x) |- span(I, J, Fwd(S, Bwd(S, NP)), Lift(x)) #[learnable, mode=RULE]
    rule fwd : span(I, K, Fwd(X, Y), F), span(K, J, Y, G) |- span(I, J, X, F) #[learnable]
    rule bwd : span(I, K, Y, G), span(K, J, Bwd(X, Y), F) |- span(I, J, X, F) #[learnable]
    lexicon
        "john" : NP = john #[learnable]
        "mary" : NP = mary
        "sleeps" : Bwd(S, NP) = sleeps
        "snores" : Bwd(S, NP) = snores
        "and" : ∀ X in Conj. Fwd(Bwd(X, X), X) = and_c #[learnable, instantiate=MODE]

define rank(x : Coord.Item) : Int !{} =
    case x motive => Int
        Coord.S =>
            return 0
        Coord.NP =>
            return 1
        Coord.span(i, j, category, form) =>
            return 2
        Coord.Fwd(result, argument) =>
            return 3
        Coord.Bwd(result, argument) =>
            return 4
        Coord.Lift(form) =>
            return 5
        Coord.john =>
            return 6
        Coord.mary =>
            return 7
        Coord.sleeps =>
            return 8
        Coord.snores =>
            return 9
        Coord.and_c =>
            return 10
"""
"""Lazy or bounded coordination beside type raising applied in the chart or
compiled, with a ``Quote`` morphism and an exhaustive ``case`` over the
items, neither with a wildcard."""

SENTENCES = (
    "john sleeps and mary snores",
    "john sleeps and snores",
    "and and",
    "mary snores and john sleeps and mary snores",
)


def _program(mode: str, rule: str) -> Program:
    """The grammar with "and" instantiated by `mode` and raising applied by `rule`.

    Parameters
    ----------
    mode : str
        ``bounded`` or ``lazy``.
    rule : str
        ``compile`` or ``chart``.

    Returns
    -------
    Program
        The compiled program.
    """
    return loads(GRAMMAR.replace("MODE", mode).replace("RULE", rule))


def _module(program: Program) -> QiecModule:
    """A program's checked module.

    Parameters
    ----------
    program : Program
        The program.

    Returns
    -------
    QiecModule
        Its module.
    """
    module = program.qiec
    assert module is not None
    return module


def _system(program: Program) -> DeductionSystem:
    """A program's deduction ``Coord``.

    Parameters
    ----------
    program : Program
        The program.

    Returns
    -------
    DeductionSystem
        The deduction.
    """
    deductions = getattr(program, "deductions")
    assert isinstance(deductions, dict)
    system = deductions["Coord"]
    assert isinstance(system, DeductionSystem)
    return system


def _chart(program: Program, sentence: str) -> ChartView:
    """A program's run of ``Coord`` on a sentence.

    Parameters
    ----------
    program : Program
        The program.
    sentence : str
        The sentence.

    Returns
    -------
    ChartView
        The run's chart.
    """
    chart = _system(program)(sentence.split())
    assert isinstance(chart, ChartView)
    return chart


def _value(module: QiecModule, item) -> RuntimeConstructor:
    """A chart item as a value of ``Coord.Item``.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    item : tuple
        A chart item or one of its parts.

    Returns
    -------
    RuntimeConstructor
        The value.

    Raises
    ------
    LookupError
        If the item names an atom that is no constructor of the family.
    """
    (family,) = [f for f in module.families if f.name == "Coord.Item"]
    by_name = {
        c.name: c for c in module.constructors if c.id in frozenset(family.constructors)
    }
    result_type = TypeApplication(constructor=family.type_constructor)

    def convert(part) -> RuntimeConstructor:
        label, fields = (part[1], ()) if part[0] == "atom" else (part[0], part[1:])
        constructor = by_name.get(f"Coord.{label}")
        if constructor is None:
            raise LookupError(f"{label!r} is no constructor of Coord.Item")
        return RuntimeConstructor(
            constructor=constructor.id,
            static_arguments=(),
            fields=tuple(
                torch.tensor(value, dtype=torch.int64)
                if declared.type == INT
                else convert(value)
                for declared, value in zip(constructor.fields, fields, strict=True)
            ),
            result_type=result_type,
        )

    return convert(item)


def _quoted(program: Program, sentence: str):
    """A run's chart, derivations, axiom occurrences, and goal items, quoted.

    Parameters
    ----------
    program : Program
        The program.
    sentence : str
        The sentence.

    Returns
    -------
    tuple
        Each item's quotation with its weight, each application's rule with
        its premises' and conclusion's quotations, the axiom occurrences'
        quotations, and the goal items' quotations.
    """
    module = _module(program)
    chart = _chart(program, sentence)
    memo: dict = {}

    def quote(item):
        if item not in memo:
            memo[item] = plain(run(module, "Coord.Item.quote", _value(module, item)))
        return memo[item]

    items = {
        quote(item): float(weight.detach()) for item, weight in chart.chart.items()
    }
    applications = Counter(
        (rule, tuple(quote(p) for p in premises), quote(item))
        for item, _ in chart.chart.items()
        for _, rule, premises in chart.derivations(item)
    )
    axioms = Counter(quote(item) for item in chart._result.axiom_occurrences)
    goals = sorted(repr(quote(item)) for item, _ in chart.goal_items)
    return items, applications, axioms, goals


def _agree(expected, found) -> None:
    """Assert two quoted runs are one run.

    Parameters
    ----------
    expected : tuple
        The bounded run, quoted.
    found : tuple
        The lazy run, quoted.
    """
    items, applications, axioms, goals = found
    assert items.keys() == expected[0].keys()
    for item, weight in expected[0].items():
        assert items[item] == pytest.approx(weight, abs=1e-9), item
    assert applications == expected[1]
    assert axioms == expected[2]
    assert goals == expected[3]


@pytest.mark.parametrize("rule", ["compile", "chart"])
def test_the_item_family_has_only_the_written_atoms(rule: str) -> None:
    module = _module(_program("lazy", rule))
    (family,) = [f for f in module.families if f.name == "Coord.Item"]
    names = {
        c.name for c in module.constructors if c.id in frozenset(family.constructors)
    }
    assert names == {
        f"Coord.{atom}"
        for atom in ("S NP span Fwd Bwd Lift john mary sleeps snores and_c".split())
    }


@pytest.mark.parametrize("rule", ["compile", "chart"])
def test_an_exhaustive_case_runs_on_every_item_of_a_lazy_run(rule: str) -> None:
    program = _program("lazy", rule)
    module = _module(program)
    for sentence in SENTENCES:
        for item, _ in _chart(program, sentence).chart.items():
            ranks = [
                as_int(run(module, "rank", _value(module, part)))
                for part in (item, *item[3:])
            ]
            assert ranks[0] == 2 and ranks[1] in {0, 1, 3, 4}, item
            assert ranks[2] in {5, 6, 7, 8, 9, 10}, item


def test_a_lazy_run_with_a_chart_rule_quotes_as_the_bounded_compiled_run() -> None:
    bounded, lazy = _program("bounded", "compile"), _program("lazy", "chart")
    for sentence in SENTENCES:
        _agree(_quoted(bounded, sentence), _quoted(lazy, sentence))


def test_they_still_agree_after_a_gradient_step() -> None:
    bounded, lazy = _program("bounded", "compile"), _program("lazy", "chart")
    for program in (bounded, lazy):
        system = _system(program)
        optimizer = torch.optim.SGD(system.parameters(), lr=0.25)
        optimizer.zero_grad()
        loss = torch.zeros(())
        for sentence in SENTENCES[:2]:
            loss = loss - _chart(program, sentence).goal_weight()
        loss.backward()
        optimizer.step()
    for sentence in SENTENCES:
        _agree(_quoted(bounded, sentence), _quoted(lazy, sentence))


def test_skipping_the_reveal_hands_out_generated_atoms(monkeypatch) -> None:
    bounded, lazy = _program("bounded", "compile"), _program("lazy", "chart")
    sentence = SENTENCES[0]
    expected = _quoted(bounded, sentence)
    monkeypatch.setattr(ChartReveal, "result", lambda self, result, rules, goal: result)
    with pytest.raises(LookupError, match="is no constructor of Coord.Item"):
        _quoted(lazy, sentence)
    chart = _chart(lazy, sentence)
    assert any("__" in repr(item) for item, _ in chart.chart.items())
    monkeypatch.undo()
    _agree(expected, _quoted(lazy, sentence))
