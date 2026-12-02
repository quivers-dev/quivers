"""Semantic CCG quotes application-only charts and charts with bound variables."""

from __future__ import annotations

import pytest

from quivers.dsl import loads


@pytest.mark.parametrize(
    ("reified", "combinators", "lexical_meaning", "quoted_lexical_meaning"),
    [
        ("Reified", "Application", "bark", 'M.Atom("bark")'),
        (
            "ReifiedBinding",
            "HarmonicComposition[n <= 1]",
            "Lam(x, App(bark, x))",
            'M.Abstract(M.Bound(0), M.Apply(M.Atom("bark"), M.Bound(0)))',
        ),
    ],
    ids=["application-only", "bound-variable"],
)
def test_chart_meanings_quote_at_their_binding_signature(
    reified: str, combinators: str, lexical_meaning: str, quoted_lexical_meaning: str
) -> None:
    program = loads(
        f"""import std.grammar.ccg.semantics as M
import std.semiring

object Term : FinSet 8

deduction signature English
    extends M.Semantic
    atoms NP

meta define english : Morph !{{}} =
    let category <- M.atoms("English", SeqCons("NP", SeqNil))
    let words <- M.atoms("Grammar", SeqCons("kim", SeqCons("bark", SeqNil)))
    let clauses <- seq_append[MorphClause](category, words)
    return Morph(clauses)

deduction Grammar[W = std.semiring.Counting] : Term -> Term [start=S, depth=4] deriving (Quote[M.Sign via english])
    extends English, M.{reified}, M.{combinators}
    atoms kim, bark
    lexicon
        "Kim" : NP = kim
        "barks" : Bwd(S, NP) = {lexical_meaning}

export define has_expected_quote(item : Grammar.Item) : Bool !{{}} =
    let sign <- Grammar.Item.quote(item)
    let expected = M.Spanned(M.Atom("S"), M.Apply({quoted_lexical_meaning}, M.Atom("kim")))
    let equal <- M.Sign.eq(sign, expected)
    return equal
"""
    )
    chart = program.deductions["Grammar"](["Kim", "barks"])
    ((item, weight),) = chart.goal_items
    assert int(weight) == 1
    value = program.chart_item("Grammar", item)
    assert bool(program.run("has_expected_quote", value).value)
