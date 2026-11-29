"""Ground lexical category dependencies keep their complete typed terms."""

import pytest

from quivers.dsl import Compiler, parse
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import DeductionOutcomes, QiecModule, run_program

_GRAMMAR = """\
object Token : FinSet 1
object Result : Real 1

deduction Chain : Token -> Token [semiring=LogProb, start=S]
    atoms span, S, Wrap, E, lex
    rule epsilon : |- span(0, 0, E, lex)
    rule peel : span(I, K, E, lex), span(K, J, Wrap(Wrap(S)), lex) |- span(I, J, Wrap(S), lex)
    rule close : span(I, J, Wrap(S), lex) |- span(I, J, S, lex)
    lexicon
        "x" : Wrap(Wrap(S)) = lex
"""
_PROGRAM = """\
define mass(rows : Chain__Outcomes) : Real !{} =
    case rows motive => Real
        Chain__outcome_end =>
            return 0.0
        Chain__outcome_entry(key, weight, tail) =>
            return exp(weight)

program check : Token -> Result
    let rows = parse_outcomes(Chain, sentence, "item")
    let result <- mass(rows)
    return result

export check
"""


def test_ground_rank_accounts_for_the_equal_width_binary_edge():
    module = Compiler(parse(_GRAMMAR + _PROGRAM)).qiec_module
    assert isinstance(module, QiecModule)
    descriptor = next(
        h.foreign for h in module.handlers if isinstance(h.foreign, DeductionOutcomes)
    )
    assert descriptor.span_order.nullable
    assert descriptor.span_order.height == 2
    assert descriptor.span_order.unary_height == 1
    assert descriptor.span_order.maximum_arity == 2
    observed = run_program(module, "check", data={"sentence": ("x",)}, sites={})
    # The one lexical leaf combines with epsilon at (0,0), then closes.
    assert float(observed.value) == 1


@pytest.mark.parametrize(
    ("rule", "message"),
    [
        (
            "rule rise : span(I, J, Wrap(S), lex) |- span(I, J, Wrap(Wrap(S)), lex)",
            "equal-width category heads must be acyclic",
        ),
        (
            "rule free : span(I, J, Wrap(Wrap(X)), lex) |- span(I, J, Wrap(X), lex)",
            "equal-width category heads must be acyclic",
        ),
    ],
)
def test_ground_certificate_leaves_real_cycles_and_uninstantiated_patterns_refused(
    rule, message
):
    source = _GRAMMAR.replace("    lexicon", "    " + rule + "\n    lexicon")
    with pytest.raises(QiecDiagnosticError, match=message):
        Compiler(parse(source + _PROGRAM)).qiec_module


def test_ground_certificate_does_not_expand_a_category_depth_bound():
    bounded = _GRAMMAR.replace("start=S]", "start=S, depth=2]")
    with pytest.raises(
        QiecDiagnosticError, match="do not yet support a category depth bound"
    ):
        Compiler(parse(bounded + _PROGRAM)).qiec_module
