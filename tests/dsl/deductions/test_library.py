"""Signatures, schemata, and lexicons shared from another module.

A library module exports a deduction signature with rule schemata and a
lexicon module typed against it; a deduction in another module extends the
signature through its import, restricts its schemata, and takes the
lexicon. Names resolve through the module system, so the parts are
identified by their module of origin.
"""

from __future__ import annotations

import pytest

from quivers.dsl import loads
from quivers.dsl.ast_nodes import DeductionDecl
from quivers.dsl.deduction_composition import compose_deductions
from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.testing.runner import check_module, run_test
from tests._qvr_outcomes import outcome

LIBRARY = """\
export index Dir = Fwd | Bwd

export deduction signature Combinators
    atoms S, NP, N, Fwd, Bwd, span
    rule forward[n : Nat, e : Dir] : span(I, K, Fwd(X, Y)), span(K, J, Y |e Z ... n) |- span(I, J, X |e Z ... n)
    rule backward[n : Nat, e : Dir] : span(I, K, Y |e Z ... n), span(K, J, Bwd(X, Y)) |- span(I, J, X |e Z ... n)
    rules forward[n <= 2] where n > 0 || e == Fwd, backward[n <= 2] where n > 0 || e == Bwd

export lexicon Words for Combinators
    atoms the, dog, barks
    "the" : Fwd(NP, N) = the
    "dog" : N = dog
    "barks" : Bwd(S, NP) = barks
"""

ROOT = """\
import grammar.ccg as C

object Word : FinSet 8

deduction G : Word -> Word [start=S, depth=4]
    extends C.Combinators[n <= 1]
    lexicon C.Words
"""


def _composed() -> DeductionDecl:
    """The root's deduction, composed in the flat program."""
    flat = interpret_source(ROOT, loader=MappingLoader({"grammar.ccg": LIBRARY}))
    (deduction,) = [
        statement
        for statement in compose_deductions(flat.module).statements
        if isinstance(statement, DeductionDecl)
    ]
    return deduction


def test_an_imported_signature_is_extended_and_restricted() -> None:
    deduction = _composed()
    assert [rule.name for rule in deduction.rules] == [
        "forward_0_Fwd",
        "forward_1_Fwd",
        "forward_1_Bwd",
        "backward_0_Bwd",
        "backward_1_Fwd",
        "backward_1_Bwd",
    ]
    origins = {origin.symbol: origin.origin for origin in deduction.origins}
    assert origins["Fwd"] == "grammar.ccg:Combinators"
    assert origins["dog"] == "grammar.ccg:Words"
    assert [entry.words for entry in deduction.lexicon] == [
        ("the",),
        ("dog",),
        ("barks",),
    ]


def test_a_program_over_an_imported_grammar_runs() -> None:
    program = loads(ROOT, modules={"grammar.ccg": LIBRARY})
    deductions = getattr(program, "deductions")
    assert isinstance(deductions, dict) and "G" in deductions
    view = deductions["G"](["the", "dog", "barks"])
    assert float(view.goal_weight().detach()) == pytest.approx(0.0)


QUOTING_LIBRARY = """\
export family Category : Type deriving (Eq)
    constructor Atom : String -> Category
    constructor Over : Category * Category -> Category
    constructor Spanned : Int * Int * Category -> Category

meta define categorial_quote : Morph !{} =
    let s = MorphClause("Categorial.S", ValueCall("grammar.cat:Atom", SeqCons(ValueString("S"), SeqNil)))
    let np = MorphClause("Categorial.NP", ValueCall("grammar.cat:Atom", SeqCons(ValueString("NP"), SeqNil)))
    let fwd = MorphClause("Categorial.Fwd", ValueCall("grammar.cat:Over", SeqCons(ValueVar("arg0"), SeqCons(ValueVar("arg1"), SeqNil))))
    let span = MorphClause("Categorial.span", ValueCall("grammar.cat:Spanned", SeqCons(ValueVar("arg0"), SeqCons(ValueVar("arg1"), SeqCons(ValueVar("arg2"), SeqNil)))))
    return Morph(SeqCons(s, SeqCons(np, SeqCons(fwd, SeqCons(span, SeqNil)))))

export deduction signature Categorial deriving (Quote[Category via categorial_quote])
    atoms S, NP, Fwd, span
    rule forward : span(I, K, Fwd(X, Y)), span(K, J, Y) |- span(I, J, X)
"""

QUOTING_ROOT = """\
import grammar.cat as C

object Word : FinSet 4

meta define words_quote : Morph !{} =
    let dog = MorphClause("G.dog", ValueCall("grammar.cat:Atom", SeqCons(ValueString("dog"), SeqNil)))
    return Morph(SeqCons(dog, SeqNil))

deduction G : Word -> Word [start=S, depth=3] deriving (Quote[C.Category via words_quote])
    extends C.Categorial
    atoms dog
    lexicon
        "the" : Fwd(S, NP) = dog
        "dog" : NP = dog
"""


def test_an_imported_core_reifies_and_its_law_is_generated_and_holds() -> None:
    flat = interpret_source(
        QUOTING_ROOT, loader=MappingLoader({"grammar.cat": QUOTING_LIBRARY})
    )
    expansion = expand_meta(flat.module, module_name="root", file_path="root.qvr")
    laws = [test for test in expansion.module.tests if test.kind == "property"]
    assert [law.name for law in laws] == [
        "quote of grammar.cat.Categorial.Item is natural along its inclusion into "
        "G.Item"
    ]
    checked = check_module(expansion.module, "root.qvr")
    assert outcome(run_test(checked, laws[0])) == "passed"
