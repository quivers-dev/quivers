"""What lexicon expansion refuses: ill-typed meanings, bad sets, bad templates.

Each test builds a module that one change makes wrong and pins the
refusal's message, so a check that stops refusing fails here.
"""

from __future__ import annotations

import pytest

from quivers.dsl import CompileError, loads, parse
from quivers.dsl.lexical import LexicalError, expand_lexical
from quivers.dsl.lexical.categories import CategorySets
from quivers.dsl.lexical.terms import apply, atom

from tests.dsl.lexical._grammars import (
    HEADER,
    POLYMORPHIC_ENTRY,
    SEMANTICS,
    SETS,
    coordination_grammar,
)


def _expand(source: str):
    return expand_lexical(parse(source), module_name="t", file_path="t.qvr").module


def test_an_ill_typed_synthesis_is_a_compile_error() -> None:
    wrong = SEMANTICS.replace(
        'return ValueCall("And", SeqCons(m, SeqCons(n, SeqNil)))',
        'return ValueCall("App", SeqCons(m, SeqCons(n, SeqNil)))',
    )
    source = (
        wrong
        + "\n"
        + HEADER.replace("    semantics Ty\n", SETS + "    semantics Ty\n")
        + POLYMORPHIC_ENTRY
    )
    with pytest.raises(
        CompileError, match="lexicon entry 'and': its meaning has no derivation of Ty"
    ):
        loads(source)


def test_an_ill_typed_written_meaning_is_refused() -> None:
    source = coordination_grammar(polymorphic=False).replace(
        '"john" : NP = john', '"john" : NP = sleeps'
    )
    with pytest.raises(
        LexicalError,
        match="lexicon entry 'john': its meaning has no derivation of Ty at E",
    ):
        _expand(source)


def test_a_refusing_synthesizer_is_reported_at_the_entry() -> None:
    source = coordination_grammar(polymorphic=True).replace(
        "categories Conj = S, N,", "categories Conj = S, N, NP,"
    )
    with pytest.raises(
        LexicalError, match="generalized conjunction needs a type ending in T"
    ):
        _expand(source)


def test_synthesis_needs_semantics() -> None:
    source = coordination_grammar(polymorphic=True)
    start = source.index("    semantics Ty\n")
    end = source.index("    rule fwd")
    with pytest.raises(LexicalError, match="the deduction declares its semantics"):
        _expand(source[:start] + source[end:])


def test_synthesis_by_a_run_time_computation_is_refused() -> None:
    source = coordination_grammar(polymorphic=True).replace("coord[X]", "helper[X]")
    source += "\ndefine helper(x : Int) : Int !{} =\n    return x\n"
    with pytest.raises(LexicalError, match="'helper' is a run-time computation"):
        _expand(source)


def test_a_category_with_no_semantic_clause_is_refused() -> None:
    source = coordination_grammar(polymorphic=False).replace("        NP => E\n", "")
    with pytest.raises(
        LexicalError, match="no semantics clause gives the type of category NP"
    ):
        _expand(source)


def test_an_undeclared_set_is_refused() -> None:
    source = coordination_grammar(polymorphic=True).replace(
        "X in Conj", "X in Conjoinable"
    )
    with pytest.raises(
        LexicalError, match="'Conjoinable' is not a declared category set"
    ):
        _expand(source)


def test_a_set_containing_itself_bare_is_refused() -> None:
    with pytest.raises(
        LexicalError,
        match=r"contains itself with no constructor in between \(A -> B -> A\)",
    ):
        CategorySets(
            parse(
                "deduction D : W -> W\n    atoms S\n    categories A = B, S\n"
                "    categories B = A\n"
            )
            .statements[0]
            .category_sets,
            lambda name: name == "S",
            "deduction 'D'",
        )


def test_set_membership_recurs_on_the_category() -> None:
    (decl,) = parse(
        "deduction D : W -> W\n    atoms S, NP, Fwd, Bwd\n"
        "    categories Arg = NP\n    categories Conj = S, Bwd(Conj, Arg)\n"
    ).statements
    sets = CategorySets(decl.category_sets, {"S", "NP", "Fwd", "Bwd"}.__contains__, "D")
    deep = apply("Bwd", apply("Bwd", atom("S"), atom("NP")), atom("NP"))
    assert sets.contains("Conj", deep)
    assert not sets.contains("Conj", apply("Fwd", atom("S"), atom("NP")))
    assert not sets.contains("Conj", apply("Bwd", atom("NP"), atom("NP")))
    assert sets.finite == frozenset({"Arg"})
    assert sets.enumerate("Arg") == (atom("NP"),)


def test_an_unknown_entry_option_is_refused() -> None:
    source = coordination_grammar(polymorphic=True).replace(
        "coord[X] #[learnable]", "coord[X] #[tied]"
    )
    with pytest.raises(LexicalError, match="unknown option 'tied'"):
        _expand(source)


def test_a_template_entry_takes_the_template_category_and_meaning() -> None:
    source = (
        "object Word : FinSet 4\n\n"
        "deduction T : Word -> Word [start=N]\n"
        "    atoms N, span, Lam, App, dog, cat\n"
        "    binders Lam\n"
        "    template noun(p) : N = Lam(x, App(p, x)) #[learnable, shared = nouns]\n"
        "    rule keep : span(I, J, N, F) |- span(I, J, N, F)\n"
        "    lexicon\n"
        '        "dog" : noun = dog\n'
        '        "cat" : noun = cat\n'
    )
    (deduction,) = [s for s in _expand(source).statements if hasattr(s, "lexicon")]
    assert [e.words for e in deduction.lexicon] == [("dog",), ("cat",)]
    assert all(e.weights == ("nouns",) for e in deduction.lexicon)
    assert deduction.lexicon[0].lf.func == "Lam"
    assert deduction.lexicon[0].lf.args[1].args[0].name == "dog"
    assert deduction.templates == ()


def test_a_template_named_like_an_atom_is_refused() -> None:
    source = (
        "object Word : FinSet 4\n\n"
        "deduction T : Word -> Word [start=N]\n"
        "    atoms N, span, dog\n"
        "    template N(p) : N = p\n"
        "    lexicon\n"
        '        "dog" : N = dog\n'
    )
    with pytest.raises(LexicalError, match="template 'N' is named like an atom"):
        _expand(source)
