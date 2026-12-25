"""Reading, elaborating, and printing the lambda notation reproduce each other.

Every production of the lambda notation is covered by a written text whose
meaning is pinned as a de Bruijn term and whose printing is the text
itself. Seeded random terms of every constructor print to text that reads
back to the same term, and any text, printed after reading, reads back to
the same meaning.
"""

from __future__ import annotations

import random

import pytest

from quivers.dsl.notation import print_term
from quivers.dsl.notation.elaborate import quote
from tests.dsl.notation._support import (
    ACTIVE,
    T,
    V,
    lambda_program,
    random_term,
    read,
    show,
    table,
)

SEED = 4821
SAMPLES = 400
DEPTH = 5

PROGRAM = lambda_program()

CANONICAL = {
    "λx. x": T("Lam", V(0)),
    "λx. λx1. x1 x": T("Lam", T("Lam", T("App", V(0), V(1)))),
    "λx. λx1. x (x x1)": T("Lam", T("Lam", T("App", V(1), T("App", V(1), V(0))))),
    "(λx. x) (λx. x)": T("App", T("Lam", V(0)), T("Lam", V(0))),
    'let x = ⟨"c", "d"⟩ in fst x': T(
        "Let", T("Pair", T("Const", "c"), T("Const", "d")), T("Fst", V(0))
    ),
    'snd ⟨"c", "d"⟩': T("Snd", T("Pair", T("Const", "c"), T("Const", "d"))),
    '⌈"c"⌉ >>= x. ⌈x⌉': T("Bind", T("Ret", T("Const", "c")), T("Ret", V(0))),
    "λx. x >>= x1. x1 >>= x2. ⌈x2⌉": T(
        "Lam", T("Bind", V(0), T("Bind", V(0), T("Ret", V(0))))
    ),
    'fst (λx. x) "c"': T("Fst", T("App", T("Lam", V(0)), T("Const", "c"))),
    '(fst (λx. x)) "c"': T("App", T("Fst", T("Lam", V(0))), T("Const", "c")),
    '"c" "d" "zero"': T(
        "App", T("App", T("Const", "c"), T("Const", "d")), T("Const", "zero")
    ),
    '"c" ("d" "zero")': T(
        "App", T("Const", "c"), T("App", T("Const", "d"), T("Const", "zero"))
    ),
}


@pytest.mark.parametrize("text", sorted(CANONICAL))
def test_reading_a_canonical_text_gives_its_pinned_term(text: str) -> None:
    assert read(PROGRAM, text) == CANONICAL[text]


@pytest.mark.parametrize("text", sorted(CANONICAL))
def test_printing_the_term_reproduces_the_text(text: str) -> None:
    assert show(PROGRAM, CANONICAL[text]) == text


def test_every_production_is_covered() -> None:
    used = {
        production.name
        for text in CANONICAL
        for production in table(PROGRAM).productions
        if _uses(text, production.name)
    }
    assert used == {p.name for p in table(PROGRAM).productions}


def _uses(text: str, production: str) -> bool:
    marks = {
        "lam": "λ",
        "app": " ",
        "let_": "let ",
        "pair": "⟨",
        "fst": "fst ",
        "snd": "snd ",
        "ret": "⌈",
        "bind": ">>=",
        "const": '"',
    }
    return marks[production] in text


def test_random_terms_print_to_text_that_reads_back() -> None:
    rng = random.Random(SEED)
    for _ in range(SAMPLES):
        term = random_term(rng, DEPTH, 0)
        text = show(PROGRAM, term)
        assert read(PROGRAM, text) == term, text


def test_any_reading_prints_to_an_alpha_equivalent_text() -> None:
    texts = [
        "λf. λk. k f",
        "λy. let z = y in ⟨z, y⟩",
        "λm. m >>= v. ⌈fst v⌉",
        '(λf. f "c") (λa. a)',
    ]
    for text in texts:
        term = read(PROGRAM, text)
        assert read(PROGRAM, show(PROGRAM, term)) == term


def test_an_open_term_prints_with_its_context() -> None:
    quoted = quote(PROGRAM, ACTIVE, "f, a ⊢ f (λx. x a)")
    assert quoted.term() == T("App", V(1), T("Lam", T("App", V(0), V(1))))
    text = print_term(quoted.term(), table(PROGRAM), "Lambda", "Term", quoted.bindings)
    assert text == "f, a ⊢ f (λx. x a)"


def test_constructor_application_reads_and_prints_where_no_production_matches() -> None:
    bare = lambda_program(
        'notation Only for Lambda\n    lam : "λ" x ". " M => Lam(x. M)\n'
    )
    term = read(bare, "λx. App(x, Fst(x))", ("Only",))
    assert term == T("Lam", T("App", V(0), T("Fst", V(0))))
    assert show(bare, term, ("Only",)) == "λx. App(x, Fst(x))"
    assert read(bare, 'Let(Const("c"), y. y)', ("Only",)) == T(
        "Let", T("Const", "c"), V(0)
    )
