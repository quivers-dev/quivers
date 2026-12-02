"""A rule's conclusion may introduce a binder.

Composition builds the abstraction ``Lam(z, App(F, App(G, Var(z))))``,
whose name ``z`` no premise binds. A bound name is no pattern variable:
its occurrences are de Bruijn terms, so each application builds its own
binder, the terms it places under the binder keep referring to their own
binders, and rules or forms that differ only in bound names are one rule
or one form, with one content hash.
"""

from __future__ import annotations

import pytest

from quivers.dsl import parse
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.qiec_lowering import lower_qvr_to_qiec
from quivers.qiec.content_hash import module_hashes

from tests.dsl.deductions._support import deduction_system, reference_weight

COMPOSITION = (
    "rule fc : span(I, K, Fwd(X, Y), F), span(K, J, Fwd(Y, Z), G) "
    "|- span(I, J, Fwd(X, Z), Lam(z, App(F, App(G, Var(z)))))"
)

SOURCE = f"""\
object Word : FinSet 16

deduction CCG : Word -> Word [start=S, depth=6]
    atoms S, NP, Fwd, Bwd, span, App, Var, kim, sleeps, probably, surely, again
    binders Lam
    rule fa : span(I, K, Fwd(X, Y), F), span(K, J, Y, A) |- span(I, J, X, App(F, A))
    rule ba : span(I, K, Y, A), span(K, J, Bwd(X, Y), F) |- span(I, J, X, App(F, A))
    {COMPOSITION}
    lexicon
        "Kim" : NP = kim
        "sleeps" : Bwd(S, NP) = Lam(x, App(sleeps, Var(x)))
        "probably" : Fwd(S, S) = probably
        "surely" : Fwd(S, S) = surely
        "again" : Fwd(S, S) = Lam(x, App(again, Var(x)))
"""

# ``same`` derives a sentence from two adjacent modifiers exactly when
# their logical forms are one term, so it observes whether a composed form
# is the canonical term of the alpha-equivalent form written by hand.
SAME = f"""\
object Word : FinSet 16

deduction CCG : Word -> Word [start=S, depth=8]
    atoms S, Fwd, span, App, Var, probably, surely, again
    binders Lam
    {COMPOSITION}
    rule same : span(I, K, Fwd(S, S), F), span(K, J, Fwd(S, S), F) |- span(I, J, S, F)
    lexicon
        "probably" : Fwd(S, S) = probably
        "surely" : Fwd(S, S) = surely
        "again" : Fwd(S, S) = Lam(x, App(again, Var(x)))
        "ps" : Fwd(S, S) = Lam(w, App(probably, App(surely, Var(w))))
        "psa" : Fwd(S, S) = Lam(a, App(Lam(b, App(probably, App(surely, Var(b)))), App(Lam(c, App(again, Var(c))), Var(a))))
        "pa" : Fwd(S, S) = Lam(w, App(probably, App(again, Var(w))))
"""

SENTENCES = (
    ("Kim", "sleeps"),
    ("probably", "surely", "Kim", "sleeps"),
    ("probably", "again", "surely", "Kim", "sleeps"),
)


def _level(level: int) -> tuple[str, str]:
    """The chart's name of the variable bound at a level."""
    return ("var", f"#v{level}")


def _atom(name: str) -> tuple[str, str]:
    """The chart's spelling of an atom."""
    return ("atom", name)


def _forms(source: str, sentence: tuple[str, ...], start: int, end: int) -> set:
    """The logical forms of the spans from one position to another."""
    view = deduction_system(source)(list(sentence))
    return {
        item[4]
        for item, _ in view.chart.items()
        if item[0] == "span" and item[1] == start and item[2] == end
    }


def _goal(source: str, sentence: tuple[str, ...]) -> float:
    """A sentence's goal weight on the compiled agenda."""
    return float(deduction_system(source)(list(sentence)).goal_weight().detach())


def test_composition_builds_the_abstraction() -> None:
    composed = (
        "Lam",
        _level(0),
        ("App", _atom("probably"), ("App", _atom("surely"), ("Var", _level(0)))),
    )
    assert composed in _forms(SOURCE, SENTENCES[1], 0, 2)


def test_a_composed_binder_over_a_binder_takes_the_next_level() -> None:
    composed = (
        "Lam",
        _level(0),
        (
            "App",
            _atom("probably"),
            (
                "App",
                ("Lam", _level(1), ("App", _atom("again"), ("Var", _level(1)))),
                ("Var", _level(0)),
            ),
        ),
    )
    assert composed in _forms(SOURCE, SENTENCES[2], 0, 2)


def test_the_reference_machine_derives_what_the_agenda_derives() -> None:
    module = lower_qvr_to_qiec(parse(SOURCE), file_path="binders.qvr")
    for sentence in SENTENCES:
        assert reference_weight(module, sentence) == pytest.approx(
            _goal(SOURCE, sentence)
        )


@pytest.mark.parametrize(
    ("sentence", "derivable"),
    [
        (("ps", "probably", "surely"), True),
        (("psa", "probably", "surely", "again"), True),
        (("pa", "probably", "surely"), False),
    ],
)
def test_two_applications_do_not_capture_each_others_variables(
    sentence: tuple[str, ...], derivable: bool
) -> None:
    module = lower_qvr_to_qiec(parse(SAME), file_path="same.qvr")
    agenda = _goal(SAME, sentence)
    assert reference_weight(module, sentence) == pytest.approx(agenda)
    assert agenda == (pytest.approx(0.0) if derivable else float("-inf"))


def test_the_content_hash_is_alpha_invariant() -> None:
    def digest(source: str) -> str:
        return module_hashes(lower_qvr_to_qiec(parse(source), file_path="a.qvr")).module

    renamed = SOURCE.replace(
        "Lam(z, App(F, App(G, Var(z))))", "Lam(y, App(F, App(G, Var(y))))"
    )
    # A structure term's bound names scope over the whole declaration, so
    # the forms' shared ``x`` is renamed everywhere at once.
    relexed = SOURCE.replace("Lam(x, ", "Lam(v, ").replace("Var(x)", "Var(v)")
    swapped = SOURCE.replace(
        "Lam(z, App(F, App(G, Var(z))))", "Lam(z, App(G, App(F, Var(z))))"
    )
    assert renamed != SOURCE and relexed != SOURCE and swapped != SOURCE
    assert digest(renamed) == digest(SOURCE)
    assert digest(relexed) == digest(SOURCE)
    assert digest(swapped) != digest(SOURCE)


@pytest.mark.parametrize(
    ("conclusion", "message"),
    [
        (
            "span(I, J, Fwd(X, Z), Lam(App(F, G), F))",
            "binder 'Lam' binds a name in its first argument",
        ),
        (
            "span(I, J, Fwd(X, Z), Lam(F, App(F, G)))",
            "binds 'F' and also uses it as a pattern variable",
        ),
        (
            "span(I, J, Fwd(X, Z), App(Lam(z, F), Var(z)))",
            "binds 'z' and also uses it as a pattern variable outside its binder",
        ),
    ],
)
def test_a_binder_out_of_scope_is_refused(conclusion: str, message: str) -> None:
    source = SOURCE.replace(
        "span(I, J, Fwd(X, Z), Lam(z, App(F, App(G, Var(z)))))", conclusion
    )
    with pytest.raises(QiecDiagnosticError, match=message):
        lower_qvr_to_qiec(parse(source), file_path="refused.qvr")


def test_a_matched_body_keeps_its_number_of_binders() -> None:
    moved = SOURCE.replace(
        COMPOSITION,
        "rule lift : span(I, J, X, Lam(x, B)) |- span(I, J, X, Lam(y, Lam(x, B)))",
    )
    with pytest.raises(
        QiecDiagnosticError, match="matches 'B' under 1 binders and uses it under 2"
    ):
        lower_qvr_to_qiec(parse(moved), file_path="moved.qvr")
