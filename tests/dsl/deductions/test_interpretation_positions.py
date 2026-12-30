"""Lexical and rule operations that read the indices of a reindexed proof.

The sentence ``cat dog`` has one proof: ``cat`` spans positions 0 to 1, ``dog``
spans 1 to 2, and the rule joins them over 0, 1 and 2. A word that reads its
span is worth ten times its left end plus its right end, so the two words are
worth 1 and 12, and a join is worth a hundred times its left part plus its
right one, which makes the sentence worth 112.
"""

from __future__ import annotations

import pytest

from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.modeling import Model
from quivers.qiec.program_runtime import run_program
from quivers.qiec.terms import Call
from quivers.qiec.types import render_static

_SOURCE = """\
import std.semiring

index Ty = Entity | Truth

family Reading(t : Ty) : Type
    constructor Read[a : Ty] : Real -> Reading(a)

object Token : FinSet 2
object Mass : Real 1

deduction Pairs[W = std.semiring.LogProb] : Token -> Token [start=S, proof_nodes=40]
    atoms span, S, N
    rule pair : span(I, K, N), span(K, J, N) |- span(I, J, S)
    lexicon
        "cat" : N #[entry=feline]
        "dog" : N #[entry=canine]

index map Sem : Pairs.Term -> Ty
    N => Entity
    S => Truth

interpret reading [reindex=Sem, mapped=ty] : Pairs -> Reading(ty)
    rule pair = join
    axiom feline = word
    axiom canine = word

define join(left : Reading(Entity), right : Reading(Entity)) : Reading(Truth) !{} =
    let Read(l) = left
    let Read(r) = right
    return Read(100.0 * l + r)

define word[i : Nat, j : Nat]() : Reading(Entity) !{} =
    return Read(10.0 * i + j)

define total(rows : reading.Proofs) : Real !{} =
    case rows
        reading.proof_end =>
            return 0.0
        reading.proof_entry[i, j, cat, ty](proof, weight, tail) =>
            let value <- reading[i, j, cat, ty](proof)
            let Read(x) = value
            let rest <- total(tail)
            return rest + x

program read : Token -> Mass
    let proofs = parse_proofs(Pairs, sentence, 4, reading)
    let value <- total(proofs)
    score evidence = value
    return value

export read
"""

_WORD = "define word[i : Nat, j : Nat]() : Reading(Entity) !{} ="
_JOIN = "define join(left : Reading(Entity), right : Reading(Entity)) : Reading(Truth)"


def _replaced(source: str, *changes: tuple[str, str]) -> str:
    """The source with each text, which it writes, replaced by another."""
    for old, new in changes:
        assert old in source
        source = source.replace(old, new)
    return source


#: The same readings with the right end of a span in the result type.
_INDEXED = _replaced(
    _SOURCE,
    ("family Reading(t : Ty)", "family Reading(n : Nat, t : Ty)"),
    (
        "constructor Read[a : Ty] : Real -> Reading(a)",
        "constructor Read[m : Nat, a : Ty] : Real -> Reading(m, a)",
    ),
    ("Pairs -> Reading(ty)", "Pairs -> Reading(x1, ty)"),
    (
        _JOIN,
        "define join[k : Nat, j : Nat](left : Reading(k, Entity), "
        "right : Reading(j, Entity)) : Reading(j, Truth)",
    ),
    (_WORD, "define word[i : Nat, j : Nat]() : Reading(j, Entity) !{} ="),
)


def _read(source: str, sentence: list[str]) -> float:
    """The total of a sentence's readings, on which both runtimes agree."""
    model = Model(source)
    data = {"sentence": sentence}
    run = run_program(model.checked_module, "read", data=data, sites={})
    bound = model.bind(data)
    scored = bound.program.log_joint(bound.input, bound.tensor_data())
    assert scored.item() == pytest.approx(run.log_joint.item(), abs=1e-12)
    return run.log_joint.item()


@pytest.mark.parametrize("sentence", [["cat", "dog"], ["dog", "cat"], ["cat", "cat"]])
def test_a_word_reads_the_positions_of_its_span(sentence: list[str]) -> None:
    assert _read(_SOURCE, sentence) == pytest.approx(112.0, abs=1e-12)


def test_the_names_of_the_binders_carry_no_meaning() -> None:
    source = _replaced(
        _SOURCE,
        (_WORD, "define word[x1 : Nat, x0 : Nat]() : Reading(Entity) !{} ="),
        ("Read(10.0 * i + j)", "Read(10.0 * x1 + x0)"),
    )
    assert _read(source, ["cat", "dog"]) == pytest.approx(112.0, abs=1e-12)


def test_a_word_that_reads_its_span_takes_the_word() -> None:
    """``dog`` adds a half to its reading: 100 * 1 + 12.5."""
    source = _replaced(
        _SOURCE,
        (_WORD, _WORD.replace("()", "(form : String)")),
        (
            "    return Read(10.0 * i + j)",
            '    if form == "dog" then\n'
            "        return Read(10.0 * i + j + 0.5)\n"
            "    else\n"
            "        return Read(10.0 * i + j)",
        ),
    )
    assert _read(source, ["cat", "dog"]) == pytest.approx(112.5, abs=1e-12)


def test_a_rule_reads_the_positions_of_its_premises() -> None:
    """The positions 0, 1 and 2 add 0/2 + 1/4 + 2/16, unlike in any other order."""
    source = _replaced(
        _SOURCE,
        (_JOIN, _JOIN.replace("join(", "join[i : Nat, k : Nat, j : Nat](")),
        ("100.0 * l + r", "100.0 * l + r + 0.5 * i + 0.25 * k + 0.0625 * j"),
    )
    assert _read(source, ["cat", "dog"]) == pytest.approx(112.375, abs=1e-12)


def test_a_word_reads_the_logical_form_of_its_span() -> None:
    """A span that carries a form has it as the third index of its entry."""
    source = _replaced(
        _SOURCE,
        (
            "span(I, K, N), span(K, J, N) |- span(I, J, S)",
            "span(I, K, N, F), span(K, J, N, X) |- span(I, J, S, X)",
        ),
        ('"cat" : N #', '"cat" : N = N #'),
        ('"dog" : N #', '"dog" : N = S #'),
        ("proof_entry[i, j, cat, ty]", "proof_entry[i, j, cat, form, ty]"),
        ("reading[i, j, cat, ty]", "reading[i, j, cat, form, ty]"),
        (_WORD, _WORD.replace("j : Nat]", "j : Nat, form : Pairs.Term]")),
    )
    assert _read(source, ["cat", "dog"]) == pytest.approx(112.0, abs=1e-12)
    with pytest.raises(QiecDiagnosticError, match="x3 : Pairs.Term"):
        loads(_replaced(source, (", form : Pairs.Term]", "]")))


def test_the_types_determine_a_binder_after_the_positions() -> None:
    source = _replaced(
        _SOURCE,
        (_WORD, "define word[i : Nat, j : Nat, a : Ty]() : Reading(a) !{} ="),
    )
    assert _read(source, ["cat", "dog"]) == pytest.approx(112.0, abs=1e-12)
    assert _word_arguments(source) == [("x0", "x1", "Entity")] * 2


def test_the_types_determine_one_position_and_the_constructor_the_other() -> None:
    assert _read(_INDEXED, ["cat", "dog"]) == pytest.approx(112.0, abs=1e-12)


def _word_arguments(source: str) -> list[tuple[str, ...]]:
    """The static arguments of each lexical entry's call of ``word``."""
    module = loads(source).qiec
    assert module is not None
    return [
        tuple(map(render_static, computation.body.static_arguments))
        for computation in module.computations
        if isinstance(computation.body, Call) and computation.body.name == "word"
    ]


def test_types_that_determine_every_binder_need_no_position() -> None:
    """A telescope solved from the types may have any length and order."""
    source = _replaced(
        _INDEXED,
        (
            "define word[i : Nat, j : Nat]() : Reading(j, Entity)",
            "define word[a : Ty, j : Nat]() : Reading(j, a)",
        ),
        ("10.0 * i + j", "1.0 * j"),
    )
    # the words are worth their right ends, 1 and 2
    assert _read(source, ["cat", "dog"]) == pytest.approx(102.0, abs=1e-12)
    assert _word_arguments(source) == [("Entity", "x1")] * 2


@pytest.mark.parametrize(
    ("source", "word", "body", "reason"),
    [
        (
            _SOURCE,
            "word[i : Nat]() : Reading(Entity)",
            "10.0 * i",
            "do not determine 'i', .*its telescope [i : Nat] and the constructor's "
            "telescope [x0 : Nat, x1 : Nat] differ",
        ),
        (
            _SOURCE,
            "word[a : Ty, i : Nat, j : Nat]() : Reading(a)",
            "10.0 * i + j",
            "do not determine 'i', 'j', .*its telescope [a : Ty, i : Nat, j : Nat] and "
            "the constructor's telescope [x0 : Nat, x1 : Nat] differ",
        ),
        (
            _INDEXED,
            "word[j : Nat, i : Nat]() : Reading(j, Entity)",
            "10.0 * i + j",
            "make 'j' the index x1, and the constructor's binder at that position is "
            "x0; its telescope [j : Nat, i : Nat] and the constructor's telescope "
            "[x0 : Nat, x1 : Nat] differ in order",
        ),
        (
            _SOURCE,
            "word[i : Nat, j : Nat, k : Nat]() : Reading(Entity)",
            "10.0 * i + j + k",
            "neither its types nor the constructor's indices determine 'k'; its "
            "telescope [i : Nat, j : Nat, k : Nat] and the constructor's telescope "
            "[x0 : Nat, x1 : Nat] leave it open",
        ),
    ],
    ids=["prefix", "sort", "order", "unsolved"],
)
def test_a_telescope_that_does_not_fit_is_refused(
    source: str, word: str, body: str, reason: str
) -> None:
    """Each refusal is at the clause and names both telescopes."""
    old = (
        "word[i : Nat, j : Nat]() : Reading(Entity)"
        if source is _SOURCE
        else "word[i : Nat, j : Nat]() : Reading(j, Entity)"
    )
    source = _replaced(source, (old, word), ("10.0 * i + j", body))
    with pytest.raises(QiecDiagnosticError) as refused:
        loads(source)
    line = source.splitlines().index("    axiom feline = word") + 1
    message = str(refused.value)
    assert f":{line}:" in message
    assert "[qiec-interpretation] operation 'word' does not match" in message
    position = 0
    for piece in reason.split(".*"):
        found = message.find(piece, position)
        assert found >= 0, (piece, message)
        position = found + len(piece)
