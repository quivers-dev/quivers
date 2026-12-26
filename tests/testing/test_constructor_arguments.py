"""A constructor applied in a test is checked as it is in a definition.

Each mistyped application is written in a definition and in a test, and the
test must give the definition's code, message and place. A test's own exact
arithmetic is the one difference: a quotient is a rational, read at the type
of the field it is passed to.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.testing import run_module
from quivers.testing.runner import TestResult

_FAMILIES = """import std.semiring

object Domain : FinSet 1

family Colour : Type
    constructor Red : Colour

family Box : Type
    constructor Whole : Int -> Box

family Measure : Type
    constructor Amount : Real -> Measure

family Choice[A : Type] : Type
    constructor Chosen : A -> Choice[A]

family Pair : Type
    constructor Both : Box, Colour -> Pair

family Row : Type
    constructor Entries : Real[Fin 2] -> Row

syntax S
    sorts
        Proof : object
        Index : data [type=Int, vocab=[0, 1]]
    constructors
        Hyp : Index -> Proof

deduction G[W = std.semiring.Boolean] : Domain -> Domain [start=done]
    atoms done
    constructor at : Nat -> Item
    constructor given : S.Proof -> Item
    rule r : given(Hyp(1)) |- done
"""

_TAPES = """object Sigma : {a}
object Gamma : {a, aa}

relation spelling [algebra=markov, states=2]
    input Gamma
    output Sigma
    initial 0 [weight=1.0]
    arc 0 -> 1 [labels=(aa, a), weight=1.0]
    final 1 [weight=1.0]

relation pieces [algebra=markov, states=2]
    output Gamma
    initial 0 [weight=1.0]
    arc 0 -> 1 [labels=(aa), weight=1.0]
    final 1 [weight=1.0]

string_graph chunks
    variable word : Gamma
    factor pieces(word)
"""


def _tested(tmp_path: Path, source: str) -> TestResult:
    """The outcome of the one test a module declares.

    Parameters
    ----------
    tmp_path : Path
        A directory for the module.
    source : str
        The module.

    Returns
    -------
    TestResult
        The outcome.
    """
    path = tmp_path / "main.qvr"
    path.write_text(source)
    report = run_module(path)
    assert report.error == ""
    (result,) = report.results
    return result


def _refusal(source: str, term: str, type_: str) -> tuple[str, int]:
    """The refusal a definition returning a term gets.

    Parameters
    ----------
    source : str
        The declarations before it.
    term : str
        The term.
    type_ : str
        The definition's result type.

    Returns
    -------
    tuple[str, int]
        The code and message as a test shows them, and the column counted
        from the term's start.
    """
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(f"{source}\ndefine made : {type_} !{{}} =\n    return {term}\n")
    error = raised.value
    return f"[{error.code}] {error.message}", error.column - len("    return ")


_MISTYPED = [
    ("Whole(true)", "Box"),
    ('Whole("a")', "Box"),
    ("Whole(1.5)", "Box"),
    ("Whole(unit)", "Box"),
    ("Whole((1, 2))", "Box"),
    ("Whole(Red)", "Box"),
    ("Amount(true)", "Measure"),
    ("Both(Whole(true), Red)", "Pair"),
    ("Both(Whole(1), 3)", "Pair"),
    ("Both(Red, Whole(1))", "Pair"),
    ("Entries([1.0, 2.0, 3.0])", "Row"),
    ("Hyp(7)", "S.Proof"),
    ("Hyp(-7)", "S.Proof"),
    ("G.at(true)", "G.Item"),
    ("G.given(true)", "G.Item"),
    ("G.given(Hyp(7))", "G.Item"),
]


@pytest.mark.parametrize("form", ["expect", "let"])
@pytest.mark.parametrize(
    ("term", "type_"), _MISTYPED, ids=[term for term, _ in _MISTYPED]
)
def test_a_mistyped_argument_gets_the_refusal_of_a_definition(
    tmp_path: Path, term: str, type_: str, form: str
) -> None:
    message, offset = _refusal(_FAMILIES, term, type_)
    head = "    expect " if form == "expect" else "    let made = "
    body = f"{head}{term} == {term}" if form == "expect" else f"{head}{term}"
    source = f'{_FAMILIES}\ntest "made" =\n{body}\n    expect true\n'
    line = source[: source.index(body)].count("\n") + 1
    result = _tested(tmp_path, source)
    assert result.status == "error"
    assert result.message == f"line {line}, col {len(head) + offset}: {message}"


def test_a_mistyped_argument_is_refused_at_the_type_a_call_takes(
    tmp_path: Path,
) -> None:
    result = _tested(
        tmp_path,
        _FAMILIES
        + "\ndefine same(x : Choice[Int]) : Choice[Int] !{} =\n    return x\n"
        + '\ntest "made" =\n    expect same(Chosen(true)) == same(Chosen(1))\n',
    )
    assert result.status == "error"
    assert "field 1 of 'Chosen' has type Bool, expected Int" in result.message


def test_a_named_value_keeps_the_type_it_states(tmp_path: Path) -> None:
    """An ``Int`` variable is no ``Real``, as in a definition."""
    result = _tested(
        tmp_path,
        _FAMILIES
        + '\nproperty "made" forall (n : Int in [1]) =\n'
        + "    expect Amount(n) == Amount(n)\n",
    )
    assert result.status == "error"
    assert "field 1 of 'Amount' has type Int, expected Real" in result.message


def test_an_argument_whose_type_varies_by_case_is_checked_in_each(
    tmp_path: Path,
) -> None:
    """An entry of a tuple selected by a variable has another type per case."""
    result = _tested(
        tmp_path,
        _FAMILIES
        + '\nproperty "made" forall (n : Int in [0, 1]) =\n'
        + "    let parts = (1, true)\n"
        + "    expect Whole(parts[n]) == Whole(1)\n",
    )
    assert result.status == "error"
    assert "field 1 of 'Whole' has type Bool, expected Int" in result.message


@pytest.mark.parametrize(
    "term",
    [
        "Whole(1 + 2)",
        "Whole(4 / 2)",
        "Whole(-3)",
        "Amount(1)",
        "Amount(-1)",
        "Amount(1 / 2)",
        "Amount(1 + 2)",
        "Chosen(1)",
        "Entries([1, 1 / 2])",
        "Hyp(0)",
        "G.at(1)",
    ],
)
def test_a_number_the_field_holds_is_accepted(tmp_path: Path, term: str) -> None:
    result = _tested(
        tmp_path, f'{_FAMILIES}\ntest "made" =\n    expect {term} == {term}\n'
    )
    assert result.status == "passed", result.message


def test_a_fraction_is_no_integer(tmp_path: Path) -> None:
    source = (
        f'{_FAMILIES}\ntest "made" =\n    let made = Whole(1 / 2)\n    expect true\n'
    )
    result = _tested(tmp_path, source)
    assert result.status == "error"
    assert "field 1 of 'Whole' has type Real, expected Int" in result.message


@pytest.mark.parametrize(
    ("ambiguous", "split", "type_"),
    [
        ("spelling.tape0", "spelling.tape0_split", "spelling.Tape0"),
        ("chunks.word.word", "chunks.word.split", "chunks.word.Word"),
    ],
    ids=["relation", "string graph"],
)
def test_a_text_with_two_readings_is_refused_where_a_definition_refuses_it(
    tmp_path: Path, ambiguous: str, split: str, type_: str
) -> None:
    read = f'{_TAPES}\ntest "made" =\n    expect {split}("aa") == {split}("aa")\n'
    accepted = _tested(tmp_path, read)
    assert accepted.status == "passed", accepted.message
    message, _ = _refusal(_TAPES, f'{ambiguous}("aa")', type_)
    assert "[qiec-relation-word]" in message
    result = _tested(tmp_path, read.replace(split, ambiguous))
    assert result.status == "error"
    assert result.message.endswith(message)
