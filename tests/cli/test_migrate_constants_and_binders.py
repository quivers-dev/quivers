"""The 0.98.0 hop's spelling rewrites: constants, schema binders, relation
binders, the case arrow of ``factor`` and program returns, and the
extensions whose released forms keep their trees.

Each feature's released forms rewrite to pinned bytes, alone and within the
whole hop; released forms that keep their spelling get no edit; and the
rewrites keep comments, blank lines and line endings.
"""

from __future__ import annotations

import pytest

from quivers.cli.migrations._features import Feature, IdentityProbe, RewriteExample
from tests.cli._release_0_98_support import (
    feature,
    released_edits,
    rewrite_released,
)

FEATURES = tuple(
    feature(name)
    for name in (
        "constant_arities",
        "schema_binder_names",
        "relation_binders",
        "factor_case_arrows",
        "return_values",
        "size_terms_and_sums",
        "flat_products",
        "effect_law_assumptions",
        "fin_binder_positions",
        "type_binder_literals",
    )
)
EXAMPLES = [(item, example) for item in FEATURES for example in item.rewrites]
PROBES = [(item, probe) for item in FEATURES for probe in item.probes]


@pytest.mark.parametrize(
    ("owner", "example"),
    EXAMPLES,
    ids=[f"{item.name}-{example.name}" for item, example in EXAMPLES],
)
def test_each_released_form_rewrites_to_its_exact_bytes(
    owner: Feature, example: RewriteExample
) -> None:
    """Rewrite a released form alone and within the whole hop.

    Parameters
    ----------
    owner
        The feature the example belongs to.
    example
        A released file and its migrated bytes.
    """
    assert rewrite_released(example.source, (owner,)) == example.expected
    assert rewrite_released(example.source) == example.expected


@pytest.mark.parametrize(
    ("owner", "probe"),
    PROBES,
    ids=[f"{item.name}-{probe.name}" for item, probe in PROBES],
)
def test_a_form_that_keeps_its_meaning_gets_no_edit(
    owner: Feature, probe: IdentityProbe
) -> None:
    """Leave a released form whose spelling and meaning survive.

    Parameters
    ----------
    owner
        The feature the probe belongs to.
    probe
        The released form.
    """
    assert released_edits(probe.source, (owner,)) == ()
    assert released_edits(probe.source) == ()


@pytest.mark.parametrize(
    ("argument", "expected"),
    [
        ("Unit", "    get : Int\n"),
        ("(Unit)", "    get : Int\n"),
        ("((Unit))", "    get : Int\n"),
        ("Bool", "    get : Bool -> Int\n"),
        ("Units", "    get : Units -> Int\n"),
        ("Vec[Unit]", "    get : Vec[Unit] -> Int\n"),
    ],
)
def test_only_an_entry_written_unit_makes_an_operation_a_constant(
    argument: str, expected: str
) -> None:
    """Rewrite exactly the operations v0.97.0 elaborated without arguments.

    Parameters
    ----------
    argument
        The one written entry.
    expected
        The operation's migrated line.
    """
    source = f"effect Ask\n    get : {argument} -> Int\n".encode()
    assert rewrite_released(source, (feature("constant_arities"),)) == (
        b"effect Ask\n" + expected.encode()
    )


def test_an_operation_with_two_unit_entries_keeps_its_arity() -> None:
    source = b"effect Ask\n    pair : Unit * Unit -> Int\n"
    assert released_edits(source, (feature("constant_arities"),)) == ()
    assert rewrite_released(source) == b"effect Ask\n    pair : Unit, Unit -> Int\n"


def test_the_spelling_rewrites_keep_comments_blank_lines_and_line_endings() -> None:
    source = (
        b"theory Carrier\r\n"
        b"    sorts S\r\n"
        b"\r\n"
        b"theory Pointed[C : Carrier]\r\n"
        b"    operations\r\n"
        b"        # the point\r\n"
        b"        unit : -> S  # a constant\r\n"
        b"\r\n"
        b"object Cat : FinSet 3\r\n"
        b"\r\n"
        b"schema app[X, Y : Cat] : (X / Y) * Y -> X  # application\r\n"
    )
    expected = source.replace(b"unit : -> S", b"unit : S").replace(
        b"[X, Y : Cat]", b"[X Y : Cat]"
    )
    assert rewrite_released(source) == expected


def test_a_relation_guard_keeps_its_membership_in() -> None:
    source = b"""object Sigma : {a, i, u}
object Vowels : {a, i}

relation drop [algebra=markov]
    input Sigma
    output Sigma
    state q
    initial q [weight=1.0]
    for x in Sigma when x in Vowels && x != a
        arc q -> q [labels=(x, eps), weight=drop_vowel]
    final q [weight=stop]
"""
    rewritten = rewrite_released(source, (feature("relation_binders"),))
    assert rewritten == source.replace(b"for x in Sigma", b"for x : Sigma")


def test_each_factor_case_arrow_and_no_other_token_is_rewritten() -> None:
    source = b"""object Class : FinSet 2
object Resp : FinSet 4

program model : Resp -> Resp
    let side = factor cls : Class in { 0 -> -1.0, 1 -> 1.0, }
    let mu = side[0] - side[1]
    observe y : Resp <- Normal(loc=mu, scale=1.0)
    return y
"""
    edits = released_edits(source, (feature("factor_case_arrows"),))
    assert [source[e.edit.start : e.edit.end] for e in edits] == [b"->", b"->"]
    assert [e.edit.replacement for e in edits] == ["=>", "=>"]


@pytest.mark.parametrize(
    ("ending", "expected"),
    [
        ("return (y,)", "return y"),
        ("return (y , )", "return y"),
        ("return (y)", "return (y)"),
        ("return (mu, y,)", "return (mu, y,)"),
        ("return (response: y)", "return (response: y,)"),
        ("return (response: y,)", "return (response: y,)"),
        ("return (mean: mu, response: y)", "return (mean: mu, response: y)"),
    ],
)
def test_only_the_returns_whose_reading_changes_are_rewritten(
    ending: str, expected: str
) -> None:
    """Rewrite a one-element tuple and a one-entry labelled return only.

    Parameters
    ----------
    ending
        The released return step.
    expected
        The migrated return step.
    """
    program = b"""object Resp : FinSet 4

program model : Resp -> Resp
    let mu <- sample Normal(loc=0.0, scale=1.0)
    observe y : Resp <- Normal(loc=mu, scale=1.0)
"""
    source = program + f"    {ending}\n".encode()
    assert rewrite_released(source, (feature("return_values"),)) == (
        program + f"    {expected}\n".encode()
    )
