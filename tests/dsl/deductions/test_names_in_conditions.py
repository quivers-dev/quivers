"""Names in the condition of a rule, read as the rule's patterns read them.

A condition names constructors and computations in the module that writes the
rule: by a name an ``open`` gives, through an alias or the module's path, or
bare in the module that declares them. Each spelling below stands in one
condition, and the goal it admits and one it bars are asked of the
certificate search, whose certificate is checked, and of the closure.
"""

from __future__ import annotations

import re

import pytest

from quivers.dsl.modules import ModuleError
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from tests.dsl.deductions.test_constructors_in_rules import (
    BOTH,
    COMPUTE,
    DEDUCTION,
    HEADER,
    LIBRARY,
    QUERIES,
    SHAPE,
    _asks,
    _outcomes,
)

SPELLINGS = {
    "declared-here": (None, ""),
    "opened": ("import shapes as S\nopen S\n", ""),
    "opened-by-name": (
        "import shapes as S\nopen S (Shape, Leaf, Dot, Node, leaves)\n",
        "",
    ),
    "through-an-alias": ("import shapes as S\n", "S."),
    "through-the-module": ("import shapes\n", "shapes."),
}

#: Conditions that hold of ``Leaf`` and of no node of two dots.
CONDITIONS = {
    "a-constructor": "X == {p}Leaf",
    "a-constructor-through-its-type": "X == {p}Shape.Leaf",
    "an-applied-constructor": "{p}Node(X, X) == {p}Node({p}Leaf, {p}Leaf)",
    "a-computation": "{p}leaves({p}Node(X, {p}Leaf)) == 2",
    "a-member-of-a-family": "{p}Shape.eq(X, {p}Leaf)",
}


def _deduction(condition: str, prefix: str, signed: bool, export: str = "") -> str:
    """A deduction, or one that extends a signature, whose rule has a condition."""
    body = f"""    constructor have : {prefix}Shape -> Item
    constructor got : {prefix}Shape -> Item
    rule grow : have(X) |- got(X) when {condition.format(p=prefix)}
"""
    head = f"{export}deduction D[W = std.semiring.Boolean] : Domain -> Domain\n"
    if signed:
        return f"\n{export}deduction signature Core\n{body}\n{head}    extends Core\n"
    return "\n" + head + body


@pytest.mark.parametrize("signed", [False, True], ids=["deduction", "signature"])
@pytest.mark.parametrize("condition", CONDITIONS)
@pytest.mark.parametrize("spelling", SPELLINGS)
def test_a_condition_reads_a_name_as_a_pattern_does(
    spelling: str, condition: str, signed: bool
) -> None:
    """One rule fires on ``Leaf`` alone, whatever names its constructors have."""
    before, p = SPELLINGS[spelling]
    source = (
        "import std.semiring\n"
        + (before or "")
        + "\nobject Domain : FinSet 1\n"
        + (SHAPE + COMPUTE if before is None else "")
        + _deduction(CONDITIONS[condition], p, signed)
        + QUERIES
        + _asks(
            (f"have({p}Leaf)", f"got({p}Leaf)"),
            (
                f"have({p}Node({p}Dot(2), {p}Dot(3)))",
                f"got({p}Node({p}Dot(2), {p}Dot(3)))",
            ),
        )
    )
    assert _outcomes(source, {"shapes": LIBRARY}) == BOTH


@pytest.mark.parametrize("signed", [False, True], ids=["deduction", "signature"])
@pytest.mark.parametrize("condition", CONDITIONS)
def test_a_module_of_the_file_reads_its_own_names(condition: str, signed: bool) -> None:
    """Its condition names them bare, and the file outside through the module."""
    body = LIBRARY + _deduction(CONDITIONS[condition], "", signed, "export ")
    module = "".join(
        f"    {line}\n" if line else "\n" for line in body.strip("\n").split("\n")
    )
    pair = "Own.Node(Own.Dot(2), Own.Dot(3))"
    source = HEADER + "\nmodule Own\n" + module
    source += (
        (
            QUERIES
            + _asks(
                ("have(Own.Leaf)", "got(Own.Leaf)"), (f"have({pair})", f"got({pair})")
            )
        )
        .replace("(D.", "(Own.D.")
        .replace(" D.", " Own.D.")
    )
    assert _outcomes(source) == BOTH


@pytest.mark.parametrize("opened", [False, True], ids=["declared", "opened"])
@pytest.mark.parametrize(
    ("condition", "message"),
    [
        ("X == Leef", "Leef"),
        ("leefs(X) == 1", "leefs"),
        ("Shape.nothing(X) == 1", "nothing"),
        ("leaves(X) == Leaf", "have types Int and Shape"),
    ],
    ids=["name", "computation", "member", "type"],
)
def test_a_condition_with_no_reading_is_refused_at_its_rule(
    condition: str, message: str, opened: bool
) -> None:
    """The refusal gives the rule's line and what it could not read."""
    before = "import shapes as S\nopen S\n" if opened else ""
    source = (
        "import std.semiring\n"
        + before
        + "\nobject Domain : FinSet 1\n"
        + ("" if opened else SHAPE + COMPUTE)
        + DEDUCTION
        + f"    rule grow : have(X) |- got(X) when {condition}\n"
    )
    with pytest.raises((QiecDiagnosticError, ModuleError)) as raised:
        _outcomes(source, {"shapes": LIBRARY})
    line = source[: source.index(" when")].count("\n") + 1
    assert message in str(raised.value)
    assert re.search(rf":{line}:|line {line}, ", str(raised.value))


@pytest.mark.parametrize("opened", [False, True], ids=["declared", "opened"])
def test_a_constructor_of_another_type_is_refused_where_it_stands(opened: bool) -> None:
    """The refusal gives the column of the constructor, whatever names it."""
    before = "import shapes as S\nopen S\n" if opened else ""
    source = (
        "import std.semiring\n"
        + before
        + "\nobject Domain : FinSet 1\n"
        + ("" if opened else SHAPE + COMPUTE)
        + DEDUCTION
        + "    rule grow : have(X) |- got(X) when leaves(X) == leaves(Dot(Leaf))\n"
    )
    with pytest.raises(QiecDiagnosticError) as raised:
        _outcomes(source, {"shapes": LIBRARY})
    text, _, _ = source.rpartition("Leaf))")
    place = f":{text.count(chr(10)) + 1}:{len(text) - text.rindex(chr(10)) - 1}:"
    assert place in str(raised.value)
    assert "'Leaf' builds Shape, but Int is expected" in str(raised.value)
