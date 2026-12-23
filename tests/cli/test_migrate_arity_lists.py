"""The 0.98.0 hop rewrites arity separators and nothing else.

At v0.97.0 the ``*`` between the entries of a family constructor's, an
effect operation's or a deduction item constructor's arity separated two
entries; in the working grammar it forms a product. The same text parses at
both revisions with different meanings, so a missed or an extra rewrite
passes every parse gate. These tests pin the exact bytes of each released
form, and a property test over generated arities checks that every
separator is rewritten and that no edit touches a product written inside
an entry.
"""

from __future__ import annotations

import hypothesis.strategies as st
import pytest
from hypothesis import given, settings

from quivers.cli.migrations._features import RewriteExample
from tests.cli._release_0_98_support import (
    feature,
    released_edits,
    released_view,
    rewrite_released,
)

FEATURE = feature("arity_lists")


@pytest.mark.parametrize(
    "example", FEATURE.rewrites, ids=[item.name for item in FEATURE.rewrites]
)
def test_each_released_arity_rewrites_to_its_exact_bytes(
    example: RewriteExample,
) -> None:
    """Rewrite a released arity alone and within the whole hop.

    Parameters
    ----------
    example
        A released file and its migrated bytes.
    """
    assert rewrite_released(example.source, (FEATURE,)) == example.expected
    assert rewrite_released(example.source) == example.expected


def test_comments_blank_lines_and_line_endings_survive() -> None:
    source = (
        b"# pairs of integers\r\n"
        b"\r\n"
        b"family Pair : Type\r\n"
        b"    # both components\r\n"
        b"    constructor Both : Int * Int -> Pair  # two fields\r\n"
        b"\r\n"
        b"    constructor Leaf : Pair\r\n"
    )
    expected = source.replace(b"Int * Int", b"Int, Int")
    assert rewrite_released(source, (FEATURE,)) == expected


@pytest.mark.parametrize(
    "line",
    [
        "    constructor One : Int -> Pair",
        "    constructor Product : (Int * Bool) -> Pair",
        "    constructor Tensor : Real[Fin 2, Fin 3] -> Pair",
        "    constructor Leaf : Pair",
    ],
)
def test_an_arity_of_one_entry_is_left_alone(line: str) -> None:
    """Leave a constructor whose arity has no separator.

    Parameters
    ----------
    line
        A constructor of at most one field.
    """
    source = f"family Pair : Type\n{line}\n".encode()
    assert released_edits(source, (FEATURE,)) == ()


def test_the_rewritten_separators_are_exactly_the_declarations_own_stars() -> None:
    source = b"""family Pair : Type
    constructor Mixed : (Int * Int) * Real[Fin 2] * (Bool * (Int * Int)) -> Pair
"""
    edits = released_edits(source, (FEATURE,))
    assert [source[e.edit.start : e.edit.end] for e in edits] == [b" *", b" *"]
    assert rewrite_released(source, (FEATURE,)) == (
        b"family Pair : Type\n"
        b"    constructor Mixed : (Int * Int), Real[Fin 2], (Bool * (Int * Int)) -> Pair\n"
    )


_ATOMS = st.sampled_from(["Int", "Bool", "Real", "String", "Real[Fin 2]"])


def _entry(depth: int) -> st.SearchStrategy[str]:
    if depth == 0:
        return _ATOMS
    inner = _entry(depth - 1)
    return st.one_of(
        _ATOMS,
        st.lists(inner, min_size=2, max_size=3).map(
            lambda parts: "(" + " * ".join(parts) + ")"
        ),
    )


_SPACING = st.sampled_from([" * ", "*", " *", "* ", "  *  "])


@settings(max_examples=60, deadline=None)
@given(
    entries=st.lists(_entry(2), min_size=1, max_size=4),
    spacing=st.lists(_SPACING, min_size=3, max_size=3),
    form=st.sampled_from(["constructor", "operation"]),
)
def test_no_edit_touches_a_product_written_inside_an_entry(
    entries: list[str], spacing: list[str], form: str
) -> None:
    """Rewrite generated arities and check what every edit covers.

    Parameters
    ----------
    entries
        The arity's entries, products among them parenthesized.
    spacing
        The spelling of each separator.
    form
        A family constructor or an effect operation.
    """
    arity = entries[0]
    for index, entry in enumerate(entries[1:]):
        arity += spacing[index] + entry
    if form == "constructor":
        source = f"family Pair : Type\n    constructor C : {arity} -> Pair\n"
    else:
        source = f"effect Ask\n    op : {arity} -> Int\n"
    released = source.encode()
    view = released_view(released)
    products = [
        view.span(vertex.id)
        for vertex in view.schema.vertices
        if view.kind(vertex.id) == "qiec_product_type"
    ]
    assert len(products) == sum(entry.count("*") for entry in entries)
    edits = [tagged.edit for tagged in released_edits(released, (FEATURE,))]
    assert len(edits) == len(entries) - 1
    for edit in edits:
        assert released[edit.start : edit.end].strip(b" \t") == b"*"
        for start, end in products:
            assert edit.end <= start or end <= edit.start
    rewritten = rewrite_released(released, (FEATURE,)).decode()
    joined = ", ".join(entries)
    assert joined in rewritten.replace(",  ", ", ")


def test_an_arity_keeps_its_arguments_when_their_products_flatten() -> None:
    source = b"""family T : Type
    constructor Two : (Int * Bool) * Real -> T
    constructor Three : ((Int * Bool) * Real) * Bool * (String) -> T
    constructor One : ((Int * Bool) * Real) -> T
"""
    assert rewrite_released(source) == (
        b"family T : Type\n"
        b"    constructor Two : (Int * Bool), Real -> T\n"
        b"    constructor Three : (Int * Bool * Real), Bool, (String) -> T\n"
        b"    constructor One : (Int * Bool * Real) -> T\n"
    )
