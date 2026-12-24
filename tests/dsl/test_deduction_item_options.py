"""The reader and the emitter for the options of a deduction's item constructors.

An item constructor may close with an option block, in the bracketed
``key=value`` form of a deduction header's options. The reader keeps the
entries in source order, emitting a parse and parsing the result gives the
same tree (positions aside), and the option words are the deduction's own
language, never references.
"""

from __future__ import annotations

import pytest

from quivers.dsl import parse
from quivers.dsl.ast_nodes import DeductionSignatureDecl
from quivers.dsl.ast_nodes._shared import OptionEntry, OptionName
from quivers.dsl.emit import module_to_source
from quivers.dsl.parser.core import file_names, parse_tree

type _Json = dict[str, _Json] | list[_Json] | str | int | float | bool | None

SIGNATURE = (
    "deduction signature Checking\n"
    "    atoms done\n"
    "    constructor check : Lambda.Term -> Item [terms=built]\n"
    "    constructor typed : Lambda.Term, Lambda.Type -> Item [terms=normalized]\n"
    "    constructor plain : Formula -> Item\n"
)

DEDUCTION = (
    "deduction G : Word -> Word [semiring=LogProb, start=S]\n"
    "    constructor check : Lambda.Term -> Item [terms=built]\n"
    "    rule unary : check(T) |- check(T)\n"
)


def _stripped(value: _Json) -> _Json:
    """A dumped tree with source positions dropped."""
    if isinstance(value, dict):
        return {
            key: _stripped(item)
            for key, item in value.items()
            if key not in ("line", "col")
        }
    if isinstance(value, list):
        return [_stripped(item) for item in value]
    return value


def test_item_constructor_options_are_read_in_source_order() -> None:
    (decl,) = parse(SIGNATURE).statements
    assert isinstance(decl, DeductionSignatureDecl)
    options = {
        constructor.name: tuple(
            (entry.key, entry.value) for entry in constructor.options
        )
        for constructor in decl.item_constructors
    }
    assert options == {
        "check": (("terms", OptionName(value="built")),),
        "typed": (("terms", OptionName(value="normalized")),),
        "plain": (),
    }
    assert all(
        isinstance(entry, OptionEntry)
        for constructor in decl.item_constructors
        for entry in constructor.options
    )


@pytest.mark.parametrize(
    ("source", "spelling"),
    [
        (
            SIGNATURE,
            "    constructor typed : Lambda.Term, Lambda.Type -> Item [terms=normalized]",
        ),
        (DEDUCTION, "    constructor check : Lambda.Term -> Item [terms=built]"),
    ],
    ids=["signature", "deduction"],
)
def test_item_constructor_options_round_trip_through_the_emitter(
    source: str, spelling: str
) -> None:
    emitted = module_to_source(parse(source))
    assert spelling in emitted.splitlines()
    assert _stripped(parse(emitted).model_dump()) == _stripped(
        parse(source).model_dump()
    )
    assert module_to_source(parse(emitted)) == emitted


def test_item_constructor_options_are_not_references() -> None:
    names = file_names(parse_tree(SIGNATURE, "m.qvr"), "m.qvr")
    referenced = {
        occurrence.text
        for occurrence in names.occurrences
        if occurrence.role == "reference"
    }
    assert referenced == {"Lambda.Term", "Lambda.Type", "Formula"}
