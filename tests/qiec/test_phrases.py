"""A diagnostic phrase writes its mentions with the reporter's spelling."""

from quivers.qiec.effects import EMPTY_ROW
from quivers.qiec.identifiers import TypeId
from quivers.qiec.phrases import Phrase, mention_name, mention_type, phrase
from quivers.qiec.types import (
    FunctionType,
    TypeApplication,
    TypeConstructorRef,
    render_static,
)

HIDDEN = "main.Swap#B:Component"


def _family(stored: str, *arguments: TypeApplication) -> TypeApplication:
    return TypeApplication(
        constructor=TypeConstructorRef(id=TypeId.derive("user", stored), name=stored),
        arguments=arguments,
    )


def _written(stored: str) -> str:
    return "B.Component" if stored == HIDDEN else stored


def test_a_phrase_renders_as_the_raising_site_wrote_it_by_default() -> None:
    hidden = _family(HIDDEN)
    nested = FunctionType(
        parameter=_family("List", hidden), result=_family("Int"), effects=EMPTY_ROW
    )
    built = phrase(
        "computation body returns ",
        mention_type(nested),
        ", expected ",
        mention_name(HIDDEN, quoted=True),
    )
    assert built.render() == (
        f"computation body returns {render_static(nested)}, expected {HIDDEN!r}"
    )


def test_a_spelling_reaches_every_name_inside_a_mentioned_type() -> None:
    hidden = _family(HIDDEN)
    nested = FunctionType(
        parameter=_family("List", hidden), result=hidden, effects=EMPTY_ROW
    )
    built = phrase("returns ", mention_type(nested), "; ", mention_name(HIDDEN))
    assert built.render(_written) == (
        "returns List[B.Component] -> B.Component; B.Component"
    )
    assert render_static(nested, _written) == "List[B.Component] -> B.Component"


def test_a_phrase_lists_the_stored_names_it_writes() -> None:
    built = phrase(
        "expected ",
        mention_type(_family("List", _family(HIDDEN))),
        ", got ",
        mention_name("Int", quoted=True),
    )
    assert built.names == ("List", HIDDEN, "Int")


def test_adjacent_text_joins_and_adjacent_mentions_are_separated_by_empty_text() -> (
    None
):
    built = phrase("a", "b", mention_name("X"), mention_name("Y"), "c")
    assert built == Phrase(
        texts=("ab", "", "c"), mentions=(mention_name("X"), mention_name("Y"))
    )
    assert built.render() == "abXYc"
