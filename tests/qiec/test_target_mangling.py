"""The target spelling of qualified names is injective and invertible.

Transpile targets admit only plain identifiers, so every qualified name
(a flat-program declaration, a site address extended by instantiation) is
spelled by `quivers.qiec.names.target_identifier`. Two names whose
qualified spellings differ must never share a target identifier, and
`quivers.qiec.names.source_name` reads each identifier back. The
properties are checked exhaustively over every short string of a
punctuation-heavy alphabet and over a pinned, seeded sample of generated
site paths.
"""

from __future__ import annotations

import itertools
import random
import re

import pytest

from quivers.qiec.names import (
    member_name,
    member_path,
    source_name,
    target_identifier,
    target_names,
)

IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

# Every character class the spelling distinguishes: a letter, a digit, the
# underscore, the separators, and the punctuation of instantiation paths.
ALPHABET = ("a", "7", "_", ".", ":", "$", "(", ")", ",", "=", "#", ">", "?", "é")
EXHAUSTIVE_LENGTH = 5
SAMPLE_SIZE = 20000
SEED = 505


def _names_up_to(length: int) -> list[str]:
    names: list[str] = []
    for size in range(1, length + 1):
        for chars in itertools.product(ALPHABET, repeat=size):
            if chars[0] == "7":
                continue
            names.append("".join(chars))
    return names


def _segment(rng: random.Random) -> str:
    head = rng.choice("abcXYZ_")
    tail = "".join(rng.choice("abz09_") for _ in range(rng.randint(0, 6)))
    return head + tail


def _module_path(rng: random.Random, depth: int) -> str:
    path = ".".join(_segment(rng) for _ in range(rng.randint(1, 3)))
    if depth < 2 and rng.random() < 0.4:
        arguments = ", ".join(
            _module_path(rng, depth + 1) for _ in range(rng.randint(1, 3))
        )
        path += f"({arguments})"
        if rng.random() < 0.3:
            path += f"#{rng.randint(0, 9)}"
    if depth < 2 and rng.random() < 0.1:
        path = f"({path}:>{_segment(rng)})#{rng.randint(0, 9)}"
    return path


def _site_path(rng: random.Random) -> str:
    module = _module_path(rng, 0)
    declaration = ".".join(_segment(rng) for _ in range(rng.randint(1, 2)))
    site = "$".join(_segment(rng) for _ in range(rng.randint(1, 2)))
    return f"{module}:{declaration}.{site}"


def _sample() -> list[str]:
    rng = random.Random(SEED)
    return [_site_path(rng) for _ in range(SAMPLE_SIZE)]


def test_every_short_name_has_a_distinct_invertible_spelling() -> None:
    names = _names_up_to(EXHAUSTIVE_LENGTH)
    assert len(names) == 537823
    spelled: dict[str, str] = {}
    for name in names:
        identifier = target_identifier(name)
        assert IDENTIFIER.fullmatch(identifier), (name, identifier)
        other = spelled.setdefault(identifier, name)
        assert other == name, (other, name, identifier)
        assert source_name(identifier) == name


def test_generated_site_paths_never_share_a_target_identifier() -> None:
    paths = _sample()
    distinct = set(paths)
    assert len(distinct) > SAMPLE_SIZE * 0.99
    reverse = target_names(paths)
    assert len(reverse) == len(distinct)
    for identifier, path in reverse.items():
        assert IDENTIFIER.fullmatch(identifier)
        assert source_name(identifier) == path


@pytest.mark.parametrize(
    ("name", "identifier"),
    [
        ("G.Item", "G__Item"),
        ("lib.arith:shift", "lib__arith___shift"),
        ("theta$z", "theta____z"),
        ("snake_case", "snake_case"),
        ("__helper", "__helper"),
        ("trailing_", "trailing_"),
        ("lib__arith___shift", "lib_____uu_____arith_____uuu_____shift"),
        ("?Worlds:holds", "_____w_____Worlds___holds"),
        (
            "Discourse(Worlds.Boolean):fit.prior",
            "Discourse_____l_____Worlds__Boolean_____rm_____fit__prior",
        ),
    ],
)
def test_names_spell_as_documented(name: str, identifier: str) -> None:
    assert target_identifier(name) == identifier
    assert source_name(identifier) == name


@pytest.mark.parametrize("symbol", ["◇", "□"], ids=["diamond", "box"])
def test_modal_item_members_keep_the_ground_symbol(symbol: str) -> None:
    name = member_name("chart", symbol)
    assert member_path(name, "chart") == (symbol,)
    assert source_name(target_identifier(name)) == name


def test_the_spellings_the_separators_used_to_share_are_now_distinct() -> None:
    assert target_identifier("a.b") != target_identifier("a__b")
    assert target_identifier("a:b") != target_identifier("a___b")
    assert target_identifier("a$b") != target_identifier("a.b")
    assert target_identifier("a$b") != target_identifier("a____b")


@pytest.mark.parametrize(
    "identifier",
    [
        "",
        "a______b",
        "____a",
        "a____",
        "a_____",
        "a_____q",
        "a_____z_____b",
        "a_____U4G_____b",
        "a_____l_____" + "_b",
        "a-b",
    ],
)
def test_identifiers_no_name_spells_are_refused(identifier: str) -> None:
    with pytest.raises(ValueError):
        source_name(identifier)


def test_names_that_start_with_a_digit_are_refused() -> None:
    with pytest.raises(ValueError):
        target_identifier("7up")
    with pytest.raises(ValueError):
        target_identifier("")
