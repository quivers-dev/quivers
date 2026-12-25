"""Relation declarations with schemata, named states, symbols, and indexed weights.

A declaration written with schemata expands, before its specification is
built, into the arcs a hand-written declaration lists one by one. The
tests compare the two arc for arc (states, labels, order, weight slots)
and through every generated query, check that the surface prints back
as a fixed point, and that every refusal names its culprit at its line.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import cache

import pytest
import torch

from quivers.dsl import loads, parse
from quivers.dsl._relation_specs import authored_relation_specs
from quivers.dsl.emit import module_to_source
from quivers.qiec.entries import HostValue, invoke_entry
from quivers.qiec.evaluator import RuntimeRecord

SIGMA = ("a", "b", "tʃ")
VOWELS = ("a",)

_HEADER = """import std.strings as S

object Sigma : {a, b, "tʃ"}
object Vowels : {a}
object Item : FinSet 1
object Strings : String
"""

_SCHEMA = """
relation schema [algebra=ALGEBRA]
    input Sigma
    output Sigma
    state q
    initial q [weight=INITIAL]
    for x : Sigma
        arc q -> q [labels=(x, x), weight=copy[x]]
    for x : Sigma when x in Vowels
        arc q -> q [labels=(x, eps), weight=drop_vowel]
    for x : Sigma when not (x in Vowels)
        arc q -> q [labels=(x, eps), weight=drop[x]]
    for y : Sigma
        arc q -> q [labels=(eps, y), weight=insert[y]]
    for x : Sigma, y : Sigma when x != y
        arc q -> q [labels=(x, y), weight=substitute[x, y]]
    final q [weight=stop]
"""


def _hand(algebra: str, initial: str) -> str:
    """The schema relation written arc by arc with integer labels."""
    lines = [
        f"relation hand [algebra={algebra}, states=1]",
        "    input Sigma",
        "    output Sigma",
        "    initial 0 [weight=one]",
    ]
    for x in range(3):
        lines.append(f"    arc 0 -> 0 [labels=({x}, {x}), weight=h_copy_{x}]")
    for x in range(3):
        if SIGMA[x] in VOWELS:
            lines.append(f"    arc 0 -> 0 [labels=({x}, eps), weight=h_drop_vowel]")
    for x in range(3):
        if SIGMA[x] not in VOWELS:
            lines.append(f"    arc 0 -> 0 [labels=({x}, eps), weight=h_drop_{x}]")
    for y in range(3):
        lines.append(f"    arc 0 -> 0 [labels=(eps, {y}), weight=h_insert_{y}]")
    for x in range(3):
        for y in range(3):
            if x != y:
                lines.append(
                    f"    arc 0 -> 0 [labels=({x}, {y}), weight=h_sub_{x}_{y}]"
                )
    lines.append("    final 0 [weight=h_stop]")
    del initial
    return "\n".join(lines) + "\n"


def _symbol(x: int) -> str:
    """The reference to the symbol at a position of ``Sigma``."""
    name = SIGMA[x]
    return (
        f"Sigma.{name}" if name.isidentifier() and name.isascii() else f'Sigma."{name}"'
    )


def _queries(carrier: str) -> str:
    """Entries computing every query on both relations from the same values."""
    hand_record = ", ".join(
        [
            "one = base",
            *(f"h_copy_{x} = copy[{_symbol(x)}]" for x in range(3)),
            "h_drop_vowel = drop_vowel",
            *(
                f"h_drop_{x} = drop[{_symbol(x)}]"
                for x in range(3)
                if SIGMA[x] not in VOWELS
            ),
            *(f"h_insert_{y} = insert[{_symbol(y)}]" for y in range(3)),
            *(
                f"h_sub_{x}_{y} = substitute[{_symbol(x)}, {_symbol(y)}]"
                for x in range(3)
                for y in range(3)
                if x != y
            ),
            "h_stop = stop",
        ]
    )
    schema_record = (
        "copy = copy, drop_vowel = drop_vowel, drop = drop, insert = insert, "
        "substitute = substitute, stop = stop"
    )
    parameters = (
        f"base : {carrier}, copy : {carrier}[Sigma], drop_vowel : {carrier}, "
        f"drop : {carrier}[Sigma], insert : {carrier}[Sigma], "
        f"substitute : {carrier}[Sigma, Sigma], stop : {carrier}"
    )
    lines = ["object StringsAndStrings : Strings * Strings\n"]
    for relation, record in (("schema", schema_record), ("hand", hand_record)):
        for name, result, call in (
            ("weight", carrier, "weight"),
            ("log_prob", "LogWeight", "log_prob"),
            ("entropy", "Real", "entropy"),
            ("arcs", "Real[Fin 15]", "expected_arc_counts"),
            ("counts", f"{relation}.Counts", "expected_counts"),
            ("best", f"{relation}.Path", "best"),
        ):
            effects = "!{}"
            for observation, (left, right) in {
                "pair": (f"{relation}.tape0(x)", f"{relation}.tape1(y)"),
                "input": (f"{relation}.tape0(x)", f"{relation}.any1"),
            }.items():
                lines.append(
                    f"export define {relation}_{name}_{observation}(x : String, y : String, "
                    f"{parameters}) : {result} {effects} =\n"
                    f"    {relation}.{call}({left}, {right}, {{{record}}}, "
                    "{states = 4096, work = 1000000, closure = 64})\n"
                )
        names = "base, copy, drop_vowel, drop, insert, substitute, stop"
        for observation, (left, right) in {
            "pair": (f"{relation}.tape0(x)", f"{relation}.tape1(y)"),
            "input": (f"{relation}.tape0(x)", f"{relation}.any1"),
        }.items():
            lines.append(
                f"define {relation}_draw_{observation}(x : String, y : String, "
                f"{parameters}) : String * String !{{random}} =\n"
                f"    let p <- {relation}.sample({left}, {right}, {{{record}}}, "
                "{states = 4096, work = 1000000, closure = 64})\n"
                f"    let a <- {relation}.text0(p.tape0)\n"
                f"    let b <- {relation}.text1(p.tape1)\n"
                "    return (a, b)\n"
                f"\nexport program {relation}_sample_{observation}(x : String, "
                f"y : String, {parameters}) : Item -> StringsAndStrings\n"
                f"    let words <- traverse([0, 1, 2, 3, 4, 5, 6, 7], i -> "
                f"{relation}_draw_{observation}(x, y, {names}))\n"
                "    return words\n"
            )
    return "\n".join(lines)


@cache
def _source(algebra: str) -> str:
    initial = "1.0" if algebra == "markov" else "0.0"
    carrier = "Real" if algebra == "markov" else "LogWeight"
    schema = _SCHEMA.replace("ALGEBRA", algebra).replace("INITIAL", initial)
    return _HEADER + schema + "\n" + _hand(algebra, initial) + "\n" + _queries(carrier)


@cache
def _module(algebra: str):
    return loads(_source(algebra)).qiec


def _values(algebra: str) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator().manual_seed(7)

    def draw(*shape: int) -> torch.Tensor:
        value = 0.02 + 0.1 * torch.rand(shape, generator=generator, dtype=torch.float64)
        return value if algebra == "markov" else value.log()

    unit = torch.tensor(1.0 if algebra == "markov" else 0.0, dtype=torch.float64)
    return (
        unit,
        draw(3) + (0.5 if algebra == "markov" else 0.0),
        draw(),
        draw(3),
        draw(3),
        draw(3, 3),
        draw() + (0.3 if algebra == "markov" else 0.0),
    )


def _arguments(values: Sequence[torch.Tensor]) -> tuple[HostValue, ...]:
    """The values as entries take them: a tensor over ``Sigma`` is labeled.

    A tensor whose axes are named by a type is bound by its coordinates,
    the symbols' names, and keeps its gradient.
    """
    coords = tuple(_symbol(x) for x in range(3))

    def over(value: torch.Tensor, *dims: str) -> HostValue:
        return {"dims": dims, "coords": dict.fromkeys(dims, coords), "data": value}

    base, copy, drop_vowel, drop, insert, substitute, stop = values
    return (
        base,
        over(copy, "Sigma"),
        drop_vowel,
        over(drop, "Sigma"),
        over(insert, "Sigma"),
        over(substitute, "Sigma#1", "Sigma#2"),
        stop,
    )


@pytest.mark.parametrize("algebra", ["markov", "logprob"])
def test_a_schema_expands_to_the_hand_written_arcs_in_order(algebra):
    syntax = parse(_source(algebra))
    specs = authored_relation_specs(syntax, "source", "<source>")
    schema, hand = specs["schema"], specs["hand"]
    assert schema.n_states == hand.n_states == 1
    assert schema.tapes == hand.tapes
    assert schema.arcs == hand.arcs
    assert schema.initial == hand.initial
    assert schema.final == hand.final
    # the slots are in the same order of first use, with names that say
    # which field and entry each reads
    assert schema.weight_names[:8] == (
        "=1.0" if algebra == "markov" else "=0.0",
        "copy[a]",
        "copy[b]",
        "copy[tʃ]",
        "drop_vowel",
        "drop[b]",
        "drop[tʃ]",
        "insert[a]",
    )
    assert len(schema.weight_names) == len(hand.weight_names) == 17


def _record(value: object) -> dict[str, object]:
    assert isinstance(value, RuntimeRecord)
    return dict(zip(value.labels, value.values, strict=True))


def _hand_counts(counts: dict[str, object]) -> dict[str, torch.Tensor]:
    """The schema's counts record read off the hand relation's scalars."""

    def scalar(name: str) -> torch.Tensor:
        value = counts[name]
        assert isinstance(value, torch.Tensor)
        return value

    zero = torch.tensor(0.0, dtype=torch.float64)
    return {
        "copy": torch.stack([scalar(f"h_copy_{x}") for x in range(3)]),
        "drop_vowel": scalar("h_drop_vowel"),
        "drop": torch.stack(
            [zero if SIGMA[x] in VOWELS else scalar(f"h_drop_{x}") for x in range(3)]
        ),
        "insert": torch.stack([scalar(f"h_insert_{y}") for y in range(3)]),
        "substitute": torch.stack(
            [
                torch.stack(
                    [zero if x == y else scalar(f"h_sub_{x}_{y}") for y in range(3)]
                )
                for x in range(3)
            ]
        ),
        "stop": scalar("h_stop"),
    }


def _assert_counts_agree(schema: object, hand: object) -> None:
    expected = _hand_counts(_record(hand))
    got = _record(schema)
    assert set(got) == set(expected)
    for name, value in expected.items():
        assert torch.allclose(got[name], value, rtol=1e-12, atol=1e-12), name


@pytest.mark.parametrize("algebra", ["markov", "logprob"])
@pytest.mark.parametrize(
    ("observation", "words"),
    [("pair", ("abtʃ", "ab")), ("pair", ("tʃa", "tʃba")), ("input", ("atʃb", ""))],
)
def test_every_query_agrees_with_the_hand_written_relation(algebra, observation, words):
    module = _module(algebra)
    values = _arguments(_values(algebra))

    def run(relation: str, query: str, seed: int | None = None) -> object:
        entry = f"{relation}_{query}_{observation}"
        return invoke_entry(module, entry, (*words, *values), seed=seed).value

    for query in ("weight", "log_prob", "entropy", "arcs"):
        schema, hand = run("schema", query), run("hand", query)
        assert isinstance(schema, torch.Tensor) and isinstance(hand, torch.Tensor)
        assert torch.allclose(schema, hand, rtol=1e-12, atol=1e-12), query
    _assert_counts_agree(run("schema", "counts"), run("hand", "counts"))
    schema = _record(run("schema", "best"))
    hand = _record(run("hand", "best"))
    assert torch.allclose(schema["weight"], hand["weight"], rtol=1e-12)
    for tape in ("tape0", "tape1"):
        assert schema[tape].fields == hand[tape].fields
    _assert_counts_agree(schema["counts"], hand["counts"])
    # one seed draws the same paths from both
    names = ("base", "copy", "drop_vowel", "drop", "insert", "substitute", "stop")
    data = dict(zip(("x", "y", *names), (*words, *values), strict=True))
    for seed in (3, 11):
        drawn = {
            relation: invoke_entry(
                module, f"{relation}_sample_{observation}", data=data, seed=seed
            ).value
            for relation in ("schema", "hand")
        }
        assert drawn["schema"] == drawn["hand"]
        assert len(drawn["schema"]) == 8


def test_derivatives_reach_the_entries_of_an_indexed_weight():
    module = _module("markov")
    values = [value.clone().requires_grad_(True) for value in _values("markov")]
    result = invoke_entry(
        module, "schema_log_prob_pair", ("abtʃ", "ab", *_arguments(values))
    )
    (gradient,) = torch.autograd.grad(result.value, (values[5],))
    # every substitution can occur on some path; entries no arc uses (the
    # diagonal) are ignored
    assert gradient[2, 1] != 0
    assert torch.all(gradient.diagonal() == 0)


_SURFACE = """object Sigma : {p, t, a, "tʃ", "á", "q\\"x"}

object Vowels : {a, "á"}

relation perceive [algebra=logprob]
    input Sigma
    output Sigma
    state q, s[x : Sigma, k : 0..3]
    initial q [weight=0.0]
    for x : Sigma
        arc q -> q [labels=(x, x), weight=copy[x]]
        arc q -> s[x, 0] [labels=(x, eps), weight=delete[x]]
    for x : Sigma, y : Sigma when x != y && not (x in Vowels) || y == "tʃ"
        arc q -> q [labels=(x, y), weight=substitute[x, y]]
    for x : Sigma
        for k : 0..2 when k < 2 && (k >= 0 || k == 1)
            arc s[x, k] -> s[x, k + 1] [labels=(eps, "á"), weight=-1.5]
        final s[x, 2] [weight=end]
    final q [weight=stop]

relation counted [algebra=markov, states=2]
    input Sigma
    initial 0 [weight=one]
    arc 0 -> 1 [labels=(p), weight=emit]
    final 1 [weight=1]
"""


def test_the_surface_prints_back_as_a_fixed_point():
    printed = module_to_source(parse(_SURFACE))
    assert module_to_source(parse(printed)) == printed
    # the printed declarations expand to the same relations
    assert authored_relation_specs(
        parse(printed), "source", "<source>"
    ) == authored_relation_specs(parse(_SURFACE), "source", "<source>")
    # parentheses that precedence makes redundant are not printed
    assert 'when x != y && not x in Vowels || y == "tʃ"' in printed
    assert "when k < 2 && (k >= 0 || k == 1)" in printed


def _expansion_refusal(body: str, objects: str = _HEADER) -> str:
    with pytest.raises(Exception) as error:
        _ = loads(objects + body).qiec
    return str(error.value)


@pytest.mark.parametrize(
    ("body", "message", "line"),
    [
        (
            "    state q\n    arc q -> q [labels=(z, z), weight=w]\n",
            "symbol 'z' is not in 'Sigma', the alphabet of tape 0",
            11,
        ),
        (
            "    state q\n    arc q -> r [labels=(a, a), weight=w]\n",
            "unknown state 'r'",
            11,
        ),
        (
            "    state q\n    arc 0 -> q [labels=(a, a), weight=w]\n",
            "state 0 is a number, and relation 'r' names its states",
            11,
        ),
        (
            "    state s[x : Sigma]\n    arc s -> s[a] [labels=(a, a), weight=w]\n",
            "state 's' takes 1 index, and 0 are given",
            11,
        ),
        (
            "    state s[k : 0..2]\n"
            "    for k : 0..2\n"
            "        arc s[k] -> s[k + 1] [labels=(a, a), weight=w]\n",
            "index 2 of state 's' is outside 0..2; restrict the schema with a `when` guard",
            12,
        ),
        (
            "    state q\n"
            "    for x : Sigma\n"
            "        for x : Sigma\n"
            "            arc q -> q [labels=(x, x), weight=w]\n",
            "'x' is already bound by an enclosing schema",
            12,
        ),
        (
            "    state q\n    for x : Missing\n        arc q -> q [labels=(x, x), weight=w]\n",
            "'x' ranges over 'Missing', which is not an enumerated object",
            11,
        ),
        (
            "    state q\n    for k : 0..2 when k == a\n"
            "        arc q -> q [labels=(a, a), weight=w]\n",
            "== compares the symbol 'a' with the integer",
            11,
        ),
        (
            "    state q\n    for x : Sigma when x < b\n"
            "        arc q -> q [labels=(x, x), weight=w]\n",
            "< orders integers; symbols compare with == and !=",
            11,
        ),
        (
            "    state q\n    for k : 0..2 when k in Vowels\n"
            "        arc q -> q [labels=(a, a), weight=w]\n",
            "membership in 'Vowels' tests a symbol, not the integer 0",
            11,
        ),
        (
            "    state q\n    for k : 3..1\n        arc q -> q [labels=(a, a), weight=w]\n",
            "range 3..1 of 'k' is empty in the wrong direction",
            11,
        ),
        (
            "    state q\n    arc q -> q [labels=(a), weight=w]\n",
            "arc has 1 label(s) and relation 'r' has 2 tape(s)",
            11,
        ),
        (
            "    state q\n    arc q -> q [labels=(a, a), weight=-0.5]\n",
            "constant weight -0.5 of a Markov relation is negative",
            11,
        ),
        (
            "    state q\n    arc q -> q [labels=(a, a), weight=w[a]]\n",
            "an index of weight 'w' is a schema variable",
            11,
        ),
        (
            "    state q\n"
            "    for x : Sigma\n"
            "        arc q -> q [labels=(x, x), weight=w[x]]\n"
            "    arc q -> q [labels=(a, b), weight=w]\n",
            "weight 'w' is a scalar here and indexed by Sigma at line 12",
            13,
        ),
        (
            "    state q, q\n    arc q -> q [labels=(a, a), weight=w]\n",
            "state 'q' is declared twice",
            10,
        ),
        (
            "    arc q -> q [labels=(a, a), weight=w]\n",
            "relation 'r' declares no states",
            0,
        ),
    ],
)
def test_a_declaration_that_does_not_expand_is_refused_at_its_entry(
    body, message, line
):
    header = "relation r [algebra=markov]\n    input Sigma\n    output Sigma\n"
    text = _expansion_refusal(header + body)
    assert message in text
    if line:
        assert f":{line}:" in text


def test_a_named_state_in_a_numbered_relation_is_refused():
    text = _expansion_refusal(
        "relation r [algebra=markov, states=1]\n"
        "    input Sigma\n"
        "    state q\n"
        "    arc 0 -> 0 [labels=(a), weight=w]\n"
    )
    assert "numbers its states with states=1, so it declares no named states" in text


def test_one_weight_name_has_one_layout_across_the_module():
    text = _expansion_refusal(
        "relation r [algebra=markov]\n"
        "    input Sigma\n"
        "    state q\n"
        "    for x : Sigma\n"
        "        arc q -> q [labels=(x), weight=w[x]]\n"
        "\n"
        "relation s [algebra=markov]\n"
        "    input Vowels\n"
        "    state q\n"
        "    for x : Vowels\n"
        "        arc q -> q [labels=(x), weight=w[x]]\n"
    )
    assert (
        "weight 'w' has one layout per module; it is indexed by Vowels in relation "
        "'s' and indexed by Sigma in relation 'r'"
    ) in text


@pytest.mark.parametrize(
    ("alphabet", "message"),
    [
        (
            '{a, "b c"}',
            "has the symbol 'b c'; a symbol is nonempty and has no whitespace",
        ),
        ('{a, ""}', "has the symbol ''"),
        ('{a, "a"}', "repeats a symbol: 'a'"),
    ],
)
def test_an_alphabet_symbol_that_words_cannot_carry_is_refused(alphabet, message):
    text = _expansion_refusal(
        "relation r [algebra=markov]\n"
        "    input Odd\n"
        "    state q\n"
        "    arc q -> q [labels=(a), weight=w]\n",
        objects=f"object Odd : {alphabet}\n\n",
    )
    assert message in text


_AMBIGUOUS = """import std.strings as S

object Ab : {a, b, ab}
object Code : {a, ab, bb}

relation spell [algebra=markov]
    input Ab
    state q
    initial q [weight=1.0]
    for x : Ab
        arc q -> q [labels=(x), weight=emit[x]]
    final q [weight=stop]

relation code [algebra=markov]
    input Code
    state q
    initial q [weight=1.0]
    for x : Code
        arc q -> q [labels=(x), weight=sound[x]]
    final q [weight=end]

export define split(text : String) : Real !{} =
    let lim <- S.limits()
    spell.weight(spell.tape0_split(text), {emit = [0.2, 0.3, 0.1], stop = 0.4}, lim)

export define parsed(text : String) : spell.Path !{} =
    let lim <- S.limits()
    code.best(code.tape0(text), {sound = [0.2, 0.3, 0.1], end = 0.4}, lim)
"""


def test_text_over_an_alphabet_that_is_not_uniquely_decodable_is_refused():
    text = _expansion_refusal(
        "export define read(text : String) : Real !{} =\n"
        "    let lim <- S.limits()\n"
        "    spell.weight(spell.tape0(text), {emit = [0.2, 0.3, 0.1], stop = 0.4}, "
        "lim)\n",
        objects=_AMBIGUOUS.split("export define")[0],
    )
    assert (
        "spell.tape0 reads text over 'Ab', whose symbols are not uniquely decodable: "
        '\'ab\' reads as "ab" and as "a" "b"; write the word\'s symbols with '
        "spell.tape0_split"
    ) in text


def test_multi_character_symbols_are_read_by_a_parse_and_written_back():
    source = _AMBIGUOUS.replace(
        "export define parsed(text : String) : spell.Path !{} =",
        "export define parsed(text : String) : code.Path !{} =",
    )
    module = loads(source).qiec
    assert float(invoke_entry(module, "split", ("ab a b",)).value) == pytest.approx(
        0.1 * 0.2 * 0.3 * 0.4
    )
    # {a, ab, bb} is uniquely decodable, and "abb" is "a bb", which reading
    # the longest symbol first would miss
    path = _record(invoke_entry(module, "parsed", ("abb",)).value)
    assert path["tape0"].fields == ("a bb",)
    assert float(path["weight"]) == pytest.approx(0.2 * 0.1 * 0.4)


_ENGINE_SWITCHES = (
    {},
    {"wavefront": False},
    {"plan_cache": False},
)


@pytest.mark.parametrize("algebra", ["markov", "logprob"])
@pytest.mark.parametrize(
    ("observation", "words"),
    [("pair", ("abtʃ", "ab")), ("input", ("atʃb", ""))],
)
def test_a_schema_relation_answers_alike_with_the_engine_on_and_off(
    algebra, observation, words
):
    from quivers.core.relations.switches import engine_options

    module = _module(algebra)
    values = _arguments(_values(algebra))

    def answers() -> list[torch.Tensor]:
        found = []
        for relation in ("schema", "hand"):
            for query in ("weight", "log_prob", "entropy", "arcs"):
                entry = f"{relation}_{query}_{observation}"
                found.append(invoke_entry(module, entry, (*words, *values)).value)
            counts = _record(
                invoke_entry(
                    module, f"{relation}_counts_{observation}", (*words, *values)
                ).value
            )
            found.extend(counts[name] for name in sorted(counts))
        return found

    with engine_options(enabled=False):
        expected = answers()
    for switches in _ENGINE_SWITCHES:
        with engine_options(**switches):
            actual = answers()
        for left, right in zip(actual, expected, strict=True):
            assert torch.allclose(left, right, rtol=1e-9, atol=1e-12), switches
