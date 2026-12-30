"""A binder may not be spelled as a word a let expression reads otherwise.

A let expression reads ``unit``, ``true``, ``false``, ``not``, and
``factor`` as a literal or a keyword, so a binder with one of those names
could be bound but never read. The source is refused at the binder, on
every route that reads it.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from quivers.dsl import loads
from quivers.dsl.parser import RESERVED_LET_WORDS, ParseError, parse
from quivers.dsl.qiec_lowering import lower_qvr_to_qiec

_GRAMMAR = Path(__file__).resolve().parents[2] / "grammars/qvr/src/grammar.json"

_HEADER = (
    "object Cell : FinSet 2\nobject Target : Real 1\n\nprogram total : Cell -> Target\n"
)

#: Each binder kind: its program body, with ``NAME`` where the binder is
#: and its first reference, and the binder's 1-based line and 0-based
#: column once the header precedes it.
BINDERS: dict[str, tuple[str, int, int]] = {
    "sample site": (
        "    let NAME : Cell <- sample Normal(loc=0.0, scale=1.0)\n"
        "    let t = NAME * 2.0\n    return t\n",
        5,
        8,
    ),
    "observed site": (
        "    observe NAME : Cell <- Normal(loc=0.0, scale=1.0)\n"
        "    let t = NAME * 2.0\n    return t\n",
        5,
        12,
    ),
    "sample site in a tuple": (
        "    let (a, NAME) <- sample pair\n    let t = NAME * 2.0\n    return t\n",
        5,
        12,
    ),
    "marginalized variable": (
        "    marginalize NAME : Cell <- Categorical(probs=[0.5, 0.5])\n"
        "        observe y <- Normal(loc=0.0, scale=1.0)\n    return y\n",
        5,
        16,
    ),
    "let binding": (
        "    let v : Cell <- sample Normal(loc=0.0, scale=1.0)\n"
        "    let NAME = v * 2.0\n    let t = NAME * 2.0\n    return t\n",
        6,
        8,
    ),
    "call binding": (
        "    let NAME <- other(1.0)\n    return NAME\n",
        5,
        8,
    ),
    "score": (
        "    let v : Cell <- sample Normal(loc=0.0, scale=1.0)\n"
        "    score NAME = sum(v)\n    return v\n",
        6,
        10,
    ),
    "factor binder": (
        "    let v : Cell <- sample Normal(loc=0.0, scale=1.0)\n"
        "    let t = factor NAME : Cell in v[NAME] * 2.0\n    return t\n",
        6,
        19,
    ),
    "lambda parameter": (
        "    let v : Cell <- sample Normal(loc=0.0, scale=1.0)\n"
        "    let t = map(v, NAME -> NAME * 2.0)\n    return t\n",
        6,
        19,
    ),
    "curried lambda parameter": (
        "    let v : Cell <- sample Normal(loc=0.0, scale=1.0)\n"
        "    let t = fold(v, 0.0, acc -> NAME -> acc + NAME)\n    return t\n",
        6,
        32,
    ),
}


def _source(kind: str, word: str) -> str:
    """A program binding ``word`` in the given binder position.

    Parameters
    ----------
    kind : str
        The key of the binder kind in `BINDERS`.
    word : str
        The binder's name.

    Returns
    -------
    str
        The QVR source.
    """
    body, _, _ = BINDERS[kind]
    return _HEADER + body.replace("NAME", word) + "\nexport total\n"


def _role(kind: str) -> str:
    """The binder's role as the diagnostic names it.

    Parameters
    ----------
    kind : str
        The key of the binder kind in `BINDERS`.

    Returns
    -------
    str
        The role.
    """
    return {
        "sample site in a tuple": "sample site",
        "curried lambda parameter": "lambda parameter",
    }.get(kind, kind)


@pytest.mark.parametrize("word", tuple(RESERVED_LET_WORDS))
@pytest.mark.parametrize("kind", tuple(BINDERS))
def test_a_reserved_binder_is_refused_where_it_is_bound(kind: str, word: str) -> None:
    source = _source(kind, word)
    _, line, col = BINDERS[kind]
    message = (
        rf"<source>: reserved word at line {line}, col {col}: {word!r} names "
        rf"{re.escape(RESERVED_LET_WORDS[word])} in expressions, so it cannot "
        rf"name a {_role(kind)}"
    )
    # The compiled route and the checked route both read the source first.
    with pytest.raises(ParseError, match=message):
        loads(source)
    with pytest.raises(ParseError, match=message):
        lower_qvr_to_qiec(parse(source))


@pytest.mark.parametrize("word", tuple(RESERVED_LET_WORDS))
def test_a_reserved_program_parameter_is_refused(word: str) -> None:
    source = (
        "object Cell : FinSet 2\n\n"
        f"program total({word}) : Cell -> Cell\n"
        "    let v <- sample Normal(loc=0.0, scale=1.0)\n    return v\n\nexport total\n"
    )
    with pytest.raises(ParseError, match=rf"at line 3, col 14: {word!r} names"):
        parse(source)


def test_the_reported_binder_is_the_first_in_the_source() -> None:
    source = _HEADER + (
        "    let true : Cell <- sample Normal(loc=0.0, scale=1.0)\n"
        "    let unit = true * 2.0\n    return unit\n\nexport total\n"
    )
    with pytest.raises(ParseError, match=r"line 5, col 8: 'true'"):
        parse(source)


def test_the_name_unit_in_a_comment_or_another_word_is_not_a_binder() -> None:
    source = _HEADER + (
        "    # map(xs, unit -> unit) is how a reserved lambda would read\n"
        "    let units : Cell <- sample Normal(loc=0.0, scale=1.0)\n"
        "    let t = fold(units, 0.0, acc -> u -> acc + u)\n    return t\n\n"
        "export total\n"
    )
    loads(source)


@pytest.mark.parametrize(
    "word",
    (
        "in",
        "over",
        "with",
        "Fin",
        "lacks",
        "Unit",
        "units",
        "Real",
        "FinSet",
        "Simplex",
    ),
)
def test_a_word_expressions_read_as_a_name_binds(word: str) -> None:
    source = _source("sample site", word)
    loads(source)


def _let_expression_keywords() -> frozenset[str]:
    """The word-shaped tokens a let expression's grammar contains.

    Returns
    -------
    frozenset[str]
        Every keyword reachable from ``_let_arith`` outside the syntax of
        object expressions and type annotations.
    """
    rules = json.loads(_GRAMMAR.read_text())["rules"]

    def keywords(start: str, skip: frozenset[str]) -> set[str]:
        seen: set[str] = set()
        found: set[str] = set()

        def walk(node: dict[str, object]) -> None:
            kind = node["type"]
            if kind == "STRING":
                value = str(node["value"])
                if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value):
                    found.add(value)
            elif kind == "SYMBOL":
                name = str(node["name"])
                if name in rules and name not in seen and name not in skip:
                    seen.add(name)
                    walk(rules[name])
            elif "members" in node:
                for member in node["members"]:  # type: ignore[union-attr]
                    walk(member)
            elif "content" in node:
                walk(node["content"])  # type: ignore[arg-type]

        walk(rules[start])
        return found

    return frozenset(
        keywords("_let_arith", frozenset({"_object_expr", "_qiec_type_expr"}))
    )


def test_the_reserved_words_are_the_let_expression_keywords() -> None:
    # These words are contextual inside their enclosing expression forms.
    contextual = {"in", "over", "with"}
    assert _let_expression_keywords() - contextual == frozenset(RESERVED_LET_WORDS)


#: Each binder position a word that is itself a value cannot name: a module
#: with ``NAME`` where the binder is and where it is read, the binder's role,
#: and its 1-based line and 0-based column.
VALUE_BINDERS: dict[str, tuple[str, str, int, int]] = {
    "program parameter": (
        "object Out : Real 1\n\nprogram p(NAME : Real) : Out -> Out\n"
        "    let y <- sample Normal(loc=NAME, scale=1.0)\n    return y\n",
        "parameter",
        3,
        10,
    ),
    "computation parameter": (
        "define f(NAME : Real) : Real !{} =\n    return NAME\n",
        "parameter",
        1,
        9,
    ),
    "computation let": (
        "define f(x : Real) : Real !{} =\n    let NAME = x\n    return NAME\n",
        "local binding",
        2,
        8,
    ),
    "computation call": (
        "define g(x : Real) : Real !{} =\n    return x\n\n"
        "define f(x : Real) : Real !{} =\n    let NAME <- g(x)\n    return NAME\n",
        "local binding",
        5,
        8,
    ),
    "tabulation index": (
        "define f(x : Real[Fin 2]) : Real[Fin 2] !{} =\n"
        "    return for NAME : Fin 2. x[NAME]\n",
        "tabulation index",
        2,
        15,
    ),
    "case function variable": (
        "define f() : <l : Real, r : Real> -> Real !{} =\n"
        "    return case { l(NAME) => NAME, r(b) => b }\n",
        "case function variable",
        2,
        20,
    ),
    "pattern variable": (
        "family M : Type\n    constructor J : Real -> M\n\n"
        "define f(m : M) : M !{} =\n    case m\n        J(y) as NAME =>\n"
        "            return NAME\n",
        "pattern variable",
        6,
        16,
    ),
    "test variable": (
        'property "reflexive" forall (NAME : Real in [1.0]) =\n    expect NAME == NAME\n',
        "test variable",
        1,
        29,
    ),
    "test binding": (
        'test "reflexive" =\n    let NAME = 1.0\n    expect NAME == NAME\n',
        "test binding",
        2,
        8,
    ),
}


@pytest.mark.parametrize("word", ("true", "false", "unit"))
@pytest.mark.parametrize("position", tuple(VALUE_BINDERS))
def test_a_binder_named_by_a_value_is_refused_where_it_is_bound(
    position: str, word: str
) -> None:
    text, role, line, col = VALUE_BINDERS[position]
    with pytest.raises(ParseError) as caught:
        parse(text.replace("NAME", word))
    assert (
        f"reserved word at line {line}, col {col}: {word!r} names "
        f"{RESERVED_LET_WORDS[word]} in expressions, so it cannot name a {role}"
    ) in str(caught.value)


@pytest.mark.parametrize("word", ("truth", "units", "falsehood"))
@pytest.mark.parametrize("position", tuple(VALUE_BINDERS))
def test_a_binder_whose_name_only_contains_such_a_word_is_read(
    position: str, word: str
) -> None:
    loads(VALUE_BINDERS[position][0].replace("NAME", word))


@pytest.mark.parametrize("word", ("not", "factor", "case", "for"))
def test_a_word_that_begins_a_value_still_names_a_parameter(word: str) -> None:
    parse(
        VALUE_BINDERS["computation parameter"][0].split("\n")[0].replace("NAME", word)
        + "\n    return 1.0\n"
    )


@pytest.mark.parametrize("word", ("true", "false", "unit"))
def test_a_static_binder_is_read_in_types_so_such_a_word_names_it(word: str) -> None:
    source = f"define f[{word} : Nat](x : Real[Fin {word}]) : Real !{{}} =\n"
    program = loads(source + "    return sum(x)\n")
    assert program.run("f", [1.0, 2.5]).value == 3.5
