"""The emitter writes rows, records, variants, and function values back.

For each surface form, emitting a parse and parsing the result gives the
same tree (positions aside), emitting that again gives the same text, and
the canonical spelling is the one stated.
"""

from __future__ import annotations

import json

import pytest

from quivers.dsl import parse
from quivers.dsl.emit import module_to_source

CASES: dict[str, tuple[str, str]] = {
    "record-type-and-literal": (
        "define f(x : {prior : Real, facts : Int}) : Real !{} =\n"
        "    let y = {prior = 0.5, facts = 2}\n"
        "    return y.prior + x.prior\n",
        "define f(x : {prior : Real, facts : Int}) : Real !{} =",
    ),
    "record-declaration": (
        "record Tagged[A : Type] {tag : Int, value : A}\n",
        "record Tagged[A : Type] {tag : Int, value : A}",
    ),
    "record-field-defaults": (
        "record Limits {states : Int, tolerance : Real = 1e-13, iterations : Int = 10 * 10}\n",
        "record Limits {states : Int, tolerance : Real = 1e-13, iterations : Int = 10 * 10}",
    ),
    "extension-restriction-concatenation": (
        "define f() : Real !{} =\n"
        "    let w = {a = 1.0, b = 2.0}\n"
        "    let wider = {w with c = 3.0}\n"
        "    let narrow = wider \\ a\n"
        "    let both = {d = 4.0} ++ narrow\n"
        "    return both.d\n",
        "    let both = {d = 4.0} ++ narrow",
    ),
    "restriction-precedence": (
        "define f() : Real !{} =\n"
        "    let w = {a = 1.0, b = 2.0}\n"
        "    let v = (w \\ a) ++ {a = 3.0}\n"
        "    return v.a\n",
        "    let v = w \\ a ++ {a = 3.0}",
    ),
    "record-pattern": (
        "define f(w : {facts : Real, prior : Real}) : Real !{} =\n"
        "    let {prior = p, facts = q} = w\n"
        "    return p - q\n",
        "    let {prior = p, facts = q} = w",
    ),
    "variant-type-injection-case": (
        "define f(v : <event, slider : Real | r>) : Real !{} =\n"
        "    let s = case { event => 0.0, slider(p) => p } ++ case { other => 1.0 }\n"
        "    let e = <event>\n"
        "    let t = <slider = (-1.5)>\n"
        "    let u = <pair = (1.0, 2.0)>\n"
        "    return 0.0\n",
        "    let s = case { event => 0.0, slider(p) => p } ++ case { other => 1.0 }",
    ),
    "row-binders-and-predicates": (
        "define m[r : Row, s : Row, t : Row, r ++ s ~ t, {a : Real} <= r]"
        "(x : {| r}, y : {| s}) : {| t} !{} =\n"
        "    return x ++ y\n",
        "define m[r : Row, s : Row, t : Row, r ++ s ~ t, {a : Real} <= r]"
        "(x : {| r}, y : {| s}) : {| t} !{} =",
    ),
    "function-types": (
        "define f(g : Real * Real -> Real !{}, h : (Real -> Real) -> Real, "
        "k : Real -> (Real -> Real !{}) !{| e}) : Real -> Real !{e} !{} =\n"
        "    return x -> x\n",
        "define f(g : Real * Real -> Real !{}, h : (Real -> Real) -> Real, "
        "k : Real -> (Real -> Real !{}) !{| e}) : Real -> Real !{e} !{} =",
    ),
    "pure-arrow-result": (
        "define f() : Real -> Real !{} =\n    return x -> y -> x\n",
        "define f() : Real -> Real !{} =",
    ),
    "where-block": (
        "define parity(n : Int) : Bool !{} =\n"
        "    let e <- even(n)\n"
        "    return e\n"
        "where\n"
        "    define even(k : Int) : Bool !{} =\n"
        "        return k == 0\n"
        "    define odd(k : Int) : Bool !{} =\n"
        "        return k == 1\n",
        "where\n    define even(k : Int) : Bool !{} =\n        return k == 0",
    ),
    "label-iteration": (
        "define eq[r : Row](x : {| r}, y : {| r}) : Bool !{} =\n"
        "    let a = fold_fields(x, true, acc -> l -> v -> acc && v == get_field(y, l))\n"
        "    let b = map_fields(x, l -> v -> v)\n"
        "    return a\n"
        "define same[r : Row](v : <| r>, w : <| r>) : Bool !{} =\n"
        "    return case_alternatives(v, l -> p -> if_alternative(w, l, q -> p == q, false))\n",
        "    return case_alternatives(v, l -> p -> if_alternative(w, l, q -> p == q, false))",
    ),
}


def _tree(source: str) -> dict[str, object]:
    """A parse with positions dropped, for comparing trees."""

    def strip(value: object) -> object:
        if isinstance(value, dict):
            return {
                key: strip(item)
                for key, item in value.items()
                if key not in ("line", "col")
            }
        if isinstance(value, list):
            return [strip(item) for item in value]
        return value

    loaded = json.loads(parse(source).model_dump_json())
    assert isinstance(loaded, dict)
    stripped = strip(loaded)
    assert isinstance(stripped, dict)
    return stripped


@pytest.mark.parametrize("name", sorted(CASES))
def test_a_form_round_trips_through_the_emitter(name: str) -> None:
    source, spelling = CASES[name]
    emitted = module_to_source(parse(source))
    assert spelling in emitted
    assert _tree(emitted) == _tree(source)
    assert module_to_source(parse(emitted)) == emitted


def test_a_row_after_a_nested_arrow_stays_with_its_arrow() -> None:
    inner = "define f(k : Real -> (Real -> Real !{e})) : Real !{} =\n    return 1.0\n"
    outer = "define f(k : Real -> (Real -> Real) !{e}) : Real !{} =\n    return 1.0\n"
    assert _tree(inner) != _tree(outer)
    for source in (inner, outer):
        emitted = module_to_source(parse(source))
        assert _tree(emitted) == _tree(source)
        assert module_to_source(parse(emitted)) == emitted
