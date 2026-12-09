"""JSON arguments read at their checked types.

A run's JSON argument binds to a string tensor, a record, a variant, a
product, and to families read by their shape: a list-shaped family from
an array, an option-shaped family from ``null`` or its payload, any other
family from a one-key object naming a constructor. Refusals name the path
into the JSON value and the type expected there. A fit converts numeric
inputs only and passes the rest to the checked computation.
"""

from __future__ import annotations

import json
from functools import cache

import pytest

from quivers.cli import main
from quivers.dsl import loads
from quivers.qiec.entries import invoke_entry, json_value
from quivers.qiec.execution import ExecutionFailure

SOURCE = """family Seq[A : Type] : Type
    constructor Stop : Seq[A]
    constructor Push : A * Seq[A] -> Seq[A]

family Maybe[A : Type] : Type
    constructor Nothing : Maybe[A]
    constructor Just : A -> Maybe[A]

family Shape : Type
    constructor Dot : Shape
    constructor Box : Int * Int -> Shape

record Ref {who : String, text : String}
record Recording {hyp : String, refs : Seq[Ref], score : Maybe[Real]}

define total_length(xs : Seq[Ref]) : Int !{} =
    case xs
        Stop =>
            return 0
        Push(head, rest) =>
            let n <- total_length(rest)
            return n + 1

export define references(r : Recording) : Int !{} =
    let n <- total_length(r.refs)
    return n

export define score_or(r : Recording, fallback : Real) : Real !{} =
    case r.score
        Nothing =>
            return fallback
        Just(s) =>
            return s

export define area(s : Shape) : Int !{} =
    case s
        Dot =>
            return 0
        Box(w, h) =>
            return w * h

export define joined(xs : String[Fin 2, Fin 2]) : String !{} =
    return xs[0, 0] + xs[0, 1] + xs[1, 0] + xs[1, 1]

export define pick(v : <left : Int, right : String>) : String !{} =
    case v
        left(n) =>
            return string(n)
        right(s) =>
            return s

export define pair(p : Int * String) : String !{} =
    return p[1] + string(p[0])

export define unit_and(u : Unit, n : Int) : Int !{} =
    return n
"""

RECORDING = {
    "hyp": "ab",
    "refs": [{"who": "t1", "text": "ab"}, {"who": "t2", "text": "b"}],
    "score": None,
}


@cache
def _module():
    return loads(SOURCE).qiec


def _run(name: str, *arguments: object) -> object:
    values = tuple(json_value(json.loads(json.dumps(item))) for item in arguments)
    return invoke_entry(_module(), name, values).value


def test_records_lists_and_options_read_from_json():
    assert int(_run("references", RECORDING)) == 2
    assert int(_run("references", {**RECORDING, "refs": []})) == 0
    assert float(_run("score_or", RECORDING, 0.5)) == 0.5
    assert float(_run("score_or", {**RECORDING, "score": 0.25}, 0.5)) == 0.25


def test_families_strings_variants_and_products_read_from_json():
    assert int(_run("area", {"Box": [2, 3]})) == 6
    assert int(_run("area", {"Dot": []})) == 0
    assert _run("joined", [["a", "b"], ["c", "d"]]) == "abcd"
    assert _run("pick", {"left": 3}) == "3"
    assert _run("pick", {"right": "x"}) == "x"
    assert _run("pair", [4, "n"]) == "n4"


def test_null_reads_as_unit():
    assert int(_run("unit_and", None, 3)) == 3
    with pytest.raises(ExecutionFailure) as error:
        _run("unit_and", 0, 3)
    assert "argument $u does not read as Unit: 0 is not null" in str(error.value)


@pytest.mark.parametrize(
    ("name", "arguments", "message"),
    [
        (
            "references",
            ({**RECORDING, "refs": [{"who": "t1"}]},),
            "argument $r.refs[0] does not read as {text : String, who : String}: "
            "missing text",
        ),
        (
            "references",
            ({**RECORDING, "extra": 1},),
            "argument $r does not read as",
        ),
        (
            "references",
            ({**RECORDING, "refs": {"who": "t1", "text": "a"}},),
            "argument $r.refs does not read as Seq[{text : String, who : String}]: "
            "a list is a JSON array",
        ),
        (
            "score_or",
            ({**RECORDING, "score": "high"}, 0.5),
            "argument $r.score does not read as Real: 'high' is not a number",
        ),
        ("score_or", (RECORDING, None), "argument $fallback does not read as Real"),
        (
            "area",
            ({"Circle": [1]},),
            "argument $s does not read as Shape: 'Circle' is not a constructor",
        ),
        (
            "area",
            ({"Box": [1]},),
            "argument $s.Box does not read as Shape: Box takes an array of 2 fields",
        ),
        (
            "joined",
            ([["a", 1], ["c", "d"]],),
            "argument $xs[0][1] does not read as String: 1 is not a string",
        ),
        ("pick", ({"middle": 1},), "'middle' is not a label"),
    ],
)
def test_a_value_that_does_not_read_is_refused_with_its_path(name, arguments, message):
    with pytest.raises(ExecutionFailure) as error:
        _run(name, *arguments)
    assert message in str(error.value)
    assert error.value.diagnostic.code == "qiec-run-argument"


def test_qvr_run_reads_structured_json_arguments(tmp_path, capsys):
    module = tmp_path / "recordings.qvr"
    module.write_text(SOURCE, encoding="utf-8")
    assert main(["run", str(module), "references", json.dumps(RECORDING)]) == 0
    assert "references = 2" in capsys.readouterr().out
    assert main(["run", str(module), "score_or", json.dumps(RECORDING), "0.5"]) == 0
    assert "score_or = 0.5" in capsys.readouterr().out
    assert main(["run", str(module), "area", '{"Box": [1]}']) != 0
    assert "$s.Box does not read as Shape" in capsys.readouterr().err
