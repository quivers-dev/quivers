"""JSON arguments read at their checked types.

A run's JSON argument binds to a string tensor, a record, a variant, a
product, and to families read by their shape: a list-shaped family from
an array, an option-shaped family from ``null`` or its payload, any other
family from a one-key object naming a constructor. Refusals name the path
into the JSON value and the type expected there. A fit converts numeric
inputs only and passes the rest to the checked computation. A stored run's
value, in which a family value names its constructor's identity, reads
back at its type into the same form, so it can be another run's argument.
"""

from __future__ import annotations

import json
from fractions import Fraction
from functools import cache

import pytest
import torch

from quivers._values import HeldValue
from quivers.cli import main
from quivers.dsl import loads
from quivers.qiec.entries import invoke_entry, json_value
from quivers.qiec.execution import ExecutionFailure
from quivers.qiec.host_values import HostValueError, stored_host_value
from quivers.qiec.module import QiecModule, declaration_registry
from quivers.qiec.program_runtime import run_deduction
from quivers.qiec.serialization import JsonValue
from quivers.qiec.types import INT, REAL

SOURCE = """family Seq[A : Type] : Type
    constructor Stop : Seq[A]
    constructor Push : A, Seq[A] -> Seq[A]

family Maybe[A : Type] : Type
    constructor Nothing : Maybe[A]
    constructor Just : A -> Maybe[A]

family Shape : Type
    constructor Dot : Shape
    constructor Box : Int, Int -> Shape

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

export define same_recording(r : Recording) : Recording !{} =
    return r

export define same_shape(s : Shape) : Shape !{} =
    return s

export define same_choice(v : <left : Int, right : String>) : <left : Int, right : String> !{} =
    return v

export define same_pair(p : Int * String) : Int * String !{} =
    return p

export define same_strings(xs : String[Fin 2, Fin 2]) : String[Fin 2, Fin 2] !{} =
    return xs

export define same_scores(xs : Seq[Maybe[Real]]) : Seq[Maybe[Real]] !{} =
    return xs

export define total(xs : Real[Fin 2]) : Real !{} =
    return xs[0] + xs[1]

export define count(ns : Int[Fin 2]) : Int !{} =
    return ns[0] + ns[1]
"""

RECORDING = {
    "hyp": "ab",
    "refs": [{"who": "t1", "text": "ab"}, {"who": "t2", "text": "b"}],
    "score": None,
}


@cache
def _module() -> QiecModule:
    module = loads(SOURCE).qiec
    assert module is not None
    return module


def _run(name: str, *arguments: JsonValue) -> HeldValue:
    values = tuple(json_value(json.loads(json.dumps(item))) for item in arguments)
    return invoke_entry(_module(), name, values).value


def _number(name: str, *arguments: JsonValue) -> float:
    value = _run(name, *arguments)
    assert isinstance(value, torch.Tensor | int | float)
    return float(value)


def test_records_lists_and_options_read_from_json():
    assert _number("references", RECORDING) == 2
    assert _number("references", {**RECORDING, "refs": []}) == 0
    assert _number("score_or", RECORDING, 0.5) == 0.5
    assert _number("score_or", {**RECORDING, "score": 0.25}, 0.5) == 0.25


def test_families_strings_variants_and_products_read_from_json():
    assert _number("area", {"Box": [2, 3]}) == 6
    assert _number("area", {"Dot": []}) == 0
    assert _run("joined", [["a", "b"], ["c", "d"]]) == "abcd"
    assert _run("pick", {"left": 3}) == "3"
    assert _run("pick", {"right": "x"}) == "x"
    assert _run("pair", [4, "n"]) == "n4"


def test_null_and_the_one_position_read_as_unit():
    assert _number("unit_and", None, 3) == 3
    assert _number("unit_and", 0, 3) == 3
    with pytest.raises(ExecutionFailure) as error:
        _run("unit_and", 1, 3)
    assert (
        "argument 0 (u) does not inhabit Unit: $u does not read as Unit: 1 is not "
        "a position of Unit, whose one element is at the integer position 0"
        in str(error.value)
    )
    with pytest.raises(ExecutionFailure) as error:
        _run("unit_and", "", 3)
    assert (
        "argument 0 (u) does not inhabit Unit: $u does not read as Unit: '' is not null"
        in str(error.value)
    )


RECORD_TYPE = (
    "{hyp : String, refs : Seq[{text : String, who : String}], score : Maybe[Real]}"
)
"""The checked type of a ``Recording``, as a refusal renders it."""


@pytest.mark.parametrize(
    ("name", "arguments", "message"),
    [
        (
            "references",
            ({**RECORDING, "refs": [{"who": "t1"}]},),
            f"argument 0 (r) does not inhabit {RECORD_TYPE}: $r.refs[0] does not "
            "read as {text : String, who : String}: missing text",
        ),
        (
            "references",
            ({**RECORDING, "extra": 1},),
            f"argument 0 (r) does not inhabit {RECORD_TYPE}: $r does not read as "
            f"{RECORD_TYPE}: unknown extra",
        ),
        (
            "references",
            ({**RECORDING, "refs": {"who": "t1", "text": "a"}},),
            f"argument 0 (r) does not inhabit {RECORD_TYPE}: $r.refs does not read "
            "as Seq[{text : String, who : String}]: a list is a JSON array",
        ),
        (
            "score_or",
            ({**RECORDING, "score": "high"}, 0.5),
            f"argument 0 (r) does not inhabit {RECORD_TYPE}: $r.score does not "
            "read as Real: 'high' is not a number",
        ),
        (
            "score_or",
            (RECORDING, None),
            "argument 1 (fallback) does not inhabit Real: $fallback does not read "
            "as Real: null is not a number",
        ),
        (
            "area",
            ({"Circle": [1]},),
            "argument 0 (s) does not inhabit Shape: $s does not read as Shape: "
            "'Circle' is not a constructor",
        ),
        (
            "area",
            ({"Box": [1]},),
            "argument 0 (s) does not inhabit Shape: $s.Box does not read as Shape: "
            "Box takes an array of 2 fields",
        ),
        (
            "joined",
            ([["a", 1], ["c", "d"]],),
            "argument 0 (xs) does not inhabit String[Fin 2, Fin 2]: $xs[0][1] does "
            "not read as String: 1 is not a string",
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


@pytest.mark.parametrize(
    ("name", "argument"),
    [
        ("same_recording", RECORDING),
        ("same_recording", {**RECORDING, "refs": [], "score": 0.25}),
        ("same_shape", {"Box": [2, 3]}),
        ("same_shape", {"Dot": []}),
        ("same_choice", {"left": 3}),
        ("same_choice", {"right": "x"}),
        ("same_pair", [4, "n"]),
        ("same_strings", [["a", "b"], ["c", "d"]]),
        ("same_scores", [0.5, None, 1.5]),
        ("same_scores", []),
    ],
)
def test_a_stored_run_value_reads_back_as_the_argument_it_came_from(
    name: str, argument: JsonValue
) -> None:
    module = _module()
    first = invoke_entry(module, name, (json_value(argument),))
    stored = json.loads(json.dumps(first.to_data()))["value"]
    read = stored_host_value(
        declaration_registry(module), first.result.result_type, stored
    )
    assert read == argument
    again = invoke_entry(module, name, (json_value(read),))
    assert json.loads(json.dumps(again.to_data()))["value"] == stored


def test_a_stored_exact_number_reads_back_exactly():
    registry = declaration_registry(_module())
    assert stored_host_value(registry, REAL, "1/3") == Fraction(1, 3)
    assert stored_host_value(registry, INT, ["4", 5]) == [Fraction(4), 5]
    with pytest.raises(HostValueError, match=r"\$: 'x' is not a number"):
        stored_host_value(registry, REAL, "x")


def test_a_stored_value_of_another_form_is_refused_with_its_path():
    module = _module()
    first = invoke_entry(module, "same_recording", (json_value(RECORDING),))
    stored = json.loads(json.dumps(first.to_data()))["value"]
    stored["refs"]["constructor"] = "qiec:constructor:unknown"
    registry = declaration_registry(module)
    with pytest.raises(HostValueError, match=r"\$\.refs\[0\]: a stored list"):
        stored_host_value(registry, first.result.result_type, stored)
    with pytest.raises(HostValueError, match="the run stopped before"):
        stored_host_value(registry, REAL, {"hole": "?h", "type": "Real"})


def test_tensor_entries_read_by_their_dtype_and_keep_their_graph():
    module = _module()
    x = torch.tensor(0.25, dtype=torch.float64, requires_grad=True)
    y = torch.tensor(0.5, dtype=torch.float64)
    value = invoke_entry(module, "total", ((x * 2.0, y),)).value
    assert isinstance(value, torch.Tensor)
    value.backward()
    assert x.grad is not None and float(x.grad) == 2.0
    count = invoke_entry(module, "count", ((torch.tensor(1), torch.tensor(2)),))
    assert isinstance(count.value, torch.Tensor) and int(count.value) == 3
    with pytest.raises(ExecutionFailure, match=r"\$xs\[1\].*is not a number"):
        invoke_entry(module, "total", ((y, torch.tensor(True)),))
    with pytest.raises(ExecutionFailure, match=r"\$ns\[1\].*is not an integer"):
        invoke_entry(module, "count", ((torch.tensor(1), torch.tensor(1.5)),))


DEDUCTIONS = """import std.semiring

object Term : FinSet 4
deduction Words : Term -> Term [start=S, depth=1]
    atoms S, span, a
    lexicon
        "a" : S = a

deduction Facts : Term -> Term [start=B, depth=1]
    atoms A, B
    rule step : A |- B
"""


@cache
def _deductions() -> QiecModule:
    module = loads(DEDUCTIONS).qiec
    assert module is not None
    return module


@pytest.mark.parametrize("tokens", [3, {"a": 1}, torch.tensor(1.0)])
def test_tokens_without_a_length_are_refused_at_the_argument(tokens):
    with pytest.raises(ExecutionFailure) as caught:
        run_deduction(_deductions(), "Words", tokens=tokens)
    assert caught.value.diagnostic.code == "qiec-run-argument"
    assert "argument 0 (tokens) does not inhabit String[Fin" in str(caught.value)
    assert "is not an array" in str(caught.value)


@pytest.mark.parametrize(
    ("axioms", "weights", "argument"),
    [(3, [0.0], "argument 0 (axioms)"), ([], 3, "argument 1 (")],
)
def test_axioms_without_a_length_are_refused_at_the_argument(axioms, weights, argument):
    with pytest.raises(ExecutionFailure) as caught:
        run_deduction(_deductions(), "Facts", axioms=axioms, axiom_weights=weights)
    assert caught.value.diagnostic.code == "qiec-run-argument"
    assert argument in str(caught.value)
    assert "3 is not an array" in str(caught.value)
