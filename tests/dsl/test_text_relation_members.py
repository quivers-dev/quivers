"""The QVR surface of generated relation queries: typing, refusals, and attachment.

The values of the queries are checked against enumerated paths in
`tests/qiec/test_text_relation_queries.py`; this module checks what the
checker accepts and refuses, that derivatives reach the weights record,
and that every way of running checked code attaches the query handlers.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path

import pytest
import torch

from quivers.cli import main
from quivers.cli.repl_session import ReplSession
from quivers.dsl import loads, parse
from quivers.dsl.qiec_tooling import qiec_binding_map
from quivers.qiec import ExecutionFailure
from quivers.qiec.entries import invoke_entry
from quivers.transpile.qiec_ir import outcome_capability_diagnostics

_RELATIONS = """import std.strings as S

object Sigma : {a, b}

relation edit [algebra=markov, states=1]
    input Sigma
    output Sigma
    initial 0 [weight=one]
    arc 0 -> 0 [labels=(0, 0), weight=copy]
    arc 0 -> 0 [labels=(1, 1), weight=copy]
    arc 0 -> 0 [labels=(0, 1), weight=sub]
    arc 0 -> 0 [labels=(1, 0), weight=sub]
    arc 0 -> 0 [labels=(0, eps), weight=del]
    arc 0 -> 0 [labels=(1, eps), weight=del]
    arc 0 -> 0 [labels=(eps, 0), weight=ins]
    arc 0 -> 0 [labels=(eps, 1), weight=ins]
    final 0 [weight=stop]

relation twice = compose(edit, edit)
relation heard = project(twice, (1))
relation said = project(twice, (0))

define weights(copy : Real, sub : Real, del : Real, ins : Real) : edit.Weights !{} =
    return {one = 1.0, copy = copy, sub = sub, del = del, ins = ins, stop = 0.9}
"""

_QUERIES = """
export define pair(x : String, y : String, copy : Real, sub : Real, del : Real, ins : Real) : Real !{} =
    let w <- weights(copy, sub, del, ins)
    let limits <- S.limits()
    edit.weight(edit.tape0(x), edit.tape1(y), w, limits)

export define conditional(x : String, y : String, copy : Real, sub : Real, del : Real, ins : Real) : LogWeight !{} =
    let w <- weights(copy, sub, del, ins)
    let limits <- S.limits()
    edit.log_prob(edit.tape0(x), edit.tape1(y), w, limits)

export define deletions(x : String, copy : Real, sub : Real, del : Real, ins : Real) : Real !{} =
    let w <- weights(copy, sub, del, ins)
    let limits <- S.limits()
    let counts <- edit.expected_counts(edit.tape0(x), edit.any1, w, limits)
    return counts.del + 2.0 * counts.ins

export define derived(x : String, copy : Real, sub : Real, del : Real, ins : Real) : LogWeight !{} =
    let w <- weights(copy, sub, del, ins)
    let limits <- S.limits()
    twice.log_prob(twice.tape0(x), twice.tape1(x), {w with unused = 3.0}, limits)

export define spoken(y : String, copy : Real) : Real !{} =
    let w <- weights(copy, 0.1, 0.05, 0.05)
    heard.entropy(heard.tape0(y), w, {states = 4096, work = 65536, closure = 64})

export define rendered(x : String) : String !{} =
    let w <- weights(0.7, 0.1, 0.05, 0.05)
    let limits <- S.limits()
    let path <- edit.best(edit.tape0(x), edit.any1, w, limits)
    edit.text1(path.tape1)

export define acyclic(x : String) : Real !{} =
    let w <- weights(0.7, 0.1, 0.05, 0.05)
    edit.entropy(edit.tape0(x), edit.any1, w, {states = 4096, work = 65536, closure = 0})

export define cramped(x : String) : Real !{} =
    let w <- weights(0.7, 0.1, 0.05, 0.05)
    edit.weight(edit.tape0(x), edit.tape1(x), w, {states = 2, work = 65536, closure = 0})
"""


@cache
def _module():
    return loads(_RELATIONS + _QUERIES).qiec


def _refusal(body: str) -> str:
    with pytest.raises(Exception) as error:
        _ = loads(_RELATIONS + body).qiec
    return str(error.value)


def test_primitive_and_derived_relations_generate_the_same_members():
    bindings = qiec_binding_map(parse(_RELATIONS))
    for relation, tapes, conditional in (
        ("edit", 2, True),
        ("twice", 2, True),
        ("heard", 1, True),
        ("said", 1, False),
    ):
        names = [
            "weight",
            "expected_counts",
            "best",
            "sample",
            "entropy",
            *(["log_prob"] if conditional else []),
        ]
        for tape in range(tapes):
            assert bindings[f"{relation}.Tape{tape}"].kind == "family"
            for constructor in (f"tape{tape}", f"tape{tape}_split", f"any{tape}"):
                assert bindings[f"{relation}.{constructor}"].kind == "constructor"
            names.append(f"text{tape}")
        for name in names:
            binding = bindings[f"{relation}.{name}"]
            assert binding.kind == "computation"
            assert binding.owner == bindings[relation].owner
        assert f"{relation}.pair_weight" not in bindings
        assert f"{relation}.conditional_log_prob" not in bindings
        assert f"{relation}.expected_edit_count" not in bindings
    # a relation with no output tape has no conditional to normalize
    assert "said.log_prob" not in bindings
    # traversals by arc need arcs that the source names
    assert bindings["edit.expected_arc_counts"].kind == "computation"
    assert "twice.expected_arc_counts" not in bindings


def _finite_difference(entry: str, arguments: tuple, at: int, step: float = 1e-6):
    module = _module()
    values = list(arguments)
    shifted = []
    for sign in (1.0, -1.0):
        values[at] = arguments[at] + sign * step
        result = invoke_entry(module, entry, tuple(values)).value
        shifted.append(float(result))
    return (shifted[0] - shifted[1]) / (2 * step)


@pytest.mark.parametrize(
    ("entry", "words"),
    [
        ("pair", ("ab", "b")),
        ("conditional", ("ab", "bb")),
        ("deletions", ("ab",)),
        ("derived", ("ba",)),
    ],
)
def test_derivatives_reach_the_weights_record(entry, words):
    module = _module()
    point = (0.6, 0.15, 0.05, 0.03)
    leaves = tuple(
        torch.tensor(value, dtype=torch.float64, requires_grad=True) for value in point
    )
    result = invoke_entry(module, entry, (*words, *leaves)).value
    assert isinstance(result, torch.Tensor) and result.requires_grad
    gradients = torch.autograd.grad(result, leaves)
    for index, gradient in enumerate(gradients):
        expected = _finite_difference(entry, (*words, *point), len(words) + index)
        assert float(gradient) == pytest.approx(expected, rel=1e-5, abs=1e-8)


def test_a_record_with_more_fields_is_accepted_and_a_missing_field_is_named():
    module = _module()
    derived = invoke_entry(module, "derived", ("ab", 0.6, 0.15, 0.05, 0.03)).value
    assert torch.isfinite(derived)
    message = _refusal(
        """
export define short(x : String) : Real !{} =
    let limits <- S.limits()
    edit.weight(edit.tape0(x), edit.tape1(x), {one = 1.0, copy = 0.5, sub = 0.1, del = 0.1, stop = 0.9}, limits)
"""
    )
    assert "ins" in message


def test_an_observation_of_another_tape_is_refused():
    message = _refusal(
        """
export define swapped(x : String) : Real !{} =
    let w <- weights(0.6, 0.1, 0.1, 0.1)
    let limits <- S.limits()
    edit.weight(edit.tape1(x), edit.tape0(x), w, limits)
"""
    )
    assert "edit.Tape0" in message and "edit.Tape1" in message


def test_a_limits_record_of_the_wrong_shape_is_refused():
    message = _refusal(
        """
export define unbounded(x : String) : Real !{} =
    let w <- weights(0.6, 0.1, 0.1, 0.1)
    edit.weight(edit.tape0(x), edit.tape1(x), w, {states = 10, work = 10})
"""
    )
    assert "closure" in message


def test_a_cycle_without_closure_names_the_limit():
    module = _module()
    with pytest.raises(ExecutionFailure, match="raise `closure`"):
        invoke_entry(module, "acyclic", ("ab",))


def test_a_symbol_outside_the_alphabet_names_the_tape_and_symbol():
    module = _module()
    with pytest.raises(ExecutionFailure, match="tape 1 of 'edit'.*'c'"):
        invoke_entry(module, "pair", ("ab", "ac", 0.6, 0.1, 0.1, 0.1))


def test_a_state_limit_names_the_limit():
    module = _module()
    with pytest.raises(ExecutionFailure, match="raise `states`"):
        invoke_entry(module, "cramped", ("abab",))


def test_exact_numbers_are_refused_with_the_number_domain_to_use():
    from quivers.qiec.numbers import NumberDomain

    with pytest.raises(ExecutionFailure, match="float64 numbers"):
        invoke_entry(
            _module(),
            "pair",
            ("ab", "ab", 0.5, 0.25, 0.125, 0.125),
            numbers=NumberDomain.exact(),
        )


def test_a_weight_outside_the_algebra_names_the_field():
    module = _module()
    with pytest.raises(ExecutionFailure, match="weight 'sub'"):
        invoke_entry(module, "pair", ("ab", "ab", 0.6, -0.1, 0.1, 0.1))


def test_best_renders_its_output_word():
    module = _module()
    assert invoke_entry(module, "rendered", ("abba",)).value == "abba"


@pytest.mark.parametrize("target", ["stan", "pyro", "numpyro", "pymc", "turing"])
def test_every_query_entry_is_refused_by_a_target_with_its_capability(target):
    module = _module()
    refused = {
        item.computation
        for item in outcome_capability_diagnostics(module, target)
        if item.feature == "text-relation-query"
    }
    assert {
        "pair",
        "conditional",
        "deletions",
        "derived",
        "spoken",
        "rendered",
    } <= refused


_PROGRAM = """
object Item : FinSet 1
object Out : Real 1

define likelihood(copy : Real) : Real !{} =
    let w <- weights(copy, 0.1, 0.05, 0.05)
    let limits <- S.limits()
    let first <- edit.log_prob(edit.tape0("ab"), edit.tape1("ab"), w, limits)
    let second <- edit.log_prob(edit.tape0("ba"), edit.tape1("b"), w, limits)
    return weight_value(first) + weight_value(second)

define drawn(copy : Real) : Real !{random} =
    let w <- weights(copy, 0.1, 0.05, 0.05)
    let limits <- S.limits()
    let path <- edit.sample(edit.tape0("ab"), edit.any1, w, limits)
    return path.weight

export program fit : Item -> Out
    let copy <- sample Beta(concentration1=4.0, concentration0=2.0)
    let ll <- likelihood(copy)
    score observed = ll
    return ll

export program simulate : Item -> Out
    let weight <- drawn(0.6)
    return weight

experiment simulated
    program simulate
    infer sample
    seed 3

experiment svi_fit
    program fit
    infer svi(steps = 3, draws = 4)
    seed 1

experiment nuts_fit
    program fit
    infer nuts(warmup = 3, draws = 3, chains = 1)
    seed 1

experiment pathfinder_fit
    program fit
    infer pathfinder(paths = 1, draws = 4)
    seed 1
"""


def _project(tmp_path: Path, source: str, name: str = "model.qvr") -> Path:
    (tmp_path / ".qvr").mkdir(exist_ok=True)
    path = tmp_path / name
    path.write_text(source)
    return path


def test_qvr_run_attaches_the_query_handlers(tmp_path, capsys):
    path = _project(tmp_path, _RELATIONS + _QUERIES)
    assert main(["run", str(path), "rendered", '"ab"', "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["value"] == "ab"


def test_the_repl_attaches_the_query_handlers(tmp_path):
    path = _project(tmp_path, _RELATIONS + _QUERIES)
    session = ReplSession()
    loaded = session.dispatch(f":load {path}")
    assert loaded.ok, loaded.diagnostics
    run = session.run_computation("rendered '\"ba\"'")
    assert run.ok, run.diagnostics
    assert "ba" in run.body


def test_qvr_test_and_example_fences_attach_the_query_handlers(tmp_path, capsys):
    arguments = ("ab", "ab", 0.6, 0.15, 0.05, 0.03)
    value = float(invoke_entry(_module(), "pair", arguments).value)
    document = (
        "# Queries\n\n```qvr\n"
        + _RELATIONS
        + _QUERIES
        + "```\n\n```qvr example\n"
        + 'expect rendered("abba") == "abba"\n'
        + f'expect pair("ab", "ab", 0.6, 0.15, 0.05, 0.03) == {value!r} within 1e-12\n'
        + "```\n"
    )
    path = _project(tmp_path, document, "queries.qvr.md")
    assert main(["test", str(path)]) == 0, capsys.readouterr().out


@pytest.mark.parametrize(
    "experiment", ["simulated", "svi_fit", "nuts_fit", "pathfinder_fit"]
)
def test_experiments_and_fits_attach_the_query_handlers(tmp_path, capsys, experiment):
    path = _project(tmp_path, _RELATIONS + _PROGRAM)
    assert main(["experiment", "run", f"{path}:{experiment}"]) == 0, capsys.readouterr()
