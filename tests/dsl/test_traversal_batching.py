"""A traversal of relation queries is one batched engine request.

``traverse(ps, p -> R.log_prob(R.tape0(p.m), R.tape1(p.h), w, lim))`` with
weights and limits that do not depend on the item reaches the engine as
one ``evaluate_batch`` call; the answers equal the loop's exactly (their
gradients to rounding, summed in another order), with the batching switched off, and the engine switched
off runs the loop. A relation with constant weights (read through its
slots, its counts rebuilt from the slots') batches too; items with their
own weights run as a loop.
"""

from __future__ import annotations

from functools import cache

import pytest
import torch

import quivers.qiec._text_relation as text_relation
from quivers.core.relations.switches import engine_options
from quivers.dsl import loads
from quivers.qiec._traversal_batching import traversal_batching
from quivers.qiec.entries import invoke_entry, json_value
from quivers.qiec.evaluator import RuntimeRecord

SOURCE = """import std.strings as S

object Sigma : {a, b}

relation channel [algebra=markov]
    input Sigma
    output Sigma
    state q
    initial q [weight=1.0]
    for x : Sigma
        arc q -> q [labels=(x, x), weight=keep]
        arc q -> q [labels=(x, eps), weight=drop]
        arc q -> q [labels=(eps, x), weight=ins]
    final q [weight=stop]

relation edit [algebra=logprob]
    input Sigma
    output Sigma
    state q
    initial q [weight=start]
    for x : Sigma, y : Sigma
        arc q -> q [labels=(x, y), weight=sub[x, y]]
    for x : Sigma
        arc q -> q [labels=(x, eps), weight=del]
    final q [weight=stop]

record Pair {m : String, h : String}
record Own {m : String, h : String, keep : Real}

export define scores[n : Nat](ps : Pair[Fin n], w : {keep : Real, drop : Real, ins : Real, stop : Real}) : LogWeight[Fin n] !{} =
    let lim <- S.limits()
    let ls <- traverse(ps, p -> channel.log_prob(channel.tape0(p.m), channel.tape1(p.h), w, lim))
    return ls

export define masses[n : Nat](ps : Pair[Fin n], w : {keep : Real, drop : Real, ins : Real, stop : Real}) : Real[Fin n] !{} =
    let lim <- S.limits()
    let ls <- traverse(ps, p -> channel.weight(channel.tape0(p.m), channel.any1, w, lim))
    return ls

export define counts[n : Nat](ps : Pair[Fin n], w : {keep : Real, drop : Real, ins : Real, stop : Real}) : channel.Counts[Fin n] !{} =
    let lim <- S.limits()
    let cs <- traverse(ps, p -> channel.expected_counts(channel.tape0(p.m), channel.tape1(p.h), w, lim))
    return cs

export define edits[n : Nat](ps : Pair[Fin n], w : edit.Weights) : Real[Fin n] !{} =
    let lim <- S.limits()
    let es <- traverse(ps, p -> edit.entropy(edit.tape0(p.m), edit.tape1(p.h), w, lim))
    return es

define own_score(o : Own) : LogWeight !{} =
    let lim <- S.limits()
    let l <- channel.log_prob(channel.tape0(o.m), channel.tape1(o.h), {keep = o.keep, drop = 0.1, ins = 0.05, stop = 0.25}, lim)
    return l

export define owns[n : Nat](os : Own[Fin n]) : LogWeight[Fin n] !{} =
    let ls <- traverse(os, o -> own_score(o))
    return ls
"""


@pytest.mark.parametrize("extent", ["2", "n"])
def test_tail_traversal_infers_the_item_shape_from_the_result(extent: str) -> None:
    """Infer each row's static width from the traversal's two-axis result."""
    static_parameters = "[n : Nat, k : Nat]" if extent == "n" else "[k : Nat]"
    module = loads(
        f"""
define row[k : Nat](x : Real) : Real[Fin k] !{{}} =
    return for col : Fin k. x + real(int(col))

export define rows{static_parameters}(xs : Real[Fin {extent}]) : Real[Fin {extent}, Fin k] !{{}} =
    traverse(xs, x -> row(x))
"""
    ).qiec
    assert module is not None
    statics = ("n=2", "k=3") if extent == "n" else ("k=3",)
    result = invoke_entry(
        module,
        "rows",
        (torch.tensor([2.0, 5.0], dtype=torch.float64),),
        static_arguments=statics,
    ).value
    torch.testing.assert_close(
        result, torch.tensor([[2.0, 3.0, 4.0], [5.0, 6.0, 7.0]], dtype=torch.float64)
    )


PAIRS = [
    {"m": "ab", "h": "a"},
    {"m": "ba", "h": "bb"},
    {"m": "aab", "h": "ab"},
    {"m": "b", "h": "b"},
]


@cache
def _module():
    return loads(SOURCE).qiec


@pytest.fixture
def batches(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Count the batched engine requests."""
    counted: list[int] = []
    evaluate = text_relation._Query.evaluate_batch

    def counting(self, argument, result_type):
        counted.append(len(argument[0]))
        return evaluate(self, argument, result_type)

    monkeypatch.setattr(text_relation._Query, "evaluate_batch", counting)
    return counted


def _weights(names: tuple[str, ...], values: dict[str, object]):
    leaves = {
        name: torch.tensor(values[name], dtype=torch.float64, requires_grad=True)
        for name in names
    }
    record = RuntimeRecord(labels=names, values=tuple(leaves[name] for name in names))
    return record, leaves


def _plain(value: object) -> list[float]:
    if isinstance(value, torch.Tensor):
        return [float(item) for item in value.detach().reshape(-1)]
    if isinstance(value, tuple):
        return [item for entry in value for item in _plain(entry)]
    return [item for entry in value.values for item in _plain(entry)]  # type: ignore[attr-defined]


def _total(value: object) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.sum()
    if isinstance(value, tuple):
        return torch.stack([_total(item) for item in value]).sum()
    return torch.stack([_total(item) for item in value.values]).sum()  # type: ignore[attr-defined]


_CHANNEL = ("drop", "ins", "keep", "stop")
_CHANNEL_VALUES = {"keep": 0.6, "drop": 0.1, "ins": 0.05, "stop": 0.25}
_EDIT = ("del", "start", "stop", "sub")
_EDIT_VALUES = {
    "start": 0.0,
    "del": -2.0,
    "stop": -0.5,
    "sub": [[-0.1, -2.5], [-3.0, -0.2]],
}


def _evaluate(name: str, names: tuple[str, ...], values: dict[str, object]):
    record, leaves = _weights(names, values)
    result = invoke_entry(
        _module(),
        name,
        (json_value(PAIRS), record),
        static_arguments=(f"n={len(PAIRS)}",),
    ).value
    _total(result).backward()
    return _plain(result), [float(leaves[name].grad.sum()) for name in names]


@pytest.mark.parametrize(
    ("name", "names", "values"),
    [
        ("scores", _CHANNEL, _CHANNEL_VALUES),
        ("masses", _CHANNEL, _CHANNEL_VALUES),
        ("counts", _CHANNEL, _CHANNEL_VALUES),
        ("edits", _EDIT, _EDIT_VALUES),
    ],
)
def test_a_traversal_of_queries_is_one_request_with_the_loops_answers(
    batches, name, names, values
):
    batched = _evaluate(name, names, values)
    assert batches == [len(PAIRS)]
    with traversal_batching(False):
        looped = _evaluate(name, names, values)
    assert batches == [len(PAIRS)]
    # the answers are equal exactly; the gradients are summed over the
    # items in another order (one autograd node against one per item)
    assert batched[0] == looped[0]
    assert batched[1] == pytest.approx(looped[1], rel=1e-12, abs=1e-12)
    # the engine switched off runs the loop
    with engine_options(enabled=False):
        _evaluate(name, names, values)
    assert batches == [len(PAIRS)]


def test_items_with_their_own_weights_run_as_a_loop(batches):
    owns = [dict(pair, keep=0.5 + 0.1 * index) for index, pair in enumerate(PAIRS)]
    value = invoke_entry(
        _module(), "owns", (json_value(owns),), static_arguments=(f"n={len(owns)}",)
    ).value
    assert batches == []
    assert value.shape == (len(owns),)
