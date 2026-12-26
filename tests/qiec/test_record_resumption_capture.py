"""A record or variant of duplicable values may be captured by a multi-shot resumption.

A resumption that runs its continuation more than once copies the values the
continuation reads. A record and a variant are never mutated once built, so a
copy shares a field with the original exactly when the field is shared: the
record is duplicable when its fields are. The tests run a record kept live
across a draw whose handler resumes once per outcome, a record read inside a
`marginalize` block, a variant kept live in the same way, and a tensor of laws
the program constructs before a `marginalize` block, whose parameters are
tensors, and check that a record whose field is a finite law a host supplies,
which has no copy permission, is still refused before either shot.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from quivers.dsl import Compiler, parse
from quivers.qiec import ExecutionFailure, run_named
from quivers.qiec.execution import ExecutionTraceEvent
from quivers.qiec.evaluator import RuntimeConstructor, RuntimeRecord
from quivers.qiec.module import validate_module
from quivers.qiec.structured_sampleables import FiniteSampleable
from quivers.qiec.types import TypeApplication
from quivers.testing import run_module

_CHANCE = """\
effect Chance
    choose : Real -> Int

instance chance : Chance

handler expectation for Chance : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return value =>
        return value
    choose(p : Real) resumes omega =>
        let first <- resume(1)
        let second <- resume(0)
        return p * first + (1.0 - p) * second
"""

_RECORD = (
    _CHANCE
    + """
record Timed {occurred : Real, available : Real}

define frame_after(scene : Timed, gaze : Int) : Timed !{} =
    let delay = select(gaze == 1, 0.5, 1.5)
    return {occurred = scene.available, available = scene.available + delay}

define seen(scene : Timed) : Real !{chance} =
    let gaze <- perform chance.choose(0.75)
    let frame <- frame_after(scene, gaze)
    return frame.available - scene.available

define expected_elapsed() : Real !{} =
    let scene : Timed = {occurred = 0.0, available = 0.0}
    handle chance with expectation in
        seen(scene)

test "a record kept across the draw" [numbers=float64] =
    expect expected_elapsed() == 0.75 within 1e-15
"""
)

_NESTED = (
    _CHANCE
    + """
record Span {start : Real, stop : Real}
record Window {span : Span, weights : Real[Fin 2]}

define reads(window : Window) : Real !{chance} =
    let side <- perform chance.choose(0.25)
    return select(side == 1, window.span.stop * window.weights[1], window.span.start * window.weights[0])

define expected_read() : Real !{} =
    let window : Window = {span = {start = 2.0, stop = 4.0}, weights = [1.0, 3.0]}
    handle chance with expectation in
        reads(window)

test "a nested record with a tensor field" [numbers=float64] =
    expect expected_read() == 4.5 within 1e-15
"""
)

_VARIANT = (
    _CHANCE
    + """
define base(mark : <none, some : Real>) : Real !{} =
    case mark
        none =>
            return 0.0
        some(v) =>
            return v

define kept(mark : <none, some : Real>) : Real !{chance} =
    let side <- perform chance.choose(0.5)
    let b <- base(mark)
    return b + real(side)

define expected_kept() : Real !{} =
    let mark : <none, some : Real> = <some = 2.0>
    handle chance with expectation in
        kept(mark)

test "a variant kept across the draw" [numbers=float64] =
    expect expected_kept() == 2.5 within 1e-15
"""
)

_MARGINALIZE = """\
import std.weights as Weights

object Trial : FinSet 1
object Coin : FinSet 2

record Pair {left : Real, right : Real}

define start() : Pair !{} =
    let pair : Pair = {left = 0.25, right = 0.75}
    return pair

program reads_record(y : Bool) : Trial -> Trial
    let pair <- start()
    let law = [0.5, 0.5]
    marginalize c : Coin <- Categorical(probs=law)
        let chance = select(c == 1, pair.left, pair.right)
        observe y <- Bernoulli(probs=chance)
    return y

define run(y : Bool) : Bool * LogWeight !{} =
    handle score with Weights.weigh[Bool] in
        reads_record(y)

define probability(y : Bool) : Real !{} =
    let result <- run(y)
    return exp(weight_value(result[1]))

test "a record read inside the block" [numbers=float64] =
    expect probability(true) == 0.5 within 1e-15
"""

_LAWS = """\
import std.weights as Weights

object Trial : FinSet 1
object Target : FinSet 2

define centered(center : Real) : Sampleable[Real] !{} =
    return Normal(loc=center, scale=1.0)

object Values : Real 1

program lands(laws : (Sampleable[Real])[Fin 2], observed : Real) : Trial -> Values
    marginalize target : Target <- Categorical(logits=[0.0, 0.0])
        let law = laws[target]
        observe observed <- law
    return observed

define run() : Real * LogWeight !{} =
    let laws <- traverse([0.0, 6.0], center -> centered(center))
    handle score with Weights.weigh[Real] in
        lands(laws, 2.0)

define log_evidence() : Real !{} =
    let result <- run()
    return weight_value(result[1])

test "a tensor of constructed laws read inside the block" [numbers=float64] =
    expect log_evidence() == -3.6096100286268875 within 1e-12
"""


def _statuses(source: str, tmp_path: Path) -> list[tuple[str, str, str]]:
    """Run a module's tests.

    Parameters
    ----------
    source : str
        The module.
    tmp_path : Path
        Where to write it.

    Returns
    -------
    list[tuple[str, str, str]]
        Each test's name, status and message; a module that fails to load
        fails the calling test.
    """
    path = tmp_path / "main.qvr"
    path.write_text(source)
    report = run_module(path, roots=(tmp_path,))
    assert not report.error, report.error
    return [(result.name, result.status, result.message) for result in report.results]


@pytest.mark.parametrize(
    ("source", "name"),
    [
        (_RECORD, "a record kept across the draw"),
        (_NESTED, "a nested record with a tensor field"),
        (_VARIANT, "a variant kept across the draw"),
        (_MARGINALIZE, "a record read inside the block"),
        (_LAWS, "a tensor of constructed laws read inside the block"),
    ],
    ids=["record", "nested-record", "variant", "marginalize", "laws"],
)
def test_an_immutable_value_of_duplicable_parts_is_captured(
    source: str, name: str, tmp_path: Path
) -> None:
    assert _statuses(source, tmp_path) == [(name, "passed", "")]


_LAW = """\
family Meaning : Type
    constructor word : Meaning
    constructor other : Meaning

record Carried {law : Sampleable[Meaning], scale : Real}

effect Fan
    choose : Real -> Real

instance fan : Fan

handler twice for Fan : Real -> Real [coverage=total, forwards=none, implementation=authored]
    choose(v : Real) resumes omega =>
        let first <- resume(v)
        let second <- resume(v + 1.0)
        return first + second

define reads(carried : Carried) : Real !{fan} =
    let chosen <- perform fan.choose(0.0)
    let term = (word() : Meaning)
    return chosen * carried.scale + weight_value(log_prob(carried.law, term))

define held(carried : Carried) : Real !{} =
    handle fan with twice in
        reads(carried)
"""


def test_a_record_holding_a_law_is_refused_before_either_shot() -> None:
    module = Compiler(parse(_LAW), module_name="record_law").qiec_module
    assert module is not None
    family = next(item for item in module.families if item.name == "Meaning")
    element = TypeApplication(constructor=family.type_constructor, arguments=())
    law = FiniteSampleable(
        element=element,
        values=tuple(
            RuntimeConstructor(
                constructor=constructor,
                static_arguments=(),
                fields=(),
                result_type=element,
            )
            for constructor in family.constructors
        ),
        log_weights=torch.zeros(2, dtype=torch.float64),
        registry=validate_module(module),
    )
    carried = RuntimeRecord(labels=("law", "scale"), values=(law, torch.tensor(2.0)))
    events: list[ExecutionTraceEvent] = []
    with pytest.raises(ExecutionFailure, match="captures nonduplicable local"):
        run_named(module, "held", (carried,), observer=events.append)
    assert sum(event.event == "operation.requested" for event in events) == 1
    assert all(event.event != "resumption.invoked" for event in events)
