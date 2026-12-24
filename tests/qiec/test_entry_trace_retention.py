"""A run keeps its trace only for a caller that reads it.

A run emits trace events in proportion to its machine steps: a program
that parses a sentence with a counting chart emits hundreds of thousands
for eight words, and a run that keeps them holds memory without bound. The
QVR test runner reads only a run's value, so it declares that it reads no
trace, and the run holds only its live state.

The bound is pinned exactly: the number of events a test's program run
records is zero, an integer equality that no tolerance can widen. The same
counter sees every event of the same program run when recording is
declared, so the zero is not the counter failing to see them; and
`invoke_entry` honours the declaration for a computation and a program
alike, with recording kept where a caller reads the trace, as `qvr run`
does.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import torch

from quivers.dsl import loads
from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.qiec import execution
from quivers.qiec.entries import invoke_entry
from quivers.qiec.execution import ExecutionTraceEvent, ExecutionTraceRecorder
from quivers.dsl.ast_nodes.testing import TestDecl
from quivers.qiec.module import QiecModule
from quivers.testing.runner import CheckedModule, check_module, run_test

SOURCE = """import std.semiring

object Token : FinSet 1
object Score : Real 1

deduction Bracketed[W = std.semiring.Counting] : Token -> Token [start=S]
    atoms S, np, w
    constructor cat : Int, Int -> Item
    rule lift : span(I, J, np) |- cat(I, J)
    rule join : cat(I, J), cat(J, K) |- cat(I, K)
    rule finish : cat(I, J) |- span(I, J, S)
    lexicon
        "Kim" : np = w

program bracketings : Token -> Score
    let chart = parse(Bracketed, sentence)
    score count = chart.goal_weight()
    return count

define doubled(x : Int) : Int !{} =
    return x + x

test "four words have five bracketings" [numbers=float64] =
    expect bracketings(sentence=["Kim", "Kim", "Kim", "Kim"]) == 5 within 1e-9
"""

SENTENCE = ("Kim", "Kim", "Kim", "Kim")


@pytest.fixture
def recorded(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[int]]:
    """Count every event any run records, as a one-element list.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Installs the counting recorder.

    Yields
    ------
    list[int]
        The count, updated as runs record.
    """
    count = [0]
    original = ExecutionTraceRecorder.__call__

    def counting(self: ExecutionTraceRecorder, event: ExecutionTraceEvent) -> None:
        count[0] += 1
        original(self, event)

    monkeypatch.setattr(execution.ExecutionTraceRecorder, "__call__", counting)
    yield count


def _checked() -> tuple[CheckedModule, TestDecl]:
    """The module checked as `qvr test` checks it, and its one test.

    Returns
    -------
    tuple[CheckedModule, TestDecl]
        The checked module and its test.
    """
    flat = interpret_source(SOURCE, loader=MappingLoader({}))
    expansion = expand_meta(flat.module, module_name="main", file_path="main.qvr")
    return check_module(expansion.module, "main.qvr"), expansion.module.tests[0]


def _module() -> QiecModule:
    """The checked QIEC module a loaded program runs its entries in.

    Returns
    -------
    QiecModule
        The module.
    """
    module = loads(SOURCE).qiec
    assert module is not None
    return module


def test_a_test_runs_its_program_without_recording_a_trace(
    recorded: list[int],
) -> None:
    """The chart parse counts five bracketings and records no event."""
    checked, test = _checked()
    result = run_test(checked, test)
    assert result.status == "passed", result.message
    assert recorded[0] == 0


def test_invoke_entry_keeps_a_programs_trace_only_when_asked(
    recorded: list[int],
) -> None:
    """A program run's result holds the trace by default and none when the
    caller declares it reads none; the value is the same, and the counter
    the runner's test reads sees every event the kept trace holds."""
    module = _module()
    kept = invoke_entry(module, "bracketings", data={"sentence": SENTENCE})
    dropped = invoke_entry(
        module, "bracketings", data={"sentence": SENTENCE}, record_trace=False
    )
    assert isinstance(kept.value, torch.Tensor)
    assert isinstance(dropped.value, torch.Tensor)
    assert kept.value.item() == dropped.value.item() == 5.0
    assert len(kept.result.trace) > 1000
    assert recorded[0] == len(kept.result.trace)
    assert dropped.result.trace == ()


def test_invoke_entry_keeps_a_computations_trace_only_when_asked() -> None:
    """A computation run follows the same declaration."""
    module = _module()
    kept = invoke_entry(module, "doubled", (3,))
    dropped = invoke_entry(module, "doubled", (3,), record_trace=False)
    assert isinstance(kept.value, torch.Tensor)
    assert isinstance(dropped.value, torch.Tensor)
    assert kept.value.item() == dropped.value.item() == 6
    assert kept.result.trace
    assert dropped.result.trace == ()
