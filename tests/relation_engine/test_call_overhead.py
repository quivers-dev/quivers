"""Per-call caches of a checked module: same answers, and a changed module misses.

A run of an entry used to rebuild the module's entry table, its default
runtime, and the kernel check of the entry's body on every call. These
are functions of the immutable module, so they are kept per module (and,
for the check, per registry, term, and context). The tests hold the
caches to what makes them sound: every answer equals the answer with the
caches emptied, a changed module gets its own entries, a failing check is
never remembered, and a check under a hole observer always runs.
"""

from __future__ import annotations

import pytest
import torch

from quivers.dsl import Compiler, parse
from quivers.qiec import checking, entries, program_runtime
from quivers.qiec.checking import (
    HOLE_OBSERVER,
    CheckContext,
    KernelError,
    infer_computation,
)
from quivers.qiec.entries import entry_points, invoke_entry
from quivers.qiec.execution import _registry_of
from quivers.qiec.goals import hole_goals
from quivers.qiec.module import _REACHED_HANDLERS, QiecModule, reached_handlers

_EDIT = """\
object Sigma : {a, b}

relation edit [algebra=logprob, states=1]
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

define values(copy : Real, sub : Real) : edit.Weights !{} =
    return {one = weight(0.0), copy = weight(copy), sub = weight(sub), del = weight(-3.0), ins = weight(-4.0), stop = weight(STOP)}

export define conditional(x : String, y : String, copy : Real, sub : Real) : LogWeight !{} =
    let w <- values(copy, sub)
    edit.log_prob(edit.tape0(x), edit.tape1(y), w, {states = 100000, work = 1000000, closure = 64})

export define mass(x : String, copy : Real, sub : Real) : LogWeight !{} =
    let w <- values(copy, sub)
    edit.weight(edit.tape0(x), edit.any1, w, {states = 100000, work = 1000000, closure = 64})
"""


def _module(stop: str = "-0.1") -> QiecModule:
    module = Compiler(
        parse(_EDIT.replace("STOP", stop)), module_name="overhead"
    ).qiec_module
    assert module is not None
    return module


def _forget() -> None:
    checking._INFERRED.clear()
    _REACHED_HANDLERS.clear()
    entries._ENTRY_TABLES.clear()
    program_runtime._RUNTIMES.clear()


def _answer(module, entry: str, *words: str) -> tuple[float, list[float]]:
    weights = (
        torch.tensor(-0.3, dtype=torch.float64, requires_grad=True),
        torch.tensor(-4.0, dtype=torch.float64, requires_grad=True),
    )
    value = invoke_entry(module, entry, (*words, *weights)).value
    assert isinstance(value, torch.Tensor)
    gradient = torch.autograd.grad(value, weights)
    return float(value.detach()), [float(g) for g in gradient]


@pytest.mark.parametrize(
    ("entry", "words"),
    [("conditional", ("abba", "aba")), ("mass", ("abba",)), ("mass", ("",))],
)
def test_repeated_calls_answer_as_a_cold_call(entry, words):
    module = _module()
    _forget()
    cold = _answer(module, entry, *words)
    warm = [_answer(module, entry, *words) for _ in range(3)]
    assert all(answer == cold for answer in warm)
    _forget()
    assert _answer(module, entry, *words) == cold


def test_the_caches_are_filled_by_a_call_and_reused():
    module = _module()
    _forget()
    _answer(module, "mass", "ab")
    table = entries._ENTRY_TABLES[module]
    runtime = program_runtime._RUNTIMES[module]["mass"]
    registry = _registry_of(module)
    remembered = dict(checking._INFERRED[registry])
    assert remembered
    _answer(module, "mass", "ab")
    assert entry_points(module) is table
    assert program_runtime.computation_runtime(module, "mass") is runtime
    assert checking._INFERRED[registry] == remembered


def test_a_changed_module_misses_every_cache():
    first = _module("-0.1")
    second = _module("-0.7")
    assert first != second
    _forget()
    one = _answer(first, "mass", "ab")
    two = _answer(second, "mass", "ab")
    assert one[0] != two[0]
    assert entries._ENTRY_TABLES[first] is not entries._ENTRY_TABLES[second]
    assert _registry_of(first) is not _registry_of(second)
    assert checking._INFERRED.get(_registry_of(second))
    # the answers of each module are those of a cold call of that module
    _forget()
    assert _answer(second, "mass", "ab") == two
    assert _answer(first, "mass", "ab") == one


def test_an_equal_module_built_again_answers_alike():
    first = _module()
    again = _module()
    assert first == again
    _forget()
    assert _answer(first, "mass", "ab") == _answer(again, "mass", "ab")


def test_a_check_is_remembered_only_when_it_succeeds():
    module = _module()
    registry = _registry_of(module)
    body = next(c for c in module.computations if c.name == "mass").body
    _forget()
    # the body refers to its parameters, so it does not check in an empty
    # context: the failure is raised on every attempt and never kept
    for _ in range(2):
        with pytest.raises(KernelError):
            infer_computation(body, registry, CheckContext())
    assert not checking._INFERRED.get(registry)


def test_a_check_under_a_hole_observer_always_runs():
    source = """\
define scaled(x : Real) : Real !{} =
    let y = ?factor : Real
    return x * y
"""
    module = Compiler(parse(source), module_name="holes").qiec_module
    assert module is not None
    first = [goal.render() for goal in hole_goals(module)]
    assert first
    # a second report, after every body was checked and remembered without
    # an observer, still meets every hole
    registry = _registry_of(module)
    computation = next(c for c in module.computations if c.name == "scaled")
    context = CheckContext()
    for parameter in computation.parameters:
        context = context.extend(parameter)
    infer_computation(computation.body, registry, context)
    assert checking._INFERRED.get(registry)
    assert [goal.render() for goal in hole_goals(module)] == first
    seen = []
    token = HOLE_OBSERVER.set(lambda hole, _context: seen.append(hole.name))
    try:
        infer_computation(computation.body, registry, context)
        infer_computation(computation.body, registry, context)
    finally:
        HOLE_OBSERVER.reset(token)
    assert seen == ["factor", "factor"]


def test_the_check_memo_is_bounded(monkeypatch):
    module = _module()
    registry = _registry_of(module)
    monkeypatch.setattr(checking, "_INFERRED_LIMIT", 2)
    _forget()
    for name in ("values", "conditional", "mass"):
        computation = next(c for c in module.computations if c.name == name)
        context = CheckContext()
        for parameter in computation.parameters:
            context = context.extend(parameter)
        infer_computation(computation.body, registry, context)
    assert len(checking._INFERRED[registry]) == 2


def _context_of(computation) -> CheckContext:
    context = CheckContext()
    for parameter in computation.parameters:
        context = context.extend(parameter)
    return context


def test_the_check_memo_is_keyed_by_the_context():
    module = _module()
    registry = _registry_of(module)
    computation = next(c for c in module.computations if c.name == "mass")
    _forget()
    checked = infer_computation(computation.body, registry, _context_of(computation))
    assert checking._INFERRED.get(registry)
    # the remembered check of the body in its own context must not answer
    # for the same body in a context missing its parameters
    with pytest.raises(KernelError):
        infer_computation(computation.body, registry, CheckContext())
    assert (
        infer_computation(computation.body, registry, _context_of(computation))
        == checked
    )


def test_a_memo_key_without_the_context_is_caught(monkeypatch):
    # fault injected: the memo forgets the context; the test above fails
    monkeypatch.setattr(checking, "_memo_key", lambda computation, context: computation)
    with pytest.raises(pytest.fail.Exception):
        test_the_check_memo_is_keyed_by_the_context()


def test_reached_handlers_are_remembered_per_module_and_root():
    from quivers.qiec.module import _execution_reachability

    module = _module()
    _REACHED_HANDLERS.clear()
    for computation in module.computations:
        found = reached_handlers(module, computation.id)
        assert found == frozenset(_execution_reachability(module, computation.id)[1])
        assert reached_handlers(module, computation.id) is found
    assert set(_REACHED_HANDLERS[module]) == {c.id for c in module.computations}
    changed = _module("-0.7")
    assert changed not in _REACHED_HANDLERS
    reached_handlers(changed, changed.computations[-1].id)
    assert set(_REACHED_HANDLERS[changed]) == {changed.computations[-1].id}
