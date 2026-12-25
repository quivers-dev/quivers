"""Tables that select host entries by indices varying with their axes.

A tensor of values with no tensor form (strings, records holding them,
families of several constructors) is a tuple of host values, and the
tensor machine evaluates a comprehension that selects from one at an
index varying with the table's axes an index at a time. The index varies
when it reads the comprehension's index, the index of a comprehension
nested in its body (which the table fuses into its own axes), a ``let``
bound to a value that varies, or a fold's accumulator that starts from or
steps by one. Each program here computes the same value on the tensor
machine, the exact machine and the compiled runtime.
"""

from __future__ import annotations

import math

import pytest
import torch

from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads
from quivers.qiec.entries import HostValue
from quivers.qiec.numbers import NumberDomain

FAMILY = """\
family Shape : Type
    constructor Dot : Shape
    constructor Box : Int -> Shape
    constructor Bar : Int -> Shape

"""

KINDS: dict[str, tuple[str, HostValue, str, str]] = {
    "string": (
        "String[Fin 2]",
        ("a", "b"),
        'select(xs[{i}] == "b", 1, 0)',
        'select(r == "b", 1, 0)',
    ),
    "record": (
        "({n : String, w : Int})[Fin 2]",
        ({"n": "a", "w": 1}, {"n": "b", "w": 2}),
        'select(xs[{i}].n == "b", xs[{i}].w, 0)',
        'select(r.n == "b", r.w, 0)',
    ),
    "family": (
        "Shape[Fin 2]",
        ({"Dot": ()}, {"Box": (2,)}),
        "select(xs[{i}] == Dot, 0, 1)",
        "select(r == Dot, 0, 1)",
    ),
}
"""Each kind: the tensor's type, its host value, a selection of entry ``i``
counted once per match, and the same count of an entry ``r``."""

ROUTES: dict[str, tuple[str, int]] = {
    "reduction": ("for k : Fin 3. sum over j : Fin 2. {by_j}", 3),
    "two-level": ("for k : Fin 3. sum over m : Fin 2. sum over j : Fin 2. {by_j}", 6),
    "nested-table": ("for k : Fin 3. sum(for j : Fin 2. {by_j})", 3),
    "map": ("for k : Fin 3. sum(map(xs, r -> {by_r}))", 3),
    "map-over-indices": ("for k : Fin 3. sum(map(idx, i -> {by_i}))", 6),
    "by-index-tensor": ("for k : Fin 3. sum over j : Fin 2. {by_idx}", 6),
}
"""Each route: the table, and how many times it counts the matching entry
(``idx`` is ``[1, 1]``, so a route through it counts the match twice)."""


def _source(type_: str, table: str) -> str:
    return (
        FAMILY
        + f"define main(xs : {type_}, idx : (Fin 2)[Fin 2]) : Int !{{}} =\n"
        + f"    let e = {table}\n"
        + "    return sum(e)\n"
    )


def _value(source: str, *arguments: HostValue, exact: bool) -> int:
    value = (
        loads(source)
        .run("main", *arguments, numbers=NumberDomain.exact() if exact else None)
        .value
    )
    assert isinstance(value, torch.Tensor)
    return int(value)


@pytest.mark.parametrize("exact", [False, True], ids=["tensor", "exact"])
@pytest.mark.parametrize("route", list(ROUTES))
@pytest.mark.parametrize("kind", list(KINDS))
def test_a_nested_selection_of_a_host_entry_runs_on_both_machines(
    kind: str, route: str, exact: bool
) -> None:
    type_, entries, by_index, by_entry = KINDS[kind]
    table, count = ROUTES[route]
    source = _source(
        type_,
        table.format(
            by_j=by_index.format(i="j"),
            by_i=by_index.format(i="i"),
            by_idx=by_index.format(i="idx[j]"),
            by_r=by_entry,
        ),
    )
    weight = 2 if kind == "record" else 1
    assert _value(source, entries, (1, 1), exact=exact) == count * weight


STEP = 'acc -> i -> from_int[Fin 2](select(xs[{at}] == "b", int(i), 1 - int(acc)))'

ACCUMULATED = {
    "fold-from-the-index": (
        f"for k : Fin 2. int(fold(idx, k, {STEP.format(at='acc')}))",
        0,
    ),
    "fold-under-a-reduction": (
        "for m : Fin 3. sum over k : Fin 2. "
        f"int(fold(idx, k, {STEP.format(at='acc')}))",
        0,
    ),
    "scan-from-the-index": (
        f"for k : Fin 2. sum(map(scan(idx, k, {STEP.format(at='acc')}), a -> int(a)))",
        2,
    ),
    "fold-from-a-shared-start": (
        "for k : Fin 2. int(fold(idx, 1 - int(k), "
        f"{STEP.format(at='from_int[Fin 2](int(acc))')}))",
        0,
    ),
}
"""Folds whose accumulator varies with the table's index and selects an
entry of ``xs``. With ``xs = ["a", "b"]`` and ``idx = [1, 0]``: from 0 the
first step reads ``"a"`` and moves to 1, the second reads ``"b"`` and takes
``int(i) = 0``; from 1 both steps read ``"b"``, giving 1 and then 0. The
shared start is the integer ``1 - int(k)``, which the fold binds to a
``let`` before its first step."""


@pytest.mark.parametrize("exact", [False, True], ids=["tensor", "exact"])
@pytest.mark.parametrize("route", list(ACCUMULATED))
def test_a_fold_accumulator_selecting_a_host_entry_runs_on_both_machines(
    route: str, exact: bool
) -> None:
    table, expected = ACCUMULATED[route]
    source = _source("String[Fin 2]", table)
    assert _value(source, ("a", "b"), (1, 0), exact=exact) == expected


COMPILED = {
    "reduction": (
        'sum over k : Fin 3. sum over j : Fin 2. select(names[j] == "b", 1, 0)',
        3,
    ),
    "fold": (
        "sum(for k : Fin 2. int(fold(idx, k, "
        f"{STEP.format(at='acc').replace('xs[', 'names[')})))",
        0,
    ),
}


@pytest.mark.parametrize("route", list(COMPILED))
def test_a_compiled_program_selects_host_entries_by_varying_indices_as_a_run_does(
    route: str,
) -> None:
    body, count = COMPILED[route]
    source = (
        "object Row : Real 1\nobject Out : Real 1\n\n"
        "define count(names : String[Fin 2], idx : (Fin 2)[Fin 2]) : Int !{} =\n"
        f"    let e = {body}\n"
        "    return e\n\n"
        "program p(names : String[Fin 2], idx : (Fin 2)[Fin 2]) : Row -> Out\n"
        "    let c <- count(names, idx)\n"
        "    let y <- sample Normal(loc=real(c), scale=1.0)\n"
        "    return y\n"
        "export p\n"
    )
    program = loads(source)
    data: dict[str, HostValue] = {"names": ("a", "b"), "idx": (1, 0)}
    expected = -0.5 * math.log(2 * math.pi) - 0.5 * (0.5 - count) ** 2
    run = program.run(
        "p", data={**data, "row": torch.zeros(1)}, sites={"y": torch.tensor(0.5)}
    )
    compiled = program.morphism
    assert isinstance(compiled, MonadicProgram)
    joint = compiled.log_joint(torch.zeros(1, 1), {**data, "y": torch.tensor([0.5])})
    assert float(run.log_joint) == pytest.approx(expected)  # type: ignore[arg-type]
    assert float(joint) == pytest.approx(expected)
