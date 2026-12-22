"""The fold over a deduction's weighted fact list, ``D.WeightedItems.fold``.

A deduction's fact list has the constructors ``weighted_nil`` and
``weighted_cons(Item, W, WeightedItems)``, and its fold is the catamorphism
``D.WeightedItems.fold[R](Unit -> R, D.Item * D.W * R -> R, xs) : R`` that a
declared family of that shape deriving ``Fold`` has. These tests check the
fold of a concrete deduction against hand recursion over the same list, run
one generic reader of closures through the bound ``Deduction extends S`` at
a Boolean and a counting deduction, and pin the located refusal of an
algebra of the wrong type, at a deduction and under the bound.
"""

from __future__ import annotations

import pytest

from quivers.dsl.loading import check_module_language
from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import MappingLoader, ModuleError, interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.testing.runner import check_module, run_test

#: One core and two deductions extending it in different semirings; the
#: counting one derives ``done(X)`` twice from ``need(X)``.
STEPS = """import std.semiring
import std.data as L

object Domain : FinSet 1

deduction signature Steps
    atoms need, done, a, b
    rule finish_a : need(a) |- done(a)
    rule finish_b : need(b) |- done(b)

deduction B[W = std.semiring.Boolean] : Domain -> Domain
    extends Steps

deduction C[W = std.semiring.Counting] : Domain -> Domain
    extends Steps
    rule twice : need(X) |- done(X)
"""

#: The fold at the counting deduction, and the same three readings of the
#: closure written by hand recursion over the list.
CONCRETE = """
define facts() : C.WeightedItems !{} =
    let seed = C.weighted_cons(C.need(C.a), 2, C.weighted_cons(C.need(C.b), 3, C.weighted_nil))
    C.closure(seed)

define count_by_fold() : Int !{} =
    let xs <- facts()
    C.WeightedItems.fold[Int](u -> 0, p -> p[2] + 1, xs)

define sum_by_fold() : Int !{} =
    let xs <- facts()
    C.WeightedItems.fold[Int](u -> 0, p -> p[1] + p[2], xs)

define items_by_fold() : L.List[C.Item] !{} =
    let xs <- facts()
    C.WeightedItems.fold[L.List[C.Item]](u -> L.Nil, p -> L.Cons(p[0], p[2]), xs)

define count_by_hand(xs : C.WeightedItems) : Int !{} =
    case xs
        C.weighted_cons(_, _, rest) =>
            let n <- count_by_hand(rest)
            return n + 1
        _ =>
            return 0

define sum_by_hand(xs : C.WeightedItems) : Int !{} =
    case xs
        C.weighted_cons(_, w, rest) =>
            let s <- sum_by_hand(rest)
            return w + s
        _ =>
            return 0

define items_by_hand(xs : C.WeightedItems) : L.List[C.Item] !{} =
    case xs
        C.weighted_cons(i, _, rest) =>
            let tail <- items_by_hand(rest)
            return L.Cons(i, tail)
        _ =>
            return L.Nil

define hand_count() : Int !{} =
    let xs <- facts()
    count_by_hand(xs)

define hand_sum() : Int !{} =
    let xs <- facts()
    sum_by_hand(xs)

define hand_items() : L.List[C.Item] !{} =
    let xs <- facts()
    items_by_hand(xs)

define first_item() : C.Item !{} =
    let items <- items_by_fold()
    case items
        L.Cons(i, _) =>
            return i
        _ =>
            return C.a

test "count" =
    expect count_by_fold() == hand_count()
    expect count_by_fold() == 4

test "sum of weights" =
    expect sum_by_fold() == hand_sum()
    expect sum_by_fold() == 15

test "collected items" =
    expect items_by_fold() == hand_items()
    expect not (first_item() == C.a)
"""

#: One reader of closures over the bound, at a Boolean and a counting
#: deduction: the number of facts and their sum in the deduction's own
#: semiring, by the bound's operations.
GENERIC = """
define closed(module K : Deduction extends Steps) : K.WeightedItems !{} =
    let o <- K.W.one()
    K.closure(K.weighted_cons(K.need(K.a), o, K.weighted_cons(K.need(K.b), o, K.weighted_nil)))

define fact_count(module K : Deduction extends Steps) : Int !{} =
    let xs <- closed(K)
    K.WeightedItems.fold[Int](u -> 0, p -> p[2] + 1, xs)

define total(module K : Deduction extends Steps) : K.W !{} =
    let xs <- closed(K)
    K.WeightedItems.fold[K.W](u -> K.W.zero(), p -> K.W.plus(p[1], p[2]), xs)

test "a Boolean deduction" =
    expect fact_count(B) == 4
    expect total(B)

test "a counting deduction" =
    expect fact_count(C) == 4
    expect total(C) == 6
"""


def _outcomes(source: str) -> dict[str, str]:
    """Each test's outcome in a program, by title.

    Generic code is checked against its bounds first, as ``qvr check``
    checks it, then each instance runs.

    Parameters
    ----------
    source : str
        The program.

    Returns
    -------
    dict[str, str]
        Each test's status.
    """
    flat = interpret_source(source, loader=MappingLoader({}))
    check_module_language(flat, module_name="main", file_path="main.qvr")
    expansion = expand_meta(flat.module, module_name="main", file_path="main.qvr")
    checked = check_module(expansion.module, "main.qvr")
    return {
        test.name: run_test(checked, test).status for test in expansion.module.tests
    }


def test_the_fold_agrees_with_hand_recursion():
    """Mutation caught: the algebras applied in swapped roles, the weight
    and the tail's fold confused (a sum of 4 rather than 15), or the items
    collected from the wrong end."""
    assert _outcomes(STEPS + CONCRETE) == {
        "count": "passed",
        "sum of weights": "passed",
        "collected items": "passed",
    }


def test_one_reader_through_the_bound_at_two_semirings():
    """The fold of the bound realizes to each deduction's fold: two facts
    seeded at weight one close to four, and their sum is the semiring's,
    ``true`` in the Boolean one and 6 (1 + 1 + 1 + 3) in the counting one."""
    assert _outcomes(STEPS + GENERIC) == {
        "a Boolean deduction": "passed",
        "a counting deduction": "passed",
    }


@pytest.mark.parametrize(
    ("body", "error", "located", "reason"),
    [
        pytest.param(
            "define bad() : Int !{} =\n"
            "    let xs = C.weighted_cons(C.need(C.a), 1, C.weighted_nil)\n"
            '    C.WeightedItems.fold[Int](u -> 0, p -> "one", xs)\n',
            QiecDiagnosticError,
            ("main.qvr", 'p -> "one"'),
            "returns String, not Int",
            id="algebra result at a deduction",
        ),
        pytest.param(
            "define bad(module K : Deduction extends Steps, xs : K.WeightedItems) : Int !{} =\n"
            "    K.WeightedItems.fold[Int](u -> 0, p -> p[1] + p[2], xs)\n",
            ModuleError,
            ("<source>", "p[1] + p[2]"),
            "operands of `+` have types main.bad#K:W and Int",
            id="abstract weight under the bound",
        ),
    ],
)
def test_an_algebra_of_the_wrong_type_is_refused_where_it_is_written(
    body: str, error: type[Exception], located: tuple[str, str], reason: str
):
    """The algebras are typed by the fold's statement: the cell algebra
    returns the carrier, and under the bound the weight is abstract, so
    generic code cannot add it to an ``Int`` even though the counting
    deduction's weights are integers. Each refusal is located at the
    offending algebra (``located`` is the file label and the text the
    diagnostic points at)."""
    source = STEPS + "\n" + body
    file, written = located
    line, text = next(
        (number, text)
        for number, text in enumerate(source.splitlines(), start=1)
        if written in text
    )
    with pytest.raises(error) as raised:
        _outcomes(source)
    message = str(raised.value)
    assert message.startswith(f"{file}:{line}:{text.index(written)}:")
    assert reason in message
