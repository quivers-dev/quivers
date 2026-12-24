"""Reads of axes over products and sums of finite types, and their refusals.

An index that is not an ``Int`` selects the first free axis of its type,
whether it is closed or built around binders, so the two axes of a
Kronecker product over one type are read in order. An index that is an
element of axes of distinct types is refused, and an ``Int`` written where
only named axes are left is refused with the two ways such an axis is read.
"""

from __future__ import annotations

import re

import pytest
import torch

from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError

SQUARE = torch.arange(1.0, 10.0, dtype=torch.float64).reshape(3, 3)
"""A matrix whose Kronecker square has distinct entries off its diagonal."""

WIDE = torch.arange(1.0, 7.0, dtype=torch.float64).reshape(3, 2)
"""A matrix over ``Fin 3, Fin 2``."""

KRON = torch.kron(SQUARE, SQUARE)
"""The Kronecker square, over ``Fin 3 * Fin 3`` twice."""


def _value(source: str, *arguments: torch.Tensor) -> torch.Tensor:
    """The value of the computation ``f`` of a module.

    Parameters
    ----------
    source : str
        The module.
    *arguments : torch.Tensor
        The computation's arguments.

    Returns
    -------
    torch.Tensor
        Its value.
    """
    return torch.as_tensor(loads(source).run("f", *arguments).value)


def test_the_two_axes_of_a_kronecker_square_are_read_in_order_at_binder_pairs() -> None:
    value = _value(
        "define f(x : Real[Fin 3, Fin 3]) : Real[Fin 3, Fin 3] !{} =\n"
        "    let r = kron(x, x)\n"
        "    return for i : Fin 3, j : Fin 3. r[(i, j), (j, i)]\n",
        SQUARE,
    )
    expected = torch.tensor(
        [[float(KRON[3 * i + j, 3 * j + i]) for j in range(3)] for i in range(3)],
        dtype=torch.float64,
    )
    assert torch.equal(value, expected)


def test_closed_elements_of_one_type_read_its_axes_in_order() -> None:
    value = _value(
        "define f(x : Real[Fin 3, Fin 3]) : Real !{} =\n"
        "    let r = kron(x, x)\n"
        "    return r[from_int[Fin 3 * Fin 3](1), from_int[Fin 3 * Fin 3](5)]\n",
        SQUARE,
    )
    assert float(value) == float(KRON[1, 5])


@pytest.mark.parametrize(
    ("body", "result", "expected"),
    [
        (
            "for i : Fin 3, j : Fin 2. x[(i, j)]",
            "Real[Fin 3, Fin 2]",
            WIDE,
        ),
        (
            "for j : Fin 2, i : Fin 3. x[(i, j)]",
            "Real[Fin 2, Fin 3]",
            WIDE.T,
        ),
        (
            "for j : Fin 2. x[(from_int[Fin 3](1), j)]",
            "Real[Fin 2]",
            WIDE[1],
        ),
    ],
    ids=["binder-pair", "binder-pair-transposed", "closed-part"],
)
def test_a_product_of_positional_types_is_read_at_pairs_of_positions(
    body: str, result: str, expected: torch.Tensor
) -> None:
    value = _value(
        f"define f(w : Real[Fin 3, Fin 2]) : {result} !{{}} =\n"
        "    let x = flatten(w)\n"
        f"    return {body}\n",
        WIDE,
    )
    assert torch.equal(value, expected)


def test_a_case_over_positional_payloads_binds_each_position() -> None:
    value = _value(
        "family V : Type = <a : Fin 2, b : Fin 3>\n"
        "define f(x : Real[Fin 2], y : Real[Fin 3]) : Real[Fin 5] !{} =\n"
        "    let pick = case { a(p) => x[p], b(q) => y[q] }\n"
        "    return reindex_axis[Fin 5](for v : V. pick(v))\n",
        torch.tensor([1.0, 2.0], dtype=torch.float64),
        torch.tensor([3.0, 4.0, 5.0], dtype=torch.float64),
    )
    assert torch.equal(
        value, torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0], dtype=torch.float64)
    )


def test_an_index_of_axes_of_distinct_types_is_refused_and_annotated_reads_one() -> (
    None
):
    head = (
        "family V : Type = <a : Fin 2, b : Bool>\n"
        "family W : Type = <a : Fin 2, c : Unit>\n"
    )
    with pytest.raises(QiecDiagnosticError) as caught:
        loads(
            head + "define f() : Real[Fin 2] !{} =\n"
            "    let t = for v : V, w : W. 1.0\n"
            "    return for c : Fin 2. t[<a = c>]\n"
        )
    assert str(caught.value) == (
        "<source>:5:28: [qiec-axis] the index is an element of more than one of "
        "this tensor's axes [<a : Fin 2, b : Bool>, <a : Fin 2, c>], of distinct "
        "types; annotate it with the type of the axis it selects, as `(i : T)`"
    )
    loads(
        head + "define f() : Real[Fin 2, W] !{} =\n"
        "    let t = for v : V, w : W. 1.0\n"
        "    return for c : Fin 2. t[(<a = c> : V)]\n"
    )


def test_a_symbol_of_two_axes_is_refused_naming_the_axes() -> None:
    with pytest.raises(QiecDiagnosticError) as caught:
        loads(
            "object A : {late, early}\n"
            "object B : {late, soon}\n"
            "define f() : Real !{} =\n"
            "    let t = for a : A, b : B. 1.0\n"
            "    return sum(t[late])\n"
        )
    assert str(caught.value) == (
        "<source>:5:17: [qiec-axis] 'late' is a symbol of more than one of this "
        "tensor's axes [A, B]; qualify it with its object"
    )


@pytest.mark.parametrize(
    ("head", "read", "remedy"),
    [
        (
            "define f(x : Real[Fin 3, Fin 3]) : Real !{} =\n    let r = kron(x, x)\n",
            "r[0, 3]",
            "the next, (Fin 3 * Fin 3), is read at an element of its type, such as "
            "`from_int[(Fin 3 * Fin 3)](k)` at the position k or a tuple of elements "
            "of its factors, or at the Int position k once it is made positional "
            "by `reindex_axis[Fin 9](..., axis=0)`",
        ),
        (
            "define f(x : Real[Fin 3, Fin 2]) : Real !{} =\n    let r = flatten(x)\n",
            "r[4]",
            "the next, (Fin 3 * Fin 2), is read at an element of its type, such as "
            "`from_int[(Fin 3 * Fin 2)](k)` at the position k or a tuple of elements "
            "of its factors, or at the Int position k once it is made positional "
            "by `reindex_axis[Fin 6](..., axis=0)`",
        ),
        (
            "object A : {a1, a2}\n"
            "define f(x : Real[Fin 2]) : Real !{} =\n"
            "    let r = for a : A. 1.0\n",
            "r[1]",
            "the next, A, is read at an element of its type, such as "
            "`from_int[A](k)` at the position k, or at the Int position k once it "
            "is made positional by `reindex_axis[Fin 2](..., axis=0)`",
        ),
        (
            "object A : {a1, a2, a3}\n"
            "define f(x : Real[Fin 2]) : Real !{} =\n"
            "    let r = for i : Fin 2, a : A. 1.0\n",
            "r[0, 1]",
            "the next, A, is read at an element of its type, such as "
            "`from_int[A](k)` at the position k, or at the Int position k once it "
            "is made positional by `reindex_axis[Fin 3](..., axis=1)`",
        ),
    ],
    ids=["kron", "flatten", "enumerated", "after-a-positional-axis"],
)
def test_an_int_read_of_a_named_axis_names_both_remedies(
    head: str, read: str, remedy: str
) -> None:
    with pytest.raises(QiecDiagnosticError) as caught:
        loads(f"{head}    return {read}\n")
    message = str(caught.value)
    assert re.search(
        r"\[qiec-axis\] an Int selects a positional axis, and this tensor's axes "
        r"\[.*\] have none left; a named axis is selected by a value of its type: ",
        message,
    ), message
    assert message.endswith(remedy), message


def test_both_remedies_read_the_entry_the_int_positions_name() -> None:
    reindexed = _value(
        "define f(x : Real[Fin 3, Fin 3]) : Real !{} =\n"
        "    let r = reindex_axis[Fin 9](reindex_axis[Fin 9](kron(x, x)), axis=0)\n"
        "    return r[0, 3]\n",
        SQUARE,
    )
    converted = _value(
        "define f(x : Real[Fin 3, Fin 3]) : Real !{} =\n"
        "    let r = kron(x, x)\n"
        "    return r[from_int[(Fin 3 * Fin 3)](0), from_int[(Fin 3 * Fin 3)](3)]\n",
        SQUARE,
    )
    assert float(reindexed) == float(converted) == float(KRON[0, 3])
