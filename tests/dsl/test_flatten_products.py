"""``flatten`` merges two adjacent axes into the axis over their product type.

A positional extent ``e`` ranges over ``Fin e``, so every pair of axes has
a product: ``Real[Fin 3, Fin 2]`` flattens to ``Real[Fin 3 * Fin 2]`` and
``Real[A, Fin 2]`` to ``Real[A * Fin 2]``. The product's order varies its
first factor slowest, which is the layout of the two axes, so no entry
moves. ``unflatten`` splits an axis over a product type into the axes over
its factors, a ``Fin`` factor into its positional extent, and a product of
three or more factors into its first factor and the product of the rest.
"""

from __future__ import annotations

import pytest
import torch

from quivers._values import HeldValue
from quivers.dsl import Compiler, loads, parse
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec.entries import HostValue

GRID = torch.arange(6.0, dtype=torch.float64).reshape(3, 2)


def _run(source: str, entry: str, *arguments: HostValue) -> HeldValue:
    return loads(source).run(entry, *arguments).value


def _tensor(value: HeldValue) -> torch.Tensor:
    assert isinstance(value, torch.Tensor)
    return value


def test_two_positional_axes_flatten_to_the_product_of_their_fin_types() -> None:
    source = (
        "define f(x : Real[Fin 3, Fin 2]) : Real[Fin 3 * Fin 2] !{} =\n"
        "    return flatten(x)\n"
    )
    assert _tensor(_run(source, "f", GRID)).tolist() == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]


def test_the_product_is_not_the_positional_axis_of_its_size() -> None:
    source = (
        "define f(x : Real[Fin 3, Fin 2]) : Real[Fin 6] !{} =\n    return flatten(x)\n"
    )
    with pytest.raises(
        QiecDiagnosticError,
        match=r"returns Real\[\(Fin 3 \* Fin 2\)\], expected Real\[Fin 6\]",
    ):
        Compiler(parse(source)).qiec_module


def test_a_named_and_a_positional_axis_flatten_to_their_product() -> None:
    source = (
        "object A : {a1, a2, a3}\n\n"
        "define f() : Real[A * Fin 2] !{} =\n"
        "    let x = for a : A, j : Fin 2. real(2 * int(a) + int(j))\n"
        "    return flatten(x)\n"
    )
    assert _tensor(_run(source, "f")).tolist() == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]


def test_symbolic_extents_flatten_to_the_product_at_every_instance() -> None:
    source = (
        "define f[n : Nat, m : Nat](x : Real[Fin n, Fin m]) : Real[Fin n * Fin m] !{} =\n"
        "    return flatten(x)\n\n"
        "define g(x : Real[Fin 3, Fin 2]) : Real[Fin 3 * Fin 2] !{} =\n"
        "    f[3, 2](x)\n"
    )
    assert _tensor(_run(source, "g", GRID)).tolist() == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]


def test_unflatten_splits_the_product_of_fin_types_into_positional_axes() -> None:
    source = (
        "define f(x : Real[Fin 3, Fin 2]) : Real[Fin 3, Fin 2] !{} =\n"
        "    let y = flatten(x)\n"
        "    return unflatten(y)\n"
    )
    assert torch.equal(_tensor(_run(source, "f", GRID)), GRID)


def test_a_product_of_three_factors_splits_into_its_first_and_the_rest() -> None:
    source = (
        "object A : {a1, a2}\nobject B : {b1, b2}\nobject C : {c1, c2, c3}\n\n"
        "define f() : Real[A, B * C] !{} =\n"
        "    let y = for p : A * B * C. real(int(p))\n"
        "    return unflatten(y)\n"
    )
    expected = torch.arange(12.0, dtype=torch.float64).reshape(2, 6)
    assert _tensor(_run(source, "f")).tolist() == expected.tolist()


def test_an_axis_over_an_index_sort_flattens_to_the_product_of_its_type() -> None:
    source = (
        "index Side = Left | Right\n\n"
        "define f(x : Real[Side, Fin 2]) : Real[Side * Fin 2] !{} =\n"
        "    return flatten(x)\n\n"
        "define g() : Real[Side * Fin 2] !{} =\n"
        "    let x = for s : Side, j : Fin 2. real(2 * int(s) + int(j))\n"
        "    let y <- f(x)\n"
        "    return y\n"
    )
    assert _tensor(_run(source, "g")).tolist() == [0.0, 1.0, 2.0, 3.0]


KRON = """\
object A : {a1, a2}

define k(x : Real[Fin 2, Fin 3], y : Real[A, Fin 2]) : Real[Fin 2 * A, Fin 3 * Fin 2] !{} =
    return kron(x, y)

define main() : Real[Fin 2 * A, Fin 3 * Fin 2] !{} =
    let x = for i : Fin 2, j : Fin 3. real(3 * int(i) + int(j))
    let y = for a : A, b : Fin 2. real(10 * (2 * int(a) + int(b)))
    k(x, y)
"""


def test_kron_forms_the_products_of_its_operands_axis_types() -> None:
    value = loads(KRON).run("main").value
    assert isinstance(value, torch.Tensor)
    x = torch.arange(6.0, dtype=value.dtype).reshape(2, 3)
    y = 10.0 * torch.arange(4.0, dtype=value.dtype).reshape(2, 2)
    assert torch.equal(value, torch.kron(x, y))


def test_kron_of_positional_axes_is_not_positional() -> None:
    source = KRON.replace(
        "Real[Fin 2 * A, Fin 3 * Fin 2] !{} =\n    return kron",
        "Real[Fin 4, Fin 6] !{} =\n    return kron",
    ).replace("y : Real[A, Fin 2]", "y : Real[Fin 2, Fin 2]")
    with pytest.raises(
        QiecDiagnosticError,
        match=r"returns Real\[\(Fin 2 \* Fin 2\), \(Fin 3 \* Fin 2\)\], expected Real\[Fin 4, Fin 6\]",
    ):
        Compiler(parse(source)).qiec_module
