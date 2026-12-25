"""A parenthesized product is a product with a product component.

``A * B * C`` is one ternary product and ``(A * B) * C`` a binary product
whose first component is ``A * B``; the two are isomorphic and different
types. This holds for values, patterns, projections, static arguments and
tensor axes alike, so an index into a product means the same thing before
and after a substitution.
"""

from __future__ import annotations

import pytest
import torch

from quivers._values import HeldValue
from quivers.dsl import Compiler, loads, parse
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec.entries import HostValue


def _run(source: str, entry: str, *arguments: HostValue) -> HeldValue:
    return loads(source).run(entry, *arguments).value


def _item(value: HeldValue) -> float:
    assert isinstance(value, torch.Tensor)
    return value.item()


def _refused(source: str, match: str) -> None:
    with pytest.raises(QiecDiagnosticError, match=match):
        Compiler(parse(source)).qiec_module


NESTED = "define third(p : (Int * Int) * Int) : Int !{} =\n    return p[1]\n"


def test_a_nested_product_value_projects_its_outer_components() -> None:
    source = NESTED + "\ndefine main() : Int !{} =\n    third(((1, 2), 3))\n"
    assert _item(_run(source, "main")) == 3


def test_a_flat_tuple_is_not_a_value_of_a_nested_product() -> None:
    _refused(
        NESTED + "\ndefine main() : Int !{} =\n    third((1, 2, 3))\n",
        r"expected Product2\[Product2\[Int, Int\], Int\], got Product3\[Int, Int, Int\]",
    )


def test_a_nested_tuple_is_not_a_value_of_a_flat_product() -> None:
    source = (
        "define third(p : Int * Int * Int) : Int !{} =\n    return p[2]\n\n"
        "define main() : Int !{} =\n    third(((1, 2), 3))\n"
    )
    _refused(
        source,
        r"expected Product3\[Int, Int, Int\], got Product2\[Product2\[Int, Int\], Int\]",
    )


def test_a_pattern_follows_the_nesting_of_its_product() -> None:
    nested = (
        "define total(p : (Int * Int) * Int) : Int !{} =\n"
        "    let ((a, b), c) = p\n    return a + b + 10 * c\n\n"
        "define main() : Int !{} =\n    total(((1, 2), 3))\n"
    )
    assert _item(_run(nested, "main")) == 33
    flat = nested.replace("let ((a, b), c) = p", "let (a, b, c) = p")
    _refused(flat, "tuple pattern of 3 components")


def test_a_type_argument_that_is_a_product_stays_one_component() -> None:
    source = (
        "define second[T : Type](p : T * Int) : Int !{} =\n    return p[1]\n\n"
        "define first[T : Type](p : T * Int) : T !{} =\n    return p[0]\n\n"
        "define main() : Int !{} =\n"
        "    let q <- first[Int * Int](((1, 2), 3))\n"
        "    let r <- second[Int * Int](((1, 2), 3))\n"
        "    return 10 * q[1] + r\n"
    )
    assert _item(_run(source, "main")) == 23
    flat = source.replace(
        "second[Int * Int](((1, 2), 3))", "second[Int * Int]((1, 2, 3))"
    )
    _refused(
        flat,
        r"expected Product2\[Product2\[Int, Int\], Int\], got Product3\[Int, Int, Int\]",
    )


AXES = """\
object A : {a0, a1}
object B : {b0, b1, b2}
object C : {c0, c1}
"""


def test_an_axis_over_a_nested_product_is_selected_by_a_nested_tuple() -> None:
    source = (
        AXES + "\ndefine nested(t : Real[(A * B) * C]) : Real !{} =\n"
        "    return t[((A.a1, B.b2), C.c1)]\n\n"
        "define main() : Real !{} =\n"
        "    let t = for p : (A * B) * C. 1.0\n"
        "    nested(t)\n"
    )
    assert _item(_run(source, "main")) == 1.0
    flat = source.replace("t[((A.a1, B.b2), C.c1)]", "t[(A.a1, B.b2, C.c1)]")
    _refused(flat, r"selects none of this tensor's axes \[\(\(A \* B\) \* C\)\]")


@pytest.mark.parametrize(
    "written",
    ["Real[(A * B) * C]", "Real[A * (B * C)]"],
    ids=["left", "right"],
)
def test_a_nested_product_axis_is_not_the_flat_one(written: str) -> None:
    source = (
        AXES
        + f"\ndefine cross(t : {written}) : Real[A * B * C] !{{}} =\n    return t\n"
    )
    _refused(source, r"expected Real\[\(A \* B \* C\)\]")
