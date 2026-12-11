"""A module that matches a signature with laws is checked as a model of them.

A signature's ``equations`` are a theory over its abstract families and
the computations between them. A matching module whose families are
finite is checked at every assignment, and a failing law is refused with
the law, the assignment, and both sides' values; a module whose families
are not finite owes the laws as assumed.
"""

from __future__ import annotations

import pytest

from quivers.dsl import check_signature_laws, loads
from quivers.dsl.modules import interpret_source
from quivers.dsl.modules import ModuleError

MONOID = """\
signature Monoid
    family T : Type
    define unit() : T !{}
    define plus(x : T, y : T) : T !{}
    equations
        left_unit : plus(unit, x) = x
        right_unit : plus(x, unit) = x

family Two : Type
    constructor Zero : Two
    constructor One : Two
"""

XOR = """
module Xor : Monoid
    export family T : Type = Two
    export define unit() : Two !{} =
        return Zero
    export define plus(x : Two, y : Two) : Two !{} =
        case x motive => Two
            Zero =>
                return y
            One =>
                case y motive => Two
                    Zero =>
                        return One
                    One =>
                        return Zero
"""


def test_a_lawful_finite_module_is_checked() -> None:
    source = MONOID + XOR
    program = loads(source)
    assert program.qiec is not None
    (report,) = check_signature_laws(interpret_source(source), program.qiec)
    assert (report.instance, report.status) == ("main.Xor", "checked")


def test_a_failing_law_is_refused_with_its_assignment() -> None:
    broken = XOR.replace(
        "export define unit() : Two !{} =\n        return Zero",
        "export define unit() : Two !{} =\n        return One",
    )
    with pytest.raises(ModuleError) as caught:
        loads(MONOID + broken)
    assert caught.value.code == "signature-mismatch"
    message = str(caught.value)
    assert "does not satisfy the laws of signature main.Monoid" in message
    assert "violates the law 'left_unit' at x = Zero" in message
    assert "the left side is One and the right side is Zero" in message


def test_an_infinite_carrier_owes_its_laws_as_assumed() -> None:
    source = (
        MONOID
        + """
module Sum : Monoid
    export family T : Type = Int
    export define unit() : Int !{} =
        return 0
    export define plus(x : Int, y : Int) : Int !{} =
        return x + y
"""
    )
    program = loads(source)
    assert program.qiec is not None
    (report,) = check_signature_laws(interpret_source(source), program.qiec)
    assert (report.instance, report.status) == ("main.Sum", "assumed")
    assert "'Int'" in report.reason
