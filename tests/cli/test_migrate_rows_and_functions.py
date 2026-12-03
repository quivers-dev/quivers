"""The release hop's rows-and-functions feature: identity, and one cut.

A binder over an index sort named ``Row`` changes meaning at HEAD, where
``Row`` is the kind of row binders, so the hop refuses it at the sort's
name; every other released form passes through byte for byte.
"""

from __future__ import annotations

from tests.cli._migration_support import assert_identity, assert_refused

_FEATURE = "rows_and_functions"


def test_a_binder_over_a_sort_named_row_is_refused_at_the_sort() -> None:
    assert_refused(
        b"define pick[i : Row](x : Real) : Real !{} =\n    return x\n",
        line=1,
        column=17,
        contains="rename the index sort",
        feature=_FEATURE,
    )


def test_a_binder_over_another_sort_passes_through() -> None:
    assert_identity(
        b"index Side = Top | Bottom\n\n"
        b"define pick[i : Side](x : Real) : Real !{} =\n    return x\n"
    )


def test_a_function_result_keeps_its_row_as_the_computations() -> None:
    assert_identity(b"define make() : Real -> Real !{} =\n    return x -> x * 2.0\n")
