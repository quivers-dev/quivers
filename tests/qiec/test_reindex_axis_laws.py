"""``reindex_axis`` moves no entry, so it computes in every number domain.

The order isomorphism between two finite types of one size sends the entry
at position ``k`` to position ``k``; its implementation is the identity, so
an exact rational run reads the operand's rationals back unchanged rather
than refusing the kernel as a floating-point one.

``reindex_axis`` has no surface spelling yet; this test applies the kernel
term and should gain a QVR twin once ``reindex_axis[U](x)`` can be written.
"""

from __future__ import annotations

from fractions import Fraction

from quivers.core.exact import RationalTensor, exact_value
from quivers.qiec import Evaluator, IndexLiteral, LiteralValue, Return
from quivers.qiec.canonical import tensor_type
from quivers.qiec.evaluator import RuntimeAttachments
from quivers.qiec.kernel_application import checked_options, kernel_result_type
from quivers.qiec.kinds import NAT
from quivers.qiec.numbers import NumberDomain
from quivers.qiec.terms import TensorKernel, TensorValue
from quivers.qiec.types import REAL, AxisExtent, fin_type, product_type

PAIRS = AxisExtent(
    value=6,
    sort=NAT,
    axis=product_type(
        fin_type(IndexLiteral(value=3, sort=NAT)),
        fin_type(IndexLiteral(value=2, sort=NAT)),
    ),
)
ENTRIES = (0.5, 0.25, 0.125, 2.0, -1.5, 3.0)


def test_an_exact_run_reads_the_reindexed_rationals_unchanged() -> None:
    operand_type = tensor_type(REAL, (PAIRS,))
    operand = TensorValue(
        items=tuple(LiteralValue(value=entry, type=REAL) for entry in ENTRIES),
        result_type=operand_type,
    )
    options = checked_options("reindex_axis", (operand_type,), {"to": 6})
    moved = TensorKernel(
        kernel="reindex_axis",
        arguments=(operand,),
        options=options,
        result_type=kernel_result_type("reindex_axis", (operand_type,), options),
    )
    assert moved.result_type == tensor_type(REAL, (IndexLiteral(value=6, sort=NAT),))
    evaluator = Evaluator(attachments=RuntimeAttachments(numbers=NumberDomain.exact()))
    value = evaluator.evaluate(Return(value=moved))
    assert isinstance(value, RationalTensor)
    assert exact_value(value) == tuple(Fraction(entry) for entry in ENTRIES)
