"""Check a compiled residual block against eager Torch, including all gradients."""

from operator import itemgetter

import pytest

from quivers.dsl import loads
from tests.benchmarks.parity.harness import ParityRecorder, Tolerance
from tests.qiec.tensor_example import SOURCE, case, reference

pytestmark = pytest.mark.perf


def test_compiled_grouped_decoder(parity: ParityRecorder) -> None:
    assignments, data = case(16, 64, 4, 2, 16, 128)
    compiled = loads(SOURCE).compile_tensor("transform", static_arguments=assignments)
    ordered = itemgetter(*data)
    reals = tuple(k for k, v in data.items() if v.is_floating_point())
    tol = Tolerance(rtol=1e-8, atol=1e-9)
    parity.check(
        "compiled_grouped_decoder",
        qvr=lambda inputs: compiled(*ordered(inputs)),
        reference=reference,
        inputs=data,
        sizes="16 positions, 64 features, 4 heads, 2 banks, float64",
        tolerance=tol,
        gradient_tolerance=tol,
        varying=reals,
        differentiate=reals,
    )
