"""Linear algebra over Complex: each kernel against NumPy, real results typed Real.

The linear-algebra catalogue is generic over the scalar fields; these tests
fix that Complex is one, that self-adjoint spectra, singular values and
log-determinants come back Real, and that ``matmul`` contracts Complex
operands, promoting a Real one.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from quivers.dsl import loads, parse
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.qiec_lowering import lower_qvr_to_qiec

_SOURCE = """
define spectrum(a : Complex[Fin 3, Fin 3]) : Real[Fin 3] !{} =
    return eigvalsh(a)

define solved(a : Complex[Fin 3, Fin 3], b : Complex[Fin 3]) : Complex[Fin 3] !{} =
    return solve(a, b)

define factor(a : Complex[Fin 3, Fin 3]) : Complex[Fin 3, Fin 3] !{} =
    return cholesky(a)

define inverted(a : Complex[Fin 3, Fin 3]) : Complex[Fin 3, Fin 3] !{} =
    return inverse(a)

define logdet(a : Complex[Fin 3, Fin 3]) : Real !{} =
    return logdet_pd(a)

define singular(a : Complex[Fin 3, Fin 3]) : Real[Fin 3] !{} =
    return svdvals(a)

define dagger(a : Complex[Fin 3, Fin 3]) : Complex[Fin 3, Fin 3] !{} =
    return adjoint(a)

define product(a : Complex[Fin 3, Fin 3], b : Complex[Fin 3, Fin 3]) : Complex[Fin 3, Fin 3] !{} =
    return matmul(a, b)

define mixed(a : Complex[Fin 3, Fin 3], v : Real[Fin 3]) : Complex[Fin 3] !{} =
    return matmul(a, v)

define determinant(a : Complex[Fin 3, Fin 3]) : Complex !{} =
    return det(a)
"""

_RNG = np.random.default_rng(1)
_G = _RNG.standard_normal((3, 3)) + 1j * _RNG.standard_normal((3, 3))
_H = _G @ _G.conj().T + 3 * np.eye(3)
_B = _RNG.standard_normal(3) + 1j * _RNG.standard_normal(3)
_V = _RNG.standard_normal(3)


def _rows(matrix: np.ndarray) -> tuple[tuple[complex, ...], ...]:
    return tuple(tuple(row) for row in matrix.tolist())


@pytest.fixture(scope="module")
def compiled():
    return loads(_SOURCE)


def _run(compiled, name: str, *arguments) -> torch.Tensor:
    value = compiled.run(name, *arguments).value
    assert isinstance(value, torch.Tensor)
    return value.resolve_conj()


@pytest.mark.parametrize(
    "name,arguments,expected,real",
    [
        ("spectrum", (_rows(_H),), np.linalg.eigvalsh(_H), True),
        ("solved", (_rows(_G), tuple(_B.tolist())), np.linalg.solve(_G, _B), False),
        ("factor", (_rows(_H),), np.linalg.cholesky(_H), False),
        ("inverted", (_rows(_G),), np.linalg.inv(_G), False),
        # Keep the test ID independent of the LAPACK build's final digit.
        pytest.param(
            "logdet", (_rows(_H),), np.linalg.slogdet(_H)[1], True, id="logdet"
        ),
        ("singular", (_rows(_G),), np.linalg.svd(_G, compute_uv=False), True),
        ("dagger", (_rows(_G),), _G.conj().T, False),
        ("product", (_rows(_G), _rows(_H)), _G @ _H, False),
        ("mixed", (_rows(_G), tuple(_V.tolist())), _G @ _V, False),
        # LAPACK builds can differ in the final digit of the reference.
        pytest.param(
            "determinant", (_rows(_G),), np.linalg.det(_G), False, id="determinant"
        ),
    ],
)
def test_complex_kernels_match_numpy(compiled, name, arguments, expected, real):
    value = _run(compiled, name, *arguments)
    assert value.is_complex() is not real
    np.testing.assert_allclose(value.numpy(), expected, rtol=0, atol=1e-13)


def test_a_complex_spectrum_cannot_be_typed_complex():
    body = (
        "define f(a : Complex[Fin 2, Fin 2]) : Complex[Fin 2] !{} =\n"
        "    return eigvalsh(a)\n"
    )
    with pytest.raises(QiecDiagnosticError):
        lower_qvr_to_qiec(parse(body))


def test_matmul_refuses_a_non_numeric_operand():
    body = (
        "define f(a : Bool[Fin 2, Fin 2], b : Complex[Fin 2]) : Complex[Fin 2] !{} =\n"
        "    return matmul(a, b)\n"
    )
    with pytest.raises(QiecDiagnosticError, match="matmul"):
        lower_qvr_to_qiec(parse(body))
