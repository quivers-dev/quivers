"""The dense linear-algebra kernels: values, derivatives, batching, refusals.

Values are compared in float64 against NumPy and SciPy. The test matrices
have condition numbers below 1e3, so a backward-stable routine agrees with
another to about 1e3 times the unit roundoff; the tolerance ``_ATOL = 1e-10``
is fixed from that bound before comparison. ``expm`` is compared to SciPy at
``1e-12`` relative error on Hilbert-like inputs, whose exponentials are well
conditioned. Derivatives are checked by ``torch.autograd.gradcheck`` at its
default tolerances, in float64.
"""

from collections.abc import Callable

import numpy as np
import pytest
import scipy.linalg
import torch

from quivers._positions import map_positions
from quivers._traced import GraphCache
from quivers.qiec.canonical import tensor_type
from quivers.qiec.kernel_application import (
    eager_kernel,
    kernel_result_type,
    normalize_options,
    run_kernel,
)
from quivers.qiec.kernels import TENSOR_KERNELS
from quivers.qiec.kinds import NAT
from quivers.qiec.tensor_kernels import KernelTypeError, SingularSystem
from quivers.qiec.axes import named_extent
from quivers.qiec.types import (
    INT,
    REAL,
    IndexLiteral,
    RecordType,
    TypeExpr,
    fin_type,
    product_type,
)

_ATOL = 1e-10
_LINALG = sorted(
    name for name, spec in TENSOR_KERNELS.items() if spec.family == "linalg"
)


def _kernel(name: str) -> Callable[..., torch.Tensor]:
    """The eager callable of a kernel with one tensor result."""
    call = eager_kernel(name)

    def single(
        *operands: torch.Tensor | float, **options: bool | int | float | str
    ) -> torch.Tensor:
        result = call(*operands, **options)
        assert isinstance(result, torch.Tensor)
        return result

    return single


def _record(name: str) -> Callable[..., tuple[torch.Tensor, ...]]:
    """The eager callable of a kernel with a record result, fields in label order."""
    call = eager_kernel(name)

    def fields(
        *operands: torch.Tensor | float, **options: bool | int | float | str
    ) -> tuple[torch.Tensor, ...]:
        result = call(*operands, **options)
        assert isinstance(result, tuple)
        return result

    return fields


def _any(name: str) -> Callable[..., torch.Tensor | tuple[torch.Tensor, ...]]:
    """The eager callable of any kernel."""
    return eager_kernel(name)


def _generator(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _matrix(rows: int, columns: int, seed: int = 0) -> torch.Tensor:
    return torch.randn(rows, columns, generator=_generator(seed), dtype=torch.float64)


def _spd(size: int, seed: int = 0, batch: tuple[int, ...] = ()) -> torch.Tensor:
    base = torch.randn(
        *batch, size, size, generator=_generator(seed), dtype=torch.float64
    )
    return base @ base.mT / size + torch.eye(size, dtype=torch.float64)


def _general(size: int, seed: int = 0, batch: tuple[int, ...] = ()) -> torch.Tensor:
    base = torch.randn(
        *batch, size, size, generator=_generator(seed), dtype=torch.float64
    )
    return base + 3 * torch.eye(size, dtype=torch.float64)


def _np(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().numpy()


def _scipy_function(
    function: Callable[
        [np.ndarray], np.ndarray | tuple[np.ndarray, float | np.floating]
    ],
    matrix: torch.Tensor,
) -> np.ndarray:
    """The real part of a SciPy matrix function, which may return an error estimate too."""
    result = function(_np(matrix))
    assert isinstance(result, np.ndarray)
    return np.real(result)


def _close(
    actual: torch.Tensor | np.ndarray | float | np.floating,
    expected: torch.Tensor | np.ndarray | float | np.floating,
) -> None:
    torch.testing.assert_close(
        torch.as_tensor(actual, dtype=torch.float64),
        torch.as_tensor(expected, dtype=torch.float64),
        rtol=0,
        atol=_ATOL,
    )


# ---------------------------------------------------------------------------
# Values against NumPy and SciPy
# ---------------------------------------------------------------------------


def test_structural_kernels_agree_with_numpy():
    a = _matrix(3, 4)
    v = _matrix(1, 3)[0]
    u = _matrix(1, 2, seed=1)[0]
    b = _matrix(2, 2, seed=2)
    square = _general(4)
    _close(_kernel("transpose")(a), _np(a).T)
    _close(_kernel("adjoint")(a), _np(a).conj().T)
    _close(_kernel("diag")(v), np.diag(_np(v)))
    _close(_kernel("diagonal")(a), np.diagonal(_np(a)))
    _close(_kernel("trace")(square), np.trace(_np(square)))
    _close(_kernel("outer")(v, u), np.outer(_np(v), _np(u)))
    _close(_kernel("kron")(a, b), np.kron(_np(a), _np(b)))


def test_solves_agree_with_scipy():
    a = _general(4)
    spd = _spd(4)
    b = _matrix(4, 2, seed=3)
    vector = b[:, 0]
    lower = torch.tril(_general(4, seed=4))
    upper = lower.mT.contiguous()
    factor = torch.linalg.cholesky(spd)
    _close(_kernel("solve")(a, b), scipy.linalg.solve(_np(a), _np(b)))
    _close(_kernel("solve")(a, vector), scipy.linalg.solve(_np(a), _np(vector)))
    _close(
        _kernel("triangular_solve")(lower, b, lower=True),
        scipy.linalg.solve_triangular(_np(lower), _np(b), lower=True),
    )
    _close(
        _kernel("triangular_solve")(upper, vector, lower=False),
        scipy.linalg.solve_triangular(_np(upper), _np(vector), lower=False),
    )
    _close(
        _kernel("triangular_solve")(lower, b, lower=True, unit_diagonal=True),
        scipy.linalg.solve_triangular(
            _np(lower), _np(b), lower=True, unit_diagonal=True
        ),
    )
    _close(
        _kernel("cholesky_solve")(factor, b),
        scipy.linalg.cho_solve((_np(factor), True), _np(b)),
    )
    _close(
        _kernel("cholesky_solve")(factor.mT.contiguous(), vector, lower=False),
        scipy.linalg.cho_solve((_np(factor.mT), False), _np(vector)),
    )
    _close(_kernel("inverse")(a), scipy.linalg.inv(_np(a)))
    _close(_kernel("cholesky")(spd), scipy.linalg.cholesky(_np(spd), lower=True))


@pytest.mark.parametrize("upper", [False, True])
def test_large_cpu_cholesky_solve_borrows_the_factor_without_gradients(
    monkeypatch: pytest.MonkeyPatch, upper: bool
) -> None:
    factor = torch.linalg.cholesky(_spd(128))
    if upper:
        factor = factor.mT
    rhs = _matrix(128, 3, seed=3)
    expected = torch.cholesky_solve(rhs, factor, upper=upper)
    expected_vector = torch.cholesky_solve(rhs[:, :1], factor, upper=upper)[:, 0]
    calls = []
    triangular = torch.linalg.solve_triangular

    def record(a, b, **options):
        calls.append((a.untyped_storage().data_ptr(), options["upper"]))
        return triangular(a, b, **options)

    monkeypatch.setattr(torch.linalg, "solve_triangular", record)
    solve = _kernel("cholesky_solve")
    with torch.no_grad():
        torch.testing.assert_close(solve(factor, rhs, lower=not upper), expected)
        torch.testing.assert_close(
            solve(factor, rhs[:, 0], lower=not upper), expected_vector
        )
        pointer = factor.untyped_storage().data_ptr()
        assert calls == [(pointer, False), (pointer, True)] * 2
        failed = rhs.clone()
        failed[0, 0] = torch.inf
        with pytest.raises(SingularSystem, match="the factor is singular"):
            solve(factor, failed, lower=not upper)
    calls.clear()
    with torch.enable_grad():
        variable = rhs.clone().requires_grad_()
        actual = solve(factor, variable, lower=not upper)
        expected = torch.cholesky_solve(variable, factor, upper=upper)
        assert calls == []
        torch.testing.assert_close(
            torch.autograd.grad(actual.sum(), variable),
            torch.autograd.grad(expected.sum(), variable),
        )


def test_determinants_agree_with_numpy():
    a = _general(4)
    flipped = a.flip(0)
    spd = _spd(5)
    _close(_kernel("det")(a), np.linalg.det(_np(a)))
    sign, logabs = np.linalg.slogdet(_np(flipped))
    result = _record("slogdet")(flipped)
    assert isinstance(result, tuple)
    # The record's fields come in label order: logabs, sign.
    _close(result[0], logabs)
    _close(result[1], sign)
    _close(_kernel("logdet_pd")(spd), np.linalg.slogdet(_np(spd))[1])


def test_spectral_decompositions_agree_with_numpy():
    spd = _spd(5)
    values, vectors = (torch.as_tensor(part) for part in np.linalg.eigh(_np(spd)))
    eigh = _record("eigh")(spd)
    assert isinstance(eigh, tuple)
    # Labels in order: values, vectors. Eigenvectors are compared up to sign.
    _close(eigh[0], values)
    _close(eigh[1].abs(), vectors.abs())
    _close(_kernel("eigvalsh")(spd), values)
    for rows, columns in ((5, 3), (3, 5)):
        a = _matrix(rows, columns, seed=rows)
        u, s, vh = np.linalg.svd(_np(a), full_matrices=False)
        svd = _record("svd")(a)
        assert isinstance(svd, tuple)
        # Labels in order: s, u, v.
        _close(svd[0], s)
        _close(svd[1].abs(), np.abs(u))
        _close(svd[2].abs(), np.abs(vh.T))
        _close(svd[1] @ torch.diag(svd[0]) @ svd[2].mT, a)
        full = _record("svd")(a, full=True)
        assert isinstance(full, tuple)
        assert full[1].shape == (rows, rows) and full[2].shape == (columns, columns)
        _close(_kernel("svdvals")(a), s)


@pytest.mark.parametrize("mode", ["reduced", "complete"])
@pytest.mark.parametrize("shape", [(5, 3), (3, 5)])
def test_qr_reconstructs_with_an_orthonormal_factor(mode, shape):
    a = _matrix(*shape)
    result = _record("qr")(a, mode=mode)
    assert isinstance(result, tuple)
    q, r = result
    expected_q, expected_r = np.linalg.qr(_np(a), mode=mode)
    assert q.shape == expected_q.shape and r.shape == expected_r.shape
    _close(q @ r, a)
    _close(q.mT @ q, torch.eye(q.shape[-1], dtype=torch.float64))
    _close(torch.tril(r, diagonal=-1), torch.zeros_like(r))


def test_pseudo_inverses_and_least_squares_agree_with_numpy():
    a = _matrix(6, 3)
    deficient = torch.cat([a, a[:, :1] + a[:, 1:2]], dim=1)
    b = _matrix(6, 2, seed=5)
    _close(_kernel("pinv")(a, 1e-12), np.linalg.pinv(_np(a), rcond=1e-12))
    _close(
        _kernel("pinv")(deficient, 1e-10), np.linalg.pinv(_np(deficient), rcond=1e-10)
    )
    _close(
        _kernel("lstsq")(deficient, b, 1e-10),
        np.linalg.lstsq(_np(deficient), _np(b), rcond=1e-10)[0],
    )
    _close(
        _kernel("lstsq")(a, b[:, 0], 1e-12),
        np.linalg.lstsq(_np(a), _np(b[:, 0]), rcond=1e-12)[0],
    )
    rank = _kernel("matrix_rank")(deficient, 1e-10)
    assert (
        int(rank)
        == 3
        == np.linalg.matrix_rank(
            _np(deficient), tol=1e-10 * float(torch.linalg.svdvals(deficient)[0])
        )
    )


def test_pinv_cuts_singular_values_below_the_given_tolerance():
    a = torch.diag(torch.tensor([1.0, 1e-3, 1e-8], dtype=torch.float64))
    _close(
        _kernel("pinv")(a, 1e-6),
        torch.diag(torch.tensor([1.0, 1e3, 0.0], dtype=torch.float64)),
    )
    _close(
        _kernel("pinv")(a, 1e-9),
        torch.diag(torch.tensor([1.0, 1e3, 1e8], dtype=torch.float64)),
    )


def test_matrix_functions_agree_with_scipy():
    a = _general(4) / 3
    spd = _spd(4)
    _close(_kernel("matrix_power")(a, n=3), np.linalg.matrix_power(_np(a), 3))
    _close(_kernel("matrix_power")(a, n=-2), np.linalg.matrix_power(_np(a), -2))
    _close(_kernel("matrix_power")(a, n=0), np.eye(4))
    _close(_kernel("expm")(a), scipy.linalg.expm(_np(a)))
    _close(_kernel("logm_spd")(spd), _scipy_function(scipy.linalg.logm, spd))
    _close(_kernel("sqrtm_spd")(spd), _scipy_function(scipy.linalg.sqrtm, spd))
    # SciPy's fractional_matrix_power (a Schur-Pade method) is accurate to
    # about 1e-8 here, so the reference is the spectral definition in NumPy.
    values, vectors = np.linalg.eigh(_np(spd))
    _close(_kernel("powm_spd")(spd, 0.3), (vectors * values**0.3) @ vectors.T)
    _close(_kernel("powm_spd")(spd, 1.0), spd)
    _close(_kernel("powm_spd")(spd, 0.5), _scipy_function(scipy.linalg.sqrtm, spd))
    root = _kernel("sqrtm_spd")(spd)
    assert isinstance(root, torch.Tensor)
    _close(root @ root, spd)


def _hilbert_like(size: int, shift: float) -> torch.Tensor:
    index = torch.arange(size, dtype=torch.float64)
    return 1 / (index[:, None] + index[None, :] + 1 + shift)


@pytest.mark.parametrize("size", [3, 6, 10])
@pytest.mark.parametrize("shift", [0.0, 0.5])
def test_expm_matches_scipy_to_1e_12_on_hilbert_like_inputs(size, shift):
    a = _hilbert_like(size, shift)
    expected = torch.as_tensor(scipy.linalg.expm(_np(a)))
    actual = _kernel("expm")(a)
    assert isinstance(actual, torch.Tensor)
    error = torch.linalg.matrix_norm(actual - expected) / torch.linalg.matrix_norm(
        expected
    )
    assert float(error) < 1e-12


def test_expm_derivative_matches_central_differences():
    a = _hilbert_like(5, 0.25).requires_grad_()
    weights = _matrix(5, 5, seed=7)

    def loss(m: torch.Tensor) -> torch.Tensor:
        result = _kernel("expm")(m)
        assert isinstance(result, torch.Tensor)
        return (result * weights).sum()

    (gradient,) = torch.autograd.grad(loss(a), a)
    step = 1e-6
    numeric = torch.zeros_like(a)
    with torch.no_grad():
        for i in range(5):
            for j in range(5):
                bump = torch.zeros_like(a)
                bump[i, j] = step
                numeric[i, j] = (loss(a + bump) - loss(a - bump)) / (2 * step)
    # Central differences at step 1e-6 carry truncation error of order
    # step^2 times the third derivative and rounding of order eps / step.
    torch.testing.assert_close(gradient, numeric, rtol=0, atol=1e-8)


@pytest.mark.parametrize("ord_", ["2", "1", "inf", "-inf", "0.5", "3"])
def test_vector_norm_agrees_with_numpy(ord_):
    v = _matrix(1, 6)[0]
    _close(_kernel("vector_norm")(v, ord=ord_), np.linalg.norm(_np(v), ord=float(ord_)))


@pytest.mark.parametrize("ord_", ["fro", "nuc", "1", "-1", "2", "-2", "inf", "-inf"])
def test_matrix_norm_and_condition_number_agree_with_numpy(ord_):
    a = _general(4)
    numpy_ord = ord_ if ord_ in ("fro", "nuc") else float(ord_)
    _close(_kernel("matrix_norm")(a, ord=ord_), np.linalg.norm(_np(a), ord=numpy_ord))
    torch.testing.assert_close(
        torch.as_tensor(_kernel("cond")(a, ord=ord_)),
        torch.as_tensor(np.linalg.cond(_np(a), p=numpy_ord)),
        rtol=1e-10,
        atol=0,
    )


# ---------------------------------------------------------------------------
# Derivatives
# ---------------------------------------------------------------------------


def _symmetric(m: torch.Tensor) -> torch.Tensor:
    return (m + m.mT) / 2


def _scalar_outputs(
    result: torch.Tensor | tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, ...]:
    return result if isinstance(result, tuple) else (result,)


#: Each differentiable kernel with a point and a map from its inputs to the
#: kernel's operands. Spectral factors enter through sign-invariant squares,
#: since an eigenvector or singular vector is defined only up to sign.
_GRADIENT_CASES: dict[
    str, tuple[tuple[torch.Tensor, ...], Callable[..., tuple[torch.Tensor, ...]]]
] = {
    "transpose": ((_matrix(2, 3),), lambda a: (_kernel("transpose")(a),)),
    "adjoint": ((_matrix(2, 3),), lambda a: (_kernel("adjoint")(a),)),
    "diag": ((_matrix(1, 3)[0],), lambda v: (_kernel("diag")(v),)),
    "diagonal": ((_matrix(3, 2),), lambda a: (_kernel("diagonal")(a),)),
    "trace": ((_matrix(3, 3),), lambda a: (_kernel("trace")(a),)),
    "outer": (
        (_matrix(1, 3)[0], _matrix(1, 2)[0]),
        lambda u, v: (_kernel("outer")(u, v),),
    ),
    "kron": (
        (_matrix(2, 2), _matrix(2, 3, seed=1)),
        lambda a, b: (_kernel("kron")(a, b),),
    ),
    "cholesky": ((_spd(3),), lambda a: (_kernel("cholesky")(_symmetric(a)),)),
    "solve": ((_general(3), _matrix(3, 2)), lambda a, b: (_kernel("solve")(a, b),)),
    "triangular_solve": (
        (_general(3), _matrix(3, 2)),
        lambda a, b: (_kernel("triangular_solve")(a, b, lower=True),),
    ),
    "cholesky_solve": (
        (torch.linalg.cholesky(_spd(3)), _matrix(3, 2)),
        lambda f, b: (_kernel("cholesky_solve")(torch.tril(f), b),),
    ),
    "inverse": ((_general(3),), lambda a: (_kernel("inverse")(a),)),
    "det": ((_general(3),), lambda a: (_kernel("det")(a),)),
    "slogdet": ((_general(3),), lambda a: (_scalar_outputs(_record("slogdet")(a))[0],)),
    "logdet_pd": ((_spd(3),), lambda a: (_kernel("logdet_pd")(_symmetric(a)),)),
    "eigh": (
        (_spd(3),),
        lambda a: tuple(
            part if index == 0 else part * part
            for index, part in enumerate(
                _scalar_outputs(_record("eigh")(_symmetric(a)))
            )
        ),
    ),
    "eigvalsh": ((_spd(3),), lambda a: (_kernel("eigvalsh")(_symmetric(a)),)),
    "svd": (
        (_matrix(4, 3),),
        lambda a: tuple(
            part if index == 0 else part * part
            for index, part in enumerate(_scalar_outputs(_record("svd")(a)))
        ),
    ),
    "svdvals": ((_matrix(4, 3),), lambda a: (_kernel("svdvals")(a),)),
    "qr": ((_matrix(4, 3),), lambda a: _scalar_outputs(_record("qr")(a))),
    "pinv": ((_matrix(4, 3),), lambda a: (_kernel("pinv")(a, 1e-12),)),
    "lstsq": (
        (_matrix(4, 3), _matrix(4, 2)),
        lambda a, b: (_kernel("lstsq")(a, b, 1e-12),),
    ),
    "matrix_power": ((_general(3) / 3,), lambda a: (_kernel("matrix_power")(a, n=-3),)),
    "expm": ((_general(3) / 3,), lambda a: (_kernel("expm")(a),)),
    "logm_spd": ((_spd(3),), lambda a: (_kernel("logm_spd")(_symmetric(a)),)),
    "sqrtm_spd": ((_spd(3),), lambda a: (_kernel("sqrtm_spd")(_symmetric(a)),)),
    "powm_spd": (
        (_spd(3), torch.tensor(0.7, dtype=torch.float64)),
        lambda a, p: (_kernel("powm_spd")(_symmetric(a), p),),
    ),
    "vector_norm": (
        (_matrix(1, 4)[0],),
        lambda v: (_kernel("vector_norm")(v, ord="3"),),
    ),
    "matrix_norm": (
        (_matrix(3, 3),),
        lambda a: (_kernel("matrix_norm")(a, ord="nuc"),),
    ),
    "cond": ((_general(3),), lambda a: (_kernel("cond")(a),)),
}

#: Kernels with no derivative, because their result is an integer.
_INTEGER_VALUED = {"matrix_rank"}


def test_every_linalg_kernel_has_a_derivative_check_or_is_integer_valued():
    assert set(_GRADIENT_CASES) | _INTEGER_VALUED == set(_LINALG)
    assert not set(_GRADIENT_CASES) & _INTEGER_VALUED


@pytest.mark.parametrize("name", sorted(_GRADIENT_CASES))
def test_reverse_mode_derivatives_match_finite_differences(name):
    point, function = _GRADIENT_CASES[name]
    inputs = tuple(value.clone().requires_grad_() for value in point)
    assert torch.autograd.gradcheck(function, inputs)


def test_spectral_function_derivatives_are_defined_at_repeated_eigenvalues():
    # The identity has one eigenvalue of multiplicity three: eigh's own
    # derivative divides by zero there, the Daleckii-Krein formula does not.
    point = 2 * torch.eye(3, dtype=torch.float64)
    for name in ("logm_spd", "sqrtm_spd"):
        assert torch.autograd.gradcheck(
            lambda a, name=name: _kernel(name)(_symmetric(a)),
            (point.clone().requires_grad_(),),
        )


# ---------------------------------------------------------------------------
# Batching
# ---------------------------------------------------------------------------


def _batched_case(
    name: str,
) -> tuple[tuple[torch.Tensor, ...], dict[str, bool | int | float | str]]:
    batch = (2, 3)
    general = _general(3, seed=11, batch=batch)
    spd = _spd(3, seed=12, batch=batch)
    rectangular = torch.randn(
        *batch, 4, 3, generator=_generator(13), dtype=torch.float64
    )
    rhs = torch.randn(*batch, 3, 2, generator=_generator(14), dtype=torch.float64)
    vectors = torch.randn(*batch, 3, generator=_generator(15), dtype=torch.float64)
    rtol = torch.full(batch, 1e-12, dtype=torch.float64)
    cases: dict[
        str, tuple[tuple[torch.Tensor, ...], dict[str, bool | int | float | str]]
    ] = {
        "transpose": ((rectangular,), {}),
        "adjoint": ((rectangular,), {}),
        "diag": ((vectors,), {}),
        "diagonal": ((rectangular,), {}),
        "trace": ((general,), {}),
        "outer": ((vectors, vectors.flip(-1)), {}),
        "kron": ((general, rectangular), {}),
        "cholesky": ((spd,), {}),
        "solve": ((general, rhs), {}),
        "triangular_solve": ((general, vectors), {"lower": False}),
        "cholesky_solve": ((torch.linalg.cholesky(spd), rhs), {}),
        "inverse": ((general,), {}),
        "det": ((general,), {}),
        "slogdet": ((general,), {}),
        "logdet_pd": ((spd,), {}),
        "eigh": ((spd,), {}),
        "eigvalsh": ((spd,), {}),
        "svd": ((rectangular,), {}),
        "svdvals": ((rectangular,), {}),
        "qr": ((rectangular,), {"mode": "complete"}),
        "pinv": ((rectangular, rtol), {}),
        "lstsq": ((rectangular, rectangular[..., :2] + 1, rtol), {}),
        "matrix_rank": ((rectangular, rtol), {}),
        "matrix_power": ((general / 3,), {"n": -2}),
        "expm": ((general / 3,), {}),
        "logm_spd": ((spd,), {}),
        "sqrtm_spd": ((spd,), {}),
        "powm_spd": ((spd, torch.full(batch, 0.4, dtype=torch.float64)), {}),
        "vector_norm": ((vectors,), {"ord": "1"}),
        "matrix_norm": ((general,), {"ord": "2"}),
        "cond": ((general,), {"ord": "fro"}),
    }
    return cases[name]


@pytest.mark.parametrize("name", _LINALG)
def test_batched_calls_equal_looped_calls(name):
    operands, options = _batched_case(name)
    batched = _scalar_outputs(_any(name)(*operands, **options))
    for i in range(2):
        for j in range(3):
            looped = _scalar_outputs(
                _any(name)(*(operand[i, j] for operand in operands), **options)
            )
            for whole, single in zip(batched, looped, strict=True):
                if name in ("eigh", "svd"):
                    # Factors are compared up to the sign of each column.
                    torch.testing.assert_close(
                        whole[i, j].abs(), single.abs(), rtol=0, atol=_ATOL
                    )
                else:
                    torch.testing.assert_close(whole[i, j], single, rtol=0, atol=_ATOL)


def test_matrix_operands_broadcast_their_batch_axes():
    a = _general(3, seed=1, batch=(2,))
    b = torch.randn(3, 2, generator=_generator(2), dtype=torch.float64)
    solved = _kernel("solve")(a, b)
    assert isinstance(solved, torch.Tensor)
    assert solved.shape == (2, 3, 2)
    _close(solved[1], torch.linalg.solve(a[1], b))


# ---------------------------------------------------------------------------
# Shape rules
# ---------------------------------------------------------------------------


def _n(value: int) -> IndexLiteral:
    return IndexLiteral(value=value, sort=NAT)


def _real(*extents: int) -> TypeExpr:
    return tensor_type(REAL, tuple(_n(extent) for extent in extents))


def _typed(
    name: str, *operands: TypeExpr, **options: bool | int | float | str
) -> TypeExpr:
    spec = TENSOR_KERNELS[name]
    return kernel_result_type(name, operands, normalize_options(spec, options))


def test_rules_assign_batched_result_types():
    assert _typed("solve", _real(2, 3, 3), _real(3, 4)) == _real(2, 3, 4)
    assert _typed("solve", _real(2, 3, 3), _real(2, 3)) == _real(2, 3)
    assert _typed("transpose", _real(5, 2, 3)) == _real(5, 3, 2)
    assert _typed("diagonal", _real(2, 3)) == _real(2)
    assert _typed("trace", _real(4, 3, 3)) == _real(4)
    assert _typed("logdet_pd", _real(3, 3)) == REAL
    assert _typed("kron", _real(2, 3), _real(4, 5)) == tensor_type(
        REAL,
        (
            named_extent(product_type(fin_type(_n(2)), fin_type(_n(4))), _n(8)),
            named_extent(product_type(fin_type(_n(3)), fin_type(_n(5))), _n(15)),
        ),
    )
    assert _typed("lstsq", _real(6, 3), _real(6, 2), REAL) == _real(3, 2)
    assert _typed("pinv", _real(2, 6, 3), _real(2)) == _real(2, 3, 6)
    assert _typed("matrix_rank", _real(6, 3), REAL) == INT
    svd = _typed("svd", _real(5, 3))
    assert isinstance(svd, RecordType)
    assert [field.label for field in svd.row.fields] == ["s", "u", "v"]
    assert [field.type for field in svd.row.fields] == [
        _real(3),
        _real(5, 3),
        _real(3, 3),
    ]
    full = _typed("svd", _real(5, 3), full=True)
    assert isinstance(full, RecordType)
    assert [field.type for field in full.row.fields] == [
        _real(3),
        _real(5, 5),
        _real(3, 3),
    ]
    qr = _typed("qr", _real(5, 3), mode="complete")
    assert isinstance(qr, RecordType)
    assert [field.type for field in qr.row.fields] == [_real(5, 5), _real(5, 3)]


@pytest.mark.parametrize(
    ("name", "operands", "options", "code"),
    [
        ("solve", (_real(3, 4), _real(3)), {}, "kernel:solve:axis"),
        ("solve", (_real(3, 3), _real(4, 2)), {}, "kernel:solve:axis"),
        ("solve", (_real(2, 3, 3), _real(5, 3, 1)), {}, "kernel:solve:axis"),
        ("solve", (_real(3),), {}, "kernel:solve:arity"),
        ("cholesky", (_real(3),), {}, "kernel:cholesky:rank"),
        ("cholesky", (tensor_type(INT, (_n(2), _n(2))),), {}, "kernel:cholesky:field"),
        ("eigh", (_real(2, 3),), {}, "kernel:eigh:axis"),
        ("trace", (REAL,), {}, "kernel:trace:operand"),
        ("pinv", (_real(3, 3),), {}, "kernel:pinv:arity"),
        ("lstsq", (_real(3, 3), _real(3)), {}, "kernel:lstsq:arity"),
        ("pinv", (_real(2, 3, 3), _real(4)), {}, "kernel:pinv:axis"),
        ("outer", (_real(2, 3), _real(4, 3)), {}, "kernel:outer:axis"),
        ("cond", (_real(3, 4),), {"ord": "fro"}, "kernel:cond:axis"),
        ("matrix_power", (_real(3, 3),), {}, "kernel:matrix_power:option"),
        ("qr", (_real(3, 3),), {"mode": "economic"}, "kernel:qr:option"),
        (
            "triangular_solve",
            (_real(3, 3), _real(3)),
            {},
            "kernel:triangular_solve:option",
        ),
        ("vector_norm", (_real(3),), {"ord": "two"}, "kernel:vector_norm:option"),
    ],
)
def test_rules_refuse_ill_shaped_calls_with_a_code(name, operands, options, code):
    with pytest.raises(KernelTypeError) as raised:
        _typed(name, *operands, **options)
    assert raised.value.code == code


# ---------------------------------------------------------------------------
# Singular and non-positive-definite inputs
# ---------------------------------------------------------------------------

_SINGULAR = torch.tensor([[1.0, 2.0], [2.0, 4.0]], dtype=torch.float64)
_INDEFINITE = torch.tensor([[1.0, 2.0], [2.0, 1.0]], dtype=torch.float64)
_RHS = torch.tensor([1.0, 1.0], dtype=torch.float64)


@pytest.mark.parametrize(
    ("name", "operands", "options"),
    [
        ("solve", (_SINGULAR, _RHS), {}),
        ("inverse", (_SINGULAR,), {}),
        ("slogdet", (_SINGULAR,), {}),
        ("matrix_power", (_SINGULAR,), {"n": -1}),
        (
            "triangular_solve",
            (
                torch.tril(_SINGULAR)
                - torch.diag(torch.tensor([0.0, 4.0], dtype=torch.float64)),
                _RHS,
            ),
            {"lower": True},
        ),
        (
            "cholesky_solve",
            (torch.tensor([[1.0, 0.0], [3.0, 0.0]], dtype=torch.float64), _RHS),
            {},
        ),
        ("cholesky", (_INDEFINITE,), {}),
        ("logdet_pd", (_INDEFINITE,), {}),
        ("logm_spd", (_INDEFINITE,), {}),
        ("sqrtm_spd", (_SINGULAR,), {}),
        ("powm_spd", (_INDEFINITE, torch.tensor(0.5, dtype=torch.float64)), {}),
    ],
)
def test_singular_and_indefinite_inputs_raise_a_typed_failure(name, operands, options):
    with pytest.raises(SingularSystem) as raised:
        _any(name)(*operands, **options)
    assert raised.value.code == "linalg:singular-system"
    assert name in str(raised.value)


@pytest.mark.parametrize("bad", [torch.nan, torch.inf, -torch.inf])
def test_small_solve_rechecks_nonfinite_results_on_replay(bad: float) -> None:
    """A nonsingular system with a changed right-hand side can yield a bad result."""
    solve = _kernel("solve")
    cache = GraphCache()
    matrix = torch.eye(3, dtype=torch.float64)
    rhs = torch.ones(3, dtype=torch.float64)
    with torch.no_grad():
        for value in (1.0, -2.0):
            rhs.fill_(value)
            result = cache.call_flat(solve, (), solve, (matrix, rhs))
            assert torch.equal(result, rhs)
        rhs[1] = bad
        with pytest.raises(SingularSystem, match="singular to working precision"):
            cache.call_flat(solve, (), solve, (matrix, rhs))


def test_a_batch_with_one_singular_member_is_refused_as_a_whole():
    batch = torch.stack([torch.eye(2, dtype=torch.float64), _SINGULAR])
    with pytest.raises(SingularSystem):
        _kernel("solve")(batch, torch.ones(2, 2, dtype=torch.float64))


def test_run_kernel_orders_record_outputs_by_label():
    a = _matrix(4, 3)
    outputs = run_kernel("svd", (a,), {"full": False})
    assert isinstance(outputs, tuple) and len(outputs) == 3
    assert outputs[0].shape == (3,)


@pytest.mark.parametrize(
    ("name", "operands", "options"),
    [
        ("cholesky", (), {}),
        ("logdet_pd", (), {}),
        ("solve", (torch.ones(3, dtype=torch.float64),), {}),
        ("inverse", (), {}),
        ("sqrtm_spd", (), {}),
        ("powm_spd", (torch.tensor(0.3, dtype=torch.float64),), {}),
        ("triangular_solve", (torch.ones(3, dtype=torch.float64),), {"lower": True}),
    ],
)
def test_kernels_run_at_many_positions_and_refuse_a_failing_one(
    name, operands, options
):
    matrices = _spd(3, seed=21, batch=(4,))

    def one(matrix: torch.Tensor) -> torch.Tensor:
        return sum(
            (
                part.sum()
                for part in _scalar_outputs(_any(name)(matrix, *operands, **options))
            ),
            start=torch.zeros((), dtype=torch.float64),
        )

    mapped = map_positions(one, matrices)
    looped = torch.stack([one(matrix) for matrix in matrices])
    torch.testing.assert_close(mapped.values, looped, rtol=0, atol=_ATOL)
    assert bool(mapped.accepted.all())
    failing = matrices.clone()
    failing[2] = torch.zeros(3, 3, dtype=torch.float64)
    with pytest.raises(SingularSystem):
        map_positions(one, failing)


def test_kernel_results_are_plain_tensors_without_a_conjugate_view():
    real = _matrix(3, 2)
    a = torch.complex(real, _matrix(3, 2, seed=1))
    adjoint = _kernel("adjoint")(a)
    assert isinstance(adjoint, torch.Tensor)
    assert not adjoint.is_conj() and not adjoint.is_neg()
    np.testing.assert_array_equal(adjoint.numpy(), a.numpy().conj().T)
    svd = _record("svd")(a)
    assert isinstance(svd, tuple)
    assert not any(part.is_conj() or part.is_neg() for part in svd)
    reconstructed = svd[1] @ torch.diag(svd[0]).to(a.dtype) @ svd[2].mH
    torch.testing.assert_close(reconstructed, a, rtol=0, atol=_ATOL)
