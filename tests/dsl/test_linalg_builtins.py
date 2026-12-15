"""Linear-algebra builtins in programs: both machines, check refusals, aborts.

A program using factorizations, solves, record results and spectral
functions has the same log joint on the reference machine and the compiled
runtime as a closed form computed with Torch and SciPy. Values agree to
``1e-10``: the matrices have condition numbers below 1e1, and every quantity
is a sum of at most a few dozen double-precision terms.
"""

from collections.abc import Callable
from types import ModuleType

import numpy as np
import pyro
import pytest
import scipy.linalg
import torch

from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads, parse
from quivers.program import HostValue, Program
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec.execution import ExecutionFailure
from quivers.qiec.kernels import TENSOR_KERNELS
from quivers.qiec.tensor_kernels import KernelNative, KernelRefused, SingularSystem
from quivers.transpile import UnsupportedConstruct, available_targets, transpile
from quivers.transpile._builtin_spellings import KEYWORD_CALL_TARGETS

_PROGRAM = """
object Resp : FinSet 3

program model(a : Real[Fin 3, Fin 3], b : Real[Fin 3]) : Resp -> Resp
    let s <- sample HalfNormal(scale=1.0)
    let l = cholesky(a)
    let x = triangular_solve(l, b, lower=true)
    let e = eigh(a)
    let w = e.values
    let m = matmul(e.vectors, x) + w + logdet_pd(a) + trace(inverse(a)) + trace(powm_spd(a, s))
    observe y : Resp <- Normal(loc=m, scale=s)
    return y

export model
"""

_A = torch.tensor(
    [[2.0, 0.6, 0.2], [0.6, 1.5, 0.3], [0.2, 0.3, 1.2]], dtype=torch.float64
)
_B = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
_Y = torch.tensor([0.5, 1.0, 2.0], dtype=torch.float64)
_S = 0.7


_GIVEN_MEAN = """
object Resp : FinSet 3

program model(mu : Real[Fin 3]) : Resp -> Resp
    let s <- sample HalfNormal(scale=1.0)
    observe y : Resp <- Normal(loc=mu, scale=s)
    return y

export model
"""


def _closed_form_mean() -> torch.Tensor:
    factor = torch.linalg.cholesky(_A)
    x = torch.linalg.solve_triangular(factor, _B[:, None], upper=False)[:, 0]
    values, vectors = torch.linalg.eigh(_A)
    # The trace of A^s is the sum of the eigenvalues to the s; SciPy's
    # fractional_matrix_power (Schur-Pade) is accurate only to about 1e-8.
    spectrum = np.linalg.eigvalsh(_A.numpy())
    return (
        vectors @ x
        + values
        + float(np.linalg.slogdet(_A.numpy())[1])
        + float(np.trace(scipy.linalg.inv(_A.numpy())))
        + float(np.sum(spectrum**_S))
    )


def _compiled(program: Program) -> MonadicProgram:
    """The compiled runtime of a loaded program."""
    morphism = program.morphism
    assert isinstance(morphism, MonadicProgram)
    return morphism


def _host(value: torch.Tensor) -> HostValue:
    """A tensor as nested host tuples."""
    if value.dim() == 0:
        return float(value)
    return tuple(_host(row) for row in value)


def _log_joints(
    program_text: str, data: dict[str, torch.Tensor]
) -> tuple[float, float]:
    """The log joint at ``s = _S`` on the reference machine and compiled."""
    program = loads(program_text)
    run = program.run(
        "model",
        data={name: _host(value) for name, value in {**data, "y": _Y}.items()},
        sites={"s": _S},
    )
    compiled = _compiled(program).log_joint(
        torch.zeros(1, dtype=torch.long),
        {**data, "y": _Y, "s": torch.tensor(_S, dtype=torch.float64)},
    )
    assert run.log_joint is not None
    return float(run.log_joint), float(compiled.squeeze())


def test_both_machines_compute_the_closed_form_mean():
    # Each machine is compared with itself on the same program whose mean is
    # the closed form given as data, so the comparison isolates the kernels
    # from each machine's own evaluation of the densities.
    reference, compiled = _log_joints(_PROGRAM, {"a": _A, "b": _B})
    given_reference, given_compiled = _log_joints(
        _GIVEN_MEAN, {"mu": _closed_form_mean()}
    )
    assert abs(reference - given_reference) < 1e-10
    assert abs(compiled - given_compiled) < 1e-10
    closed = float(
        torch.distributions.HalfNormal(1.0).log_prob(
            torch.tensor(_S, dtype=torch.float64)
        )
        + torch.distributions.Normal(_closed_form_mean(), _S).log_prob(_Y).sum()
    )
    assert abs(reference - closed) < 1e-10


_SHAPES = """
object Resp : FinSet 2

program model(a : Real[Fin 2, Fin 2], c : Real[Fin 3]) : Resp -> Resp
    let s <- sample HalfNormal(scale=1.0)
    let m = {expr}
    observe y : Resp <- Normal(loc=m, scale=s)
    return y

export model
"""


@pytest.mark.parametrize(
    ("expr", "code"),
    [
        ("pinv(a)", "kernel:pinv:arity"),
        ("solve(a, c)", "kernel:solve:axis"),
        ("lstsq(a, c, 1e-10)", "kernel:lstsq:axis"),
        ('svdvals(qr(a, mode="economic"))', "kernel:qr:option"),
        ("triangular_solve(a, a[0])", "kernel:triangular_solve:option"),
    ],
)
def test_ill_shaped_calls_are_refused_at_check_time_with_a_code(expr, code):
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(_SHAPES.replace("{expr}", expr))
    assert raised.value.code == code


_SINGULAR = """
object Resp : FinSet 2

program model(a : Real[Fin 2, Fin 2], b : Real[Fin 2]) : Resp -> Resp
    let s <- sample HalfNormal(scale=1.0)
    let m = solve(a, b)
    observe y : Resp <- Normal(loc=m, scale=s)
    return y

export model
"""


def test_a_singular_system_aborts_the_run_on_both_machines():
    program = loads(_SINGULAR)
    singular = ((1.0, 2.0), (2.0, 4.0))
    with pytest.raises(ExecutionFailure) as failed:
        program.run(
            "model",
            data={"a": singular, "b": (1.0, 1.0), "y": (0.0, 0.0)},
            sites={"s": 1.0},
        )
    assert failed.value.diagnostic.code == "linalg:singular-system"
    with pytest.raises(SingularSystem) as raised:
        _compiled(program).log_joint(
            torch.zeros(1, dtype=torch.long),
            {
                "a": torch.tensor(singular, dtype=torch.float64),
                "b": torch.ones(2, dtype=torch.float64),
                "y": torch.zeros(2, dtype=torch.float64),
                "s": torch.tensor(1.0, dtype=torch.float64),
            },
        )
    assert raised.value.code == "linalg:singular-system"


_TRANSPILED = """
object Resp : FinSet 3

program model(left : Real[Fin 3, Fin 3], v : Real[Fin 3]) : Resp -> Resp
    let scale <- sample HalfNormal(scale=1.0)
    let covariance = scale * scale * left
    let r = {expr}
    let m = {use}
    observe y : Resp <- Normal(loc=m, scale=0.5)
    return y

export model
"""

_MATRIX = "matmul(r, v)"
_SCALAR = "r * v"
_VECTOR = "r"

#: A call of each linear-algebra kernel on the program's operands, and the
#: response mean read from its result ``r``.
_CALLS = {
    "transpose": ("transpose(covariance)", _MATRIX),
    "adjoint": ("adjoint(covariance)", _MATRIX),
    "diag": ("diag(v)", _MATRIX),
    "diagonal": ("diagonal(covariance)", _VECTOR),
    "trace": ("trace(covariance)", _SCALAR),
    "outer": ("outer(v, v)", _MATRIX),
    "kron": ("kron(covariance, covariance)", "r[0, 0] * v"),
    "cholesky": ("cholesky(covariance)", _MATRIX),
    "solve": ("solve(covariance, v)", _VECTOR),
    "triangular_solve": ("triangular_solve(covariance, v, lower=true)", _VECTOR),
    "cholesky_solve": ("cholesky_solve(covariance, v)", _VECTOR),
    "inverse": ("inverse(covariance)", _MATRIX),
    "det": ("det(covariance)", _SCALAR),
    "slogdet": ("slogdet(covariance)", "r.logabs * v"),
    "logdet_pd": ("logdet_pd(covariance)", _SCALAR),
    "eigh": ("eigh(covariance)", "r.values"),
    "eigvalsh": ("eigvalsh(covariance)", _VECTOR),
    "svd": ("svd(covariance)", "r.s"),
    "svdvals": ("svdvals(covariance)", _VECTOR),
    "qr": ("qr(covariance)", "matmul(r.q, v)"),
    "pinv": ("pinv(covariance, 1e-10)", _MATRIX),
    "lstsq": ("lstsq(covariance, v, 1e-10)", _VECTOR),
    "matrix_rank": ("matrix_rank(covariance, 1e-10)", "real(r) * v"),
    "matrix_power": ("matrix_power(covariance, n=2)", _MATRIX),
    "expm": ("expm(covariance)", _MATRIX),
    "logm_spd": ("logm_spd(covariance)", _MATRIX),
    "sqrtm_spd": ("sqrtm_spd(covariance)", _MATRIX),
    "powm_spd": ("powm_spd(covariance, scale)", _MATRIX),
    "vector_norm": ("vector_norm(v)", _SCALAR),
    "matrix_norm": ("matrix_norm(covariance)", _SCALAR),
    "cond": ("cond(covariance)", _SCALAR),
}


def test_every_linalg_kernel_has_a_transpile_case():
    assert set(_CALLS) == {
        name for name, spec in TENSOR_KERNELS.items() if spec.family == "linalg"
    }


def _rendered(output: object) -> str:
    text = (
        output if isinstance(output, str | bytes) else getattr(output, "source", output)
    )
    return text.decode() if isinstance(text, bytes) else str(text)


@pytest.mark.parametrize("target", sorted(available_targets()))
@pytest.mark.parametrize("name", sorted(_CALLS))
def test_each_target_renders_a_declared_spelling_or_refuses_by_declaration(
    name, target
):
    call, use = _CALLS[name]
    module = parse(_TRANSPILED.replace("{expr}", call).replace("{use}", use))
    spec = TENSOR_KERNELS[name]
    spelling = spec.spelling(target)
    if isinstance(spelling, KernelNative) and (
        target in KEYWORD_CALL_TARGETS
        or not (spelling.keywords or spelling.constants or spec.outputs)
    ):
        rendered = _rendered(transpile(module, target=target))
        assert ".".join(spelling.path) in rendered
        if spelling.import_path:
            assert ".".join(spelling.import_path) in rendered
        return
    with pytest.raises(UnsupportedConstruct) as refusal:
        transpile(module, target=target)
    assert any(f"let-expr:builtin:{name}:" in kind for kind in refusal.value.kinds), (
        refusal.value.kinds
    )
    if isinstance(spelling, KernelRefused):
        assert any(spelling.reason in kind for kind in refusal.value.kinds)


_EXECUTED = """
object Resp : FinSet 3

program model(left : Real[Fin 3, Fin 3], v : Real[Fin 3]) : Resp -> Resp
    let scale <- sample HalfNormal(scale=1.0)
    let covariance = scale * scale * left
    let e = eigh(covariance)
    let d = slogdet(covariance)
    let f = qr(covariance, mode="complete")
    let spectral = e.values + d.logabs * v + matmul(f.q, matmul(f.r, v))
    let inverted = matmul(pinv(covariance, 1e-10), v) + solve(covariance, v)
    let powered = matmul(matrix_power(covariance, n=2), v) + logdet_pd(covariance) * v
    let m = spectral + inverted + powered + matmul(expm(0.1 * covariance), v)
    observe y : Resp <- Normal(loc=m, scale=0.5)
    return y

export model
"""


def test_the_rendered_pyro_model_scores_as_the_reference_machine():
    # Records (eigh, slogdet, qr), keyword options and operands (qr's mode,
    # pinv's rtol, matrix_power's n), and plain calls, executed in Pyro.
    namespace: dict[str, Callable[..., torch.Tensor] | ModuleType] = {}
    exec(_rendered(transpile(parse(_EXECUTED), target="pyro")), namespace)
    model = namespace["model"]
    assert callable(model)
    scale = torch.tensor(_S, dtype=torch.float64)
    conditioned = pyro.poutine.condition(model, data={"scale": scale})
    recorded = pyro.poutine.trace(conditioned).get_trace(_A, _B, y=_Y)
    reference = loads(_EXECUTED).run(
        "model",
        _host(_A),
        _host(_B),
        data={"y": _host(_Y)},
        sites={"scale": _S},
        seed=0,
    )
    assert reference.log_joint is not None
    assert float(recorded.log_prob_sum()) == pytest.approx(
        float(reference.log_joint), rel=1e-10
    )
