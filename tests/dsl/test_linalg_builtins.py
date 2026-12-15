"""Linear-algebra builtins in programs: both machines, check refusals, aborts.

A program using factorizations, solves, record results and spectral
functions has the same log joint on the reference machine and the compiled
runtime as a closed form computed with Torch and SciPy. Values agree to
``1e-10``: the matrices have condition numbers below 1e1, and every quantity
is a sum of at most a few dozen double-precision terms.
"""

import numpy as np
import pytest
import scipy.linalg
import torch

from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec.execution import ExecutionFailure
from quivers.qiec.tensor_kernels import SingularSystem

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


def _log_joints(
    program_text: str, data: dict[str, torch.Tensor]
) -> tuple[float, float]:
    """The log joint at ``s = _S`` on the reference machine and compiled."""
    program = loads(program_text)
    run = program.run(
        "model",
        data={name: value.tolist() for name, value in {**data, "y": _Y}.items()},
        sites={"s": _S},
    )
    compiled = program.morphism.log_joint(
        torch.zeros(1, dtype=torch.long),
        {**data, "y": _Y, "s": torch.tensor(_S, dtype=torch.float64)},
    )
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
        program.morphism.log_joint(
            torch.zeros(1, dtype=torch.long),
            {
                "a": torch.tensor(singular, dtype=torch.float64),
                "b": torch.ones(2, dtype=torch.float64),
                "y": torch.zeros(2, dtype=torch.float64),
                "s": torch.tensor(1.0, dtype=torch.float64),
            },
        )
    assert raised.value.code == "linalg:singular-system"
